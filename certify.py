"""The numbers no other file here produces, plus checkpointing so the expensive
ones are paid for ONCE.

    python certify.py reps          # min-norm vs integer representative   (~40 s, NO training)
    python certify.py data          # every data-only number of chapter 4  (~60 s, NO training)
    python certify.py checkpoint    # train all four under altmin and SAVE (~8 min)
    python certify.py trained       # residuals / acc / laws from the saved checkpoints (~5 s)
    python certify.py realisable    # the GCD realisable-set certificate   (~10 s, needs checkpoint)
    python certify.py verify        # compare everything reachable against the thesis (tiers A+B)

solver_numbers.py re-TRAINS to report anything, so its cheapest question costs
~20 min.  Here the arithmetic half needs no trained weights: delta comes out of
calibrate_, which runs before training, and the switch reaches full accuracy, so
the partition the extraction consumes IS the label vector.  Pin it, see pinned()
-- sparsify_'s own docstring licenses this.  The switch itself does need
weights, and those come from a checkpoint.

    A  data-only      no checkpoint, no training     chapter 4's arithmetic
    B  checkpoint     reads ckpt/*.pt                chapter 4's switching
    C  full retrain   solver_numbers.py solvers      the timing column itself

Tier C cannot be made cheap: seconds are only meaningful when measured.
"""
import json
import os
import sys
import time
from contextlib import contextmanager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from extract import feature_degrees, minimal_law, report_program, sparsify_
from program_learner import ProgramNet, TASKS, auto_schedule, train
from run_examples import CFG, FREEZE_IDENTITY, probes

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "ckpt")

# What the thesis prints, with the tolerance each figure is quoted to.  Residuals
# are compared on a log scale, counts and supports exactly.
EXPECTED = {
    "delta": {"copy": 0.18749, "gcd": 0.28630, "fibonacci": 0.32997, "newton": 0.19734},
    "config": {                       # N, m, N_C, N_phi, T, rows, params
        "copy":      (8, 2, 72, 44,  5, 1750, 2233),
        "gcd":       (2, 3,  6,  2, 14, 1750, 2185),
        "fibonacci": (5, 2, 30,  5,  6, 1750, 1531),
        "newton":    (5, 2, 30, 55,  6, 1750, 2031),
    },
    "ranks": {                        # branch -> (states, rank, cols, zero_cols)
        "copy":      {0: (506, 25, 44, 12), 1: (1244, 15, 44, 24)},
        "gcd":       {0: (736, 2, 2, 0), 1: (786, 2, 2, 0), 2: (228, 1, 2, 0)},
        "fibonacci": {0: (307, 5, 5, 0), 1: (1443, 5, 5, 0)},
        "newton":    {0: (307, 35, 55, 0), 1: (1443, 35, 55, 0)},
    },
    "reps": {                         # ||min-norm||, ||integer||, rounded-min-norm step MSE
        "copy":      (2.7386, 3.4641, 7.229e-02, None),
        "gcd":       (1.0000, 1.0000, 0.000e+00, None),
        "fibonacci": (2.0000, 2.0000, 5.404e-17, None),
        "newton":    (1.2910, 1.7321, 6.376e-02, None),
    },
    "solvers": {                      # eq, step, acc  (altmin)
        "copy": (4.452e-16, 2.029e-16, 1.0000),
        "gcd": (0.0, 0.0, 1.0000),
        "fibonacci": (2.269e-16, 8.983e-17, 1.0000),
        "newton": (4.470e-16, 2.408e-16, 1.0000),
    },
    "law_bits": {"copy": (1, 1), "gcd": (1, 1, 2), "fibonacci": (1, 1), "newton": (1, 1)},
    "gcd_realisable": {"reals": 19, "cube": 64, "integers": 13,
                       "saturates": [8, 20, 60, 200], "wrong_pairs": 0},
    "dev_from_int": 9.16e-09,
}


# scaffolding

def build_calibrated(name):
    """solver_numbers.build verbatim, minus the training.  Seed 0 throughout,
    so the task tensors and the initial weights match the recorded run."""
    cfg = CFG[name]
    torch.manual_seed(0)
    p = TASKS[name](reachable=False)
    ceil, reach = auto_schedule(p["one"], p["X"], p["T"])
    torch.manual_seed(0)
    t = TASKS[name](reachable=reach)
    net = ProgramNet(N=t["N"], n=t.get("n_wires", t["N"]), r=1, m=t["m"], L=5,
                     N_G=36, lift=cfg["lift"], freeze_identity=FREEZE_IDENTITY,
                     delta_frac=cfg.get("delta_frac", 0.10))
    net.calibrate_(t["X"])
    return net, t, ceil


@contextmanager
def pinned(net, labels):
    """Replace the circuit's decision by a GIVEN partition for the block.
    Everything downstream of the switch reads net._w, so this is enough to run
    the whole arithmetic half on an UNTRAINED net.  Legitimate only because the
    trained switch agrees with labels on every row, which verify() re-checks
    against the checkpoint.  The one-hot is tied to the row ORDER of the X it was
    built for, so do not evaluate a different batch inside."""
    onehot = torch.zeros(len(labels), net.m)
    onehot[torch.arange(len(labels)), labels] = 1.0
    orig = net._w
    net._w = lambda x, _o=onehot: _o
    try:
        yield onehot
    finally:
        net._w = orig


def _lstsq_bodies(net, X, Y, assign):
    """The MINIMUM-NORM exact fit per branch, in float64 -- what solve_bodies_
    writes, repeated so it can be read before sparsify_ overwrites it."""
    with torch.no_grad():
        for b in range(net.m):
            rows = assign[:, b] == 1
            if int(rows.sum()) <= 1:
                net.M[b].zero_(); net.e[b].zero_(); continue
            F = net.phi(X[rows]).double()
            R = (Y[rows] - X[rows]).double()
            net.M[b].copy_(torch.linalg.lstsq(F, R).solution.T.float())
            net.e[b].zero_()


def _rounded_step_mse(net, X, Y):
    """Whole-dataset step MSE after rounding net.M, normalised as the thesis does.
    Per-branch figures use another denominator -- see solver_numbers.py."""
    with torch.no_grad():
        keep = net.M.detach().clone()
        net.M.copy_(net.M.round())
        mse = float(((net.step(X) - Y) ** 2).mean())
        net.M.copy_(keep)
    return mse


# tier A

def reps(names=None, show=True):
    """min-norm vs integer representative: the one claim of chapter 4 that no other
    file measures.  Needs NO training (label partition, see pinned())."""
    out = {}
    for name in (names or CFG):
        net, t, _ = build_calibrated(name)
        X, Y = t["X"], t["Y"]
        with pinned(net, t["labels"]) as assign:
            _lstsq_bodies(net, X, Y, assign)
            nrm_min = [float(net.M[b].double().norm()) for b in range(net.m)]
            mse_min = _rounded_step_mse(net, X, Y)
            rep = sparsify_(net, X, Y)
            nrm_int = [float(net.M[b].double().norm()) for b in range(net.m)]
            mse_int = _rounded_step_mse(net, X, Y)
            support = max((r[2] for r in rep), default=0)
            intness = max((r[3] for r in rep), default=0.0)
            with torch.no_grad():
                net.M.copy_(net.M.round()); net.e.copy_(net.e.round())
                laws = minimal_law(net, X, t["labels"], max_bits=3)
            out[name] = dict(norm_minnorm=nrm_min, norm_integer=nrm_int,
                             mse_rounded_minnorm=mse_min, mse_rounded_integer=mse_int,
                             max_support=support, max_dev_from_int=intness,
                             law_bits=[len(S) if S else None for _, S, _ in laws])
        if show:
            r = out[name]
            print(f"{name:10s} ||min-norm|| b0 {r['norm_minnorm'][0]:7.4f}   "
                  f"||integer|| b0 {r['norm_integer'][0]:7.4f}   "
                  f"ROUNDED step MSE: min-norm {r['mse_rounded_minnorm']:.3e}  "
                  f"integer {r['mse_rounded_integer']:.3e}")
            print(f"{'':10s} max support {r['max_support']}   "
                  f"max |c - round(c)| {r['max_dev_from_int']:.3e}   "
                  f"law bits {r['law_bits']}")
            report_program(net, X, CFG[name]["names"])
    return out


def data(names=None, show=True):
    """Chapter 4's functions of the DATA and the calibration, not of the optimiser:
    the configuration table, delta, the ranks of phi(X_b), the extraction."""
    out = {}
    for name in (names or CFG):
        net, t, _ = build_calibrated(name)
        X = t["X"]
        with torch.no_grad(), pinned(net, t["labels"]) as assign:
            rk = {}
            for b in range(net.m):
                Xb = X[assign[:, b] == 1]
                if not len(Xb):
                    rk[b] = (0, 0, 0, 0); continue
                P = net.phi(Xb).double()
                rk[b] = (len(Xb), int(torch.linalg.matrix_rank(P)), P.shape[1],
                         int((P.abs().max(0).values == 0).sum()))
            out[name] = dict(
                config=(net.N, net.m, net.N_D, net.N_phi, t["T"], len(X),
                        sum(p.numel() for p in net.parameters())),
                delta=float(net.delta), ranks=rk,
                degrees=sorted(set(feature_degrees(net))))
        if show:
            c = out[name]["config"]
            print(f"{name:10s} N={c[0]} m={c[1]} N_C={c[2]} N_phi={c[3]} "
                  f"T={c[4]} rows={c[5]} params={c[6]}  delta={out[name]['delta']:.5f}")
            for b, v in out[name]["ranks"].items():
                print(f"{'':12s} branch {b}: {v[0]:5d} states  rank {v[1]:3d} "
                      f"of {v[2]:3d} cols, {v[3]:3d} identically zero")
    return out


# tier B

def checkpoint(names=None, steps=None, solver="altmin"):
    """Train and SAVE.  The one expensive command, and the reason the others are
    cheap.  Stores the state_dict plus the scalars not recomputable from it."""
    os.makedirs(CKPT, exist_ok=True)
    for name in (names or CFG):
        net, t, ceil = build_calibrated(name)
        n_steps = steps or CFG[name]["steps"]
        t0 = time.time()
        net, eq = train(net, t["X"], t["Y"], t["XS"], t["T"], labels=t["labels"],
                        steps=n_steps, rho_ceil=ceil, rho_anneal=None, log=0,
                        solver=solver)
        secs = time.time() - t0
        with torch.no_grad():
            meta = dict(
                name=name, solver=solver, steps=n_steps, eq=float(eq), secs=secs,
                step=float(((net.step(t["X"]) - t["Y"]) ** 2).mean()),
                acc=float((net._w(t["X"]).argmax(1) == t["labels"]).float().mean()),
                dev_from_int=max(float((net.M[b] - net.M[b].round()).abs().max())
                                 for b in range(net.m)))
        torch.save({"state_dict": net.state_dict(), "meta": meta},
                   os.path.join(CKPT, f"{name}_{solver}.pt"))
        print(f"saved {name}_{solver}.pt  eq={meta['eq']:.3e} "
              f"step={meta['step']:.3e} acc={meta['acc']:.4f} {secs:.0f}s", flush=True)


def load_ckpt(name, solver="altmin"):
    path = os.path.join(CKPT, f"{name}_{solver}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path}\nRun:  python certify.py checkpoint")
    blob = torch.load(path, weights_only=False)
    net, t, _ = build_calibrated(name)
    net.load_state_dict(blob["state_dict"])
    return net, t, blob["meta"]


def trained(names=None, show=True):
    """The switching half, read off the checkpoints: accuracy, both residuals, and
    the minimal law per branch.  Seconds, because nothing is retrained."""
    out = {}
    for name in (names or CFG):
        net, t, meta = load_ckpt(name)
        X = t["X"]
        with torch.no_grad():
            assign = net._w(X).argmax(1)
            laws = minimal_law(net, X, assign, max_bits=3)
            agree = int((assign == t["labels"]).sum())
        out[name] = dict(meta, bad=len(X) - agree,
                         law=[(b, None if S is None else len(S), str(f))
                              for b, S, f in laws])
        if show:
            print(f"{name:10s} eq={meta['eq']:.3e} step={meta['step']:.3e} "
                  f"acc={meta['acc']:.4f} bad={len(X) - agree}/{len(X)} "
                  f"({meta['secs']:.0f}s to train)")
            for b, k, f in out[name]["law"]:
                print(f"{'':12s} branch {b} ({k} of {net.N_D} bits): {f}")
    return out


# the realisable-set oracle

def _hyperplanes(net):
    """Each comparator bit p is [A_p . x + c_p >= -delta], affine in the state
    because the reference wire is a constant.  Returns (A, c) as float64."""
    with torch.no_grad():
        W = torch.cat([net.W.double(), torch.zeros(net.r, net.N, dtype=torch.float64)])
        b = torch.cat([net.bias.double(), net.beta_const.double()])
        A = W[net.gi] - W[net.fi]
        c = b[net.gi] - b[net.fi]
    return A.numpy(), c.numpy()


def realisable(name="gcd", ranges=(8, 20, 60, 200), show=True):
    """Is the extracted law a statement about every pattern the comparator can
    PRODUCE, or only about the training rows?

    R, the image of the comparator, is the honest domain: the formal cube is
    mostly unreachable junk, the training rows a strict subset of R.  Membership is
    an LP, not a search -- the bits are affine in the state, so a pattern is
    realisable iff a mixed closed/open linear system is solvable, the strict half
    handled by maximising one slack.  Only GCD's cube (2^6) is small enough to
    enumerate; larger tasks need vertex enumeration of the hyperplane arrangement,
    which is not reproduced here."""
    import itertools
    import numpy as np
    from scipy.optimize import linprog

    net, t, _ = load_ckpt(name)
    A, c = _hyperplanes(net)
    delta = float(net.delta)
    P, N = A.shape
    if P > 12:
        raise ValueError(f"{name} has {P} bits: enumerate vertices, not the cube")

    def feasible(z, lo=None):
        """z[p]==1 -> A_p x + c_p + delta >= 0 ;  z[p]==0 -> ... < 0.
        One slack s, maximised; the pattern is realisable iff s* > 0."""
        A_ub, b_ub = [], []
        for p in range(P):
            if z[p]:                                   # >= 0, closed
                A_ub.append(np.append(-A[p], 0.0)); b_ub.append(c[p] + delta)
            else:                                      # < 0, strict via slack
                A_ub.append(np.append(A[p], 1.0)); b_ub.append(-(c[p] + delta))
        bounds = [(lo, None)] * N + [(0.0, 1.0)]
        r = linprog(np.append(np.zeros(N), -1.0), A_ub=np.array(A_ub),
                    b_ub=np.array(b_ub), bounds=bounds, method="highs")
        return bool(r.success and r.x[-1] > 1e-9)

    R_real = [z for z in itertools.product((0, 1), repeat=P) if feasible(z)]
    R_pos = [z for z in R_real if feasible(z, lo=1.0)]

    # The patterns an INTEGER state can reach, by exhaustion rather than by LP.
    # If |R_Z| stops growing while the range grows by orders of magnitude, the
    # law's domain is settled.
    sat, seen_last = {}, None
    with torch.no_grad():
        for hi in ranges:
            g = torch.arange(1, hi + 1, dtype=torch.float32)
            XX = torch.cartesian_prod(g, g)
            if net.N > 2:
                XX = torch.cat([XX, torch.zeros(len(XX), net.N - 2)], 1)
            seen = {tuple(r) for r in (net.bits(XX) > 0.5).long().tolist()}
            sat[hi] = len(seen)
            seen_last = seen

    # Does the law hold on every integer pair out to the widest range?
    with torch.no_grad():
        g = torch.arange(1, ranges[-1] + 1, dtype=torch.float32)
        XX = torch.cartesian_prod(g, g)
        if net.N > 2:
            XX = torch.cat([XX, torch.zeros(len(XX), net.N - 2)], 1)
        a, b = XX[:, 0], XX[:, 1]
        intended = torch.where(a > b, 0, torch.where(a < b, 1, 2))
        got = net._w(XX).argmax(1)
        wrong = int((got != intended).sum())

    # Ties: the top two group scores coincide and argmax's index tie-break decides.
    # Counted over the INTEGER-realisable patterns, the domain the law is certified
    # on.  One representative state per pattern: the scores read the bits alone.
    rep = {}
    with torch.no_grad():
        for r, z in zip(XX, (net.bits(XX) > 0.5).long().tolist()):
            rep.setdefault(tuple(z), r)
        S = torch.stack([rep[z] for z in seen_last])
        sc = net.scores(S) if hasattr(net, "scores") else net._w(S)
        top2 = sc.topk(2, dim=1).values
        ties = int((top2[:, 0] - top2[:, 1] <= 1e-6).sum())

    out = dict(bits=P, cube=2 ** P, reals=len(R_real), positives=len(R_pos),
               integers=sat[ranges[-1]], saturation=sat, pairs=len(XX),
               wrong_pairs=wrong, delta=delta, ties=ties, strict=len(seen_last) - ties,
               wires=[float(v) for v in net.W.flatten()] ,
               beta_const=[float(v) for v in net.beta_const])
    if show:
        print(f"{name}: |B^N_C| = {out['cube']}   |R| over reals = {out['reals']}"
              f"   over x >= 1 = {out['positives']}")
        print(f"   |R| over integers, by range: "
              + "   ".join(f"1..{k} -> {v}" for k, v in sat.items())
              + ("   SATURATED" if len(set(sat.values())) == 1 else "   STILL GROWING"))
        print(f"   delta = {delta:.6f}   beta_const = "
              + ", ".join(f"{v:.6f}" for v in out['beta_const']))
        print(f"   law vs argmax on {len(XX)} integer pairs 1..{ranges[-1]}: "
              f"{wrong} wrong")
        print(f"   ties among the {out['integers']} integer-realisable patterns: "
              f"{ties}   strictly decided: {out['strict']}")
    return out


# verify

def _close(got, want, rel=0.02, floor=1e-14):
    if want is None:
        return True
    if abs(want) < floor:
        return abs(got) < 1e-12
    return abs(got - want) <= rel * abs(want) or (
        got > 0 and abs(torch.log10(torch.tensor(got / want))) < 0.5)


def verify():
    """Tier A then, if the checkpoints exist, tier B.  One PASS/FAIL line per claim
    and the wall time of each tier."""
    rows, t0 = [], time.time()

    d = data(show=False)
    for name, got in d.items():
        rows.append((f"{name} config (N,m,N_C,N_phi,T,rows,params)",
                     got["config"] == EXPECTED["config"][name],
                     f"{got['config']} vs {EXPECTED['config'][name]}"))
        rows.append((f"{name} delta", _close(got["delta"], EXPECTED["delta"][name], 1e-4),
                     f"{got['delta']:.5f} vs {EXPECTED['delta'][name]:.5f}"))
        for b, v in got["ranks"].items():
            want = EXPECTED["ranks"][name].get(b)
            rows.append((f"{name} rank phi(X_{b})", tuple(v) == want, f"{tuple(v)} vs {want}"))
    t_data = time.time() - t0

    t1 = time.time()
    r = reps(show=False)
    for name, got in r.items():
        w = EXPECTED["reps"][name]
        rows.append((f"{name} ||min-norm|| b0", _close(got["norm_minnorm"][0], w[0], 1e-3),
                     f"{got['norm_minnorm'][0]:.4f} vs {w[0]:.4f}"))
        rows.append((f"{name} ||integer|| b0", _close(got["norm_integer"][0], w[1], 1e-3),
                     f"{got['norm_integer'][0]:.4f} vs {w[1]:.4f}"))
        rows.append((f"{name} step MSE, min-norm ROUNDED",
                     _close(got["mse_rounded_minnorm"], w[2]),
                     f"{got['mse_rounded_minnorm']:.3e} vs {w[2]:.3e}"))
        rows.append((f"{name} coefficients are integers",
                     got["max_dev_from_int"] <= EXPECTED["dev_from_int"],
                     f"max |c - round(c)| = {got['max_dev_from_int']:.3e}"))
        rows.append((f"{name} law is {EXPECTED['law_bits'][name]} bits",
                     tuple(got["law_bits"]) == EXPECTED["law_bits"][name],
                     f"{tuple(got['law_bits'])} vs {EXPECTED['law_bits'][name]}"))
    t_reps = time.time() - t1

    t_trained = t_real = None
    if all(os.path.exists(os.path.join(CKPT, f"{n}_altmin.pt")) for n in CFG):
        t2 = time.time()
        tr = trained(show=False)
        for name, got in tr.items():
            eq, st, acc = EXPECTED["solvers"][name]
            rows.append((f"{name} eq residual", _close(got["eq"], eq), f"{got['eq']:.3e} vs {eq:.3e}"))
            rows.append((f"{name} step residual", _close(got["step"], st), f"{got['step']:.3e} vs {st:.3e}"))
            rows.append((f"{name} switch accuracy", abs(got["acc"] - acc) < 5e-4,
                         f"{got['acc']:.4f} vs {acc:.4f}"))
        t_trained = time.time() - t2
        t3 = time.time()
        g = realisable("gcd", show=False)
        e = EXPECTED["gcd_realisable"]
        rows.append(("gcd |R| over reals", g["reals"] == e["reals"], f"{g['reals']} vs {e['reals']}"))
        rows.append(("gcd |R| over integers", g["integers"] == e["integers"],
                     f"{g['integers']} vs {e['integers']}"))
        rows.append(("gcd |R_Z| saturates", len(set(g["saturation"].values())) == 1,
                     str(g["saturation"])))
        rows.append((f"gcd law on {g['pairs']} integer pairs",
                     g["wrong_pairs"] == e["wrong_pairs"], f"{g['wrong_pairs']} wrong"))
        t_real = time.time() - t3

    bad = [r for r in rows if not r[1]]
    for desc, ok, detail in rows:
        print(f"  {'PASS' if ok else 'FAIL'}  {desc:44s} {detail}")
    print(f"\n{len(rows) - len(bad)}/{len(rows)} claims reproduced")
    print(f"  tier A  data       {t_data:6.1f} s")
    print(f"  tier A  reps       {t_reps:6.1f} s")
    if t_trained is not None:
        print(f"  tier B  trained    {t_trained:6.1f} s")
        print(f"  tier B  realisable {t_real:6.1f} s")
    else:
        print("  tier B  SKIPPED -- no checkpoints.  Run: python certify.py checkpoint")
    print(f"  TOTAL              {time.time() - t0:6.1f} s")
    return not bad


if __name__ == "__main__":
    cmds = {"reps": reps, "data": data, "checkpoint": checkpoint,
            "trained": trained, "realisable": realisable, "verify": verify}
    for w in sys.argv[1:] or ["verify"]:
        print(f"\n{'=' * 72}\n{w}\n{'=' * 72}")
        res = cmds[w]()
        if w in ("reps", "data", "trained", "realisable"):
            with open(os.path.join(HERE, f"certify_{w}.json"), "w") as f:
                json.dump(res, f, indent=1, default=str)
