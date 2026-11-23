"""End-to-end harness: train, test, discretise, extract, and check whether the
recovered program generalises off the training distribution.

    python run_examples.py              # all four tasks
    python run_examples.py gcd newton   # a subset

Per task: auto_schedule reads rho_ceil off the target map; train, altmin by
default, gradient for the SWITCH and closed form for the linear BODIES; sparsify_
recovers the integer representative; round and recheck in float64; minimal_law
reads the switching law off the NETWORK's own branch decisions, so extraction is
label-free; then the network and the extracted program are compared off
distribution.

Exactness is relative to the invariant the target map lives on: COPY, Fibonacci
and Newton carry a one-hot program counter, p.roll(1, 1) preserves one-hotness
exactly, and the target is not meaningful off that stratum.  GCD has no counter
and its active branches have full rank, so its program is pinned uniquely.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from extract import (extracted_step, minimal_law, report_program, sparsify_)
from program_learner import ProgramNet, TASKS, auto_schedule, train

# Keep the identity rows of W exactly identity.  Left learnable they drift and
# then [h_i >= h_j] is NOT the state comparison it reads as -- notebook cell 2.3.
FREEZE_IDENTITY = True

CFG = {
    # lift, solver, steps, state coordinate names, counter width
    # QUADRATIC: the write head ADDRESSES, t_j += p_{j-1}(t_0 - t_j).  Affine was
    # enough only while the tape update was a fixed shift that never read p.
    "copy":      dict(lift="quadratic", solver="altmin", steps=1200, L=4,
                      names=["p0", "p1", "p2", "p3", "t0", "t1", "t2", "t3"]),
    # This budget is REQUIRED, not a round number: the sweep is neither flat nor
    # monotone, and a shorter or a longer one misroutes rows and lets altmin fit
    # a += -a + b on branch 2, where the program is a no-op.  eq is exactly 0
    # either way, so the residual never betrays it -- see solver_numbers.budget().
    "gcd":       dict(lift="affine", solver="altmin", steps=1200, L=0,
                      names=["a", "b"]),
    # SCALAR counter, not a one-hot pointer: the loop body is one instruction, so
    # the counter only CLOCKS, and a one-hot clock would cap the reachable index
    # at L.  lim is an INPUT, so one trained model computes any Fibonacci
    # number.  L=0: no one-hot block.
    "fibonacci": dict(lift="affine", solver="altmin", steps=1200, L=0,
                      names=["one", "k", "lim", "a", "b"]),
    # CUBIC: y += y - d*y*y is the one body the affine lift cannot express.
    # SCALAR counter as in Fibonacci, so lim is an input.  L=0: no one-hot
    # block, so the probes have no stratum to leave.
    "newton":    dict(lift="cubic", solver="altmin", steps=1200, L=0,
                      names=["one", "k", "lim", "d", "y"]),
}


def probes(name, n=2000, seed=11):
    """Fresh states ON the task's invariant stratum, and states OFF it."""
    g = torch.Generator().manual_seed(seed)
    L = CFG[name]["L"]
    onehot = torch.eye(L)[torch.randint(0, L, (n,), generator=g)] if L else None
    loose = torch.rand(n, L, generator=g) if L else None          # not one-hot
    if name == "copy":
        tape = torch.randn(n, 4, generator=g) * 2
        return [("fresh ONE-HOT counter, random tape", torch.cat([onehot, tape], 1)),
                ("counter in [0,1]^4, NOT one-hot", torch.cat([loose, tape], 1))]
    if name == "newton":
        d = 0.6 + 0.4 * torch.rand(n, generator=g)
        y = 0.3 + 0.6 * torch.rand(n, generator=g)
        k = torch.randint(0, 6, (n,), generator=g).float()
        lim = torch.randint(1, 6, (n,), generator=g).float()
        big = torch.randint(6, 40, (n,), generator=g).float()   # BEYOND training
        return [("fresh (d, y0, k, lim) in the trained range",
                 torch.stack([torch.ones(n), k, lim, d, y], 1)),
                ("lim in 6..40, far past any trained iteration count",
                 torch.stack([torch.ones(n), k, big, d, y], 1)),
                ("y0 in [1.1, 2.0], ABOVE 1/d: iteration not monotone",
                 torch.stack([torch.ones(n), k, lim, d,
                              1.1 + 0.9 * torch.rand(n, generator=g)], 1)),
                ("constant slot perturbed to 1.5, NOT 1.0",
                 torch.stack([torch.full((n,), 1.5), k, lim, d, y], 1))]
    if name == "fibonacci":
        ab = torch.randn(n, 2, generator=g) * 1.5
        k = torch.randint(0, 6, (n,), generator=g).float()
        lim = torch.randint(1, 6, (n,), generator=g).float()
        big = torch.randint(6, 40, (n,), generator=g).float()   # BEYOND training
        return [("fresh (k, lim) in the trained range",
                 torch.stack([torch.ones(n), k, lim, ab[:, 0], ab[:, 1]], 1)),
                ("lim in 6..40, far past any one-hot counter",
                 torch.stack([torch.ones(n), k, big, ab[:, 0], ab[:, 1]], 1)),
                ("constant slot perturbed to 1.5, NOT 1.0",
                 torch.stack([torch.full((n,), 1.5), k, lim,
                              ab[:, 0], ab[:, 1]], 1))]
    if name == "gcd":
        return [("fresh integers 1..8",
                 torch.randint(1, 9, (n, 2), generator=g).float()),
                ("integers 1..1000, far off range",
                 torch.randint(1, 1001, (n, 2), generator=g).float()),
                ("reals in [-10, 10]",
                 torch.rand(n, 2, generator=g) * 20 - 10)]
    return []


def run(name, verbose=True):
    cfg = CFG[name]
    torch.manual_seed(0)
    probe = TASKS[name](reachable=False)
    ceil, reach = auto_schedule(probe["one"], probe["X"], probe["T"])
    torch.manual_seed(0)
    t = TASKS[name](reachable=reach)
    X, Y, XS, T, lab, one = (t["X"], t["Y"], t["XS"], t["T"], t["labels"],
                             t["one"])

    net = ProgramNet(N=t["N"], n=t.get("n_wires", t["N"]), r=1, m=t["m"], L=5,
                     N_G=36, lift=cfg["lift"], freeze_identity=FREEZE_IDENTITY,
                     delta_frac=cfg.get("delta_frac", 0.10))
    net.calibrate_(X)
    if verbose:
        print(f"\n{'=' * 74}\n{name.upper()}   N={net.N}  m={net.m}  "
              f"lift={net.lift}  N_D={net.N_D}  N_phi={net.N_phi}  T={T}\n"
              f"{'=' * 74}")
        print(f"  rho_ceil {ceil:.4f} (read off the data)   reachable={reach}   "
              f"rows={len(X)}   params={sum(p.numel() for p in net.parameters()):,}")

    t0 = time.time()
    net, eq = train(net, X, Y, XS, T, labels=lab, steps=cfg["steps"],
                    rho_ceil=ceil, rho_anneal=None, log=0,
                    solver=cfg["solver"])
    with torch.no_grad():
        st = ((net.step(X) - Y) ** 2).mean().item()
        acc = float((net._w(X).argmax(1) == lab).float().mean())
    print(f"  TRAINED      eq {eq:.3e}   step {st:.3e}   switch acc {acc:.4f}"
          f"   ({time.time() - t0:.0f}s, {cfg['solver']})")

    # recover the integer program
    rep = sparsify_(net, X, Y)
    with torch.no_grad():
        st_s = ((net.step(X) - Y) ** 2).mean().item()
        net.M.copy_(net.M.round())
        net.e.copy_(net.e.round())
        st_d = ((net.step(X) - Y) ** 2).mean().item()
        eq_d = ((net(X, T) - XS) ** 2).mean().item()
        # Coarse underflow guard only.  XS and Y were generated in f32, so below
        # ~1e-14 this reads the reference's own f32 error amplified by rho^T, not
        # the program's -- hence WORSE than the f32 line on every task but gcd,
        # the only integer-valued one.  Integrality is certified on the
        # coefficients directly, by max |coef - int| above.
        nd = net.double()
        eq_64 = ((nd(X.double(), T) - XS.double()) ** 2).mean().item()
        st_64 = ((nd.step(X.double()) - Y.double()) ** 2).mean().item()
        net.float()
    print(f"  SPARSIFIED   step {st_s:.3e}   max |coef - int| "
          f"{max(r[3] for r in rep):.3e}   support sizes "
          f"{sorted(set(r[2] for r in rep))}")
    print(f"  ROUNDED      eq {eq_d:.3e}   step {st_d:.3e}   (float32)")
    print(f"  ROUNDED      eq {eq_64:.3e}   step {st_64:.3e}   (float64)")
    print("  recovered program:")
    report_program(net, X, cfg["names"])

    # Supervised by the NETWORK'S OWN decisions, not the task labels, so the law
    # reads the circuit's decision function and the labels' only role is the acc
    # line above.  sparsify_ also assigns rows by net._w: extraction is label-free.
    with torch.no_grad():
        dec = net._w(X).argmax(1)
    laws = minimal_law(net, X, dec, max_bits=3)
    print("  switching law over the comparator bits:")
    for b, S, f in laws:
        print(f"    branch {b}: " + (f"{f}   ({len(S)} of {net.N_D} bits)"
                                     if S is not None else "none <= 3 bits"))

    # does it generalise?  network vs extracted program
    print(f"  {'off-distribution step MSE':44s} {'NETWORK':>11s} "
          f"{'EXTRACTED':>11s} {'EXTR, delta=0':>14s}")
    rows = [("the training set", X)] + probes(name)
    for tag, XX in rows:
        with torch.no_grad():
            en = ((net.step(XX) - one(XX)) ** 2).mean().item()
            ex = ((extracted_step(net, XX, laws) - one(XX)) ** 2).mean().item()
            keep = net.delta.clone()
            net.delta.zero_()
            e0 = ((extracted_step(net, XX, laws) - one(XX)) ** 2).mean().item()
            net.delta.copy_(keep)
        print(f"  {tag:44s} {en:>11.3e} {ex:>11.3e} {e0:>14.3e}")
    return dict(eq=eq, step=st, acc=acc, eq_64=eq_64, step_64=st_64)


if __name__ == "__main__":
    which = sys.argv[1:] or list(CFG)
    out = {k: run(k) for k in which}
    print(f"\n{'=' * 74}\nSUMMARY\n{'=' * 74}")
    print(f"  {'task':12s} {'eq':>11s} {'step':>11s} {'acc':>7s} "
          f"{'eq f64 rounded':>15s} {'step f64':>11s}")
    for k, v in out.items():
        print(f"  {k:12s} {v['eq']:>11.3e} {v['step']:>11.3e} "
              f"{v['acc']:>7.4f} {v['eq_64']:>15.3e} {v['step_64']:>11.3e}")
