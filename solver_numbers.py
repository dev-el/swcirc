"""The measurements the thesis quotes that run_examples.py does not print.

    python solver_numbers.py solvers      # altmin vs adam, like-for-like, + ranks
    python solver_numbers.py budget       # switch accuracy vs step budget
    python solver_numbers.py halt         # is the halt-mark coefficient free?

Every entry point retrains, so a full run costs ~20 min, at seed 0 on an
uncontended CPU.  certify.py pins the branch partition to the labels and
reproduces the arithmetic half with no training at all -- prefer it unless you
need the timings.

How to read the output:

solvers.  Alternating minimisation reaches machine precision where Adam stalls
    orders of magnitude above it; the switch comes out right either way.  What
    gradient cannot fit is the cubic lift columns, and Newton's six-step feedback
    amplifies that per-step body error.
ranks.  Two deficiencies, worth not conflating: COPY's monomials partly vanish on
    the one-hot stratum, giving ZERO columns, while Newton has no zero column at
    all -- with the constant slot at 1, monomials differing by a factor of it take
    the same value, so the columns are dependent without being zero.
budget.  NOT flat and NOT monotone for GCD; see budget() below.
halt.  COPY is the only task with a halt mark, and its slot vanishes on the
    one-hot stratum but not on the full cube, so the coefficient is pinned by the
    reachable set alone.  The scalar counters have no slot that vanishes.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from extract import report_program, sparsify_
from program_learner import ProgramNet, TASKS, auto_schedule, train
from run_examples import CFG, FREEZE_IDENTITY, probes


def build(name, lift):
    """auto_schedule on a throwaway probe, then the real task at seed 0."""
    torch.manual_seed(0)
    p = TASKS[name](reachable=False)
    ceil, reach = auto_schedule(p["one"], p["X"], p["T"])
    torch.manual_seed(0)
    t = TASKS[name](reachable=reach)
    net = ProgramNet(N=t["N"], n=t.get("n_wires", t["N"]), r=1, m=t["m"], L=5,
                     N_G=36, lift=lift, freeze_identity=FREEZE_IDENTITY,
                     delta_frac=CFG[name].get("delta_frac", 0.10))
    net.calibrate_(t["X"])
    return net, t, ceil


def fit(name, steps, solver):
    cfg = CFG[name]
    net, t, ceil = build(name, cfg["lift"])
    t0 = time.time()
    net, eq = train(net, t["X"], t["Y"], t["XS"], t["T"], labels=t["labels"],
                    steps=steps, rho_ceil=ceil, rho_anneal=None, log=0,
                    solver=solver)
    return net, t, eq, time.time() - t0


def solvers():
    """Both solvers on all four tasks: configuration, residuals, switch
    accuracy, wall time, and the per-branch rank of phi(X_b)."""
    out = {}
    for name in CFG:
        out[name] = {}
        for solver in ("altmin", "adam"):
            net, t, eq, secs = fit(name, CFG[name]["steps"], solver)
            X, lab = t["X"], t["labels"]
            with torch.no_grad():
                rec = dict(
                    solver=solver, N=net.N, m=net.m, N_D=net.N_D,
                    N_phi=net.N_phi, T=t["T"], rows=len(X), lift=CFG[name]["lift"],
                    params=sum(p.numel() for p in net.parameters()),
                    steps=CFG[name]["steps"], eq=eq, secs=secs,
                    step=((net.step(X) - t["Y"]) ** 2).mean().item(),
                    acc=float((net._w(X).argmax(1) == lab).float().mean()),
                    dev_from_int=max((net.M[b] - net.M[b].round()).abs().max().item()
                                     for b in range(net.m)),
                    delta=net.delta.flatten().tolist())
                if solver == "altmin":
                    assign = net._w(X).argmax(1)
                    rec["ranks"] = []
                    for b in range(net.m):
                        Xb = X[assign == b]
                        if not len(Xb):
                            rec["ranks"].append(dict(branch=b, states=0))
                            continue
                        P = net.phi(Xb).double()
                        rec["ranks"].append(dict(
                            branch=b, states=len(Xb), cols=P.shape[1],
                            rank=int(torch.linalg.matrix_rank(P)),
                            zero_cols=int((P.abs().max(0).values == 0).sum())))
            out[name][solver] = rec
            print(json.dumps({name: rec}), flush=True)
    return out


def budget():
    """Does the recovered representative depend on the optimisation budget?  For
    GCD yes, and not monotonically: the shortest and the longest budget both
    misroute rows and let altmin fit a += -a + b on branch 2, where the program
    is a no-op.  eq is exactly 0 in all three, so the residual gives no warning.
    COPY's sweep IS flat."""
    for name in ("copy", "gcd"):
        for steps in (600, 1200, 1800):
            net, t, eq, _ = fit(name, steps, "altmin")
            X, lab = t["X"], t["labels"]
            with torch.no_grad():
                assign = net._w(X).argmax(1)
                acc = float((assign == lab).float().mean())
                bad = int((assign != lab).sum())
            sparsify_(net, X, t["Y"])
            with torch.no_grad():
                net.M.copy_(net.M.round())
                net.e.copy_(net.e.round())
            print(f"### {name} steps={steps} acc={acc:.4f} "
                  f"bad={bad}/{len(X)} eq={eq:.3e}", flush=True)
            report_program(net, X, CFG[name]["names"])


def halt():
    """The halt mark vanishes on the active branch, so its coefficient is free.
    COPY is the only task with one: NEWTON halts on k >= lim and neither k nor lim
    vanishes anywhere, and FIBONACCI's scalar counter is the same."""
    for name, slot in (("copy", 3),):
        net, t, _, _ = fit(name, CFG[name]["steps"], "altmin")
        X = t["X"]
        with torch.no_grad():
            act = net._w(X).argmax(1) == 0
            print(f"{name}: slot {slot}, max|h| over the active branch")
            print(f"   training set ({int(act.sum())} states)  "
                  f"{X[act][:, slot].abs().max().item():.4e}")
            for tag, XX in probes(name):
                a = net._w(XX).argmax(1) == 0
                if a.sum():
                    print(f"   {tag:38s} {XX[a][:, slot].abs().max().item():.4e}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["solvers", "budget", "halt"]
    for w in which:
        print(f"\n{'=' * 70}\n{w}\n{'=' * 70}")
        res = {"solvers": solvers, "budget": budget, "halt": halt}[w]()
        if w == "solvers":
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "solver_numbers.json"), "w") as f:
                json.dump(res, f, indent=1)
