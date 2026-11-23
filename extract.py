"""Read the learned switching law back as a boolean formula.

Each hardened 4-entry table IS a truth table, so a wire expands into sympy over
the comparator bits; constant and input-ignoring wires prune most of the tree.
Separators are found up to sign, so take ONE and negate it when inverted, never
conjoin them -- an anti-correlated wire is the complement of the predicate.  None
need exist: the loss constrains only the group sums, and at this comparator width
GCD's b>a branch has no single-wire carrier.  minimal_law() below reads the
group's decision function instead.
"""
import numpy as np
import torch
from sympy import Symbol, true, false, Not, Or, And
from sympy.logic.boolalg import simplify_logic


@torch.no_grad()
def layer_values(net, X):
    """Value of every wire at every layer, hardened, over the dataset."""
    z = (net.bits(X) > 0.5).float()
    vals = [z]
    for ell in range(net.circuit.L):
        a, b = getattr(net.circuit, f"a{ell}"), getattr(net.circuit, f"b{ell}")
        th = (torch.sigmoid(net.circuit.tables[ell]) > 0.5).float()
        u, v = vals[-1][:, a], vals[-1][:, b]
        vals.append(th[:,0]*(1-u)*(1-v) + th[:,1]*(1-u)*v
                    + th[:,2]*u*(1-v) + th[:,3]*u*v)
    return vals


def bit_name(net, idx):
    """The comparator bit as a symbol: z = 1[h_i >= h_j].  With identity rows in
    W, h_i is state coordinate i, so this reads x_i >= x_j."""
    return Symbol(f"[h{int(net.gi[idx])}>=h{int(net.fi[idx])}]")


def _table(net, ell, wire):
    return tuple((torch.sigmoid(net.circuit.tables[ell][wire]) > 0.5).int().tolist())


def expand(net, vals, ell, wire, depth=8):
    """Expand one wire into a sympy expression over the comparator bits."""
    col = vals[ell][:, wire]
    lo, hi = float(col.min()), float(col.max())
    if lo == hi:                                   # constant on the data
        return true if hi > 0.5 else false
    if ell == 0:
        return bit_name(net, wire)
    if depth == 0:
        return Symbol(f"w{ell}_{wire}")

    t = _table(net, ell - 1, wire)
    if t == (0, 0, 0, 0):
        return false
    if t == (1, 1, 1, 1):
        return true

    ia = int(getattr(net.circuit, f"a{ell-1}")[wire])
    ib = int(getattr(net.circuit, f"b{ell-1}")[wire])

    # a gate that ignores one input drops that whole arm
    if t == (0, 0, 1, 1):
        return expand(net, vals, ell - 1, ia, depth - 1)
    if t == (1, 1, 0, 0):
        return Not(expand(net, vals, ell - 1, ia, depth - 1))
    if t == (0, 1, 0, 1):
        return expand(net, vals, ell - 1, ib, depth - 1)
    if t == (1, 0, 1, 0):
        return Not(expand(net, vals, ell - 1, ib, depth - 1))

    u = expand(net, vals, ell - 1, ia, depth - 1)
    v = expand(net, vals, ell - 1, ib, depth - 1)
    lit = [(Not(u), Not(v)), (Not(u), v), (u, Not(v)), (u, v)]
    return Or(*[And(*lit[k]) for k in range(4) if t[k]])


def perfect_wires(net, X, labels, b):
    """Wires in group b that separate class b exactly, with their SIGN.
    Returns (vals, [(wire, agreement)]); agreement 0.0 means the complement,
    still a perfect separator -- the sign says whether to negate."""
    vals = layer_values(net, X)
    off = b * net.circuit.N_G
    G = vals[-1][:, off:off + net.circuit.N_G]
    ind = (labels == b).float()
    m1, m0 = G[labels == b].mean(0), G[labels != b].mean(0)
    hit = ((m1 - m0).abs() > 0.99).nonzero().flatten().tolist()
    return vals, [(off + i, float((G[:, i] == ind).float().mean())) for i in hit]


def law(net, X, labels, depth=8, form="dnf"):
    """One simplified formula per branch.  Picks a single perfect separator and
    negates it when it is the complement; never conjoins the separators."""
    out = []
    for b in range(net.m):
        vals, hits = perfect_wires(net, X, labels, b)
        if not hits:
            out.append((b, None, None, "no exact separator in this group"))
            continue
        wire, agree = max(hits, key=lambda h: max(h[1], 1 - h[1]))
        f = expand(net, vals, net.circuit.L, wire, depth)
        if agree < 0.5:
            f = Not(f)
        out.append((b, wire, agree, simplify_logic(f, form=form, force=True)))
    return out


def report(net, X, labels, **kw):
    for b, wire, agree, f in law(net, X, labels, **kw):
        tag = "" if wire is None else f"  (wire {wire}, agreement {agree:.1f})"
        print(f"  branch {b}{tag}:  {f}")


# MINIMAL FORMULA OVER THE COMPARATOR BITS
#
# Find the smallest bit subset on which the branch decision is a FUNCTION, then
# emit the SOP over it with the unobserved patterns as don't-cares.  Supervise
# with the network's own argmax, not the task labels: the formula then reads the
# circuit's decision function, and agreement with the labels is a separate check.
# Ground-truthed on GCD, whose comparator is small enough to enumerate -- pushing
# every bit pattern through the hardened circuit returns the identical formulas,
# while dropping the don't-cares returns junk clauses per branch.
#
# What makes this necessary is law() finding no separator wire at all.

from itertools import combinations
from sympy import SOPform


@torch.no_grad()
def minimal_law(net, X, labels, max_bits=3, form="dnf"):
    """Smallest exact formula per branch over the comparator bits.  Pass
    net._w(X).argmax(1) as labels to read the CIRCUIT's decision function;
    pass the task labels only when you mean to fit the task."""
    Z = (net.bits(X) > 0.5).long()
    syms = [bit_name(net, i) for i in range(net.N_D)]
    live = [i for i in range(net.N_D) if 0 < int(Z[:, i].sum()) < len(Z)]
    out = []
    for b in range(net.m):
        ind = (labels == b).long()
        found = None
        for size in range(1, max_bits + 1):
            for S in combinations(live, size):
                code = sum(Z[:, j] << k for k, j in enumerate(S))
                n1 = torch.zeros(1 << size, dtype=torch.long).index_add_(0, code, ind)
                n0 = torch.zeros(1 << size, dtype=torch.long).index_add_(0, code, 1 - ind)
                if bool(((n1 > 0) & (n0 > 0)).any()):
                    continue                                   # pattern collides
                ones = [[(p >> k) & 1 for k in range(size)]
                        for p in range(1 << size) if n1[p] > 0]
                dc = [[(p >> k) & 1 for k in range(size)]
                      for p in range(1 << size) if n1[p] == 0 and n0[p] == 0]
                f = SOPform([syms[j] for j in S], ones, dc)
                found = (S, simplify_logic(f, form=form, force=True))
                break
            if found:
                break
        out.append((b, *found) if found else (b, None, None))
    return out


def report_minimal(net, X, labels, **kw):
    for b, S, f in minimal_law(net, X, labels, **kw):
        if S is None:
            print(f"  branch {b}:  no exact formula within max_bits")
        else:
            print(f"  branch {b}  ({len(S)} of {net.N_D} bits):  {f}")


@torch.no_grad()
def feature_degrees(net):
    """Total degree of each lifted feature: 1 state, 2 pairwise, 3 triple."""
    deg = [1] * net.N
    if net.lift in ("quadratic", "cubic"):
        deg += [2] * len(net.qi)
    if net.lift == "cubic":
        deg += [3] * len(net.ci)
    assert len(deg) == net.N_phi, (len(deg), net.N_phi)
    return deg


@torch.no_grad()
def sparsify_(net, X, Y, tol=1e-12, round_tol=1e-9):
    """Recover the INTEGER program from the minimum-norm least-squares one.
    Mutates net.M in place, hence no_grad.

    REQUIRES A TRAINED SWITCH: the partition is net._w(X), so on an untrained net
    no row is exactly fittable, net.M comes back untouched, and that reads as
    "min-norm already is the integer program".  Partition by the task labels to
    measure this block without training; the switch agrees with them on every row.

    lstsq returns the min-norm point of an affine space of exact solutions, so
    rounding it gives garbage.  Greedy backward elimination per output row: drop
    the smallest coefficient, re-solve on the survivors, keep the drop while the
    row residual stays <= tol, then round.  Ties go to the HIGHER-degree column,
    since duplicate columns (one == one*one) carry equal coefficients and a
    coefficient split between them rounds to zero.
    """
    w = net._w(X)
    deg = feature_degrees(net)
    report = []
    for b in range(net.m):
        rows = w[:, b] == 1
        if int(rows.sum()) <= 1:
            continue
        F = net.phi(X[rows]).double()
        R = (Y[rows] - X[rows]).double()
        for i in range(net.N):
            r = R[:, i]
            # TRY THE EMPTY SUPPORT FIRST: elimination drops one coefficient at
            # a time, so it cannot reach a support whose members must leave
            # TOGETHER.  gcd's equality branch is that case -- a == b there, so
            # -k*a + k*b vanishes for every k and elimination stalls at {a, b},
            # reporting a correct no-op in the worst possible way.
            if float((r ** 2).mean()) <= tol:
                net.M[b][i].zero_()
                report.append((b, i, 0, 0.0, 0.0))
                continue
            S = list(range(F.shape[1]))
            c = torch.linalg.lstsq(F[:, S], r).solution
            if float(((F[:, S] @ c - r) ** 2).mean()) > tol:
                continue                       # row not exactly fittable
            while len(S) > 1:
                # smallest magnitude, ties broken by HIGHEST degree
                amin = float(c.abs().min())
                thr = amin * (1.0 + 1e-9) + 1e-12
                tied = [k for k in range(len(S)) if abs(float(c[k])) <= thr]
                j = max(tied, key=lambda k: deg[S[k]])
                S2 = S[:j] + S[j + 1:]
                c2 = torch.linalg.lstsq(F[:, S2], r).solution
                if float(((F[:, S2] @ c2 - r) ** 2).mean()) > tol:
                    break
                S, c = S2, c2
            if len(S) == 1:
                c2 = torch.linalg.lstsq(F[:, S], r).solution
                if float(((F[:, S] @ c2 - r) ** 2).mean()) > tol:
                    pass
                else:
                    c = c2
            new = torch.zeros(F.shape[1], dtype=torch.float64)
            new[S] = c
            intness = float((new - new.round()).abs().max())
            res_r = float(((F @ new.round() - r) ** 2).mean())
            net.M[b][i].copy_(new.float())
            report.append((b, i, len(S), intness, res_r))
    return report


def report_program(net, X, names, round_=True):
    """Print the sparsified branch bodies as a residual program."""
    full = list(names)
    if net.lift in ("quadratic", "cubic"):
        full += [f"{names[i]}*{names[j]}"
                 for i, j in zip(net.qi.tolist(), net.qj.tolist())]
    if net.lift == "cubic":
        full += [f"{names[i]}*{names[j]}*{names[k]}" for i, j, k in
                 zip(net.ci.tolist(), net.cj.tolist(), net.ck.tolist())]
    with torch.no_grad():
        for b in range(net.m):
            M = net.M[b].round() if round_ else net.M[b]
            lines = []
            for i in range(net.N):
                tt = []
                for j in range(net.N_phi):
                    c = float(M[i, j])
                    if c == 0:
                        continue
                    mag = "" if abs(c) == 1 else f"{abs(c):g}*"
                    tt.append(f"{'-' if c < 0 else '+'} {mag}{full[j]}")
                if tt:
                    lines.append(f"{full[i]} += " + " ".join(tt).lstrip("+ "))
            print(f"  branch {b}: " + (" ; ".join(lines) or "no-op"))

@torch.no_grad()
def extracted_weights(net, X, laws):
    """The switch computed from the EXTRACTED FORMULA instead of the circuit.

    Keeps the comparator stage (W, D, thr_delta) and replaces the LGN by the law
    minimal_law recovered.  The law reads a handful of bits; the circuit reads all
    N_D, including differences against the reference row beta, whose signs are
    distribution-dependent.  So off gcd's training range the network's step
    residual blows up where the extracted program's stays at zero: extraction is a
    CORRECTION, not only a reading."""
    from sympy import lambdify
    Z = (net.bits(X) > 0.5)
    syms = [bit_name(net, i) for i in range(net.N_D)]
    w = torch.zeros(len(X), net.m)
    for b, S, f in laws:
        if S is None:
            continue
        fn = lambdify([syms[j] for j in S], f, "numpy")
        val = fn(*[Z[:, j].numpy() for j in S])
        w[:, b] = torch.as_tensor(np.asarray(val, dtype=bool)).float()
    return w


@torch.no_grad()
def extracted_step(net, X, laws):
    """One step of the extracted program: formula switch + the sparsified, rounded
    branch bodies.  On a tie the first matching branch wins, as argmax does."""
    w = extracted_weights(net, X, laws)
    first = torch.zeros_like(w)
    idx = w.argmax(1)
    hit = w.sum(1) > 0
    first[torch.arange(len(X))[hit], idx[hit]] = 1.0
    y = torch.stack([net.phi(X) @ net.M[b].T + net.e[b]
                     for b in range(net.m)], 1)
    return X + (first.unsqueeze(-1) * y).sum(1)
