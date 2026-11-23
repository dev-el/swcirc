"""Switched program learner.

    x_(t+1) = x_t + sum_b w_b . y_b(x_t)
    y_b(x) = M_b . phi(x) + e_b
    w = onehot(argmax s),  s_b = sum of group b of an LGN's output wires
"""

import os

import torch
from torch import nn

# "smoothstep" needs no generator beyond thr_delta but is only C^1; "logistic"
# adjoins sigma, which is self-hosting, and keeps every iterate of R smooth.
SURROGATE = os.environ.get("SURROGATE", "logistic")


def ste(hard, soft):
    return hard.detach() + (soft - soft.detach())


def smoothstep(u, w=3.0):
    """Piecewise-cubic surrogate for thr.  Select with SURROGATE=smoothstep."""
    t = torch.clamp(u / (2.0 * w) + 0.5, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def logistic(u, w=3.0):
    """Default surrogate for thr.  Slope matched to smoothstep's, so k = 3/w."""
    return torch.sigmoid(3.0 * u / w)


def surrogate(u, w=3.0):
    return logistic(u, w) if SURROGATE == "logistic" else smoothstep(u, w)


def gate(u, v, table):
    th = torch.sigmoid(table)
    th = ste((th > 0.5).float(), th)
    return (th[:, 0] * (1 - u) * (1 - v) + th[:, 1] * (1 - u) * v
            + th[:, 2] * u * (1 - v) + th[:, 3] * u * v)


class LGN(nn.Module):
    """Constant width m*N_G, random fanin and fanout, parameter-free group-sum
    head.  Strictly layered: a{ell}/b{ell} index into layer ell-1 only."""

    def __init__(self, N_D, m, L=5, N_G=36, seed=0):
        super().__init__()
        self.m, self.L, self.N_LGN, self.N_G = m, L, m * N_G, N_G
        gen = torch.Generator().manual_seed(seed)
        self.tables = nn.ParameterList()
        for ell in range(L):
            src = N_D if ell == 0 else self.N_LGN
            self.register_buffer(f"a{ell}", torch.randint(0, src, (self.N_LGN,), generator=gen))
            self.register_buffer(f"b{ell}", torch.randint(0, src, (self.N_LGN,), generator=gen))
            self.tables.append(nn.Parameter(torch.randn(self.N_LGN, 4, generator=gen) * 0.8))

    def forward(self, z):
        for ell in range(self.L):
            z = gate(z[:, getattr(self, f"a{ell}")], z[:, getattr(self, f"b{ell}")],
                     self.tables[ell])
        return z.reshape(len(z), self.m, self.N_G).sum(2)


class ProgramNet(nn.Module):
    def __init__(self, N, n=None, r=1, m=2, L=5, N_G=36, lift="affine",
                 identity_rows=True, delta_frac=0.10, seed=0,
                 freeze_identity=False):
        super().__init__()
        n = N if n is None else n
        N_W = n + r
        self.N, self.n, self.r, self.m, self.lift = N, n, r, m, lift
        self.N_W = N_W

        W0 = torch.randn(n, N) / N**0.5
        if identity_rows:                       # needed for the a == b bit
            rows = min(n, N)
            W0[:rows] = torch.eye(N)[:rows]
            W0[rows:] *= 0.5
        self.W = nn.Parameter(W0)
        self.bias = nn.Parameter(torch.zeros(n))
        if freeze_identity and identity_rows:
            # Left learnable these rows drift and [h_i >= h_j] stops being the
            # state comparison it reads as.  Frozen, h_i = x_i.
            rows = min(n, N)
            wm = torch.ones_like(W0); wm[:rows] = 0.0
            bm = torch.ones(n); bm[:rows] = 0.0
            self.register_buffer("w_mask", wm)
            self.register_buffer("b_mask", bm)
            self.W.register_hook(lambda g: g * self.w_mask)
            self.bias.register_hook(lambda g: g * self.b_mask)
        self.beta_const = nn.Parameter(torch.zeros(r))

        const = set(range(n, N_W))
        pairs = [(i, j) for i in range(N_W) for j in range(N_W)
                 if i != j and not (i in const and j in const)]
        self.register_buffer("gi", torch.tensor([p[0] for p in pairs]))
        self.register_buffer("fi", torch.tensor([p[1] for p in pairs]))
        self.N_D = len(pairs)
        self.circuit = LGN(self.N_D, m, L=L, N_G=N_G, seed=seed)

        if lift in ("quadratic", "cubic"):
            qi = torch.triu_indices(N, N, offset=0)
            self.register_buffer("qi", qi[0]); self.register_buffer("qj", qi[1])
            self.N_phi = N + qi.shape[1]
        else:
            self.N_phi = N
        if lift == "cubic":
            # Degree 3 in one stage: Newton's increment is a degree-3 monomial.
            c3 = torch.combinations(torch.arange(N), r=3, with_replacement=True)
            self.register_buffer("ci", c3[:, 0]); self.register_buffer("cj", c3[:, 1])
            self.register_buffer("ck", c3[:, 2])
            self.N_phi = self.N_phi + c3.shape[0]
        self.M = nn.Parameter(torch.randn(m, N, self.N_phi) / self.N_phi**0.5)
        self.e = nn.Parameter(torch.zeros(m, N))

        self.wmode = "declared"       # | "rowwise" | "derived"
        self.register_buffer("beta", torch.tensor(2.0))
        self.register_buffer("delta", torch.tensor(0.1))
        self.register_buffer("tau_b", torch.tensor(1.0))
        self.register_buffer("score_sd", torch.tensor(1.0))
        self.delta_frac = delta_frac

    # switching law
    def wires(self, x):
        h = x @ self.W.T + self.bias
        return torch.cat([h, self.beta_const.expand(len(x), self.r)], 1)

    def diffs(self, x):
        h = self.wires(x)
        return h[:, self.gi] - h[:, self.fi]

    def bits(self, x):
        """thr_delta on the state differences h_i - h_j."""
        d = self.diffs(x)
        return ste((d >= -self.delta).float(),
                   surrogate(self.beta * (d + self.delta)))

    def scores(self, x):
        return self.circuit(self.bits(x))

    def weights(self, x):
        """onehot(argmax s), standardised softmax in the reverse pass.  Batch-
        coupled, so a training heuristic; weights_rowwise() is the clean one."""
        s = self.scores(x)
        hard = torch.zeros_like(s).scatter_(1, s.argmax(1, keepdim=True), 1.0)
        soft = torch.softmax((s - s.mean()) / (s.std() + 1e-6) / self.tau_b, 1)
        return ste(hard, soft)

    def weights_rowwise(self, x):
        """Batch-independent weights: per-row centering, scale from score_sd."""
        s = self.scores(x)
        hard = torch.zeros_like(s).scatter_(1, s.argmax(1, keepdim=True), 1.0)
        soft = torch.softmax((s - s.mean(1, keepdim=True))
                             / (self.score_sd + 1e-6) / self.tau_b, 1)
        return ste(hard, soft)

    def weights_derived(self, x, w_arg=3.0):
        """argmax derived from thr_0:  Delta_2 ; D ; thr_0 ; AND_{c!=b} ; iota.
        The 0.5 on the strict lower triangle breaks ties as torch.argmax does."""
        s = self.scores(x)
        d = s.unsqueeze(2) - s.unsqueeze(1)          # d[:, b, c] = s_b - s_c
        m = self.m
        strict = 0.5 * torch.tril(torch.ones(m, m, device=s.device), -1)
        u = d - strict                               # c < b needs s_b > s_c
        ge = ste((u >= 0).float(), surrogate(self.beta * u, w_arg))
        eye = torch.eye(m, device=s.device)
        return (ge * (1 - eye) + eye).prod(2)        # AND over c != b

    # branches
    def phi(self, u):
        """Lifted features, not normalised."""
        if self.lift == "affine":
            return u
        out = [u, u[:, self.qi] * u[:, self.qj]]
        if self.lift == "cubic":
            out.append(u[:, self.ci] * u[:, self.cj] * u[:, self.ck])
        return torch.cat(out, 1)

    def _w(self, x):
        """Dispatch on self.wmode."""
        return getattr(self, "weights" if self.wmode == "declared"
                       else f"weights_{self.wmode}")(x)

    def step(self, x, return_w=False):
        w = self._w(x)
        y = torch.stack([self.phi(x) @ self.M[b].T + self.e[b]
                         for b in range(self.m)], 1)
        out = x + (w.unsqueeze(-1) * y).sum(1)
        return (out, w) if return_w else out

    def forward(self, x0, T=1):
        x = x0
        for _ in range(T):
            x = self.step(x)
        return x

    def trajectory(self, x0, T):
        xs = [x0]
        for _ in range(T):
            xs.append(self.step(xs[-1]))
        return torch.cat(xs)

    def rho(self):
        """Spectral radius of I + A.  Ignores the lifted columns; see rho_local."""
        return torch.linalg.eigvals(self.M[:, :, :self.N] + torch.eye(self.N)).abs().amax(-1)

    def rho_local(self, x, n_samp=8):
        """max |eig| of the step's local Jacobian over n_samp sampled states."""
        idx = torch.randperm(len(x), device=x.device)[:n_samp]

        def f(u):
            ub = u.unsqueeze(0)
            # Hold the branch fixed: the step is piecewise polynomial, so its a.e.
            # Jacobian is the selected branch's.  d w/d x takes M to NaN.
            w = self._w(ub).detach()
            y = torch.stack([self.phi(ub) @ self.M[b].T + self.e[b]
                             for b in range(self.m)], 1)
            return (ub + (w.unsqueeze(-1) * y).sum(1)).squeeze(0)

        J = torch.stack([torch.autograd.functional.jacobian(f, x[i], create_graph=True)
                         for i in idx])
        return torch.linalg.eigvals(J).abs().amax(-1)

    @torch.no_grad()
    def free_projectors(self, x, w):
        """P_free per branch: the directions that branch's own inputs do not span."""
        out = []
        for b in range(self.m):
            # The lifted features, not the raw state.  COPY and Newton are
            # rank-deficient (see certify.py data), so those directions drift.
            Xb = self.phi(x[w[:, b] == 1])
            if len(Xb) < 2:
                out.append(torch.eye(self.N_phi)); continue
            _, S, V = torch.linalg.svd(Xb, full_matrices=True)
            rk = int((S > 1e-4 * S.max()).sum())
            Vf = V[rk:]
            out.append(Vf.T @ Vf if len(Vf) else torch.zeros(self.N_phi, self.N_phi))
        return out

    @torch.no_grad()
    def calibrate_(self, x):
        h = self.wires(x)
        self.beta_const.copy_(torch.quantile(h[:, :self.n], torch.linspace(0.25, 0.75, self.r)))
        sd = float(self.diffs(x).std()) + 1e-8
        self.beta.fill_(2.0 / sd)
        self.delta.fill_(self.delta_frac * sd)
        # score_sd depends on beta and delta, so it is set after them.
        self.score_sd.fill_(float(self.scores(x).std()) + 1e-8)



@torch.no_grad()
def solve_bodies_(net, X, Y):
    """Exact least-squares fit of the branch bodies, with the switch held fixed.
    e_b stays 0 and both penalties are skipped, since they act on M."""
    w = net._w(X)
    for b in range(net.m):
        rows = w[:, b] == 1
        if int(rows.sum()) <= 1:
            # An unassigned branch has no normal equations; zero it rather than
            # leaving a stale body, which makes branch collapse absorbing.
            net.M[b].zero_()
            net.e[b].zero_()
            continue
        F = net.phi(X[rows]).double()
        R = (Y[rows] - X[rows]).double()
        net.M[b].copy_(torch.linalg.lstsq(F, R).solution.T.float())
        net.e[b].zero_()


def train(net, X, Y, XS, T_max, labels=None, steps=1800, lr=0.01, ce_until=0.6,
          free_pen=1.0, rho_pen=1e-1, rho_ceil=1.0, rho_anneal=0.6,
          freeze_offset=True, refresh=50, log=None,
          solver="adam", solve_every=20, margin_pen=0.0, margin_kappa=2.0):
    """labels: true branch index per row; the CE term anneals to zero by ce_until.
    margin_pen: hinge on the top-2 score gap, label-free.
    rho_anneal: fraction of the run by which the rho penalty decays to zero."""
    if freeze_offset:
        net.e.requires_grad_(False)
    body = {id(net.M), id(net.e)}
    if solver == "altmin":
        rho_pen = free_pen = 0.0        # see solve_bodies_
        params = [p for p in net.parameters()
                  if p.requires_grad and id(p) not in body]
    else:
        params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    Pf = [torch.zeros(net.N_phi, net.N_phi) for _ in range(net.m)]
    best = (float("inf"), None)
    for s in range(steps):
        prog = s / steps
        if solver == "altmin" and s % solve_every == 0:
            solve_bodies_(net, X, Y)
        out, w = net.step(X, return_w=True)
        data = ((out - Y) ** 2).mean()
        if s % refresh == 0:
            Pf = net.free_projectors(X, w)
            # Refreshed like a BatchNorm running estimate, so it stays constant
            # within a step and the morphism remains batch-independent.
            with torch.no_grad():
                net.score_sd.fill_(float(net.scores(X).std()) + 1e-8)
        ramp = min(1.0, float(data.detach()) / 1e-3)
        rs = rho_pen if rho_anneal is None else rho_pen * max(0.0, 1 - prog / rho_anneal)
        # a non-affine lift needs the local Jacobian, not rho().
        rho_v = net.rho_local(X) if net.lift != "affine" else net.rho()
        loss = (data
                + rs * torch.relu(rho_v - rho_ceil).pow(2).sum()
                + ramp * free_pen * sum((net.M[b] @ Pf[b]).pow(2).sum()
                                     for b in range(net.m)))
        ce_on = labels is not None and prog < ce_until
        if ce_on or margin_pen > 0:
            sc = net.scores(X)
            if ce_on:
                loss = loss + (1 - prog / ce_until) * nn.functional.cross_entropy(sc, labels)
            if margin_pen > 0:
                gap = sc.topk(2, dim=1).values
                gap = gap[:, 0] - gap[:, 1]
                loss = loss + margin_pen * torch.relu(margin_kappa - gap).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()

        if s % 50 == 0 or s == steps - 1:
            if solver == "altmin":
                solve_bodies_(net, X, Y)
            with torch.no_grad():
                eq = ((net(X, T_max) - XS) ** 2).mean().item()
            if eq < best[0]:
                best = (eq, {k_: v.detach().clone() for k_, v in net.state_dict().items()})
            if log and s % log == 0:
                with torch.no_grad():
                    st = ((net.step(X) - Y) ** 2).mean().item()
                print(f"    {s:5d}  step {st:.3e}  equilibrium {eq:.3e}")
    if best[1] is not None:
        net.load_state_dict(best[1])
    # else: no snapshot had a finite equilibrium, so the final iterate stands.
    # eq < best[0] is False for nan, so inf reports a diverged rollout.
    return net, best[0]


# automatic task schedule

def active_growth(one, X0, T, q=0.99):
    """Norm growth on active transitions only, i.e. rows the program moved."""
    x, ratios = X0, []
    for _ in range(T):
        xn = one(x)
        moved = (xn - x).abs().amax(1) > 1e-6
        if moved.any():
            ratios.append(xn[moved].norm(dim=1) / x[moved].norm(dim=1).clamp_min(1e-9))
        x = xn
    return torch.cat(ratios).quantile(q).item()


def auto_schedule(one, X0, T):
    """(rho_ceil, reachable) read off the program's own data."""
    ag = active_growth(one, X0, T)
    return (1.0, False) if ag <= 1.05 else (ag * 1.05, True)


# tasks

def _iterate(one, x, n_steps):
    for _ in range(n_steps):
        x = one(x)
    return x


def _reach(one, X0, depth):
    """Every state the program visits from X0, not just the states it starts from."""
    states, x = [X0], X0
    for _ in range(depth):
        x = one(x)
        states.append(x)
    return torch.cat(states)


def task_copy(L=4, n=1750, reachable=True):
    """Copy by addressing.

        state = [p_0..p_{L-1}, t_0..t_{L-1}]   p one-hot write head, t the tape
        halt iff  p_{L-1} >= 0.5               -> no-op
        active                                 -> p <- shift(p) ; t += p (t_0 - t)
    """
    S = torch.zeros(L, L)
    for j in range(L - 1):
        S[j + 1, j] = 1

    def one(z):
        p, t = z[:, :L], z[:, L:]
        halt = (p[:, L - 1] >= 0.5).unsqueeze(1).float()
        pn = p @ S.T
        nxt = torch.cat([pn, t + pn * (t[:, :1] - t)], 1)
        return halt * z + (1 - halt) * nxt

    n0 = max(1, n // (L + 1)) if reachable else n
    p = torch.eye(L)[torch.randint(0, L, (n0,))]
    X0 = torch.cat([p, torch.randn(n0, L) * 2], 1)
    X = _reach(one, X0, L) if reachable else X0
    return dict(X=X, Y=one(X), XS=_iterate(one, X, L), N=2 * L, m=2, T=L + 1,
                labels=(X[:, L - 1] >= 0.5).long(), one=one, lift="quadratic")


def task_fibonacci(hi=5, n=1500, reachable=True):
    """Fibonacci with a scalar counter; lim is an input, not a dimension.

        state = [c, k, lim, a, b]    c = 1.0 constant, k = steps taken
        halt iff  k >= lim           -> no-op
        active                       -> k += c ; a += -a + b ; b += a
    """
    def one(z):
        c, k, lim, a, b = [z[:, i] for i in range(5)]
        halt = (k >= lim).to(z.dtype).unsqueeze(1)
        nxt = torch.stack([c, k + c, lim, b, a + b], 1)
        return halt * z + (1 - halt) * nxt

    T = hi + 1
    n0 = max(1, n // T) if reachable else n
    g = torch.Generator().manual_seed(0)
    X0 = torch.stack([torch.ones(n0),
                      torch.randint(0, hi + 1, (n0,), generator=g).float(),
                      torch.randint(1, hi + 1, (n0,), generator=g).float(),
                      torch.randn(n0, generator=g) * 1.5,
                      torch.randn(n0, generator=g) * 1.5], 1)
    X = _reach(one, X0, T) if reachable else X0
    return dict(X=X, Y=one(X), XS=_iterate(one, X, T), N=5, m=2, T=T,
                labels=(X[:, 1] >= X[:, 2]).long(), one=one)


def task_gcd(hi=8, n=1750, T=14, reachable=True):
    def one(z):
        a, b = z[:, 0], z[:, 1]
        return torch.stack([a - (a > b).float() * b, b - (b > a).float() * a], 1)

    depth = 6
    n0 = max(1, n // (depth + 1)) if reachable else n
    X0 = torch.randint(1, hi + 1, (n0, 2)).float()
    X = _reach(one, X0, depth) if reachable else X0
    a, b = X[:, 0], X[:, 1]
    # n_wires defaults to N=2, so every row of W is identity-pinned.  D takes
    # ordered pairs, so a - b and b - a are both present and AND gives a == b.
    return dict(X=X, Y=one(X), XS=_iterate(one, X, T), N=2, m=3, T=T,
                labels=torch.where(a > b, 0, torch.where(b > a, 1, 2)), one=one)


def task_newton(hi=5, n=1500, reachable=True):
    """Newton reciprocal, run a counted number of times.

        state = [c, k, lim, d, y]    c = 1.0 constant, k = steps taken
        halt iff  k >= lim           -> no-op
        active                       -> k += c ; y += y - d y^2

    Monotone only for y0 < 1/d, hence d in [0.6, 1.0] and y0 in [0.3, 0.9].
    """
    def one(z):
        c, k, lim, d, y = [z[:, i] for i in range(5)]
        halt = (k >= lim).to(z.dtype).unsqueeze(1)
        nxt = torch.stack([c, k + c, lim, d, y + y - d * y * y], 1)
        return halt * z + (1 - halt) * nxt

    T = hi + 1
    n0 = max(1, n // T) if reachable else n
    g = torch.Generator().manual_seed(0)
    X0 = torch.stack([torch.ones(n0),
                      torch.randint(0, hi + 1, (n0,), generator=g).float(),
                      torch.randint(1, hi + 1, (n0,), generator=g).float(),
                      0.6 + 0.4 * torch.rand(n0, generator=g),   # d in [0.6, 1]
                      0.3 + 0.6 * torch.rand(n0, generator=g)], 1)  # y0 < 1/d
    X = _reach(one, X0, T) if reachable else X0
    return dict(X=X, Y=one(X), XS=_iterate(one, X, T), N=5, m=2, T=T,
                labels=(X[:, 1] >= X[:, 2]).long(), one=one, lift="cubic")


TASKS = dict(copy=task_copy, fibonacci=task_fibonacci, gcd=task_gcd,
             newton=task_newton)


if __name__ == "__main__":
    import sys, time
    name = sys.argv[1] if len(sys.argv) > 1 else "copy"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 1800
    torch.manual_seed(0)
    probe = TASKS[name](reachable=False)
    rho_ceil, reachable = auto_schedule(probe["one"], probe["X"], probe["T"])
    t = TASKS[name](reachable=reachable)
    net = ProgramNet(N=t["N"], n=t.get("n_wires", t["N"]), r=1, m=t["m"], L=5,
                     N_G=36, lift=t.get("lift", "affine"))
    print(f"{name}:  N={t['N']}  m={t['m']}  N_D={net.N_D}  T={t['T']}  "
          f"params={sum(p.numel() for p in net.parameters()):,}")
    print(f"  auto schedule: rho_ceil={rho_ceil:.4f}  reachable={reachable}  "
          f"rows={len(t['X'])}")
    net.calibrate_(t["X"])
    t0 = time.time()
    net, eq = train(net, t["X"], t["Y"], t["XS"], t["T"], labels=t["labels"],
                    steps=steps, rho_ceil=rho_ceil, rho_anneal=None, log=steps // 3)
    with torch.no_grad():
        acc = float((net._w(t["X"]).argmax(1) == t["labels"]).float().mean())
        st = ((net.step(t["X"]) - t["Y"]) ** 2).mean().item()
    print(f"\n  equilibrium MSE {eq:.3e}   step MSE {st:.3e}   "
          f"switch accuracy {acc:.4f}   ({time.time()-t0:.0f}s)")
    with torch.no_grad():
        for b in range(net.m):
            A = net.M[b][:, :net.N]
            print(f"  branch {b}: ||A|| {float(A.norm()):.3f}")
