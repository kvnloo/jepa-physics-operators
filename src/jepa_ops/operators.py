"""Reference operators for the JEPA operator study.

Every operator here is a small NumPy/SciPy reference that runs offline on a
CPU. TPU, GPU and FP32 runs in the paper were checked against these functions.
Several operators also accept ``fractions.Fraction`` inputs (through NumPy
object arrays or plain lists), so ``jepa_ops.theorems`` can check the
counterexamples in exact rational arithmetic.

Optional accelerator sketches (``*_jax`` and ``*_torch``) import their
framework lazily. They are not required for the tests or the audit.

Sections
--------
1. FES-JEPA equivariant local map
2. FES-Moment centered covariance and pair readout
3. Action-Bellman scan, Naive Feynman-Kac, forward propagation
4. Mori-Zwanzig memory identity and thin-QR regularized CCA
5. Contact-Cycle cyclic monotonicity: Karp and Bellman-Ford
6. Third-order Chen signature scan
7. Absorbing-chain first exit
8. Persistent KL-DRO dual
9. Sym^3 four-view cubic tomography
10. Small exact fixtures shared with the theorems (defensive IS, LCP, e-value)
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp

__all__ = [
    "spatial_softmax",
    "fes_local_map",
    "fes_moments",
    "pair_readout",
    "build_ring20_mdp",
    "optimism_gap",
    "action_bellman_scan",
    "naive_feynman_kac_scan",
    "forward_propagate_policy",
    "simulate_coupled_linear_system",
    "mori_zwanzig_reconstruct",
    "thin_qr_regularized_cca",
    "cycle_weight_matrix",
    "karp_max_cycle_mean",
    "bellman_ford_positive_cycle",
    "signature3",
    "signature3_scan",
    "chen_product",
    "absorbing_first_exit",
    "kl_dro_worst_case",
    "persistent_kl_dro",
    "MONO3",
    "C27",
    "P_AX",
    "P_RED",
    "P_CANON_OBL",
    "sym3_rows",
    "view_from_normal",
    "random_view",
    "cubic_moments",
    "view_cubic_moments",
    "tomography_design",
    "reconstruct_cubic_moments",
    "defensive_proposal",
    "lcp_two_port",
    "mixture_evalue",
]


# ---------------------------------------------------------------------------
# 1. FES-JEPA equivariant local map
# ---------------------------------------------------------------------------


def spatial_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Softmax over the last two (H, W) axes."""
    z = np.asarray(logits, dtype=np.float64) / temperature
    flat = z.reshape(z.shape[:-2] + (-1,))
    flat = np.exp(flat - logsumexp(flat, axis=-1, keepdims=True))
    return flat.reshape(z.shape)


def fes_local_map(heatmap: np.ndarray, radius: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Equivariant local map: (soft-argmax centroid, zero-padded local window).

    ``heatmap`` is a non-negative (H, W) array. The window is centered on the
    hard argmax. Translating the input by an integer shift that keeps the
    support inside the frame translates the centroid by the same shift and
    leaves the window unchanged (translation equivariance and invariance).
    """
    h = np.asarray(heatmap, dtype=np.float64)
    H, W = h.shape
    mass = h.sum()
    if mass <= 0:
        raise ValueError("heatmap must have positive mass")
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    centroid = np.array([(h * rr).sum() / mass, (h * cc).sum() / mass])
    r0, c0 = np.unravel_index(int(np.argmax(h)), h.shape)
    padded = np.pad(h, radius)
    window = padded[r0 : r0 + 2 * radius + 1, c0 : c0 + 2 * radius + 1].copy()
    return centroid, window


# ---------------------------------------------------------------------------
# 2. FES-Moment centered covariance and pair readout
# ---------------------------------------------------------------------------


def fes_moments(points: Sequence[Sequence], weights: Optional[Sequence] = None):
    """Mass, mean and centered (population) covariance of a weighted 2-D point set.

    Works for floats and for ``Fraction`` entries; the exact path returns
    nested lists of ``Fraction``.
    """
    pts = [tuple(p) for p in points]
    exact = any(isinstance(v, Fraction) for p in pts for v in p)
    one = Fraction(1) if exact else 1.0
    if weights is None:
        weights = [one] * len(pts)
    mass = sum(weights, 0 * one)
    mean = [sum(w * p[k] for w, p in zip(weights, pts)) / mass for k in range(2)]
    cov = [
        [sum(w * (p[i] - mean[i]) * (p[j] - mean[j]) for w, p in zip(weights, pts)) / mass for j in range(2)]
        for i in range(2)
    ]
    return mass, mean, cov


def pair_readout(mean: Sequence[float], cov: Sequence[Sequence[float]]) -> Tuple[np.ndarray, np.ndarray]:
    """Recover an unordered equal-mass pair {a, b} from its first two moments.

    For two equal-mass points, mean = (a + b)/2 and cov = (a - b)(a - b)^T / 4,
    so a - b = 2 sqrt(lambda_max) v_max. The pair is returned in lexicographic
    order, which removes the sign ambiguity of the eigenvector.
    """
    m = np.asarray(mean, dtype=np.float64)
    S = np.asarray(cov, dtype=np.float64)
    evals, evecs = np.linalg.eigh(S)
    half = math.sqrt(max(float(evals[-1]), 0.0)) * evecs[:, -1]
    a, b = m + half, m - half
    return (a, b) if tuple(a) <= tuple(b) else (b, a)


# ---------------------------------------------------------------------------
# 3. Action-Bellman scan vs Naive Feynman-Kac
# ---------------------------------------------------------------------------


def build_ring20_mdp(
    p_fail: float = 0.15,
    terminal_unreached: float = 20.0,
    terminal_fail: float = 100.0,
    step_cost: float = 1.0,
) -> Dict[str, object]:
    """20-cell ring with an absorbing FAIL state (index 20).

    Start 0, goal 8 (absorbing, zero cost). Action 0 = +1 (short route through
    the risky cells 1..7), action 1 = -1 (12-step safe route). Entering a risky
    cell fails with probability ``p_fail``.
    """
    n_states, goal, fail = 21, 8, 20
    risky = set(range(1, 8))
    P = np.zeros((2, n_states, n_states))
    C = np.full((2, n_states), step_cost)
    for s in range(20):
        if s == goal:
            P[:, s, goal] = 1.0
            C[:, s] = 0.0
            continue
        for a, delta in enumerate((+1, -1)):
            nxt = (s + delta) % 20
            if nxt in risky and p_fail > 0.0:
                P[a, s, nxt] = 1.0 - p_fail
                P[a, s, fail] = p_fail
            else:
                P[a, s, nxt] = 1.0
    P[:, fail, fail] = 1.0
    C[:, fail] = 0.0
    V_term = np.full(n_states, terminal_unreached)
    V_term[goal] = 0.0
    V_term[fail] = terminal_fail
    mu = np.full((2, n_states), 0.5)
    return {"P": P, "C": C, "V_term": V_term, "mu": mu, "start": 0, "goal": goal, "fail": fail}


def optimism_gap(P: np.ndarray, V_next: np.ndarray, lam: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Exact optimism gap delta = E_P[V] + lam log E_P[exp(-V/lam)] >= 0.

    Returns (delta, Var_P[V] / (2 lam)); the second term is the small-variance
    approximation. P: [A, S, S], V_next: [S].
    """
    ev = np.einsum("aij,j->ai", P, V_next)
    ev2 = np.einsum("aij,j->ai", P, V_next * V_next)
    var_v = np.maximum(0.0, ev2 - ev * ev)
    v_shift = np.min(V_next)
    e_exp = np.einsum("aij,j->ai", P, np.exp(-(V_next - v_shift) / lam))
    log_e_exp = -v_shift / lam + np.log(np.maximum(e_exp, 1e-300))
    return ev + lam * log_e_exp, var_v / (2.0 * lam)


def action_bellman_scan(
    P: np.ndarray, C: np.ndarray, V_term: np.ndarray, mu: np.ndarray, horizon: int = 16, lam: float = 1.0
) -> Dict[str, np.ndarray]:
    """Backward Action-Bellman (log-sum-exp over actions, expectation over next states).

    Q_t = C + P V_{t+1};  V_t = -lam log sum_a mu exp(-Q_t / lam);
    pi_t = mu exp((V_t - Q_t) / lam).
    """
    A, S, _ = P.shape
    log_mu = np.log(np.maximum(mu, 1e-300))
    V = np.zeros((horizon + 1, S))
    pi = np.zeros((horizon, A, S))
    delta = np.zeros((horizon, A, S))
    V[horizon] = V_term
    for t in range(horizon - 1, -1, -1):
        Q = C + np.einsum("aij,j->ai", P, V[t + 1])
        V[t] = -lam * logsumexp(log_mu - Q / lam, axis=0)
        p = np.exp(log_mu + (V[t][None, :] - Q) / lam)
        pi[t] = p / p.sum(axis=0, keepdims=True)
        delta[t] = optimism_gap(P, V[t + 1], lam)[0]
    return {"V_hist": V, "pi_hist": pi, "delta_hist": delta}


def naive_feynman_kac_scan(
    P: np.ndarray, C: np.ndarray, V_term: np.ndarray, mu: np.ndarray, horizon: int = 16, lam: float = 1.0
) -> Dict[str, np.ndarray]:
    """Naive Feynman-Kac: one linear tilt of the joint action-transition kernel.

    psi_t = sum_a mu exp(-C/lam) P psi_{t+1}, V_t = -lam log psi_t. This
    averages exp(-V/lam) over next states, which is optimistic about risk
    (Jensen), and gives the "dreamed" value.
    """
    A, S, _ = P.shape
    log_mu = np.log(np.maximum(mu, 1e-300))
    with np.errstate(divide="ignore"):
        log_P = np.where(P > 0.0, np.log(np.maximum(P, 1e-300)), -np.inf)
    log_psi = np.zeros((horizon + 1, S))
    pi = np.zeros((horizon, A, S))
    log_psi[horizon] = -V_term / lam
    for t in range(horizon - 1, -1, -1):
        log_e_psi = logsumexp(log_P + log_psi[t + 1][None, None, :], axis=2)
        log_a = log_mu - (C - lam * log_e_psi) / lam
        log_psi[t] = logsumexp(log_a, axis=0)
        p = np.exp(log_a - log_psi[t][None, :])
        pi[t] = p / p.sum(axis=0, keepdims=True)
    return {"V_hist": -lam * log_psi, "pi_hist": pi}


def forward_propagate_policy(
    P: np.ndarray, C: np.ndarray, V_term: np.ndarray, mu: np.ndarray, pi_hist: np.ndarray, start: int, lam: float = 1.0
) -> Dict[str, object]:
    """Exact forward state distribution under a time-varying policy.

    For Action-Bellman, ``total_regularized_cost`` equals V_0(start).
    """
    H, A, S = pi_hist.shape
    d = np.zeros((H + 1, S))
    d[0, start] = 1.0
    running = kl = 0.0
    for t in range(H):
        pt = pi_hist[t]
        running += float(np.sum(d[t][None, :] * pt * C))
        with np.errstate(divide="ignore", invalid="ignore"):
            kl_term = np.where(pt > 0.0, pt * np.log(np.maximum(pt / np.maximum(mu, 1e-300), 1e-300)), 0.0)
        kl += float(lam * np.sum(d[t][None, :] * kl_term))
        d[t + 1] = d[t] @ np.einsum("as,asj->sj", pt, P)
    term = float(d[H] @ V_term)
    return {
        "d_hist": d,
        "total_physical_cost": running + term,
        "total_regularized_cost": running + kl + term,
    }


def action_bellman_scan_jax(P, C, V_term, mu, horizon: int = 16, lam: float = 1.0):  # pragma: no cover
    """Sketch of the same backward scan as a ``jax.lax.scan`` (optional dependency)."""
    import jax
    import jax.numpy as jnp

    log_mu = jnp.log(mu)

    def step(V_next, _):
        Q = C + jnp.einsum("aij,j->ai", P, V_next)
        V = -lam * jax.nn.logsumexp(log_mu - Q / lam, axis=0)
        return V, jnp.exp(log_mu + (V[None] - Q) / lam)

    V0, pis = jax.lax.scan(step, jnp.asarray(V_term), None, length=horizon)
    return V0, pis[::-1]


# ---------------------------------------------------------------------------
# 4. Mori-Zwanzig memory identity and thin-QR CCA
# ---------------------------------------------------------------------------


def simulate_coupled_linear_system(A, B, C, D, E, F, x0, y0, U):
    """x_{t+1} = A x + B u + C y;  y_{t+1} = D y + E x + F u."""
    T = U.shape[0]
    X = np.zeros((T + 1, x0.shape[0]))
    Y = np.zeros((T + 1, y0.shape[0]))
    X[0], Y[0] = x0, y0
    for t in range(T):
        X[t + 1] = A @ X[t] + B @ U[t] + C @ Y[t]
        Y[t + 1] = D @ Y[t] + E @ X[t] + F @ U[t]
    return X, Y


def mori_zwanzig_reconstruct(A, B, C, D, E, F, X, y0, U, max_history: Optional[int] = None):
    """Exact discrete Mori-Zwanzig identity for the resolved variable x.

    x_{t+1} = A x_t + B u_t + C D^t y_0 + sum_{k<t} C D^k (E x_{t-1-k} + F u_{t-1-k}).
    Returns the predictions for t = 0..T-1 and the kernel norms ||C D^k [E, F]||_2.
    """
    T = U.shape[0]
    EF = np.concatenate([E, F], axis=1)
    D_pow = [np.eye(D.shape[0])]
    for _ in range(T):
        D_pow.append(D_pow[-1] @ D)
    norms = np.array([np.linalg.norm(C @ D_pow[k] @ EF, ord=2) for k in range(T)])
    pred = np.zeros((T, X.shape[1]))
    for t in range(T):
        p = A @ X[t] + B @ U[t] + C @ D_pow[t] @ y0
        for k in range(t if max_history is None else min(t, max_history)):
            p = p + (C @ D_pow[k]) @ (E @ X[t - 1 - k] + F @ U[t - 1 - k])
        pred[t] = p
    return pred, norms


def thin_qr_regularized_cca(X: np.ndarray, Y: np.ndarray, reg: float = 1e-3, dtype=np.float64) -> Dict[str, object]:
    """Regularized CCA through thin QR of [Xc; sqrt(reg) I], without forming covariances.

    The whole computation stays in ``dtype``, so a float32 call is a real FP32
    run. The residual sum of squares is computed directly and so is never
    negative.
    """
    X = np.asarray(X, dtype=dtype)
    Y = np.asarray(Y, dtype=dtype)
    N, p = X.shape
    q = Y.shape[1]
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    sr = np.sqrt(dtype(reg))
    Qx, _ = np.linalg.qr(np.vstack([Xc, sr * np.eye(p, dtype=dtype)]), mode="reduced")
    Qy, _ = np.linalg.qr(np.vstack([Yc, sr * np.eye(q, dtype=dtype)]), mode="reduced")
    Qx_top, Qy_top = Qx[:N], Qy[:N]
    svals = np.linalg.svd(Qx_top.T @ Qy_top, compute_uv=False)
    resid = Yc - Qx_top @ (Qx_top.T @ Yc)
    return {"svals": svals, "rss_y_given_x": float(np.sum(resid * resid, dtype=dtype))}


# ---------------------------------------------------------------------------
# 5. Contact-Cycle cyclic monotonicity
# ---------------------------------------------------------------------------


def cycle_weight_matrix(g: Sequence[Sequence], x: Sequence[Sequence]) -> List[List]:
    """W_ij = g_i . (x_j - x_i).

    By Rockafellar, the pairs (x_i, g_i) come from the gradient of a single
    convex potential iff every cycle has total weight <= 0. Works for floats
    and for Fractions.
    """
    n = len(x)
    return [[sum(gi * (xj - xi) for gi, xi, xj in zip(g[i], x[i], x[j])) for j in range(n)] for i in range(n)]


def karp_max_cycle_mean(W: Sequence[Sequence], self_loops: bool = False):
    """Karp's maximum cycle mean on a complete digraph with weights W.

    Exact when W holds Fractions. Uses O(n^3) pure-Python arithmetic.
    """
    n = len(W)
    neg = None
    D = [[neg] * n for _ in range(n + 1)]
    D[0] = [W[0][0] * 0] * n
    for k in range(1, n + 1):
        for v in range(n):
            best = neg
            for u in range(n):
                if (u == v and not self_loops) or D[k - 1][u] is None:
                    continue
                cand = D[k - 1][u] + W[u][v]
                if best is None or cand > best:
                    best = cand
            D[k][v] = best
    lam = None
    for v in range(n):
        if D[n][v] is None:
            continue
        worst = None
        for k in range(n):
            if D[k][v] is None:
                continue
            val = (D[n][v] - D[k][v]) / (n - k)
            if worst is None or val < worst:
                worst = val
        if worst is not None and (lam is None or worst > lam):
            lam = worst
    return lam


def bellman_ford_positive_cycle(W: Sequence[Sequence], tol: float = 0.0) -> Optional[List[int]]:
    """Return a positive-weight cycle (list of nodes) in W, or None.

    This runs Bellman-Ford on -W from a virtual source. ``tol`` guards float
    noise and should be 0 for Fractions.
    """
    n = len(W)
    dist = [W[0][0] * 0] * n
    pred = [-1] * n
    last = -1
    for _ in range(n):
        last = -1
        for u in range(n):
            for v in range(n):
                if u == v:
                    continue
                cand = dist[u] - W[u][v]
                if cand < dist[v] - tol:
                    dist[v] = cand
                    pred[v] = u
                    last = v
        if last == -1:
            return None
    v = last
    for _ in range(n):
        v = pred[v]
    cycle, u = [v], pred[v]
    while u != v:
        cycle.append(u)
        u = pred[u]
    cycle.reverse()
    return cycle


# ---------------------------------------------------------------------------
# 6. Third-order Chen signature
# ---------------------------------------------------------------------------


def _zero_sig(d: int, exact: bool):
    z = Fraction(0) if exact else 0.0
    S1 = np.full((d,), z, dtype=object if exact else np.float64)
    S2 = np.full((d, d), z, dtype=object if exact else np.float64)
    S3 = np.full((d, d, d), z, dtype=object if exact else np.float64)
    return S1, S2, S3


def signature3(increments: Sequence[Sequence], exact: Optional[bool] = None):
    """Truncated (level <= 3) signature of a piecewise-linear path.

    For each linear increment a:
      S3 += S2 (x) a + 1/2 S1 (x) a (x) a + 1/6 a (x) a (x) a
      S2 += S1 (x) a + 1/2 a (x) a
      S1 += a
    Exact when ``exact`` is true (Fractions in object arrays).
    """
    inc = [tuple(a) for a in increments]
    d = len(inc[0])
    if exact is None:
        exact = any(isinstance(v, Fraction) for a in inc for v in a)
    half = Fraction(1, 2) if exact else 0.5
    sixth = Fraction(1, 6) if exact else 1.0 / 6.0
    S1, S2, S3 = _zero_sig(d, exact)
    for a in inc:
        av = np.array([Fraction(v) for v in a], dtype=object) if exact else np.asarray(a, dtype=np.float64)
        aa = np.multiply.outer(av, av)
        S3 = S3 + np.multiply.outer(S2, av) + half * np.multiply.outer(np.multiply.outer(S1, av), av) + sixth * np.multiply.outer(aa, av)
        S2 = S2 + np.multiply.outer(S1, av) + half * aa
        S1 = S1 + av
    return S1, S2, S3


def chen_product(A, B):
    """Chen identity: the signature of a concatenated path, truncated at level 3."""
    A1, A2, A3 = A
    B1, B2, B3 = B
    return (
        A1 + B1,
        A2 + np.multiply.outer(A1, B1) + B2,
        A3 + np.multiply.outer(A2, B1) + np.multiply.outer(A1, B2) + B3,
    )


def signature3_scan(increments: np.ndarray):
    """Prefix signatures (FP64) for every t. Returns S1 [T,d], S2 [T,d,d], S3 [T,d,d,d]."""
    inc = np.asarray(increments, dtype=np.float64)
    T, d = inc.shape
    out1, out2, out3 = np.zeros((T, d)), np.zeros((T, d, d)), np.zeros((T, d, d, d))
    S1, S2, S3 = _zero_sig(d, False)
    for t in range(T):
        seg = signature3([inc[t]], exact=False)
        S1, S2, S3 = chen_product((S1, S2, S3), seg)
        out1[t], out2[t], out3[t] = S1, S2, S3
    return out1, out2, out3


def signature3_torch(increments):  # pragma: no cover
    """Sketch of the batched level-3 signature recurrence in PyTorch (optional dependency)."""
    import torch

    B, T, d = increments.shape
    S1 = increments.new_zeros(B, d)
    S2 = increments.new_zeros(B, d, d)
    S3 = increments.new_zeros(B, d, d, d)
    for t in range(T):
        a = increments[:, t]
        aa = torch.einsum("bi,bj->bij", a, a)
        S3 = S3 + torch.einsum("bij,bk->bijk", S2, a) + 0.5 * torch.einsum("bi,bjk->bijk", S1, aa) + torch.einsum("bij,bk->bijk", aa, a) / 6
        S2 = S2 + torch.einsum("bi,bj->bij", S1, a) + 0.5 * aa
        S1 = S1 + a
    return S1, S2, S3


# ---------------------------------------------------------------------------
# 7. Absorbing-chain first exit
# ---------------------------------------------------------------------------


def absorbing_first_exit(Q, B, horizon: int, z: float = 0.5) -> Dict[str, object]:
    """First-exit law F_t = Q^{t-1} B, t = 1..H, with conservation and generating-function checks.

    Q: [n, n] transient block, B: [n, k] exit block; rows of [Q | B] sum to 1.
    If Q and B are object arrays of Fractions, F and the conservation check are
    exact. The generating-function check z (I - zQ)^{-1} B is always FP64.
    """
    Q = np.asarray(Q)
    B = np.asarray(B)
    n = Q.shape[0]
    exact = Q.dtype == object
    A = np.identity(n, dtype=object) if exact else np.eye(n)
    if exact:
        A = np.array([[Fraction(int(i == j)) for j in range(n)] for i in range(n)], dtype=object)
    F = []
    for _ in range(horizon):
        F.append(A @ B)
        A = A @ Q
    F = np.array(F, dtype=object if exact else np.float64)
    survival = A.sum(axis=1)
    conservation = survival + F.sum(axis=(0, 2))
    Qf = Q.astype(np.float64)
    Bf = B.astype(np.float64)
    gf_closed = z * np.linalg.solve(np.eye(n) - z * Qf, Bf)
    gf_series = sum(z ** (t + 1) * F[t].astype(np.float64) for t in range(horizon))
    tail = np.linalg.matrix_power(z * Qf, horizon) @ gf_closed
    return {
        "F": F,
        "survival": survival,
        "conservation": conservation,
        "gf_err": float(np.max(np.abs(gf_closed - (gf_series + tail)))),
    }


# ---------------------------------------------------------------------------
# 8. Persistent KL-DRO dual
# ---------------------------------------------------------------------------


def kl_dro_worst_case(p: Sequence[float], C: Sequence[float], rho: float, n_bisect: int = 200) -> Dict[str, object]:
    """sup { E_q C : KL(q || p) <= rho } through the dual inf_eta eta*rho + eta log E_p exp(C/eta).

    Boundary cases are closed-form: rho = 0 gives the nominal value, constant
    C gives c_max, and saturation (rho >= -log p(argmax C)) gives c_max with q
    on the argmax set. Otherwise this bisects on log eta for KL(q_eta || p) = rho.
    """
    p = np.asarray(p, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    supp = p > 0
    c_max = float(C[supp].max())
    c_min = float(C[supp].min())
    nominal = float(p @ C)
    if rho <= 0:
        return {"value": nominal, "q": p.copy(), "eta": math.inf, "regime": "nominal"}
    if c_max - c_min < 1e-15:
        return {"value": c_max, "q": p.copy(), "eta": math.inf, "regime": "constant"}
    top = supp & (C >= c_max - 1e-15)
    p_top = float(p[top].sum())
    if rho >= -math.log(p_top):
        q = np.where(top, p / p_top, 0.0)
        return {"value": c_max, "q": q, "eta": 0.0, "regime": "saturated"}
    logp = np.log(np.where(supp, p, 1.0))

    def tilt(eta):
        s = np.where(supp, logp + (C - c_max) / eta, -np.inf)
        lse = logsumexp(s)
        q = np.where(supp, np.exp(s - lse), 0.0)
        kl = float(np.sum(np.where(supp, q * (s - lse - logp), 0.0)))
        return q, kl, c_max + eta * (rho + lse)

    span = c_max - c_min
    lo, hi = math.log(span) - 18.0, math.log(span) + 18.0
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        _, kl, _ = tilt(math.exp(mid))
        if kl > rho:
            lo = mid
        else:
            hi = mid
    eta = math.exp(0.5 * (lo + hi))
    q, kl, dual = tilt(eta)
    return {"value": float(q @ C), "dual": float(dual), "q": q, "eta": eta, "kl": kl, "regime": "interior"}


def persistent_kl_dro(prior: Sequence[float], episode_costs: Sequence[float], rho: float) -> float:
    """Persistent ("frozen world") DRO: one adversarial reweighting of the world prior per episode.

    ``episode_costs[w]`` is the total cost of the episode if world w is drawn.
    This differs from a rectangular, per-step adversary, which can re-tilt at
    every step.
    """
    return kl_dro_worst_case(prior, episode_costs, rho)["value"]


# ---------------------------------------------------------------------------
# 9. Sym^3 four-view cubic tomography
# ---------------------------------------------------------------------------

MONO3: List[Tuple[int, int, int]] = [(i, j, 3 - i - j) for i in range(3, -1, -1) for j in range(3 - i, -1, -1)]
_R = 1.0 / math.sqrt(2.0)
P_AX = np.array([[[1, 0, 0], [0, 1, 0]], [[0, 1, 0], [0, 0, 1]], [[0, 0, 1], [1, 0, 0]]], dtype=np.float64)
P_RED = np.array([[_R, _R, 0], [-_R, _R, 0]], dtype=np.float64)
P_CANON_OBL = np.array([[_R, _R, 0], [0, 0, 1]], dtype=np.float64)  # u = (x+y)/sqrt2, v = z

C27 = np.zeros((27, 10))
for _n, _abc in enumerate(itertools.product(range(3), repeat=3)):
    C27[_n, MONO3.index(tuple(_abc.count(k) for k in range(3)))] = 1.0


def sym3_rows(P: np.ndarray) -> np.ndarray:
    """4 x 10 map from 3-D cubic moments to the 2-D cubic moments of view P (rows p, q).

    Row l (l = 3, 2, 1, 0) gives E[u^l v^(3-l)] with u = p.x and v = q.x.
    """
    p, q = np.asarray(P[0], dtype=np.float64), np.asarray(P[1], dtype=np.float64)
    rows = []
    for l in (3, 2, 1, 0):
        vs = [p] * l + [q] * (3 - l)
        rows.append(np.einsum("i,j,k->ijk", *vs).reshape(27) @ C27)
    return np.array(rows)


def view_from_normal(n: np.ndarray, roll: float) -> np.ndarray:
    """Orthographic view (2 x 3) with viewing direction ``n`` and in-plane roll."""
    n = np.asarray(n, dtype=np.float64)
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    p0 = a - n * (a @ n)
    p0 /= np.linalg.norm(p0)
    q0 = np.cross(n, p0)
    p = math.cos(roll) * p0 + math.sin(roll) * q0
    return np.stack([p, np.cross(n, p)])


def random_view(rng: np.random.Generator) -> np.ndarray:
    return view_from_normal(rng.standard_normal(3), rng.uniform(0, 2 * math.pi))


def cubic_moments(points: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Centered third moments E[x^i y^j z^k] in MONO3 order."""
    X = np.asarray(points, dtype=np.float64)
    w = np.full(len(X), 1.0 / len(X)) if weights is None else np.asarray(weights, dtype=np.float64) / np.sum(weights)
    Xc = X - w @ X
    return np.array([w @ (Xc[:, 0] ** i * Xc[:, 1] ** j * Xc[:, 2] ** k) for i, j, k in MONO3])


def view_cubic_moments(points: np.ndarray, P: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """2-D cubic moments of the projected cloud, computed straight from the projected points."""
    X = np.asarray(points, dtype=np.float64)
    w = np.full(len(X), 1.0 / len(X)) if weights is None else np.asarray(weights, dtype=np.float64) / np.sum(weights)
    UV = (X - w @ X) @ np.asarray(P, dtype=np.float64).T
    return np.array([w @ (UV[:, 0] ** l * UV[:, 1] ** (3 - l)) for l in (3, 2, 1, 0)])


def tomography_design(views: Sequence[np.ndarray]) -> np.ndarray:
    return np.vstack([sym3_rows(P) for P in views])


def reconstruct_cubic_moments(views: Sequence[np.ndarray], view_moments: Sequence[np.ndarray], dtype=np.float64) -> np.ndarray:
    """Least-squares recovery of the 10 cubic moments from per-view 2-D moments."""
    H = tomography_design(views).astype(dtype)
    y = np.concatenate([np.asarray(m) for m in view_moments]).astype(dtype)
    return np.linalg.lstsq(H, y, rcond=None)[0]


# ---------------------------------------------------------------------------
# 10. Shared exact fixtures
# ---------------------------------------------------------------------------


def defensive_proposal(p: np.ndarray, score: np.ndarray, eps: float = 0.125, n_iters: int = 80) -> np.ndarray:
    """q = max(eps p, c p s), with c chosen by bisection so that sum q = 1 (defensive floor)."""
    p64 = np.asarray(p, dtype=np.float64)
    ps = p64 * np.maximum(0.0, np.asarray(score, dtype=np.float64))
    if ps.sum() <= 0:
        return p64 / p64.sum()
    lo, hi = 0.0, 1.0 / ps.sum()
    while np.sum(np.maximum(eps * p64, hi * ps)) < 1:
        hi *= 2
    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        if np.sum(np.maximum(eps * p64, mid * ps)) < 1:
            lo = mid
        else:
            hi = mid
    q = np.maximum(eps * p64, 0.5 * (lo + hi) * ps)
    return q / q.sum()


def lcp_two_port(d, b) -> List[Tuple]:
    """All solutions of the two-port LCP  x = max(0, b1 - a y), y = max(0, b2 - a x), a = d/2.

    Enumerates the four active sets exactly (Fractions in, Fractions out) and
    returns every (x, y, slack_x, slack_y) that satisfies complementarity.
    """
    a = Fraction(d) / 2
    b1, b2 = Fraction(b[0]), Fraction(b[1])
    sols = []
    cands = [(Fraction(0), Fraction(0)), (b1, Fraction(0)), (Fraction(0), b2)]
    det = 1 - a * a
    if det != 0:
        cands.append(((b1 - a * b2) / det, (b2 - a * b1) / det))
    for x, y in cands:
        if x < 0 or y < 0:
            continue
        sx = x + a * y - b1
        sy = y + a * x - b2
        if sx < 0 or sy < 0 or x * sx != 0 or y * sy != 0:
            continue
        if (x, y, sx, sy) not in sols:
            sols.append((x, y, sx, sy))
    return sols


def mixture_evalue(t: int, k: int) -> Fraction:
    """Two-sided mixture e-value after t fair-coin steps with k ups (alternatives 7/8 and 1/8)."""
    hi, lo = Fraction(7, 4), Fraction(1, 4)
    return (hi**k * lo ** (t - k) + lo**k * hi ** (t - k)) / 2
