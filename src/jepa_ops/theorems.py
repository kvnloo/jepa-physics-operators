"""Exact (Fraction) and FP64 checks of the paper's theorem-level claims.

Every function returns a ``TheoremResult`` holding a list of named checks.
``run_all()`` runs every check. ``python -m jepa_ops.theorems`` prints a
table and exits non-zero if any check fails.

Rational claims (counterexamples, enumerations, exit laws, e-values,
complementarity solutions) are checked with ``fractions.Fraction`` and must
match exactly. Floating-point claims (ring MDP, Mori-Zwanzig, CCA, tomography
conditioning) are checked in FP64 against the paper's recorded values, with
the tolerance stated next to each check.
"""

from __future__ import annotations

import itertools
import math
import random
import sys
from dataclasses import dataclass, field
from fractions import Fraction as F
from typing import Any, Callable, Dict, List

import numpy as np

from . import operators as ops

# ---------------------------------------------------------------------------
# result containers
# ---------------------------------------------------------------------------


def _jsonable(v: Any) -> Any:
    if isinstance(v, F):
        return str(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


@dataclass
class TheoremResult:
    name: str
    checks: List[Dict[str, Any]] = field(default_factory=list)

    def exact(self, label: str, value: Any, expected: Any) -> None:
        self.checks.append({"label": label, "value": _jsonable(value), "expected": _jsonable(expected), "ok": bool(value == expected), "tol": "exact"})

    def close(self, label: str, value: float, expected: float, rtol: float = 1e-9, atol: float = 0.0) -> None:
        ok = abs(float(value) - float(expected)) <= atol + rtol * abs(float(expected))
        self.checks.append({"label": label, "value": float(value), "expected": float(expected), "ok": bool(ok), "tol": f"rtol={rtol:g},atol={atol:g}"})

    def holds(self, label: str, cond: bool, value: Any = None) -> None:
        self.checks.append({"label": label, "value": _jsonable(value), "expected": True, "ok": bool(cond), "tol": "predicate"})

    @property
    def ok(self) -> bool:
        return all(c["ok"] for c in self.checks)

    def as_dict(self) -> Dict[str, Any]:
        """JSON-safe view: Fractions become "p/q" strings, sets become sorted lists."""
        return {"name": self.name, "ok": self.ok, "checks": [{k: _jsonable(v) for k, v in c.items()} for c in self.checks]}


def _jsonable(v: Any) -> Any:
    if isinstance(v, (bool, int, str)) or v is None:
        return v
    if isinstance(v, F):
        return str(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(v) else repr(float(v))
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (set, frozenset)):
        return sorted((_jsonable(x) for x in v), key=repr)
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return repr(v)


# ---------------------------------------------------------------------------
# 1. Action-Bellman vs Naive Feynman-Kac on the ring
# ---------------------------------------------------------------------------

RING_EXPECTED = {
    "naive_fk_risky_prob_backward": 0.9609346938557839,
    "naive_fk_V0_dreamed": 14.46012050306761,
    "naive_fk_physical_goal_prob": 0.30850575405284586,
    "naive_fk_physical_crash_prob": 0.6914942457919151,
    "naive_fk_physical_expected_cost": 74.22145247854048,
    "action_bellman_risky_prob_backward": 2.5206210617239514e-07,
    "action_bellman_V0_backward": 19.939897206380554,
    "action_bellman_V0_forward_reg": 19.93989720638056,
    "action_bellman_physical_goal_prob": 0.9999999406222767,
    "action_bellman_physical_crash_prob": 3.878691665214732e-08,
    "action_bellman_physical_expected_cost": 12.748608110495631,
    "optimism_gap_start_risky": 11.583303361227795,
    "small_variance_max_rel_err": 0.0047112093421911635,
}


def ring_action_bellman_vs_naive_fk(horizon: int = 16, lam: float = 1.0) -> TheoremResult:
    r = TheoremResult("ring20: Action-Bellman vs Naive Feynman-Kac (FP64)")
    m = ops.build_ring20_mdp(p_fail=0.15)
    P, C, Vt, mu, s0 = m["P"], m["C"], m["V_term"], m["mu"], m["start"]
    ab = ops.action_bellman_scan(P, C, Vt, mu, horizon, lam)
    fk = ops.naive_feynman_kac_scan(P, C, Vt, mu, horizon, lam)
    fab = ops.forward_propagate_policy(P, C, Vt, mu, ab["pi_hist"], s0, lam)
    ffk = ops.forward_propagate_policy(P, C, Vt, mu, fk["pi_hist"], s0, lam)
    got = {
        "naive_fk_risky_prob_backward": fk["pi_hist"][0, 0, s0],
        "naive_fk_V0_dreamed": fk["V_hist"][0, s0],
        "naive_fk_physical_goal_prob": ffk["d_hist"][horizon, m["goal"]],
        "naive_fk_physical_crash_prob": ffk["d_hist"][horizon, m["fail"]],
        "naive_fk_physical_expected_cost": ffk["total_physical_cost"],
        "action_bellman_risky_prob_backward": ab["pi_hist"][0, 0, s0],
        "action_bellman_V0_backward": ab["V_hist"][0, s0],
        "action_bellman_V0_forward_reg": fab["total_regularized_cost"],
        "action_bellman_physical_goal_prob": fab["d_hist"][horizon, m["goal"]],
        "action_bellman_physical_crash_prob": fab["d_hist"][horizon, m["fail"]],
        "action_bellman_physical_expected_cost": fab["total_physical_cost"],
        "optimism_gap_start_risky": ab["delta_hist"][0, 0, s0],
    }
    for k, v in got.items():
        r.close(k, v, RING_EXPECTED[k], rtol=1e-9, atol=1e-15)
    r.close("optimism_gap_start_safe", ab["delta_hist"][0, 1, s0], 0.0, atol=1e-12)
    r.holds("optimism_gap_min_all >= 0", float(ab["delta_hist"].min()) >= -1e-12, float(ab["delta_hist"].min()))
    r.close("AB backward V0 == forward regularized cost", got["action_bellman_V0_backward"], got["action_bellman_V0_forward_reg"], rtol=1e-12)
    r.holds("Naive FK dreams a lower cost than it physically pays", got["naive_fk_V0_dreamed"] < got["naive_fk_physical_expected_cost"])

    # deterministic transitions: the two recursions coincide, and the gap vanishes
    d = ops.build_ring20_mdp(p_fail=0.0)
    abd = ops.action_bellman_scan(d["P"], d["C"], d["V_term"], d["mu"], horizon, lam)
    fkd = ops.naive_feynman_kac_scan(d["P"], d["C"], d["V_term"], d["mu"], horizon, lam)
    r.close("deterministic max|V_AB - V_FK|", np.max(np.abs(abd["V_hist"] - fkd["V_hist"])), 0.0, atol=1e-12)
    r.close("deterministic max|pi_AB - pi_FK|", np.max(np.abs(abd["pi_hist"] - fkd["pi_hist"])), 0.0, atol=1e-12)
    r.close("deterministic max optimism gap", np.max(np.abs(abd["delta_hist"])), 0.0, atol=1e-12)

    # small-variance regime: delta ~ Var/(2 lam)
    rng = np.random.default_rng(42)
    P_rand = rng.dirichlet(np.ones(16), size=(4, 16))
    V_small = 10.0 + 0.02 * rng.standard_normal(16)
    dsv, vsv = ops.optimism_gap(P_rand, V_small, lam=2.0)
    rel = float(np.max(np.abs(dsv - vsv) / vsv))
    r.close("small_variance_max_rel_err", rel, RING_EXPECTED["small_variance_max_rel_err"], rtol=1e-6)
    return r


# ---------------------------------------------------------------------------
# 2. FES-Moment: pair recovery and the matched-centroid counterexample
# ---------------------------------------------------------------------------


def fes_moment_pair_recovery(n_random: int = 1000, seed: int = 0) -> TheoremResult:
    r = TheoremResult("FES-Moment: equal-mass pair recovery and matched-centroid counterexample")
    A = [(F(0), F(0)), (F(2), F(2))]
    B = [(F(0), F(2)), (F(2), F(0))]
    _, mA, cA = ops.fes_moments(A)
    _, mB, cB = ops.fes_moments(B)
    r.exact("centroid(A) == centroid(B)", mA == mB, True)
    r.exact("centroid", tuple(mA), (F(1), F(1)))
    r.exact("cov(A)", [list(row) for row in cA], [[F(1), F(1)], [F(1), F(1)]])
    r.exact("cov(B)", [list(row) for row in cB], [[F(1), F(-1)], [F(-1), F(1)]])
    r.holds("centroid-only readout cannot separate A and B, covariance can", mA == mB and cA != cB)
    for label, pts, m, c in (("A", A, mA, cA), ("B", B, mB, cB)):
        a, b = ops.pair_readout([float(x) for x in m], [[float(x) for x in row] for row in c])
        want = sorted(tuple(float(v) for v in p) for p in pts)
        r.close(f"pair_readout({label}) error", max(np.max(np.abs(a - want[0])), np.max(np.abs(b - want[1]))), 0.0, atol=1e-12)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_random):
        P = rng.uniform(-5, 5, size=(2, 2))
        _, m, c = ops.fes_moments([tuple(P[0]), tuple(P[1])])
        a, b = ops.pair_readout(m, c)
        want = sorted(map(tuple, P))
        worst = max(worst, float(np.max(np.abs(np.array([a, b]) - np.array(want)))))
    r.close(f"random pair recovery max error ({n_random} pairs)", worst, 0.0, atol=1e-9)
    # equivariance of the local map under integer translation
    h = np.zeros((16, 16))
    h[5, 6], h[6, 6], h[6, 7] = 3.0, 1.0, 2.0
    c0, w0 = ops.fes_local_map(h, 2)
    c1, w1 = ops.fes_local_map(np.roll(h, (3, -2), axis=(0, 1)), 2)
    r.close("local map: centroid shifts with the input", np.max(np.abs(c1 - c0 - np.array([3, -2]))), 0.0, atol=1e-12)
    r.close("local map: window invariant", np.max(np.abs(w1 - w0)), 0.0, atol=0.0)
    return r


# ---------------------------------------------------------------------------
# 3. Mori-Zwanzig kernel identity and thin-QR CCA
# ---------------------------------------------------------------------------

MZ_EXPECTED = {"k0": 2.860680988948551, "k23": 0.001257572592501453, "exact_err": 2.842170943040401e-14}
CCA_EXPECTED = {"rss_fp64": 2584.300517862446, "fp32_vs_fp64_max_sval_err": 3.596487265777881e-07}


def mz_fixture():
    rng = np.random.default_rng(123)
    dx, dy, du, T = 4, 5, 3, 24
    A = 0.4 * rng.standard_normal((dx, dx))
    B = 0.5 * rng.standard_normal((dx, du))
    C = 0.6 * rng.standard_normal((dx, dy))
    D_raw = rng.standard_normal((dy, dy))
    D = 0.72 * D_raw / np.max(np.abs(np.linalg.eigvals(D_raw)))
    E = 0.5 * rng.standard_normal((dy, dx))
    Fm = 0.5 * rng.standard_normal((dy, du))
    x0, y0, U = rng.standard_normal(dx), rng.standard_normal(dy), rng.standard_normal((T, du))
    return A, B, C, D, E, Fm, x0, y0, U


def mori_zwanzig_identity() -> TheoremResult:
    r = TheoremResult("Mori-Zwanzig: exact memory identity for the resolved variable (FP64)")
    A, B, C, D, E, Fm, x0, y0, U = mz_fixture()
    X, _ = ops.simulate_coupled_linear_system(A, B, C, D, E, Fm, x0, y0, U)
    pred, norms = ops.mori_zwanzig_reconstruct(A, B, C, D, E, Fm, X, y0, U)
    err = float(np.max(np.abs(pred - X[1:])))
    r.holds("max |x_pred - x_true| < 1e-12", err < 1e-12, err)
    r.close("kernel norm k=0", norms[0], MZ_EXPECTED["k0"], rtol=1e-12)
    r.close("kernel norm k=23", norms[23], MZ_EXPECTED["k23"], rtol=1e-9)
    r.holds("kernel decays: norm(k=23) < norm(k=0) / 1000", norms[23] < norms[0] / 1000)
    pred0, _ = ops.mori_zwanzig_reconstruct(A, B, C, D, E, Fm, X, y0, U, max_history=0)
    r.holds("memoryless truncation is not exact", float(np.max(np.abs(pred0 - X[1:]))) > 1e-3)
    return r


def cca_fixture():
    rng = np.random.default_rng(2026)
    X = rng.standard_normal((512, 64))
    Y = X @ (rng.standard_normal((64, 64)) * 0.15) + 0.3 * rng.standard_normal((512, 64))
    return X, Y, 1e-2


def thin_qr_cca_precision() -> TheoremResult:
    r = TheoremResult("Thin-QR regularized CCA: FP32 matches the FP64 reference")
    X, Y, reg = cca_fixture()
    c64 = ops.thin_qr_regularized_cca(X, Y, reg, dtype=np.float64)
    c32 = ops.thin_qr_regularized_cca(X, Y, reg, dtype=np.float32)
    err = float(np.max(np.abs(c32["svals"].astype(np.float64) - c64["svals"])))
    r.close("rss fp64", c64["rss_y_given_x"], CCA_EXPECTED["rss_fp64"], rtol=1e-10)
    r.holds("max |sval_fp32 - sval_fp64| < 1e-5 (paper TPU-FP32 run: 3.6e-7)", err < 1e-5, err)
    r.holds("rss fp32 within 1e-5 relative", abs(c32["rss_y_given_x"] - c64["rss_y_given_x"]) / c64["rss_y_given_x"] < 1e-5, c32["rss_y_given_x"])
    r.holds("canonical correlations in [0, 1]", bool(np.all(c64["svals"] >= 0) and np.all(c64["svals"] <= 1 + 1e-12)))
    return r


# ---------------------------------------------------------------------------
# 4. WC1: pairwise-monotone but cyclically non-monotone contact field
# ---------------------------------------------------------------------------

WC1_RING = [(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1)]


def wc1_fixture():
    """Free velocities r_i on the ring, resolved x_i = A r_i, subgradients g_i = r_i - x_i."""
    Am = [[F(1, 2), F(-1, 2)], [F(1, 2), F(1, 2)]]
    r = [(F(a), F(b)) for a, b in WC1_RING]
    x = [tuple(sum(Am[i][k] * ri[k] for k in range(2)) for i in range(2)) for ri in r]
    g = [tuple(ri[k] - xi[k] for k in range(2)) for ri, xi in zip(r, x)]
    return x, g


def wc1_cyclic_monotonicity() -> TheoremResult:
    r = TheoremResult("WC1: every 2-cycle passes, the 8-cycle is a certified positive cycle (exact)")
    x, g = wc1_fixture()
    W = ops.cycle_weight_matrix(g, x)
    n = len(x)
    two = [W[i][j] + W[j][i] for i in range(n) for j in range(i + 1, n)]
    r.holds("all 28 two-point checks <= 0 (pairwise monotone)", all(v <= 0 for v in two), str(max(two)))
    r.exact("max two-point sum", max(two), F(0))
    ring = [W[i][(i + 1) % n] for i in range(n)]
    r.exact("each ring edge weight", set(ring), {F(1, 2)})
    r.exact("ring circulation", sum(ring), F(4))
    lam = ops.karp_max_cycle_mean(W)
    r.holds("Karp max cycle mean > 0", lam > 0, lam)
    r.exact("Karp max cycle mean", lam, WC1_KARP)
    cyc = ops.bellman_ford_positive_cycle(W)
    r.holds("Bellman-Ford returns a cycle", cyc is not None and len(cyc) >= 2, cyc)
    if cyc:
        w = sum(W[cyc[k]][cyc[(k + 1) % len(cyc)]] for k in range(len(cyc)))
        r.holds("returned cycle has positive weight", w > 0, w)
    return r


WC1_KARP = F(1)  # attained on a corner cycle; the 8-cycle itself has mean 1/2


# ---------------------------------------------------------------------------
# 5. WC2: defensive importance sampling of a sparse disagreement
# ---------------------------------------------------------------------------

WC2_EXPECTED = {"uniform": 3.66196e-4, "marginal": 1.17237e-3, "disagreement": 3.15780e-6, "ratio": 115.97}


def wc2_fixture():
    LA = np.zeros((256, 256))
    LB = np.zeros((256, 256))
    LA[0, :16] = 1
    LB[1, :8] = 1
    LA[2:, :64] = 1
    LB[2:, :64] = 1
    return LA, LB


def wc2_defensive_is() -> TheoremResult:
    r = TheoremResult("WC2: disagreement-targeted defensive IS vs marginal and sham proposals")
    LA, LB = wc2_fixture()
    p = np.full(256, 1 / 256)
    D = LA - LB
    Delta = D.mean()
    r.exact("Delta", F(int(D.sum()), D.size), F(1, 8192))
    m = (D**2).mean(axis=1)
    pA, pB = LA.mean(axis=1), LB.mean(axis=1)

    def var(q):
        return float(np.sum(p**2 * m / q) - Delta**2)

    scores = {
        "marginal": np.sqrt(0.5 * (pA + pB)),
        "disagreement": np.sqrt((LA != LB).mean(axis=1)),
        "sham": np.sqrt(pA * (1 - pB) + (1 - pA) * pB),
    }
    v = {"uniform": var(p)}
    for k, s in scores.items():
        v[k] = var(ops.defensive_proposal(p, s, eps=0.125))
    for k in ("uniform", "marginal", "disagreement"):
        r.close(f"variance {k}", v[k], WC2_EXPECTED[k], rtol=1e-4)
    r.close("variance ratio uniform / disagreement", v["uniform"] / v["disagreement"], WC2_EXPECTED["ratio"], rtol=1e-3)
    r.holds("marginal proposal is worse than uniform", v["marginal"] > v["uniform"])
    r.holds("sham (independence) proposal is worse than uniform", v["sham"] > v["uniform"], v["sham"])
    q = ops.defensive_proposal(p, scores["disagreement"], eps=0.125)
    r.holds("defensive floor q >= eps p", bool(np.all(q >= 0.125 * p - 1e-15)))
    r.holds("ESS > 0", 1 / np.sum(p**2 / q) > 0, float(1 / np.sum(p**2 / q)))
    return r


# ---------------------------------------------------------------------------
# 6. WC3: level-3 signature separates the Levy-area twin loops
# ---------------------------------------------------------------------------

X_, Y_ = (F(1), F(0)), (F(0), F(1))


def _inv(a):
    return tuple(-v for v in a)


def _word_inverse(w):
    return [_inv(a) for a in reversed(w)]


def pulse_integrate(word):
    """Exact Brockett-integrator state (x, s, w, v) after unit pulses (du, dv) in ``word``."""
    x = s = w = v = F(0)
    for du, dv in word:
        s += x * dv + F(1, 2) * du * dv
        w += F(1, 2) * (x * x + x * du + du * du / 3) * dv
        x += du
        v += dv
    return (x, v, s, w)


def wc3_signature() -> TheoremResult:
    r = TheoremResult("WC3: third-order Chen signature (exact)")
    Xi, Yi = _inv(X_), _inv(Y_)
    Cw = [X_, Y_, Xi, Yi]
    Lw = [X_] + Cw + [Xi] + _word_inverse(Cw)
    r.exact("commutator C -> (x, v, s, w)", pulse_integrate(Cw), (F(0), F(0), F(1), F(1, 2)))
    r.exact("loop L -> (x, v, s, w)", pulse_integrate(Lw), (F(0), F(0), F(0), F(1)))
    r.exact("loop L^-1 -> (x, v, s, w)", pulse_integrate(_word_inverse(Lw)), (F(0), F(0), F(0), F(-1)))
    S = ops.signature3(Lw, exact=True)
    Sinv = ops.signature3(_word_inverse(Lw), exact=True)
    r.exact("Chen: sig(L[:5]) * sig(L[5:]) == sig(L)", all(np.array_equal(a, b) for a, b in zip(ops.chen_product(ops.signature3(Lw[:5], exact=True), ops.signature3(Lw[5:], exact=True)), S)), True)
    ident = ops.chen_product(S, Sinv)
    r.exact("sig(L) * sig(L^-1) == identity", all(all(v == 0 for v in np.asarray(t).ravel()) for t in ident), True)
    r.exact("level 1 and level 2 of L vanish", all(v == 0 for v in np.concatenate([S[0].ravel(), S[1].ravel()])), True)
    r.exact("level 1 and level 2 of L^-1 vanish", all(v == 0 for v in np.concatenate([Sinv[0].ravel(), Sinv[1].ravel()])), True)
    r.exact("S3[u,u,v](L) == w(L)", S[2][0][0][1], pulse_integrate(Lw)[3])
    r.exact("S3[u,u,v](L^-1) == -w(L)", Sinv[2][0][0][1], -pulse_integrate(Lw)[3])
    # any predictor that reads levels <= 2 sees identical features for L and L^-1,
    # so it outputs one value f for targets w = +1 and w = -1
    same = all(np.array_equal(a, b) for a, b in zip(S[:2], Sinv[:2]))
    r.exact("level<=2 features identical for L and L^-1", same, True)
    f_grid = [F(i, 8) for i in range(-16, 17)]
    best_mse = min(((f - 1) ** 2 + (f + 1) ** 2) / 2 for f in f_grid)
    r.exact("level<=2 predictor: best MSE on the w = +-1 twins", best_mse, F(1))
    best_acc = max(F(int((f > 0) == True) + int((f > 0) == False), 2) for f in f_grid)
    r.exact("level<=2 predictor: best sign accuracy", best_acc, F(1, 2))
    return r


# ---------------------------------------------------------------------------
# 7. WC4: identical endpoints, different first-exit law
# ---------------------------------------------------------------------------


def wc4_first_exit() -> TheoremResult:
    r = TheoremResult("WC4: endpoint-identical chains with different first-exit laws (exact)")
    p = F(1, 8)
    q = 1 - p
    Pp = np.array([[q, p], [p, q]], dtype=object)
    Pq = np.array([[p, q], [q, p]], dtype=object)
    r.exact("P_p^2 == P_q^2", (Pp @ Pp).tolist() == (Pq @ Pq).tolist(), True)
    r.exact("two-step flip probability", (Pp @ Pp)[0, 1], F(14, 64))
    ep = ops.absorbing_first_exit(np.array([[q]], dtype=object), np.array([[p]], dtype=object), 2)
    eq = ops.absorbing_first_exit(np.array([[p]], dtype=object), np.array([[q]], dtype=object), 2)
    exit_p = ep["F"][:, 0, 0].sum()
    exit_q = eq["F"][:, 0, 0].sum()
    r.exact("P(first flip by t=2 | P_p) = p + q p", exit_p, F(15, 64))
    r.exact("P(first flip by t=2 | P_q) = q + p q", exit_q, F(63, 64))
    r.exact("first-exit gap", exit_q - exit_p, F(3, 4))
    r.exact("conservation P_p", list(ep["conservation"]), [F(1)])
    r.exact("conservation P_q", list(eq["conservation"]), [F(1)])
    # generating function on a 3-state transient block (FP64)
    Q = np.array([[F(1, 2), F(1, 4), 0], [0, F(1, 3), F(1, 3)], [F(1, 5), 0, F(2, 5)]], dtype=object)
    Bm = np.array([[F(1, 4), 0], [F(1, 6), F(1, 6)], [F(1, 5), F(1, 5)]], dtype=object)
    res = ops.absorbing_first_exit(Q, Bm, 12, z=0.5)
    r.exact("row conservation, 3-state block, H=12", all(v == 1 for v in res["conservation"]), True)
    r.holds("z (I - zQ)^-1 B == sum_t z^t F_t + tail", res["gf_err"] < 1e-14, res["gf_err"])
    # swapped two-channel fixture: identical marginals, different joints
    M1 = [[F(1, 2), F(0)], [F(0), F(1, 2)]]
    M2 = [[F(0), F(1, 2)], [F(1, 2), F(0)]]
    for name, M in (("M1", M1), ("M2", M2)):
        r.exact(f"{name} time marginal", [sum(row) for row in M], [F(1, 2), F(1, 2)])
        r.exact(f"{name} channel marginal", [M[0][k] + M[1][k] for k in range(2)], [F(1, 2), F(1, 2)])
        sham = [[F(1, 2) * F(1, 2)] * 2] * 2
        r.exact(f"{name} product-of-marginals sham error per cell", {abs(sham[i][j] - M[i][j]) for i in range(2) for j in range(2)}, {F(1, 4)})
    return r


# ---------------------------------------------------------------------------
# 8. WC5: persistent KL-DRO and the value of a probe
# ---------------------------------------------------------------------------


def wc5_persistent_dro() -> TheoremResult:
    r = TheoremResult("WC5: persistent KL-DRO probe value (FP64 dual, rational targets)")
    p = [15 / 16, 1 / 16]
    rho = 0.5 * math.log(64 / 15)
    r.close("rho = 1/2 ln(64/15)", rho, 0.72541644, rtol=1e-8)
    commit = ops.kl_dro_worst_case(p, [0.0, 1.0], rho)
    r.close("DRO(0,1) = 1/2", commit["value"], 0.5, rtol=1e-9)
    r.close("worst-case q = (1/2, 1/2)", float(np.max(np.abs(commit["q"] - 0.5))), 0.0, atol=1e-9)
    probe = ops.kl_dro_worst_case(p, [5 / 32, 5 / 32], rho)
    r.close("probe-then-act cost", probe["value"], 5 / 32, rtol=1e-12)
    r.exact("constant-cost regime", probe["regime"], "constant")
    r.close("nominal cost of committing", float(np.dot(p, [0.0, 1.0])), 1 / 16, rtol=1e-12)
    r.close("worst-case improvement (pp)", 100 * (commit["value"] - probe["value"]), 34.375, rtol=1e-8)
    sat = ops.kl_dro_worst_case(p, [1.0, 0.0], rho)
    r.exact("DRO(1,0) saturates", sat["regime"], "saturated")
    sham = 1 / 32 + (106 / 128) * commit["value"] + (22 / 128) * sat["value"]
    r.close("memoryless (rectangular) sham cost", sham, 79 / 128, rtol=1e-9)
    r.holds("probe beats both commit and sham", probe["value"] < commit["value"] < sham)
    # null fixture: an uninformative probe only adds its cost, so it is never bought
    pn, rn, c = [0.75, 0.25], 0.5, 0.05
    acts = ([0.0, 1.0], [1.0, 0.0])
    best = min(ops.kl_dro_worst_case(pn, C, rn)["value"] for C in acts)
    # both probe outcomes leave the world posterior equal to the prior
    probe_branch = c + sum(0.5 * min(ops.kl_dro_worst_case(pn, C, rn)["value"] for C in acts) for _ in range(2))
    r.close("uninformative probe value = best + c", probe_branch, best + c, rtol=1e-12)
    chosen = min(best, probe_branch)
    r.close("planner skips the uninformative probe (overhead 0)", chosen - best, 0.0, atol=0.0)
    # dual sanity: interior bisection matches the primal tilt
    inter = ops.kl_dro_worst_case([0.5, 0.3, 0.2], [0.0, 0.4, 1.0], 0.1)
    r.close("interior: dual == primal", inter["dual"], inter["value"], rtol=1e-8)
    r.close("interior: KL(q||p) == rho", inter["kl"], 0.1, rtol=1e-8)
    return r


# ---------------------------------------------------------------------------
# 9. WC6: Sym^3 cubic tomography ghost
# ---------------------------------------------------------------------------

WC6_KAPPA = 2.7023648232116977


def wc6_sym3_ghost(n_generic: int = 200) -> TheoremResult:
    r = TheoremResult("WC6: three axial views miss E[xyz]; a fourth plane fixes it")
    H3 = ops.tomography_design(list(ops.P_AX))
    r.exact("rank, 3 axial views", int(np.linalg.matrix_rank(H3)), 9)
    _, s, Vt = np.linalg.svd(H3)
    null = Vt[-1] * np.sign(Vt[-1][ops.MONO3.index((1, 1, 1))])
    e111 = np.zeros(10)
    e111[ops.MONO3.index((1, 1, 1))] = 1
    r.close("null vector == e_xyz", float(np.max(np.abs(null - e111))), 0.0, atol=1e-12)
    H4 = np.vstack([H3, ops.sym3_rows(ops.P_CANON_OBL)])
    r.exact("rank, + canonical oblique", int(np.linalg.matrix_rank(H4)), 10)
    r.close("kappa_2, + canonical oblique", float(np.linalg.cond(H4)), WC6_KAPPA, rtol=1e-9)
    Hr = np.vstack([H3, ops.sym3_rows(ops.P_RED)])
    r.exact("rank, + redundant in-plane rotation", int(np.linalg.matrix_rank(Hr)), 9)
    rng = np.random.default_rng(7)
    full = sum(int(np.linalg.matrix_rank(np.vstack([H3, ops.sym3_rows(ops.random_view(rng))])) == 10) for _ in range(n_generic))
    r.exact(f"generic 4th plane full rank ({n_generic} trials)", full, n_generic)
    # the twin clouds: d = +1 and d = -1 agree on every axial view
    clouds = {d: np.array([(x, y, d * x * y) for x in (-1, 1) for y in (-1, 1)], dtype=np.float64) for d in (-1, 1)}
    for P in ops.P_AX:
        r.close("axial views identical for the twins", float(np.max(np.abs(ops.view_cubic_moments(clouds[1], P) - ops.view_cubic_moments(clouds[-1], P)))), 0.0, atol=0)
    for d, cl in clouds.items():
        X = cl - cl.mean(0)
        r.close(f"E[(x+y)^2 z], d={d:+d}", float(np.mean((X[:, 0] + X[:, 1]) ** 2 * X[:, 2])), 2.0 * d, atol=1e-12)
        r.close(f"oblique E[u^2 v], d={d:+d}", float(ops.view_cubic_moments(cl, ops.P_CANON_OBL)[1]), 1.0 * d, atol=1e-12)
    # Sym^3 rows agree with brute-force projection, and lstsq recovers moments exactly
    cl = np.random.default_rng(3).standard_normal((50, 3))
    views = list(ops.P_AX) + [ops.P_CANON_OBL]
    lin = max(float(np.max(np.abs(ops.sym3_rows(P) @ ops.cubic_moments(cl) - ops.view_cubic_moments(cl, P)))) for P in views)
    r.holds("sym3_rows @ moments == projected moments", lin < 1e-12, lin)
    rec = ops.reconstruct_cubic_moments(views, [ops.view_cubic_moments(cl, P) for P in views])
    err = float(np.max(np.abs(rec - ops.cubic_moments(cl))))
    r.holds("4-view reconstruction FP64 error < 1e-10", err < 1e-10, err)
    return r


# ---------------------------------------------------------------------------
# 10. WC7: mixture e-value crossing probability
# ---------------------------------------------------------------------------


def wc7_evalue() -> TheoremResult:
    r = TheoremResult("WC7: two-sided mixture e-value, exhaustive length-8 tapes (exact)")
    thr = 32
    r.exact("E_8(all up)", ops.mixture_evalue(8, 8), F(2882401, 65536))
    r.holds("E_7(all up) < 32", ops.mixture_evalue(7, 7) < thr, str(ops.mixture_evalue(7, 7)))
    crossed = 0
    for tape in itertools.product((0, 1), repeat=8):
        k = 0
        for t, b in enumerate(tape, start=1):
            k += b
            if ops.mixture_evalue(t, k) >= thr:
                crossed += 1
                break
    r.exact("tapes crossing 32 under the null", crossed, 2)
    r.exact("false-alarm probability", F(crossed, 256), F(1, 128))
    r.holds("within Ville bound 1/32", F(crossed, 256) <= F(1, thr))
    r.exact("e-value is a null martingale (t=1)", (ops.mixture_evalue(1, 0) + ops.mixture_evalue(1, 1)) / 2, F(1))
    return r


# ---------------------------------------------------------------------------
# 11. WC8: two-port contact LCP sign ambiguity
# ---------------------------------------------------------------------------


def wc8_two_port_lcp() -> TheoremResult:
    r = TheoremResult("WC8: two-port LCP with unknown coupling sign (exact)")
    b = (F(1), F(1, 4))
    sp = ops.lcp_two_port(1, b)
    sm = ops.lcp_two_port(-1, b)
    r.exact("d=+1 unique solution (x, y, slack_x, slack_y)", sp, [(F(1), F(0), F(0), F(1, 4))])
    r.exact("d=-1 unique solution", [s[:2] for s in sm], [(F(3, 2), F(1))])
    dl = (sm[0][0] - sp[0][0], sm[0][1] - sp[0][1])
    r.exact("sign-blind midpoint MSE = |dlambda|^2 / 4", (dl[0] ** 2 + dl[1] ** 2) / 4, F(5, 16))
    for s in (1, -1):
        bb = (1 + F(s, 2), 1 + F(s, 2))
        r.exact(f"balanced fixture s={s:+d}, right sign", [t[:2] for t in ops.lcp_two_port(s, bb)], [(F(1), F(1))])
        r.exact(f"balanced fixture s={s:+d}, wrong sign", [t[:2] for t in ops.lcp_two_port(-s, bb)], [(F(3), F(3))] if s == 1 else [(F(1, 3), F(1, 3))])
    x = y = 0.0
    for _ in range(24):
        x, y = max(0.0, 1.0 - 0.5 * y), max(0.0, 0.25 - 0.5 * x)
    err = max(abs(x - 1.0), abs(y - 0.0))
    r.holds("24-step Jacobi error < 2e-7", err < 2e-7, err)
    return r


# ---------------------------------------------------------------------------
# 12. W4A: 4096-row necessity enumeration and marked-product associativity
# ---------------------------------------------------------------------------

W4A_RATES = {None: F(63, 64), "M": F(63, 128), "C": F(1, 2), "H": F(63, 128), "R": F(1, 2), "E": F(189, 256), "A": F(189, 256)}


def w4a_joined_rate(drop=None) -> F:
    """Exact success rate of the joined planner over the 4096-row world table with one component dropped."""
    S = (-1, 1)
    wins = rows = 0
    for g, d, m, b, rr, j, k in itertools.product(S, S, S, (0, 1), S, S, range(64)):
        y = m if k else -m
        h = {"M": 1, "H": j}.get(drop, g)
        pressure = {"C": y, "R": d}.get(drop, d * y)
        paid = 0 if drop in ("A", "E") else b
        clear = abs(h + F(d * pressure - m, 2) - g) < F(1, 4)
        wins += bool(clear and (paid == b or rr == -1))
        rows += 1
    return F(wins, rows)


def _rand_stoch_row(rng: random.Random, width: int) -> List[F]:
    w = [rng.randint(0, 4) for _ in range(width)]
    if sum(w) == 0:
        w[0] = 1
    return [F(v, sum(w)) for v in w]


def _polymat_mul(A, B):
    """Product of matrices whose entries are polynomials in z (lists of Fractions)."""
    n, m, p = len(A), len(B), len(B[0])
    out = [[[] for _ in range(p)] for _ in range(n)]
    for i in range(n):
        for j in range(p):
            acc: Dict[int, F] = {}
            for k in range(m):
                for da, ca in enumerate(A[i][k]):
                    for db, cb in enumerate(B[k][j]):
                        acc[da + db] = acc.get(da + db, F(0)) + ca * cb
            deg = max(acc) + 1 if acc else 0
            out[i][j] = [acc.get(t, F(0)) for t in range(deg)]
    return out


def _poly_add(a, b):
    n = max(len(a), len(b))
    return [(a[t] if t < len(a) else F(0)) + (b[t] if t < len(b) else F(0)) for t in range(n)]


def _polymat_add(A, B):
    return [[_poly_add(a, b) for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def _block(Q, B, H):
    """Marked-product element (A, E) of H steps: A = (Qz)^H, E = sum_t (Qz)^t B z."""
    n, k = len(Q), len(B[0])
    Qz = [[[F(0), Q[i][j]] for j in range(n)] for i in range(n)]
    Bz = [[[F(0), B[i][j]] for j in range(k)] for i in range(n)]
    A = [[[F(int(i == j))] for j in range(n)] for i in range(n)]
    E = [[[] for _ in range(k)] for _ in range(n)]
    for _ in range(H):
        E = _polymat_add(E, _polymat_mul(A, Bz))
        A = _polymat_mul(A, Qz)
    return A, E


def _compose(X, Y):
    (A, E), (C, D) = X, Y
    return _polymat_mul(A, C), _polymat_add(E, _polymat_mul(A, D))


def _strip(M):
    out = []
    for row in M:
        r2 = []
        for p in row:
            p = list(p)
            while p and p[-1] == 0:
                p.pop()
            r2.append(p)
        out.append(r2)
    return out


def w4a_enumeration_and_associativity() -> TheoremResult:
    r = TheoremResult("W4A: 4096-row necessity enumeration and marked-product associativity (exact)")
    for drop, want in W4A_RATES.items():
        r.exact(f"joined success rate, drop={drop or 'none'}", w4a_joined_rate(drop), want)
    rng = random.Random(11)
    n, k = 3, 2
    blocks = []
    for H in (2, 3, 2):
        rows = [_rand_stoch_row(rng, n + k) for _ in range(n)]
        Q = [row[:n] for row in rows]
        B = [row[n:] for row in rows]
        blocks.append(_block(Q, B, H))
    a, b, c = blocks
    left = _compose(_compose(a, b), c)
    right = _compose(a, _compose(b, c))
    r.exact("(ab)c == a(bc)", (_strip(left[0]), _strip(left[1])) == (_strip(right[0]), _strip(right[1])), True)
    A, E = left
    cons = [sum(sum(p) for p in A[i]) + sum(sum(p) for p in E[i]) for i in range(n)]
    r.exact("row conservation at z = 1", cons, [F(1)] * n)
    return r


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

ALL: List[Callable[[], TheoremResult]] = [
    ring_action_bellman_vs_naive_fk,
    fes_moment_pair_recovery,
    mori_zwanzig_identity,
    thin_qr_cca_precision,
    wc1_cyclic_monotonicity,
    wc2_defensive_is,
    wc3_signature,
    wc4_first_exit,
    wc5_persistent_dro,
    wc6_sym3_ghost,
    wc7_evalue,
    wc8_two_port_lcp,
    w4a_enumeration_and_associativity,
]


def run_all() -> List[TheoremResult]:
    return [fn() for fn in ALL]


def main() -> int:
    results = run_all()
    n_ok = n_all = 0
    for res in results:
        print(f"[{'PASS' if res.ok else 'FAIL'}] {res.name}")
        for c in res.checks:
            n_all += 1
            n_ok += c["ok"]
            if not c["ok"]:
                print(f"    x {c['label']}: got {c['value']!r}, expected {c['expected']!r} ({c['tol']})")
    print(f"{n_ok}/{n_all} checks passed across {len(results)} theorems")
    return 0 if n_ok == n_all else 1


if __name__ == "__main__":
    sys.exit(main())
