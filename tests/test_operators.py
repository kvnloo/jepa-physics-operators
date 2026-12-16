"""Property tests for the reference operators (independent of the theorem fixtures)."""

import math
from fractions import Fraction

import numpy as np
import pytest

from jepa_ops import operators as ops

RNG = np.random.default_rng(1234)


# 1. FES-JEPA local map ------------------------------------------------------


def test_spatial_softmax_normalises_last_two_axes():
    x = RNG.standard_normal((3, 5, 7))
    p = ops.spatial_softmax(x, temperature=0.5)
    assert p.shape == x.shape
    assert np.allclose(p.sum(axis=(-2, -1)), 1.0)
    assert (p > 0).all()


def test_fes_local_map_translation_equivariance():
    h = np.zeros((16, 16))
    h[5:8, 4:7] = RNG.random((3, 3)) + 0.1
    c0, w0 = ops.fes_local_map(h, radius=2)
    shifted = np.roll(np.roll(h, 3, axis=0), 5, axis=1)
    c1, w1 = ops.fes_local_map(shifted, radius=2)
    assert np.allclose(c1 - c0, [3, 5])
    assert np.array_equal(w0, w1)


def test_fes_local_map_rejects_empty_heatmap():
    with pytest.raises(ValueError):
        ops.fes_local_map(np.zeros((4, 4)))


# 2. FES-Moment -------------------------------------------------------------


def test_fes_moments_exact_and_pair_readout():
    a, b = (Fraction(1), Fraction(-2)), (Fraction(4), Fraction(3))
    mass, mean, cov = ops.fes_moments([a, b])
    assert mass == 2
    assert mean == [Fraction(5, 2), Fraction(1, 2)]
    d = (a[0] - b[0], a[1] - b[1])
    assert cov == [[d[i] * d[j] / 4 for j in range(2)] for i in range(2)]
    lo, hi = ops.pair_readout([float(v) for v in mean], [[float(v) for v in r] for r in cov])
    assert np.allclose(lo, [1, -2]) and np.allclose(hi, [4, 3])


def test_pair_readout_random_pairs():
    for _ in range(200):
        p = RNG.standard_normal((2, 2)) * 5
        _, mean, cov = ops.fes_moments([tuple(p[0]), tuple(p[1])])
        got = np.array(ops.pair_readout(mean, cov))
        want = np.array(sorted(map(tuple, p)))
        assert np.allclose(got, want, atol=1e-8)


# 3. Action-Bellman vs Naive Feynman-Kac ------------------------------------


def _ring(p_fail=0.15):
    m = ops.build_ring20_mdp(p_fail=p_fail)
    return m, m["P"], m["C"], m["V_term"], m["mu"]


def test_ring_mdp_is_stochastic():
    m, P, *_ = _ring()
    assert P.shape == (2, 21, 21)
    assert np.allclose(P.sum(axis=2), 1.0)


def test_action_bellman_backward_equals_forward_regularised_cost():
    m, P, C, Vt, mu = _ring()
    ab = ops.action_bellman_scan(P, C, Vt, mu, horizon=16)
    fw = ops.forward_propagate_policy(P, C, Vt, mu, ab["pi_hist"], m["start"])
    assert math.isclose(ab["V_hist"][0, m["start"]], fw["total_regularized_cost"], rel_tol=1e-12)
    assert np.allclose(ab["pi_hist"].sum(axis=1), 1.0)


def test_naive_fk_is_optimistic_on_the_ring():
    m, P, C, Vt, mu = _ring()
    fk = ops.naive_feynman_kac_scan(P, C, Vt, mu, horizon=16)
    ab = ops.action_bellman_scan(P, C, Vt, mu, horizon=16)
    s = m["start"]
    assert fk["V_hist"][0, s] < ab["V_hist"][0, s]
    paid = ops.forward_propagate_policy(P, C, Vt, mu, fk["pi_hist"], s)["total_physical_cost"]
    assert fk["V_hist"][0, s] < paid


def test_optimism_gap_is_nonnegative_and_zero_for_deterministic_kernels():
    P = RNG.dirichlet(np.ones(9), size=(3, 9))
    V = RNG.standard_normal(9) * 4
    delta, approx = ops.optimism_gap(P, V, lam=1.5)
    assert (delta >= -1e-12).all() and (approx >= 0).all()
    Pd = np.zeros((1, 4, 4))
    Pd[0, np.arange(4), [1, 2, 3, 0]] = 1
    assert np.allclose(ops.optimism_gap(Pd, V[:4])[0], 0.0, atol=1e-12)


# 4. Mori-Zwanzig and thin-QR CCA -------------------------------------------


def test_mori_zwanzig_reconstruction_is_exact():
    nx, ny, nu, T = 3, 4, 2, 20
    A, B, C = RNG.standard_normal((nx, nx)) * 0.3, RNG.standard_normal((nx, nu)), RNG.standard_normal((nx, ny)) * 0.3
    D, E, F = RNG.standard_normal((ny, ny)) * 0.3, RNG.standard_normal((ny, nx)) * 0.3, RNG.standard_normal((ny, nu))
    x0, y0, U = RNG.standard_normal(nx), RNG.standard_normal(ny), RNG.standard_normal((T, nu))
    X, _ = ops.simulate_coupled_linear_system(A, B, C, D, E, F, x0, y0, U)
    pred, norms = ops.mori_zwanzig_reconstruct(A, B, C, D, E, F, X, y0, U)
    assert np.allclose(pred, X[1:], atol=1e-10)
    assert norms.shape == (T,) and (norms >= 0).all()
    trunc, _ = ops.mori_zwanzig_reconstruct(A, B, C, D, E, F, X, y0, U, max_history=0)
    assert not np.allclose(trunc, X[1:], atol=1e-6)


def test_thin_qr_cca_bounds_and_precision():
    X = RNG.standard_normal((400, 6))
    Y = X[:, :3] @ RNG.standard_normal((3, 4)) + 0.1 * RNG.standard_normal((400, 4))
    r64 = ops.thin_qr_regularized_cca(X, Y, reg=1e-3)
    r32 = ops.thin_qr_regularized_cca(X, Y, reg=1e-3, dtype=np.float32)
    s = r64["svals"]
    assert (s >= 0).all() and (s <= 1 + 1e-12).all()
    assert r64["rss_y_given_x"] >= 0
    assert np.max(np.abs(r32["svals"] - s)) < 1e-4


# 5. Cyclic monotonicity -----------------------------------------------------


def test_convex_gradients_have_no_positive_cycle():
    x = RNG.standard_normal((12, 2))
    Hm = np.array([[2.0, 0.5], [0.5, 1.0]])
    g = x @ Hm  # gradient of a convex quadratic
    W = ops.cycle_weight_matrix(g.tolist(), x.tolist())
    assert ops.karp_max_cycle_mean(W) <= 1e-12
    assert ops.bellman_ford_positive_cycle(W, tol=1e-12) is None


def test_rotational_field_is_caught_by_karp_and_bellman_ford():
    x = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)], [Fraction(-1), Fraction(0)], [Fraction(0), Fraction(-1)]]
    g = [[-p[1], p[0]] for p in x]  # a pure rotation is not a gradient
    W = ops.cycle_weight_matrix(g, x)
    lam = ops.karp_max_cycle_mean(W)
    assert isinstance(lam, Fraction) and lam > 0
    cyc = ops.bellman_ford_positive_cycle(W)
    assert cyc is not None and len(cyc) >= 2
    total = sum(W[cyc[i]][cyc[(i + 1) % len(cyc)]] for i in range(len(cyc)))
    assert total > 0


# 6. Signature ---------------------------------------------------------------


def test_signature_chen_identity_and_shuffle():
    inc = RNG.standard_normal((7, 3))
    full = ops.signature3(inc)
    left, right = ops.signature3(inc[:3]), ops.signature3(inc[3:])
    for a, b in zip(full, ops.chen_product(left, right)):
        assert np.allclose(a, b)
    S1, S2, _ = full
    assert np.allclose(S2 + S2.T, np.outer(S1, S1))
    s1, s2, s3 = ops.signature3_scan(inc)
    assert np.allclose(s3[-1], full[2]) and np.allclose(s2[-1], S2)


def test_signature_exact_for_fractions():
    inc = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    S1, S2, S3 = ops.signature3(inc)
    assert all(v == 0 for v in S1)
    assert S2[0, 1] - S2[1, 0] == 2  # twice the signed area of the unit square
    assert all(isinstance(v, Fraction) for v in S3.ravel())


# 7. First exit --------------------------------------------------------------


def test_absorbing_first_exit_conserves_mass_exactly():
    Q = np.array([[Fraction(1, 2), Fraction(1, 4)], [Fraction(1, 3), Fraction(1, 3)]], dtype=object)
    B = np.array([[Fraction(1, 8), Fraction(1, 8)], [Fraction(1, 6), Fraction(1, 6)]], dtype=object)
    out = ops.absorbing_first_exit(Q, B, horizon=12)
    assert all(c == 1 for c in out["conservation"])
    assert out["gf_err"] < 1e-12


# 8. KL-DRO ------------------------------------------------------------------


def test_kl_dro_regimes():
    p = np.array([0.5, 0.3, 0.2])
    C = np.array([1.0, 2.0, 5.0])
    assert ops.kl_dro_worst_case(p, C, 0.0)["regime"] == "nominal"
    assert ops.kl_dro_worst_case(p, C, 0.0)["value"] == pytest.approx(p @ C)
    sat = ops.kl_dro_worst_case(p, C, -math.log(0.2) + 0.01)
    assert sat["regime"] == "saturated" and sat["value"] == 5.0
    mid = ops.kl_dro_worst_case(p, C, 0.2)
    assert mid["regime"] == "interior"
    assert p @ C < mid["value"] < 5.0
    assert mid["kl"] == pytest.approx(0.2, rel=1e-6)
    assert mid["dual"] == pytest.approx(mid["value"], rel=1e-6)
    assert ops.kl_dro_worst_case(p, np.full(3, 2.0), 0.5)["regime"] == "constant"


def test_persistent_dro_monotone_in_rho():
    prior, costs = [0.6, 0.3, 0.1], [1.0, 3.0, 9.0]
    vals = [ops.persistent_kl_dro(prior, costs, r) for r in (0.0, 0.05, 0.2, 0.8, 3.0)]
    assert all(a <= b + 1e-12 for a, b in zip(vals, vals[1:]))


# 9. Sym^3 tomography --------------------------------------------------------


def test_three_axial_views_miss_one_cubic_moment():
    H3 = ops.tomography_design(list(ops.P_AX))
    assert np.linalg.matrix_rank(H3) == 9
    H4 = ops.tomography_design(list(ops.P_AX) + [ops.P_CANON_OBL])
    assert np.linalg.matrix_rank(H4) == 10


def test_four_view_reconstruction_recovers_cubic_moments():
    pts = RNG.standard_normal((300, 3)) ** 3
    views = list(ops.P_AX) + [ops.P_CANON_OBL]
    vm = [ops.view_cubic_moments(pts, P) for P in views]
    rec = ops.reconstruct_cubic_moments(views, vm)
    assert np.allclose(rec, ops.cubic_moments(pts), atol=1e-9)


def test_random_view_is_orthonormal():
    rng = np.random.default_rng(7)
    for _ in range(20):
        V = ops.random_view(rng)
        assert np.allclose(V @ V.T, np.eye(2))


# 10. Shared fixtures --------------------------------------------------------


def test_defensive_proposal_floor_and_normalisation():
    p = RNG.dirichlet(np.ones(10))
    s = RNG.random(10) ** 4
    q = ops.defensive_proposal(p, s, eps=0.125)
    assert q.sum() == pytest.approx(1.0)
    assert (q >= 0.125 * p - 1e-12).all()


def test_lcp_two_port_unique_vs_multiple():
    weak = ops.lcp_two_port(Fraction(1), (1, 1))
    assert len(weak) == 1
    strong = ops.lcp_two_port(Fraction(3), (1, 1))
    assert len(strong) == 3
    a = Fraction(3, 2)
    for x, y, sx, sy in strong:
        assert sx == x + a * y - 1 and sy == y + a * x - 1
        assert x * sx == 0 and y * sy == 0 and min(x, y, sx, sy) >= 0


def test_mixture_evalue_is_a_martingale():
    assert ops.mixture_evalue(0, 0) == 1
    for t in range(8):
        for k in range(t + 1):
            nxt = (ops.mixture_evalue(t + 1, k + 1) + ops.mixture_evalue(t + 1, k)) / 2
            assert nxt == ops.mixture_evalue(t, k)
