"""Every exact theorem check in jepa_ops.theorems must pass offline."""

import json
import math

import pytest

from jepa_ops import theorems


@pytest.mark.parametrize("fn", theorems.ALL, ids=lambda f: f.__name__)
def test_theorem_passes(fn):
    res = fn()
    assert res.checks, f"{res.name} recorded no checks"
    bad = [c for c in res.checks if not c["ok"]]
    assert not bad, "\n".join(f"{c['label']}: got {c['value']!r}, expected {c['expected']!r} ({c['tol']})" for c in bad)


def test_run_all_covers_every_theorem():
    results = theorems.run_all()
    assert len(results) == len(theorems.ALL) == 13
    assert len({r.name for r in results}) == len(results)


def test_results_are_json_serialisable():
    for res in theorems.run_all():
        d = res.as_dict()
        assert d["ok"] is True
        json.dumps(d, allow_nan=False)


def test_ring_headline_numbers_are_the_paper_numbers():
    rx = theorems.RING_EXPECTED
    assert round(rx["naive_fk_V0_dreamed"], 2) == 14.46
    assert round(rx["naive_fk_physical_expected_cost"], 2) == 74.22
    assert round(rx["action_bellman_V0_backward"], 2) == 19.94
    assert round(rx["action_bellman_physical_expected_cost"], 2) == 12.75
    assert round(rx["optimism_gap_start_risky"], 3) == 11.583
    assert rx["action_bellman_physical_crash_prob"] < 1e-7


def test_wc6_kappa_constant():
    assert math.isclose(theorems.WC6_KAPPA, 2.7023648232116977, rel_tol=1e-15)
    assert round(theorems.WC6_KAPPA, 2) == 2.70


def test_result_container_semantics():
    r = theorems.TheoremResult("demo")
    r.exact("e", 3, 3)
    r.close("c", 1.0 + 1e-12, 1.0)
    r.holds("h", True)
    assert r.ok
    r.close("bad", 1.1, 1.0, rtol=1e-3)
    assert not r.ok
    assert [c["ok"] for c in r.checks] == [True, True, True, False]


def test_main_exit_code(capsys):
    assert theorems.main() == 0
    out = capsys.readouterr().out
    assert "checks passed across 13 theorems" in out
    assert "[FAIL]" not in out
