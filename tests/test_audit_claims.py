"""The claim audit passes on the shipped receipts and fails when they are tampered with."""

import json
import os
import shutil

import pytest

import audit_claims as ac


@pytest.fixture(scope="module")
def report():
    return ac.run()


def test_audit_passes(report):
    bad = [(r["id"], r["actual"], r["expected"], r.get("note")) for s in report["sections"].values() for r in s if not r["ok"]]
    assert report["ok"], bad
    assert report["n_failed"] == 0


def test_audit_sections_are_populated(report):
    secs = report["sections"]
    assert set(secs) == {"manifest", "theorems", "claims", "derived", "hygiene"}
    assert len(secs["claims"]) == len(ac.CLAIMS) >= 80
    assert len(secs["theorems"]) == 14
    assert all(len(rows) > 0 for rows in secs.values())


def test_claim_ids_are_unique_and_point_at_shipped_studies():
    ids = [c[0] for c in ac.CLAIMS]
    assert len(ids) == len(set(ids))
    for _cid, study, src, _path, _exp in ac.CLAIMS:
        assert os.path.exists(os.path.join(ac.RECEIPTS, study + ".json"))
        assert src in ac.load_receipt(study)["sources"], (study, src)


def test_info_rows_are_honest(report):
    info = [r for r in report["sections"]["derived"] if r.get("info")]
    assert info, "ledger residuals should be reported as info rows"
    assert all(r["ok"] for r in info)


def test_main_cli(capsys):
    assert ac.main([]) == 0
    out = capsys.readouterr().out
    assert "audit:" in out and "FAILED" not in out
    assert ac.main(["--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] is True


def test_paper_warnings_optional(tmp_path):
    tex = tmp_path / "p.tex"
    tex.write_text("no numbers here")
    rep = ac.run(str(tex))
    assert rep["ok"]
    assert rep["warnings"], "every quoted value should be reported as missing from an empty paper"


# value matching ---------------------------------------------------------------


def test_quoted_rounding():
    q = ac.Q("0.727")
    assert q.match(0.7274) and q.match(0.7265) and not q.match(0.7276)
    assert ac.Q("92.5", scale=100).match(0.925)
    assert not ac.Q("92.5", scale=100).match(0.92)
    assert ac.Q("223", approx=True).match(223.9) and not ac.Q("223").match(223.9)
    assert not q.match(True) and not q.match("0.727") and not q.match(None)


def test_exact_matching_is_type_strict():
    assert ac.matches(185, 185)
    assert not ac.matches(True, 1) and not ac.matches(1, True)
    assert ac.matches(0.925, 0.925) and ac.matches(0.925 + 1e-16, 0.925)
    assert not ac.matches(0.9251, 0.925)
    assert ac.matches("KILL", "KILL") and not ac.matches("KILL", "PASS")


# path walking -------------------------------------------------------------------


def test_walk_handles_keys_with_slashes_and_backtracks():
    doc = {"RAW": {"clean": {"x": 1}}, "RAW/clean": {"y": 2}, "a": [{"b": 3}]}
    assert ac._walk(doc, "RAW/clean/y".split("/")) == 2
    assert ac._walk(doc, "RAW/clean/x".split("/")) == 1
    assert ac._walk(doc, "a/0/b".split("/")) == 3
    assert ac._walk(doc, "a/5/b".split("/")) is ac._MISSING
    assert ac._walk(doc, "nope".split("/")) is ac._MISSING


def test_resolve_raises_on_missing():
    with pytest.raises(KeyError):
        ac.resolve("wc6", "gates.json", "exact_ghost/does_not_exist")
    with pytest.raises(KeyError):
        ac.resolve("wc6", "no_such_file.json", "x")


def test_resolve_known_values():
    assert ac.resolve("wc6", "gates.json", "exact_ghost/rank_3axial") == 9
    assert ac.resolve("wc6", "gates.json", "exact_ghost/rank_3axial_plus_canonical_oblique") == 10
    assert ac.resolve("w1_exp2", "exp2_receipt.json", ac.TW + "arms/FES_Moment/eval/solved") == 185


# tamper detection -----------------------------------------------------------------


@pytest.fixture
def receipts_copy(tmp_path, monkeypatch):
    dst = tmp_path / "receipts"
    shutil.copytree(ac.RECEIPTS, dst)
    monkeypatch.setattr(ac, "RECEIPTS", str(dst))
    monkeypatch.setattr(ac, "_CACHE", {})
    return dst


def test_manifest_clean_copy_passes(receipts_copy):
    assert all(r["ok"] for r in ac.manifest_checks())


def test_manifest_detects_modified_byte(receipts_copy):
    p = receipts_copy / "wc8.json"
    p.write_bytes(p.read_bytes().replace(b"KILL", b"PASS", 1))
    rows = {r["id"]: r for r in ac.manifest_checks()}
    assert not rows["manifest.wc8.json"]["ok"]
    assert not rows["manifest.total_bytes"]["ok"] or not rows["manifest.wc8.json"]["ok"]


def test_manifest_detects_extra_file(receipts_copy):
    (receipts_copy / "extra.json").write_text("{}")
    rows = {r["id"]: r for r in ac.manifest_checks()}
    assert not rows["manifest.covers_all_files"]["ok"]


def test_claims_detect_changed_value(receipts_copy):
    p = receipts_copy / "w1_exp2.json"
    rec = json.loads(p.read_text())
    eval_ = rec["sources"]["exp2_receipt.json"]["benchmarks"]["repeated_obj_twins"]["arms"]["FES_Moment"]["eval"]
    eval_["solved"] = 184
    p.write_text(json.dumps(rec))
    rows = {r["id"]: r for r in ac.claim_checks()}
    failed = [k for k, r in rows.items() if not r["ok"]]
    assert failed, "changing a headline count must fail at least one claim"
