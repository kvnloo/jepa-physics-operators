"""Receipts are small, well-formed and free of private identifiers.

The positive controls build their synthetic strings at runtime, so this file
holds no literal that the scanner would flag.
"""

import hashlib
import json
import os

import pytest

import audit_claims as ac

RECEIPT_FILES = sorted(n for n in os.listdir(ac.RECEIPTS) if n.endswith(".json"))
STUDY_FILES = [n for n in RECEIPT_FILES if n not in ("manifest.json", "ledger.json")]
S = "/"


def test_receipts_exist_and_fit_budget():
    assert len(STUDY_FILES) == 16
    total = sum(os.path.getsize(os.path.join(ac.RECEIPTS, n)) for n in RECEIPT_FILES if n != "manifest.json")
    assert total < ac.MAX_RECEIPT_BYTES


@pytest.mark.parametrize("name", STUDY_FILES)
def test_study_receipt_schema(name):
    with open(os.path.join(ac.RECEIPTS, name)) as f:
        rec = json.load(f)
    assert rec["schema"] == "jepa-ops-receipt/v1"
    assert rec["study"] + ".json" == name
    for key in ("title", "hardware", "verdict", "scrub", "sources"):
        assert rec[key], key
    assert rec["sources"] and all(k.endswith(".json") for k in rec["sources"])


@pytest.mark.parametrize("name", RECEIPT_FILES)
def test_receipt_text_has_no_leaks(name):
    with open(os.path.join(ac.RECEIPTS, name), encoding="utf-8") as f:
        text = f.read()
    assert ac.scan_text(text) == []


def test_full_repo_scan_is_clean():
    rows = ac.leak_scan()
    assert rows, "scan covered no files"
    bad = [(r["id"], r["actual"]) for r in rows if not r["ok"]]
    assert not bad


def test_scan_covers_tests_and_sources():
    ids = {r["id"] for r in ac.leak_scan()}
    assert any(i.startswith("hygiene.tests" + os.sep) for i in ids)
    assert any(i.startswith("hygiene.src" + os.sep) for i in ids)
    assert any(i.startswith("hygiene.receipts" + os.sep) for i in ids)


def test_hardware_and_region_classes_are_kept():
    hw = {json.load(open(os.path.join(ac.RECEIPTS, n)))["hardware"] for n in STUDY_FILES}
    assert any("TPU v6e-4" in h for h in hw) and any("L4" in h for h in hw) and any("A100" in h for h in hw)
    regions = {json.load(open(os.path.join(ac.RECEIPTS, n)))["region_class"] for n in STUDY_FILES} - {None}
    assert regions <= {"US-East", "US-West", "US-South", "EU-West4"}


# positive controls: synthetic strings that must be flagged ------------------

SYNTHETIC = {
    "abs_path": S + "home" + S + "someone" + S + "x.json",
    "abs_path_url": "file:" + S + S + S + "Users" + S + "someone",
    "gcs_bucket": "gs:" + S + S + "example-bucket" + S + "a",
    "email": "someone" + "@" + "example.org",
    "ipv4": ".".join(["10", "0", "0", "7"]),
    "billing_sku": "-".join(["ABCD", "1234", "EF56"]),
    "boat_id": "bx" + "_" + "abcdef12",
    "cmd_id": "cmd" + "_" + "abcdef12",
    "run_name": "jepa" + "-" + "demo-run",
    "gcp_zone": "-".join(["europe", "west4", "a"]),
    "secret": "gh" + "p_" + "A" * 36,
    "private_key": "-----BEGIN RSA " + "PRIVATE KEY-----",
}


@pytest.mark.parametrize("kind", sorted(SYNTHETIC))
def test_scanner_flags_synthetic_leak(kind):
    hits = ac.scan_text("value: " + SYNTHETIC[kind] + " end")
    assert hits, kind
    want = kind.split("_url")[0]
    assert any(h.startswith(want + ":") for h in hits), hits


@pytest.mark.parametrize("ok_text", [
    "hardware TPU v6e-4 and TPU v6e-1 in US-South",
    "jepa" + "-ops receipt schema",
    "version 3.1.6 with p = 1.43e-42",
    "region class EU-West4",
])
def test_scanner_allows_public_metadata(ok_text):
    assert ac.scan_text(ok_text) == []


def test_denylist_matches_whole_tokens_and_segments(monkeypatch):
    token = "zz" + "synthtoken"
    monkeypatch.setattr(ac, "DENYLIST_SHA256", frozenset({hashlib.sha256(token.encode()).hexdigest()}))
    assert ac.denylist_hits("plain " + token + " text")
    assert ac.denylist_hits("prefix-" + token + "_suffix")
    assert ac.denylist_hits("a.b." + token.upper() + "/c")
    assert ac.denylist_hits("nothing here") == []
    assert ac.denylist_hits(token + "x") == []  # substring of a longer word is not a token


def test_denylist_matches_multi_segment_tokens(monkeypatch):
    token = "-".join(["zz", "synth", "phase0"])
    monkeypatch.setattr(ac, "DENYLIST_SHA256", frozenset({hashlib.sha256(token.encode()).hexdigest()}))
    assert ac.denylist_hits("bucket " + token + "-extra")
    assert ac.denylist_hits("zz-synth") == []


def test_leak_scan_flags_planted_file(tmp_path):
    d = tmp_path / "receipts"
    d.mkdir()
    (d / "clean.json").write_text('{"a": 1}')
    (d / "dirty.json").write_text(json.dumps({"host": SYNTHETIC["ipv4"]}))
    rows = {r["id"]: r for r in ac.leak_scan(root=str(tmp_path), dirs=("receipts",))}
    assert rows[f"hygiene.receipts{os.sep}clean.json"]["ok"]
    assert not rows[f"hygiene.receipts{os.sep}dirty.json"]["ok"]


def test_denylist_digests_are_well_formed():
    assert len(ac.DENYLIST_SHA256) >= 10
    assert all(len(h) == 64 and int(h, 16) >= 0 for h in ac.DENYLIST_SHA256)
