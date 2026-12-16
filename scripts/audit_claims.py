#!/usr/bin/env python3
"""Audit the paper's headline numbers against the shipped receipts.

Running ``python scripts/audit_claims.py`` does the following:

1. Verifies ``receipts/manifest.json`` (byte counts and sha256 for each file,
   and a total under 3 MB).
2. Runs every exact and FP64 theorem check in ``jepa_ops.theorems``.
3. Resolves each entry of ``CLAIMS`` inside its receipt and compares it with
   the value quoted in the paper.
4. Recomputes derived numbers: the Exp 1 regional yield ratios and the cost
   ledger sums. The paper says the Wave 4 rows do not reconcile exactly with
   the synthesis range, so that residual is reported but is not a failure.
5. Scans ``receipts/``, ``src/``, ``scripts/`` and ``tests/`` for private
   strings: paths, buckets, emails, IPs, billing SKUs, job and run ids, cloud
   zones and secrets. It also checks a sha256 denylist of private tokens, so
   the tokens themselves never appear in this repository.

It exits 1 if any check fails. ``--json`` prints a machine-readable report.
``--paper PATH`` also warns about any quoted value whose text does not appear
in the LaTeX source. Those warnings never fail the audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from decimal import Decimal
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECEIPTS = os.path.join(ROOT, "receipts")
sys.path.insert(0, os.path.join(ROOT, "src"))

MAX_RECEIPT_BYTES = 3 * 1024 * 1024


# ---------------------------------------------------------------------------
# value matching
# ---------------------------------------------------------------------------


class Q:
    """A value quoted in the paper with limited precision.

    ``Q("0.727")`` accepts any value that rounds to .727, meaning it is within
    half a unit of the last quoted digit. ``scale`` converts the receipt value
    first; for example, ``scale=100`` turns a rate into a percentage.
    """

    def __init__(self, text: str, scale: float = 1.0, approx: bool = False):
        self.text = text
        self.scale = scale
        self.d = Decimal(text)
        exp = self.d.as_tuple().exponent
        self.half = Decimal(5) * Decimal(10) ** (exp - 1)
        if approx:  # "about N": allow one full unit of the last digit
            self.half *= 2

    def match(self, actual: Any) -> bool:
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return False
        a = Decimal(repr(float(actual) * self.scale))
        return abs(a - self.d) <= self.half * (1 + Decimal("1e-9"))

    def __repr__(self) -> str:
        s = f"~{self.text}"
        return s + (f" (x{self.scale:g})" if self.scale != 1 else "")


def matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, Q):
        return expected.match(actual)
    if isinstance(expected, float) and isinstance(actual, (int, float)) and not isinstance(actual, bool):
        return math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=0.0) or float(actual) == expected
    return type(actual) is type(expected) and actual == expected


# ---------------------------------------------------------------------------
# receipt access
# ---------------------------------------------------------------------------


_MISSING = object()


def _walk(node: Any, segs: List[str]) -> Any:
    """Resolve ``segs`` inside nested JSON.

    Keys can contain "/", for example the W4B arm ``RAW/clean``. At each
    level the walker tries every way of joining the next segments into one
    key, longest first, and backtracks on failure.
    """
    if not segs:
        return node
    if isinstance(node, list):
        try:
            return _walk(node[int(segs[0])], segs[1:])
        except (ValueError, IndexError):
            return _MISSING
    if not isinstance(node, dict):
        return _MISSING
    for j in range(len(segs), 0, -1):
        key = "/".join(segs[:j])
        if key in node:
            got = _walk(node[key], segs[j:])
            if got is not _MISSING:
                return got
    return _MISSING


_CACHE: Dict[str, Any] = {}


def load_receipt(study: str) -> Dict[str, Any]:
    if study not in _CACHE:
        with open(os.path.join(RECEIPTS, f"{study}.json")) as f:
            _CACHE[study] = json.load(f)
    return _CACHE[study]


def resolve(study: str, source: str, path: str) -> Any:
    rec = load_receipt(study)
    src = rec["sources"].get(source, _MISSING)
    if src is _MISSING:
        raise KeyError(f"{study}: no source file {source}")
    got = _walk(src, path.split("/")) if path else src
    if got is _MISSING:
        raise KeyError(f"{study}/{source}: no path {path}")
    return got


# ---------------------------------------------------------------------------
# claims: (claim id, study, source file, JSON path, expected)
# ---------------------------------------------------------------------------

A100 = "fes_jepa_grid9_wmaudit_receipt.json"
WM = "wmaudit_multimaze_certification/grid9-multimaze-{lvl}/paired_mcnemar_a1/{arm}/{key}"
R5 = "r5_f100_480_certification.json"
E1 = "sweep_and_throughput/"
TW = "benchmarks/repeated_obj_twins/"
E3A = "benchmark_a_stochastic_multimaze/arms/"
E3B = "benchmark_b_continuous_2d/arms/"
E4 = "hidden_wind_planning_unseen/"
P2 = "p2_analysis.json"

CLAIMS: List[Tuple[str, str, str, str, Any]] = [
    # FES-JEPA multi-maze certification (paper: gains of 89.5 and 92.0 pp)
    ("fes.l1.candidate", "a100", A100, WM.format(lvl="l1", arm="B0_ETAJEPABase", key="candidate_solved"), 200),
    ("fes.l1.reference", "a100", A100, WM.format(lvl="l1", arm="B0_ETAJEPABase", key="reference_solved"), 21),
    ("fes.l1.mcnemar_p", "a100", A100, WM.format(lvl="l1", arm="B0_ETAJEPABase", key="mcnemar_p"), 2.61012178719941e-54),
    ("fes.l2.candidate", "a100", A100, WM.format(lvl="l2", arm="B0_ETAJEPABase", key="candidate_solved"), 200),
    ("fes.l2.reference", "a100", A100, WM.format(lvl="l2", arm="B0_ETAJEPABase", key="reference_solved"), 16),
    ("fes.l2.mcnemar_p", "a100", A100, WM.format(lvl="l2", arm="B0_ETAJEPABase", key="mcnemar_p"), 8.156630584998156e-56),
    ("fes.l1.p_vs_pixel_planning_lookup", "a100", A100, WM.format(lvl="l1", arm="lookup with planning (pixels)", key="mcnemar_p"), Q("9.96e-60")),
    ("fes.l2.p_vs_pixel_planning_lookup", "a100", A100, WM.format(lvl="l2", arm="lookup with planning (pixels)", key="mcnemar_p"), Q("9.96e-60")),
    ("fes.grid9.mean_sr", "a100", A100, "grid9_summary/mean_sr", Q("99.10", scale=100)),
    ("fes.grid9.within_2pp", "a100", A100, "grid9_summary/within_2pp_of_best_count", 10),
    ("fes.grid9.total", "a100", A100, "grid9_summary/total_benchmarks", 10),
    # R5-1 sealed LIBERO comparison
    ("r5.n_pairs", "r5_1", R5, "overall/block_randomization/n_pairs", 480),
    ("r5.n_blocks", "r5_1", R5, "overall/block_randomization/n_blocks", 240),
    ("r5.effect_pp", "r5_1", R5, "overall/block_randomization/mean_effect_pp", Q("16.67")),
    ("r5.positive_blocks", "r5_1", R5, "overall/block_randomization/positive_blocks", 80),
    ("r5.negative_blocks", "r5_1", R5, "overall/block_randomization/negative_blocks", 20),
    ("r5.block_p", "r5_1", R5, "overall/block_randomization/exact_two_sided_p", 2.2265397693738614e-10),
    ("r5.mcnemar_p", "r5_1", R5, "overall/mcnemar/exact_two_sided_p", 2.784955761611638e-12),
    ("r5.max_leakage", "r5_1", "leakage_audit.json", "max_leakage", 0.0),
    # Experiment 1 throughput
    ("exp1.env_steps_per_s", "w1_exp1", "exp1_receipt.json", E1 + "env_steps_per_s", Q("204.75e6")),
    ("exp1.logged_rate", "w1_exp1", "exp1_receipt.json", E1 + "hourly_rate_usd", 1.94),
    ("exp1.logged_ratio", "w1_exp1", "exp1_receipt.json", E1 + "matched_cpu_comparator/tpu_vs_cpu_8core_od_yield_per_usd_ratio", 211.4793297454297),
    # Experiment 2 repeated-object twins (paper: 22.5% -> 92.5%)
    ("exp2.moment.solved", "w1_exp2", "exp2_receipt.json", TW + "arms/FES_Moment/eval/solved", 185),
    ("exp2.moment.n", "w1_exp2", "exp2_receipt.json", TW + "arms/FES_Moment/eval/n_tasks", 200),
    ("exp2.moment.rate", "w1_exp2", "exp2_receipt.json", TW + "arms/FES_Moment/eval/rate", Q("92.5", scale=100)),
    ("exp2.localmap.solved", "w1_exp2", "exp2_receipt.json", TW + "arms/FES_LocalMap/eval/solved", 45),
    ("exp2.sham.solved", "w1_exp2", "exp2_receipt.json", TW + "arms/FES_DimMatchedSham/eval/solved", 3),
    ("exp2.centroid.solved", "w1_exp2", "exp2_receipt.json", TW + "arms/FES_CentroidOnly/eval/solved", 0),
    ("exp2.fullheatmap.solved", "w1_exp2", "exp2_receipt.json", TW + "arms/FES_FullHeatmap/eval/solved", 0),
    ("exp2.p_vs_localmap", "w1_exp2", "exp2_receipt.json", TW + "mcnemar_moment_vs/FES_LocalMap/mcnemar_p", 1.4349296274686127e-42),
    ("exp2.p_vs_centroid", "w1_exp2", "exp2_receipt.json", TW + "mcnemar_moment_vs/FES_CentroidOnly/mcnemar_p", 4.078315292499078e-56),
    ("exp2.l2_separation", "w1_exp2", "exp2_receipt.json", "canonical_matched_centroid_pixel_probes/FES_Moment/l2_separation", Q("1.1218")),
    # Experiment 3 planning (paper: 100% discrete, 92.58% continuous)
    ("exp3.a.ab_success", "w2_exp3", "exp3_results.json", E3A + "ActionBellman_ExactFP32/success_rate", 1.0),
    ("exp3.a.ab_crash", "w2_exp3", "exp3_results.json", E3A + "ActionBellman_ExactFP32/crash_rate", 0.0),
    ("exp3.a.naive_fk_success", "w2_exp3", "exp3_results.json", E3A + "Naive_FeynmanKac_Linear/success_rate", 0.339844),
    ("exp3.a.naive_fk_crash", "w2_exp3", "exp3_results.json", E3A + "Naive_FeynmanKac_Linear/crash_rate", 0.556641),
    ("exp3.a.cem_success", "w2_exp3", "exp3_results.json", E3A + "CEM_MatchedCost/success_rate", 0.119141),
    ("exp3.a.nystrom_success", "w2_exp3", "exp3_results.json", E3A + "Unconstrained_Nystrom_Control/success_rate", 0.0),
    ("exp3.b.ab_success", "w2_exp3", "exp3_results.json", E3B + "ActionBellman_ExactFP32/success_rate", Q("92.58", scale=100)),
    ("exp3.fp64_top1_agree_a", "w2_exp3", "independent_cpu_fp64_audit.json", "exp3_independent_fp64_parity/bench_a_top1_agree_nontie", 1.0),
    ("exp3.fp64_top1_agree_b", "w2_exp3", "independent_cpu_fp64_audit.json", "exp3_independent_fp64_parity/bench_b_top1_agree_nontie", 1.0),
    # Experiment 4 hidden wind (paper: 74.22% vs 27.34%)
    ("exp4.causal_spectral", "w2_exp4", "exp4_results.json", E4 + "CausalSpectral_FES_Belief/success_rate", Q("74.22", scale=100)),
    ("exp4.sigreg", "w2_exp4", "exp4_results.json", E4 + "Untargeted_SIGReg_JEPA/success_rate", Q("27.34", scale=100)),
    ("exp4.bayes_ref", "w2_exp4", "exp4_results.json", E4 + "Exact_Bayes_Filter_Ref/success_rate", 0.796875),
    ("exp4.sham", "w2_exp4", "exp4_results.json", E4 + "ShuffledIntervention_Sham/success_rate", 0.003906),
    # Wave-3 conditions
    ("wc1.s11.rmse_reduction_pct", "wc1", "wc1_results.json", "seeds/11/gates/rmse_reduction_vs_frontier_pct", Q("40.58")),
    ("wc1.s29.rmse_reduction_pct", "wc1", "wc1_results.json", "seeds/29/gates/rmse_reduction_vs_frontier_pct", Q("48.81")),
    ("wc2.s11.geomean_vr", "wc2", "wc2_results_run2.json", "seeds/11/arms/Proposed/geomean_vr_vs_uniform", Q("18.50")),
    ("wc2.s29.geomean_vr", "wc2", "wc2_results_run2.json", "seeds/29/arms/Proposed/geomean_vr_vs_uniform", Q("18.70")),
    ("wc3.s11.sealed_twin_acc", "wc3", "wc3_results.json", "seeds/11/arms/Proposed/sealed_twin_dir_acc", 1.0),
    ("wc3.s29.sealed_twin_acc", "wc3", "wc3_results.json", "seeds/29/arms/Proposed/sealed_twin_dir_acc", 1.0),
    ("wc4.s11.viol_reduction_pct", "wc4", "wc4_results.json", "seeds/11/gates/viol_reduction_vs_frontier_pct", Q("85.59")),
    ("wc4.s29.viol_reduction_pct", "wc4", "wc4_results.json", "seeds/29/gates/viol_reduction_vs_frontier_pct", Q("84.6")),
    ("wc5.s11.wc_cost_improv_pct", "wc5", "wc5_results.json", "seeds/11/gates/wc_cost_improv_vs_frontier_pct", Q("48.19")),
    ("wc5.s29.wc_cost_improv_pct", "wc5", "wc5_results.json", "seeds/29/gates/wc_cost_improv_vs_frontier_pct", Q("48.03")),
    ("wc5.frontier_wc_cost", "wc5", "wc5_results.json", "seeds/11/arms/Frontier_Baseline/mean_wc_phys_cost", Q(".5713")),
    ("wc5.sham_wc_cost", "wc5", "wc5_results.json", "seeds/11/arms/Sham_Memoryless/mean_wc_phys_cost", Q(".5711")),
    # WC6 tomography and padding
    ("wc6.rank_3axial", "wc6", "gates.json", "exact_ghost/rank_3axial", 9),
    ("wc6.rank_plus_oblique", "wc6", "gates.json", "exact_ghost/rank_3axial_plus_canonical_oblique", 10),
    ("wc6.kappa", "wc6", "gates.json", "exact_ghost/kappa_canonical", Q("2.70")),
    ("wc6.generic_full_rank", "wc6", "gates.json", "exact_ghost/generic_4th_plane_full_rank_frac", 1.0),
    ("wc6.padded_ms", "wc6", "bench.json", "kernels/padded_W256_HIGHEST/ms", Q(".117")),
    ("wc6.padded_vs_minimal", "wc6", "bench.json", "agreement/padded_vs_minimal_cubic_absmax", 0.0),
    ("wc6.s11.active_raw", "wc6", "train_seed11.json", "sealed/summary/active/episode_success", Q("98.6", scale=100)),
    ("wc6.s11.active_fee_adj", "wc6", "train_seed11.json", "sealed/summary/active/fee_adj_success", Q("96.2", scale=100)),
    ("wc6.s11.fixed_fee_adj", "wc6", "train_seed11.json", "sealed/summary/passive/fee_adj_success", Q("98.5", scale=100)),
    ("wc6.s11.fee_gap_pp", "wc6", "train_seed11.json", "comparisons/active_vs_passive_feeadj/gap_pp", Q("-2.24")),
    ("wc6.s11.fee_ci_lo", "wc6", "train_seed11.json", "comparisons/active_vs_passive_feeadj/ci95_pp/0", Q("-2.63")),
    ("wc6.s11.fee_ci_hi", "wc6", "train_seed11.json", "comparisons/active_vs_passive_feeadj/ci95_pp/1", Q("-1.84")),
    ("wc6.s11.fee_wins", "wc6", "train_seed11.json", "comparisons/active_vs_passive_feeadj/wins", 0),
    ("wc6.s11.fee_p", "wc6", "train_seed11.json", "comparisons/active_vs_passive_feeadj/p_one_sided", 1.0),
    ("wc6.s11.sham_gap_pp", "wc6", "train_seed11.json", "comparisons/active_vs_sham/gap_pp", Q("93.09")),
    ("wc6.s11.fullview_gap_pp", "wc6", "train_seed11.json", "comparisons/active_vs_fullview/gap_pp", Q("92.63")),
    ("wc6.s11.sham_wins", "wc6", "train_seed11.json", "comparisons/active_vs_sham/wins", 32),
    ("wc6.s11.neg3_sign", "wc6", "train_seed11.json", "sealed/summary/neg3/balanced_sign_acc", Q("49.6", scale=100)),
    ("wc6.s11.jitter_active", "wc6", "train_seed11.json", "stress/jitter/summary/active/episode_success", Q("98.7", scale=100)),
    ("wc6.s11.missing_active", "wc6", "train_seed11.json", "stress/missing/summary/active/episode_success", Q("92.5", scale=100)),
    ("wc6.s11.persp_active", "wc6", "train_seed11.json", "stress/persp/summary/active/episode_success", Q("96.9", scale=100)),
    ("wc6.s11.noise_active", "wc6", "train_seed11.json", "stress/noise/summary/active/episode_success", 0.0),
    ("wc6.s11.noise_analytic", "wc6", "train_seed11.json", "stress/noise/summary/active_an/episode_success", 0.0),
    ("wc6.s11.noise_sign", "wc6", "train_seed11.json", "stress/noise/summary/active/balanced_sign_acc", Q("73.1", scale=100)),
    ("wc6.s29.active_raw", "wc6", "train_seed29.json", "sealed/summary/active/episode_success", Q("98.5", scale=100)),
    ("wc6.s29.active_fee_adj", "wc6", "train_seed29.json", "sealed/summary/active/fee_adj_success", Q("96.1", scale=100)),
    ("wc6.s29.fixed_fee_adj", "wc6", "train_seed29.json", "sealed/summary/passive/fee_adj_success", Q("98.4", scale=100)),
    ("wc6.s29.fee_gap_pp", "wc6", "train_seed29.json", "comparisons/active_vs_passive_feeadj/gap_pp", Q("-2.29")),
    ("wc6.s29.fee_ci_lo", "wc6", "train_seed29.json", "comparisons/active_vs_passive_feeadj/ci95_pp/0", Q("-2.67")),
    ("wc6.s29.fee_ci_hi", "wc6", "train_seed29.json", "comparisons/active_vs_passive_feeadj/ci95_pp/1", Q("-1.89")),
    ("wc6.s29.fee_wins", "wc6", "train_seed29.json", "comparisons/active_vs_passive_feeadj/wins", 0),
    ("wc6.s29.fee_p", "wc6", "train_seed29.json", "comparisons/active_vs_passive_feeadj/p_one_sided", 1.0),
    ("wc6.s29.sham_gap_pp", "wc6", "train_seed29.json", "comparisons/active_vs_sham/gap_pp", Q("92.87")),
    ("wc6.s29.fullview_gap_pp", "wc6", "train_seed29.json", "comparisons/active_vs_fullview/gap_pp", Q("91.99")),
    ("wc6.s29.sham_wins", "wc6", "train_seed29.json", "comparisons/active_vs_sham/wins", 32),
    ("wc6.s29.neg3_sign", "wc6", "train_seed29.json", "sealed/summary/neg3/balanced_sign_acc", Q("49.9", scale=100)),
    ("wc6.s29.jitter_active", "wc6", "train_seed29.json", "stress/jitter/summary/active/episode_success", Q("98.5", scale=100)),
    ("wc6.s29.missing_active", "wc6", "train_seed29.json", "stress/missing/summary/active/episode_success", Q("92.9", scale=100)),
    ("wc6.s29.persp_active", "wc6", "train_seed29.json", "stress/persp/summary/active/episode_success", Q("96.9", scale=100)),
    ("wc6.s29.noise_active", "wc6", "train_seed29.json", "stress/noise/summary/active/episode_success", 0.0),
    ("wc6.s29.noise_analytic", "wc6", "train_seed29.json", "stress/noise/summary/active_an/episode_success", 0.0),
    ("wc6.s29.noise_sign", "wc6", "train_seed29.json", "stress/noise/summary/active/balanced_sign_acc", Q("74.0", scale=100)),
    ("wc6.s29.persp_neg3_sign", "wc6", "train_seed29.json", "stress/persp/summary/neg3/balanced_sign_acc", Q("64.7", scale=100)),
    # WC7 and WC8 economics
    ("wc7.slice_rate", "wc7", "wc7_main.json", "economics/tpu_slice_rate_usd_hr", Q("2.417")),
    ("wc8.verdict", "wc8", "wc8_main.json", "economics/mxu_economics_verdict", "KILL"),
    ("wc8.ratio_n8", "wc8", "wc8_main.json", "economics/per_n/8_native/ratio_allin", Q(".0230")),
    ("wc8.ratio_n32", "wc8", "wc8_main.json", "economics/per_n/32_native/ratio_allin", Q(".0148")),
    ("wc8.ratio_n64", "wc8", "wc8_main.json", "economics/per_n/64_native/ratio_allin", Q(".0352")),
    ("wc8.ratio_n128", "wc8", "wc8_main.json", "economics/per_n/128_native/ratio_allin", Q(".1077")),
    # W4A composite (paper: C x H .727 [.649,.802] and .729 [.649,.805])
    ("w4a.CH.s11.mean", "w4a", P2, "study/interactions/CH/per_seed/11/mean", Q(".727")),
    ("w4a.CH.s11.ci_lo", "w4a", P2, "study/interactions/CH/per_seed/11/ci95/0", Q(".649")),
    ("w4a.CH.s11.ci_hi", "w4a", P2, "study/interactions/CH/per_seed/11/ci95/1", Q(".802")),
    ("w4a.CH.s29.mean", "w4a", P2, "study/interactions/CH/per_seed/29/mean", Q(".729")),
    ("w4a.CH.s29.ci_lo", "w4a", P2, "study/interactions/CH/per_seed/29/ci95/0", Q(".649")),
    ("w4a.CH.s29.ci_hi", "w4a", P2, "study/interactions/CH/per_seed/29/ci95/1", Q(".805")),
    ("w4a.student.agree_probe", "w4a", "student_summary.json", "agreement_student_visited/agree_probe", Q(".906")),
    ("w4a.student.agree_cmd", "w4a", "student_summary.json", "agreement_student_visited/agree_cmd", Q(".285")),
    # W4B port and development
    ("w4b.port.poses", "w4b", "port.json", "poses", 64),
    ("w4b.port.probes", "w4b", "port.json", "probes", 1024),
    ("w4b.port.good", "w4b", "port.json", "good", 0),
    ("w4b.port.admit", "w4b", "port.json", "admit", False),
    ("w4b.raw.locked.native", "w4b", "paired.json", "groups/RAW/locked/native", 2),
    ("w4b.raw.locked.chat", "w4b", "paired.json", "groups/RAW/locked/chat", 1.375),
    ("w4b.data.locked.chat", "w4b", "paired.json", "groups/DATA/locked/chat", 5.6875),
    ("w4b.full.locked.chat", "w4b", "paired.json", "groups/FULL/locked/chat", 5.0625),
    ("w4b.full.clutter.chat", "w4b", "paired.json", "groups/FULL/clutter/chat", 10.6875),
    ("w4b.cpu_audit.max_diff", "w4b", "cpu_audit.json", "max_diff", 0.0),
]

# W4A components whose joint necessity criterion passes (paper: three of six)
W4A_COMPONENTS = ["M", "C", "H", "R", "E", "A"]
W4A_QUALIFYING = 3


# ---------------------------------------------------------------------------
# derived checks
# ---------------------------------------------------------------------------


def derived_checks() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    def add(cid: str, actual: Any, expected: Any, note: str = "") -> None:
        out.append({"id": cid, "actual": actual, "expected": repr(expected), "ok": matches(actual, expected), "note": note})

    ledger = load_ledger()
    rates = ledger["regional_rates_tpu_v6e4_usd_per_hr"]
    e1 = "exp1_receipt.json"
    ratio = resolve("w1_exp1", e1, E1 + "matched_cpu_comparator/tpu_vs_cpu_8core_od_yield_per_usd_ratio")
    logged = resolve("w1_exp1", e1, E1 + "hourly_rate_usd")
    add("exp1.ratio_eu_west4", ratio * logged / rates["EU-West4"], Q("57.56"), "logged ratio x logged rate / EU-West4 rate")
    add("exp1.ratio_us_south", ratio * logged / rates["US-South"], Q("223", approx=True), "price scenario: 'about 223x'")
    one = resolve("w1_exp1", e1, E1 + "matched_cpu_comparator/cpu_1core_env_steps_per_s")
    eight = resolve("w1_exp1", e1, E1 + "matched_cpu_comparator/cpu_8core_ideal_env_steps_per_s")
    add("exp1.cpu_8core_is_ideal_8x", eight / one, Q("8.000"), "ideal eightfold extrapolation")

    tw = resolve("w1_exp2", "exp2_receipt.json", TW + "arms")
    add("exp2.localmap_rate_pct", 100 * tw["FES_LocalMap"]["eval"]["solved"] / tw["FES_LocalMap"]["eval"]["n_tasks"], Q("22.5"))

    for lvl, gain in (("l1", "89.5"), ("l2", "92.0")):
        c = resolve("a100", A100, WM.format(lvl=lvl, arm="B0_ETAJEPABase", key="candidate_solved"))
        r = resolve("a100", A100, WM.format(lvl=lvl, arm="B0_ETAJEPABase", key="reference_solved"))
        n = resolve("a100", A100, WM.format(lvl=lvl, arm="B0_ETAJEPABase", key="n"))
        add(f"fes.{lvl}.gain_pp", 100 * (c - r) / n, Q(gain))

    comps = resolve("w4a", P2, "study/components")
    q = sum(1 for k in W4A_COMPONENTS if comps[k]["qualifies"] is True)
    add("w4a.components_qualifying", q, W4A_QUALIFYING, "joint necessity criterion")

    rows = resolve("w4b", "port.json", "rows")
    karp = [r["karp"] for r in rows]
    add("w4b.port.rows", len(karp), 64)
    add("w4b.port.below_1e-3", sum(1 for k in karp if k < 1e-3), 0, "Karp: 0/64 poses below 1e-3")
    add("w4b.port.karp_min", min(karp), Q(".0148381"))
    add("w4b.port.karp_max", max(karp), Q(".0218456"))
    add("w4b.port.karp_mean", sum(karp) / len(karp), Q(".0167416"))
    p99 = w4b_p99_values()
    add("w4b.p99_max_ms", max(p99), Q("2.564"), f"slowest of {len(p99)} timed L4 runs")

    # cost ledger
    early = [g for g in ledger["groups"] if g["early_log"] is not None]
    late = [g for g in ledger["groups"] if g["early_log"] is None]
    tot = ledger["reported_totals"]
    add("ledger.waves13_early_log", round(sum(g["early_log"] for g in early), 6), tot["waves_1_3_early_log"])
    add("ledger.waves13_regional", round(sum(g["regional_estimate"][0] for g in early), 6), tot["waves_1_3_regional"])
    add("ledger.waves13_regional_hi", round(sum(g["regional_estimate"][1] for g in early), 6), tot["waves_1_3_regional"])
    for g in ledger["groups"]:
        lo, hi = g["regional_estimate"]
        out.append({"id": f"ledger.row.{g['group']}", "actual": [lo, hi], "expected": "lo <= hi", "ok": lo <= hi, "note": ""})
    w4 = [round(sum(g["regional_estimate"][i] for g in late), 6) for i in (0, 1)]
    comb = [round(tot["waves_1_3_regional"] + w4[i], 6) for i in (0, 1)]
    out.append({
        "id": "ledger.wave4_itemized_vs_synthesis",
        "actual": w4, "expected": tot["wave_4_synthesis"], "ok": True, "info": True,
        "note": "reported, not gated: itemized rows sum to {:.4f}-{:.4f} vs synthesis {}-{} (residual {:+.4f}/{:+.4f}); "
                "the paper states these do not reconcile exactly".format(
                    w4[0], w4[1], *tot["wave_4_synthesis"], w4[0] - tot["wave_4_synthesis"][0], w4[1] - tot["wave_4_synthesis"][1]),
    })
    out.append({
        "id": "ledger.combined_itemized_vs_synthesis",
        "actual": comb, "expected": tot["combined_synthesis"], "ok": True, "info": True,
        "note": "reported, not gated: {:.4f}-{:.4f} itemized vs {}-{} quoted (residual {:+.4f}/{:+.4f}); R5-1 is outside both".format(
            comb[0], comb[1], *tot["combined_synthesis"], comb[0] - tot["combined_synthesis"][0], comb[1] - tot["combined_synthesis"][1]),
    })
    add("ledger.accrual_within_cap", tot["conservative_accrual"] <= tot["budget_cap"], True)
    return out


def w4b_p99_values() -> List[float]:
    meta = resolve("w4b", "dev_summary.json", "meta")
    vals = []
    for arm in meta.values():
        for seed in arm.values():
            for run in seed.get("timing", {}).get("runs", []):
                if "p99" in run:
                    vals.append(float(run["p99"]))
    return vals


def load_ledger() -> Dict[str, Any]:
    with open(os.path.join(RECEIPTS, "ledger.json")) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------


def manifest_checks() -> List[Dict[str, Any]]:
    out = []
    with open(os.path.join(RECEIPTS, "manifest.json")) as f:
        man = json.load(f)
    listed = {e["file"] for e in man["files"]}
    on_disk = {n for n in os.listdir(RECEIPTS) if n.endswith(".json") and n != "manifest.json"}
    out.append({"id": "manifest.covers_all_files", "actual": sorted(on_disk ^ listed), "expected": [], "ok": listed == on_disk, "note": ""})
    total = 0
    for e in man["files"]:
        path = os.path.join(RECEIPTS, e["file"])
        if not os.path.exists(path):
            out.append({"id": f"manifest.{e['file']}", "actual": "missing", "expected": e["sha256"], "ok": False, "note": ""})
            continue
        b = open(path, "rb").read()
        total += len(b)
        h = hashlib.sha256(b).hexdigest()
        out.append({"id": f"manifest.{e['file']}", "actual": h[:16], "expected": e["sha256"][:16],
                    "ok": h == e["sha256"] and len(b) == e["bytes"], "note": f"{len(b)} bytes"})
    out.append({"id": "manifest.total_bytes", "actual": total, "expected": man["total_bytes"], "ok": total == man["total_bytes"], "note": ""})
    out.append({"id": "manifest.under_3MB", "actual": total, "expected": f"< {MAX_RECEIPT_BYTES}", "ok": total < MAX_RECEIPT_BYTES, "note": ""})
    return out


# ---------------------------------------------------------------------------
# hygiene scan
# ---------------------------------------------------------------------------

# Literal pattern parts are split so this file does not match its own scan.
_P = "/"
LEAK_PATTERNS: List[Tuple[str, "re.Pattern[str]"]] = [
    ("abs_path", re.compile(r"(?:file:" + _P + _P + r")?" + _P + r"(?:Users|home|opt|root|private|mnt|workspace|srv)" + _P + r"[A-Za-z0-9._~-]")),
    ("gcs_bucket", re.compile(r"\bgs:" + _P + _P + r"[A-Za-z0-9]")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}\b")),
    ("ipv4", re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])")),
    ("billing_sku", re.compile(r"\b[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}\b")),
    ("boat_id", re.compile(r"\bbx" + r"_[A-Za-z0-9]{4,}")),
    ("cmd_id", re.compile(r"\bcmd" + r"_[A-Za-z0-9]{4,}")),
    ("run_name", re.compile(r"\bjepa-(?!ops\b)[a-z0-9][a-z0-9-]*", re.I)),
    ("gcp_zone", re.compile(r"\b(?:us|europe|asia|northamerica|southamerica|australia|me|africa)-(?:north|south|east|west|central|northeast|southeast|northwest|southwest)\d+(?:-[a-z])?\b")),
    ("secret", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}|xox[abpr]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,}|ya29\.[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16})")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE" + r" KEY-----")),
]

# sha256 of lowercase private tokens: project ids, bucket prefixes, usernames,
# mount and host names. Only the digests are shipped.
DENYLIST_SHA256 = frozenset({
    "3f01d21523f1b6aa13bf6b131dc4a9469450e9465999bea3d3a3f997f38277fa",
    "9c48dd53027b518f6c1209a7549b330ad72accc43eb94f5325c3ef382dc4cbcd",
    "68197836c82cbc56093a638e7289f9b0c42ee7f7ca6260aa41377e331c034b71",
    "de40b451ada7241c8be2a5a344f879d2fa135fbf0cfbb8556243f856933fba62",
    "e2ec09d321eb8a1a4abaf48833dbb05a253ae7dc09cadd77c8beea380e9bea65",
    "03e7ff4701bc9a76006202472a35cc7ccb001182813ad0bf166e7ce439d2b12a",
    "0b64309bb677bcbc07b553861d9b0ec6a8959254a37f87c4067575b9c5afd818",
    "a439161e2943276f4ee2cd28aa96f10daa521a180b3c29e6a0562043c11ef387",
    "3c932b56b966b7d52dee0d5de5a9aa34908091593137cbdb7d9d650a7abd70e7",
    "ff8f839d4b7a63cf9193b413f3d3b5ada661cddc2cf194444c11214638d38b5f",
})

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@-]*")
_SEP_RE = re.compile(r"([-_./@])")
MAX_TOKEN_SEGMENTS = 12


def _token_candidates(tok: str) -> Iterable[str]:
    parts = _SEP_RE.split(tok.lower())
    words = parts[0::2]
    seps = parts[1::2]
    n = len(words)
    if n > MAX_TOKEN_SEGMENTS:
        # long identifiers: check single words and adjacent windows of up to 4
        span = 4
    else:
        span = n
    for i in range(n):
        acc = words[i]
        if acc:
            yield acc
        for j in range(i + 1, min(n, i + span)):
            acc = acc + seps[j - 1] + words[j]
            yield acc


def denylist_hits(text: str) -> List[str]:
    hits = []
    seen = set()
    for m in _TOKEN_RE.finditer(text):
        for cand in _token_candidates(m.group(0)):
            if cand in seen:
                continue
            seen.add(cand)
            if hashlib.sha256(cand.encode()).hexdigest() in DENYLIST_SHA256:
                hits.append(f"denylisted token (sha256 {hashlib.sha256(cand.encode()).hexdigest()[:12]}) at offset {m.start()}")
    return hits


SCAN_DIRS = ("receipts", "src", "scripts", "tests")
SCAN_EXT = (".json", ".py", ".toml", ".cfg", ".txt", ".md", ".yaml", ".yml")
SELF = os.path.abspath(__file__)


def scan_text(text: str, patterns: bool = True) -> List[str]:
    found = []
    if patterns:
        for name, rx in LEAK_PATTERNS:
            for m in rx.finditer(text):
                found.append(f"{name}: {m.group(0)[:40]!r}")
    found.extend(denylist_hits(text))
    return found


def leak_scan(root: str = ROOT, dirs: Iterable[str] = SCAN_DIRS) -> List[Dict[str, Any]]:
    out = []
    for d in dirs:
        base = os.path.join(root, d)
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [x for x in dirnames if x not in ("__pycache__", ".pytest_cache")]
            for fn in sorted(filenames):
                if not fn.endswith(SCAN_EXT):
                    continue
                path = os.path.join(dirpath, fn)
                text = open(path, encoding="utf-8", errors="replace").read()
                # This file holds the scan patterns; it is checked against the denylist only.
                hits = scan_text(text, patterns=os.path.abspath(path) != SELF)
                rel = os.path.relpath(path, root)
                out.append({"id": f"hygiene.{rel}", "actual": hits[:5], "expected": [], "ok": not hits,
                            "note": f"{len(hits)} hit(s)" if hits else ""})
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def claim_checks() -> List[Dict[str, Any]]:
    out = []
    for cid, study, src, path, expected in CLAIMS:
        try:
            actual = resolve(study, src, path)
            ok = matches(actual, expected)
            note = ""
        except KeyError as e:
            actual, ok, note = None, False, str(e)
        out.append({"id": cid, "actual": actual, "expected": repr(expected), "ok": ok, "note": note,
                    "source": f"receipts/{study}.json#/sources/{src}/{path}"})
    return out


def theorem_checks() -> List[Dict[str, Any]]:
    from jepa_ops import theorems

    out = []
    for res in theorems.run_all():
        bad = [c["label"] for c in res.checks if not c["ok"]]
        out.append({"id": f"theorem.{res.name}", "actual": f"{len(res.checks) - len(bad)}/{len(res.checks)} checks",
                    "expected": "all", "ok": not bad, "note": ("failed: " + ", ".join(bad)) if bad else ""})
    # cross-check: the shipped WC6 receipt and the recomputed condition number
    kappa = resolve("wc6", "gates.json", "exact_ghost/kappa_canonical")
    out.append({"id": "theorem.wc6_kappa_matches_receipt", "actual": kappa, "expected": repr(theorems.WC6_KAPPA),
                "ok": math.isclose(kappa, theorems.WC6_KAPPA, rel_tol=1e-12), "note": ""})
    return out


def paper_warnings(paper: str) -> List[str]:
    tex = open(paper, encoding="utf-8").read()
    warns = []
    for cid, _s, _f, _p, expected in CLAIMS:
        if isinstance(expected, Q):
            t = expected.text
            if "e" in t.lower():
                continue
            short = t[1:] if t.startswith("0.") else t
            if short not in tex and t not in tex:
                warns.append(f"{cid}: quoted value {t} not found verbatim in {os.path.basename(paper)}")
    return warns


SECTIONS = (
    ("manifest", manifest_checks),
    ("theorems", theorem_checks),
    ("claims", claim_checks),
    ("derived", derived_checks),
    ("hygiene", leak_scan),
)


def run(paper: Optional[str] = None) -> Dict[str, Any]:
    report: Dict[str, Any] = {"sections": {}}
    for name, fn in SECTIONS:
        try:
            report["sections"][name] = fn()
        except Exception as e:  # a crashed section is a failed section
            report["sections"][name] = [{"id": f"{name}.error", "actual": repr(e), "expected": "no error", "ok": False, "note": ""}]
    report["warnings"] = paper_warnings(paper) if paper else []
    rows = [r for s in report["sections"].values() for r in s]
    report["n_checks"] = len(rows)
    report["n_failed"] = sum(1 for r in rows if not r["ok"])
    report["ok"] = report["n_failed"] == 0
    return report


def _fmt(v: Any) -> str:
    s = json.dumps(v, default=str) if not isinstance(v, str) else v
    return s if len(s) <= 48 else s[:45] + "..."


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    ap.add_argument("--paper", help="LaTeX source to cross-check quoted values against (warnings only)")
    ap.add_argument("--verbose", "-v", action="store_true", help="print every check, not only failures and section totals")
    args = ap.parse_args(argv)
    report = run(args.paper)
    if args.json:
        print(json.dumps(report, indent=1, default=str))
        return 0 if report["ok"] else 1
    for name, rows in report["sections"].items():
        bad = [r for r in rows if not r["ok"]]
        print(f"[{'PASS' if not bad else 'FAIL'}] {name}: {len(rows) - len(bad)}/{len(rows)}")
        for r in rows:
            if args.verbose or not r["ok"] or r.get("info"):
                tag = "ok  " if r["ok"] else "FAIL"
                if r.get("info"):
                    tag = "info"
                print(f"    {tag} {r['id']}: actual={_fmt(r['actual'])} expected={_fmt(r['expected'])} {r.get('note', '')}".rstrip())
    for w in report["warnings"]:
        print(f"[warn] {w}")
    print(f"audit: {report['n_checks'] - report['n_failed']}/{report['n_checks']} checks passed"
          + ("" if report["ok"] else f", {report['n_failed']} FAILED"))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
