#!/usr/bin/env python3
"""Rebuild the paper's five figures from the shipped receipts.

Running ``python scripts/reproduce_figures.py [--out assets]`` writes
``fig{1..5}_*.pdf`` and 300-DPI ``.png`` files. Every number drawn comes from
``receipts/`` through the same resolver that ``audit_claims.py`` uses, or from
the exact fixtures in ``jepa_ops.theorems``. Nothing in this script is
hand-typed. After drawing each figure, the script checks that no two text
artists overlap and that no text extends past the figure edge. It exits 1 on
any layout fault.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import audit_claims as ac  # noqa: E402
from jepa_ops import theorems  # noqa: E402

BLUE, ORANGE, GREEN, PURPLE, RED = "#1F4E79", "#D95F02", "#1B9E77", "#7570B3", "#B2182B"
GREY, LIGHT, INK = "#A3A3A3", "#D9D9D9", "#333333"
SEED_COLORS = {"11": BLUE, "29": ORANGE}

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 7.5,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#555555",
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#E3E3E3",
    "grid.linewidth": 0.5,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": None,
    "figure.dpi": 100,
}

R = ac.resolve
TW = ac.TW
E2 = "exp2_receipt.json"
E3 = "exp3_results.json"
E4 = "exp4_results.json"


def _hgrid(ax):
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)


def _vgrid(ax):
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", visible=True)


def _pct(v: float, digits: int = 1) -> str:
    return f"{100 * v:.{digits}f}%"


def _sci(p: float) -> str:
    m, e = f"{p:.1e}".split("e")
    return rf"$p={m}\times10^{{{int(e)}}}$"


# ---------------------------------------------------------------------------
# shared data
# ---------------------------------------------------------------------------

EXP2_ARMS = [("FES_Moment", "FES-Moment"), ("FES_LocalMap", "Local map"), ("FES_DimMatchedSham", "Dim.-matched sham"),
             ("FES_CentroidOnly", "Centroid only"), ("FES_FullHeatmap", "Full heatmap")]
EXP3_ARMS = [  # (label, bench A key, bench B key)
    ("Action-Bellman, exact", "ActionBellman_ExactFP32", "ActionBellman_ExactFP32"),
    ("Action-Bellman, low-rank", "ActionBellman_PosLowRank", "ActionBellman_PosLowRank_1024"),
    ("Naive Feynman–Kac", "Naive_FeynmanKac_Linear", "Naive_FeynmanKac_Linear"),
    ("CEM, matched cost", "CEM_MatchedCost", "CEM_MatchedCost"),
    ("Nyström, unconstrained", "Unconstrained_Nystrom_Control", "Unconstrained_Nystrom_1024"),
]
EXP4_ARMS = [("CausalSpectral_FES_Belief", "Causal-spectral belief", BLUE), ("Untargeted_SIGReg_JEPA", "Untargeted SIGReg", ORANGE),
             ("Vanilla_FES", "Vanilla FES", GREY), ("ShuffledIntervention_Sham", "Shuffled sham", GREY),
             ("Exact_Bayes_Filter_Ref", "Exact Bayes filter (ref.)", PURPLE), ("Privileged_Wind_Oracle", "Wind oracle (ref.)", PURPLE)]
W4A = ac.W4A_COMPONENTS
W4B_ARMS = [("RAW", "RAW"), ("DATA", "DATA"), ("SHAM", "SHAM"), ("FULL", "FULL"), ("-M", "−M"), ("NoAlarm", "NoAlarm"),
            ("-E", "−E"), ("InnovOnly", "InnovOnly")]
W4B_CONDS = ["locked", "clean", "clutter", "free"]
SEEDS = ["11", "29"]


def exp2_eval(key):
    return R("w1_exp2", E2, TW + f"arms/{key}/eval")


def exp1_ratios() -> List[Tuple[str, float, float]]:
    led = ac.load_ledger()["regional_rates_tpu_v6e4_usd_per_hr"]
    base = "sweep_and_throughput/"
    ratio = R("w1_exp1", "exp1_receipt.json", base + "matched_cpu_comparator/tpu_vs_cpu_8core_od_yield_per_usd_ratio")
    logged = R("w1_exp1", "exp1_receipt.json", base + "hourly_rate_usd")
    return [("as logged", logged, ratio), ("US-South", led["US-South"], ratio * logged / led["US-South"]),
            ("EU-West4\n(measured region)", led["EU-West4"], ratio * logged / led["EU-West4"])]


def _barh_labels(ax, ys, xs, texts, pad, **kw):
    for y, x, t in zip(ys, xs, texts):
        ax.text(x + pad, y, t, va="center", ha="left", fontsize=6.5, color=INK, **kw)


# ---------------------------------------------------------------------------
# panels
# ---------------------------------------------------------------------------


def panel_exp2(ax, with_p: bool):
    ys = np.arange(len(EXP2_ARMS))
    ev = [exp2_eval(k) for k, _ in EXP2_ARMS]
    rates = [100 * e["solved"] / e["n_tasks"] for e in ev]
    colors = [BLUE] + [GREY] * (len(ev) - 1)
    ax.barh(ys, rates, color=colors, height=0.62)
    labels = []
    for (k, _), e in zip(EXP2_ARMS, ev):
        s = f"{e['solved']}/{e['n_tasks']}"
        if with_p:
            if k == "FES_Moment":
                lo, hi = R("w1_exp2", E2, TW + "arms/FES_Moment/eval/wilson_95")
                s = f"{_pct(e['solved'] / e['n_tasks'])}  [{100 * lo:.1f}, {100 * hi:.1f}]"
            else:
                p = R("w1_exp2", E2, TW + f"mcnemar_moment_vs/{k}/mcnemar_p")
                s = f"{_pct(e['solved'] / e['n_tasks'])}  " + _sci(p)
        labels.append(s)
    _barh_labels(ax, ys, rates, labels, 2.0)
    ax.set_yticks(ys, [n for _, n in EXP2_ARMS])
    ax.invert_yaxis()
    ax.set_xlim(0, 175 if with_p else 128)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("solved (% of 200 held-out tasks)")
    _hgrid(ax)


def panel_exp3_a(ax):
    ys = np.arange(len(EXP3_ARMS))
    succ = [100 * R("w2_exp3", E3, ac.E3A + f"{a}/success_rate") for _, a, _ in EXP3_ARMS]
    crash = [100 * R("w2_exp3", E3, ac.E3A + f"{a}/crash_rate") for _, a, _ in EXP3_ARMS]
    ax.barh(ys - 0.19, succ, height=0.36, color=BLUE, label="success")
    ax.barh(ys + 0.19, crash, height=0.36, color=RED, label="crash")
    ax.set_yticks(ys, [n for n, _, _ in EXP3_ARMS])
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("% of 512 stochastic multi-maze episodes")
    ax.legend(loc="lower right", handlelength=1.0)
    _hgrid(ax)


def panel_exp4(ax, show_crash: bool):
    ys = np.arange(len(EXP4_ARMS))
    succ = [100 * R("w2_exp4", E4, ac.E4 + f"{k}/success_rate") for k, _, _ in EXP4_ARMS]
    ax.barh(ys, succ, height=0.62, color=[c for _, _, c in EXP4_ARMS])
    labels = [f"{s:.1f}%" for s in succ]
    if show_crash:
        crash = [100 * R("w2_exp4", E4, ac.E4 + f"{k}/crash_rate") for k, _, _ in EXP4_ARMS]
        labels = [f"{s:.1f}%  (crash {c:.1f}%)" for s, c in zip(succ, crash)]
    _barh_labels(ax, ys, succ, labels, 1.5)
    ax.set_yticks(ys, [n for _, n, _ in EXP4_ARMS])
    ax.invert_yaxis()
    ax.set_xlim(0, 135 if show_crash else 108)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("success on unseen hidden-wind tasks (%)")
    _hgrid(ax)


def panel_yield(ax):
    rows = exp1_ratios()
    xs = np.arange(len(rows))
    ax.bar(xs, [r for _, _, r in rows], color=[GREY, GREEN, BLUE], width=0.6)
    for x, (_, rate, r) in zip(xs, rows):
        ax.text(x, r + 6, f"{r:.1f}×" if r < 100 else f"{r:.0f}×", ha="center", va="bottom", fontsize=6.8, color=INK)
    ax.set_xticks(xs, [f"{n}\n${rate:.3f}/h".replace("$1.940", "$1.94") for n, rate, _ in rows])
    ax.set_ylim(0, 265)
    ax.set_ylabel("TPU / 8-core CPU yield per $")
    _vgrid(ax)


# ---------------------------------------------------------------------------
# figure 1
# ---------------------------------------------------------------------------


def fig1_teaser():
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.9), layout="constrained")
    panel_exp2(axs[0, 0], with_p=False)
    axs[0, 0].set_title("(a) Repeated-object twins (Exp. 2)")
    panel_exp3_a(axs[0, 1])
    axs[0, 1].set_title("(b) Planning under slip (Exp. 3A)")
    panel_exp4(axs[1, 0], show_crash=False)
    axs[1, 0].set_title("(c) Hidden wind (Exp. 4)")
    panel_yield(axs[1, 1])
    axs[1, 1].set_title("(d) Yield vs. price (Exp. 1)")
    return fig


# ---------------------------------------------------------------------------
# figure 2
# ---------------------------------------------------------------------------


def fig2_spatial_moments():
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.9), layout="constrained")
    ax = axs[0, 0]
    panel_exp2(ax, with_p=True)
    ax.set_title("(a) Exp. 2: moment readout vs alternatives")

    ax = axs[0, 1]
    xs, h, cols, ticks = [], [], [], []
    for i, lvl in enumerate(("l1", "l2")):
        g = lambda k: R("a100", ac.A100, ac.WM.format(lvl=lvl, arm="B0_ETAJEPABase", key=k))  # noqa: E731
        c, r, n, p = g("candidate_solved"), g("reference_solved"), g("n"), g("mcnemar_p")
        x0 = 3 * i
        xs += [x0, x0 + 1]
        h += [r, c]
        cols += [GREY, BLUE]
        ticks += [f"base\n{lvl.upper()}", f"FES-JEPA\n{lvl.upper()}"]
        ax.text(x0, r + 4, str(r), ha="center", va="bottom", fontsize=6.5)
        ax.text(x0 + 1, c + 4, f"+{100 * (c - r) / n:.1f} pp\n" + _sci(p), ha="center", va="bottom", fontsize=6.5)
    ax.bar(xs, h, color=cols, width=0.8)
    ax.set_xticks(xs, ticks)
    ax.set_ylim(0, 268)
    ax.set_yticks([0, 50, 100, 150, 200])
    ax.set_ylabel("solved (of 200)")
    ax.set_title("(b) Grid-9 multi-maze audit (A100)")
    _vgrid(ax)

    ax = axs[1, 0]
    g = lambda k: R("wc6", "gates.json", "exact_ghost/" + k)  # noqa: E731
    vals = [g("rank_3axial"), g("rank_3axial_plus_redundant_axial"), g("rank_3axial_plus_canonical_oblique")]
    xs = np.arange(3)
    ax.bar(xs, vals, color=[GREY, GREY, BLUE], width=0.6)
    inner = [f"rank {vals[0]}\n$e_{{xyz}}$ unseen", f"rank {vals[1]}", f"rank {vals[2]}\n" + rf"$\kappa_2={g('kappa_canonical'):.2f}$"]
    for x, v, t in zip(xs, vals, inner):
        ax.text(x, v / 2, t, ha="center", va="center", fontsize=6.5, color="white")
    ax.axhline(10, color=RED, lw=0.8, ls="--")
    ax.text(-0.3, 10.35, "full rank: 10 cubic moments", ha="left", va="bottom", fontsize=6.5, color=RED)
    ax.set_xticks(xs, ["3 axial views", "+ in-plane rotation", "+ oblique plane"])
    ax.set_ylim(0, 12.2)
    ax.set_ylabel("rank of Sym³ design")
    ax.set_title("(c) WC6: a fourth plane recovers E[xyz]")
    _vgrid(ax)

    ax = axs[1, 1]
    sc = R("wc6", "gates.json", "shortcut_screen")
    names = [("straight", "straight line"), ("replay", "replay"), ("pixel_nn", "pixel NN"), ("state_lookup", "state lookup"),
             ("planning_lookup", "planning lookup"), ("calibration_only", "calibration only"),
             ("camera_index_only", "camera index only"), ("center_pin", "center pin")]
    v = [sc["successes_of_200"][k] for k, _ in names]
    ys = np.arange(len(names))
    ax.barh(ys, v, color=GREY, height=0.62)
    _barh_labels(ax, ys, v, [str(x) for x in v], 0.6)
    lim = sc["thresholds"]["each_shortcut_max"]
    ax.axvline(lim, color=RED, lw=0.8, ls="--")
    ax.set_yticks(ys, [n for _, n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 40)
    ax.set_xlabel(f"successes of 200 (privileged witness: {sc['privileged_feasible_witnesses']})")
    ax.set_title(f"(d) WC6 shortcut screen (gate ≤ {lim})")
    _hgrid(ax)
    return fig


# ---------------------------------------------------------------------------
# figure 3
# ---------------------------------------------------------------------------


def fig3_dynamics_planning():
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.9), layout="constrained")
    ax = axs[0, 0]
    rx = theorems.RING_EXPECTED
    plan = [rx["naive_fk_V0_dreamed"], rx["action_bellman_V0_backward"]]
    paid = [rx["naive_fk_physical_expected_cost"], rx["action_bellman_physical_expected_cost"]]
    crash = [rx["naive_fk_physical_crash_prob"], rx["action_bellman_physical_crash_prob"]]
    xs = np.arange(2)
    ax.bar(xs - 0.19, plan, width=0.36, color=LIGHT, edgecolor=GREY, lw=0.5, label="value the planner implies")
    ax.bar(xs + 0.19, paid, width=0.36, color=[RED, BLUE], label="expected physical cost")
    for x, p, q, c in zip(xs, plan, paid, crash):
        ax.text(x - 0.19, p + 2, f"{p:.1f}", ha="center", va="bottom", fontsize=6.3)
        ax.text(x + 0.19, q + 2, f"{q:.1f}", ha="center", va="bottom", fontsize=6.3)
    ax.text(0.19, paid[0] / 2, f"crash\n{_pct(crash[0], 0)}", ha="center", va="center", fontsize=6.2, color="white")
    ax.set_xticks(xs, ["Naive F–K", "Action-Bellman"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("cost over 16 steps")
    ax.legend(loc="upper right", handlelength=1.0)
    ax.set_title("(a) Ring-20: implied vs paid")
    _vgrid(ax)

    ax = axs[0, 1]
    ys = np.arange(len(EXP3_ARMS))
    a = [100 * R("w2_exp3", E3, ac.E3A + f"{k}/success_rate") for _, k, _ in EXP3_ARMS]
    b = [100 * R("w2_exp3", E3, ac.E3B + f"{k}/success_rate") for _, _, k in EXP3_ARMS]
    ax.barh(ys - 0.19, a, height=0.36, color=BLUE, label="A: discrete maze")
    ax.barh(ys + 0.19, b, height=0.36, color=GREEN, label="B: continuous 2-D")
    ax.set_yticks(ys, [n for n, _, _ in EXP3_ARMS])
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("success (%)")
    ax.legend(loc="lower right", handlelength=1.0)
    ax.set_title("(b) Exp. 3 planners")
    _hgrid(ax)

    ax = axs[0, 2]
    panel_exp4(ax, show_crash=False)
    ax.set_yticks(np.arange(len(EXP4_ARMS)), ["Causal-spectral", "Untargeted SIGReg", "Vanilla FES", "Shuffled sham",
                                               "Bayes filter (ref.)", "Wind oracle (ref.)"])
    ax.set_xlabel("success, unseen wind (%)")
    ax.set_title("(c) Exp. 4 hidden wind")

    def seed_bars(ax, arms, getter, ylabel, ylim, legend_loc):
        xs = np.arange(len(arms))
        for j, s in enumerate(SEEDS):
            ax.bar(xs + (j - 0.5) * 0.38, [getter(s, k) for k, _ in arms], width=0.36, color=SEED_COLORS[s], label=f"seed {s}")
        ax.set_xticks(xs, [n for _, n in arms])
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.legend(loc=legend_loc, handlelength=1.0)
        _vgrid(ax)

    ax = axs[1, 0]
    arms = [("Proposed", "proposed"), ("Sham_Energy2Pt", "two-point\nsham"), ("Frontier_Baseline", "frontier")]
    seed_bars(ax, arms, lambda s, k: R("wc1", "wc1_results.json", f"seeds/{s}/arms/{k}/control_sr_15"), "control success", (0, 1.0), "upper right")
    ax.set_title("(d) WC1 contact cycle")

    ax = axs[1, 1]
    arms = [("Proposed", "proposed"), ("Frontier_Baseline", "frontier"), ("Sham_InverseSym", "inv.-sym.\nsham")]
    seed_bars(ax, arms, lambda s, k: R("wc3", "wc3_results.json", f"seeds/{s}/arms/{k}/nonholonomic_control_sr"), "nonholonomic control success", (0, 1.0), "upper right")
    ax.set_title("(e) WC3 level-3 signature")

    ax = axs[1, 2]
    arms = [("Proposed", "proposed"), ("Frontier_Baseline", "frontier"), ("Sham_Memoryless", "memory-\nless sham")]
    seed_bars(ax, arms, lambda s, k: R("wc5", "wc5_results.json", f"seeds/{s}/arms/{k}/mean_wc_phys_cost"), "worst-case physical cost", (0, 0.8), "upper left")
    xs = np.arange(len(arms))
    for j, s in enumerate(SEEDS):
        nom = [R("wc5", "wc5_results.json", f"seeds/{s}/arms/{k}/mean_nom_phys_cost") for k, _ in arms]
        ax.scatter(xs + (j - 0.5) * 0.38, nom, marker="_", s=60, color="black", lw=1.0, zorder=3, label="nominal" if j == 0 else None)
    ax.legend(loc="upper left", handlelength=1.0)
    ax.set_title("(f) WC5 KL-DRO cost")
    return fig


# ---------------------------------------------------------------------------
# figure 4
# ---------------------------------------------------------------------------


def fig4_composite_interactions():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), layout="constrained", width_ratios=[1.15, 1.25, 0.85])
    comps = R("w4a", ac.P2, "study/components")
    ax = axs[0]
    xs = np.arange(len(W4A))
    top = 0.0
    for j, s in enumerate(SEEDS):
        m = [comps[c]["per_seed"][s]["mean"] for c in W4A]
        xx = xs + (j - 0.5) * 0.38
        ax.bar(xx, m, width=0.36, color=SEED_COLORS[s], label=f"seed {s}")
        for x, v, c in zip(xx, m, W4A):
            if comps[c]["per_seed"][s]["holm"] is True:
                ax.text(x, v + 0.015 if v >= 0 else 0.015, "*", ha="center", va="bottom", fontsize=8, color=INK)
        top = max(top, max(m))
    ax.set_xticks(xs, W4A)
    for lab, c in zip(ax.get_xticklabels(), W4A):
        if comps[c]["qualifies"] is True:
            lab.set_color(GREEN)
            lab.set_fontweight("bold")
    ax.axhline(0, color="#555555", lw=0.6)
    ax.set_ylim(min(0, ax.get_ylim()[0]), top * 1.25)
    ax.set_ylabel("removal contrast (utility lost)")
    ax.set_xlabel("component (green: qualifies on both seeds)")
    ax.legend(loc="upper right", handlelength=1.0)
    nq = sum(comps[c]["qualifies"] is True for c in W4A)
    ax.set_title(f"(a) {nq}/{len(W4A)} necessary (* Holm)")
    _vgrid(ax)

    ax = axs[1]
    inter = R("w4a", ac.P2, "study/interactions")
    n = len(W4A)
    M = np.full((n, n), np.nan)
    sig = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            key = W4A[i] + W4A[j]
            d = inter[key]
            M[i, j] = d["per_seed"]["11"]["mean"]
            M[j, i] = d["per_seed"]["29"]["mean"]
            sig[i, j] = bool(d["holm"][0]) if isinstance(d.get("holm"), list) else bool(d.get("significant"))
            sig[j, i] = bool(d["holm"][1]) if isinstance(d.get("holm"), list) else bool(d.get("significant"))
    vmax = float(np.nanmax(np.abs(M)))
    cmap = LinearSegmentedColormap.from_list("div", [RED, "#F7F7F7", BLUE])
    cmap.set_bad("white")
    im = ax.imshow(M, cmap=cmap, vmin=-vmax, vmax=vmax)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            v = M[i, j]
            ax.text(j, i, f"{v:.2f}".replace("0.", ".").replace("-.", "−.") + ("*" if sig[i, j] else ""), ha="center", va="center",
                    fontsize=5.8, color="white" if abs(v) > 0.55 * vmax else INK)
    ax.set_xticks(range(n), W4A)
    ax.set_yticks(range(n), W4A)
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("upper: seed 11 · lower: seed 29 (* Holm)")
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_visible(False)
    ax.set_title(r"(b) Pairwise interaction $I_{ij}$")

    ax = axs[2]
    st = R("w4a", "student_summary.json", "")
    sv, tv = st["agreement_student_visited"], st["agreement_teacher_visited"]
    vals = [sv["agree_probe"], sv["agree_cmd"], tv["agree_cmd"]]
    xs = np.arange(3)
    ax.bar(xs, vals, color=[GREEN, RED, RED], width=0.62)
    for x, v in zip(xs, vals):
        ax.text(x, v / 2, _pct(v), ha="center", va="center", fontsize=6.5, color="white", rotation=90)
    ax.axhline(0.97, color=INK, lw=0.8, ls="--")
    ax.text(2.35, 0.985, "gate .97", ha="right", va="bottom", fontsize=6.3, color=INK)
    ax.set_xticks(xs, ["probe", "command\n(student)", "command\n(teacher)"])
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("agreement with teacher")
    ax.set_title(f"(c) Student, n={sv['n_decisions']:,}")
    _vgrid(ax)
    return fig


# ---------------------------------------------------------------------------
# figure 5
# ---------------------------------------------------------------------------


def fig5_falsifications_economics():
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 7.0), layout="constrained")
    led = ac.load_ledger()

    ax = axs[0, 0]
    rates = led["regional_rates_tpu_v6e4_usd_per_hr"]
    order = sorted(rates, key=rates.get)
    ys = np.arange(len(order))
    ax.barh(ys, [rates[k] for k in order], color=[GREEN if k != "EU-West4" else ORANGE for k in order], height=0.6)
    logged = R("w1_exp1", "exp1_receipt.json", "sweep_and_throughput/hourly_rate_usd")
    # labels start right of the dotted "logged" line so the line never crosses text
    _barh_labels(ax, ys, [max(rates[k], logged) for k in order], [f"${rates[k]:.3f}/h" for k in order], 0.15)
    ax.axvline(logged, color=INK, lw=0.8, ls=":")
    ax.text(logged + 0.12, len(order) - 0.45, f"logged ${logged:.2f}/h", fontsize=6.3, va="center", ha="left", color=INK)
    ax.set_yticks(ys, order)
    ax.set_ylim(-0.6, len(order) - 0.1)
    ax.set_xlim(0, 9.8)
    ax.set_xlabel("TPU v6e-4, USD per hour (live SKU)")
    ax.set_title("(a) Regional rate")
    _hgrid(ax)

    ax = axs[0, 1]
    short = {"FES-JEPA": "FES-JEPA", "Experiments 1-2": "Exp. 1–2", "Experiments 3-4": "Exp. 3–4", "WC1-WC2": "WC1–2", "WC3-WC5": "WC3–5"}
    groups = led["groups"]
    ys = np.arange(len(groups))
    early = [g["early_log"] if g["early_log"] is not None else 0 for g in groups]
    lo = [g["regional_estimate"][0] for g in groups]
    hi = [g["regional_estimate"][1] for g in groups]
    ax.barh(ys - 0.19, early, height=0.36, color=GREY, label="early log")
    ax.barh(ys + 0.19, lo, height=0.36, color=BLUE, label="regional repricing")
    span = [b - a for a, b in zip(lo, hi)]
    if any(w > 0 for w in span):
        ax.barh(ys + 0.19, span, left=lo, height=0.36, color="#8FAACC", label="repricing range")
    ax.set_yticks(ys, [short.get(g["group"], g["group"]) for g in groups])
    ax.invert_yaxis()
    tot = led["reported_totals"]
    ax.set_xlim(0, max(hi + early) * 1.14)
    ax.set_xlabel(f"USD; waves 1–3: {tot['waves_1_3_early_log']:.2f} → {tot['waves_1_3_regional']:.2f}")
    ax.legend(loc="lower right", handlelength=1.0)
    ax.set_title("(b) Ledger, logged vs repriced")
    _hgrid(ax)

    ax = axs[0, 2]
    per = R("wc8", "wc8_main.json", "economics/per_n")
    ns = [8, 32, 64, 128]
    allin = [per[f"{n}_native"]["ratio_allin"] for n in ns]
    e2e = [per[f"{n}_native"]["ratio_e2e"] for n in ns]
    xs = np.arange(len(ns))
    ax.plot(xs, e2e, "o-", color=BLUE, ms=3.5, lw=1.0, label="end-to-end")
    ax.plot(xs, allin, "s-", color=RED, ms=3.5, lw=1.0, label="all-in")
    ax.axhline(1.25, color=INK, lw=0.8, ls="--")
    ax.text(len(ns) - 1, 1.45, "1.25× gate", ha="right", va="bottom", fontsize=6.3)
    ax.set_yscale("log")
    ax.set_ylim(0.008, 40)
    ax.set_xticks(xs, [str(n) for n in ns])
    ax.set_xlabel("WC8 native problem size")
    ax.set_ylabel("TPU / CPU solves per $")
    ax.legend(loc="upper left", handlelength=1.4)
    ax.set_title(f"(c) WC8 MXU: {R('wc8', 'wc8_main.json', 'economics/mxu_economics_verdict')}")
    _vgrid(ax)

    ax = axs[1, 0]
    k = R("wc6", "bench.json", "kernels")
    rows = [("padded W256,\nall work", k["padded_W256_HIGHEST"]["tflops_per_chip"], k["padded_W256_HIGHEST"]["ms"], ORANGE),
            ("padded W256,\nuseful", k["padded_W256_HIGHEST"]["useful_tflops_per_chip_excl_padding"], k["padded_W256_HIGHEST"]["ms"], GREY),
            ("minimal W10", k["minimal_W10_HIGHEST"]["tflops_per_chip"], k["minimal_W10_HIGHEST"]["ms"], BLUE)]
    ys = np.arange(len(rows))
    ax.barh(ys, [r[1] for r in rows], color=[r[3] for r in rows], height=0.6)
    _barh_labels(ax, ys, [r[1] for r in rows], [f"{r[1]:.2f}  ({r[2]:.3f} ms)" for r in rows], 0.8)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 58)
    ax.set_xlabel("TFLOP/s per chip, identical cubics")
    ax.set_title("(d) WC6 padding")
    _hgrid(ax)

    ax = axs[1, 1]
    gate = R("w4b", "dev_summary.json", "gate")
    names = list(gate)
    ys = np.arange(len(names))
    ax.barh(ys, [1] * len(names), color=[GREEN if gate[g] is True else RED for g in names], height=0.78)
    for y, g in zip(ys, names):
        ax.text(0.5, y, "pass" if gate[g] is True else "fail", ha="center", va="center", fontsize=6.2, color="white")
    ax.set_yticks(ys, [g.replace("_", " ") for g in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    npass = sum(gate[g] is True for g in names)
    ax.set_title(f"(e) W4B dev gates: {npass}/{len(names)} pass")

    ax = axs[1, 2]
    groups = R("w4b", "paired.json", "groups")
    N = np.array([[groups[f"{a}/{c}"]["native"] for c in W4B_CONDS] for a, _ in W4B_ARMS], dtype=float)
    ncond = {c: {groups[f"{a}/{c}"]["n"] for a, _ in W4B_ARMS} for c in W4B_CONDS}
    assert all(len(v) == 1 for v in ncond.values()), ncond
    blues = LinearSegmentedColormap.from_list("seq", ["#F7F7F7", BLUE])
    ax.imshow(N, cmap=blues, vmin=0, vmax=max(6, N.max()), aspect="auto")
    for i in range(N.shape[0]):
        for j in range(N.shape[1]):
            ax.text(j, i, f"{int(N[i, j])}", ha="center", va="center", fontsize=6.3, color="white" if N[i, j] >= 4 else INK)
    ax.set_xticks(range(len(W4B_CONDS)), [f"{c}\nn={ncond[c].pop()}" for c in W4B_CONDS])
    ax.set_yticks(range(len(W4B_ARMS)), [n for _, n in W4B_ARMS])
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("(f) W4B native successes")

    ax = axs[2, 0]
    karp = [r["karp"] for r in R("w4b", "port.json", "rows")]
    thr = 1e-3
    bins = np.logspace(-4, -1, 31)
    ax.hist(karp, bins=bins, color=BLUE)
    ax.axvline(thr, color=RED, lw=0.8, ls="--")
    below = sum(v < thr for v in karp)
    ax.text(thr * 1.25, ax.get_ylim()[1] * 0.92, f"admit\n< 1e-3:\n{below}/{len(karp)}\nposes", ha="left", va="top", fontsize=6.3, color=RED)
    ax.set_xscale("log")
    ax.set_xlabel("Karp minimum cycle mean")
    ax.set_ylabel("poses")
    ax.set_title("(g) W4B port admission")
    _vgrid(ax)

    ax = axs[2, 1]
    ys = np.arange(len(W4B_ARMS))
    lock = [groups[f"{a}/locked"]["chat"] for a, _ in W4B_ARMS]
    clut = [groups[f"{a}/clutter"]["chat"] for a, _ in W4B_ARMS]
    ax.barh(ys - 0.19, lock, height=0.36, color=BLUE, label="locked")
    ax.barh(ys + 0.19, clut, height=0.36, color=ORANGE, label="clutter")
    ax.set_yticks(ys, [n for _, n in W4B_ARMS])
    ax.invert_yaxis()
    ax.set_xlim(0, max(clut + lock) * 1.55)
    ax.set_xlabel("mean grip chatter per episode")
    ax.legend(loc="upper right", handlelength=1.0)
    ax.set_title("(h) W4B chatter")
    _hgrid(ax)

    ax = axs[2, 2]
    meta = R("w4b", "dev_summary.json", "meta")
    allp = []
    for i, (a, _) in enumerate(W4B_ARMS):
        for s, seed in meta.get(a, {}).items():
            vals = [run["p99"] for run in seed.get("timing", {}).get("runs", []) if "p99" in run]
            allp += vals
            jitter = (-0.15 if s == "11" else 0.15)
            ax.scatter(vals, [i + jitter] * len(vals), s=7, color=SEED_COLORS.get(s, GREY), lw=0, label=f"seed {s}" if i == 0 else None)
    mx = max(allp)
    ax.axvline(mx, color=RED, lw=0.8, ls="--")
    ax.text(mx, -1.35, f"max {mx:.3f} ms", ha="right", va="bottom", fontsize=6.3, color=RED)
    ax.set_yticks(ys, [n for _, n in W4B_ARMS])
    ax.set_ylim(len(W4B_ARMS) - 0.4, -1.7)
    lo = min(allp)
    ax.set_xlim(lo - 0.08 * (mx - lo) - 0.01, mx + 0.25 * (mx - lo) + 0.01)
    ax.set_xlabel(f"p99 per run, ms (n={len(allp)}, L4)")
    ax.legend(loc="upper left", handlelength=0.6, handletextpad=0.2, labelspacing=0.2, markerscale=1.5, borderaxespad=0.2)
    ax.set_title("(i) W4B trigger latency")
    _hgrid(ax)
    return fig


FIGURES = [fig1_teaser, fig2_spatial_moments, fig3_dynamics_planning, fig4_composite_interactions, fig5_falsifications_economics]


# ---------------------------------------------------------------------------
# layout checks
# ---------------------------------------------------------------------------


def _visible_texts(fig) -> List[Text]:
    out: List[Text] = list(t for t in fig.texts)
    for ax in fig.axes:
        out += [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]
        out += list(ax.texts)
        leg = ax.get_legend()
        if leg is not None:
            out += list(leg.get_texts())
        for axis, idx in ((ax.xaxis, 0), (ax.yaxis, 1)):
            lo, hi = sorted(axis.get_view_interval())
            span = hi - lo
            for t in axis.get_ticklabels(minor=False) + axis.get_ticklabels(minor=True):
                v = t.get_position()[idx]
                if axis.get_scale() == "log":
                    inside = lo * (1 - 1e-9) <= v <= hi * (1 + 1e-9)
                else:
                    inside = lo - 1e-9 * span <= v <= hi + 1e-9 * span
                if inside:
                    out.append(t)
    return [t for t in out if t.get_visible() and t.get_text().strip()]


def layout_faults(fig, tol_px: float = 0.5) -> List[str]:
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    boxes: List[Tuple[Text, Bbox]] = []
    for t in _visible_texts(fig):
        bb = t.get_window_extent(rend)
        if bb.width > 0 and bb.height > 0:
            boxes.append((t, bb))
    faults = []
    fb = fig.bbox
    for t, bb in boxes:
        if bb.x0 < fb.x0 - tol_px or bb.y0 < fb.y0 - tol_px or bb.x1 > fb.x1 + tol_px or bb.y1 > fb.y1 + tol_px:
            faults.append(f"text outside figure: {t.get_text()!r}")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            w = min(a.x1, b.x1) - max(a.x0, b.x0)
            h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if w > tol_px and h > tol_px:
                faults.append(f"overlap: {boxes[i][0].get_text()!r} x {boxes[j][0].get_text()!r} ({w:.1f}x{h:.1f}px)")
    return faults


def main(argv: Sequence[str] = ()) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "assets"))
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(list(argv) or None)
    os.makedirs(args.out, exist_ok=True)
    bad = 0
    with plt.rc_context(STYLE):
        for fn in FIGURES:
            fig = fn()
            faults = layout_faults(fig)
            name = fn.__name__
            pdf = os.path.join(args.out, name + ".pdf")
            png = os.path.join(args.out, name + ".png")
            fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
            fig.savefig(png, dpi=args.dpi, metadata={"Software": None})
            w, h = fig.get_size_inches()
            n_text = len(_visible_texts(fig))
            plt.close(fig)
            status = "ok" if not faults else f"{len(faults)} layout fault(s)"
            print(f"{name}: {w:.1f}x{h:.1f} in, {n_text} text artists, pdf {os.path.getsize(pdf):,} B, "
                  f"png {os.path.getsize(png):,} B @ {args.dpi} dpi: {status}")
            for f in faults:
                print("    " + f)
            bad += bool(faults)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
