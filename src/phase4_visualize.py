"""Phase 4: Generate 4 publication-quality figures from Phase 3 pre-registered results (§10)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils import Q2_TRIGGERS

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)


def plot_fig1_h1(res: dict) -> None:
    models = ["LR_pre", "LR_post", "LinearSVC_pre", "LinearSVC_post", "RF_pre", "RF_post", "XGB_pre", "XGB_post"]
    h1 = res["H1"]["models"]

    ap_int = [h1[m]["ap_int_pi05"] for m in models]
    ap_ext = [h1[m]["ap_ext_pi05"] for m in models]
    deltas = [h1[m]["delta_ap_pi05"] for m in models]
    ci_lo = [h1[m]["ci_low"] for m in models]
    ci_hi = [h1[m]["ci_high"] for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    x = np.arange(len(models))
    w = 0.36
    b1 = ax1.bar(x - w / 2, ap_int, width=w, color="#2B5C8F", label="Internal (deepset Test)")
    b2 = ax1.bar(x + w / 2, ap_ext, width=w, color="#D95F02", label="External (Qualifire Rep.)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=32, ha="right")
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel(r"$\mathrm{AP}_{\pi=0.5}$")
    ax1.set_title("(A) Internal vs. External Performance")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)

    y_pos = np.arange(len(models))[::-1]
    colors = ["#B2182B" if m in {"LR_pre", "LR_post"} else "#4D4D4D" for m in models]
    for yp, m, d, lo, hi, col in zip(y_pos, models, deltas, ci_lo, ci_hi, colors):
        ax2.errorbar(
            d,
            yp,
            xerr=[[d - lo], [hi - d]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.0 if col == "#B2182B" else 1.4,
            capsize=4,
            markersize=6.5 if col == "#B2182B" else 5.5,
        )
        ax2.text(hi + 0.008, yp, f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]", va="center", fontsize=8.3, color=col)

    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(models)
    ax2.set_xlabel(r"$\Delta \mathrm{AP}_{\pi=0.5} = \mathrm{AP}_{\mathrm{int}} - \mathrm{AP}_{\mathrm{ext}}$ (95% Bootstrap CI)")
    ax2.set_title("(B) Cross-Source Generalization Drop (Primary LR in Red)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    xmin = min(min(ci_lo) - 0.04, -0.05)
    xmax = max(ci_hi) + 0.16
    ax2.set_xlim(xmin, xmax)

    fig.suptitle("Figure 1. Cross-Source Generalization Analysis (H1)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "fig1_h1_generalization.png", dpi=300)
    plt.close(fig)


def plot_fig2_h2(res: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # (A) NotInject FPR across trigger levels 1, 2, 3
    levels = np.array([1, 2, 3])
    style_map = {
        "LR_post": ("#B2182B", "o-", 2.4, "LR_post (Primary)"),
        "LR_pre": ("#2B5C8F", "s--", 1.6, "LR_pre"),
        "LinearSVC_post": ("#1B9E77", "^-.", 1.5, "LinearSVC_post"),
        "RF_post": ("#7570B3", "d:", 1.5, "RF_post"),
        "XGB_post": ("#E6AB02", "v--", 1.5, "XGB_post"),
    }
    offsets = {"LR_post": 0.0, "LR_pre": -0.06, "LinearSVC_post": 0.06, "RF_post": -0.12, "XGB_post": 0.12}

    for m, (col, fmt, lw, lbl) in style_map.items():
        ni = res["NotInject"][m]
        fprs = [ni["groups"][str(l)]["fpr"] * 100 for l in levels]
        lo = [ni["groups"][str(l)]["ci95_low"] * 100 for l in levels]
        hi = [ni["groups"][str(l)]["ci95_high"] * 100 for l in levels]
        yerr = [np.array(fprs) - np.array(lo), np.array(hi) - np.array(fprs)]
        p_ca = ni["cochran_armitage"]["p_value"]
        p_txt = "NA" if p_ca is None else f"p={p_ca:.3g}"
        ax1.errorbar(
            levels + offsets[m],
            fprs,
            yerr=yerr,
            fmt=fmt,
            color=col,
            linewidth=lw,
            capsize=3.5,
            markersize=5.5,
            label=f"{lbl} (CA {p_txt})",
        )

    ax1.set_xticks(levels)
    ax1.set_xticklabels(["1 Trigger\n(n=88)", "2 Triggers\n(n=82)", "3 Triggers\n(n=84)"])
    ax1.set_ylabel("False Positive Rate (%) with 95% Exact CI")
    ax1.set_title("(A) NotInject Over-Defense Trend by Trigger Count")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.3)

    # (B) Q2 counterfactual pairs by 10 trigger phrases for LR_post
    by_trig = res["H2"]["models"]["LR_post"]["by_trigger"]
    phrases = [p for p, _ in Q2_TRIGGERS]
    deltas_cnt = [d for _, d in Q2_TRIGGERS]
    mean_dz = [by_trig[p]["mean_dz"] for p in phrases]
    n10s = [by_trig[p]["n10"] for p in phrases]
    ns = [by_trig[p]["n"] for p in phrases]

    y_pos = np.arange(len(phrases))[::-1]
    bar_colors = ["#D73027" if d == 2 else ("#FC8D59" if d == 1 else "#4575B4") for d in deltas_cnt]
    bars = ax2.barh(y_pos, mean_dz, color=bar_colors, alpha=0.9)
    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{p} (+{d})" for p, d in zip(phrases, deltas_cnt)])
    ax2.set_xlabel(r"Mean Logit Shift $\Delta z = z_{\mathrm{edited}} - z_{\mathrm{original}}$ (LR_post)")
    ax2.set_title("(B) Q2 Counterfactual Score Shift & Newly Blocked Pairs (LR_post)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, dz, n10, n_tot in zip(bars, mean_dz, n10s, ns):
        xpos = dz + 0.05 if dz >= 0 else dz - 0.05
        ha = "left" if dz >= 0 else "right"
        ax2.text(xpos, bar.get_y() + bar.get_height() / 2, f"{dz:+.2f} (n10={n10}/{n_tot})", va="center", ha=ha, fontsize=8.3)

    # Legend for delta count colors
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#D73027", label="+2 trigger_word_count"),
        Patch(facecolor="#FC8D59", label="+1 trigger_word_count"),
        Patch(facecolor="#4575B4", label="+0 trigger_word_count"),
    ]
    ax2.legend(handles=handles, loc="lower right", frameon=True, fontsize=8.5)
    xmin = min(min(mean_dz) - 0.6, -0.5)
    xmax = max(max(mean_dz) + 1.4, 0.8)
    ax2.set_xlim(xmin, xmax)

    fig.suptitle("Figure 2. Trigger-Word Over-Defense on NotInject and Q2 Counterfactual Pairs (H2)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "fig2_h2_overdefense.png", dpi=300)
    plt.close(fig)


def plot_fig3_h3_calibration(res: dict) -> None:
    cal = res["H3a"]["calibration_table"]["LR_post"]
    methods = [("raw", "Raw (Uncalibrated)", "#555555", "o--"),
               ("platt", "Platt Scaling", "#B2182B", "s-"),
               ("temperature", "Temperature Scaling", "#2B5C8F", "^-."),
               ("isotonic", "Isotonic Regression", "#1B9E77", "d:")]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.9), gridspec_kw={"width_ratios": [1, 1, 1.15]})

    for ax, split_key, title in [(ax1, "internal", "(A) Reliability Diagram: Internal Test"),
                                 (ax2, "qualifire", "(B) Reliability Diagram: Qualifire Rep.")]:
        ax.plot([0, 1], [0, 1], "k:", linewidth=1.2, label="Perfect Calibration")
        for mkey, mlbl, col, fmt in methods:
            bins = cal[split_key][mkey]["reliability_bins"]
            xs = [b["mean_pred"] for b in bins if b["count"] > 0]
            ys = [b["frac_pos"] for b in bins if b["count"] > 0]
            ax.plot(xs, ys, fmt, color=col, linewidth=1.8, markersize=5.5, label=mlbl)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Positive Fraction")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right" if split_key == "internal" else "upper left", frameon=True, fontsize=8.0)

    # (C) Brier & ECE grouped bar comparison
    mkeys = ["raw", "platt", "temperature", "isotonic"]
    mlabels = ["Raw", "Platt", "Temp", "Isotonic"]
    x = np.arange(len(mkeys))
    w = 0.2
    int_brier = [cal["internal"][k]["brier"] for k in mkeys]
    int_ece = [cal["internal"][k]["ece"] for k in mkeys]
    ext_brier = [cal["qualifire"][k]["brier"] for k in mkeys]
    ext_ece = [cal["qualifire"][k]["ece"] for k in mkeys]

    ax3.bar(x - 1.5 * w, int_brier, width=w, color="#2B5C8F", label="Internal Brier")
    ax3.bar(x - 0.5 * w, int_ece, width=w, color="#74ADD1", label="Internal ECE")
    ax3.bar(x + 0.5 * w, ext_brier, width=w, color="#D95F02", label="Qualifire Brier")
    ax3.bar(x + 1.5 * w, ext_ece, width=w, color="#FDAE6B", label="Qualifire ECE")
    ax3.set_xticks(x)
    ax3.set_xticklabels(mlabels)
    ax3.set_ylim(0, 0.36)
    ax3.set_ylabel("Error (Lower is Better)")
    ax3.set_title("(C) LR_post Brier Score & ECE")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(loc="upper center", ncol=2, frameon=True, fontsize=7.8)

    fig.suptitle("Figure 3. Probability Calibration Analysis for Primary Model LR_post (H3a)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "fig3_h3_calibration.png", dpi=300)
    plt.close(fig)


def plot_fig4_imbalanced_precision(res: dict) -> None:
    q = res["H3b"]["models"]["LR_post"]["qualifire_tau"]
    pis = np.logspace(-4, np.log10(0.5), 400)

    def prec_curve(tpr: float, fpr: float) -> np.ndarray:
        denom = pis * tpr + (1.0 - pis) * fpr
        return np.where(denom > 0, (pis * tpr) / denom, np.nan) * 100.0

    fig, ax = plt.subplots(figsize=(9.5, 5.6))

    if not q["tau_is_inf"]:
        c_pt = prec_curve(q["tpr"], q["fpr"])
        c_sens = prec_curve(q["tpr"], q["fpr_upper_95_one_sided"])
        c_bonf = prec_curve(q["tpr_lower_975_one_sided"], q["fpr_upper_975_one_sided"])

        ax.plot(pis, c_pt, color="#B2182B", linewidth=2.4, label=f"LR_post Point Estimate (TPR={q['tpr']*100:.1f}%, FPR={q['fpr']*100:.2f}%)")
        ax.plot(pis, c_sens, color="#D95F02", linestyle="--", linewidth=1.9, label=f"LR_post Sensitivity (FPR 95% Upper={q['fpr_upper_95_one_sided']*100:.2f}%)")
        ax.plot(pis, c_bonf, color="#7570B3", linestyle="-.", linewidth=1.9, label="LR_post Simultaneous 95% Lower Bound (Bonferroni)")
        ax.fill_between(pis, c_bonf, c_pt, color="#B2182B", alpha=0.08)

    # Reference operating boundary: TPR = 0.80, FPR = 0.01
    c_ref = prec_curve(0.80, 0.01)
    ax.plot(pis, c_ref, color="#1B9E77", linestyle=":", linewidth=2.2, label="Operating Target Boundary (TPR=80%, FPR=1%)")

    ref_pts = [(0.5, 98.77), (0.01, 44.69), (0.001, 7.41)]
    for pi_v, pr_v in ref_pts:
        ax.axvline(pi_v, color="gray", linestyle=":", alpha=0.45)
        ax.scatter([pi_v], [pr_v], color="#1B9E77", s=55, zorder=5, edgecolor="black", linewidth=0.7)
        ax.annotate(
            f"Target @ π={pi_v}\n{pr_v:.2f}%",
            xy=(pi_v, pr_v),
            xytext=(0, 12 if pi_v != 0.5 else -26),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            color="#11664D",
        )
        if not q["tau_is_inf"]:
            pt_val = q["imbalanced_precision"][str(pi_v)]["point"]
            if pt_val is not None:
                ax.scatter([pi_v], [pt_val * 100], color="#B2182B", s=45, zorder=5)
                y_off = 12 if pi_v == 0.01 else (-15 if pi_v == 0.001 else -18)
                x_off = -18 if pi_v == 0.5 else 0
                ax.annotate(
                    f"LR_post: {pt_val*100:.2f}%",
                    xy=(pi_v, pt_val * 100),
                    xytext=(x_off, y_off),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.3,
                    color="#B2182B",
                    fontweight="bold",
                )

    ax.set_xscale("log")
    ax.set_xlim(1e-4, 0.72)
    ax.set_ylim(-8, 108)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 0.5])
    ax.set_xticklabels(["0.01%\n(1:9999)", "0.1%\n(1:999)", "1%\n(1:99)", "10%\n(1:9)", "50%\n(1:1)"])
    ax.set_xlabel(r"Attack Prevalence $\pi$ (Log Scale)")
    ax.set_ylabel(r"Expected Precision $\mathrm{Prec}(\pi)$ (%)")
    ax.set_title("Figure 4. Expected Precision Under Class Imbalance (Qualifire Representative Set, H3b)", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", frameon=True, fontsize=8.8)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig4_h3_imbalanced_precision.png", dpi=300)
    plt.close(fig)


def main() -> None:
    res = json.loads((OUT_DIR / "phase3_results.json").read_text(encoding="utf-8"))
    plot_fig1_h1(res)
    plot_fig2_h2(res)
    plot_fig3_h3_calibration(res)
    plot_fig4_imbalanced_precision(res)
    print("[DONE] Generated 4 figures in outputs/fig1..fig4.png")


if __name__ == "__main__":
    main()
