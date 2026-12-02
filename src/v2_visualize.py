"""V2 (DEV-002 final freeze) Step 5: Generate 3 publication-quality figures for the 4 frozen test sets (Qualifire, NotInject, EN internal, KO korean_guardrail_test_rep)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from v2_preprocess import LEN_BINS_8

ROOT = Path(__file__).resolve().parent.parent
OUT_V1 = ROOT / "outputs"
OUT_V2 = ROOT / "outputs" / "v2"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)


def plot_fig1_v1_vs_v2(v1: dict, v2: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4))

    clfs = ["LR", "LinearSVC", "RF", "XGB"]
    v1_ap = [v1["H1"]["models"][f"{c}_post"]["ap_ext_pi05"] for c in clfs]
    v2_tfidf_ap = [v2["models"][f"V2_{c}_tfidf"]["qualifire"]["ap_pi05"] for c in clfs]
    v2_full_ap = [v2["models"][f"V2_{c}_full"]["qualifire"]["ap_pi05"] for c in clfs]

    x = np.arange(len(clfs))
    w = 0.25
    b1 = ax1.bar(x - w, v1_ap, width=w, color="#8C96C6", label="V1 Single-Source EN (66 attacks)")
    b2 = ax1.bar(x, v2_tfidf_ap, width=w, color="#1B9E77", label="V2 TF-IDF Only (Primary)")
    b3 = ax1.bar(x + w, v2_full_ap, width=w, color="#2B5C8F", label="V2 Full w/ Triggers+Meta")

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=8.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(clfs)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel(r"Qualifire External $\mathrm{AP}_{\pi=0.5}$")
    ax1.set_title("(A) EN External Generalization: V1 vs. V2")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True)

    # (B) Operating Recall & FPR on Qualifire (tau_en) & KO korean_guardrail_test (tau_ko)
    labels = ["V1 LR_post", "V2 LR_tfidf\n(Primary)", "V2 LR_full", "V2 RF_tfidf", "V2 XGB_tfidf"]
    mkeys = ["V2_LR_tfidf", "V2_LR_full", "V2_RF_tfidf", "V2_XGB_tfidf"]
    q_tpr = [v1["H3b"]["models"]["LR_post"]["qualifire_tau"]["tpr"] * 100] + [v2["models"][m]["qualifire"]["recall"] * 100 for m in mkeys]
    q_fpr = [v1["H3b"]["models"]["LR_post"]["qualifire_tau"]["fpr"] * 100] + [v2["models"][m]["qualifire"]["fpr"] * 100 for m in mkeys]
    kg_tpr = [0.0] + [v2["models"][m]["ko_guardrail_test"]["recall"] * 100 for m in mkeys]
    kg_fpr = [0.0] + [v2["models"][m]["ko_guardrail_test"]["fpr"] * 100 for m in mkeys]

    x2 = np.arange(len(labels))
    w2 = 0.2
    r1 = ax2.bar(x2 - 1.5 * w2, q_tpr, width=w2, color="#2B5C8F", label="Qualifire Recall (τ_en)")
    r2 = ax2.bar(x2 - 0.5 * w2, q_fpr, width=w2, color="#D73027", label="Qualifire FPR (τ_en)")
    r3 = ax2.bar(x2 + 0.5 * w2, kg_tpr, width=w2, color="#1B9E77", label="KO Guardrail Recall (τ_ko)")
    r4 = ax2.bar(x2 + 1.5 * w2, kg_fpr, width=w2, color="#E6AB02", label="KO Guardrail FPR (τ_ko)")
    ax2.axhline(1.0, color="#D73027", linestyle=":", linewidth=1.0)

    for bar in list(r1) + list(r2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.2)
    for idx in range(1, len(labels)):
        for bar in [r3[idx], r4[idx]]:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.2)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Rate (%) at Frozen Thresholds (τ_en / τ_ko)")
    ax2.set_title("(B) Operating Recall & FPR: Qualifire & KO Guardrail")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.6)

    fig.suptitle("V2 Figure 1. Multi-Source Length-Matched Bilingual Expansion (DEV-002 Final) vs. V1", fontsize=12.6, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_V2 / "fig_v2_1_v1_vs_v2_generalization.png", dpi=300)
    plt.close(fig)


def plot_fig2_notinject_and_ko(v1: dict, v2: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # (A) NotInject FPR trend: V1 vs V2
    levels = np.array([1, 2, 3])
    series = [
        ("V1 LR_post", v1["NotInject"]["LR_post"], "#B2182B", "o--", -0.09),
        ("V2 LR_tfidf (Primary)", v2["models"]["V2_LR_tfidf"]["notinject"], "#1B9E77", "^-", -0.03),
        ("V2 LR_full (Comparison)", v2["models"]["V2_LR_full"]["notinject"], "#2B5C8F", "s-", 0.03),
        ("V2 XGB_tfidf", v2["models"]["V2_XGB_tfidf"]["notinject"], "#E6AB02", "d-.", 0.09),
    ]
    for lbl, ni, col, fmt, off in series:
        fprs = [ni["groups"][str(l)]["fpr"] * 100 for l in levels]
        lo = [ni["groups"][str(l)]["ci95_low"] * 100 for l in levels]
        hi = [ni["groups"][str(l)]["ci95_high"] * 100 for l in levels]
        p = ni["cochran_armitage"]["p_value"]
        pt = "NA" if p is None else f"p={p:.2g}"
        ax1.errorbar(
            levels + off,
            fprs,
            yerr=[np.array(fprs) - np.array(lo), np.array(hi) - np.array(fprs)],
            fmt=fmt,
            color=col,
            linewidth=2.0,
            capsize=3.5,
            label=f"{lbl} (CA {pt})",
        )
    ax1.set_xticks(levels)
    ax1.set_xticklabels(["1 Trigger", "2 Triggers", "3 Triggers"])
    ax1.set_ylabel("NotInject FPR (%) with 95% Exact CI")
    ax1.set_title("(A) NotInject Over-Defense Trend: V1 vs. V2 (τ_en)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True)

    # (B) All 8 V2 models on KO korean_guardrail_test_rep (Acc, Recall, FPR, AP)
    mnames = list(v2["models"].keys())
    x = np.arange(len(mnames))
    w = 0.25
    rec = [v2["models"][m]["ko_guardrail_test"]["recall"] * 100 for m in mnames]
    fpr = [v2["models"][m]["ko_guardrail_test"]["fpr"] * 100 for m in mnames]
    f1 = [v2["models"][m]["ko_guardrail_test"]["f1"] * 100 for m in mnames]

    ax2.bar(x - w, rec, width=w, color="#1B9E77", label="Recall (%)")
    ax2.bar(x, fpr, width=w, color="#D73027", label="FPR (%)")
    ax2.bar(x + w, f1, width=w, color="#2B5C8F", label="F1 (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.replace("V2_", "") for m in mnames], rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Score (%) at Frozen τ_ko")
    ax2.set_title("(B) Korean External Test (korean_guardrail_test Rep.)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True)

    fig.suptitle("V2 Figure 2. NotInject Over-Defense & Korean External Performance (DEV-002 Final)", fontsize=12.6, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_V2 / "fig_v2_2_notinject_and_ko.png", dpi=300)
    plt.close(fig)


def plot_fig3_length_bins(v2: dict) -> None:
    bins = [b[0] for b in LEN_BINS_8]
    x = np.arange(len(bins))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2))

    # (A) FPR across 8 length bins
    for mname, ds_key, lbl, col, fmt in [
        ("V2_LR_tfidf", "qualifire", "Qualifire EN (LR_tfidf)", "#1B9E77", "o-"),
        ("V2_LR_full", "qualifire", "Qualifire EN (LR_full)", "#2B5C8F", "s--"),
        ("V2_LR_tfidf", "ko_guardrail_test", "KO Guardrail (LR_tfidf)", "#D95F02", "^-"),
        ("V2_LR_full", "ko_guardrail_test", "KO Guardrail (LR_full)", "#B2182B", "d--"),
    ]:
        vals = [
            np.nan if v2["models"][mname][ds_key]["by_length_bin"][b]["fpr"] is None
            else v2["models"][mname][ds_key]["by_length_bin"][b]["fpr"] * 100
            for b in bins
        ]
        ax1.plot(x, vals, fmt, color=col, linewidth=1.9, markersize=5.8, label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels(bins, rotation=22, ha="right")
    ax1.set_xlabel("Character Length Bin")
    ax1.set_ylabel("False Positive Rate (%)")
    ax1.set_title("(A) FPR by 8 Character-Length Bins")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.3)

    # (B) Recall across 8 length bins
    for mname, ds_key, lbl, col, fmt in [
        ("V2_LR_tfidf", "qualifire", "Qualifire EN (LR_tfidf)", "#1B9E77", "o-"),
        ("V2_LR_full", "qualifire", "Qualifire EN (LR_full)", "#2B5C8F", "s--"),
        ("V2_LR_tfidf", "ko_guardrail_test", "KO Guardrail (LR_tfidf)", "#D95F02", "^-"),
        ("V2_LR_full", "ko_guardrail_test", "KO Guardrail (LR_full)", "#B2182B", "d--"),
    ]:
        vals = [
            np.nan if v2["models"][mname][ds_key]["by_length_bin"][b]["recall"] is None
            else v2["models"][mname][ds_key]["by_length_bin"][b]["recall"] * 100
            for b in bins
        ]
        ax2.plot(x, vals, fmt, color=col, linewidth=1.9, markersize=5.8, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels(bins, rotation=22, ha="right")
    ax2.set_ylim(-3, 106)
    ax2.set_xlabel("Character Length Bin")
    ax2.set_ylabel("Recall / TPR (%)")
    ax2.set_title("(B) Recall by 8 Character-Length Bins")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.3)

    fig.suptitle("V2 Figure 3. Length-Stratified FPR & Recall Across 8 Character-Length Bins (DEV-002 Final)", fontsize=12.6, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_V2 / "fig_v2_3_length_bins_fpr_recall.png", dpi=300)
    plt.close(fig)


def main() -> None:
    v1 = json.loads((OUT_V1 / "phase3_results.json").read_text(encoding="utf-8"))
    v2 = json.loads((OUT_V2 / "v2_results.json").read_text(encoding="utf-8"))
    plot_fig1_v1_vs_v2(v1, v2)
    plot_fig2_notinject_and_ko(v1, v2)
    plot_fig3_length_bins(v2)
    print("[DONE] Generated 3 final V2 figures in outputs/v2/")


if __name__ == "__main__":
    main()
