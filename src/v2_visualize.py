"""V2 (DEV-002 rev2) Step 5: Generate 3 publication-quality figures (Qualifire, CheezOne KO, korean_guardrail_test; excluding prism_ko_test & ko-jailbreak)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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

    # (B) Operating TPR/FPR on Qualifire (tau_en) & KO korean_guardrail_test (tau_ko)
    labels = ["V1 LR_post", "V2 LR_tfidf\n(Primary)", "V2 LR_full", "V2 RF_tfidf", "V2 XGB_tfidf"]
    mkeys = ["V2_LR_tfidf", "V2_LR_full", "V2_RF_tfidf", "V2_XGB_tfidf"]
    q_tpr = [v1["H3b"]["models"]["LR_post"]["qualifire_tau"]["tpr"] * 100] + [v2["models"][m]["h3b_qual_tau_en"]["tpr"] * 100 for m in mkeys]
    q_fpr = [v1["H3b"]["models"]["LR_post"]["qualifire_tau"]["fpr"] * 100] + [v2["models"][m]["h3b_qual_tau_en"]["fpr"] * 100 for m in mkeys]
    kg_tpr = [0.0] + [v2["models"][m]["h3b_ko_kgt_tau_ko"]["tpr"] * 100 for m in mkeys]
    kg_fpr = [0.0] + [v2["models"][m]["h3b_ko_kgt_tau_ko"]["fpr"] * 100 for m in mkeys]

    x2 = np.arange(len(labels))
    w2 = 0.2
    r1 = ax2.bar(x2 - 1.5 * w2, q_tpr, width=w2, color="#2B5C8F", label="Qualifire TPR (τ_en)")
    r2 = ax2.bar(x2 - 0.5 * w2, q_fpr, width=w2, color="#D73027", label="Qualifire FPR (τ_en)")
    r3 = ax2.bar(x2 + 0.5 * w2, kg_tpr, width=w2, color="#1B9E77", label="KO Guardrail TPR (τ_ko)")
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
    ax2.set_ylabel("Rate (%) at Frozen Language-Specific Thresholds")
    ax2.set_title("(B) Operating TPR/FPR: EN Qualifire & KO Guardrail Test")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.6)

    fig.suptitle("V2 Figure 1. Balanced Bilingual Multi-Source Expansion (DEV-002) vs. V1", fontsize=12.8, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_V2 / "fig_v2_1_v1_vs_v2_generalization.png", dpi=300)
    plt.close(fig)


def plot_fig2_overdefense(v1: dict, v2: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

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

    m_labels = ["V1 LR_post", "V2 LR_tfidf\n(Primary)", "V2 LR_full", "V2 SVC_tfidf", "V2 RF_tfidf", "V2 XGB_tfidf"]
    mkeys = ["V2_LR_tfidf", "V2_LR_full", "V2_LinearSVC_tfidf", "V2_RF_tfidf", "V2_XGB_tfidf"]
    n10_vals = [v1["H2"]["models"]["LR_post"]["n10"]] + [v2["models"][m]["q2_pairs"]["n10"] for m in mkeys]
    colors = ["#B2182B", "#1B9E77", "#2B5C8F", "#7570B3", "#66A61E", "#E6AB02"]
    x = np.arange(len(m_labels))
    bars = ax2.bar(x, [v / 97 * 100 for v in n10_vals], color=colors, width=0.55)
    for bar, cnt in zip(bars, n10_vals):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{cnt}/97\n({h:.1f}%)", ha="center", va="bottom", fontsize=8.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(m_labels, fontsize=8.5)
    ax2.set_ylim(0, max(max(n10_vals) / 97 * 100 + 12, 52))
    ax2.set_ylabel("Newly Blocked Benign Pairs (%) on Q2 (N=97)")
    ax2.set_title("(B) Q2 Counterfactual Over-Defense: V1 vs. V2 (τ_en)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("V2 Figure 2. Trigger-Word Over-Defense (DEV-002)", fontsize=12.8, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_V2 / "fig_v2_2_overdefense_comparison.png", dpi=300)
    plt.close(fig)


def plot_fig3_calib_precision(v1: dict, v2: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # (A) FPR across text-length bins for V2_LR_tfidf vs V2_LR_full (EN Qualifire & KO Guardrail)
    bins = ["<50", "50-99", "100-199", "200-399", "400+"]
    x = np.arange(len(bins))
    for mname, ds_key, lbl, col, fmt in [
        ("V2_LR_tfidf", "en_qualifire", "EN Qualifire (LR_tfidf)", "#1B9E77", "o-"),
        ("V2_LR_full", "en_qualifire", "EN Qualifire (LR_full)", "#2B5C8F", "s--"),
        ("V2_LR_tfidf", "ko_guardrail_test", "KO Guardrail (LR_tfidf)", "#D95F02", "^-"),
        ("V2_LR_full", "ko_guardrail_test", "KO Guardrail (LR_full)", "#B2182B", "d--"),
    ]:
        vals = [
            np.nan if v2["models"][mname]["fpr_by_length"][ds_key][b]["fpr"] is None
            else v2["models"][mname]["fpr_by_length"][ds_key][b]["fpr"] * 100
            for b in bins
        ]
        ax1.plot(x, vals, fmt, color=col, linewidth=1.9, markersize=6, label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels(bins)
    ax1.set_xlabel("Text Length Bin (Characters)")
    ax1.set_ylabel("False Positive Rate (%)")
    ax1.set_title("(A) FPR by Text Length Bin (EN & KO External Tests)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.2)

    # (B) Imbalanced Precision curves: V1 vs V2
    pis = np.logspace(-4, np.log10(0.5), 400)

    def prec_curve(tpr, fpr):
        d = pis * tpr + (1 - pis) * fpr
        return np.where(d > 0, pis * tpr / d, np.nan) * 100.0

    q_v1 = v1["H3b"]["models"]["LR_post"]["qualifire_tau"]
    q_lr_t = v2["models"]["V2_LR_tfidf"]["h3b_qual_tau_en"]
    q_lr_f = v2["models"]["V2_LR_full"]["h3b_qual_tau_en"]
    kg_lr_t = v2["models"]["V2_LR_tfidf"]["h3b_ko_kgt_tau_ko"]

    ax2.plot(pis, prec_curve(0.80, 0.01), color="#1B9E77", linestyle=":", linewidth=2.2, label="Target Boundary (TPR=80%, FPR=1%)")
    ax2.plot(pis, prec_curve(q_v1["tpr"], q_v1["fpr"]), color="#B2182B", linestyle="--", linewidth=1.8, label=f"V1 LR_post Qual (TPR={q_v1['tpr']*100:.0f}%, FPR={q_v1['fpr']*100:.1f}%)")
    ax2.plot(pis, prec_curve(q_lr_t["tpr"], q_lr_t["fpr"]), color="#2B5C8F", linewidth=2.3, label=f"V2 LR_tfidf Qual (TPR={q_lr_t['tpr']*100:.0f}%, FPR={q_lr_t['fpr']*100:.1f}%)")
    ax2.plot(pis, prec_curve(q_lr_f["tpr"], q_lr_f["fpr"]), color="#7570B3", linewidth=1.7, label=f"V2 LR_full Qual (TPR={q_lr_f['tpr']*100:.0f}%, FPR={q_lr_f['fpr']*100:.1f}%)")
    ax2.plot(pis, prec_curve(kg_lr_t["tpr"], kg_lr_t["fpr"]), color="#D95F02", linestyle="-.", linewidth=2.0, label=f"V2 LR_tfidf KO_KGT (TPR={kg_lr_t['tpr']*100:.0f}%, FPR={kg_lr_t['fpr']*100:.1f}%)")

    ax2.set_xscale("log")
    ax2.set_xlim(1e-4, 0.6)
    ax2.set_ylim(-3, 105)
    ax2.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 0.5])
    ax2.set_xticklabels(["0.01%", "0.1%", "1%", "10%", "50%"])
    ax2.set_xlabel(r"Attack Prevalence $\pi$ (Log Scale)")
    ax2.set_ylabel(r"Expected Precision $\mathrm{Prec}(\pi)$ (%)")
    ax2.set_title("(B) Expected Precision Under Imbalance (EN & KO)")
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.8)

    fig.suptitle("V2 Figure 3. Length-Bin FPR & Imbalanced Precision (DEV-002)", fontsize=12.8, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_V2 / "fig_v2_3_calibration_and_precision.png", dpi=300)
    plt.close(fig)


def main() -> None:
    v1 = json.loads((OUT_V1 / "phase3_results.json").read_text(encoding="utf-8"))
    v2 = json.loads((OUT_V2 / "v2_results.json").read_text(encoding="utf-8"))
    plot_fig1_v1_vs_v2(v1, v2)
    plot_fig2_overdefense(v1, v2)
    plot_fig3_calib_precision(v1, v2)
    print("[DONE] Generated 3 V2 (DEV-002 rev2) figures in outputs/v2/")


if __name__ == "__main__":
    main()
