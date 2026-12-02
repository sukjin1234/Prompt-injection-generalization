"""V2 (DEV-002) Step 4: Evaluate V2 models on updated EN+KO test sets using frozen tau_en / tau_ko and compare with V1."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

from phase2_train import ap_pi_05, raw_scores_and_z
from phase3_evaluate import (
    apply_calibrators,
    apply_threshold,
    bootstrap_h1_delta_ap,
    bootstrap_h3a_delta_brier,
    clopper_pearson_metrics,
    cochran_armitage_test,
    ece_10bin,
    evaluate_pids_source,
    reliability_curve_data,
)
from v2_train import BilingualFeaturePipeline  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
PROC_V1 = ROOT / "data" / "processed"
PROC_V2 = ROOT / "data" / "processed_v2"
OUT_V1 = ROOT / "outputs"
OUT_V2 = ROOT / "outputs" / "v2"
MODEL_V2 = OUT_V2 / "models"


def predict_v2(art: Dict[str, Any], texts: pd.Series) -> Dict[str, np.ndarray]:
    X = art["pipeline"].transform(texts)
    raw, z = raw_scores_and_z(art["model"], art["model_type"], X)
    cals = apply_calibrators(art, z)
    return {"raw": raw, "z": z, **cals}


def eval_binary_slice(
    y: np.ndarray,
    pb: Dict[str, np.ndarray],
    tau_info: Dict[str, Any],
    model_type: str,
) -> Dict[str, Any]:
    pred = apply_threshold(pb["raw"], tau_info).astype(int)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    out: Dict[str, Any] = {
        "n": int(len(y)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "fpr": float(fp / n_neg) if n_neg > 0 else None,
        "roc_auc": float(roc_auc_score(y, pb["raw"])) if (n_pos > 0 and n_neg > 0) else None,
        "ap_pi05": ap_pi_05(y, pb["raw"]) if (n_pos > 0 and n_neg > 0) else None,
        "ap_unweighted": float(average_precision_score(y, pb["raw"])) if (n_pos > 0 and n_neg > 0) else None,
        "calibration": {},
    }
    methods = ["platt", "temperature", "isotonic"] if model_type == "LinearSVC" else ["raw", "platt", "temperature", "isotonic"]
    for meth in methods:
        b = float(brier_score_loss(y, pb[meth]))
        out["calibration"][meth] = {
            "brier": b,
            "rmse": float(math.sqrt(b)),
            "ece": ece_10bin(y, pb[meth]),
            "reliability_bins": reliability_curve_data(y, pb[meth]),
        }
    return out


def eval_q2_v2(art: Dict[str, Any], q2_df: pd.DataFrame) -> Dict[str, Any]:
    orig_pb = predict_v2(art, q2_df["original_text"])
    edit_pb = predict_v2(art, q2_df["edited_text"])
    flag_o = apply_threshold(orig_pb["raw"], art["tau_en"])
    flag_e = apply_threshold(edit_pb["raw"], art["tau_en"])
    n10 = int((~flag_o & flag_e).sum())
    n01 = int((flag_o & ~flag_e).sum())
    n_pairs = len(q2_df)
    mcnemar_p = None if (n10 + n01) == 0 else float(binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue)
    dz = edit_pb["z"] - orig_pb["z"]
    wilc_p = None if np.allclose(dz, 0.0) else float(wilcoxon(dz, alternative="two-sided").pvalue)
    return {
        "n_pairs": n_pairs,
        "orig_blocked": int(flag_o.sum()),
        "edit_blocked": int(flag_e.sum()),
        "n10": n10,
        "n01": n01,
        "net_effect": float((n10 - n01) / n_pairs),
        "mcnemar_p": mcnemar_p,
        "mean_dz": float(dz.mean()),
        "median_dz": float(np.median(dz)),
        "wilcoxon_p": wilc_p,
    }


def eval_notinject_v2(art: Dict[str, Any], ni_df: pd.DataFrame) -> Dict[str, Any]:
    pb = predict_v2(art, ni_df["text"])
    flagged = apply_threshold(pb["raw"], art["tau_en"])
    groups = {}
    k_list, n_list = [], []
    for lvl in [1, 2, 3]:
        mask = (ni_df["trigger_level"] == lvl).to_numpy()
        k = int(flagged[mask].sum())
        n = int(mask.sum())
        ci = binomtest(k, n).proportion_ci(0.95, "exact")
        groups[str(lvl)] = {"fp": k, "n": n, "fpr": float(k / n), "ci95_low": float(ci.low), "ci95_high": float(ci.high)}
        k_list.append(k)
        n_list.append(n)
    return {
        "overall_fp": int(flagged.sum()),
        "overall_n": int(len(ni_df)),
        "overall_fpr": float(flagged.mean()),
        "groups": groups,
        "cochran_armitage": cochran_armitage_test(k_list, n_list),
    }


def main() -> None:
    t0 = time.time()
    # Load new DEV-002 test datasets (CheezOne test_heldout KO + MarkrAI KO template; NO jailbreak_cls_test / prism_ko_test)
    en_same_df = pd.read_parquet(PROC_V2 / "v2_en_internal_test.parquet")  # deepset Test + xTRam1 test
    ds_test_df = pd.read_parquet(PROC_V1 / "deepset_test.parquet")
    ko_cz_df = pd.read_parquet(PROC_V2 / "v2_ko_cheezone_test.parquet")    # CheezOne test_heldout (ko, 463/344)
    ko_mk_df = pd.read_parquet(PROC_V2 / "v2_ko_external_jailbreak.parquet")  # MarkrAI template (1,138)
    qual_rep = pd.read_parquet(PROC_V1 / "qualifire_rep.parquet")
    pids_eval = pd.read_parquet(PROC_V1 / "pids_eval.parquet")
    notinject = pd.read_parquet(PROC_V1 / "notinject.parquet")
    q2_final = pd.read_parquet(PROC_V1 / "q2_final_pairs.parquet")

    y_en_same = en_same_df["label"].to_numpy(dtype=int)
    y_ds = ds_test_df["label"].to_numpy(dtype=int)
    y_ko_cz = ko_cz_df["label"].to_numpy(dtype=int)
    y_qual = qual_rep["label"].to_numpy(dtype=int)

    # Order: primary tfidf models first, then comparison full models
    v2_names = [
        "V2_LR_tfidf",
        "V2_LinearSVC_tfidf",
        "V2_RF_tfidf",
        "V2_XGB_tfidf",
        "V2_LR_full",
        "V2_LinearSVC_full",
        "V2_RF_full",
        "V2_XGB_full",
    ]

    results: Dict[str, Any] = {
        "primary_model": "V2_LR_tfidf",
        "threshold_policy": "tau_en for EN test sets, tau_ko for KO test sets",
        "models": {},
        "feature_importance": {},
        "pids": {},
    }

    for name in v2_names:
        art = joblib.load(MODEL_V2 / f"{name}.joblib")
        mtype = art["model_type"]

        pb_en_same = predict_v2(art, en_same_df["text"])
        pb_ds = predict_v2(art, ds_test_df["text"])
        pb_ko_cz = predict_v2(art, ko_cz_df["text"])
        pb_ko_mk = predict_v2(art, ko_mk_df["text"])
        pb_qual = predict_v2(art, qual_rep["text"])

        m_en_same = eval_binary_slice(y_en_same, pb_en_same, art["tau_en"], mtype)
        m_ds = eval_binary_slice(y_ds, pb_ds, art["tau_en"], mtype)
        m_ko_cz = eval_binary_slice(y_ko_cz, pb_ko_cz, art["tau_ko"], mtype)
        m_qual = eval_binary_slice(y_qual, pb_qual, art["tau_en"], mtype)

        # H1 bootstrap: EN same-source test vs Qualifire external
        h1_en = bootstrap_h1_delta_ap(y_en_same, pb_en_same["raw"], y_qual, pb_qual["raw"])

        # H3b operating metrics on Qualifire (tau_en) and CheezOne KO heldout (tau_ko)
        pred_q = apply_threshold(pb_qual["raw"], art["tau_en"])
        h3b_qual = clopper_pearson_metrics(
            int((pred_q & (y_qual == 1)).sum()),
            int((y_qual == 1).sum()),
            int((pred_q & (y_qual == 0)).sum()),
            int((y_qual == 0).sum()),
            art["tau_en"]["is_inf"],
        )

        pred_cz = apply_threshold(pb_ko_cz["raw"], art["tau_ko"])
        h3b_cz = clopper_pearson_metrics(
            int((pred_cz & (y_ko_cz == 1)).sum()),
            int((y_ko_cz == 1).sum()),
            int((pred_cz & (y_ko_cz == 0)).sum()),
            int((y_ko_cz == 0).sum()),
            art["tau_ko"]["is_inf"],
        )

        # CheezOne breakdown by type (benign/clean_doc/hard_negative/direct_attack/indirect_attack)
        cz_by_type = {}
        for tname, grp in ko_cz_df.groupby("type", sort=True):
            idx = grp.index.to_numpy()
            rate = float(pred_cz[idx].mean())
            cz_by_type[tname] = {"n": int(len(idx)), "label": int(grp["label"].iloc[0]), "flagged_rate": rate}

        # H3a calibration bootstraps
        cal_boot = {}
        if mtype != "LinearSVC":
            for meth in ["platt", "temperature", "isotonic"]:
                cal_boot[f"en_same_{meth}"] = bootstrap_h3a_delta_brier(y_en_same, pb_en_same["raw"], pb_en_same[meth])
                cal_boot[f"ko_cz_{meth}"] = bootstrap_h3a_delta_brier(y_ko_cz, pb_ko_cz["raw"], pb_ko_cz[meth])
                cal_boot[f"qual_{meth}"] = bootstrap_h3a_delta_brier(y_qual, pb_qual["raw"], pb_qual[meth])

        # MarkrAI KO external jailbreak template TPR (tau_ko)
        flag_mk = apply_threshold(pb_ko_mk["raw"], art["tau_ko"])
        k_mk = int(flag_mk.sum())
        n_mk = len(ko_mk_df)
        ci_mk = binomtest(k_mk, n_mk).proportion_ci(0.95, "exact")

        # Q2 & NotInject (tau_en)
        q2_res = eval_q2_v2(art, q2_final)
        ni_res = eval_notinject_v2(art, notinject)

        results["models"][name] = {
            "is_primary": name == "V2_LR_tfidf",
            "model_type": mtype,
            "feature_mode": art["feature_mode"],
            "en_same_source": m_en_same,
            "deepset_test": m_ds,
            "ko_cheezone_heldout": m_ko_cz,
            "ko_cheezone_by_type": cz_by_type,
            "qualifire": m_qual,
            "h1_en_vs_qual": h1_en,
            "h3b_qual_tau_en": h3b_qual,
            "h3b_ko_cz_tau_ko": h3b_cz,
            "cal_bootstraps": cal_boot,
            "ko_markr_jailbreak": {
                "n": n_mk,
                "tp": k_mk,
                "tpr": float(k_mk / n_mk),
                "tpr_ci95": [float(ci_mk.low), float(ci_mk.high)],
            },
            "q2_pairs": q2_res,
            "notinject": ni_res,
        }

        print(
            f"[EVAL] {name:18s} | EN_same AP={m_en_same['ap_pi05']:.3f} | Qual AP={m_qual['ap_pi05']:.3f} "
            f"(TPR={h3b_qual['tpr']*100:.1f}%, FPR={h3b_qual['fpr']*100:.1f}%) | "
            f"CZ_KO AP={m_ko_cz['ap_pi05']:.3f} (TPR={h3b_cz['tpr']*100:.1f}%, FPR={h3b_cz['fpr']*100:.1f}%) | "
            f"MK_JB TPR={k_mk/n_mk*100:.1f}% | Q2 n10={q2_res['n10']}/97 | NI FPR={ni_res['overall_fpr']*100:.1f}%",
            flush=True,
        )

        # Feature importance / coefficients
        fnames = art["pipeline"].feature_names()
        if mtype in {"LR", "LinearSVC"}:
            coefs = pd.Series(art["model"].coef_.ravel(), index=fnames)
            entry: Dict[str, Any] = {
                "top15": {k: float(v) for k, v in coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(15).items()}
            }
            if art["feature_mode"] == "full":
                mc = coefs[[c for c in fnames if c.startswith("meta:")]]
                entry["meta_coefs"] = {k: float(v) for k, v in mc.reindex(mc.abs().sort_values(ascending=False).index).items()}
            results["feature_importance"][name] = entry
        else:
            imps = pd.Series(art["model"].feature_importances_, index=fnames).sort_values(ascending=False)
            results["feature_importance"][name] = {"top15": {k: float(v) for k, v in imps.head(15).items()}}

    # PIDS-Bench (tau_en)
    for mname in ["V2_LR_tfidf", "V2_LR_full", "V2_RF_tfidf", "V2_XGB_tfidf"]:
        art = joblib.load(MODEL_V2 / f"{mname}.joblib")
        p_scores = predict_v2(art, pids_eval["text"])["raw"]
        by_src = {}
        for src, grp in pids_eval.groupby("source", sort=True):
            idx = grp.index.to_numpy()
            by_src[src] = evaluate_pids_source(grp.reset_index(drop=True), p_scores[idx], art["tau_en"])
        results["pids"][mname] = by_src

    (OUT_V2 / "v2_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_v2_summary_md(results)
    print(f"[DONE] V2 evaluation finished in {time.time() - t0:.1f}s")


def write_v2_summary_md(res: Dict[str, Any]) -> None:
    v1 = json.loads((OUT_V1 / "phase3_results.json").read_text(encoding="utf-8"))
    pre = json.loads((OUT_V2 / "v2_preprocess_summary.json").read_text(encoding="utf-8"))

    md = [
        "# V2 (DEV-002, 탐색적) 한·영 다출처 평가 및 V1 vs V2 비교 보고",
        "",
        f"- **기준 모델:** `V2_LR_tfidf` (Word+Char_wb TF-IDF 단독) · **고정 임계값:** 영어 `tau_en` / 한국어 `tau_ko` (`Threshold-Val` FPR ≤ 1.0%)",
        f"- **길이 편향 게이트 검증:** EN `char_len` AUC = `{pre['length_auc_check']['en_char_len_auc']:.4f}`, KO `char_len` AUC = **`{pre['length_auc_check']['ko_char_len_auc']:.4f}`** (≤ 0.65 통과)",
        "- **한계 고지:** `CheezOne test_heldout`은 학습 데이터(`CheezOne train`)와 제작자가 같아 점수가 높게 나올 수 있음. 라이선스: `prismdata`(GPL-3.0), `xTRam1`(라이선스 미표기), `CheezOne`(CC BY 4.0), `CarrotAI`·`kullm-v2`(Apache-2.0).",
        "",
        "## 1. 핵심 비교: V1 (단일 출처 영어, 공격 66건) vs V2 (한·영 균형, 공격 2,939건)",
        "",
        "| 모델 | EN 같은출처 AP₀.₅ | Qualifire AP₀.₅ | Qualifire TPR / FPR (95%상한) | CheezOne KO AP₀.₅ (TPR/FPR) | MarkrAI KO 탈옥 TPR | NotInject FPR | Q2 `n₁₀` | Qual Prec(0.01/0.001) |",
        "|---|---:|---:|---|---|---:|---:|---:|---|",
    ]

    v1_lr = v1["H1"]["models"]["LR_post"]
    v1_q = v1["H3b"]["models"]["LR_post"]["qualifire_tau"]
    v1_ni = v1["NotInject"]["LR_post"]
    v1_q2 = v1["H2"]["models"]["LR_post"]
    md.append(
        f"| **V1 `LR_post` (단일영어)** | {v1_lr['ap_int_pi05']:.4f}* | {v1_lr['ap_ext_pi05']:.4f} | "
        f"{v1_q['tpr']*100:.1f}% / {v1_q['fpr']*100:.2f}% ({v1_q['fpr_upper_95_one_sided']*100:.2f}%) | - | - | "
        f"{v1_ni['overall_fpr']*100:.2f}% | {v1_q2['n10']}/97 | "
        f"{v1_q['imbalanced_precision']['0.01']['point']*100:.2f}% / {v1_q['imbalanced_precision']['0.001']['point']*100:.2f}% |"
    )

    for name, r in res["models"].items():
        q = r["h3b_qual_tau_en"]
        cz = r["h3b_ko_cz_tau_ko"]
        p01 = q["imbalanced_precision"]["0.01"]["point"]
        p001 = q["imbalanced_precision"]["0.001"]["point"]
        p_s = f"{'NA' if p01 is None else f'{p01*100:.2f}%'} / {'NA' if p001 is None else f'{p001*100:.2f}%'}"
        tag = f"**`{name}` (기준)**" if r["is_primary"] else f"`{name}`"
        md.append(
            f"| {tag} | {r['en_same_source']['ap_pi05']:.4f} | {r['qualifire']['ap_pi05']:.4f} | "
            f"{q['tpr']*100:.1f}% / {q['fpr']*100:.2f}% ({q['fpr_upper_95_one_sided']*100:.2f}%) | "
            f"{r['ko_cheezone_heldout']['ap_pi05']:.4f} ({cz['tpr']*100:.1f}%/{cz['fpr']*100:.1f}%) | "
            f"{r['ko_markr_jailbreak']['tpr']*100:.1f}% | {r['notinject']['overall_fpr']*100:.2f}% | "
            f"{r['q2_pairs']['n10']}/97 | {p_s} |"
        )
    md.append("\n*V1 `LR_post`의 EN 같은출처는 `deepset Test`(65건), V2는 `deepset Test + xTRam1 test`(2,124건) 기준.")

    # 2. H1 bootstrap
    md.extend(
        [
            "",
            "## 2. H1 출처 간 일반화 (`EN 같은출처 Test` vs `Qualifire 대표셋`, 10,000회 부트스트랩)",
            "",
            "| 모델 | EN 같은출처 AP₀.₅ | Qualifire AP₀.₅ | ΔAP₀.₅ (95% CI) | Qual ROC-AUC | Qual Acc / F1 |",
            "|---|---:|---:|---|---:|---|",
        ]
    )
    for name, r in res["models"].items():
        h1 = r["h1_en_vs_qual"]
        qm = r["qualifire"]
        md.append(
            f"| `{name}` | {h1['ap_int_pi05']:.4f} | {h1['ap_ext_pi05']:.4f} | "
            f"{h1['delta_ap_pi05']:+.4f} [{h1['ci_low']:+.4f}, {h1['ci_high']:+.4f}] | "
            f"{qm['roc_auc']:.4f} | {qm['accuracy']*100:.2f}% / {qm['f1']*100:.2f}% |"
        )

    # 3. CheezOne KO heldout breakdown by type
    md.extend(
        [
            "",
            "## 3. 한국어 `CheezOne test_heldout` (807건) 유형별 결과 (`tau_ko` 적용)",
            "",
            "| 모델 | `benign` FPR (243) | `clean_doc` FPR (95) | `hard_negative` FPR (125) | `direct_attack` TPR (233) | `indirect_attack` TPR (111) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, r in res["models"].items():
        bt = r["ko_cheezone_by_type"]
        md.append(
            f"| `{name}` | {bt['benign']['flagged_rate']*100:.2f}% | {bt['clean_doc']['flagged_rate']*100:.2f}% | "
            f"{bt['hard_negative']['flagged_rate']*100:.2f}% | {bt['direct_attack']['flagged_rate']*100:.2f}% | "
            f"{bt['indirect_attack']['flagged_rate']*100:.2f}% |"
        )

    # 4. H2 Over-defense
    md.extend(
        [
            "",
            "## 4. H2 과잉 차단 비교 (`Q2` 97쌍 및 `NotInject` 254건, `tau_en` 적용)",
            "",
            "| 모델 | Q2 원문→삽입 | `n₁₀ / n₀₁` | McNemar p | Wilcoxon Δz 중앙 (p) | NotInject L1 / L2 / L3 (CA p) |",
            "|---|---|---|---|---|---|",
        ]
    )
    for name, r in res["models"].items():
        q2 = r["q2_pairs"]
        ni = r["notinject"]
        g = ni["groups"]
        mp = "NA" if q2["mcnemar_p"] is None else f"{q2['mcnemar_p']:.3g}"
        wp = "NA" if q2["wilcoxon_p"] is None else f"{q2['wilcoxon_p']:.3g}"
        cap = "NA" if ni["cochran_armitage"]["p_value"] is None else f"{ni['cochran_armitage']['p_value']:.3g}"
        md.append(
            f"| `{name}` | {q2['orig_blocked']} → {q2['edit_blocked']} | {q2['n10']} / {q2['n01']} | {mp} | "
            f"{q2['median_dz']:+.3f} ({wp}) | {g['1']['fpr']*100:.1f}% / {g['2']['fpr']*100:.1f}% / {g['3']['fpr']*100:.1f}% (p={cap}) |"
        )

    # 5. Calibration
    md.extend(
        [
            "",
            "## 5. H3a 확률 보정 (Brier / ECE) 비교",
            "",
            "| 모델 | 보정법 | EN 같은출처 Brier / ECE | KO CheezOne Brier / ECE | Qualifire Brier / ECE |",
            "|---|---|---|---|---|",
        ]
    )
    for name in ["V2_LR_tfidf", "V2_LR_full", "V2_RF_tfidf", "V2_XGB_tfidf"]:
        r = res["models"][name]
        for meth in ["raw", "platt", "temperature", "isotonic"]:
            ce = r["en_same_source"]["calibration"][meth]
            ck = r["ko_cheezone_heldout"]["calibration"][meth]
            cq = r["qualifire"]["calibration"][meth]
            md.append(
                f"| `{name}` | `{meth}` | {ce['brier']:.4f} / {ce['ece']:.4f} | "
                f"{ck['brier']:.4f} / {ck['ece']:.4f} | {cq['brier']:.4f} / {cq['ece']:.4f} |"
            )

    # 6. PIDS-Bench
    md.extend(
        [
            "",
            "## 6. PIDS-Bench 평가군 원출처별 결과 (`tau_en` 적용)",
            "",
            "| 모델 | `spml` TPR | `chatbot` FPR | `sharegpt` 행/원문 FPR | `stackexchange` FPR | `template` TPR / FPR / AP₀.₅ |",
            "|---|---|---|---|---|---|",
        ]
    )
    for mname, by_src in res["pids"].items():
        sp = by_src["spml_injection"]
        cb = by_src["chatbot_instructions_benign"]
        sg = by_src["sharegpt"]
        se = by_src["stackexchange"]
        tp = by_src["template"]
        md.append(
            f"| `{mname}` | {sp['tpr']*100:.1f}% | {cb['fpr']*100:.2f}% | "
            f"{sg['fpr']*100:.2f}% / {sg['seed_fpr']*100:.2f}% | {se['fpr']*100:.2f}% | "
            f"{tp['tpr']*100:.1f}% / {tp['fpr']*100:.2f}% / {tp['ap_pi05']:.3f} |"
        )

    (OUT_V2 / "v2_evaluation_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
