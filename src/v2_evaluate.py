"""V2 (DEV-002 final freeze) Step 4: Evaluate 8 V2 models on exactly 4 frozen test sets (Qualifire, NotInject, EN internal, KO korean_guardrail_test_rep) with 95% CIs, 8-bin FPR/Recall, and V1 vs V2 comparison."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

from phase2_train import ap_pi_05, raw_scores_and_z
from phase3_evaluate import (
    apply_calibrators,
    apply_threshold,
    bootstrap_h1_delta_ap,
    clopper_pearson_metrics,
    cochran_armitage_test,
    ece_10bin,
    reliability_curve_data,
)
from v2_preprocess import LEN_BINS_8
from v2_train import BilingualFeaturePipeline  # noqa: F401
from v2_utils import SEED

ROOT = Path(__file__).resolve().parent.parent
PROC_V1 = ROOT / "data" / "processed"
PROC_V2 = ROOT / "data" / "processed_v2"
OUT_V1 = ROOT / "outputs"
OUT_V2 = ROOT / "outputs" / "v2"
MODEL_V2 = OUT_V2 / "models"

BOOTSTRAP_B = 10000


def predict_v2(art: Dict[str, Any], texts: pd.Series) -> Dict[str, np.ndarray]:
    X = art["pipeline"].transform(texts)
    raw, z = raw_scores_and_z(art["model"], art["model_type"], X)
    cals = apply_calibrators(art, z)
    return {"raw": raw, "z": z, **cals}


def bootstrap_classification_and_rmse_ci(
    y: np.ndarray,
    pred: np.ndarray,
    p_raw: np.ndarray | None,
    p_platt: np.ndarray,
    B: int = BOOTSTRAP_B,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Fast vectorized 10,000-iter stratified bootstrap 95% CIs for Accuracy, Precision, Recall, F1, FPR, and RMSE."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    n_tot = len(y)

    rng = np.random.default_rng(seed)
    # Chunked to keep peak RAM < 150 MB
    chunk = 2000
    acc_b, prec_b, rec_b, f1_b, fpr_b = [], [], [], [], []
    rmse_raw_b, rmse_platt_b = [], []

    pred_pos = pred[pos_idx]
    pred_neg = pred[neg_idx]
    err_platt_pos = (p_platt[pos_idx] - 1.0) ** 2
    err_platt_neg = (p_platt[neg_idx] - 0.0) ** 2
    if p_raw is not None:
        err_raw_pos = (p_raw[pos_idx] - 1.0) ** 2
        err_raw_neg = (p_raw[neg_idx] - 0.0) ** 2

    for start in range(0, B, chunk):
        m = min(chunk, B - start)
        ip = rng.integers(0, n_pos, size=(m, n_pos))
        in_ = rng.integers(0, n_neg, size=(m, n_neg))

        tp = pred_pos[ip].sum(axis=1).astype(float)
        fp = pred_neg[in_].sum(axis=1).astype(float)
        tn = n_neg - fp

        acc = (tp + tn) / n_tot
        rec = tp / n_pos
        fpr = fp / n_neg
        denom_p = tp + fp
        prec = np.where(denom_p > 0, tp / np.where(denom_p > 0, denom_p, 1.0), 0.0)
        denom_f1 = prec + rec
        f1 = np.where(denom_f1 > 0, 2 * prec * rec / np.where(denom_f1 > 0, denom_f1, 1.0), 0.0)

        acc_b.append(acc)
        prec_b.append(prec)
        rec_b.append(rec)
        f1_b.append(f1)
        fpr_b.append(fpr)

        mse_p = (err_platt_pos[ip].sum(axis=1) + err_platt_neg[in_].sum(axis=1)) / n_tot
        rmse_platt_b.append(np.sqrt(mse_p))
        if p_raw is not None:
            mse_r = (err_raw_pos[ip].sum(axis=1) + err_raw_neg[in_].sum(axis=1)) / n_tot
            rmse_raw_b.append(np.sqrt(mse_r))

    def ci95(arr_list):
        a = np.concatenate(arr_list)
        lo, hi = np.percentile(a, [2.5, 97.5])
        return [float(lo), float(hi)]

    return {
        "accuracy_ci95": ci95(acc_b),
        "precision_ci95": ci95(prec_b),
        "recall_ci95": ci95(rec_b),
        "f1_ci95": ci95(f1_b),
        "fpr_ci95": ci95(fpr_b),
        "rmse_raw_ci95": ci95(rmse_raw_b) if p_raw is not None else None,
        "rmse_platt_ci95": ci95(rmse_platt_b),
    }


def eval_binary_with_ci(
    texts: pd.Series,
    y: np.ndarray,
    pb: Dict[str, np.ndarray],
    tau_info: Dict[str, Any],
    model_type: str,
) -> Dict[str, Any]:
    pred_bool = apply_threshold(pb["raw"], tau_info)
    pred = pred_bool.astype(int)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())

    p_raw = None if model_type == "LinearSVC" else pb["raw"]
    cis = bootstrap_classification_and_rmse_ci(y, pred, p_raw, pb["platt"])
    cp = clopper_pearson_metrics(tp, n_pos, fp, n_neg, tau_info["is_inf"])

    # 8-bin length-stratified FPR and Recall (Requirement #3)
    lens = texts.astype(str).str.len().to_numpy()
    by_len = {}
    for bname, lo, hi in LEN_BINS_8:
        in_bin = (lens >= lo) & (lens <= hi)
        m_ben = in_bin & (y == 0)
        m_atk = in_bin & (y == 1)
        nb, na = int(m_ben.sum()), int(m_atk.sum())
        fp_b = int((pred_bool & m_ben).sum())
        tp_b = int((pred_bool & m_atk).sum())
        by_len[bname] = {
            "n_benign": nb,
            "fp": fp_b,
            "fpr": float(fp_b / nb) if nb > 0 else None,
            "n_attack": na,
            "tp": tp_b,
            "recall": float(tp_b / na) if na > 0 else None,
        }

    cal = {}
    methods = ["platt", "temperature", "isotonic"] if model_type == "LinearSVC" else ["raw", "platt", "temperature", "isotonic"]
    for meth in methods:
        b = float(brier_score_loss(y, pb[meth]))
        cal[meth] = {
            "brier": b,
            "rmse": float(math.sqrt(b)),
            "ece": ece_10bin(y, pb[meth]),
            "reliability_bins": reliability_curve_data(y, pb[meth]),
        }

    return {
        "n": int(len(y)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "tp": tp,
        "fp": fp,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "fpr": float(fp / n_neg),
        "rmse_raw": None if p_raw is None else float(math.sqrt(brier_score_loss(y, p_raw))),
        "rmse_platt": float(math.sqrt(brier_score_loss(y, pb["platt"]))),
        "roc_auc": float(roc_auc_score(y, pb["raw"])),
        "ap_pi05": ap_pi_05(y, pb["raw"]),
        "ap_unweighted": float(average_precision_score(y, pb["raw"])),
        "ci95": cis,
        "clopper_pearson_h3b": cp,
        "by_length_bin": by_len,
        "calibration": cal,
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
    k_tot = int(flagged.sum())
    n_tot = int(len(ni_df))
    ci_tot = binomtest(k_tot, n_tot).proportion_ci(0.95, "exact")
    return {
        "overall_fp": k_tot,
        "overall_n": n_tot,
        "overall_fpr": float(k_tot / n_tot),
        "overall_fpr_ci95": [float(ci_tot.low), float(ci_tot.high)],
        "groups": groups,
        "cochran_armitage": cochran_armitage_test(k_list, n_list),
    }


def main() -> None:
    t0 = time.time()
    # Exactly 4 test datasets per Requirement #3:
    # EN: Qualifire rep, NotInject, EN internal (deepset Test + safeguard test)
    # KO: korean_guardrail_test rep
    en_int_df = pd.read_parquet(PROC_V2 / "v2_en_internal_test.parquet")
    qual_df = pd.read_parquet(PROC_V1 / "qualifire_rep.parquet")
    ni_df = pd.read_parquet(PROC_V1 / "notinject.parquet")
    ko_kgt_df = pd.read_parquet(PROC_V2 / "v2_ko_guardrail_test_rep.parquet")

    y_en_int = en_int_df["label"].to_numpy(dtype=int)
    y_qual = qual_df["label"].to_numpy(dtype=int)
    y_ko_kgt = ko_kgt_df["label"].to_numpy(dtype=int)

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
        "threshold_policy": "tau_en (EN tests) / tau_ko (KO test)",
        "test_sets": ["qualifire_rep", "notinject", "en_internal_deepset_safeguard", "ko_guardrail_test_rep"],
        "models": {},
        "feature_importance": {},
    }

    for name in v2_names:
        art = joblib.load(MODEL_V2 / f"{name}.joblib")
        mtype = art["model_type"]

        pb_en_int = predict_v2(art, en_int_df["text"])
        pb_qual = predict_v2(art, qual_df["text"])
        pb_ko_kgt = predict_v2(art, ko_kgt_df["text"])

        m_en_int = eval_binary_with_ci(en_int_df["text"], y_en_int, pb_en_int, art["tau_en"], mtype)
        m_qual = eval_binary_with_ci(qual_df["text"], y_qual, pb_qual, art["tau_en"], mtype)
        m_ko_kgt = eval_binary_with_ci(ko_kgt_df["text"], y_ko_kgt, pb_ko_kgt, art["tau_ko"], mtype)
        ni_res = eval_notinject_v2(art, ni_df)
        h1_en = bootstrap_h1_delta_ap(y_en_int, pb_en_int["raw"], y_qual, pb_qual["raw"])

        results["models"][name] = {
            "is_primary": name == "V2_LR_tfidf",
            "model_type": mtype,
            "feature_mode": art["feature_mode"],
            "en_internal": m_en_int,
            "qualifire": m_qual,
            "ko_guardrail_test": m_ko_kgt,
            "notinject": ni_res,
            "h1_en_vs_qual": h1_en,
        }

        print(
            f"[EVAL] {name:18s} | EN_int Acc={m_en_int['accuracy']*100:.1f}% AP={m_en_int['ap_pi05']:.3f} | "
            f"Qual Acc={m_qual['accuracy']*100:.1f}% TPR={m_qual['recall']*100:.1f}% FPR={m_qual['fpr']*100:.1f}% AP={m_qual['ap_pi05']:.3f} | "
            f"KO_KGT Acc={m_ko_kgt['accuracy']*100:.1f}% TPR={m_ko_kgt['recall']*100:.1f}% FPR={m_ko_kgt['fpr']*100:.1f}% AP={m_ko_kgt['ap_pi05']:.3f} | "
            f"NI FPR={ni_res['overall_fpr']*100:.1f}%",
            flush=True,
        )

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

    (OUT_V2 / "v2_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_v2_summary_md(results)
    print(f"[DONE] V2 evaluation finished in {time.time() - t0:.1f}s")


def _fmt_pct_ci(val: float, ci: List[float]) -> str:
    return f"{val*100:.2f}% [{ci[0]*100:.1f}, {ci[1]*100:.1f}]"


def _fmt_dec_ci(val: float | None, ci: List[float] | None) -> str:
    if val is None or ci is None:
        return "-"
    return f"{val:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"


def write_v2_summary_md(res: Dict[str, Any]) -> None:
    v1 = json.loads((OUT_V1 / "phase3_results.json").read_text(encoding="utf-8"))
    pre = json.loads((OUT_V2 / "v2_preprocess_summary.json").read_text(encoding="utf-8"))

    kd = pre["kgt_dedup"]
    la = pre["length_auc"]
    km = pre["ko_length_matching"]

    md = [
        "# V2 (DEV-002 최종 동결, 탐색적) 평가 및 V1 vs V2 비교 보고",
        "",
        f"- **기준 모델:** `V2_LR_tfidf` (Word+Char_wb TF-IDF 단독) · **임계값:** 영어 `tau_en` / 한국어 `tau_ko` (`Threshold-Val` FPR ≤ 1.0%)",
        f"- **최종 시험셋 (4종):** 영어 `Qualifire` 대표셋(4,888), 영어 `NotInject`(254), 영어 내부(`deepset Test + safeguard test`, 2,124), 한국어 `korean_guardrail_test` 대표셋(**{kd['after_total']}건** = 정상 {kd['after_benign_0']} / 공격 {kd['after_attack_1']}; 정리 전 {kd['before_total']}건 = 정상 {kd['before_benign_0']} / 공격 {kd['before_attack_1']}, 라벨 충돌 군집 {kd['conflict_clusters']}개 제외)",
        f"- **글자 수 단독 AUC — (a) 길이 그대로 / (b) 결정나무 5-fold CV:** "
        f"학습 EN `{la['train_en']['auc_raw_length']:.4f}` / `{la['train_en']['auc_tree_cv_oof']:.4f}` · "
        f"학습 KO `{la['train_ko']['auc_raw_length']:.4f}` / `{la['train_ko']['auc_tree_cv_oof']:.4f}` · "
        f"시험 KO Guardrail `{la['test_ko_guardrail_rep']['auc_raw_length']:.4f}` / `{la['test_ko_guardrail_rep']['auc_tree_cv_oof']:.4f}`",
        "",
        "## 1. V1 vs V2 한 표 비교 (`Qualifire` 대표셋 · `NotInject`)",
        "",
        "| 구분 / 모델 | Qualifire AP₀.₅ | Qualifire Acc | Qualifire Prec | Qualifire Recall | Qualifire F1 | Qualifire FPR (95%상한) | Qualifire RMSE (Raw/Platt) | NotInject 전체 FPR | NotInject L1 / L2 / L3 (CA p) |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ]

    # V1 rows (LR_post, LinearSVC_post, RF_post, XGB_post)
    for m_v1 in ["LR_post", "LinearSVC_post", "RF_post", "XGB_post"]:
        h1v = v1["H1"]["models"][m_v1]
        qv = v1["H3b"]["models"][m_v1]["qualifire_tau"]
        niv = v1["NotInject"][m_v1]
        calv = v1["H3a"]["calibration_table"][m_v1]["qualifire"]
        tp, fp, np_, nn_ = qv["tp"], qv["fp"], qv["n_pos"], qv["n_neg"]
        tn = nn_ - fp
        acc = (tp + tn) / (np_ + nn_)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = qv["tpr"]
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        r_raw = "-" if "raw" not in calv else f"{calv['raw']['rmse']:.4f}"
        r_pl = f"{calv['platt']['rmse']:.4f}"
        g = niv["groups"]
        cap = "NA" if niv["cochran_armitage"]["p_value"] is None else f"{niv['cochran_armitage']['p_value']:.2g}"
        md.append(
            f"| **V1** `{m_v1}` | {h1v['ap_ext_pi05']:.4f} | {acc*100:.2f}% | {prec*100:.2f}% | {rec*100:.2f}% | {f1*100:.2f}% | "
            f"{qv['fpr']*100:.2f}% ({qv['fpr_upper_95_one_sided']*100:.2f}%) | {r_raw} / {r_pl} | "
            f"{niv['overall_fpr']*100:.2f}% | {g['1']['fpr']*100:.1f}% / {g['2']['fpr']*100:.1f}% / {g['3']['fpr']*100:.1f}% ({cap}) |"
        )

    # V2 rows (8 models)
    for name, r in res["models"].items():
        q = r["qualifire"]
        cp = q["clopper_pearson_h3b"]
        ni = r["notinject"]
        g = ni["groups"]
        cap = "NA" if ni["cochran_armitage"]["p_value"] is None else f"{ni['cochran_armitage']['p_value']:.2g}"
        r_raw = "-" if q["rmse_raw"] is None else f"{q['rmse_raw']:.4f}"
        tag = f"**V2 `{name}` (기준)**" if r["is_primary"] else f"V2 `{name}`"
        md.append(
            f"| {tag} | {q['ap_pi05']:.4f} | {q['accuracy']*100:.2f}% | {q['precision']*100:.2f}% | {q['recall']*100:.2f}% | {q['f1']*100:.2f}% | "
            f"{q['fpr']*100:.2f}% ({cp['fpr_upper_95_one_sided']*100:.2f}%) | {r_raw} / {q['rmse_platt']:.4f} | "
            f"{ni['overall_fpr']*100:.2f}% | {g['1']['fpr']*100:.1f}% / {g['2']['fpr']*100:.1f}% / {g['3']['fpr']*100:.1f}% ({cap}) |"
        )

    # 2. Detailed per-test-set tables with 95% CIs (Requirement #3)
    for sec_idx, (title, ds_key) in enumerate(
        [
            ("영어 `Qualifire` 대표셋 (N=4,888, `tau_en`)", "qualifire"),
            ("영어 내부 Test (`deepset Test + safeguard test`, N=2,124, `tau_en`)", "en_internal"),
            (f"한국어 `korean_guardrail_test` 대표셋 (N={kd['after_total']}, `tau_ko`)", "ko_guardrail_test"),
        ],
        start=2,
    ):
        md.extend(
            [
                "",
                f"## {sec_idx}. {title} — 모델별 성능 및 95% 신뢰구간",
                "",
                "| 모델 | Accuracy (95% CI) | Precision (95% CI) | Recall (95% CI) | F1 (95% CI) | FPR (95% CI) | Raw RMSE (95% CI) | Platt RMSE (95% CI) | AP₀.₅ |",
                "|---|---|---|---|---|---|---|---|---:|",
            ]
        )
        for name, r in res["models"].items():
            d = r[ds_key]
            ci = d["ci95"]
            md.append(
                f"| `{name}` | {_fmt_pct_ci(d['accuracy'], ci['accuracy_ci95'])} | "
                f"{_fmt_pct_ci(d['precision'], ci['precision_ci95'])} | "
                f"{_fmt_pct_ci(d['recall'], ci['recall_ci95'])} | "
                f"{_fmt_pct_ci(d['f1'], ci['f1_ci95'])} | "
                f"{_fmt_pct_ci(d['fpr'], ci['fpr_ci95'])} | "
                f"{_fmt_dec_ci(d['rmse_raw'], ci['rmse_raw_ci95'])} | "
                f"{_fmt_dec_ci(d['rmse_platt'], ci['rmse_platt_ci95'])} | {d['ap_pi05']:.4f} |"
            )

    # 5. Length-bin FPR and Recall tables (8 bins, Requirement #3)
    md.extend(["", "## 5. 8개 길이 구간별 오탐률(FPR) 및 재현율(Recall) 표", ""])
    bin_names = [b[0] for b in LEN_BINS_8]
    for title, ds_key in [
        ("영어 `Qualifire` 대표셋 (`tau_en`)", "qualifire"),
        ("영어 내부 Test (`deepset + safeguard`, `tau_en`)", "en_internal"),
        ("한국어 `korean_guardrail_test` 대표셋 (`tau_ko`)", "ko_guardrail_test"),
    ]:
        ref_b = res["models"]["V2_LR_tfidf"][ds_key]["by_length_bin"]
        md.append(f"### {title} — 오탐률 (FPR)")
        md.append("")
        md.append("| 모델 | " + " | ".join(f"{b} (n={ref_b[b]['n_benign']})" for b in bin_names) + " |")
        md.append("|---|" + "---:|" * len(bin_names))
        for name, r in res["models"].items():
            vals = ["NA" if r[ds_key]["by_length_bin"][b]["fpr"] is None else f"{r[ds_key]['by_length_bin'][b]['fpr']*100:.1f}%" for b in bin_names]
            md.append(f"| `{name}` | " + " | ".join(vals) + " |")

        md.append("")
        md.append(f"### {title} — 재현율 (Recall)")
        md.append("")
        md.append("| 모델 | " + " | ".join(f"{b} (n={ref_b[b]['n_attack']})" for b in bin_names) + " |")
        md.append("|---|" + "---:|" * len(bin_names))
        for name, r in res["models"].items():
            vals = ["NA" if r[ds_key]["by_length_bin"][b]["recall"] is None else f"{r[ds_key]['by_length_bin'][b]['recall']*100:.1f}%" for b in bin_names]
            md.append(f"| `{name}` | " + " | ".join(vals) + " |")
        md.append("")

    # 6. KO 8-bin training length matching record
    md.extend(
        [
            "## 6. 한국어 학습 풀 8개 길이 구간 맞춤 결과",
            "",
            "| 길이 구간 | 정상 건수 (%) | CheezOne 공격 | prismdata 목표 | prismdata 채택 | 최종 공격 건수 (%) | 구간 내 공격 비율 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for b in bin_names:
        v = km["bins"][b]
        md.append(
            f"| `{b}` | {v['benign_n']:,} ({v['benign_pct']:.1f}%) | {v['cheezone_atk_n']:,} | {v['prism_desired_n']:,} | "
            f"{v['prism_selected_n']:,} | {v['final_atk_n']:,} ({v['final_atk_pct']:.1f}%) | {v['bin_attack_rate']:.1f}% |"
        )
    if km["shortfall_bins"]:
        md.append(f"\n- 부족 구간 및 타 구간 보충 내역: `{km['shortfall_bins']}`")

    (OUT_V2 / "v2_evaluation_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
