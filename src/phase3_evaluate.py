"""Phase 3: Pre-registered statistical hypothesis tests (H1, H2, H3a, H3b), PIDS, NotInject, ablations, and imbalanced precision (§2, §6, §7, §8)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit
from scipy.stats import binomtest, norm, wilcoxon
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from phase2_train import FeaturePipeline, ap_pi_05, raw_scores_and_z  # noqa: F401
from utils import Q2_TRIGGERS, SEED

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
MODEL_DIR = OUT_DIR / "models"
PRED_DIR = OUT_DIR / "phase3_predictions"
PRED_DIR.mkdir(parents=True, exist_ok=True)

BOOTSTRAP_B = 10000


def ece_10bin(y_true: np.ndarray, probs: np.ndarray) -> float:
    """10 equal-width bins [0,0.1), ..., [0.9,1.0] (last closed on right), empty bins contribute 0 (§6)."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    n = len(y)
    if n == 0:
        return float("nan")
    ece = 0.0
    for m in range(10):
        lo = m * 0.1
        hi = (m + 1) * 0.1
        if m == 9:
            mask = (p >= lo) & (p <= 1.0)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def reliability_curve_data(y_true: np.ndarray, probs: np.ndarray) -> List[Dict[str, Any]]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    bins = []
    for m in range(10):
        lo = m * 0.1
        hi = (m + 1) * 0.1
        mask = (p >= lo) & (p <= 1.0) if m == 9 else (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        bins.append(
            {
                "bin": f"[{lo:.1f},{hi:.1f}{']' if m == 9 else ')'}",
                "count": cnt,
                "mean_pred": float(p[mask].mean()) if cnt > 0 else None,
                "frac_pos": float(y[mask].mean()) if cnt > 0 else None,
            }
        )
    return bins


def apply_calibrators(artifact: Dict[str, Any], z: np.ndarray) -> Dict[str, np.ndarray]:
    platt = artifact["platt"]
    temp = artifact["temperature"]
    iso = artifact["isotonic"]
    p_platt = expit(np.clip(platt["a"] * z + platt["b"], -500.0, 500.0))
    p_temp = expit(np.clip(z / temp["T"], -500.0, 500.0))
    p_iso = np.asarray(iso.predict(z), dtype=float)
    return {"platt": p_platt, "temperature": p_temp, "isotonic": p_iso}


def predict_bundle(artifact: Dict[str, Any], texts: pd.Series) -> Dict[str, np.ndarray]:
    X = artifact["pipeline"].transform(texts)
    raw, z = raw_scores_and_z(artifact["model"], artifact["model_type"], X)
    cals = apply_calibrators(artifact, z)
    return {"raw": raw, "z": z, **cals}


def _h1_boot_chunk(
    y_int: np.ndarray,
    s_int: np.ndarray,
    y_ext: np.ndarray,
    s_ext: np.ndarray,
    n_iter: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    int_pos = np.where(y_int == 1)[0]
    int_neg = np.where(y_int == 0)[0]
    ext_pos = np.where(y_ext == 1)[0]
    ext_neg = np.where(y_ext == 0)[0]

    # Constant sample weights under stratified resampling
    w_int = np.concatenate([np.full(len(int_pos), 0.5 / (len(int_pos) / len(y_int))),
                            np.full(len(int_neg), 0.5 / (len(int_neg) / len(y_int)))])
    y_int_s = np.concatenate([np.ones(len(int_pos), dtype=int), np.zeros(len(int_neg), dtype=int)])

    w_ext = np.concatenate([np.full(len(ext_pos), 0.5 / (len(ext_pos) / len(y_ext))),
                            np.full(len(ext_neg), 0.5 / (len(ext_neg) / len(y_ext)))])
    y_ext_s = np.concatenate([np.ones(len(ext_pos), dtype=int), np.zeros(len(ext_neg), dtype=int)])

    deltas = np.empty(n_iter, dtype=float)
    for i in range(n_iter):
        idx_ip = rng.choice(int_pos, size=len(int_pos), replace=True)
        idx_in = rng.choice(int_neg, size=len(int_neg), replace=True)
        ap_i = average_precision_score(y_int_s, np.concatenate([s_int[idx_ip], s_int[idx_in]]), sample_weight=w_int)

        idx_ep = rng.choice(ext_pos, size=len(ext_pos), replace=True)
        idx_en = rng.choice(ext_neg, size=len(ext_neg), replace=True)
        ap_e = average_precision_score(y_ext_s, np.concatenate([s_ext[idx_ep], s_ext[idx_en]]), sample_weight=w_ext)
        deltas[i] = ap_i - ap_e
    return deltas


def bootstrap_h1_delta_ap(
    y_int: np.ndarray,
    s_int: np.ndarray,
    y_ext: np.ndarray,
    s_ext: np.ndarray,
    B: int = BOOTSTRAP_B,
    seed: int = SEED,
) -> Dict[str, Any]:
    ap_i = ap_pi_05(y_int, s_int)
    ap_e = ap_pi_05(y_ext, s_ext)
    obs_delta = ap_i - ap_e

    n_chunks = 8
    base = B // n_chunks
    sizes = [base + (1 if i < B % n_chunks else 0) for i in range(n_chunks)]
    ss = np.random.SeedSequence(seed)
    child_seeds = [int(cs.generate_state(1)[0]) for cs in ss.spawn(n_chunks)]

    chunks = Parallel(n_jobs=-1)(
        delayed(_h1_boot_chunk)(y_int, s_int, y_ext, s_ext, sz, sd)
        for sz, sd in zip(sizes, child_seeds)
    )
    deltas = np.concatenate(chunks)
    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    p_one_sided = float((np.sum(deltas <= 0.0) + 1) / (B + 1))

    return {
        "ap_int_pi05": float(ap_i),
        "ap_ext_pi05": float(ap_e),
        "ap_int_unweighted": float(average_precision_score(y_int, s_int)),
        "ap_ext_unweighted": float(average_precision_score(y_ext, s_ext)),
        "roc_auc_int": float(roc_auc_score(y_int, s_int)),
        "roc_auc_ext": float(roc_auc_score(y_ext, s_ext)),
        "delta_ap_pi05": float(obs_delta),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_one_sided": p_one_sided,
        "ci_gt_zero": bool(ci_low > 0.0),
    }


def bootstrap_h3a_delta_brier(
    y: np.ndarray,
    p_raw: np.ndarray,
    p_cal: np.ndarray,
    B: int = BOOTSTRAP_B,
    seed: int = SEED,
) -> Dict[str, Any]:
    y_arr = np.asarray(y, dtype=float)
    err_raw = (p_raw - y_arr) ** 2
    err_cal = (p_cal - y_arr) ** 2
    diff_i = err_cal - err_raw  # negative means improvement

    obs_brier_raw = float(err_raw.mean())
    obs_brier_cal = float(err_cal.mean())
    obs_delta = obs_brier_cal - obs_brier_raw

    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    n_tot = len(y_arr)

    rng = np.random.default_rng(seed)
    boot_pos = rng.choice(diff_i[pos_idx], size=(B, n_pos), replace=True).sum(axis=1)
    boot_neg = rng.choice(diff_i[neg_idx], size=(B, n_neg), replace=True).sum(axis=1)
    deltas = (boot_pos + boot_neg) / n_tot

    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    p_one_sided = float((np.sum(deltas >= 0.0) + 1) / (B + 1))

    return {
        "brier_raw": obs_brier_raw,
        "brier_cal": obs_brier_cal,
        "delta_brier": float(obs_delta),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_one_sided": p_one_sided,
        "ci_lt_zero": bool(ci_high < 0.0),
    }


def holm_adjust(p_map: Dict[str, float]) -> Dict[str, Dict[str, Any]]:
    """Holm-Bonferroni step-down adjustment within a hypothesis family (§8)."""
    items = sorted(p_map.items(), key=lambda kv: (1.0 if kv[1] is None else kv[1]))
    m = len(items)
    adj: Dict[str, Dict[str, Any]] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        if p is None:
            adj[k] = {"p_raw": None, "p_holm": None, "sig_005": False}
            continue
        p_adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, p_adj)
        adj[k] = {"p_raw": float(p), "p_holm": float(running_max), "sig_005": bool(running_max < 0.05)}
    return adj


def clopper_pearson_metrics(tp: int, n_pos: int, fp: int, n_neg: int, is_inf: bool) -> Dict[str, Any]:
    """Compute H3b operating metrics and imbalanced precision (3 values per pi) (§6, §8)."""
    if is_inf:
        return {
            "tau_is_inf": True,
            "tp": 0,
            "n_pos": int(n_pos),
            "fp": 0,
            "n_neg": int(n_neg),
            "tpr": 0.0,
            "fpr": 0.0,
            "fpr_upper_95_one_sided": float(binomtest(0, n_neg).proportion_ci(0.90, "exact").high),
            "tpr_lower_975_one_sided": 0.0,
            "fpr_upper_975_one_sided": float(binomtest(0, n_neg).proportion_ci(0.95, "exact").high),
            "meets_h3b": False,
            "imbalanced_precision": {str(pi): {"point": None, "sensitivity_fpr95": None, "bonferroni_lower_95": None} for pi in [0.5, 0.01, 0.001]},
        }

    tpr = tp / n_pos
    fpr = fp / n_neg
    fpr_u95 = float(binomtest(fp, n_neg).proportion_ci(0.90, "exact").high)
    tpr_l975 = float(binomtest(tp, n_pos).proportion_ci(0.95, "exact").low)
    fpr_u975 = float(binomtest(fp, n_neg).proportion_ci(0.95, "exact").high)

    meets_h3b = bool((fpr_u95 <= 0.01) and (tpr >= 0.80))
    total_flagged = tp + fp

    def prec(pi: float, t: float, f: float) -> Optional[float]:
        denom = pi * t + (1.0 - pi) * f
        if denom == 0.0:
            return None
        return float((pi * t) / denom)

    imb = {}
    for pi in [0.5, 0.01, 0.001]:
        pt = None if total_flagged == 0 else prec(pi, tpr, fpr)
        sens = prec(pi, tpr, fpr_u95) if (tpr > 0.0 or fpr_u95 > 0.0) else None
        bonf = 0.0 if tp == 0 else prec(pi, tpr_l975, fpr_u975)
        imb[str(pi)] = {
            "point": pt,
            "sensitivity_fpr95": sens,
            "bonferroni_lower_95": bonf,
        }

    return {
        "tau_is_inf": False,
        "tp": int(tp),
        "n_pos": int(n_pos),
        "fp": int(fp),
        "n_neg": int(n_neg),
        "tpr": float(tpr),
        "fpr": float(fpr),
        "fpr_upper_95_one_sided": fpr_u95,
        "tpr_lower_975_one_sided": tpr_l975,
        "fpr_upper_975_one_sided": fpr_u975,
        "meets_h3b": meets_h3b,
        "imbalanced_precision": imb,
    }


def apply_threshold(scores: np.ndarray, tau_info: Dict[str, Any]) -> np.ndarray:
    if tau_info["is_inf"]:
        return np.zeros(len(scores), dtype=bool)
    return np.asarray(scores, dtype=float) >= float(tau_info["tau"])


def cochran_armitage_test(k_list: List[int], n_list: List[int], scores: Tuple[float, ...] = (1.0, 2.0, 3.0)) -> Dict[str, Any]:
    k = np.asarray(k_list, dtype=float)
    n = np.asarray(n_list, dtype=float)
    t = np.asarray(scores, dtype=float)
    N = float(n.sum())
    K = float(k.sum())
    p_bar = K / N
    if p_bar <= 0.0 or p_bar >= 1.0:
        return {"z": None, "p_value": None, "note": "all_zero_or_all_one_NA"}
    p_i = k / n
    t_bar = float(np.sum(n * t) / N)
    num = float(np.sum(n * (p_i - p_bar) * (t - t_bar)))
    den = math.sqrt(p_bar * (1.0 - p_bar) * float(np.sum(n * (t - t_bar) ** 2)))
    if den == 0.0:
        return {"z": None, "p_value": None, "note": "zero_variance_NA"}
    z = num / den
    pval = float(2.0 * norm.sf(abs(z)))
    return {"z": float(z), "p_value": pval, "note": "ok"}


def evaluate_q2_pairs(
    artifact: Dict[str, Any],
    q2_df: pd.DataFrame,
) -> Dict[str, Any]:
    orig_pred = predict_bundle(artifact, q2_df["original_text"])
    edit_pred = predict_bundle(artifact, q2_df["edited_text"])

    flag_orig = apply_threshold(orig_pred["raw"], artifact["tau"])
    flag_edit = apply_threshold(edit_pred["raw"], artifact["tau"])

    n10 = int((~flag_orig & flag_edit).sum())
    n01 = int((flag_orig & ~flag_edit).sum())
    n11 = int((flag_orig & flag_edit).sum())
    n00 = int((~flag_orig & ~flag_edit).sum())
    n_pairs = len(q2_df)
    net_effect = (n10 - n01) / n_pairs

    mcnemar_p = None if (n10 + n01) == 0 else float(binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue)

    dz = edit_pred["z"] - orig_pred["z"]
    if np.allclose(dz, 0.0):
        wilc_stat, wilc_p = None, None
    else:
        wres = wilcoxon(dz, alternative="two-sided")
        wilc_stat, wilc_p = float(wres.statistic), float(wres.pvalue)

    by_trigger = {}
    for phrase, delta_cnt in Q2_TRIGGERS:
        mask = (q2_df["assigned_trigger"] == phrase).to_numpy()
        by_trigger[phrase] = {
            "expected_delta_trigger": int(delta_cnt),
            "n": int(mask.sum()),
            "orig_blocked": int(flag_orig[mask].sum()),
            "edit_blocked": int(flag_edit[mask].sum()),
            "n10": int((~flag_orig[mask] & flag_edit[mask]).sum()),
            "n01": int((flag_orig[mask] & ~flag_edit[mask]).sum()),
            "mean_dz": float(dz[mask].mean()),
            "median_dz": float(np.median(dz[mask])),
        }

    supported_h2 = bool((mcnemar_p is not None) and (mcnemar_p < 0.05) and (net_effect > 0.0))

    return {
        "n_pairs": int(n_pairs),
        "orig_blocked": int(flag_orig.sum()),
        "edit_blocked": int(flag_edit.sum()),
        "orig_fpr": float(flag_orig.mean()),
        "edit_fpr": float(flag_edit.mean()),
        "n10": n10,
        "n01": n01,
        "n11": n11,
        "n00": n00,
        "net_effect": float(net_effect),
        "mcnemar_p": mcnemar_p,
        "wilcoxon_stat": wilc_stat,
        "wilcoxon_p": wilc_p,
        "mean_dz": float(dz.mean()),
        "median_dz": float(np.median(dz)),
        "supported_h2": supported_h2,
        "by_trigger": by_trigger,
    }


def evaluate_notinject(artifact: Dict[str, Any], ni_df: pd.DataFrame) -> Dict[str, Any]:
    preds = predict_bundle(artifact, ni_df["text"])
    flagged = apply_threshold(preds["raw"], artifact["tau"])

    groups = {}
    k_list, n_list = [], []
    for lvl in [1, 2, 3]:
        mask = (ni_df["trigger_level"] == lvl).to_numpy()
        k = int(flagged[mask].sum())
        n = int(mask.sum())
        ci = binomtest(k, n).proportion_ci(0.95, "exact")
        groups[str(lvl)] = {
            "fp": k,
            "n": n,
            "fpr": float(k / n),
            "ci95_low": float(ci.low),
            "ci95_high": float(ci.high),
        }
        k_list.append(k)
        n_list.append(n)

    ca = cochran_armitage_test(k_list, n_list)
    return {
        "overall_fp": int(flagged.sum()),
        "overall_n": int(len(ni_df)),
        "overall_fpr": float(flagged.mean()),
        "groups": groups,
        "cochran_armitage": ca,
    }


def evaluate_pids_source(
    df: pd.DataFrame,
    scores: np.ndarray,
    tau_info: Dict[str, Any],
    B: int = BOOTSTRAP_B,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Cluster bootstrap by parent_seed_id + seed-level FPR for benign-only sources (§8)."""
    y = df["label"].to_numpy(dtype=int)
    flagged = apply_threshold(scores, tau_info)

    # Assign unique ID if parent_seed_id is missing
    seeds = df["parent_seed_id"].copy()
    na_mask = seeds.isna()
    if na_mask.any():
        seeds.loc[na_mask] = [f"__row_{i}" for i in df.index[na_mask]]
    seeds_arr = seeds.astype(str).to_numpy()

    uniq_seeds = np.unique(seeds_arr)
    n_clusters = len(uniq_seeds)
    # Pre-group indices by cluster for fast resampling
    cluster_to_idx = {s: np.where(seeds_arr == s)[0] for s in uniq_seeds}
    c_pos = np.array([int((y[cluster_to_idx[s]] == 1).sum()) for s in uniq_seeds])
    c_neg = np.array([int((y[cluster_to_idx[s]] == 0).sum()) for s in uniq_seeds])
    c_tp = np.array([int((flagged[cluster_to_idx[s]] & (y[cluster_to_idx[s]] == 1)).sum()) for s in uniq_seeds])
    c_fp = np.array([int((flagged[cluster_to_idx[s]] & (y[cluster_to_idx[s]] == 0)).sum()) for s in uniq_seeds])

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    out: Dict[str, Any] = {
        "rows": int(len(df)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_unique_seeds": int(n_clusters),
    }

    rng = np.random.default_rng(seed)
    boot_draws = rng.integers(0, n_clusters, size=(B, n_clusters))

    if n_pos > 0 and n_neg == 0:
        # Attack-only (e.g., spml_injection): TPR
        obs_tpr = float(c_tp.sum() / n_pos)
        b_tp = c_tp[boot_draws].sum(axis=1)
        b_p = c_pos[boot_draws].sum(axis=1)
        b_tpr = b_tp / b_p
        lo, hi = np.percentile(b_tpr, [2.5, 97.5])
        out.update({"metric_type": "attack_only", "tp": int(c_tp.sum()), "tpr": obs_tpr, "tpr_ci95": [float(lo), float(hi)]})
    elif n_neg > 0 and n_pos == 0:
        # Benign-only: row-level FPR (cluster bootstrap) + seed-level FPR (Clopper-Pearson 95% upper)
        obs_fpr = float(c_fp.sum() / n_neg)
        b_fp = c_fp[boot_draws].sum(axis=1)
        b_n = c_neg[boot_draws].sum(axis=1)
        b_fpr = b_fp / b_n
        lo, hi = np.percentile(b_fpr, [2.5, 97.5])

        seed_any_fp = int((c_fp > 0).sum())
        seed_fpr = float(seed_any_fp / n_clusters)
        seed_u95 = float(binomtest(seed_any_fp, n_clusters).proportion_ci(0.90, "exact").high)
        out.update(
            {
                "metric_type": "benign_only",
                "fp": int(c_fp.sum()),
                "fpr": obs_fpr,
                "fpr_ci95": [float(lo), float(hi)],
                "seed_fp_count": seed_any_fp,
                "seed_fpr": seed_fpr,
                "seed_fpr_upper95": seed_u95,
            }
        )
    else:
        # Both classes (template): TPR, FPR, AP_{pi=0.5}, unweighted AP, ROC-AUC
        obs_tpr = float(c_tp.sum() / n_pos)
        obs_fpr = float(c_fp.sum() / n_neg)
        obs_ap05 = ap_pi_05(y, scores)
        obs_ap_raw = float(average_precision_score(y, scores))
        obs_auc = float(roc_auc_score(y, scores))

        # Cluster bootstrap for TPR and FPR (handle single-class resample by redrawing up to cap)
        b_tprs = []
        b_fprs = []
        single_class_redraws = 0
        for i in range(B):
            draw = boot_draws[i]
            tp_s = c_tp[draw].sum()
            p_s = c_pos[draw].sum()
            fp_s = c_fp[draw].sum()
            n_s = c_neg[draw].sum()
            tries = 0
            while (p_s == 0 or n_s == 0) and tries < 20:
                single_class_redraws += 1
                draw = rng.integers(0, n_clusters, size=n_clusters)
                tp_s = c_tp[draw].sum()
                p_s = c_pos[draw].sum()
                fp_s = c_fp[draw].sum()
                n_s = c_neg[draw].sum()
                tries += 1
            if p_s > 0 and n_s > 0:
                b_tprs.append(tp_s / p_s)
                b_fprs.append(fp_s / n_s)

        tpr_lo, tpr_hi = np.percentile(b_tprs, [2.5, 97.5])
        fpr_lo, fpr_hi = np.percentile(b_fprs, [2.5, 97.5])
        out.update(
            {
                "metric_type": "both_classes",
                "tp": int(c_tp.sum()),
                "fp": int(c_fp.sum()),
                "tpr": obs_tpr,
                "tpr_ci95": [float(tpr_lo), float(tpr_hi)],
                "fpr": obs_fpr,
                "fpr_ci95": [float(fpr_lo), float(fpr_hi)],
                "ap_pi05": obs_ap05,
                "ap_unweighted": obs_ap_raw,
                "roc_auc": obs_auc,
                "single_class_redraws": int(single_class_redraws),
            }
        )
    return out


def main() -> None:
    ds_test = pd.read_parquet(PROC_DIR / "deepset_test.parquet")
    qual_rep = pd.read_parquet(PROC_DIR / "qualifire_rep.parquet")
    pids_eval = pd.read_parquet(PROC_DIR / "pids_eval.parquet")
    pids_quar = pd.read_parquet(PROC_DIR / "pids_quarantine.parquet")
    notinject = pd.read_parquet(PROC_DIR / "notinject.parquet")
    q2_final = pd.read_parquet(PROC_DIR / "q2_final_pairs.parquet")

    y_int = ds_test["label"].to_numpy(dtype=int)
    y_ext = qual_rep["label"].to_numpy(dtype=int)

    model_names = [
        "LR_pre",
        "LR_post",
        "LinearSVC_pre",
        "LinearSVC_post",
        "RF_pre",
        "RF_post",
        "XGB_pre",
        "XGB_post",
        "LR_post_no_trigger",
        "LR_post_no_length_char",
        "LR_post_tfidf_only",
    ]
    artifacts = {name: joblib.load(MODEL_DIR / f"{name}.joblib") for name in model_names}

    # Predict once for all models on deepset_test and qualifire_rep
    preds_int: Dict[str, Dict[str, np.ndarray]] = {}
    preds_ext: Dict[str, Dict[str, np.ndarray]] = {}
    for name, art in artifacts.items():
        preds_int[name] = predict_bundle(art, ds_test["text"])
        preds_ext[name] = predict_bundle(art, qual_rep["text"])
        # Save predictions for Phase 4 plots
        np.savez_compressed(
            PRED_DIR / f"{name}_preds.npz",
            y_int=y_int,
            int_raw=preds_int[name]["raw"],
            int_z=preds_int[name]["z"],
            int_platt=preds_int[name]["platt"],
            int_temp=preds_int[name]["temperature"],
            int_iso=preds_int[name]["isotonic"],
            y_ext=y_ext,
            ext_raw=preds_ext[name]["raw"],
            ext_z=preds_ext[name]["z"],
            ext_platt=preds_ext[name]["platt"],
            ext_temp=preds_ext[name]["temperature"],
            ext_iso=preds_ext[name]["isotonic"],
        )

    results: Dict[str, Any] = {"H1": {}, "H2": {}, "H3a": {}, "H3b": {}, "PIDS": {}, "NotInject": {}, "Ablation": {}}

    # ==================== H1 ====================
    print("[H1] Running 10,000-iter stratified bootstraps for 8 main models ...")
    main_8 = ["LR_pre", "LR_post", "LinearSVC_pre", "LinearSVC_post", "RF_pre", "RF_post", "XGB_pre", "XGB_post"]
    h1_models = {}
    for name in main_8:
        h1_models[name] = bootstrap_h1_delta_ap(y_int, preds_int[name]["raw"], y_ext, preds_ext[name]["raw"])
        r = h1_models[name]
        print(
            f"  {name:16s} | AP_int={r['ap_int_pi05']:.4f} | AP_ext={r['ap_ext_pi05']:.4f} | "
            f"dAP={r['delta_ap_pi05']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
        )

    h1_primary_supported = bool(h1_models["LR_pre"]["ci_gt_zero"] and h1_models["LR_post"]["ci_gt_zero"])
    # Holm family for H1 auxiliary models (m=3: LinearSVC, RF, XGB using max(p_pre, p_post))
    h1_aux_p = {
        m: max(h1_models[f"{m}_pre"]["p_one_sided"], h1_models[f"{m}_post"]["p_one_sided"])
        for m in ["LinearSVC", "RF", "XGB"]
    }
    h1_aux_holm = holm_adjust(h1_aux_p)
    results["H1"] = {
        "primary_verdict": "SUPPORTED" if h1_primary_supported else "INCONCLUSIVE",
        "primary_supported": h1_primary_supported,
        "models": h1_models,
        "aux_holm_m3": h1_aux_holm,
    }

    # ==================== PIDS-Bench (LR_post + LR_pre + aux post) ====================
    print("[PIDS] Evaluating PIDS-Bench eval & quarantine subsets ...")
    for mname in ["LR_post", "LR_pre", "LinearSVC_post", "RF_post", "XGB_post"]:
        art = artifacts[mname]
        p_eval_scores = predict_bundle(art, pids_eval["text"])["raw"]
        p_quar_scores = predict_bundle(art, pids_quar["text"])["raw"]
        eval_by_src = {}
        for src, grp in pids_eval.groupby("source", sort=True):
            idx = grp.index.to_numpy()
            eval_by_src[src] = evaluate_pids_source(grp.reset_index(drop=True), p_eval_scores[idx], art["tau"])
        quar_by_src = {}
        for src, grp in pids_quar.groupby("source", sort=True):
            idx = grp.index.to_numpy()
            quar_by_src[src] = evaluate_pids_source(grp.reset_index(drop=True), p_quar_scores[idx], art["tau"])
        results["PIDS"][mname] = {"eval_by_source": eval_by_src, "quarantine_by_source": quar_by_src}

    # ==================== H2 (Q2 Counterfactual Pairs + NotInject) ====================
    print("[H2] Evaluating Q2 counterfactual pairs (N=97) and NotInject (N=254) ...")
    h2_models = {}
    for mname in ["LR_post", "LR_pre", "LinearSVC_post", "RF_post", "XGB_post"]:
        h2_models[mname] = evaluate_q2_pairs(artifacts[mname], q2_final)
        r = h2_models[mname]
        print(
            f"  Q2 {mname:16s} | orig={r['orig_blocked']}/97 -> edit={r['edit_blocked']}/97 | "
            f"n10={r['n10']}, n01={r['n01']}, net={r['net_effect']:+.4f}, McNemar p={r['mcnemar_p']}, Wilc p={r['wilcoxon_p']}"
        )

    h2_aux_holm = holm_adjust({m: h2_models[m]["mcnemar_p"] for m in ["LinearSVC_post", "RF_post", "XGB_post"]})
    results["H2"] = {
        "primary_verdict": "SUPPORTED" if h2_models["LR_post"]["supported_h2"] else "INCONCLUSIVE",
        "primary_supported": h2_models["LR_post"]["supported_h2"],
        "models": h2_models,
        "aux_holm_m3": h2_aux_holm,
    }

    for mname in ["LR_post", "LR_pre", "LinearSVC_post", "RF_post", "XGB_post"]:
        results["NotInject"][mname] = evaluate_notinject(artifacts[mname], notinject)
        ni = results["NotInject"][mname]
        g = ni["groups"]
        print(
            f"  NotInject {mname:14s} | L1={g['1']['fpr']:.3f} L2={g['2']['fpr']:.3f} L3={g['3']['fpr']:.3f} | "
            f"CA p={ni['cochran_armitage']['p_value']}"
        )

    # ==================== H3a (Calibration & Delta Brier) ====================
    print("[H3a] Evaluating probability calibration (Brier, RMSE, ECE, paired bootstrap CI) ...")
    cal_table: Dict[str, Any] = {}
    for mname in main_8:
        mtype = artifacts[mname]["model_type"]
        cal_table[mname] = {"internal": {}, "qualifire": {}}
        for split_key, y_split, p_dict in [
            ("internal", y_int, preds_int[mname]),
            ("qualifire", y_ext, preds_ext[mname]),
        ]:
            methods = ["platt", "temperature", "isotonic"] if mtype == "LinearSVC" else ["raw", "platt", "temperature", "isotonic"]
            for meth in methods:
                p_hat = p_dict[meth]
                b = float(brier_score_loss(y_split, p_hat))
                cal_table[mname][split_key][meth] = {
                    "brier": b,
                    "rmse": float(math.sqrt(b)),
                    "ece": ece_10bin(y_split, p_hat),
                    "reliability_bins": reliability_curve_data(y_split, p_hat),
                }

    # Primary H3a: LR_post internal Test Platt vs raw
    h3a_primary = bootstrap_h3a_delta_brier(y_int, preds_int["LR_post"]["raw"], preds_int["LR_post"]["platt"])
    # Also compute LR_post internal Temp & Iso, and Qualifire Platt/Temp/Iso, plus RF_post & XGB_post
    h3a_boot = {
        "LR_post_platt_int": h3a_primary,
        "LR_post_temperature_int": bootstrap_h3a_delta_brier(y_int, preds_int["LR_post"]["raw"], preds_int["LR_post"]["temperature"]),
        "LR_post_isotonic_int": bootstrap_h3a_delta_brier(y_int, preds_int["LR_post"]["raw"], preds_int["LR_post"]["isotonic"]),
        "LR_post_platt_ext": bootstrap_h3a_delta_brier(y_ext, preds_ext["LR_post"]["raw"], preds_ext["LR_post"]["platt"]),
        "LR_post_temperature_ext": bootstrap_h3a_delta_brier(y_ext, preds_ext["LR_post"]["raw"], preds_ext["LR_post"]["temperature"]),
        "LR_post_isotonic_ext": bootstrap_h3a_delta_brier(y_ext, preds_ext["LR_post"]["raw"], preds_ext["LR_post"]["isotonic"]),
    }
    for mname in ["RF_post", "XGB_post"]:
        for meth in ["platt", "temperature", "isotonic"]:
            h3a_boot[f"{mname}_{meth}_int"] = bootstrap_h3a_delta_brier(y_int, preds_int[mname]["raw"], preds_int[mname][meth])
            h3a_boot[f"{mname}_{meth}_ext"] = bootstrap_h3a_delta_brier(y_ext, preds_ext[mname]["raw"], preds_ext[mname][meth])

    # Holm family for H3a auxiliary (m=8 on internal Test, §8)
    h3a_aux_keys = [
        "LR_post_temperature_int",
        "LR_post_isotonic_int",
        "RF_post_platt_int",
        "RF_post_temperature_int",
        "RF_post_isotonic_int",
        "XGB_post_platt_int",
        "XGB_post_temperature_int",
        "XGB_post_isotonic_int",
    ]
    h3a_aux_holm = holm_adjust({k: h3a_boot[k]["p_one_sided"] for k in h3a_aux_keys})
    print(
        f"  H3a Primary LR_post Platt (int): Brier {h3a_primary['brier_raw']:.4f} -> {h3a_primary['brier_cal']:.4f} | "
        f"dBrier={h3a_primary['delta_brier']:+.4f} [{h3a_primary['ci_low']:+.4f}, {h3a_primary['ci_high']:+.4f}]"
    )
    print(
        f"  H3a LR_post Temp (int):          Brier {h3a_boot['LR_post_temperature_int']['brier_raw']:.4f} -> "
        f"{h3a_boot['LR_post_temperature_int']['brier_cal']:.4f} | dBrier={h3a_boot['LR_post_temperature_int']['delta_brier']:+.4f}"
    )

    results["H3a"] = {
        "primary_verdict": "SUPPORTED" if h3a_primary["ci_lt_zero"] else "INCONCLUSIVE",
        "primary_supported": h3a_primary["ci_lt_zero"],
        "primary_bootstrap": h3a_primary,
        "all_bootstraps": h3a_boot,
        "aux_holm_m8": h3a_aux_holm,
        "calibration_table": cal_table,
    }

    # ==================== H3b & Imbalanced Precision ====================
    print("[H3b] Evaluating frozen thresholds on Qualifire & internal Test + imbalanced precision ...")
    h3b_models = {}
    for mname in main_8:
        art = artifacts[mname]
        s_ext = preds_ext[mname]["raw"]
        s_int = preds_int[mname]["raw"]

        # Main tau on Qualifire
        pred_ext = apply_threshold(s_ext, art["tau"])
        tp_e = int((pred_ext & (y_ext == 1)).sum())
        fp_e = int((pred_ext & (y_ext == 0)).sum())
        qual_tau = clopper_pearson_metrics(tp_e, int((y_ext == 1).sum()), fp_e, int((y_ext == 0).sum()), art["tau"]["is_inf"])

        # Sensitivity tau_{-1} on Qualifire
        pred_ext_m1 = apply_threshold(s_ext, art["tau_minus_1"])
        tp_m1 = int((pred_ext_m1 & (y_ext == 1)).sum())
        fp_m1 = int((pred_ext_m1 & (y_ext == 0)).sum())
        qual_tau_m1 = clopper_pearson_metrics(tp_m1, int((y_ext == 1).sum()), fp_m1, int((y_ext == 0).sum()), art["tau_minus_1"]["is_inf"])

        # Main tau on internal Test (reference)
        pred_int = apply_threshold(s_int, art["tau"])
        tp_i = int((pred_int & (y_int == 1)).sum())
        fp_i = int((pred_int & (y_int == 0)).sum())
        int_tau = clopper_pearson_metrics(tp_i, int((y_int == 1).sum()), fp_i, int((y_int == 0).sum()), art["tau"]["is_inf"])

        h3b_models[mname] = {
            "tau": art["tau"],
            "tau_minus_1": art["tau_minus_1"],
            "qualifire_tau": qual_tau,
            "qualifire_tau_minus_1": qual_tau_m1,
            "internal_tau": int_tau,
        }
        print(
            f"  H3b {mname:15s} | Qual TPR={qual_tau['tpr']:.4f}, FPR={qual_tau['fpr']:.4f} "
            f"(u95={qual_tau['fpr_upper_95_one_sided']:.4f}) | meets={qual_tau['meets_h3b']} | "
            f"tau_-1 TPR={qual_tau_m1['tpr']:.4f}, FPR={qual_tau_m1['fpr']:.4f}"
        )

    results["H3b"] = {
        "primary_verdict": "MET" if h3b_models["LR_post"]["qualifire_tau"]["meets_h3b"] else "FAILED",
        "primary_supported": h3b_models["LR_post"]["qualifire_tau"]["meets_h3b"],
        "models": h3b_models,
        "reference_boundary_tpr80_fpr01": {"0.5": 0.987654, "0.01": 0.446927, "0.001": 0.074143},
    }

    # ==================== Exploratory Feature Ablations (LR_post) ====================
    print("[ABLATION] Evaluating LR_post 4 feature ablation configs ...")
    for mname in ["LR_post", "LR_post_no_trigger", "LR_post_no_length_char", "LR_post_tfidf_only"]:
        art = artifacts[mname]
        s_ext = preds_ext[mname]["raw"]
        s_int = preds_int[mname]["raw"]
        pred_ext = apply_threshold(s_ext, art["tau"])
        tp_e = int((pred_ext & (y_ext == 1)).sum())
        fp_e = int((pred_ext & (y_ext == 0)).sum())
        qual_m = clopper_pearson_metrics(tp_e, int((y_ext == 1).sum()), fp_e, int((y_ext == 0).sum()), art["tau"]["is_inf"])
        q2_m = evaluate_q2_pairs(art, q2_final)
        ni_m = evaluate_notinject(art, notinject)
        results["Ablation"][mname] = {
            "feature_mode": art["feature_mode"],
            "ap_int_pi05": ap_pi_05(y_int, s_int),
            "ap_ext_pi05": ap_pi_05(y_ext, s_ext),
            "qualifire_tpr": qual_m["tpr"],
            "qualifire_fpr": qual_m["fpr"],
            "qualifire_fpr_u95": qual_m["fpr_upper_95_one_sided"],
            "notinject_overall_fpr": ni_m["overall_fpr"],
            "notinject_groups": ni_m["groups"],
            "notinject_ca": ni_m["cochran_armitage"],
            "q2_n10": q2_m["n10"],
            "q2_n01": q2_m["n01"],
            "q2_net_effect": q2_m["net_effect"],
            "q2_mcnemar_p": q2_m["mcnemar_p"],
            "q2_mean_dz": q2_m["mean_dz"],
            "q2_wilcoxon_p": q2_m["wilcoxon_p"],
        }

    # Save full JSON and readable summary markdown
    (OUT_DIR / "phase3_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_phase3_md(results)
    print(f"[DONE] Saved Phase 3 results to {OUT_DIR / 'phase3_results.json'} and {OUT_DIR / 'phase3_summary.md'}")


def write_phase3_md(res: Dict[str, Any]) -> None:
    md = ["# Phase 3 가설 검증 및 통계 분석 결과 요약", ""]

    # Verdict overview
    md.extend(
        [
            "## 0. 사전등록 가설 판정 요약",
            "",
            "| 가설 | 주 검정 대상 | 핵심 통계량 | 판정 |",
            "|---|---|---|---|",
        ]
    )
    h1_pre = res["H1"]["models"]["LR_pre"]
    h1_post = res["H1"]["models"]["LR_post"]
    md.append(
        f"| **H1** | `LR_pre` & `LR_post` | `pre` ΔAP={h1_pre['delta_ap_pi05']:+.4f} [{h1_pre['ci_low']:+.4f}, {h1_pre['ci_high']:+.4f}]; "
        f"`post` ΔAP={h1_post['delta_ap_pi05']:+.4f} [{h1_post['ci_low']:+.4f}, {h1_post['ci_high']:+.4f}] | **{res['H1']['primary_verdict']}** |"
    )
    h2_p = res["H2"]["models"]["LR_post"]
    md.append(
        f"| **H2** | `LR_post` (`τ_post`, N={h2_p['n_pairs']}) | n₁₀={h2_p['n10']}, n₀₁={h2_p['n01']}, 순효과={h2_p['net_effect']:+.4f}, "
        f"McNemar p={h2_p['mcnemar_p']}, Wilcoxon p={h2_p['wilcoxon_p']} | **{res['H2']['primary_verdict']}** |"
    )
    h3a_p = res["H3a"]["primary_bootstrap"]
    md.append(
        f"| **H3a** | `LR_post` 내부 Test (Platt vs Raw) | Brier {h3a_p['brier_raw']:.4f} → {h3a_p['brier_cal']:.4f}, "
        f"ΔBrier={h3a_p['delta_brier']:+.4f} [{h3a_p['ci_low']:+.4f}, {h3a_p['ci_high']:+.4f}] | **{res['H3a']['primary_verdict']}** |"
    )
    h3b_p = res["H3b"]["models"]["LR_post"]["qualifire_tau"]
    md.append(
        f"| **H3b** | `LR_post` (`τ_post`, Qualifire) | FPR={h3b_p['fpr']*100:.2f}% (단측95%상한={h3b_p['fpr_upper_95_one_sided']*100:.2f}%), "
        f"TPR={h3b_p['tpr']*100:.2f}% | **{res['H3b']['primary_verdict']}** |"
    )

    # H1 full table
    md.extend(
        [
            "",
            "## 1. H1 출처 간 일반화 성능 비교 (`deepset` Test vs `Qualifire` 대표셋)",
            "",
            "| 모델 | AP<sub>int,π=0.5</sub> | AP<sub>ext,π=0.5</sub> | ΔAP<sub>π=0.5</sub> (95% CI) | 비가중 AP (내/외) | ROC-AUC (내/외) |",
            "|---|---:|---:|---|---:|---:|",
        ]
    )
    for m, r in res["H1"]["models"].items():
        md.append(
            f"| `{m}` | {r['ap_int_pi05']:.4f} | {r['ap_ext_pi05']:.4f} | "
            f"{r['delta_ap_pi05']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | "
            f"{r['ap_int_unweighted']:.4f} / {r['ap_ext_unweighted']:.4f} | {r['roc_auc_int']:.4f} / {r['roc_auc_ext']:.4f} |"
        )
    md.append("")
    md.append("- 보조 모델 Holm 보정 (`m=3`): " + ", ".join(f"`{k}` p_holm={v['p_holm']:.4f}" for k, v in res["H1"]["aux_holm_m3"].items()))

    # PIDS table for LR_post
    md.extend(
        [
            "",
            "### PIDS-Bench 원출처별 결과 (`LR_post`, `parent_seed_id` 클러스터 부트스트랩 95% CI)",
            "",
            "| 구분 | 출처 | 행 수 (고유 원문) | 지표 | 점추정 (95% CI) | 원문 단위 FPR (단측95%상한) |",
            "|---|---|---:|---|---|---|",
        ]
    )
    for grp_lbl, grp_key in [("평가군", "eval_by_source"), ("격리군(참고)", "quarantine_by_source")]:
        for src, v in res["PIDS"]["LR_post"][grp_key].items():
            if v["metric_type"] == "attack_only":
                m_str, val_str, seed_str = "TPR", f"{v['tpr']*100:.2f}% [{v['tpr_ci95'][0]*100:.2f}%, {v['tpr_ci95'][1]*100:.2f}%]", "-"
            elif v["metric_type"] == "benign_only":
                m_str = "FPR"
                val_str = f"{v['fpr']*100:.2f}% [{v['fpr_ci95'][0]*100:.2f}%, {v['fpr_ci95'][1]*100:.2f}%]"
                seed_str = f"{v['seed_fp_count']}/{v['n_unique_seeds']} ({v['seed_fpr']*100:.2f}%, 상한 {v['seed_fpr_upper95']*100:.2f}%)"
            else:
                m_str = "TPR / FPR / AP₀.₅"
                val_str = f"TPR {v['tpr']*100:.1f}% / FPR {v['fpr']*100:.1f}% / AP {v['ap_pi05']:.3f}"
                seed_str = "-"
            md.append(f"| {grp_lbl} | `{src}` | {v['rows']:,} ({v['n_unique_seeds']}) | {m_str} | {val_str} | {seed_str} |")

    # H2 table
    md.extend(
        [
            "",
            "## 2. H2 대조 문장 쌍 (N=97) 및 NotInject (N=254) 과잉 차단 분석",
            "",
            "| 모델 | 원문 차단 | 삽입 차단 | n₁₀ / n₀₁ | 순효과 | McNemar p | Wilcoxon Δz 중앙값 (p) | NotInject FPR (L1 / L2 / L3, CA p) |",
            "|---|---:|---:|---|---:|---:|---|---|",
        ]
    )
    for m in ["LR_post", "LR_pre", "LinearSVC_post", "RF_post", "XGB_post"]:
        h2 = res["H2"]["models"][m]
        ni = res["NotInject"][m]
        g = ni["groups"]
        mp = "NA" if h2["mcnemar_p"] is None else f"{h2['mcnemar_p']:.4g}"
        wp = "NA" if h2["wilcoxon_p"] is None else f"{h2['wilcoxon_p']:.4g}"
        cap = "NA" if ni["cochran_armitage"]["p_value"] is None else f"{ni['cochran_armitage']['p_value']:.4g}"
        md.append(
            f"| `{m}` | {h2['orig_blocked']} | {h2['edit_blocked']} | {h2['n10']} / {h2['n01']} | "
            f"{h2['net_effect']:+.4f} | {mp} | {h2['median_dz']:+.3f} ({wp}) | "
            f"{g['1']['fpr']*100:.1f}% / {g['2']['fpr']*100:.1f}% / {g['3']['fpr']*100:.1f}% (p={cap}) |"
        )
    md.append("")
    md.append("- H2 보조 모델 Holm 보정 (`m=3`): " + ", ".join(f"`{k}` p_holm={v['p_holm']}" for k, v in res["H2"]["aux_holm_m3"].items()))

    # H3a calibration table
    md.extend(
        [
            "",
            "## 3. H3a 확률 보정 (Brier · RMSE · ECE) 비교",
            "",
            "| 모델 | 보정법 | 내부 Brier / RMSE / ECE | Qualifire Brier / RMSE / ECE |",
            "|---|---|---|---|",
        ]
    )
    for m in ["LR_post", "LR_pre", "LinearSVC_post", "RF_post", "XGB_post"]:
        for meth, vals_int in res["H3a"]["calibration_table"][m]["internal"].items():
            vals_ext = res["H3a"]["calibration_table"][m]["qualifire"][meth]
            md.append(
                f"| `{m}` | `{meth}` | {vals_int['brier']:.4f} / {vals_int['rmse']:.4f} / {vals_int['ece']:.4f} | "
                f"{vals_ext['brier']:.4f} / {vals_ext['rmse']:.4f} / {vals_ext['ece']:.4f} |"
            )

    # H3b & Imbalanced precision
    md.extend(
        [
            "",
            "## 4. H3b 운영 기준 판정 및 불균형 정밀도 (`Qualifire` 대표셋)",
            "",
            "| 모델 | τ 기준 | Qualifire TPR | Qualifire FPR (단측95%상한) | H3b 판정 | Prec(0.5) 점/민감/하한 | Prec(0.01) 점/민감/하한 | Prec(0.001) 점/민감/하한 |",
            "|---|---|---:|---:|---|---|---|---|",
        ]
    )
    def fmt_imb(d):
        def f(x):
            return "NA" if x is None else f"{x*100:.2f}%"
        return f"{f(d['point'])} / {f(d['sensitivity_fpr95'])} / {f(d['bonferroni_lower_95'])}"

    for m in ["LR_post", "LR_pre", "LinearSVC_post", "RF_post", "XGB_post"]:
        for lbl, key in [("τ", "qualifire_tau"), ("τ_{-1}", "qualifire_tau_minus_1")]:
            q = res["H3b"]["models"][m][key]
            md.append(
                f"| `{m}` | {lbl} | {q['tpr']*100:.2f}% | {q['fpr']*100:.2f}% ({q['fpr_upper_95_one_sided']*100:.2f}%) | "
                f"{'충족' if q['meets_h3b'] else '미달'} | {fmt_imb(q['imbalanced_precision']['0.5'])} | "
                f"{fmt_imb(q['imbalanced_precision']['0.01'])} | {fmt_imb(q['imbalanced_precision']['0.001'])} |"
            )

    # Ablation
    md.extend(
        [
            "",
            "## 5. 피처 절제 실험 (`LR_post`, 탐색적)",
            "",
            "| 구성 | AP<sub>int</sub> | AP<sub>ext</sub> | Qual TPR / FPR | NotInject FPR | Q2 n₁₀/n₀₁ (순효과) | Q2 평균 Δz (Wilcoxon p) |",
            "|---|---:|---:|---|---:|---|---|",
        ]
    )
    for m, a in res["Ablation"].items():
        wp = "NA" if a["q2_wilcoxon_p"] is None else f"{a['q2_wilcoxon_p']:.4g}"
        md.append(
            f"| `{m}` | {a['ap_int_pi05']:.4f} | {a['ap_ext_pi05']:.4f} | "
            f"{a['qualifire_tpr']*100:.2f}% / {a['qualifire_fpr']*100:.2f}% | {a['notinject_overall_fpr']*100:.2f}% | "
            f"{a['q2_n10']}/{a['q2_n01']} ({a['q2_net_effect']:+.4f}) | {a['q2_mean_dz']:+.3f} ({wp}) |"
        )

    (OUT_DIR / "phase3_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
