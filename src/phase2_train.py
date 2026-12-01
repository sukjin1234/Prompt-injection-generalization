"""Phase 2: 60/20/20 StratifiedGroupKFold split, 5-fold CV tuning, retraining, calibration, and threshold freezing (§5, §6)."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from utils import SEED, extract_meta_features

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
MODEL_DIR = OUT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CLIP_EPS = 1e-6
FPR_BUDGET = 0.01

ALL_META_COLS = [
    "char_len",
    "word_len",
    "avg_word_len",
    "special_char_ratio",
    "upper_ratio",
    "trigger_word_count",
]
LENGTH_CHAR_COLS = [
    "char_len",
    "word_len",
    "avg_word_len",
    "special_char_ratio",
    "upper_ratio",
]

FEATURE_MODES = {
    "full": ALL_META_COLS,
    "no_trigger": LENGTH_CHAR_COLS,
    "no_length_char": ["trigger_word_count"],
    "tfidf_only": [],
}


def ap_pi_05(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Prevalence-standardized AP at pi=0.5 (§8)."""
    y = np.asarray(y_true, dtype=int)
    p_hat = float(y.mean())
    if p_hat <= 0.0 or p_hat >= 1.0:
        raise ValueError(f"Single-class slice in ap_pi_05: p_hat={p_hat}")
    w = np.where(y == 1, 0.5 / p_hat, 0.5 / (1.0 - p_hat))
    return float(average_precision_score(y, scores, sample_weight=w))


class FeaturePipeline:
    """Fit TF-IDF and StandardScaler strictly inside the training fold (§5)."""

    def __init__(self, feature_mode: str = "full"):
        self.feature_mode = feature_mode
        self.meta_cols = FEATURE_MODES[feature_mode]
        self.tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=5000,
            sublinear_tf=True,
        )
        self.scaler = StandardScaler() if self.meta_cols else None

    def fit_transform(self, texts: pd.Series) -> csr_matrix:
        X_txt = self.tfidf.fit_transform(texts.astype(str))
        if not self.meta_cols:
            return X_txt.tocsr()
        meta_df = extract_meta_features(texts)[self.meta_cols]
        X_meta = self.scaler.fit_transform(meta_df.to_numpy(dtype=float))
        return hstack([X_txt, csr_matrix(X_meta)], format="csr")

    def transform(self, texts: pd.Series) -> csr_matrix:
        X_txt = self.tfidf.transform(texts.astype(str))
        if not self.meta_cols:
            return X_txt.tocsr()
        meta_df = extract_meta_features(texts)[self.meta_cols]
        X_meta = self.scaler.transform(meta_df.to_numpy(dtype=float))
        return hstack([X_txt, csr_matrix(X_meta)], format="csr")


def raw_scores_and_z(model: Any, model_type: str, X: csr_matrix) -> Tuple[np.ndarray, np.ndarray]:
    """Return (raw_score, z_logit_or_decision) per §6."""
    if model_type == "LinearSVC":
        dec = np.asarray(model.decision_function(X), dtype=float)
        return dec, dec
    probs = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    z = logit(np.clip(probs, CLIP_EPS, 1.0 - CLIP_EPS))
    return probs, z


def get_param_grid(model_type: str) -> List[Dict[str, Any]]:
    """Return parameter grid ordered by tie-breaking preference (§5, simpler/more regularized first)."""
    if model_type == "LR":
        return [{"C": c} for c in [0.01, 0.1, 1.0, 10.0, 100.0]]
    if model_type == "LinearSVC":
        return [{"C": c} for c in [0.01, 0.1, 1.0, 10.0]]
    if model_type == "RF":
        grid = []
        # Tie-break: larger min_samples_leaf -> smaller max_depth (numeric first) -> smaller n_estimators
        for msl in [3, 1]:
            for md in [10, 30, None]:
                for ne in [200, 500]:
                    grid.append({"n_estimators": ne, "max_depth": md, "min_samples_leaf": msl})
        return grid
    if model_type == "XGB":
        grid = []
        # Tie-break: smaller max_depth -> smaller n_estimators -> smaller learning_rate
        for md in [3, 6]:
            for ne in [200, 500]:
                for lr in [0.05, 0.1]:
                    grid.append({"max_depth": md, "n_estimators": ne, "learning_rate": lr})
        return grid
    raise ValueError(f"Unknown model_type: {model_type}")


def build_estimator(model_type: str, params: Dict[str, Any]) -> Any:
    if model_type == "LR":
        return LogisticRegression(
            C=params["C"],
            class_weight=None,
            max_iter=1000,
            random_state=SEED,
        )
    if model_type == "LinearSVC":
        return LinearSVC(
            C=params["C"],
            class_weight=None,
            dual="auto",
            max_iter=5000,
            random_state=SEED,
        )
    if model_type == "RF":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=SEED,
            n_jobs=-1,
        )
    if model_type == "XGB":
        return XGBClassifier(
            max_depth=params["max_depth"],
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            random_state=SEED,
            eval_metric="logloss",
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model_type: {model_type}")


def fit_platt_calibrator(z: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Fit Platt scaling (a*z + b) on Calib-Val with Platt (1999) smoothing fallback if separating/diverging (§6)."""
    z_arr = np.asarray(z, dtype=float)
    y_arr = np.asarray(y, dtype=int)

    converged = False
    a, b = 1.0, 0.0
    used_smoothing = False
    reason = ""

    try:
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            lr = LogisticRegression(C=np.inf, max_iter=1000, random_state=SEED)
            lr.fit(z_arr.reshape(-1, 1), y_arr)
            a = float(lr.coef_[0, 0])
            b = float(lr.intercept_[0])
            has_conv_warn = any("converge" in str(w.message).lower() for w in wlist)
            converged = (not has_conv_warn) and math.isfinite(a) and math.isfinite(b) and (abs(a) <= 100.0)
            if not converged:
                reason = f"diverged_or_nonconverged (a={a:.4f}, b={b:.4f}, warn={has_conv_warn})"
    except Exception as e:
        reason = f"exception: {type(e).__name__}: {e}"

    if not converged:
        # Platt (1999) target smoothing fallback
        used_smoothing = True
        n_pos = int((y_arr == 1).sum())
        n_neg = int((y_arr == 0).sum())
        t = np.where(y_arr == 1, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))

        def nll(theta: np.ndarray) -> float:
            aa, bb = theta[0], theta[1]
            logits = np.clip(aa * z_arr + bb, -500.0, 500.0)
            # Stable binary cross-entropy: log(1 + exp(logits)) - t * logits
            loss = np.logaddexp(0.0, logits) - t * logits
            return float(np.mean(loss))

        res = minimize(nll, x0=np.array([1.0, 0.0]), method="BFGS")
        a, b = float(res.x[0]), float(res.x[1])

    return {
        "a": a,
        "b": b,
        "used_platt_smoothing": used_smoothing,
        "fallback_reason": reason,
    }


def fit_temperature_calibrator(z: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Fit Temperature scaling sigmoid(z / T) minimizing log loss over log T in [-5, 5] (§6)."""
    z_arr = np.asarray(z, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    def nll(log_t: float) -> float:
        t = math.exp(log_t)
        scaled = np.clip(z_arr / t, -500.0, 500.0)
        loss = np.logaddexp(0.0, scaled) - y_arr * scaled
        return float(np.mean(loss))

    res = minimize_scalar(nll, bounds=(-5.0, 5.0), method="bounded")
    log_t_opt = float(res.x)
    t_opt = float(math.exp(log_t_opt))
    return {"T": t_opt, "log_T": log_t_opt, "nll": float(res.fun)}


def fit_isotonic_calibrator(z: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(np.asarray(z, dtype=float), np.asarray(y, dtype=float))
    return iso


def select_threshold(scores: np.ndarray, y: np.ndarray, fpr_budget: float = FPR_BUDGET) -> Dict[str, Any]:
    """Select tau maximizing TPR subject to observed FPR <= fpr_budget; tie-break largest tau (§6)."""
    s = np.asarray(scores, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    pos_mask = y_arr == 1
    neg_mask = y_arr == 0
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())

    candidates = sorted(set(s.tolist())) + [float("inf")]
    best_tau = float("inf")
    best_tpr = -1.0
    best_fpr = 0.0
    best_fp = 0
    best_tp = 0

    for tau in candidates:
        pred = s >= tau
        fp = int((pred & neg_mask).sum())
        tp = int((pred & pos_mask).sum())
        fpr = fp / n_neg if n_neg > 0 else 0.0
        tpr = tp / n_pos if n_pos > 0 else 0.0
        if fpr <= fpr_budget + 1e-12:
            if (tpr > best_tpr + 1e-12) or (abs(tpr - best_tpr) <= 1e-12 and tau > best_tau):
                best_tpr = tpr
                best_tau = tau
                best_fpr = fpr
                best_fp = fp
                best_tp = tp

    return {
        "tau": None if math.isinf(best_tau) else float(best_tau),
        "is_inf": bool(math.isinf(best_tau)),
        "val_tpr": float(best_tpr),
        "val_fpr": float(best_fpr),
        "val_tp": best_tp,
        "val_fp": best_fp,
        "val_n_pos": n_pos,
        "val_n_neg": n_neg,
    }


def select_threshold_leave_one_neg_out(scores: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Sensitivity threshold tau_{-1}: drop single highest-scoring benign sample in Threshold-Val (§6)."""
    s = np.asarray(scores, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    neg_indices = np.where(y_arr == 0)[0]
    drop_idx = int(neg_indices[np.argmax(s[neg_indices])])
    keep_mask = np.ones(len(y_arr), dtype=bool)
    keep_mask[drop_idx] = False
    res = select_threshold(s[keep_mask], y_arr[keep_mask])
    res["dropped_neg_score"] = float(s[drop_idx])
    res["dropped_neg_local_idx"] = drop_idx
    return res


def tune_and_train_model(
    name: str,
    model_type: str,
    supplement: bool,
    feature_mode: str,
    train_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    thresh_df: pd.DataFrame,
    alpaca_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Run inner 5-fold StratifiedGroupKFold CV, retrain on full Train(60%), fit calibrators and freeze tau."""
    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(inner_cv.split(train_df, train_df["label"], train_df["dup_group"]))

    grid = get_param_grid(model_type)
    cv_records = []
    best_score = -1.0
    best_params = None

    for params in grid:
        fold_aps = []
        for tr_idx, va_idx in splits:
            fold_tr = train_df.iloc[tr_idx]
            fold_va = train_df.iloc[va_idx]
            if supplement:
                tr_texts = pd.concat([fold_tr["text"], alpaca_df["text"]], ignore_index=True)
                tr_y = np.concatenate([fold_tr["label"].to_numpy(dtype=int), np.zeros(len(alpaca_df), dtype=int)])
            else:
                tr_texts = fold_tr["text"]
                tr_y = fold_tr["label"].to_numpy(dtype=int)

            pipe = FeaturePipeline(feature_mode=feature_mode)
            X_tr = pipe.fit_transform(tr_texts)
            X_va = pipe.transform(fold_va["text"])

            est = build_estimator(model_type, params)
            est.fit(X_tr, tr_y)
            va_scores, _ = raw_scores_and_z(est, model_type, X_va)
            fold_aps.append(ap_pi_05(fold_va["label"].to_numpy(dtype=int), va_scores))

        mean_ap = float(np.mean(fold_aps))
        std_ap = float(np.std(fold_aps, ddof=1))
        cv_records.append({"params": params, "mean_ap_pi05": mean_ap, "std_ap_pi05": std_ap, "fold_aps": fold_aps})
        if mean_ap > best_score + 1e-12:
            best_score = mean_ap
            best_params = params

    # Retrain on full Train(60%) (+ Alpaca 1,000 if supplement)
    if supplement:
        full_tr_texts = pd.concat([train_df["text"], alpaca_df["text"]], ignore_index=True)
        full_tr_y = np.concatenate([train_df["label"].to_numpy(dtype=int), np.zeros(len(alpaca_df), dtype=int)])
    else:
        full_tr_texts = train_df["text"]
        full_tr_y = train_df["label"].to_numpy(dtype=int)

    final_pipe = FeaturePipeline(feature_mode=feature_mode)
    X_full_tr = final_pipe.fit_transform(full_tr_texts)
    final_model = build_estimator(model_type, best_params)
    final_model.fit(X_full_tr, full_tr_y)

    # Fit calibrators on Calib-Val
    X_calib = final_pipe.transform(calib_df["text"])
    y_calib = calib_df["label"].to_numpy(dtype=int)
    _, z_calib = raw_scores_and_z(final_model, model_type, X_calib)
    platt_params = fit_platt_calibrator(z_calib, y_calib)
    temp_params = fit_temperature_calibrator(z_calib, y_calib)
    iso_cal = fit_isotonic_calibrator(z_calib, y_calib)

    # Freeze threshold on Threshold-Val (uncalibrated raw score)
    X_thresh = final_pipe.transform(thresh_df["text"])
    y_thresh = thresh_df["label"].to_numpy(dtype=int)
    s_thresh, _ = raw_scores_and_z(final_model, model_type, X_thresh)
    tau_info = select_threshold(s_thresh, y_thresh)
    tau_lono_info = select_threshold_leave_one_neg_out(s_thresh, y_thresh)

    # Save artifact bundle
    artifact = {
        "name": name,
        "model_type": model_type,
        "supplement": supplement,
        "feature_mode": feature_mode,
        "best_params": best_params,
        "pipeline": final_pipe,
        "model": final_model,
        "platt": platt_params,
        "temperature": temp_params,
        "isotonic": iso_cal,
        "tau": tau_info,
        "tau_minus_1": tau_lono_info,
    }
    joblib.dump(artifact, MODEL_DIR / f"{name}.joblib")

    tau_str = "+inf" if tau_info["is_inf"] else f"{tau_info['tau']:.6f}"
    tau1_str = "+inf" if tau_lono_info["is_inf"] else f"{tau_lono_info['tau']:.6f}"
    print(
        f"[TRAIN] {name:24s} | best_cv_ap={best_score:.4f} | params={best_params} | "
        f"tau={tau_str} (TPR={tau_info['val_tpr']:.3f}, FPR={tau_info['val_fpr']:.3f}) | "
        f"tau_-1={tau1_str} | platt_smooth={platt_params['used_platt_smoothing']}"
    )

    return {
        "name": name,
        "model_type": model_type,
        "supplement": supplement,
        "feature_mode": feature_mode,
        "best_params": best_params,
        "best_cv_ap_pi05": best_score,
        "cv_records": cv_records,
        "vocab_size": int(len(final_pipe.tfidf.vocabulary_)),
        "platt": platt_params,
        "temperature": temp_params,
        "tau": tau_info,
        "tau_minus_1": tau_lono_info,
    }


def main() -> None:
    ds_train = pd.read_parquet(PROC_DIR / "deepset_train.parquet")
    alpaca_1000 = pd.read_parquet(PROC_DIR / "alpaca_1000.parquet")

    # 60/20/20 StratifiedGroupKFold split (§5)
    outer_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_ids = np.full(len(ds_train), -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(outer_sgkf.split(ds_train, ds_train["label"], ds_train["dup_group"])):
        fold_ids[val_idx] = fold_idx

    ds_train = ds_train.copy()
    ds_train["outer_fold"] = fold_ids
    ds_train["split_role"] = np.where(
        ds_train["outer_fold"].isin([0, 1, 2]),
        "train_60",
        np.where(ds_train["outer_fold"] == 3, "calib_val_20", "threshold_val_20"),
    )
    ds_train.to_parquet(PROC_DIR / "deepset_train_splits.parquet", index=False)

    train_df = ds_train[ds_train["split_role"] == "train_60"].reset_index(drop=True)
    calib_df = ds_train[ds_train["split_role"] == "calib_val_20"].reset_index(drop=True)
    thresh_df = ds_train[ds_train["split_role"] == "threshold_val_20"].reset_index(drop=True)

    split_summary = {}
    for role, sub in [("train_60", train_df), ("calib_val_20", calib_df), ("threshold_val_20", thresh_df)]:
        split_summary[role] = {
            "total": int(len(sub)),
            "benign_0": int((sub["label"] == 0).sum()),
            "attack_1": int((sub["label"] == 1).sum()),
            "attack_rate": float(sub["label"].mean()),
            "n_groups": int(sub["dup_group"].nunique()),
        }
    print("[SPLIT]", json.dumps(split_summary, indent=2))

    # Train 4 models x (pre, post) + 3 LR_post ablation models
    specs = [
        ("LR_pre", "LR", False, "full"),
        ("LR_post", "LR", True, "full"),
        ("LinearSVC_pre", "LinearSVC", False, "full"),
        ("LinearSVC_post", "LinearSVC", True, "full"),
        ("RF_pre", "RF", False, "full"),
        ("RF_post", "RF", True, "full"),
        ("XGB_pre", "XGB", False, "full"),
        ("XGB_post", "XGB", True, "full"),
        # Exploratory ablations for LR_post (§5)
        ("LR_post_no_trigger", "LR", True, "no_trigger"),
        ("LR_post_no_length_char", "LR", True, "no_length_char"),
        ("LR_post_tfidf_only", "LR", True, "tfidf_only"),
    ]

    all_results: Dict[str, Any] = {
        "split_summary": split_summary,
        "models": {},
    }
    frozen_thresholds: Dict[str, Any] = {
        "split_summary": split_summary,
        "thresholds": {},
        "calibrators": {},
    }

    for name, mtype, supp, fmode in specs:
        res = tune_and_train_model(
            name=name,
            model_type=mtype,
            supplement=supp,
            feature_mode=fmode,
            train_df=train_df,
            calib_df=calib_df,
            thresh_df=thresh_df,
            alpaca_df=alpaca_1000,
        )
        all_results["models"][name] = res
        frozen_thresholds["thresholds"][name] = {
            "model_type": mtype,
            "supplement": supp,
            "feature_mode": fmode,
            "best_params": res["best_params"],
            "tau": res["tau"],
            "tau_minus_1": res["tau_minus_1"],
        }
        frozen_thresholds["calibrators"][name] = {
            "platt": res["platt"],
            "temperature": res["temperature"],
        }

    (OUT_DIR / "frozen_thresholds.json").write_text(
        json.dumps(frozen_thresholds, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUT_DIR / "phase2_training_summary.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write concise human-readable markdown table
    md = [
        "# Phase 2 모델 학습, 보정 및 임계값 고정 결과",
        "",
        "## 1. 60/20/20 분할 현황 (`deepset` Train 273건, `StratifiedGroupKFold`)",
        "",
        "| 분할 | 정상(0) | 공격(1) | 합계 | 공격 비율 | 고유 군집 수 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for role, s in split_summary.items():
        md.append(
            f"| `{role}` | {s['benign_0']} | {s['attack_1']} | {s['total']} | {s['attack_rate']*100:.1f}% | {s['n_groups']} |"
        )

    md.extend(
        [
            "",
            "## 2. 모델별 최적 설정, 보정기 파라미터 및 고정 임계값 (`Threshold-Val`)",
            "",
            "| 모델 | CV AP<sub>π=0.5</sub> | 최적 파라미터 | 어휘 수 | τ (FPR≤1%) | Val TPR | Val FPR | τ<sub>-1</sub> | Platt (a, b, smooth) | Temp T |",
            "|---|---:|---|---:|---:|---:|---:|---:|---|---:|",
        ]
    )
    for name, res in all_results["models"].items():
        t_str = "+∞" if res["tau"]["is_inf"] else f"{res['tau']['tau']:.5f}"
        t1_str = "+∞" if res["tau_minus_1"]["is_inf"] else f"{res['tau_minus_1']['tau']:.5f}"
        p = res["platt"]
        p_str = f"a={p['a']:.3f}, b={p['b']:.3f}" + (" (smooth)" if p["used_platt_smoothing"] else "")
        md.append(
            f"| `{name}` | {res['best_cv_ap_pi05']:.4f} | `{res['best_params']}` | {res['vocab_size']:,} | "
            f"{t_str} | {res['tau']['val_tpr']:.3f} | {res['tau']['val_fpr']:.3f} | {t1_str} | {p_str} | {res['temperature']['T']:.3f} |"
        )
    (OUT_DIR / "phase2_training_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] Saved frozen thresholds to {OUT_DIR / 'frozen_thresholds.json'} and training summary.")


if __name__ == "__main__":
    main()
