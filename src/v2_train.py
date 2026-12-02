"""V2 (DEV-002) Step 3: Train 4 ML classifiers x 2 modes (primary: tfidf-only, comparison: full) with StratifiedGroupKFold and frozen tau_en/tau_ko."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from phase2_train import (
    ap_pi_05,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
    fit_temperature_calibrator,
    raw_scores_and_z,
    select_threshold,
)
from v2_utils import SEED, extract_bilingual_meta_features

ROOT = Path(__file__).resolve().parent.parent
PROC_V2 = ROOT / "data" / "processed_v2"
OUT_V2 = ROOT / "outputs" / "v2"
MODEL_V2 = OUT_V2 / "models"
MODEL_V2.mkdir(parents=True, exist_ok=True)


class BilingualFeaturePipeline:
    """Word(1,2) + Char_wb(2,5) TF-IDF (+ optional 6 bilingual meta features), fit strictly inside training fold."""

    def __init__(self, use_meta: bool = False):
        self.use_meta = use_meta
        self.word_tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=8000,
            sublinear_tf=True,
        )
        self.char_tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=3,
            max_features=12000,
            sublinear_tf=True,
        )
        self.scaler = StandardScaler() if use_meta else None
        self.meta_cols = [
            "char_len",
            "word_len",
            "avg_word_len",
            "special_char_ratio",
            "upper_ratio",
            "trigger_word_count",
        ]

    def fit_transform(self, texts: pd.Series) -> csr_matrix:
        s = texts.astype(str)
        X_w = self.word_tfidf.fit_transform(s)
        X_c = self.char_tfidf.fit_transform(s)
        parts = [X_w, X_c]
        if self.use_meta:
            m = extract_bilingual_meta_features(s)[self.meta_cols].to_numpy(dtype=np.float32)
            parts.append(csr_matrix(self.scaler.fit_transform(m)))
        return hstack(parts, format="csr").astype(np.float32)

    def transform(self, texts: pd.Series) -> csr_matrix:
        s = texts.astype(str)
        X_w = self.word_tfidf.transform(s)
        X_c = self.char_tfidf.transform(s)
        parts = [X_w, X_c]
        if self.use_meta:
            m = extract_bilingual_meta_features(s)[self.meta_cols].to_numpy(dtype=np.float32)
            parts.append(csr_matrix(self.scaler.transform(m)))
        return hstack(parts, format="csr").astype(np.float32)

    def feature_names(self) -> List[str]:
        names = [f"w:{t}" for t in self.word_tfidf.get_feature_names_out()]
        names += [f"c:{t}" for t in self.char_tfidf.get_feature_names_out()]
        if self.use_meta:
            names += [f"meta:{c}" for c in self.meta_cols]
        return names


def check_xgb_cuda_sparse() -> str:
    try:
        X = csr_matrix(np.random.randn(64, 16).astype(np.float32))
        y = np.random.randint(0, 2, 64)
        clf = XGBClassifier(n_estimators=5, tree_method="hist", device="cuda", eval_metric="logloss")
        clf.fit(X, y)
        return "cuda"
    except Exception as e:
        print(f"[WARN] XGBoost CUDA sparse fallback to cpu: {e}")
        return "cpu"


def get_v2_grid(model_type: str) -> List[Dict[str, Any]]:
    if model_type == "LR":
        return [{"C": c} for c in [0.01, 0.1, 1.0, 10.0, 100.0]]
    if model_type == "LinearSVC":
        return [{"C": c} for c in [0.01, 0.1, 1.0, 10.0]]
    if model_type == "RF":
        grid = []
        for msl in [3, 1]:
            for md in [20, None]:
                for ne in [200, 400]:
                    grid.append({"n_estimators": ne, "max_depth": md, "min_samples_leaf": msl})
        return grid
    if model_type == "XGB":
        grid = []
        for md in [3, 6]:
            for ne in [200, 500]:
                for lr in [0.05, 0.1]:
                    grid.append({"max_depth": md, "n_estimators": ne, "learning_rate": lr})
        return grid
    raise ValueError(model_type)


def build_v2_estimator(model_type: str, params: Dict[str, Any], xgb_device: str) -> Any:
    if model_type == "LR":
        return LogisticRegression(C=params["C"], class_weight=None, max_iter=1000, random_state=SEED)
    if model_type == "LinearSVC":
        return LinearSVC(C=params["C"], class_weight=None, dual="auto", max_iter=5000, random_state=SEED)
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
            tree_method="hist",
            device=xgb_device,
            random_state=SEED,
            eval_metric="logloss",
            n_jobs=-1,
        )
    raise ValueError(model_type)


def main() -> None:
    t0 = time.time()
    xgb_device = check_xgb_cuda_sparse()
    print(f"[V2-TRAIN] XGBoost device={xgb_device}", flush=True)

    pool = pd.read_parquet(PROC_V2 / "v2_train_pool_splits.parquet")
    train_df = pool[pool["split_role"] == "train_60"].reset_index(drop=True)
    calib_df = pool[pool["split_role"] == "calib_val_20"].reset_index(drop=True)
    thresh_df = pool[pool["split_role"] == "threshold_val_20"].reset_index(drop=True)

    # Inner 5-fold StratifiedGroupKFold grouped by near-dup cluster (Requirement #1)
    strat_key = train_df["lang"].astype(str) + "__y" + train_df["label"].astype(str)
    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(inner_cv.split(train_df, strat_key, train_df["dup_group"]))

    y_train_all = train_df["label"].to_numpy(dtype=int)
    y_calib = calib_df["label"].to_numpy(dtype=int)
    y_thresh = thresh_df["label"].to_numpy(dtype=int)
    en_thresh_mask = (thresh_df["lang"] == "en").to_numpy()
    ko_thresh_mask = (thresh_df["lang"] == "ko").to_numpy()

    all_results: Dict[str, Any] = {
        "primary_model": "V2_LR_tfidf",
        "primary_thresholds": "tau_en / tau_ko (language-specific FPR <= 1.0% on Threshold-Val)",
        "xgb_device": xgb_device,
        "models": {},
    }
    frozen_thresholds: Dict[str, Any] = {
        "primary_model": "V2_LR_tfidf",
        "thresholds": {},
        "calibrators": {},
    }

    # Primary mode: tfidf-only FIRST; Comparison mode: full (with bilingual trigger+meta features)
    import xgboost as xgb

    for mode_name, use_meta in [("tfidf", False), ("full", True)]:
        needed = [m for m in ["LR", "LinearSVC", "RF", "XGB"] if not (MODEL_V2 / f"V2_{m}_{mode_name}.joblib").exists()]
        if not needed:
            for mtype in ["LR", "LinearSVC", "RF", "XGB"]:
                name = f"V2_{mtype}_{mode_name}"
                artifact = joblib.load(MODEL_V2 / f"{name}.joblib")
                all_results["models"][name] = {
                    "is_primary": name == "V2_LR_tfidf",
                    "model_type": mtype,
                    "feature_mode": mode_name,
                    "best_params": artifact["best_params"],
                    "best_cv_ap_pi05": float(artifact.get("best_cv_ap_pi05", float("nan"))),
                    "n_features": int(len(artifact["pipeline"].feature_names())),
                    "train_seconds": 0.0,
                    "resumed_from_checkpoint": True,
                    "platt": artifact["platt"],
                    "temperature": artifact["temperature"],
                    "tau_en": artifact["tau_en"],
                    "tau_ko": artifact["tau_ko"],
                    "tau_all": artifact["tau_all"],
                    "cv_records": artifact.get("cv_records", []),
                }
                frozen_thresholds["thresholds"][name] = {
                    "tau_en": artifact["tau_en"],
                    "tau_ko": artifact["tau_ko"],
                    "tau_all": artifact["tau_all"],
                }
                frozen_thresholds["calibrators"][name] = {"platt": artifact["platt"], "temperature": artifact["temperature"]}
                print(f"[RESUME-FAST] {name:18s} loaded (0s, skipped feature rebuild)", flush=True)
            continue

        print(f"\n[FEATURE-CACHE] Precomputing leak-free 5-fold SGKF matrices for mode={mode_name} (needed={needed}) ...", flush=True)
        t_fe = time.time()
        fold_mats: List[Tuple[csr_matrix, np.ndarray, csr_matrix, np.ndarray]] = []
        for tr_idx, va_idx in splits:
            p_fold = BilingualFeaturePipeline(use_meta=use_meta)
            X_tr_f = p_fold.fit_transform(train_df["text"].iloc[tr_idx])
            X_va_f = p_fold.transform(train_df["text"].iloc[va_idx])
            fold_mats.append((X_tr_f, y_train_all[tr_idx], X_va_f, y_train_all[va_idx]))

        final_pipe = BilingualFeaturePipeline(use_meta=use_meta)
        X_full_tr = final_pipe.fit_transform(train_df["text"])
        X_calib = final_pipe.transform(calib_df["text"])
        X_thresh = final_pipe.transform(thresh_df["text"])
        print(f"  -> Done in {time.time() - t_fe:.1f}s (X_full_tr shape={X_full_tr.shape})", flush=True)

        # Prebuild DMatrix folds once for fast GPU XGBoost CV (avoids repeated CPU->GPU sparse copies)
        xgb_fold_dmats = None
        if "XGB" in needed:
            xgb_fold_dmats = [
                (xgb.DMatrix(X_tr_f, label=y_tr_f), xgb.DMatrix(X_va_f), y_va_f)
                for X_tr_f, y_tr_f, X_va_f, y_va_f in fold_mats
            ]

        for mtype in ["LR", "LinearSVC", "RF", "XGB"]:
            name = f"V2_{mtype}_{mode_name}"
            ckpt_path = MODEL_V2 / f"{name}.joblib"
            tm = time.time()

            if ckpt_path.exists():
                artifact = joblib.load(ckpt_path)
                best_params = artifact["best_params"]
                platt_p = artifact["platt"]
                temp_p = artifact["temperature"]
                tau_en = artifact["tau_en"]
                tau_ko = artifact["tau_ko"]
                tau_all = artifact["tau_all"]
                best_score = float(artifact.get("best_cv_ap_pi05", float("nan")))
                cv_records = artifact.get("cv_records", [])
                all_results["models"][name] = {
                    "is_primary": name == "V2_LR_tfidf",
                    "model_type": mtype,
                    "feature_mode": mode_name,
                    "best_params": best_params,
                    "best_cv_ap_pi05": best_score,
                    "n_features": int(X_full_tr.shape[1]),
                    "train_seconds": 0.0,
                    "resumed_from_checkpoint": True,
                    "platt": platt_p,
                    "temperature": temp_p,
                    "tau_en": tau_en,
                    "tau_ko": tau_ko,
                    "tau_all": tau_all,
                    "cv_records": cv_records,
                }
                frozen_thresholds["thresholds"][name] = {"tau_en": tau_en, "tau_ko": tau_ko, "tau_all": tau_all}
                frozen_thresholds["calibrators"][name] = {"platt": platt_p, "temperature": temp_p}
                print(f"[RESUME] {name:18s} loaded from checkpoint ({ckpt_path.name})", flush=True)
                continue

            grid = get_v2_grid(mtype)
            best_score = -1.0
            best_params = None
            cv_records = []

            for params in grid:
                fold_aps = []
                if mtype == "XGB" and xgb_fold_dmats is not None:
                    xgb_p = {
                        "objective": "binary:logistic",
                        "eval_metric": "logloss",
                        "tree_method": "hist",
                        "device": xgb_device,
                        "max_depth": params["max_depth"],
                        "eta": params["learning_rate"],
                        "seed": SEED,
                    }
                    for dtr, dva, y_va_f in xgb_fold_dmats:
                        bst = xgb.train(xgb_p, dtr, num_boost_round=params["n_estimators"])
                        va_s = bst.predict(dva)
                        fold_aps.append(ap_pi_05(y_va_f, va_s))
                else:
                    for X_tr_f, y_tr_f, X_va_f, y_va_f in fold_mats:
                        est = build_v2_estimator(mtype, params, xgb_device)
                        est.fit(X_tr_f, y_tr_f)
                        va_s, _ = raw_scores_and_z(est, mtype, X_va_f)
                        fold_aps.append(ap_pi_05(y_va_f, va_s))
                mean_ap = float(np.mean(fold_aps))
                cv_records.append({"params": params, "mean_ap_pi05": mean_ap, "std_ap_pi05": float(np.std(fold_aps, ddof=1))})
                if mean_ap > best_score + 1e-12:
                    best_score = mean_ap
                    best_params = params

            final_model = build_v2_estimator(mtype, best_params, xgb_device)
            final_model.fit(X_full_tr, y_train_all)

            # Fit calibrators on Calib-Val (overall + language-specific reference)
            _, z_calib = raw_scores_and_z(final_model, mtype, X_calib)
            platt_p = fit_platt_calibrator(z_calib, y_calib)
            temp_p = fit_temperature_calibrator(z_calib, y_calib)
            iso_cal = fit_isotonic_calibrator(z_calib, y_calib)

            # Freeze primary language-specific thresholds tau_en & tau_ko on Threshold-Val (FPR <= 1.0%)
            s_thresh, _ = raw_scores_and_z(final_model, mtype, X_thresh)
            tau_en = select_threshold(s_thresh[en_thresh_mask], y_thresh[en_thresh_mask])
            tau_ko = select_threshold(s_thresh[ko_thresh_mask], y_thresh[ko_thresh_mask])
            tau_all = select_threshold(s_thresh, y_thresh)

            artifact = {
                "name": name,
                "model_type": mtype,
                "feature_mode": mode_name,
                "best_params": best_params,
                "best_cv_ap_pi05": best_score,
                "cv_records": cv_records,
                "pipeline": final_pipe,
                "model": final_model,
                "platt": platt_p,
                "temperature": temp_p,
                "isotonic": iso_cal,
                "tau_en": tau_en,
                "tau_ko": tau_ko,
                "tau_all": tau_all,
            }
            joblib.dump(artifact, ckpt_path)

            all_results["models"][name] = {
                "is_primary": name == "V2_LR_tfidf",
                "model_type": mtype,
                "feature_mode": mode_name,
                "best_params": best_params,
                "best_cv_ap_pi05": best_score,
                "n_features": int(X_full_tr.shape[1]),
                "train_seconds": round(time.time() - tm, 1),
                "platt": platt_p,
                "temperature": temp_p,
                "tau_en": tau_en,
                "tau_ko": tau_ko,
                "tau_all": tau_all,
                "cv_records": cv_records,
            }
            frozen_thresholds["thresholds"][name] = {"tau_en": tau_en, "tau_ko": tau_ko, "tau_all": tau_all}
            frozen_thresholds["calibrators"][name] = {"platt": platt_p, "temperature": temp_p}

            ten_s = "+inf" if tau_en["is_inf"] else f"{tau_en['tau']:.5f}"
            tko_s = "+inf" if tau_ko["is_inf"] else f"{tau_ko['tau']:.5f}"
            print(
                f"[TRAIN] {name:18s} | CV AP={best_score:.4f} | params={best_params} | "
                f"tau_en={ten_s} (TPR={tau_en['val_tpr']:.3f}, FPR={tau_en['val_fpr']:.4f}) | "
                f"tau_ko={tko_s} (TPR={tau_ko['val_tpr']:.3f}, FPR={tau_ko['val_fpr']:.4f}) | {time.time()-tm:.1f}s",
                flush=True,
            )

    (OUT_V2 / "v2_frozen_thresholds.json").write_text(
        json.dumps(frozen_thresholds, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUT_V2 / "v2_training_summary.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md = [
        "# V2 (DEV-002) 한·영 다출처 모델 학습, 보정 및 `tau_en`/`tau_ko` 고정 결과",
        "",
        f"- **기준 모델:** `V2_LR_tfidf` (Word+Char_wb TF-IDF 단독, 언어별 임계값 `tau_en` / `tau_ko` 적용)",
        f"- **비교 모델:** `*_full` (한·영 트리거·길이 메타 피처 6종 포함) 및 `LinearSVC`·`RF`·`XGB`",
        f"- **분할 및 CV:** 코사인 ≥ 0.90 근사 중복 군집(`dup_group`) 기반 `StratifiedGroupKFold` 60/20/20 + 내부 5-fold CV",
        f"- 총 소요 시간: **{time.time() - t0:.1f}초** (XGBoost device: `{xgb_device}`)",
        "",
        "| 모델 | 역할 | 피처 수 | CV AP<sub>π=0.5</sub> | 최적 파라미터 | `tau_en` (Val TPR/FPR) | `tau_ko` (Val TPR/FPR) | Platt (a, b) | Temp T |",
        "|---|---|---:|---:|---|---|---|---|---:|",
    ]
    for name, r in all_results["models"].items():
        role = "**기준**" if r["is_primary"] else "비교"
        ten = "+∞" if r["tau_en"]["is_inf"] else f"{r['tau_en']['tau']:.4f}"
        tko = "+∞" if r["tau_ko"]["is_inf"] else f"{r['tau_ko']['tau']:.4f}"
        p = r["platt"]
        md.append(
            f"| `{name}` | {role} | {r['n_features']:,} | {r['best_cv_ap_pi05']:.4f} | `{r['best_params']}` | "
            f"{ten} ({r['tau_en']['val_tpr']:.3f}/{r['tau_en']['val_fpr']:.4f}) | "
            f"{tko} ({r['tau_ko']['val_tpr']:.3f}/{r['tau_ko']['val_fpr']:.4f}) | "
            f"a={p['a']:.3f}, b={p['b']:.3f} | {r['temperature']['T']:.3f} |"
        )
    (OUT_V2 / "v2_training_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[DONE] V2 training finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
