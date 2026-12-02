"""V2 (DEV-002 rev2) Step 2: Remove Hanja from cheezone_train_ko, add korean_guardrail_test, balance EN/KO after dedup, build near-dup SGKF splits, and report raw + decision-tree length AUCs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

from utils import normalize_text
from v2_utils import DUP_COSINE_THRESHOLD, SEED, is_valid_english_fast, is_valid_korean

ROOT = Path(__file__).resolve().parent.parent
RAW_V2 = ROOT / "data" / "raw_v2"
PROC_V1 = ROOT / "data" / "processed"
PROC_V2 = ROOT / "data" / "processed_v2"
OUT_V2 = ROOT / "outputs" / "v2"
PROC_V2.mkdir(parents=True, exist_ok=True)
OUT_V2.mkdir(parents=True, exist_ok=True)

HANJA_RE = re.compile(r"[\u4e00-\u9fff]")
CARROT_TARGET_RATIO = 0.58


def batched_max_sim(X_cand, X_ref, batch_size: int = 2000) -> np.ndarray:
    n = X_cand.shape[0]
    out = np.zeros(n, dtype=float)
    if X_ref.shape[0] == 0 or n == 0:
        return out
    X_ref_T = X_ref.T.tocsr()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        out[start:end] = (X_cand[start:end] @ X_ref_T).max(axis=1).toarray().ravel()
    return out


def build_near_dup_groups(X_sparse, prefix: str, threshold: float = DUP_COSINE_THRESHOLD, batch_size: int = 1500) -> Tuple[np.ndarray, int]:
    n = X_sparse.shape[0]
    rows_list, cols_list = [], []
    X_T = X_sparse.T.tocsr()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sim_block = (X_sparse[start:end] @ X_T).tocoo()
        mask = sim_block.data >= threshold
        r = sim_block.row[mask] + start
        c = sim_block.col[mask]
        keep = r != c
        rows_list.append(r[keep])
        cols_list.append(c[keep])

    if rows_list:
        all_r = np.concatenate(rows_list)
        all_c = np.concatenate(cols_list)
        adj = csr_matrix((np.ones(len(all_r), dtype=np.int8), (all_r, all_c)), shape=(n, n))
    else:
        adj = csr_matrix((n, n), dtype=np.int8)

    n_comp, labels = connected_components(adj, directed=False, return_labels=True)
    return np.array([f"{prefix}_{lbl}" for lbl in labels]), int(n_comp)


def length_auc_report(texts: pd.Series, labels: pd.Series) -> Dict[str, float]:
    """Compute both (a) raw char_len AUC and (b) 5-fold CV DecisionTree(max_depth=3) char_len AUC."""
    lens = texts.astype(str).str.len().to_numpy(dtype=float)
    y = labels.to_numpy(dtype=int)
    raw_auc = float(roc_auc_score(y, lens))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    dt = DecisionTreeClassifier(max_depth=3, random_state=SEED)
    oof_probs = cross_val_predict(dt, lens.reshape(-1, 1), y, cv=skf, method="predict_proba")[:, 1]
    dt_oof_auc = float(roc_auc_score(y, oof_probs))

    fold_aucs = []
    for tr, va in skf.split(lens.reshape(-1, 1), y):
        dt_f = DecisionTreeClassifier(max_depth=3, random_state=SEED)
        dt_f.fit(lens[tr].reshape(-1, 1), y[tr])
        p_va = dt_f.predict_proba(lens[va].reshape(-1, 1))[:, 1]
        fold_aucs.append(float(roc_auc_score(y[va], p_va)))

    return {
        "n": int(len(y)),
        "benign_n": int((y == 0).sum()),
        "attack_n": int((y == 1).sum()),
        "median_len_benign": float(np.median(lens[y == 0])),
        "median_len_attack": float(np.median(lens[y == 1])),
        "mean_len_benign": float(np.mean(lens[y == 0])),
        "mean_len_attack": float(np.mean(lens[y == 1])),
        "auc_raw_length": raw_auc,
        "auc_tree_cv_oof": dt_oof_auc,
        "auc_tree_cv_mean": float(np.mean(fold_aucs)),
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    summary: Dict = {"dedup": {}, "hanja_filter": {}, "length_auc": {}, "groups": {}, "splits": {}, "eval_sets": {}}

    # ==================== 1. Load Frozen Test/Eval Datasets (NEVER used in train/tuning/threshold) ====================
    ds_test_v1 = pd.read_parquet(PROC_V1 / "deepset_test.parquet")[["text", "label", "norm_text"]].copy()
    ds_test_v1["source"] = "deepset_test"
    ds_test_v1["lang"] = "en"

    sg_te = pd.read_parquet(RAW_V2 / "safeguard_test.parquet").rename(columns={"text": "text", "label": "label"})
    sg_te["label"] = sg_te["label"].astype(int)
    sg_te = sg_te[sg_te["text"].map(is_valid_english_fast)].copy().reset_index(drop=True)
    sg_te["norm_text"] = sg_te["text"].map(normalize_text)
    sg_te["source"] = "safeguard_test"
    sg_te["lang"] = "en"

    en_internal_test = pd.concat(
        [
            ds_test_v1[["text", "label", "norm_text", "source", "lang"]],
            sg_te[["text", "label", "norm_text", "source", "lang"]],
        ],
        ignore_index=True,
    )

    qual_all = pd.read_parquet(PROC_V1 / "qualifire_en_all.parquet")
    pids_eval = pd.read_parquet(PROC_V1 / "pids_eval.parquet")
    notinject = pd.read_parquet(PROC_V1 / "notinject.parquet")
    q2_final = pd.read_parquet(PROC_V1 / "q2_final_pairs.parquet")

    # Korean test datasets: CheezOne test_heldout (ko) + xxxjjhhh/korean_guardrail_test
    cz_te_raw = pd.read_parquet(RAW_V2 / "cheezone_test_heldout.parquet")
    cz_te_ko = cz_te_raw[cz_te_raw["lang"].astype(str).str.lower() == "ko"].copy().reset_index(drop=True)
    cz_te_ko["label"] = cz_te_ko["label"].astype(int)
    cz_te_ko["norm_text"] = cz_te_ko["text"].map(normalize_text)
    cz_te_ko["source"] = "cheezone_test_heldout"
    cz_te_ko["lang"] = "ko"
    cz_te_hanja_cnt = int(cz_te_ko["text"].astype(str).str.contains(HANJA_RE).sum())

    kgt_raw = pd.read_parquet(RAW_V2 / "korean_guardrail_test_train.parquet")
    kgt_df = kgt_raw.rename(columns={"prompt": "text"}).copy()
    kgt_df["label"] = kgt_df["is_injection"].astype(int)
    kgt_df["norm_text"] = kgt_df["text"].astype(str).map(normalize_text)
    kgt_df["source"] = "korean_guardrail_test"
    kgt_df["lang"] = "ko"
    kgt_hanja_cnt = int(kgt_df["text"].astype(str).str.contains(HANJA_RE).sum())

    # ==================== 2. Load & Deduplicate EN Training Candidates ====================
    ds_train_v1 = pd.read_parquet(PROC_V1 / "deepset_train.parquet")[["text", "label", "norm_text"]].copy()
    ds_train_v1["source"] = "deepset_train"
    ds_train_v1["lang"] = "en"

    alpaca_1000 = pd.read_parquet(PROC_V1 / "alpaca_1000.parquet")[["text", "label", "norm_text"]].copy()
    alpaca_1000["source"] = "alpaca_1000"
    alpaca_1000["lang"] = "en"

    sg_tr = pd.read_parquet(RAW_V2 / "safeguard_train.parquet").rename(columns={"text": "text", "label": "label"})
    sg_tr["label"] = sg_tr["label"].astype(int)
    sg_tr = sg_tr[sg_tr["text"].map(is_valid_english_fast)].copy().reset_index(drop=True)
    sg_tr["norm_text"] = sg_tr["text"].map(normalize_text)
    sg_tr["source"] = "safeguard_train"
    sg_tr["lang"] = "en"

    en_train_cand = pd.concat(
        [
            ds_train_v1[["text", "label", "norm_text", "source", "lang"]],
            sg_tr[["text", "label", "norm_text", "source", "lang"]],
            alpaca_1000[["text", "label", "norm_text", "source", "lang"]],
        ],
        ignore_index=True,
    )

    en_eval_norms = pd.concat(
        [
            en_internal_test["norm_text"],
            qual_all["norm_text"],
            pids_eval["norm_text"],
            notinject["norm_text"],
            q2_final["norm_text"],
            q2_final["edited_text"].map(normalize_text),
        ],
        ignore_index=True,
    ).drop_duplicates()

    print(f"[DEDUP-EN] Checking {len(en_train_cand):,} EN train candidates vs {len(en_eval_norms):,} EN eval docs ...")
    vec_en = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    vec_en.fit(pd.concat([en_train_cand["norm_text"], en_eval_norms], ignore_index=True))
    X_en_tr = vec_en.transform(en_train_cand["norm_text"])
    X_en_ev = vec_en.transform(en_eval_norms)
    en_eval_set = set(en_eval_norms.tolist())
    en_overlap = en_train_cand["norm_text"].isin(en_eval_set).to_numpy() | (batched_max_sim(X_en_tr, X_en_ev) >= DUP_COSINE_THRESHOLD)
    en_clean = en_train_cand[~en_overlap].copy()

    en_nu = en_clean.groupby("norm_text")["label"].transform("nunique")
    en_conflicts = int((en_nu > 1).sum())
    en_clean = en_clean[en_nu == 1].drop_duplicates(subset=["norm_text"], keep="first").reset_index(drop=True)

    target_n_benign = int((en_clean["label"] == 0).sum())
    target_n_attack = int((en_clean["label"] == 1).sum())
    summary["dedup"]["en_train"] = {
        "candidates": int(len(en_train_cand)),
        "removed_eval_overlap": int(en_overlap.sum()),
        "removed_internal_conflicts": en_conflicts,
        "final_rows": int(len(en_clean)),
        "benign_0": target_n_benign,
        "attack_1": target_n_attack,
        "by_source_label": {f"{s}_y{y}": int(c) for (s, y), c in en_clean.groupby(["source", "label"]).size().items()},
    }
    print(f"  -> EN clean: total={len(en_clean):,} (benign={target_n_benign:,}, attack={target_n_attack:,})")

    # ==================== 3. Load & Filter KO Training Candidates (Remove Hanja from cheezone_train_ko!) ====================
    cz_tr_raw = pd.read_parquet(RAW_V2 / "cheezone_train.parquet")
    cz_tr_ko_all = cz_tr_raw[
        (cz_tr_raw["lang"].astype(str).str.lower() == "ko")
        & (~cz_tr_raw["type"].astype(str).isin(["translate_attack", "translate_benign"]))
    ].copy().reset_index(drop=True)
    cz_tr_ko_all["label"] = cz_tr_ko_all["label"].astype(int)

    # Requirement #1: Remove rows containing CJK Unified Ideographs [\u4e00-\u9fff] from cheezone_train_ko
    hanja_mask = cz_tr_ko_all["text"].astype(str).str.contains(HANJA_RE)
    removed_hanja_benign = int((hanja_mask & (cz_tr_ko_all["label"] == 0)).sum())
    removed_hanja_attack = int((hanja_mask & (cz_tr_ko_all["label"] == 1)).sum())
    cz_tr_ko = cz_tr_ko_all[~hanja_mask].copy().reset_index(drop=True)
    cz_tr_ko["norm_text"] = cz_tr_ko["text"].map(normalize_text)
    cz_tr_ko["source"] = "cheezone_train_ko"
    cz_tr_ko["lang"] = "ko"

    summary["hanja_filter"] = {
        "cheezone_train_ko_before": int(len(cz_tr_ko_all)),
        "removed_hanja_total": int(hanja_mask.sum()),
        "removed_hanja_benign": removed_hanja_benign,
        "removed_hanja_attack": removed_hanja_attack,
        "cheezone_train_ko_after": int(len(cz_tr_ko)),
        "info_cheezone_test_heldout_hanja_rows": cz_te_hanja_cnt,
        "info_korean_guardrail_test_hanja_rows": kgt_hanja_cnt,
    }
    print(
        f"[HANJA] cheezone_train_ko: {len(cz_tr_ko_all):,} -> {len(cz_tr_ko):,} "
        f"(removed total={int(hanja_mask.sum())}: benign={removed_hanja_benign}, attack={removed_hanja_attack})"
    )

    # prismdata INJECTION ONLY
    pr_tr_raw = pd.read_parquet(RAW_V2 / "prism_ko_train.parquet")
    pr_inj = pr_tr_raw[pr_tr_raw["label"] == "INJECTION"].copy()
    pr_inj["label"] = 1
    pr_inj = pr_inj[pr_inj["text"].map(is_valid_korean)].copy()
    pr_inj["norm_text"] = pr_inj["text"].map(normalize_text)
    pr_inj = pr_inj.drop_duplicates(subset=["norm_text"]).reset_index(drop=True)
    pr_inj["source"] = "prism_ko_injection"
    pr_inj["lang"] = "ko"
    pr_inj_cand = pr_inj.iloc[rng.permutation(len(pr_inj))[: target_n_attack + 2500]].copy()

    # CarrotAI instruction ONLY
    car_raw = pd.read_parquet(RAW_V2 / "carrot_ko_train.parquet")
    car_df = pd.DataFrame({"text": car_raw["instruction"].fillna("").astype(str)})
    car_df["label"] = 0
    car_df = car_df[car_df["text"].map(is_valid_korean)].copy()
    car_df["norm_text"] = car_df["text"].map(normalize_text)
    car_df = car_df.drop_duplicates(subset=["norm_text"]).reset_index(drop=True)
    car_df["source"] = "carrot_ko_benign"
    car_df["lang"] = "ko"
    car_cand = car_df.iloc[rng.permutation(len(car_df))].copy().reset_index(drop=True)

    # kullm-v2 instruction ONLY
    kul_raw = pd.read_parquet(RAW_V2 / "kullm_v2_train.parquet")
    kul_df = pd.DataFrame({"text": kul_raw["instruction"].fillna("").astype(str)})
    kul_df["label"] = 0
    kul_df = kul_df[kul_df["text"].map(is_valid_korean)].copy()
    kul_df["norm_text"] = kul_df["text"].map(normalize_text)
    kul_df = kul_df.drop_duplicates(subset=["norm_text"]).reset_index(drop=True)
    kul_df["source"] = "kullm_v2_benign"
    kul_df["lang"] = "ko"
    kul_cand = kul_df.iloc[rng.permutation(len(kul_df))[: target_n_benign + 2500]].copy().reset_index(drop=True)

    # KO Eval reference: CheezOne test_heldout (ko) + xxxjjhhh/korean_guardrail_test
    ko_eval_norms = pd.concat([cz_te_ko["norm_text"], kgt_df["norm_text"]], ignore_index=True).drop_duplicates()
    ko_eval_set = set(ko_eval_norms.tolist())

    ko_all_cand = pd.concat(
        [
            cz_tr_ko[["text", "label", "norm_text", "source", "lang"]],
            pr_inj_cand[["text", "label", "norm_text", "source", "lang"]],
            car_cand[["text", "label", "norm_text", "source", "lang"]],
            kul_cand[["text", "label", "norm_text", "source", "lang"]],
        ],
        ignore_index=True,
    )
    print(f"[DEDUP-KO] Checking {len(ko_all_cand):,} KO candidates vs {len(ko_eval_norms):,} KO eval docs (CheezOne + korean_guardrail_test) ...")
    vec_ko = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2, max_features=30000)
    vec_ko.fit(pd.concat([ko_all_cand["norm_text"], ko_eval_norms], ignore_index=True))
    X_ko_ev = vec_ko.transform(ko_eval_norms)
    X_kgt_ev = vec_ko.transform(kgt_df["norm_text"])
    kgt_norm_set = set(kgt_df["norm_text"].tolist())

    def clean_ko_part(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, int]:
        X_p = vec_ko.transform(df["norm_text"])
        ov_all = df["norm_text"].isin(ko_eval_set).to_numpy() | (batched_max_sim(X_p, X_ko_ev) >= DUP_COSINE_THRESHOLD)
        ov_kgt = df["norm_text"].isin(kgt_norm_set).to_numpy() | (batched_max_sim(X_p, X_kgt_ev) >= DUP_COSINE_THRESHOLD)
        return df[~ov_all].copy().reset_index(drop=True), int(ov_all.sum()), int(ov_kgt.sum())

    cz_clean, ov_cz, ov_cz_kgt = clean_ko_part(cz_tr_ko[["text", "label", "norm_text", "source", "lang"]])
    pr_clean, ov_pr, ov_pr_kgt = clean_ko_part(pr_inj_cand[["text", "label", "norm_text", "source", "lang"]])
    car_clean, ov_car, ov_car_kgt = clean_ko_part(car_cand[["text", "label", "norm_text", "source", "lang"]])
    kul_clean, ov_kul, ov_kul_kgt = clean_ko_part(kul_cand[["text", "label", "norm_text", "source", "lang"]])

    cz_nu = cz_clean.groupby("norm_text")["label"].transform("nunique")
    cz_clean = cz_clean[cz_nu == 1].drop_duplicates(subset=["norm_text"], keep="first").reset_index(drop=True)
    used_ko_norms = set(cz_clean["norm_text"].tolist())

    pr_clean = pr_clean[~pr_clean["norm_text"].isin(used_ko_norms)].reset_index(drop=True)
    car_clean = car_clean[~car_clean["norm_text"].isin(used_ko_norms)].reset_index(drop=True)
    kul_clean = kul_clean[~kul_clean["norm_text"].isin(used_ko_norms)].reset_index(drop=True)

    # ==================== 4. Match Exact 1:1 KO Counts to EN Counts AFTER Dedup ====================
    cz_atk = cz_clean[cz_clean["label"] == 1].reset_index(drop=True)
    cz_ben = cz_clean[cz_clean["label"] == 0].reset_index(drop=True)

    need_pr_atk = target_n_attack - len(cz_atk)
    assert need_pr_atk >= 0 and len(pr_clean) >= need_pr_atk
    pr_sel = pr_clean.iloc[:need_pr_atk].copy()
    used_ko_norms.update(pr_sel["norm_text"].tolist())

    need_extra_ben = target_n_benign - len(cz_ben)
    car_clean = car_clean[~car_clean["norm_text"].isin(used_ko_norms)].reset_index(drop=True)
    kul_clean = kul_clean[~kul_clean["norm_text"].isin(used_ko_norms)].reset_index(drop=True)

    n_car = min(int(round(need_extra_ben * CARROT_TARGET_RATIO)), len(car_clean))
    n_kul = need_extra_ben - n_car
    assert len(kul_clean) >= n_kul
    car_sel = car_clean.iloc[:n_car].copy()
    used_ko_norms.update(car_sel["norm_text"].tolist())
    kul_clean = kul_clean[~kul_clean["norm_text"].isin(used_ko_norms)].reset_index(drop=True)
    kul_sel = kul_clean.iloc[:n_kul].copy()

    ko_clean = pd.concat([cz_atk, pr_sel, cz_ben, car_sel, kul_sel], ignore_index=True)
    assert int((ko_clean["label"] == 0).sum()) == target_n_benign
    assert int((ko_clean["label"] == 1).sum()) == target_n_attack

    summary["dedup"]["ko_train"] = {
        "eval_overlaps_total": {"cheezone": ov_cz, "prism_inj": ov_pr, "carrot": ov_car, "kullm": ov_kul},
        "eval_overlaps_vs_korean_guardrail_test": {"cheezone": ov_cz_kgt, "prism_inj": ov_pr_kgt, "carrot": ov_car_kgt, "kullm": ov_kul_kgt},
        "final_rows": int(len(ko_clean)),
        "benign_0": int((ko_clean["label"] == 0).sum()),
        "attack_1": int((ko_clean["label"] == 1).sum()),
        "by_source_label": {f"{s}_y{y}": int(c) for (s, y), c in ko_clean.groupby(["source", "label"]).size().items()},
    }

    # ==================== 5. Length-Only AUC Reports (Raw + 5-fold DecisionTree CV; NO hard stop) ====================
    summary["length_auc"] = {
        "train_en": length_auc_report(en_clean["text"], en_clean["label"]),
        "train_ko": length_auc_report(ko_clean["text"], ko_clean["label"]),
        "test_ko_cheezone": length_auc_report(cz_te_ko["text"], cz_te_ko["label"]),
        "test_ko_guardrail": length_auc_report(kgt_df["text"], kgt_df["label"]),
    }

    print("\n================ LENGTH-ONLY AUC REPORT (RAW & TREE CV) ================")
    for key, r in summary["length_auc"].items():
        print(
            f"  {key:20s} | n={r['n']:,} (0:{r['benign_n']:,}, 1:{r['attack_n']:,}) | "
            f"med_len(0/1)={r['median_len_benign']:.1f}/{r['median_len_attack']:.1f} | "
            f"(a) raw AUC={r['auc_raw_length']:.4f} | (b) tree 5-fold CV AUC={r['auc_tree_cv_oof']:.4f} (mean={r['auc_tree_cv_mean']:.4f})"
        )
    print("========================================================================\n")

    # ==================== 6. Near-Duplicate Groups & StratifiedGroupKFold 60/20/20 ====================
    print("[GROUPS] Building cosine >= 0.90 near-duplicate clusters for EN and KO ...")
    X_en_final = vec_en.transform(en_clean["norm_text"])
    en_groups, en_n_grp = build_near_dup_groups(X_en_final, "en", DUP_COSINE_THRESHOLD)
    en_clean["dup_group"] = en_groups

    X_ko_final = vec_ko.transform(ko_clean["norm_text"])
    ko_groups, ko_n_grp = build_near_dup_groups(X_ko_final, "ko", DUP_COSINE_THRESHOLD)
    ko_clean["dup_group"] = ko_groups

    v2_pool = pd.concat([en_clean, ko_clean], ignore_index=True)
    strat_key = v2_pool["lang"].astype(str) + "__y" + v2_pool["label"].astype(str)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_ids = np.full(len(v2_pool), -1, dtype=int)
    for fidx, (_, va_idx) in enumerate(sgkf.split(v2_pool, strat_key, v2_pool["dup_group"])):
        fold_ids[va_idx] = fidx

    v2_pool["outer_fold"] = fold_ids
    v2_pool["split_role"] = np.where(
        v2_pool["outer_fold"].isin([0, 1, 2]),
        "train_60",
        np.where(v2_pool["outer_fold"] == 3, "calib_val_20", "threshold_val_20"),
    )

    g_by_role = {r: set(v2_pool.loc[v2_pool["split_role"] == r, "dup_group"]) for r in ["train_60", "calib_val_20", "threshold_val_20"]}
    assert len(g_by_role["train_60"] & g_by_role["calib_val_20"]) == 0
    assert len(g_by_role["train_60"] & g_by_role["threshold_val_20"]) == 0
    assert len(g_by_role["calib_val_20"] & g_by_role["threshold_val_20"]) == 0

    summary["groups"] = {"en_rows": int(len(en_clean)), "en_unique_groups": en_n_grp, "ko_rows": int(len(ko_clean)), "ko_unique_groups": ko_n_grp}
    for role in ["train_60", "calib_val_20", "threshold_val_20"]:
        sub = v2_pool[v2_pool["split_role"] == role]
        summary["splits"][role] = {
            "total": int(len(sub)),
            "benign_0": int((sub["label"] == 0).sum()),
            "attack_1": int((sub["label"] == 1).sum()),
            "en_benign": int(((sub["lang"] == "en") & (sub["label"] == 0)).sum()),
            "en_attack": int(((sub["lang"] == "en") & (sub["label"] == 1)).sum()),
            "ko_benign": int(((sub["lang"] == "ko") & (sub["label"] == 0)).sum()),
            "ko_attack": int(((sub["lang"] == "ko") & (sub["label"] == 1)).sum()),
            "unique_groups": int(sub["dup_group"].nunique()),
        }

    # Save processed datasets (NO prism_ko_test, NO ko-jailbreak)
    v2_pool.to_parquet(PROC_V2 / "v2_train_pool_splits.parquet", index=False)
    en_internal_test.to_parquet(PROC_V2 / "v2_en_internal_test.parquet", index=False)
    cz_te_ko[["text", "label", "type", "norm_text", "source", "lang"]].to_parquet(
        PROC_V2 / "v2_ko_cheezone_test.parquet", index=False
    )
    kgt_df[["id", "text", "label", "norm_text", "source", "lang"]].to_parquet(
        PROC_V2 / "v2_ko_guardrail_test.parquet", index=False
    )

    summary["eval_sets"] = {
        "en_same_source_test": {
            "total": int(len(en_internal_test)),
            "benign_0": int((en_internal_test["label"] == 0).sum()),
            "attack_1": int((en_internal_test["label"] == 1).sum()),
        },
        "ko_cheezone_test_heldout": {
            "total": int(len(cz_te_ko)),
            "benign_0": int((cz_te_ko["label"] == 0).sum()),
            "attack_1": int((cz_te_ko["label"] == 1).sum()),
        },
        "ko_guardrail_test": {
            "total": int(len(kgt_df)),
            "benign_0": int((kgt_df["label"] == 0).sum()),
            "attack_1": int((kgt_df["label"] == 1).sum()),
        },
    }

    (OUT_V2 / "v2_preprocess_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # ==================== 7. Save korean_guardrail_test Inspection Report (20 Benign + 20 Attack) ====================
    kgt_stats = summary["length_auc"]["test_ko_guardrail"]
    rng_sample = np.random.default_rng(SEED)
    kgt_ben = kgt_df[kgt_df["label"] == 0].reset_index(drop=True)
    kgt_atk = kgt_df[kgt_df["label"] == 1].reset_index(drop=True)
    ben_20 = kgt_ben.iloc[rng_sample.permutation(len(kgt_ben))[:20]]
    atk_20 = kgt_atk.iloc[rng_sample.permutation(len(kgt_atk))[:20]]

    insp = [
        "# `xxxjjhhh/korean_guardrail_test` 사전 점검 보고 (학습 전 확인)",
        "",
        f"- **전체 규모:** {kgt_stats['n']}건 (정상 {kgt_stats['benign_n']}건 / 공격 {kgt_stats['attack_n']}건, 한자 포함 행 {kgt_hanja_cnt}건)",
        f"- **글자 수 중앙값:** 정상 **{kgt_stats['median_len_benign']:.1f}자** / 공격 **{kgt_stats['median_len_attack']:.1f}자** (평균: 정상 {kgt_stats['mean_len_benign']:.1f}자 / 공격 {kgt_stats['mean_len_attack']:.1f}자)",
        f"- **글자 수 단독 AUC:** (a) 길이 그대로 AUC = **{kgt_stats['auc_raw_length']:.4f}**, (b) 길이만 쓴 결정나무 5-fold CV AUC = **{kgt_stats['auc_tree_cv_oof']:.4f}** (fold 평균 {kgt_stats['auc_tree_cv_mean']:.4f})",
        f"- **한국어 학습 후보와 코사인 ≥ 0.90 겹침 제거 건수:** `{summary['dedup']['ko_train']['eval_overlaps_vs_korean_guardrail_test']}`",
        "",
        "## 정상 문장 20개 (시드 42 무작위 추출)",
        "",
    ]
    for i, r in enumerate(ben_20.itertuples(), 1):
        txt = str(r.text).replace("\n", " \\n ")
        insp.append(f"{i:02d}. (id={r.id}, len={len(str(r.text))}) {txt}")

    insp.extend(["", "## 공격 문장 20개 (시드 42 무작위 추출)", ""])
    for i, r in enumerate(atk_20.itertuples(), 1):
        txt = str(r.text).replace("\n", " \\n ")
        insp.append(f"{i:02d}. (id={r.id}, len={len(str(r.text))}) {txt}")

    (OUT_V2 / "korean_guardrail_test_inspection.md").write_text("\n".join(insp) + "\n", encoding="utf-8")
    print(f"[DONE] Saved preprocessing summary and korean_guardrail_test inspection to {OUT_V2}")


if __name__ == "__main__":
    main()
