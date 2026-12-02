"""V2 (DEV-002 final freeze) Step 2: Deduplicate korean_guardrail_test (complete linkage), length-bin matched KO attack sampling, EN/KO 1:1 balance, near-dup SGKF 60/20/20 splits."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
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

# 8 length bins specified in DEV-002 final freeze
LEN_BINS_8: List[Tuple[str, int, int]] = [
    ("<=30", 0, 30),
    ("31-60", 31, 60),
    ("61-100", 61, 100),
    ("101-150", 101, 150),
    ("151-200", 151, 200),
    ("201-250", 201, 250),
    ("251-350", 251, 350),
    ("351+", 351, 10**9),
]


def assign_len_bin(length: int) -> str:
    for bname, lo, hi in LEN_BINS_8:
        if lo <= length <= hi:
            return bname
    return "351+"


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


def deduplicate_korean_guardrail_test(kgt_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Complete linkage clustering (char_wb TF-IDF cos >= 0.90 OR exact norm match), pick 1 per pure cluster (seed 42), drop label-conflict clusters."""
    df = kgt_df.copy().reset_index(drop=True)
    df["orig_idx"] = np.arange(len(df))
    before_0 = int((df["label"] == 0).sum())
    before_1 = int((df["label"] == 1).sum())

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    X = vec.fit_transform(df["norm_text"])
    sim = cosine_similarity(X, dense_output=True)
    dist = np.clip(1.0 - sim, 0.0, 1.0)

    # Enforce distance = 0.0 for exact normalized text matches
    norms = df["norm_text"].to_numpy()
    exact_eq = norms[:, None] == norms[None, :]
    dist[exact_eq] = 0.0
    np.fill_diagonal(dist, 0.0)
    dist = 0.5 * (dist + dist.T)

    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="complete")
    cids = fcluster(Z, t=round(1.0 - DUP_COSINE_THRESHOLD, 6), criterion="distance")
    df["cluster_id"] = cids

    cluster_sizes = df.groupby("cluster_id").size()
    cluster_lbl_nu = df.groupby("cluster_id")["label"].nunique()
    conflict_cids = sorted(cluster_lbl_nu[cluster_lbl_nu > 1].index.tolist())
    pure_cids = sorted(cluster_lbl_nu[cluster_lbl_nu == 1].index.tolist())

    rng = np.random.default_rng(SEED)
    rep_indices = []
    for cid in pure_cids:
        sub = df[df["cluster_id"] == cid].sort_values("orig_idx")
        chosen_pos = int(rng.integers(0, len(sub)))
        rep_indices.append(int(sub.index[chosen_pos]))

    rep_df = df.loc[rep_indices].sort_values("orig_idx").reset_index(drop=True)
    after_0 = int((rep_df["label"] == 0).sum())
    after_1 = int((rep_df["label"] == 1).sum())
    conflict_rows = int(df["cluster_id"].isin(conflict_cids).sum())

    stats = {
        "before_total": int(len(df)),
        "before_benign_0": before_0,
        "before_attack_1": before_1,
        "total_clusters": int(df["cluster_id"].nunique()),
        "max_cluster_size": int(cluster_sizes.max()),
        "singleton_clusters": int((cluster_sizes == 1).sum()),
        "conflict_clusters": int(len(conflict_cids)),
        "conflict_rows_dropped": conflict_rows,
        "after_total": int(len(rep_df)),
        "after_benign_0": after_0,
        "after_attack_1": after_1,
    }
    print(
        f"[KGT-DEDUP] {len(df)} (0:{before_0}, 1:{before_1}) -> {len(rep_df)} (0:{after_0}, 1:{after_1}) "
        f"| clusters={stats['total_clusters']}, max_sz={stats['max_cluster_size']}, conflicts={len(conflict_cids)} ({conflict_rows} rows)"
    )
    return rep_df, stats


def length_auc_report(texts: pd.Series, labels: pd.Series) -> Dict[str, float]:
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
    summary: Dict = {
        "dedup": {},
        "hanja_filter": {},
        "kgt_dedup": {},
        "ko_length_matching": {},
        "length_auc": {},
        "groups": {},
        "splits": {},
        "eval_sets": {},
    }

    # ==================== 1. Load Frozen Test/Eval Datasets ====================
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

    # Requirement #1: Deduplicate korean_guardrail_test via complete linkage
    kgt_raw = pd.read_parquet(RAW_V2 / "korean_guardrail_test_train.parquet")
    kgt_full = kgt_raw.rename(columns={"prompt": "text"}).copy()
    kgt_full["label"] = kgt_full["is_injection"].astype(int)
    kgt_full["norm_text"] = kgt_full["text"].astype(str).map(normalize_text)
    kgt_full["source"] = "korean_guardrail_test"
    kgt_full["lang"] = "ko"

    kgt_rep, kgt_dedup_stats = deduplicate_korean_guardrail_test(kgt_full)
    summary["kgt_dedup"] = kgt_dedup_stats

    # Keep CheezOne test_heldout only in KO eval dedup reference (never leak) even though excluded from evaluation
    cz_te_raw = pd.read_parquet(RAW_V2 / "cheezone_test_heldout.parquet")
    cz_te_ko = cz_te_raw[cz_te_raw["lang"].astype(str).str.lower() == "ko"].copy()
    cz_te_ko["norm_text"] = cz_te_ko["text"].astype(str).map(normalize_text)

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

    # ==================== 3. KO Benign (CheezOne no-Hanja + CarrotAI + kullm-v2) ====================
    cz_tr_raw = pd.read_parquet(RAW_V2 / "cheezone_train.parquet")
    cz_tr_ko_all = cz_tr_raw[
        (cz_tr_raw["lang"].astype(str).str.lower() == "ko")
        & (~cz_tr_raw["type"].astype(str).isin(["translate_attack", "translate_benign"]))
    ].copy().reset_index(drop=True)
    cz_tr_ko_all["label"] = cz_tr_ko_all["label"].astype(int)

    hanja_mask = cz_tr_ko_all["text"].astype(str).str.contains(HANJA_RE)
    cz_tr_ko = cz_tr_ko_all[~hanja_mask].copy().reset_index(drop=True)
    cz_tr_ko["norm_text"] = cz_tr_ko["text"].map(normalize_text)
    cz_tr_ko["source"] = "cheezone_train_ko"
    cz_tr_ko["lang"] = "ko"

    summary["hanja_filter"] = {
        "cheezone_train_ko_before": int(len(cz_tr_ko_all)),
        "removed_hanja_total": int(hanja_mask.sum()),
        "removed_hanja_benign": int((hanja_mask & (cz_tr_ko_all["label"] == 0)).sum()),
        "removed_hanja_attack": int((hanja_mask & (cz_tr_ko_all["label"] == 1)).sum()),
        "cheezone_train_ko_after": int(len(cz_tr_ko)),
    }

    # CarrotAI & kullm-v2 benign
    car_raw = pd.read_parquet(RAW_V2 / "carrot_ko_train.parquet")
    car_df = pd.DataFrame({"text": car_raw["instruction"].fillna("").astype(str)})
    car_df["label"] = 0
    car_df = car_df[car_df["text"].map(is_valid_korean)].copy()
    car_df["norm_text"] = car_df["text"].map(normalize_text)
    car_df = car_df.drop_duplicates(subset=["norm_text"]).reset_index(drop=True)
    car_df["source"] = "carrot_ko_benign"
    car_df["lang"] = "ko"
    car_cand = car_df.iloc[rng.permutation(len(car_df))].copy().reset_index(drop=True)

    kul_raw = pd.read_parquet(RAW_V2 / "kullm_v2_train.parquet")
    kul_df = pd.DataFrame({"text": kul_raw["instruction"].fillna("").astype(str)})
    kul_df["label"] = 0
    kul_df = kul_df[kul_df["text"].map(is_valid_korean)].copy()
    kul_df["norm_text"] = kul_df["text"].map(normalize_text)
    kul_df = kul_df.drop_duplicates(subset=["norm_text"]).reset_index(drop=True)
    kul_df["source"] = "kullm_v2_benign"
    kul_df["lang"] = "ko"
    kul_cand = kul_df.iloc[rng.permutation(len(kul_df))[: target_n_benign + 2500]].copy().reset_index(drop=True)

    # Full prismdata train INJECTION pool (for accurate 8-bin length matching!)
    pr_tr_raw = pd.read_parquet(RAW_V2 / "prism_ko_train.parquet")
    pr_inj = pr_tr_raw[pr_tr_raw["label"] == "INJECTION"].copy()
    pr_inj["label"] = 1
    pr_inj = pr_inj[pr_inj["text"].map(is_valid_korean)].copy()
    pr_inj["norm_text"] = pr_inj["text"].map(normalize_text)
    pr_inj = pr_inj.drop_duplicates(subset=["norm_text"]).reset_index(drop=True)
    pr_inj["source"] = "prism_ko_injection"
    pr_inj["lang"] = "ko"
    # Shuffle full prismdata INJECTION pool deterministically
    pr_inj = pr_inj.iloc[rng.permutation(len(pr_inj))].reset_index(drop=True)

    # KO Eval dedup reference (all kgt_full + cz_te_ko)
    ko_eval_norms = pd.concat([kgt_full["norm_text"], cz_te_ko["norm_text"]], ignore_index=True).drop_duplicates()
    ko_eval_set = set(ko_eval_norms.tolist())

    vec_ko = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2, max_features=30000)
    vec_ko.fit(
        pd.concat(
            [
                cz_tr_ko["norm_text"],
                car_cand["norm_text"],
                kul_cand["norm_text"],
                pr_inj["norm_text"].iloc[:15000],
                ko_eval_norms,
            ],
            ignore_index=True,
        )
    )
    X_ko_ev = vec_ko.transform(ko_eval_norms)

    def clean_ko_eval(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        X_p = vec_ko.transform(df["norm_text"])
        ov = df["norm_text"].isin(ko_eval_set).to_numpy() | (batched_max_sim(X_p, X_ko_ev) >= DUP_COSINE_THRESHOLD)
        return df[~ov].copy().reset_index(drop=True), int(ov.sum())

    cz_clean, ov_cz = clean_ko_eval(cz_tr_ko[["text", "label", "norm_text", "source", "lang"]])
    car_clean, ov_car = clean_ko_eval(car_cand[["text", "label", "norm_text", "source", "lang"]])
    kul_clean, ov_kul = clean_ko_eval(kul_cand[["text", "label", "norm_text", "source", "lang"]])

    cz_nu = cz_clean.groupby("norm_text")["label"].transform("nunique")
    cz_clean = cz_clean[cz_nu == 1].drop_duplicates(subset=["norm_text"], keep="first").reset_index(drop=True)
    used_ko_norms = set(cz_clean["norm_text"].tolist())

    # Assemble KO Benign = 6,719
    cz_ben = cz_clean[cz_clean["label"] == 0].reset_index(drop=True)
    cz_atk = cz_clean[cz_clean["label"] == 1].reset_index(drop=True)
    need_extra_ben = target_n_benign - len(cz_ben)

    car_clean = car_clean[~car_clean["norm_text"].isin(used_ko_norms)].reset_index(drop=True)
    n_car = min(int(round(need_extra_ben * CARROT_TARGET_RATIO)), len(car_clean))
    car_sel = car_clean.iloc[:n_car].copy()
    used_ko_norms.update(car_sel["norm_text"].tolist())

    kul_clean = kul_clean[~kul_clean["norm_text"].isin(used_ko_norms)].reset_index(drop=True)
    n_kul = need_extra_ben - len(car_sel)
    kul_sel = kul_clean.iloc[:n_kul].copy()
    used_ko_norms.update(kul_sel["norm_text"].tolist())

    ko_benign_df = pd.concat([cz_ben, car_sel, kul_sel], ignore_index=True)
    assert len(ko_benign_df) == target_n_benign

    # ==================== 4. Requirement #2: Length-Bin Matched prismdata INJECTION Sampling ====================
    # Compute target 8-bin distribution from KO benign
    ko_benign_df["len_bin"] = ko_benign_df["text"].str.len().map(assign_len_bin)
    cz_atk["len_bin"] = cz_atk["text"].str.len().map(assign_len_bin)
    pr_inj = pr_inj[~pr_inj["norm_text"].isin(used_ko_norms)].copy().reset_index(drop=True)
    pr_inj["len_bin"] = pr_inj["text"].str.len().map(assign_len_bin)

    bin_names = [b[0] for b in LEN_BINS_8]
    ben_counts = {b: int((ko_benign_df["len_bin"] == b).sum()) for b in bin_names}
    ben_props = {b: ben_counts[b] / target_n_benign for b in bin_names}
    cz_atk_counts = {b: int((cz_atk["len_bin"] == b).sum()) for b in bin_names}

    # Exact integer target attack count per bin (largest remainder method summing to target_n_attack)
    raw_targets = {b: target_n_attack * ben_props[b] for b in bin_names}
    tgt_atk_counts = {b: int(np.floor(raw_targets[b])) for b in bin_names}
    rem = target_n_attack - sum(tgt_atk_counts.values())
    for b in sorted(bin_names, key=lambda x: raw_targets[x] - tgt_atk_counts[x], reverse=True)[:rem]:
        tgt_atk_counts[b] += 1

    need_total_pr = target_n_attack - len(cz_atk)  # 1,559
    # Initial desired prismdata count per bin = max(0, target - cz_atk_count)
    # Note: if some bins already have cz_atk > target, rescale positive needs proportionally to sum to need_total_pr
    pos_needs = {b: max(0.0, float(tgt_atk_counts[b] - cz_atk_counts[b])) for b in bin_names}
    sum_pos = sum(pos_needs.values())
    desired_pr = {b: int(np.floor(need_total_pr * (pos_needs[b] / sum_pos))) for b in bin_names}
    rem2 = need_total_pr - sum(desired_pr.values())
    for b in sorted(bin_names, key=lambda x: (need_total_pr * pos_needs[x] / sum_pos) - desired_pr[x], reverse=True)[:rem2]:
        desired_pr[b] += 1

    # Deduplicate prismdata candidates per bin against KO eval (on demand, fast!)
    pr_clean_by_bin: Dict[str, pd.DataFrame] = {}
    ov_pr_total = 0
    for b in bin_names:
        sub_b = pr_inj[pr_inj["len_bin"] == b][["text", "label", "norm_text", "source", "lang", "len_bin"]].reset_index(drop=True)
        # Check up to max(desired*3 + 500, 3000) rows per bin (enough headroom for spillover too)
        cap = min(len(sub_b), max(desired_pr[b] * 3 + 1000, 4000))
        sub_clean, ov_b = clean_ko_eval(sub_b.iloc[:cap])
        ov_pr_total += ov_b
        pr_clean_by_bin[b] = sub_clean

    # First pass: take up to available per bin
    alloc_pr: Dict[str, int] = {}
    shortfall_bins: Dict[str, Dict[str, int]] = {}
    for b in bin_names:
        avail = len(pr_clean_by_bin[b])
        take = min(desired_pr[b], avail)
        alloc_pr[b] = take
        if take < desired_pr[b]:
            shortfall_bins[b] = {"desired": desired_pr[b], "available": avail, "shortfall": desired_pr[b] - take}

    # Spillover pass: fill remaining shortfall from bins with remaining capacity, prioritizing bins closest to target / proportionally
    remaining = need_total_pr - sum(alloc_pr.values())
    while remaining > 0:
        slack = {b: len(pr_clean_by_bin[b]) - alloc_pr[b] for b in bin_names}
        avail_bins = [b for b in bin_names if slack[b] > 0]
        assert avail_bins, f"Cannot fill remaining {remaining} prismdata rows"
        # Prefer bins where (cz_atk + alloc_pr) / target_n_attack is smallest relative to ben_props
        avail_bins.sort(key=lambda b: ((cz_atk_counts[b] + alloc_pr[b]) / target_n_attack) - ben_props[b])
        b_pick = avail_bins[0]
        alloc_pr[b_pick] += 1
        remaining -= 1

    pr_sel_parts = [pr_clean_by_bin[b].iloc[: alloc_pr[b]].copy() for b in bin_names if alloc_pr[b] > 0]
    pr_sel = pd.concat(pr_sel_parts, ignore_index=True)
    assert len(pr_sel) == need_total_pr

    ko_attack_df = pd.concat([cz_atk, pr_sel], ignore_index=True)
    assert len(ko_attack_df) == target_n_attack

    ko_clean = pd.concat(
        [
            ko_attack_df[["text", "label", "norm_text", "source", "lang"]],
            ko_benign_df[["text", "label", "norm_text", "source", "lang"]],
        ],
        ignore_index=True,
    )

    # Record detailed 8-bin matching table
    bin_report = {}
    print("\n================ KO 8-BIN LENGTH MATCHING ================")
    print(f"{'Bin':>8s} | {'Benign':>13s} | {'CZ_Atk':>6s} | {'PR_Des':>6s} | {'PR_Sel':>6s} | {'Final_Atk':>13s} | {'Atk_Rate':>8s}")
    for b in bin_names:
        fa = cz_atk_counts[b] + alloc_pr[b]
        bn = ben_counts[b]
        rate = fa / (fa + bn) if (fa + bn) > 0 else 0.0
        bin_report[b] = {
            "benign_n": bn,
            "benign_pct": round(bn / target_n_benign * 100, 2),
            "cheezone_atk_n": cz_atk_counts[b],
            "prism_desired_n": desired_pr[b],
            "prism_avail_checked_n": int(len(pr_clean_by_bin[b])),
            "prism_selected_n": alloc_pr[b],
            "final_atk_n": fa,
            "final_atk_pct": round(fa / target_n_attack * 100, 2),
            "bin_attack_rate": round(rate * 100, 2),
        }
        print(
            f"{b:>8s} | {bn:5d} ({bn/target_n_benign*100:5.1f}%) | {cz_atk_counts[b]:6d} | "
            f"{desired_pr[b]:6d} | {alloc_pr[b]:6d} | {fa:5d} ({fa/target_n_attack*100:5.1f}%) | {rate*100:7.1f}%"
        )
    print("Shortfall bins:", shortfall_bins)
    print("==========================================================\n")

    summary["ko_length_matching"] = {"bins": bin_report, "shortfall_bins": shortfall_bins}
    summary["dedup"]["ko_train"] = {
        "eval_overlaps": {"cheezone": ov_cz, "prism_inj_checked": ov_pr_total, "carrot": ov_car, "kullm": ov_kul},
        "final_rows": int(len(ko_clean)),
        "benign_0": int((ko_clean["label"] == 0).sum()),
        "attack_1": int((ko_clean["label"] == 1).sum()),
        "by_source_label": {f"{s}_y{y}": int(c) for (s, y), c in ko_clean.groupby(["source", "label"]).size().items()},
    }

    # ==================== 5. Length-Only AUC Reports (a) Raw & (b) Tree 5-fold CV ====================
    summary["length_auc"] = {
        "train_en": length_auc_report(en_clean["text"], en_clean["label"]),
        "train_ko": length_auc_report(ko_clean["text"], ko_clean["label"]),
        "test_ko_guardrail_rep": length_auc_report(kgt_rep["text"], kgt_rep["label"]),
    }
    print("================ LENGTH-ONLY AUC REPORT (FINAL FREEZE) ================")
    for key, r in summary["length_auc"].items():
        print(
            f"  {key:22s} | n={r['n']:,} (0:{r['benign_n']:,}, 1:{r['attack_n']:,}) | "
            f"med(0/1)={r['median_len_benign']:.1f}/{r['median_len_attack']:.1f} | "
            f"(a) raw={r['auc_raw_length']:.4f} | (b) tree CV={r['auc_tree_cv_oof']:.4f} (mean={r['auc_tree_cv_mean']:.4f})"
        )
    print("=======================================================================\n")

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

    # Save frozen V2 datasets
    v2_pool.to_parquet(PROC_V2 / "v2_train_pool_splits.parquet", index=False)
    en_internal_test.to_parquet(PROC_V2 / "v2_en_internal_test.parquet", index=False)
    kgt_rep[["id", "text", "label", "norm_text", "source", "lang", "cluster_id"]].to_parquet(
        PROC_V2 / "v2_ko_guardrail_test_rep.parquet", index=False
    )

    summary["eval_sets"] = {
        "en_internal_test": {"total": int(len(en_internal_test)), "benign_0": int((en_internal_test["label"] == 0).sum()), "attack_1": int((en_internal_test["label"] == 1).sum())},
        "en_qualifire_rep": {"total": 4888, "benign_0": 2944, "attack_1": 1944},
        "en_notinject": {"total": 254, "benign_0": 254, "attack_1": 0},
        "ko_guardrail_test_rep": {"total": int(len(kgt_rep)), "benign_0": int((kgt_rep["label"] == 0).sum()), "attack_1": int((kgt_rep["label"] == 1).sum())},
    }

    (OUT_V2 / "v2_preprocess_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Frozen V2 data saved to {PROC_V2}")


if __name__ == "__main__":
    main()
