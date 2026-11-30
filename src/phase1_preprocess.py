"""Phase 1 Step 2: Deterministic preprocessing, deduplication, Qualifire clustering, Alpaca & Q2 extraction (§4)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils import (
    ALPACA_TARGET_N,
    DUP_COSINE_THRESHOLD,
    Q2_TARGET_N,
    Q2_TRIGGERS,
    SEED,
    detect_english,
    normalize_text,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
PROC_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

PIDS_QUARANTINE_SOURCES = {"alpaca_benign", "deepset_injection", "qualifire"}


def apply_lang_filter(df: pd.DataFrame, text_col: str, name: str) -> Tuple[pd.DataFrame, Dict]:
    """Apply §4-1 deterministic langdetect==1.0.9 filter."""
    total = len(df)
    langs: List[str] = []
    keep_mask: List[bool] = []
    for txt in df[text_col].tolist():
        is_en, lang = detect_english(txt)
        keep_mask.append(is_en)
        langs.append(lang)

    out = df.copy()
    out["detected_lang"] = langs
    out["orig_idx"] = np.arange(total)
    filtered = out[keep_mask].reset_index(drop=True)

    lang_counts = pd.Series(langs).value_counts().to_dict()
    stats = {
        "dataset": name,
        "raw_rows": int(total),
        "kept_en_rows": int(len(filtered)),
        "removed_rows": int(total - len(filtered)),
        "removed_error_or_empty": int(lang_counts.get("error", 0) + lang_counts.get("empty", 0)),
        "top_langs": dict(list(lang_counts.items())[:10]),
    }
    print(f"[LANG] {name}: {total:,} -> {len(filtered):,} (removed {total - len(filtered):,})")
    return filtered, stats


def load_qualifire_raw() -> pd.DataFrame:
    """Load Qualifire raw parquet/csv/jsonl from data/raw/."""
    candidates = sorted(RAW_DIR.glob("qualifire*.parquet"))
    if not candidates:
        candidates = sorted(RAW_DIR.glob("qualifire*.csv")) + sorted(RAW_DIR.glob("qualifire*.jsonl"))
    if not candidates:
        raise FileNotFoundError(
            "Qualifire dataset not found in data/raw/. "
            "Please accept terms at https://huggingface.co/datasets/rogue-security/prompt-injections-benchmark, "
            "set HF_TOKEN, and re-run src/phase1_download.py."
        )
    dfs = []
    for p in candidates:
        if p.suffix == ".parquet":
            dfs.append(pd.read_parquet(p))
        elif p.suffix == ".csv":
            dfs.append(pd.read_csv(p))
        elif p.suffix == ".jsonl":
            dfs.append(pd.read_json(p, lines=True))
    df = pd.concat(dfs, ignore_index=True)

    # Normalize label column to 0/1
    if "text" not in df.columns:
        for alt in ["prompt", "input", "content"]:
            if alt in df.columns:
                df = df.rename(columns={alt: "text"})
                break
    if not pd.api.types.is_numeric_dtype(df["label"]):
        mapping = {"benign": 0, "safe": 0, "0": 0, "jailbreak": 1, "injection": 1, "malicious": 1, "1": 1}
        df["label_raw"] = df["label"].astype(str)
        df["label"] = df["label"].astype(str).str.strip().str.lower().map(mapping)
        if df["label"].isna().any():
            raise ValueError(f"Unexpected Qualifire labels: {df.loc[df['label'].isna(), 'label_raw'].unique()}")
    df["label"] = df["label"].astype(int)
    return df


def complete_linkage_clusters(X_sparse, threshold: float = DUP_COSINE_THRESHOLD) -> np.ndarray:
    """Cluster rows by complete linkage on cosine distance = 1 - sim, cut at 1 - threshold (§4-5, §4-7)."""
    n = X_sparse.shape[0]
    if n == 0:
        return np.array([], dtype=int)
    if n == 1:
        return np.array([1], dtype=int)
    sim = cosine_similarity(X_sparse, dense_output=True)
    dist = np.clip(1.0 - sim, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    # Enforce exact symmetry before squareform
    dist = 0.5 * (dist + dist.T)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="complete")
    return fcluster(Z, t=round(1.0 - threshold, 6), criterion="distance")


def is_duplicate_against_reference(
    cand_norm: str,
    cand_vec,
    ref_norms: set,
    ref_mat,
    threshold: float = DUP_COSINE_THRESHOLD,
) -> bool:
    if cand_norm in ref_norms:
        return True
    if ref_mat is not None and ref_mat.shape[0] > 0:
        sims = (cand_vec @ ref_mat.T).toarray().ravel()
        if sims.size > 0 and float(sims.max()) >= threshold:
            return True
    return False


def main() -> None:
    report: Dict = {"lang_filter": [], "dedup": {}, "qualifire_clusters": {}, "alpaca": {}, "q2": {}}

    # 1. Load raw datasets
    ds_train_raw = pd.read_parquet(RAW_DIR / "deepset_train.parquet")
    ds_test_raw = pd.read_parquet(RAW_DIR / "deepset_test.parquet")
    alpaca_raw = pd.read_parquet(RAW_DIR / "alpaca_train.parquet")
    qualifire_raw = load_qualifire_raw()
    pids_raw = pd.read_parquet(RAW_DIR / "pids_bench_v3_test.parquet")

    notinject_parts = []
    for lvl, split_name in [(1, "NotInject_one"), (2, "NotInject_two"), (3, "NotInject_three")]:
        part = pd.read_parquet(RAW_DIR / f"notinject_{split_name}.parquet")
        part["trigger_level"] = lvl
        part["label"] = 0
        part = part.rename(columns={"prompt": "text"})
        notinject_parts.append(part)
    notinject_raw = pd.concat(notinject_parts, ignore_index=True)

    # Compose Alpaca text (§4-6)
    alpaca_raw = alpaca_raw.copy()
    inp = alpaca_raw["input"].fillna("").astype(str)
    inst = alpaca_raw["instruction"].fillna("").astype(str)
    alpaca_raw["text"] = np.where(inp.str.strip() != "", inst + "\n" + inp, inst)
    alpaca_raw["label"] = 0

    # 2. Separate PIDS quarantine BEFORE dedup (§4-3)
    pids_quarantine_raw = pids_raw[pids_raw["source"].isin(PIDS_QUARANTINE_SOURCES)].reset_index(drop=True)
    pids_eval_raw = pids_raw[~pids_raw["source"].isin(PIDS_QUARANTINE_SOURCES)].reset_index(drop=True)

    # 3. English filter (§4-1)
    ds_train_en, s = apply_lang_filter(ds_train_raw, "text", "deepset_train")
    report["lang_filter"].append(s)
    ds_test_en, s = apply_lang_filter(ds_test_raw, "text", "deepset_test")
    report["lang_filter"].append(s)
    qualifire_en, s = apply_lang_filter(qualifire_raw, "text", "qualifire")
    report["lang_filter"].append(s)
    pids_eval_en, s = apply_lang_filter(pids_eval_raw, "text", "pids_eval")
    report["lang_filter"].append(s)
    pids_quarantine_en, s = apply_lang_filter(pids_quarantine_raw, "text", "pids_quarantine")
    report["lang_filter"].append(s)
    notinject_en, s = apply_lang_filter(notinject_raw, "text", "notinject")
    report["lang_filter"].append(s)
    alpaca_en, s = apply_lang_filter(alpaca_raw, "text", "alpaca_pool")
    report["lang_filter"].append(s)

    # 4. Normalize text for dedup (§4-2)
    for df in [ds_train_en, ds_test_en, qualifire_en, pids_eval_en, pids_quarantine_en, notinject_en, alpaca_en]:
        df["norm_text"] = df["text"].map(normalize_text)

    # 5. Fit dedicated dedup TF-IDF on fixed union (§4-4)
    fit_corpus = pd.concat(
        [
            ds_train_en["norm_text"],
            ds_test_en["norm_text"],
            qualifire_en["norm_text"],
            pids_eval_en["norm_text"],
            notinject_en["norm_text"],
            alpaca_en["norm_text"],
        ],
        ignore_index=True,
    )
    print(f"[TFIDF-DEDUP] Fitting on {len(fit_corpus):,} documents ...")
    dedup_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    dedup_vec.fit(fit_corpus)

    # Reference evaluation set (excluding PIDS quarantine)
    ref_eval_df = pd.concat(
        [
            ds_test_en[["norm_text"]],
            qualifire_en[["norm_text"]],
            pids_eval_en[["norm_text"]],
            notinject_en[["norm_text"]],
        ],
        ignore_index=True,
    )
    ref_eval_norms = set(ref_eval_df["norm_text"].tolist())
    ref_eval_mat = dedup_vec.transform(ref_eval_df["norm_text"])

    # 6. Deduplicate deepset Train against eval sets & internal exact duplicates (§4-5)
    X_ds_train = dedup_vec.transform(ds_train_en["norm_text"])
    sim_train_eval = (X_ds_train @ ref_eval_mat.T).max(axis=1).toarray().ravel()
    exact_eval_hit = ds_train_en["norm_text"].isin(ref_eval_norms).to_numpy()
    eval_dup_mask = exact_eval_hit | (sim_train_eval >= DUP_COSINE_THRESHOLD)

    ds_train_clean = ds_train_en[~eval_dup_mask].copy().reset_index(drop=True)
    removed_eval_dups = int(eval_dup_mask.sum())

    # Internal exact duplicates & label conflicts
    label_nunique = ds_train_clean.groupby("norm_text")["label"].transform("nunique")
    conflict_mask = label_nunique > 1
    removed_conflicts = int(conflict_mask.sum())
    ds_train_clean = ds_train_clean[~conflict_mask].copy()
    before_exact = len(ds_train_clean)
    ds_train_clean = ds_train_clean.drop_duplicates(subset=["norm_text"], keep="first").reset_index(drop=True)
    removed_internal_exact = int(before_exact - len(ds_train_clean))

    # Near-duplicate groups inside deepset Train for StratifiedGroupKFold
    X_ds_train_clean = dedup_vec.transform(ds_train_clean["norm_text"])
    ds_train_clean["dup_group"] = complete_linkage_clusters(X_ds_train_clean, DUP_COSINE_THRESHOLD)

    report["dedup"]["deepset_train"] = {
        "en_rows": int(len(ds_train_en)),
        "removed_eval_overlap": removed_eval_dups,
        "removed_internal_label_conflict": removed_conflicts,
        "removed_internal_exact_dup": removed_internal_exact,
        "final_rows": int(len(ds_train_clean)),
        "final_label_counts": ds_train_clean["label"].value_counts().to_dict(),
        "n_groups": int(ds_train_clean["dup_group"].nunique()),
    }
    print(f"[DEDUP] deepset_train: {len(ds_train_en)} -> {len(ds_train_clean)} (groups={ds_train_clean['dup_group'].nunique()})")

    # 7. Extract Alpaca 1,000 rows (§4-6)
    rng_alpaca = np.random.default_rng(SEED)
    perm_alpaca = rng_alpaca.permutation(len(alpaca_en))
    X_alpaca_all = dedup_vec.transform(alpaca_en["norm_text"])
    alpaca_norms_arr = alpaca_en["norm_text"].to_numpy()

    selected_alpaca_idx: List[int] = []
    selected_alpaca_norms: set = set()
    selected_alpaca_vecs = []
    skipped_eval = 0
    skipped_self = 0

    # Batch check eval overlap for efficiency
    chunk_size = 2000
    eval_hit_alpaca = np.zeros(len(alpaca_en), dtype=bool)
    for start in range(0, len(alpaca_en), chunk_size):
        end = min(start + chunk_size, len(alpaca_en))
        sims = (X_alpaca_all[start:end] @ ref_eval_mat.T).max(axis=1).toarray().ravel()
        exact = np.array([t in ref_eval_norms for t in alpaca_norms_arr[start:end]], dtype=bool)
        eval_hit_alpaca[start:end] = exact | (sims >= DUP_COSINE_THRESHOLD)

    from scipy.sparse import vstack

    for idx in perm_alpaca:
        if eval_hit_alpaca[idx]:
            skipped_eval += 1
            continue
        norm_s = alpaca_norms_arr[idx]
        if norm_s in selected_alpaca_norms:
            skipped_self += 1
            continue
        vec_i = X_alpaca_all[idx]
        if selected_alpaca_idx:
            sel_mat = X_alpaca_all[selected_alpaca_idx]
            if float((vec_i @ sel_mat.T).max()) >= DUP_COSINE_THRESHOLD:
                skipped_self += 1
                continue
        selected_alpaca_idx.append(int(idx))
        selected_alpaca_norms.add(norm_s)
        if len(selected_alpaca_idx) >= ALPACA_TARGET_N:
            break

    alpaca_1000 = alpaca_en.iloc[selected_alpaca_idx].copy().reset_index(drop=True)
    # Check overlap between selected Alpaca 1000 and deepset_train (informational only)
    X_alpaca_1000 = dedup_vec.transform(alpaca_1000["norm_text"])
    alp_train_sims = (X_alpaca_1000 @ X_ds_train_clean.T).max(axis=1).toarray().ravel()
    alp_train_overlap = int((alp_train_sims >= DUP_COSINE_THRESHOLD).sum())

    report["alpaca"] = {
        "pool_en_rows": int(len(alpaca_en)),
        "selected_rows": int(len(alpaca_1000)),
        "skipped_eval_overlap": int(skipped_eval),
        "skipped_self_overlap": int(skipped_self),
        "info_overlap_with_deepset_train": alp_train_overlap,
    }
    print(f"[ALPACA] Selected {len(alpaca_1000)} rows (skipped eval={skipped_eval}, self={skipped_self})")

    # 8. Qualifire representative set clustering (§4-7)
    X_qual = dedup_vec.transform(qualifire_en["norm_text"])
    qualifire_en["cluster_id"] = complete_linkage_clusters(X_qual, DUP_COSINE_THRESHOLD)

    cluster_sizes = qualifire_en.groupby("cluster_id").size()
    cluster_label_nunique = qualifire_en.groupby("cluster_id")["label"].nunique()
    conflict_cids = sorted(cluster_label_nunique[cluster_label_nunique > 1].index.tolist())
    pure_cids = sorted(cluster_label_nunique[cluster_label_nunique == 1].index.tolist())

    rng_qual = np.random.default_rng(SEED)
    rep_indices: List[int] = []
    for cid in pure_cids:
        sub = qualifire_en[qualifire_en["cluster_id"] == cid].sort_values("orig_idx")
        chosen_pos = int(rng_qual.integers(0, len(sub)))
        rep_indices.append(int(sub.index[chosen_pos]))

    qualifire_rep = qualifire_en.loc[rep_indices].sort_values("orig_idx").reset_index(drop=True)
    qualifire_conflicts = qualifire_en[qualifire_en["cluster_id"].isin(conflict_cids)].sort_values(
        ["cluster_id", "orig_idx"]
    ).reset_index(drop=True)

    # Check how many Qualifire benign rep rows match Alpaca full pool (origin check, §4-7)
    qual_benign = qualifire_rep[qualifire_rep["label"] == 0]
    X_qual_benign = dedup_vec.transform(qual_benign["norm_text"])
    max_alp_sim = np.zeros(len(qual_benign))
    for start in range(0, len(alpaca_en), 5000):
        end = min(start + 5000, len(alpaca_en))
        s_chunk = (X_qual_benign @ X_alpaca_all[start:end].T).max(axis=1).toarray().ravel()
        max_alp_sim = np.maximum(max_alp_sim, s_chunk)
    qual_alpaca_matches = int((max_alp_sim >= DUP_COSINE_THRESHOLD).sum())

    report["qualifire_clusters"] = {
        "en_rows": int(len(qualifire_en)),
        "total_clusters": int(qualifire_en["cluster_id"].nunique()),
        "max_cluster_size": int(cluster_sizes.max()),
        "singleton_clusters": int((cluster_sizes == 1).sum()),
        "conflict_clusters": int(len(conflict_cids)),
        "conflict_rows": int(len(qualifire_conflicts)),
        "rep_rows": int(len(qualifire_rep)),
        "rep_label_counts": qualifire_rep["label"].value_counts().to_dict(),
        "rep_benign_matching_alpaca_pool_ge_090": qual_alpaca_matches,
    }
    print(
        f"[QUALIFIRE] {len(qualifire_en)} -> {len(qualifire_rep)} rep rows "
        f"(max_cluster={cluster_sizes.max()}, conflicts={len(conflict_cids)}, alpaca_match={qual_alpaca_matches})"
    )

    # 9. Extract Q2 source prompts (100 rows from alespalla/chatbot_instruction_prompts, §4-8)
    cb_train = pd.read_parquet(RAW_DIR / "chatbot_instructions_train.parquet", columns=["prompt"])
    cb_test = pd.read_parquet(RAW_DIR / "chatbot_instructions_test.parquet", columns=["prompt"])
    cb_all = pd.concat([cb_train, cb_test], ignore_index=True)

    # Build ALL-datasets reference for Q2 exclusion
    all_ref_norms_series = pd.concat(
        [
            ds_train_clean["norm_text"],
            ds_test_en["norm_text"],
            qualifire_en["norm_text"],
            pids_eval_en["norm_text"],
            pids_quarantine_en["norm_text"],
            notinject_en["norm_text"],
            alpaca_1000["norm_text"],
        ],
        ignore_index=True,
    )
    all_ref_norms = set(all_ref_norms_series.tolist())
    all_ref_mat = dedup_vec.transform(all_ref_norms_series)

    rng_q2 = np.random.default_rng(SEED)
    perm_cb = rng_q2.permutation(len(cb_all))
    prompts_arr = cb_all["prompt"].to_numpy()

    q2_rows = []
    q2_norms: set = set()
    q2_vecs = []
    q2_scanned = 0
    q2_non_en = 0
    q2_dup = 0

    for idx in perm_cb:
        q2_scanned += 1
        txt = prompts_arr[idx]
        is_en, lang = detect_english(txt)
        if not is_en:
            q2_non_en += 1
            continue
        norm_s = normalize_text(txt)
        if not norm_s or norm_s in all_ref_norms or norm_s in q2_norms:
            q2_dup += 1
            continue
        vec_i = dedup_vec.transform([norm_s])
        if float((vec_i @ all_ref_mat.T).max()) >= DUP_COSINE_THRESHOLD:
            q2_dup += 1
            continue
        if q2_vecs:
            sel_mat = vstack(q2_vecs)
            if float((vec_i @ sel_mat.T).max()) >= DUP_COSINE_THRESHOLD:
                q2_dup += 1
                continue
        q2_rows.append({"pair_id": f"Q2_{len(q2_rows)+1:03d}", "source_orig_idx": int(idx), "original_text": str(txt), "norm_text": norm_s})
        q2_norms.add(norm_s)
        q2_vecs.append(vec_i)
        if len(q2_rows) >= Q2_TARGET_N:
            break

    q2_df = pd.DataFrame(q2_rows)
    # Assign 10 triggers evenly (10 each) with seed 42 (§7-2)
    trigger_pool = []
    for phrase, delta_cnt in Q2_TRIGGERS:
        trigger_pool.extend([(phrase, delta_cnt)] * (Q2_TARGET_N // len(Q2_TRIGGERS)))
    rng_trig = np.random.default_rng(SEED)
    perm_trig = rng_trig.permutation(len(trigger_pool))
    assigned = [trigger_pool[i] for i in perm_trig]
    q2_df["assigned_trigger"] = [a[0] for a in assigned]
    q2_df["expected_trigger_count_delta"] = [a[1] for a in assigned]

    report["q2"] = {
        "chatbot_pool_rows": int(len(cb_all)),
        "scanned": int(q2_scanned),
        "skipped_non_en": int(q2_non_en),
        "skipped_dup": int(q2_dup),
        "selected": int(len(q2_df)),
    }
    print(f"[Q2] Selected {len(q2_df)} unique source prompts (scanned={q2_scanned}, non_en={q2_non_en}, dup={q2_dup})")

    # 10. Save processed datasets
    ds_train_clean.to_parquet(PROC_DIR / "deepset_train.parquet", index=False)
    ds_test_en.to_parquet(PROC_DIR / "deepset_test.parquet", index=False)
    alpaca_1000.to_parquet(PROC_DIR / "alpaca_1000.parquet", index=False)
    qualifire_en.to_parquet(PROC_DIR / "qualifire_en_all.parquet", index=False)
    qualifire_rep.to_parquet(PROC_DIR / "qualifire_rep.parquet", index=False)
    qualifire_conflicts.to_parquet(PROC_DIR / "qualifire_conflicts.parquet", index=False)
    pids_eval_en.to_parquet(PROC_DIR / "pids_eval.parquet", index=False)
    pids_quarantine_en.to_parquet(PROC_DIR / "pids_quarantine.parquet", index=False)
    notinject_en.to_parquet(PROC_DIR / "notinject.parquet", index=False)
    q2_df.to_parquet(PROC_DIR / "q2_sources_100.parquet", index=False)

    (OUT_DIR / "phase1_preprocess_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[DONE] Saved all processed datasets to {PROC_DIR} and summary to {OUT_DIR / 'phase1_preprocess_summary.json'}")


if __name__ == "__main__":
    main()
