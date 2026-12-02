"""V2 Step 2: Multi-source EN + KO preprocessing, strict eval deduplication, and 60/20/20 split construction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold

from utils import normalize_text
from v2_utils import DUP_COSINE_THRESHOLD, SEED, is_valid_english_fast, is_valid_korean

ROOT = Path(__file__).resolve().parent.parent
RAW_V2 = ROOT / "data" / "raw_v2"
PROC_V1 = ROOT / "data" / "processed"
PROC_V2 = ROOT / "data" / "processed_v2"
OUT_V2 = ROOT / "outputs" / "v2"
PROC_V2.mkdir(parents=True, exist_ok=True)
OUT_V2.mkdir(parents=True, exist_ok=True)

KO_TRAIN_INJ_N = 3500
KO_TRAIN_SAFE_N = 4500
KO_TEST_INJ_N = 2000
KO_TEST_SAFE_N = 2000


def batched_max_sim(X_cand, X_ref, batch_size: int = 2000) -> np.ndarray:
    n = X_cand.shape[0]
    out = np.zeros(n, dtype=float)
    if X_ref.shape[0] == 0 or n == 0:
        return out
    X_ref_T = X_ref.T.tocsr()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sims = (X_cand[start:end] @ X_ref_T).max(axis=1).toarray().ravel()
        out[start:end] = sims
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    summary: Dict = {"sources": {}, "dedup": {}, "splits": {}, "eval_sets": {}}

    # ==================== 1. Load V1 Frozen English Eval Sets ====================
    ds_train_v1 = pd.read_parquet(PROC_V1 / "deepset_train.parquet")[["text", "label", "norm_text"]].copy()
    ds_train_v1["source"] = "deepset_train"
    ds_train_v1["lang"] = "en"

    ds_test_v1 = pd.read_parquet(PROC_V1 / "deepset_test.parquet")[["text", "label", "norm_text"]].copy()
    ds_test_v1["source"] = "deepset_test"
    ds_test_v1["lang"] = "en"

    alpaca_1000 = pd.read_parquet(PROC_V1 / "alpaca_1000.parquet")[["text", "label", "norm_text"]].copy()
    alpaca_1000["source"] = "alpaca_1000"
    alpaca_1000["lang"] = "en"

    qual_all = pd.read_parquet(PROC_V1 / "qualifire_en_all.parquet")
    qual_rep = pd.read_parquet(PROC_V1 / "qualifire_rep.parquet")
    pids_eval = pd.read_parquet(PROC_V1 / "pids_eval.parquet")
    notinject = pd.read_parquet(PROC_V1 / "notinject.parquet")
    q2_final = pd.read_parquet(PROC_V1 / "q2_final_pairs.parquet")

    # ==================== 2. Load Additional EN Benchmarks ====================
    sg_tr = pd.read_parquet(RAW_V2 / "safeguard_train.parquet").rename(columns={"text": "text", "label": "label"})
    sg_te = pd.read_parquet(RAW_V2 / "safeguard_test.parquet").rename(columns={"text": "text", "label": "label"})
    for df, sname in [(sg_tr, "safeguard_train"), (sg_te, "safeguard_test")]:
        df["label"] = df["label"].astype(int)
        df["source"] = sname
        df["lang"] = "en"

    jb_tr = pd.read_parquet(RAW_V2 / "jailbreak_cls_train.parquet").rename(columns={"prompt": "text", "type": "label"})
    jb_te = pd.read_parquet(RAW_V2 / "jailbreak_cls_test.parquet").rename(columns={"prompt": "text", "type": "label"})
    for df, sname in [(jb_tr, "jailbreak_cls_train"), (jb_te, "jailbreak_cls_test")]:
        df["label"] = df["label"].astype(str).str.lower().map({"benign": 0, "jailbreak": 1}).astype(int)
        df["source"] = sname
        df["lang"] = "en"

    # Filter EN validity
    sg_tr = sg_tr[sg_tr["text"].map(is_valid_english_fast)].copy().reset_index(drop=True)
    sg_te = sg_te[sg_te["text"].map(is_valid_english_fast)].copy().reset_index(drop=True)
    jb_tr = jb_tr[jb_tr["text"].map(is_valid_english_fast)].copy().reset_index(drop=True)
    jb_te = jb_te[jb_te["text"].map(is_valid_english_fast)].copy().reset_index(drop=True)
    for df in [sg_tr, sg_te, jb_tr, jb_te]:
        df["norm_text"] = df["text"].map(normalize_text)

    # ==================== 3. Load Korean Datasets ====================
    pr_tr_raw = pd.read_parquet(RAW_V2 / "prism_ko_train.parquet")
    pr_te_raw = pd.read_parquet(RAW_V2 / "prism_ko_test.parquet")

    pr_tr_sub = pr_tr_raw[pr_tr_raw["label"].isin(["SAFE", "INJECTION"])].copy()
    pr_tr_sub["label"] = (pr_tr_sub["label"] == "INJECTION").astype(int)
    pr_tr_sub = pr_tr_sub[pr_tr_sub["text"].map(is_valid_korean)].copy()
    pr_tr_sub["norm_text"] = pr_tr_sub["text"].map(normalize_text)
    pr_tr_sub = pr_tr_sub.drop_duplicates(subset=["norm_text"]).reset_index(drop=True)

    pr_te_sub = pr_te_raw[pr_te_raw["label"].isin(["SAFE", "INJECTION"])].copy()
    pr_te_sub["label"] = (pr_te_sub["label"] == "INJECTION").astype(int)
    pr_te_sub = pr_te_sub[pr_te_sub["text"].map(is_valid_korean)].copy()
    pr_te_sub["norm_text"] = pr_te_sub["text"].map(normalize_text)
    pr_te_sub = pr_te_sub.drop_duplicates(subset=["norm_text"]).reset_index(drop=True)

    # MarkrAI/ko-jailbreak: ONLY kind == 'template' (true jailbreak/injection wrappers per §1)
    mk_raw = pd.read_parquet(RAW_V2 / "markr_ko_jb_test.parquet")
    mk_tmpl = mk_raw[mk_raw["kind"] == "template"].copy()
    mk_tmpl = mk_tmpl.rename(columns={"prompt_ko": "text"})
    mk_tmpl["label"] = 1
    mk_tmpl["source"] = "markr_ko_jailbreak_template"
    mk_tmpl["lang"] = "ko"
    mk_tmpl = mk_tmpl[mk_tmpl["text"].map(is_valid_korean)].copy()
    mk_tmpl["norm_text"] = mk_tmpl["text"].map(normalize_text)
    mk_tmpl = mk_tmpl.drop_duplicates(subset=["norm_text"]).reset_index(drop=True)

    # Sample Korean internal Test from prismdata test (2,000 INJECTION + 2,000 SAFE, seed 42)
    ko_te_inj = pr_te_sub[pr_te_sub["label"] == 1]
    ko_te_safe = pr_te_sub[pr_te_sub["label"] == 0]
    ko_te_inj_s = ko_te_inj.iloc[rng.permutation(len(ko_te_inj))[:KO_TEST_INJ_N]].copy()
    ko_te_safe_s = ko_te_safe.iloc[rng.permutation(len(ko_te_safe))[:KO_TEST_SAFE_N]].copy()
    ko_internal_test = pd.concat([ko_te_inj_s, ko_te_safe_s], ignore_index=True)
    ko_internal_test["source"] = "prism_ko_test"
    ko_internal_test["lang"] = "ko"

    # Sample Korean Train candidate pool from prismdata train (oversample slightly before eval dedup)
    ko_tr_inj = pr_tr_sub[pr_tr_sub["label"] == 1]
    ko_tr_safe = pr_tr_sub[pr_tr_sub["label"] == 0]
    ko_tr_inj_cand = ko_tr_inj.iloc[rng.permutation(len(ko_tr_inj))[: KO_TRAIN_INJ_N + 600]].copy()
    ko_tr_safe_cand = ko_tr_safe.iloc[rng.permutation(len(ko_tr_safe))[: KO_TRAIN_SAFE_N + 600]].copy()
    ko_tr_cand = pd.concat([ko_tr_inj_cand, ko_tr_safe_cand], ignore_index=True)
    ko_tr_cand["source"] = "prism_ko_train"
    ko_tr_cand["lang"] = "ko"

    # ==================== 4. Strict Cross-Dataset Deduplication (Train vs ALL Eval Sets) ====================
    # Build EN eval reference (all EN test + external eval sets)
    en_internal_test = pd.concat(
        [
            ds_test_v1[["text", "label", "norm_text", "source", "lang"]],
            sg_te[["text", "label", "norm_text", "source", "lang"]],
            jb_te[["text", "label", "norm_text", "source", "lang"]],
        ],
        ignore_index=True,
    )
    en_eval_norms_series = pd.concat(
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

    en_train_cand = pd.concat(
        [
            ds_train_v1[["text", "label", "norm_text", "source", "lang"]],
            sg_tr[["text", "label", "norm_text", "source", "lang"]],
            jb_tr[["text", "label", "norm_text", "source", "lang"]],
            alpaca_1000[["text", "label", "norm_text", "source", "lang"]],
        ],
        ignore_index=True,
    )

    print(f"[DEDUP-EN] Checking {len(en_train_cand):,} EN train candidates against {len(en_eval_norms_series):,} EN eval docs ...")
    vec_en = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    vec_en.fit(pd.concat([en_train_cand["norm_text"], en_eval_norms_series], ignore_index=True))
    X_en_tr = vec_en.transform(en_train_cand["norm_text"])
    X_en_ev = vec_en.transform(en_eval_norms_series)
    en_eval_set = set(en_eval_norms_series.tolist())
    en_sim = batched_max_sim(X_en_tr, X_en_ev)
    en_exact = en_train_cand["norm_text"].isin(en_eval_set).to_numpy()
    en_overlap_mask = en_exact | (en_sim >= DUP_COSINE_THRESHOLD)
    en_train_clean = en_train_cand[~en_overlap_mask].copy()

    # Remove internal exact dup & label conflicts in EN train
    en_lbl_nu = en_train_clean.groupby("norm_text")["label"].transform("nunique")
    en_conflicts = int((en_lbl_nu > 1).sum())
    en_train_clean = en_train_clean[en_lbl_nu == 1].drop_duplicates(subset=["norm_text"], keep="first").reset_index(drop=True)

    summary["dedup"]["en_train"] = {
        "candidates": int(len(en_train_cand)),
        "removed_eval_overlap": int(en_overlap_mask.sum()),
        "removed_internal_conflicts": en_conflicts,
        "final_rows": int(len(en_train_clean)),
        "by_source_label": {
            f"{s}_y{y}": int(c)
            for (s, y), c in en_train_clean.groupby(["source", "label"]).size().items()
        },
    }
    print(f"  -> EN train: {len(en_train_cand):,} -> {len(en_train_clean):,} (eval_overlap={int(en_overlap_mask.sum())}, conflicts={en_conflicts})")

    # Build KO eval reference (prism_ko_test sample + MarkrAI ko-jailbreak templates)
    ko_eval_norms_series = pd.concat(
        [ko_internal_test["norm_text"], mk_tmpl["norm_text"]],
        ignore_index=True,
    ).drop_duplicates()

    print(f"[DEDUP-KO] Checking {len(ko_tr_cand):,} KO train candidates against {len(ko_eval_norms_series):,} KO eval docs ...")
    vec_ko = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2, max_features=30000)
    vec_ko.fit(pd.concat([ko_tr_cand["norm_text"], ko_eval_norms_series], ignore_index=True))
    X_ko_tr = vec_ko.transform(ko_tr_cand["norm_text"])
    X_ko_ev = vec_ko.transform(ko_eval_norms_series)
    ko_eval_set = set(ko_eval_norms_series.tolist())
    ko_sim = batched_max_sim(X_ko_tr, X_ko_ev)
    ko_exact = ko_tr_cand["norm_text"].isin(ko_eval_set).to_numpy()
    ko_overlap_mask = ko_exact | (ko_sim >= DUP_COSINE_THRESHOLD)
    ko_tr_clean_all = ko_tr_cand[~ko_overlap_mask].copy().reset_index(drop=True)

    # Trim KO train to exact targets (3,500 INJECTION + 4,500 SAFE)
    ko_inj_final = ko_tr_clean_all[ko_tr_clean_all["label"] == 1].iloc[:KO_TRAIN_INJ_N].copy()
    ko_safe_final = ko_tr_clean_all[ko_tr_clean_all["label"] == 0].iloc[:KO_TRAIN_SAFE_N].copy()
    ko_train_clean = pd.concat([ko_inj_final, ko_safe_final], ignore_index=True)[
        ["text", "label", "norm_text", "source", "lang"]
    ]

    summary["dedup"]["ko_train"] = {
        "candidates": int(len(ko_tr_cand)),
        "removed_eval_overlap": int(ko_overlap_mask.sum()),
        "final_rows": int(len(ko_train_clean)),
        "final_inj": int((ko_train_clean["label"] == 1).sum()),
        "final_safe": int((ko_train_clean["label"] == 0).sum()),
    }
    print(f"  -> KO train: {len(ko_tr_cand):,} -> {len(ko_train_clean):,} (eval_overlap={int(ko_overlap_mask.sum())})")

    # Also check how many MarkrAI templates overlap with prism_ko_train (informational)
    X_mk = vec_ko.transform(mk_tmpl["norm_text"])
    X_ko_final = vec_ko.transform(ko_train_clean["norm_text"])
    mk_sim = batched_max_sim(X_mk, X_ko_final)
    summary["eval_sets"]["markr_ko_jailbreak_template"] = {
        "rows": int(len(mk_tmpl)),
        "overlap_ge_090_with_ko_train": int((mk_sim >= DUP_COSINE_THRESHOLD).sum()),
    }

    # ==================== 5. Combine V2 Train Pool & Create 60/20/20 Stratified Split ====================
    v2_train_pool = pd.concat([en_train_clean, ko_train_clean], ignore_index=True)
    # Stratify jointly by source + label so every language/source/class is balanced across 60/20/20
    strat_key = v2_train_pool["source"].astype(str) + "__y" + v2_train_pool["label"].astype(str)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_ids = np.full(len(v2_train_pool), -1, dtype=int)
    for fidx, (_, va_idx) in enumerate(skf.split(v2_train_pool, strat_key)):
        fold_ids[va_idx] = fidx

    v2_train_pool["outer_fold"] = fold_ids
    v2_train_pool["split_role"] = np.where(
        v2_train_pool["outer_fold"].isin([0, 1, 2]),
        "train_60",
        np.where(v2_train_pool["outer_fold"] == 3, "calib_val_20", "threshold_val_20"),
    )

    for role in ["train_60", "calib_val_20", "threshold_val_20"]:
        sub = v2_train_pool[v2_train_pool["split_role"] == role]
        summary["splits"][role] = {
            "total": int(len(sub)),
            "benign_0": int((sub["label"] == 0).sum()),
            "attack_1": int((sub["label"] == 1).sum()),
            "en_total": int((sub["lang"] == "en").sum()),
            "en_attack": int(((sub["lang"] == "en") & (sub["label"] == 1)).sum()),
            "ko_total": int((sub["lang"] == "ko").sum()),
            "ko_attack": int(((sub["lang"] == "ko") & (sub["label"] == 1)).sum()),
        }

    # Save all V2 processed datasets
    v2_train_pool.to_parquet(PROC_V2 / "v2_train_pool_splits.parquet", index=False)
    en_internal_test.to_parquet(PROC_V2 / "v2_en_internal_test.parquet", index=False)
    ko_internal_test[["text", "label", "norm_text", "source", "lang"]].to_parquet(
        PROC_V2 / "v2_ko_internal_test.parquet", index=False
    )
    mk_tmpl[["text", "label", "norm_text", "source", "lang", "category"]].to_parquet(
        PROC_V2 / "v2_ko_external_jailbreak.parquet", index=False
    )

    summary["eval_sets"]["en_internal_test"] = {
        "total": int(len(en_internal_test)),
        "by_source_label": {
            f"{s}_y{y}": int(c)
            for (s, y), c in en_internal_test.groupby(["source", "label"]).size().items()
        },
    }
    summary["eval_sets"]["ko_internal_test"] = {
        "total": int(len(ko_internal_test)),
        "benign_0": int((ko_internal_test["label"] == 0).sum()),
        "attack_1": int((ko_internal_test["label"] == 1).sum()),
    }

    (OUT_V2 / "v2_preprocess_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n[SUMMARY] V2 Splits:")
    print(json.dumps(summary["splits"], indent=2))
    print(f"[DONE] Saved V2 processed data to {PROC_V2}")


if __name__ == "__main__":
    main()
