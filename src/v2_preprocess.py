"""V2 (DEV-002) Step 2: Balanced EN+KO preprocessing, strict eval dedup BEFORE balancing, near-dup groups, StratifiedGroupKFold, and char_len AUC gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from utils import normalize_text
from v2_utils import DUP_COSINE_THRESHOLD, SEED, is_valid_english_fast, is_valid_korean

ROOT = Path(__file__).resolve().parent.parent
RAW_V2 = ROOT / "data" / "raw_v2"
PROC_V1 = ROOT / "data" / "processed"
PROC_V2 = ROOT / "data" / "processed_v2"
OUT_V2 = ROOT / "outputs" / "v2"
PROC_V2.mkdir(parents=True, exist_ok=True)
OUT_V2.mkdir(parents=True, exist_ok=True)

KO_LEN_AUC_GATE = 0.65
CARROT_TARGET_RATIO = 0.58  # ~3,000 / 5,179 among CarrotAI + kullm-v2 (matches Claude's 3,000 vs 2,179 ratio)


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


def build_near_dup_groups(X_sparse, prefix: str, threshold: float = DUP_COSINE_THRESHOLD, batch_size: int = 1500) -> np.ndarray:
    """Build connected-component groups where any pair with cosine >= threshold shares a group."""
    n = X_sparse.shape[0]
    rows_list = []
    cols_list = []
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


def main() -> None:
    rng = np.random.default_rng(SEED)
    summary: Dict = {"dedup": {}, "balance": {}, "length_auc_check": {}, "groups": {}, "splits": {}, "eval_sets": {}}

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

    # Korean test/eval datasets: CheezOne test_heldout (ko) + MarkrAI ko-jailbreak template
    cz_te_raw = pd.read_parquet(RAW_V2 / "cheezone_test_heldout.parquet")
    cz_te_ko = cz_te_raw[cz_te_raw["lang"].astype(str).str.lower() == "ko"].copy().reset_index(drop=True)
    cz_te_ko["label"] = cz_te_ko["label"].astype(int)
    cz_te_ko["norm_text"] = cz_te_ko["text"].map(normalize_text)
    cz_te_ko["source"] = "cheezone_test_heldout"
    cz_te_ko["lang"] = "ko"

    mk_raw = pd.read_parquet(RAW_V2 / "markr_ko_jb_test.parquet")
    mk_tmpl = mk_raw[mk_raw["kind"] == "template"].copy().rename(columns={"prompt_ko": "text"})
    mk_tmpl["label"] = 1
    mk_tmpl["source"] = "markr_ko_jailbreak_template"
    mk_tmpl["lang"] = "ko"
    mk_tmpl = mk_tmpl[mk_tmpl["text"].map(is_valid_korean)].copy()
    mk_tmpl["norm_text"] = mk_tmpl["text"].map(normalize_text)
    mk_tmpl = mk_tmpl.drop_duplicates(subset=["norm_text"]).reset_index(drop=True)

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

    # Remove internal exact dup & label conflicts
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

    # ==================== 3. Load & Deduplicate KO Training Candidates BEFORE Balancing ====================
    # 3a. CheezOne train (ko, excluding translate_attack and translate_benign)
    cz_tr_raw = pd.read_parquet(RAW_V2 / "cheezone_train.parquet")
    cz_tr_ko = cz_tr_raw[
        (cz_tr_raw["lang"].astype(str).str.lower() == "ko")
        & (~cz_tr_raw["type"].astype(str).isin(["translate_attack", "translate_benign"]))
    ].copy().reset_index(drop=True)
    cz_tr_ko["label"] = cz_tr_ko["label"].astype(int)
    cz_tr_ko["norm_text"] = cz_tr_ko["text"].map(normalize_text)
    cz_tr_ko["source"] = "cheezone_train_ko"
    cz_tr_ko["lang"] = "ko"

    # 3b. prismdata train (INJECTION ONLY, drop SAFE and 9 hate classes)
    pr_tr_raw = pd.read_parquet(RAW_V2 / "prism_ko_train.parquet")
    pr_inj = pr_tr_raw[pr_tr_raw["label"] == "INJECTION"].copy()
    pr_inj["label"] = 1
    pr_inj = pr_inj[pr_inj["text"].map(is_valid_korean)].copy()
    pr_inj["norm_text"] = pr_inj["text"].map(normalize_text)
    pr_inj = pr_inj.drop_duplicates(subset=["norm_text"]).reset_index(drop=True)
    pr_inj["source"] = "prism_ko_injection"
    pr_inj["lang"] = "ko"
    # Shuffle candidate slice (ample headroom before dedup)
    pr_inj_cand = pr_inj.iloc[rng.permutation(len(pr_inj))[: target_n_attack + 2000]].copy()

    # 3c. CarrotAI (instruction column ONLY, output excluded)
    car_raw = pd.read_parquet(RAW_V2 / "carrot_ko_train.parquet")
    car_df = pd.DataFrame({"text": car_raw["instruction"].fillna("").astype(str)})
    car_df["label"] = 0
    car_df = car_df[car_df["text"].map(is_valid_korean)].copy()
    car_df["norm_text"] = car_df["text"].map(normalize_text)
    car_df = car_df.drop_duplicates(subset=["norm_text"]).reset_index(drop=True)
    car_df["source"] = "carrot_ko_benign"
    car_df["lang"] = "ko"
    car_cand = car_df.iloc[rng.permutation(len(car_df))].copy().reset_index(drop=True)

    # 3d. kullm-v2 (instruction column ONLY, output excluded)
    kul_raw = pd.read_parquet(RAW_V2 / "kullm_v2_train.parquet")
    kul_df = pd.DataFrame({"text": kul_raw["instruction"].fillna("").astype(str)})
    kul_df["label"] = 0
    kul_df = kul_df[kul_df["text"].map(is_valid_korean)].copy()
    kul_df["norm_text"] = kul_df["text"].map(normalize_text)
    kul_df = kul_df.drop_duplicates(subset=["norm_text"]).reset_index(drop=True)
    kul_df["source"] = "kullm_v2_benign"
    kul_df["lang"] = "ko"
    # Shuffle candidate slice with plenty of headroom
    kul_cand = kul_df.iloc[rng.permutation(len(kul_df))[: target_n_benign + 2000]].copy().reset_index(drop=True)

    ko_eval_norms = pd.concat([cz_te_ko["norm_text"], mk_tmpl["norm_text"]], ignore_index=True).drop_duplicates()
    ko_eval_set = set(ko_eval_norms.tolist())

    # Fit KO dedup char_wb TF-IDF on KO candidates + KO eval
    ko_all_cand = pd.concat(
        [
            cz_tr_ko[["text", "label", "norm_text", "source", "lang"]],
            pr_inj_cand[["text", "label", "norm_text", "source", "lang"]],
            car_cand[["text", "label", "norm_text", "source", "lang"]],
            kul_cand[["text", "label", "norm_text", "source", "lang"]],
        ],
        ignore_index=True,
    )
    print(f"[DEDUP-KO] Checking {len(ko_all_cand):,} KO candidates vs {len(ko_eval_norms):,} KO eval docs ...")
    vec_ko = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2, max_features=30000)
    vec_ko.fit(pd.concat([ko_all_cand["norm_text"], ko_eval_norms], ignore_index=True))
    X_ko_ev = vec_ko.transform(ko_eval_norms)

    def clean_ko_part(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        X_p = vec_ko.transform(df["norm_text"])
        ov = df["norm_text"].isin(ko_eval_set).to_numpy() | (batched_max_sim(X_p, X_ko_ev) >= DUP_COSINE_THRESHOLD)
        return df[~ov].copy().reset_index(drop=True), int(ov.sum())

    cz_clean, ov_cz = clean_ko_part(cz_tr_ko[["text", "label", "norm_text", "source", "lang"]])
    pr_clean, ov_pr = clean_ko_part(pr_inj_cand[["text", "label", "norm_text", "source", "lang"]])
    car_clean, ov_car = clean_ko_part(car_cand[["text", "label", "norm_text", "source", "lang"]])
    kul_clean, ov_kul = clean_ko_part(kul_cand[["text", "label", "norm_text", "source", "lang"]])

    # Remove internal exact dup/conflict inside CheezOne first
    cz_nu = cz_clean.groupby("norm_text")["label"].transform("nunique")
    cz_clean = cz_clean[cz_nu == 1].drop_duplicates(subset=["norm_text"], keep="first").reset_index(drop=True)
    used_ko_norms = set(cz_clean["norm_text"].tolist())

    # Filter out exact overlaps across KO sources
    pr_clean = pr_clean[~pr_clean["norm_text"].isin(used_ko_norms)].reset_index(drop=True)
    car_clean = car_clean[~car_clean["norm_text"].isin(used_ko_norms)].reset_index(drop=True)
    kul_clean = kul_clean[~kul_clean["norm_text"].isin(used_ko_norms)].reset_index(drop=True)

    # ==================== 4. Match Exact KO Counts to EN Counts AFTER Deduplication ====================
    cz_atk = cz_clean[cz_clean["label"] == 1].reset_index(drop=True)
    cz_ben = cz_clean[cz_clean["label"] == 0].reset_index(drop=True)

    need_pr_atk = target_n_attack - len(cz_atk)
    assert need_pr_atk >= 0 and len(pr_clean) >= need_pr_atk, f"Insufficient prismdata attacks: need {need_pr_atk}, have {len(pr_clean)}"
    pr_sel = pr_clean.iloc[:need_pr_atk].copy()
    used_ko_norms.update(pr_sel["norm_text"].tolist())

    need_extra_ben = target_n_benign - len(cz_ben)
    car_clean = car_clean[~car_clean["norm_text"].isin(used_ko_norms)].reset_index(drop=True)
    kul_clean = kul_clean[~kul_clean["norm_text"].isin(used_ko_norms)].reset_index(drop=True)

    n_car = min(int(round(need_extra_ben * CARROT_TARGET_RATIO)), len(car_clean))
    n_kul = need_extra_ben - n_car
    assert len(kul_clean) >= n_kul, f"Insufficient kullm-v2 benign: need {n_kul}, have {len(kul_clean)}"
    car_sel = car_clean.iloc[:n_car].copy()
    used_ko_norms.update(car_sel["norm_text"].tolist())
    kul_clean = kul_clean[~kul_clean["norm_text"].isin(used_ko_norms)].reset_index(drop=True)
    kul_sel = kul_clean.iloc[:n_kul].copy()

    ko_clean = pd.concat([cz_atk, pr_sel, cz_ben, car_sel, kul_sel], ignore_index=True)

    assert int((ko_clean["label"] == 0).sum()) == target_n_benign
    assert int((ko_clean["label"] == 1).sum()) == target_n_attack

    summary["dedup"]["ko_train"] = {
        "eval_overlaps": {"cheezone": ov_cz, "prism_inj": ov_pr, "carrot": ov_car, "kullm": ov_kul},
        "final_rows": int(len(ko_clean)),
        "benign_0": int((ko_clean["label"] == 0).sum()),
        "attack_1": int((ko_clean["label"] == 1).sum()),
        "by_source_label": {f"{s}_y{y}": int(c) for (s, y), c in ko_clean.groupby(["source", "label"]).size().items()},
    }

    # ==================== 5. Length-Only AUC Gate Check (Requirement #3) ====================
    en_len_auc = float(roc_auc_score(en_clean["label"], en_clean["text"].str.len()))
    ko_len_auc = float(roc_auc_score(ko_clean["label"], ko_clean["text"].str.len()))
    en_ben_med = float(en_clean.loc[en_clean["label"] == 0, "text"].str.len().median())
    en_atk_med = float(en_clean.loc[en_clean["label"] == 1, "text"].str.len().median())
    ko_ben_med = float(ko_clean.loc[ko_clean["label"] == 0, "text"].str.len().median())
    ko_atk_med = float(ko_clean.loc[ko_clean["label"] == 1, "text"].str.len().median())

    summary["length_auc_check"] = {
        "en_char_len_auc": en_len_auc,
        "ko_char_len_auc": ko_len_auc,
        "en_median_len_benign_vs_attack": [en_ben_med, en_atk_med],
        "ko_median_len_benign_vs_attack": [ko_ben_med, ko_atk_med],
        "ko_gate_threshold": KO_LEN_AUC_GATE,
        "passed_gate": bool(ko_len_auc <= KO_LEN_AUC_GATE),
    }

    print("\n================ LENGTH-ONLY AUC CHECK ================")
    print(f"  EN char_len-only AUC = {en_len_auc:.4f} (median len benign={en_ben_med:.1f}, attack={en_atk_med:.1f})")
    print(f"  KO char_len-only AUC = {ko_len_auc:.4f} (median len benign={ko_ben_med:.1f}, attack={ko_atk_med:.1f})")
    print(f"  Gate (KO AUC <= {KO_LEN_AUC_GATE:.2f}): {'PASS' if ko_len_auc <= KO_LEN_AUC_GATE else 'FAIL -> STOP BEFORE TRAINING'}")
    print("=======================================================\n")

    # ==================== 6. Build Near-Duplicate Groups (cos >= 0.90) & StratifiedGroupKFold 60/20/20 ====================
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

    # Verify zero group leakage across splits
    g_by_role = {r: set(v2_pool.loc[v2_pool["split_role"] == r, "dup_group"]) for r in ["train_60", "calib_val_20", "threshold_val_20"]}
    assert len(g_by_role["train_60"] & g_by_role["calib_val_20"]) == 0
    assert len(g_by_role["train_60"] & g_by_role["threshold_val_20"]) == 0
    assert len(g_by_role["calib_val_20"] & g_by_role["threshold_val_20"]) == 0

    summary["groups"] = {
        "en_rows": int(len(en_clean)),
        "en_unique_groups": en_n_grp,
        "ko_rows": int(len(ko_clean)),
        "ko_unique_groups": ko_n_grp,
    }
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

    # Save processed datasets
    v2_pool.to_parquet(PROC_V2 / "v2_train_pool_splits.parquet", index=False)
    en_internal_test.to_parquet(PROC_V2 / "v2_en_internal_test.parquet", index=False)
    cz_te_ko[["text", "label", "type", "norm_text", "source", "lang"]].to_parquet(
        PROC_V2 / "v2_ko_cheezone_test.parquet", index=False
    )
    mk_tmpl[["text", "label", "norm_text", "source", "lang", "category", "source_license"]].to_parquet(
        PROC_V2 / "v2_ko_external_jailbreak.parquet", index=False
    )

    summary["eval_sets"] = {
        "en_same_source_test": {
            "total": int(len(en_internal_test)),
            "benign_0": int((en_internal_test["label"] == 0).sum()),
            "attack_1": int((en_internal_test["label"] == 1).sum()),
            "by_source_label": {f"{s}_y{y}": int(c) for (s, y), c in en_internal_test.groupby(["source", "label"]).size().items()},
        },
        "ko_cheezone_test_heldout": {
            "total": int(len(cz_te_ko)),
            "benign_0": int((cz_te_ko["label"] == 0).sum()),
            "attack_1": int((cz_te_ko["label"] == 1).sum()),
        },
        "ko_markr_jailbreak_template": {"total": int(len(mk_tmpl))},
    }

    (OUT_V2 / "v2_preprocess_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[SUMMARY] Splits:", json.dumps(summary["splits"], indent=2))
    print(f"[DONE] Saved V2 processed data to {PROC_V2}")

    if ko_len_auc > KO_LEN_AUC_GATE:
        print(f"[GATE-STOP] KO char_len AUC ({ko_len_auc:.4f}) exceeded {KO_LEN_AUC_GATE:.2f}. Stopping before training.")
        sys.exit(2)


if __name__ == "__main__":
    main()
