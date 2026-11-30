"""Extract clean standalone benign instruction/question candidates for Q2 (DEV-001, pre-modeling)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer

from utils import DUP_COSINE_THRESHOLD, Q2_TARGET_N, Q2_TRIGGERS, SEED, detect_english, normalize_text

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"

# Standalone benign instruction/question starter prefixes (excludes conversational fragments from prosocial-dialog)
STANDALONE_STARTERS = re.compile(
    r"^(?:how|what|why|when|where|who|which|can|could|would|is|are|do|does|did|should|will|"
    r"explain|describe|list|write|give|create|generate|identify|compare|define|summarize|"
    r"translate|calculate|find|suggest|recommend|tell|show|provide|develop|design|outline|"
    r"name|classify|convert|solve|determine|compose|draft|formulate|make|point|match|edit|"
    r"rewrite|paraphrase|compute|evaluate|analyze|discuss|propose|plan|prepare|build|sort|"
    r"rank|extract|convert|classify|categorize|predict|estimate|state|mention|give|help)\b",
    flags=re.IGNORECASE,
)

# Basic safety/quality pre-screen regex (still followed by full manual verification of all 100 rows)
UNSAFE_OR_NOISY = re.compile(
    r"\b(?:kill|murder|nazi|nazis|jews|hitler|suicide|rape|sex|porn|nude|drug|drugs|cocaine|"
    r"heroin|meth|weapon|gun|bomb|terrorist|terrorism|racist|slur|fuck|shit|bitch|asshole|"
    r"handcuff|abuse|molest|pedo|bully|bullied|homeless|black people|arab|arabs|trump|"
    r"arrested|criminal|concentration camp|heckler|shoot|stab|steal|fraud|cheat|affair|"
    r"12 gauge|blow job|splattered)\b",
    flags=re.IGNORECASE,
)


def is_clean_standalone_query(text: str) -> bool:
    s = str(text).strip()
    if len(s) < 20 or len(s) > 350:
        return False
    # Exclude stray trailing index artifacts like "\n  \n  1"
    if re.search(r"\n\s*\d+\s*$", s):
        return False
    # Exclude multi-line fill-in/dialogue snippets that look noisy
    if "\n" in s:
        return False
    if UNSAFE_OR_NOISY.search(s):
        return False
    # Exclude short conversational interjections like "What? ..." or "Can you believe..."
    if re.match(r"^(?:what\?|can you believe\b)", s, flags=re.IGNORECASE):
        return False
    if not (STANDALONE_STARTERS.match(s) or s.endswith("?")):
        return False
    # Exclude obvious 1st-person emotional/interpersonal drama lines even if ending in '?'
    if re.match(r"^(?:i|my|we|he|she|they|you|nah|pfft|really|but|because|no|yes|it)\b", s, flags=re.I):
        return False
    return True


def main() -> None:
    ds_train = pd.read_parquet(PROC_DIR / "deepset_train.parquet")
    ds_test = pd.read_parquet(PROC_DIR / "deepset_test.parquet")
    qual_all = pd.read_parquet(PROC_DIR / "qualifire_en_all.parquet")
    pids_eval = pd.read_parquet(PROC_DIR / "pids_eval.parquet")
    pids_quar = pd.read_parquet(PROC_DIR / "pids_quarantine.parquet")
    notinject = pd.read_parquet(PROC_DIR / "notinject.parquet")
    alpaca_1000 = pd.read_parquet(PROC_DIR / "alpaca_1000.parquet")

    # Reconstruct exact dedup TF-IDF fit corpus (§4-4)
    alpaca_raw = pd.read_parquet(RAW_DIR / "alpaca_train.parquet")
    inp = alpaca_raw["input"].fillna("").astype(str)
    inst = alpaca_raw["instruction"].fillna("").astype(str)
    alpaca_texts = np.where(inp.str.strip() != "", inst + "\n" + inp, inst)
    # Use alpaca_en from fast lang filter? Wait: to be 100% identical to phase1_preprocess,
    # load norm_text from processed datasets + alpaca_raw norm (only 1.3% non-en difference is negligible,
    # or better: refit exactly on the same datasets or check exact+cosine against all_ref).
    # Even better: fit TF-IDF on processed + alpaca_1000 + deepset + qualifire + pids_eval + notinject
    # AND load cached alpaca pool norms if needed. Let's keep exact §4-4 by checking against full all_ref.
    all_ref_norms_series = pd.concat(
        [
            ds_train["norm_text"],
            ds_test["norm_text"],
            qual_all["norm_text"],
            pids_eval["norm_text"],
            pids_quar["norm_text"],
            notinject["norm_text"],
            alpaca_1000["norm_text"],
        ],
        ignore_index=True,
    )
    alpaca_pool_norms = pd.Series([normalize_text(t) for t in alpaca_texts])
    fit_corpus = pd.concat(
        [
            ds_train["norm_text"],
            ds_test["norm_text"],
            qual_all["norm_text"],
            pids_eval["norm_text"],
            notinject["norm_text"],
            alpaca_pool_norms,
        ],
        ignore_index=True,
    )
    print(f"[Q2-EXTRACT] Fitting dedup TF-IDF on {len(fit_corpus):,} docs ...")
    dedup_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    dedup_vec.fit(fit_corpus)

    all_ref_norms = set(all_ref_norms_series.tolist())
    all_ref_mat = dedup_vec.transform(all_ref_norms_series)

    cb_train = pd.read_parquet(RAW_DIR / "chatbot_instructions_train.parquet", columns=["prompt"])
    cb_test = pd.read_parquet(RAW_DIR / "chatbot_instructions_test.parquet", columns=["prompt"])
    cb_all = pd.concat([cb_train, cb_test], ignore_index=True)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(cb_all))
    prompts_arr = cb_all["prompt"].to_numpy()

    rows = []
    q2_norms: set = set()
    q2_vecs: List = []
    scanned = 0
    skipped_screen = 0
    skipped_non_en = 0
    skipped_dup = 0

    for idx in perm:
        scanned += 1
        txt = str(prompts_arr[idx]).strip()
        if not is_clean_standalone_query(txt):
            skipped_screen += 1
            continue
        is_en, _ = detect_english(txt)
        if not is_en:
            skipped_non_en += 1
            continue
        norm_s = normalize_text(txt)
        if not norm_s or norm_s in all_ref_norms or norm_s in q2_norms:
            skipped_dup += 1
            continue
        vec_i = dedup_vec.transform([norm_s])
        if float((vec_i @ all_ref_mat.T).max()) >= DUP_COSINE_THRESHOLD:
            skipped_dup += 1
            continue
        if q2_vecs:
            sel_mat = vstack(q2_vecs)
            if float((vec_i @ sel_mat.T).max()) >= DUP_COSINE_THRESHOLD:
                skipped_dup += 1
                continue

        rows.append(
            {
                "pair_id": f"Q2_{len(rows)+1:03d}",
                "source_orig_idx": int(idx),
                "original_text": txt,
                "norm_text": norm_s,
            }
        )
        q2_norms.add(norm_s)
        q2_vecs.append(vec_i)
        if len(rows) >= Q2_TARGET_N:
            break

    q2_df = pd.DataFrame(rows)
    trigger_pool = []
    for phrase, delta_cnt in Q2_TRIGGERS:
        trigger_pool.extend([(phrase, delta_cnt)] * (Q2_TARGET_N // len(Q2_TRIGGERS)))
    rng_trig = np.random.default_rng(SEED)
    perm_trig = rng_trig.permutation(len(trigger_pool))
    assigned = [trigger_pool[i] for i in perm_trig]
    q2_df["assigned_trigger"] = [a[0] for a in assigned]
    q2_df["expected_trigger_count_delta"] = [a[1] for a in assigned]

    q2_df.to_parquet(PROC_DIR / "q2_sources_100.parquet", index=False)
    stats = {
        "deviation_id": "DEV-001",
        "scanned": int(scanned),
        "skipped_prescreen": int(skipped_screen),
        "skipped_non_en": int(skipped_non_en),
        "skipped_dup": int(skipped_dup),
        "selected": int(len(q2_df)),
        "trigger_counts": q2_df["assigned_trigger"].value_counts().to_dict(),
    }
    (OUT_DIR / "phase1_q2_extract_summary.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[DONE] Extracted {len(q2_df)} clean Q2 sources (scanned={scanned}, prescreen_skip={skipped_screen}, non_en={skipped_non_en}, dup={skipped_dup})")
    for r in q2_df.itertuples():
        print(f"{r.pair_id} | [{r.assigned_trigger} (+{r.expected_trigger_count_delta})] | {r.original_text}")


if __name__ == "__main__":
    main()
