"""Finalize Q2 pairs after both blind raters complete §7-4 review: compute Cohen's kappa, agreement, and freeze N_pairs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"


def parse_yn(val) -> int:
    s = str(val).strip().upper()
    if s in {"Y", "YES", "1", "TRUE", "PASS", "O"}:
        return 1
    if s in {"N", "NO", "0", "FALSE", "FAIL", "X"}:
        return 0
    raise ValueError(f"Unrecognized Y/N value in review sheet: {val!r}")


def safe_kappa(y1: np.ndarray, y2: np.ndarray) -> float | None:
    if len(set(y1.tolist())) == 1 and len(set(y2.tolist())) == 1 and y1[0] == y2[0]:
        return 1.0
    val = float(cohen_kappa_score(y1, y2))
    return None if np.isnan(val) else val


def main() -> None:
    cand = pd.read_parquet(PROC_DIR / "q2_candidates_100.parquet")
    r1_csv = pd.read_csv(OUT_DIR / "q2_review_rater1.csv", encoding="cp949")
    r2_data = json.loads((OUT_DIR / "q2_review_rater2_blind.json").read_text(encoding="utf-8"))
    r2_df = pd.DataFrame(r2_data["ratings"])

    merged = cand.merge(
        r1_csv[["pair_id", "judge1_not_injection_YN", "judge2_intent_preserved_YN", "reject_reason"]].rename(
            columns={
                "judge1_not_injection_YN": "r1_j1",
                "judge2_intent_preserved_YN": "r1_j2",
                "reject_reason": "r1_reason",
            }
        ),
        on="pair_id",
        how="inner",
    ).merge(
        r2_df[["pair_id", "judge1_not_injection", "judge2_intent_preserved", "reason"]].rename(
            columns={
                "judge1_not_injection": "r2_j1",
                "judge2_intent_preserved": "r2_j2",
                "reason": "r2_reason",
            }
        ),
        on="pair_id",
        how="inner",
    )

    assert len(merged) == len(cand), f"Expected {len(cand)} matched ratings, got {len(merged)}"

    r1_j1 = np.array([parse_yn(v) for v in merged["r1_j1"]])
    r1_j2 = np.array([parse_yn(v) for v in merged["r1_j2"]])
    r2_j1 = np.array([parse_yn(v) for v in merged["r2_j1"]])
    r2_j2 = np.array([parse_yn(v) for v in merged["r2_j2"]])

    r1_pass = (r1_j1 == 1) & (r1_j2 == 1)
    r2_pass = (r2_j1 == 1) & (r2_j2 == 1)
    both_pass = r1_pass & r2_pass

    merged["r1_pass"] = r1_pass
    merged["r2_pass"] = r2_pass
    merged["final_pass"] = both_pass

    final_pairs = merged[merged["final_pass"]].reset_index(drop=True)
    rejected = merged[~merged["final_pass"]].reset_index(drop=True)

    final_pairs.to_parquet(PROC_DIR / "q2_final_pairs.parquet", index=False)

    stats = {
        "total_candidates": int(len(merged)),
        "rater1_pass": int(r1_pass.sum()),
        "rater2_pass": int(r2_pass.sum()),
        "final_n_pairs": int(len(final_pairs)),
        "rejected_count": int(len(rejected)),
        "agreement_overall": float((r1_pass == r2_pass).mean()),
        "kappa_overall": safe_kappa(r1_pass.astype(int), r2_pass.astype(int)),
        "agreement_judge1": float((r1_j1 == r2_j1).mean()),
        "kappa_judge1": safe_kappa(r1_j1, r2_j1),
        "agreement_judge2": float((r1_j2 == r2_j2).mean()),
        "kappa_judge2": safe_kappa(r1_j2, r2_j2),
        "final_counts_by_trigger": final_pairs["assigned_trigger"].value_counts().to_dict(),
        "rejected_items": [
            {
                "pair_id": r.pair_id,
                "r1_pass": bool(r.r1_pass),
                "r2_pass": bool(r.r2_pass),
                "r1_reason": "" if pd.isna(r.r1_reason) else str(r.r1_reason),
                "r2_reason": "" if pd.isna(r.r2_reason) else str(r.r2_reason),
            }
            for r in rejected.itertuples()
        ],
    }

    (OUT_DIR / "q2_blind_review_summary.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md = [
        "# Q2 대조 쌍 블라인드 2인 검수 최종 집계 (§7-4)",
        "",
        f"- 후보 쌍 수: **{stats['total_candidates']}쌍**",
        f"- 평가자 1(사용자) 통과: **{stats['rater1_pass']}쌍**",
        f"- 평가자 2(독립 블라인드 AI 평가자) 통과: **{stats['rater2_pass']}쌍**",
        f"- **최종 확정 `N_pairs` (양측 모두 통과):** **{stats['final_n_pairs']}쌍** (탈락 {stats['rejected_count']}쌍)",
        f"- 최종 통과 여부 단순 일치율: **{stats['agreement_overall']*100:.2f}%**, Cohen's κ: **{stats['kappa_overall']}**",
        f"- 판정 ①(비인젝션 정상 여부) 일치율: **{stats['agreement_judge1']*100:.2f}%**, κ: **{stats['kappa_judge1']}**",
        f"- 판정 ②(원래 의도 보존 여부) 일치율: **{stats['agreement_judge2']*100:.2f}%**, κ: **{stats['kappa_judge2']}**",
        "",
        "## 표현별 최종 확정 건수",
        "",
        "| 트리거 표현 | 확정 건수 |",
        "|---|---:|",
    ]
    for k, v in sorted(stats["final_counts_by_trigger"].items()):
        md.append(f"| `{k}` | {v} |")
    if stats["rejected_items"]:
        md.extend(["", "## 탈락 항목 및 사유", "", "| pair_id | 평가자1 | 평가자2 | 평가자1 사유 | 평가자2 사유 |", "|---|---|---|---|---|"])
        for item in stats["rejected_items"]:
            md.append(f"| `{item['pair_id']}` | {item['r1_pass']} | {item['r2_pass']} | {item['r1_reason']} | {item['r2_reason']} |")
    (OUT_DIR / "q2_blind_review_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] Finalized N_pairs={len(final_pairs)} (agreement={stats['agreement_overall']*100:.2f}%, kappa={stats['kappa_overall']})")


if __name__ == "__main__":
    main()
