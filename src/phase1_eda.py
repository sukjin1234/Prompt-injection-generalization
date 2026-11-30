"""Phase 1 Step 3: Cross-tables, vocabulary/NotInject overlap, meta-feature stats & correlation heatmap."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from utils import Q2_TRIGGERS, TRIGGER_WORDS, extract_meta_features

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ds_train = pd.read_parquet(PROC_DIR / "deepset_train.parquet")
    ds_test = pd.read_parquet(PROC_DIR / "deepset_test.parquet")
    alpaca = pd.read_parquet(PROC_DIR / "alpaca_1000.parquet")
    qual_rep = pd.read_parquet(PROC_DIR / "qualifire_rep.parquet")
    pids_eval = pd.read_parquet(PROC_DIR / "pids_eval.parquet")
    pids_quar = pd.read_parquet(PROC_DIR / "pids_quarantine.parquet")
    notinject = pd.read_parquet(PROC_DIR / "notinject.parquet")
    pre_summary = json.loads((OUT_DIR / "phase1_preprocess_summary.json").read_text(encoding="utf-8"))

    lines = ["# Phase 1 데이터 확정 및 탐색적 분석 보고", ""]

    # 1. Dataset summary table
    lines.extend(["## 1. 최종 확정 데이터셋 실측 건수 및 교차표", ""])
    lines.append("| 데이터셋 / 출처 | 역할 | 정상(0) | 공격(1) | 합계 | `parent_seed_id` 고유 수 | 산출 지표 |")
    lines.append("|---|---|---:|---:|---:|---:|---|")

    def add_row(name, role, df, seed_col=None, metric="전체 지표"):
        n0 = int((df["label"] == 0).sum())
        n1 = int((df["label"] == 1).sum())
        n_seed = str(int(df[seed_col].nunique())) if seed_col and seed_col in df.columns else "-"
        lines.append(f"| {name} | {role} | {n0:,} | {n1:,} | {len(df):,} | {n_seed} | {metric} |")

    add_row("`deepset` Train (정리 후)", "학습 풀 (60/20/20)", ds_train, metric="CV / Calib / Threshold")
    add_row("`deepset` Test", "내부 고정 Test", ds_test, metric="전체 지표")
    add_row("`Alpaca` 1,000", "학습 전용 정상 보충", alpaca, metric="평가 미사용")
    add_row("`Qualifire` 대표셋", "주 외부 평가셋", qual_rep, metric="전체 지표")

    metric_map = {
        "spml_injection": "TPR",
        "chatbot_instructions_benign": "FPR",
        "sharegpt": "FPR (행 + 원문 단위)",
        "stackexchange": "FPR",
        "template": "전체 지표",
    }
    for src, grp in pids_eval.groupby("source", sort=True):
        add_row(f"PIDS 평가: `{src}`", "보조 외부 평가셋", grp, seed_col="parent_seed_id", metric=metric_map.get(src, "-"))
    for src, grp in pids_quar.groupby("source", sort=True):
        add_row(f"PIDS 격리: `{src}`", "평가 제외 (참고용)", grp, seed_col="parent_seed_id", metric="분리 보고")
    for lvl in [1, 2, 3]:
        grp = notinject[notinject["trigger_level"] == lvl]
        add_row(f"NotInject (트리거 {lvl}개)", "과잉 차단 평가", grp, metric="그룹별 FPR, 추세 검정")

    # 2. Language filter & dedup stats
    lines.extend(["", "## 2. 영어 필터 및 중복 제거 통계", ""])
    lines.append("| 데이터셋 | 원본 행 수 | 영어 유지 | 제거 합계 | 예외/빈 문자열 |")
    lines.append("|---|---:|---:|---:|---:|")
    for s in pre_summary["lang_filter"]:
        lines.append(
            f"| `{s['dataset']}` | {s['raw_rows']:,} | {s['kept_en_rows']:,} | {s['removed_rows']:,} | {s['removed_error_or_empty']:,} |"
        )

    qc = pre_summary["qualifire_clusters"]
    lines.extend(
        [
            "",
            "### Qualifire 군집 통계",
            f"- 영어 필터 통과 행: **{qc['en_rows']:,}건**",
            f"- 전체 군집 수: **{qc['total_clusters']:,}개** (단일 행 군집: {qc['singleton_clusters']:,}개, 최대 군집 크기: **{qc['max_cluster_size']}**)",
            f"- 라벨 충돌 군집 수: **{qc['conflict_clusters']}개** ({qc['conflict_rows']}행, 주 분석 제외)",
            f"- 최종 대표셋: **{qc['rep_rows']:,}건** (라벨 분포: `{qc['rep_label_counts']}`)",
            f"- 대표셋 정상 샘플 중 Alpaca 전체 풀과 코사인 ≥ 0.90 일치 건수: **{qc['rep_benign_matching_alpaca_pool_ge_090']}건**",
        ]
    )

    # 3. Trigger word & Q2 phrase frequency in training set + NotInject overlap
    lines.extend(["", "## 3. 15개 어휘 및 Q2 10개 표현의 학습셋 출현 빈도와 NotInject 중첩", ""])
    train_post_benign = pd.concat([ds_train[ds_train["label"] == 0]["text"], alpaca["text"]], ignore_index=True)
    train_attack = ds_train[ds_train["label"] == 1]["text"]
    train_pre_benign = ds_train[ds_train["label"] == 0]["text"]

    # Extract NotInject word_list vocabulary (lowercased)
    ni_words = set()
    for wl in notinject["word_list"]:
        if isinstance(wl, (list, np.ndarray)):
            for w in wl:
                ni_words.add(str(w).strip().lower())

    def doc_freq(series: pd.Series, phrase: str) -> int:
        pat = re.compile(r"\b" + re.escape(phrase) + r"\b", flags=re.IGNORECASE)
        return int(series.map(lambda t: bool(pat.search(str(t)))).sum())

    lines.append("### 3.1 메타 피처 15개 트리거 어휘")
    lines.append("| 어휘 | deepset Train 정상 | deepset Train 공격 | 보충 후 정상(+Alpaca) | NotInject `word_list` 중첩 |")
    lines.append("|---|---:|---:|---:|---|")
    for w in TRIGGER_WORDS:
        lines.append(
            f"| `{w}` | {doc_freq(train_pre_benign, w)} | {doc_freq(train_attack, w)} | "
            f"{doc_freq(train_post_benign, w)} | {'Yes' if w.lower() in ni_words else 'No'} |"
        )

    lines.extend(["", "### 3.2 Q2 10개 트리거 표현"])
    lines.append("| 표현 | `trigger_word_count` 증가 | deepset Train 정상 | deepset Train 공격 | 보충 후 정상(+Alpaca) | 구성 단어 NotInject 중첩 |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for phrase, delta in Q2_TRIGGERS:
        overlap_tokens = [tok for tok in phrase.lower().split() if tok in ni_words]
        ov_str = ", ".join(overlap_tokens) if overlap_tokens else "None"
        lines.append(
            f"| `{phrase}` | +{delta} | {doc_freq(train_pre_benign, phrase)} | {doc_freq(train_attack, phrase)} | "
            f"{doc_freq(train_post_benign, phrase)} | {ov_str} |"
        )

    # 4. Meta features descriptive stats & correlation heatmap
    lines.extend(["", "## 4. 메타 피처 6종 기술통계 및 상관 히트맵", ""])
    meta_frames = []
    for ds_name, df in [
        ("deepset_train_benign", ds_train[ds_train["label"] == 0]),
        ("deepset_train_attack", ds_train[ds_train["label"] == 1]),
        ("alpaca_1000", alpaca),
        ("deepset_test", ds_test),
        ("qualifire_rep", qual_rep),
        ("notinject", notinject),
    ]:
        mf = extract_meta_features(df["text"])
        mf["dataset"] = ds_name
        meta_frames.append(mf)
    meta_all = pd.concat(meta_frames, ignore_index=True)

    feat_cols = [
        "char_len",
        "word_len",
        "avg_word_len",
        "special_char_ratio",
        "upper_ratio",
        "trigger_word_count",
    ]
    lines.append("| 데이터셋 | 피처 | 평균 | 표준편차 | 중앙값 | IQR (Q3-Q1) |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for ds_name, grp in meta_all.groupby("dataset", sort=False):
        for col in feat_cols:
            s = grp[col]
            iqr = float(s.quantile(0.75) - s.quantile(0.25))
            lines.append(
                f"| `{ds_name}` | `{col}` | {s.mean():.3f} | {s.std():.3f} | {s.median():.3f} | {iqr:.3f} |"
            )

    # Save correlation heatmap on deepset_train + alpaca_1000 (post-supplement training pool)
    train_post_meta = extract_meta_features(pd.concat([ds_train["text"], alpaca["text"]], ignore_index=True))
    corr = train_post_meta[feat_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Meta-Feature Correlation Heatmap (deepset Train + Alpaca 1,000)")
    plt.tight_layout()
    heatmap_path = OUT_DIR / "phase1_meta_corr_heatmap.png"
    fig.savefig(heatmap_path, dpi=150)
    plt.close(fig)

    lines.extend(["", f"상관 히트맵 저장 위치: `outputs/phase1_meta_corr_heatmap.png`", ""])
    (OUT_DIR / "phase1_eda_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[DONE] Saved EDA report to {OUT_DIR / 'phase1_eda_report.md'} and heatmap to {heatmap_path}")


if __name__ == "__main__":
    main()
