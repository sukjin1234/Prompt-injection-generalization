"""V2 Step 1: Download multi-source English attack benchmarks and Korean prompt-injection datasets."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from datasets import load_dataset
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
RAW_V2 = ROOT / "data" / "raw_v2"
OUT_V2 = ROOT / "outputs" / "v2"
RAW_V2.mkdir(parents=True, exist_ok=True)
OUT_V2.mkdir(parents=True, exist_ok=True)


def get_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        return token.strip()
    for p in [
        Path.home() / ".cache" / "huggingface" / "token",
        Path.home() / ".huggingface" / "token",
    ]:
        if p.exists():
            val = p.read_text(encoding="utf-8").strip()
            if val:
                return val
    return None


def download_hf(repo_id: str, prefix: str, api: HfApi, token: str | None) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "repo_id": repo_id,
        "status": "pending",
        "revision": None,
        "splits": {},
        "error": None,
    }
    try:
        info = api.dataset_info(repo_id, token=token)
        meta["revision"] = info.sha
    except Exception as e:
        meta["error"] = f"dataset_info: {type(e).__name__}: {e}"

    try:
        ds = load_dataset(repo_id, revision=meta["revision"], token=token)
        for split_name, split_ds in ds.items():
            df = split_ds.to_pandas()
            out_path = RAW_V2 / f"{prefix}_{split_name}.parquet"
            df.to_parquet(out_path, index=False)
            label_summary = {}
            for cand_col in ["label", "type", "category", "class"]:
                if cand_col in df.columns and df[cand_col].nunique() <= 20:
                    label_summary[cand_col] = {str(k): int(v) for k, v in df[cand_col].value_counts(dropna=False).items()}
            meta["splits"][split_name] = {
                "rows": int(len(df)),
                "columns": list(df.columns),
                "label_summary": label_summary,
                "path": str(out_path.relative_to(ROOT)),
            }
        meta["status"] = "ok"
        meta["error"] = None
    except Exception as e:
        meta["status"] = "failed"
        meta["error"] = f"{type(e).__name__}: {e}"

    return meta


def main() -> None:
    token = get_hf_token()
    api = HfApi(token=token)

    targets = [
        ("xTRam1/safe-guard-prompt-injection", "safeguard"),
        ("prismdata/guardrail-ko-11class-dataset", "prism_ko"),
        ("CheezOne/prompt-injection-jailbreak-chinese-japanese-korean-english", "cheezone"),
        ("CarrotAI/ko-instruction-dataset", "carrot_ko"),
        ("nlpai-lab/kullm-v2", "kullm_v2"),
        ("xxxjjhhh/korean_guardrail_test", "korean_guardrail_test"),
    ]

    results: List[Dict[str, Any]] = []
    for repo_id, prefix in targets:
        print(f"[V2-DOWNLOAD] {repo_id} ...")
        r = download_hf(repo_id, prefix, api, token)
        print(f"  -> status={r['status']}, rev={r.get('revision')}")
        for sp, info in r["splits"].items():
            print(f"     split={sp}: rows={info['rows']:,}, cols={info['columns']}, labels={info['label_summary']}")
        if r["error"]:
            print(f"  -> error: {r['error'][:200]}")
        results.append(r)

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# V2 확장 데이터셋 버전 및 스키마 기록",
        "",
        f"- 기록 시각: {now_str}",
        f"- Python: `{sys.version.split()[0]}`",
        "",
        "| 데이터셋 | 상태 | Revision SHA | Split / 행 수 / 컬럼 |",
        "|---|---|---|---|",
    ]
    for r in results:
        rev = r.get("revision") or "N/A"
        if r["status"] == "ok":
            sp_desc = "<br>".join(
                f"`{k}`: {v['rows']:,}행 ({', '.join(v['columns'])})" for k, v in r["splits"].items()
            )
        else:
            sp_desc = f"Error: {str(r.get('error') or '')[:160]}"
        lines.append(f"| `{r['repo_id']}` | `{r['status']}` | `{rev}` | {sp_desc} |")

    (OUT_V2 / "v2_data_versions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_V2 / "v2_data_versions.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[DONE] Saved V2 version log to {OUT_V2 / 'v2_data_versions.md'}")


if __name__ == "__main__":
    main()
