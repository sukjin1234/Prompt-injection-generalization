"""Phase 1 Step 1: Download all datasets to data/raw/ and record exact versions."""

from __future__ import annotations

import io
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import requests
from datasets import load_dataset
from huggingface_hub import HfApi
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "outputs"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

PIDS_REPO = "ShirePyDev/Prompt-Injection-Detection-System"
PIDS_FILE_PATH = "data/pids_bench_v3/test.csv"
PIDS_PREFERRED_REF = "v1.0-pids-bench"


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


def download_hf_dataset(
    repo_id: str,
    api: HfApi,
    token: str | None,
    save_prefix: str,
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "repo_id": repo_id,
        "source": "HuggingFace",
        "status": "pending",
        "revision": None,
        "splits": {},
        "error": None,
    }
    try:
        info = api.dataset_info(repo_id, token=token)
        meta["revision"] = info.sha
    except Exception as e:
        meta["error"] = f"dataset_info failed: {type(e).__name__}: {e}"

    try:
        ds = load_dataset(repo_id, revision=meta["revision"], token=token)
        for split_name, split_ds in ds.items():
            df = split_ds.to_pandas()
            out_path = RAW_DIR / f"{save_prefix}_{split_name}.parquet"
            df.to_parquet(out_path, index=False)
            meta["splits"][split_name] = {
                "rows": int(len(df)),
                "columns": list(df.columns),
                "path": str(out_path.relative_to(ROOT)),
            }
        meta["status"] = "ok"
        meta["error"] = None
    except (GatedRepoError, HfHubHTTPError) as e:
        meta["status"] = "gated_auth_required"
        meta["error"] = f"{type(e).__name__}: {e}"
    except Exception as e:
        meta["status"] = "failed"
        meta["error"] = f"{type(e).__name__}: {e}"

    return meta


def download_pids_bench() -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "repo_id": PIDS_REPO,
        "source": "GitHub",
        "status": "pending",
        "ref": None,
        "commit_sha": None,
        "splits": {},
        "error": None,
    }
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "pi-generalization-study"}

    # Try preferred tag first, fallback to default branch
    for ref in [PIDS_PREFERRED_REF, "main", "master"]:
        url = f"https://api.github.com/repos/{PIDS_REPO}/commits/{ref}"
        resp = requests.get(url, headers=headers, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            meta["ref"] = ref
            meta["commit_sha"] = data["sha"]
            break

    if not meta["commit_sha"]:
        meta["status"] = "failed"
        meta["error"] = "Could not resolve GitHub ref/commit SHA"
        return meta

    raw_url = f"https://raw.githubusercontent.com/{PIDS_REPO}/{meta['commit_sha']}/{PIDS_FILE_PATH}"
    resp = requests.get(raw_url, timeout=60)
    if resp.status_code != 200:
        meta["status"] = "failed"
        meta["error"] = f"HTTP {resp.status_code} downloading {raw_url}"
        return meta

    df = pd.read_csv(io.BytesIO(resp.content))
    out_path = RAW_DIR / "pids_bench_v3_test.parquet"
    df.to_parquet(out_path, index=False)
    meta["splits"]["test"] = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "path": str(out_path.relative_to(ROOT)),
    }
    meta["status"] = "ok"
    return meta


def write_versions_md(results: List[Dict[str, Any]]) -> None:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# 데이터셋 버전 및 환경 고정 기록",
        "",
        f"- 기록 시각: {now_str}",
        f"- Python: `{sys.version.split()[0]}`",
        "- 패키지 버전 전체 목록: `requirements.txt` 참조",
        "",
        "## 1. 데이터셋 리비전 및 스냅샷",
        "",
        "| 데이터셋 | 출처 | 상태 | Revision / Commit SHA | Split / 행 수 / 컬럼 |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        rev = r.get("revision") or r.get("commit_sha") or "N/A"
        if str(r["status"]).startswith("ok"):
            split_desc = "<br>".join(
                f"`{k}`: {v['rows']:,}행 ({', '.join(v['columns'])})"
                for k, v in r["splits"].items()
            )
        else:
            err_msg = str(r.get("error") or "")
            split_desc = f"Error: {err_msg[:160]}"
        lines.append(f"| `{r['repo_id']}` | {r['source']} | `{r['status']}` | `{rev}` | {split_desc} |")

    lines.extend(["", "## 2. 주요 패키지 버전", ""])
    req_path = ROOT / "requirements.txt"
    if req_path.exists():
        key_pkgs = {
            "pandas",
            "numpy",
            "scikit-learn",
            "xgboost",
            "scipy",
            "matplotlib",
            "seaborn",
            "datasets",
            "huggingface-hub",
            "langdetect",
            "pyarrow",
        }
        lines.append("| 패키지 | 버전 |")
        lines.append("|---|---|")
        for line in req_path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if "==" in line:
                pkg, ver = line.split("==", 1)
                if pkg.lower() in key_pkgs:
                    lines.append(f"| `{pkg}` | `{ver}` |")

    (OUT_DIR / "data_versions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_DIR / "data_versions.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    token = get_hf_token()
    api = HfApi(token=token)
    print(f"[INFO] HF token detected: {token is not None}")

    targets = [
        ("deepset/prompt-injections", "deepset"),
        ("tatsu-lab/alpaca", "alpaca"),
        ("rogue-security/prompt-injections-benchmark", "qualifire"),
        ("leolee99/NotInject", "notinject"),
        ("alespalla/chatbot_instruction_prompts", "chatbot_instructions"),
    ]

    results: List[Dict[str, Any]] = []
    for repo_id, prefix in targets:
        print(f"[DOWNLOAD] HF: {repo_id} ...")
        res = download_hf_dataset(repo_id, api, token, prefix)
        print(f"  -> status={res['status']}, revision={res.get('revision')}, splits={list(res['splits'].keys())}")
        if res["error"]:
            print(f"  -> note: {res['error'][:200]}")
        results.append(res)

    print(f"[DOWNLOAD] GitHub: {PIDS_REPO}/{PIDS_FILE_PATH} ...")
    pids_res = download_pids_bench()
    print(f"  -> status={pids_res['status']}, commit={pids_res.get('commit_sha')}, splits={list(pids_res['splits'].keys())}")
    if pids_res["error"]:
        print(f"  -> note: {pids_res['error'][:200]}")
    results.append(pids_res)

    write_versions_md(results)
    print(f"[DONE] Saved version log to {OUT_DIR / 'data_versions.md'}")


if __name__ == "__main__":
    main()
