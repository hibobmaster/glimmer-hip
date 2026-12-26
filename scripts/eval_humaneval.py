#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=2.0.0",
# ]
# ///
"""
Suite E.2: Resumable HumanEval & HumanEval+ (164 problems, sandboxed pass@1).

Downloads and caches:
  - evalplus/humanevalplus (164 plus tests)
  - openai/openai_humaneval (164 base tests)
into benchmarks/datasets/, then evaluates each candidate in an isolated subprocess
with RLIMIT_AS=2 GiB, RLIMIT_CPU=10, timeout=10, and PYTHONSAFEPATH=1.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data"
DATASETS_DIR = ROOT / "benchmarks" / "datasets"


def fetch_hf_rows(dataset: str, config: str, split: str, total: int = 164) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while offset < total:
        length = min(100, total - offset)
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={dataset.replace('/', '%2F')}&config={config}&split={split}&offset={offset}&length={length}"
        )
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=30) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        batch = [r["row"] for r in obj.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    return rows


def load_or_download_datasets() -> tuple[list[dict[str, Any]], dict[str, str]]:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    plus_path = DATASETS_DIR / "humaneval_plus.jsonl"
    base_path = DATASETS_DIR / "humaneval_base.jsonl"

    if not plus_path.exists():
        print("Downloading evalplus/humanevalplus (164 problems)...", flush=True)
        plus_rows = fetch_hf_rows("evalplus/humanevalplus", "default", "test", 164)
        plus_path.write_text("\n".join(json.dumps(r) for r in plus_rows) + "\n", encoding="utf-8")
    else:
        plus_rows = [json.loads(line) for line in plus_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    if not base_path.exists():
        print("Downloading openai/openai_humaneval (164 base tests)...", flush=True)
        base_rows = fetch_hf_rows("openai/openai_humaneval", "openai_humaneval", "test", 164)
        base_path.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")
    else:
        base_rows = [json.loads(line) for line in base_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    base_tests = {r["task_id"]: r["test"] for r in base_rows}
    return plus_rows, base_tests


def extract_python_solution(content: str, prompt: str, entry_point: str) -> str:
    # Prefer fenced python blocks containing `def <entry_point>`
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
    chosen = None
    for b in reversed(blocks):
        if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", b):
            chosen = b
            break
    if chosen is None and blocks:
        chosen = blocks[-1]

    # Collect import lines from the original prompt so helper types (List, Tuple, math, etc.) are available
    prompt_imports = []
    for ln in prompt.splitlines():
        s = ln.strip()
        if s.startswith("import ") or s.startswith("from "):
            prompt_imports.append(ln)
    header = "\n".join(prompt_imports) + ("\n\n" if prompt_imports else "")

    if chosen is not None:
        if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", chosen):
            # Strip prompt duplication if needed by prepending imports only
            return header + chosen.strip() + "\n"
        # Model returned function body inside fence
        body = chosen
        if not body.startswith((" ", "\t")):
            body = "\n".join("    " + ln if ln.strip() else "" for ln in body.splitlines())
        return prompt + "\n" + body + "\n"

    # Fallback: raw continuation or raw function definition without fences
    if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", content):
        return header + content.strip() + "\n"
    return prompt + "\n" + content + "\n"


def _limit_resources() -> None:
    # 2 GiB virtual address space cap & 10s CPU cap
    two_gib = 2 * 1024 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (two_gib, two_gib))
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))


def run_sandboxed_test(code: str, test_src: str, entry_point: str, timeout_s: float = 10.0) -> tuple[bool, str]:
    full_script = f"{code}\n\n{test_src}\n\ncheck({entry_point})\n"
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONSAFEPATH": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    with tempfile.TemporaryDirectory(prefix="he_sandbox_") as td:
        sp = Path(td) / "cand.py"
        sp.write_text(full_script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(sp)],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=_limit_resources,
            )
            if proc.returncode == 0:
                return True, "ok"
            err_tail = (proc.stderr or proc.stdout).strip().splitlines()
            last = err_tail[-1][:120] if err_tail else f"rc={proc.returncode}"
            return False, last
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as e:
            return False, f"exec_err:{type(e).__name__}"


def query_server(url: str, prompt: str, max_tokens: int, seed: int) -> dict[str, Any]:
    payload = {
        "model": "muse-glimmer-1.5-30b-fitq",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Complete the following Python function accurately. Return the complete, "
                    "self-contained Python code (including the function definition and any imports) "
                    "inside a single ```python ... ``` code block.\n\n"
                    f"```python\n{prompt}\n```"
                ),
            }
        ],
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "reasoning_effort": "high",
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
        "use_prefix_cache": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode("utf-8"))


def update_suite_e_summary(recs: list[dict[str, Any]]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sp = DATA_DIR / "suite_e_summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    n = max(1, len(recs))
    base_ok = sum(1 for r in recs if r["base_passed"])
    plus_ok = sum(1 for r in recs if r["plus_passed"])
    summary["humaneval"] = {
        "base_passed": base_ok,
        "plus_passed": plus_ok,
        "total": len(recs),
        "base_pass_at_1_pct": round(100.0 * base_ok / n, 2),
        "plus_pass_at_1_pct": round(100.0 * plus_ok / n, 2),
        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in recs) / n, 1),
        "mean_decode_tok_s": round(sum(r["decode_tok_per_sec"] for r in recs) / n, 2),
        "mean_tau": round(sum(r["avg_accept_len"] for r in recs) / n, 3),
        "total_wall_s": round(sum(r["elapsed_s"] for r in recs), 1),
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "reasoning_effort": "high", "max_tokens": 8192},
    }
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18090/v1/chat/completions")
    ap.add_argument("--output", type=Path, default=DATA_DIR / "humaneval_plus_results.jsonl")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=164)
    args = ap.parse_args()

    plus_rows, base_tests = load_or_download_datasets()
    plus_rows = plus_rows[: args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    done: dict[str, dict[str, Any]] = {}
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["task_id"]] = r

    print(f"HumanEval+: {len(plus_rows)} problems ({len(done)} cached in {args.output})", flush=True)
    with args.output.open("a", encoding="utf-8") as out_f:
        for i, row in enumerate(plus_rows):
            tid = row["task_id"]
            if tid in done:
                continue
            t0 = time.monotonic()
            resp = query_server(args.url, row["prompt"], args.max_tokens, seed=202600 + i)
            elapsed = time.monotonic() - t0
            ch = resp["choices"][0]
            content = (ch["message"].get("content") or "")
            sol = extract_python_solution(content, row["prompt"], row["entry_point"])

            base_ok, base_err = run_sandboxed_test(sol, base_tests[tid], row["entry_point"])
            plus_ok, plus_err = run_sandboxed_test(sol, row["test"], row["entry_point"]) if base_ok else (False, f"base_fail:{base_err}")

            u = resp.get("usage") or {}
            tm = resp.get("timings") or {}
            rec = {
                "task_id": tid,
                "entry_point": row["entry_point"],
                "base_passed": base_ok,
                "plus_passed": plus_ok,
                "error_type": "ok" if plus_ok else plus_err,
                "finish_reason": ch.get("finish_reason"),
                "completion_tokens": u.get("completion_tokens", 0),
                "decode_tok_per_sec": round(tm.get("decode_tok_per_sec", 0.0), 2),
                "avg_accept_len": round(tm.get("avg_accept_len", 0.0), 3),
                "elapsed_s": round(elapsed, 2),
            }
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            done[tid] = rec

            n_d = len(done)
            nb = sum(1 for r in done.values() if r["base_passed"])
            np_ok = sum(1 for r in done.values() if r["plus_passed"])
            print(
                f"[{i+1:3d}/{len(plus_rows)}] {tid:14s} base={'OK' if base_ok else 'NO'} "
                f"plus={'OK' if plus_ok else 'NO'} ({nb}/{n_d}={100*nb/n_d:.1f}% | "
                f"+={np_ok}/{n_d}={100*np_ok/n_d:.1f}%) | toks={rec['completion_tokens']:4d} | "
                f"{rec['decode_tok_per_sec']:5.1f} tok/s | {elapsed:.1f}s",
                flush=True,
            )

    recs = [done[r["task_id"]] for r in plus_rows if r["task_id"] in done]
    update_suite_e_summary(recs)
    nb = sum(1 for r in recs if r["base_passed"])
    np_ok = sum(1 for r in recs if r["plus_passed"])
    print(f"\n=== HUMANEVAL SUMMARY: Base={nb}/{len(recs)} ({100*nb/max(1,len(recs)):.2f}%) | "
          f"Plus={np_ok}/{len(recs)} ({100*np_ok/max(1,len(recs)):.2f}%) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
