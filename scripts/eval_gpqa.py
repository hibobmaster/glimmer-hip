#!/usr/bin/env python3
"""
Suite E.3: Resumable GPQA Diamond (198 graduate-level science MCQ) benchmark.

Downloads and caches gpqa_diamond.jsonl under benchmarks/datasets/ (tries gated
Idavidrein/gpqa CSV using HF_TOKEN or ~/.cache/huggingface/token first, then falls
back automatically to fingertap/GPQA-Diamond).
Never prints, logs, or stores any token value.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data"
DATASETS_DIR = ROOT / "benchmarks" / "datasets"


def _read_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    return None


def load_or_download_gpqa() -> list[dict[str, Any]]:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATASETS_DIR / "gpqa_diamond.jsonl"
    if cache_path.exists():
        rows = [json.loads(line) for line in cache_path.read_text(encoding="utf-8").split("\n") if line.strip()]
        if len(rows) >= 198:
            return rows

    rows: list[dict[str, Any]] = []
    token = _read_hf_token()
    if token:
        try:
            url = "https://huggingface.co/datasets/Idavidrein/gpqa/resolve/main/gpqa_diamond.csv"
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                csv_text = resp.read().decode("utf-8")
            reader = csv.DictReader(io.StringIO(csv_text))
            for idx, r in enumerate(reader):
                rng = random.Random(202600 + idx)
                choices = [
                    (r["Correct Answer"].strip(), True),
                    (r["Incorrect Answer 1"].strip(), False),
                    (r["Incorrect Answer 2"].strip(), False),
                    (r["Incorrect Answer 3"].strip(), False),
                ]
                rng.shuffle(choices)
                letters = ["A", "B", "C", "D"]
                gold = ""
                fmt_choices = []
                for ltr, (txt, is_ok) in zip(letters, choices):
                    fmt_choices.append(f"{ltr}) {txt}")
                    if is_ok:
                        gold = ltr
                q_text = r["Question"].strip() + "\n\n" + "\n".join(fmt_choices)
                rows.append({
                    "idx": idx,
                    "domain": (r.get("High-level domain") or "unknown").strip(),
                    "question": q_text,
                    "gold": gold,
                    "source": "Idavidrein/gpqa",
                })
            print(f"Downloaded {len(rows)} GPQA Diamond items from Idavidrein/gpqa", flush=True)
        except Exception as e:
            print(f"Note: Idavidrein/gpqa CSV unavailable ({type(e).__name__}), falling back to fingertap/GPQA-Diamond", flush=True)

    if len(rows) < 198:
        rows = []
        offset = 0
        while offset < 198:
            length = min(100, 198 - offset)
            url = (
                "https://datasets-server.huggingface.co/rows?"
                f"dataset=fingertap%2FGPQA-Diamond&config=default&split=test&offset={offset}&length={length}"
            )
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=30) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            for item in obj.get("rows", []):
                r = item["row"]
                rows.append({
                    "idx": len(rows),
                    "domain": "science",
                    "question": r["question"].strip(),
                    "gold": r["answer"].strip().upper(),
                    "source": "fingertap/GPQA-Diamond",
                })
            offset += length
        print(f"Downloaded {len(rows)} GPQA Diamond items from fingertap/GPQA-Diamond", flush=True)

    cache_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return rows


def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    start = i
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start : i - 1].strip() if depth == 0 else None


def parse_mcq_letter(text: str) -> str | None:
    if not text:
        return None
    boxed = extract_boxed(text)
    if boxed:
        b = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\{([^{}]*)\}", r"\1", boxed).strip()
        m = re.search(r"\b([ABCD])\b", b.upper())
        if m:
            return m.group(1)
        if b and b[0].upper() in "ABCD":
            return b[0].upper()
    ms = re.findall(r"(?:final\s+answer|answer|option|choice)\s*(?:is|:|=)\s*\**\(?([ABCD])\)?\b",
                    text, flags=re.IGNORECASE)
    if ms:
        return ms[-1].upper()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        m = re.search(r"\b([ABCD])\b", lines[-1].upper())
        if m:
            return m.group(1)
    return None


def query_server(url: str, question: str, max_tokens: int, seed: int) -> dict[str, Any]:
    payload = {
        "model": "muse-glimmer-1.5-30b-fitq",
        "messages": [
            {
                "role": "user",
                "content": (
                    f"{question}\n\n"
                    "Think carefully and select the single best option (A, B, C, or D). "
                    "Put only the final letter inside \\boxed{}."
                ),
            }
        ],
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "reasoning_effort": "xhigh",
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
        "use_prefix_cache": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.loads(resp.read().decode("utf-8"))


def update_suite_e_summary(recs: list[dict[str, Any]]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sp = DATA_DIR / "suite_e_summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    n = max(1, len(recs))
    n_ok = sum(1 for r in recs if r["correct"])
    by_dom: dict[str, list[bool]] = {}
    for r in recs:
        by_dom.setdefault(r.get("domain", "unknown"), []).append(bool(r["correct"]))
    summary["gpqa_diamond"] = {
        "correct": n_ok,
        "total": len(recs),
        "accuracy_pct": round(100.0 * n_ok / n, 2),
        "by_domain": {
            d: {"correct": sum(v), "total": len(v), "accuracy_pct": round(100.0 * sum(v) / len(v), 2)}
            for d, v in sorted(by_dom.items())
        },
        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in recs) / n, 1),
        "mean_decode_tok_s": round(sum(r["decode_tok_per_sec"] for r in recs) / n, 2),
        "mean_tau": round(sum(r["avg_accept_len"] for r in recs) / n, 3),
        "total_wall_s": round(sum(r["elapsed_s"] for r in recs), 1),
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "reasoning_effort": "xhigh", "max_tokens": 24576},
    }
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18090/v1/chat/completions")
    ap.add_argument("--output", type=Path, default=DATA_DIR / "gpqa_diamond_results.jsonl")
    ap.add_argument("--max-tokens", type=int, default=24576)
    ap.add_argument("--limit", type=int, default=198)
    args = ap.parse_args()

    rows = load_or_download_gpqa()[: args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    done: dict[int, dict[str, Any]] = {}
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                r = json.loads(line)
                done[r["idx"]] = r

    print(f"GPQA Diamond: {len(rows)} questions ({len(done)} cached in {args.output})", flush=True)
    with args.output.open("a", encoding="utf-8") as out_f:
        for i, row in enumerate(rows):
            idx = row["idx"]
            if idx in done:
                continue
            t0 = time.monotonic()
            resp = query_server(args.url, row["question"], args.max_tokens, seed=202600 + i)
            elapsed = time.monotonic() - t0
            ch = resp["choices"][0]
            msg = ch["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            pred = parse_mcq_letter(content)
            if pred is None:
                pred = parse_mcq_letter(reasoning)
            ok = (pred == row["gold"])
            u = resp.get("usage") or {}
            tm = resp.get("timings") or {}
            rec = {
                "idx": idx,
                "domain": row.get("domain", "unknown"),
                "gold": row["gold"],
                "pred": pred,
                "correct": ok,
                "finish_reason": ch.get("finish_reason"),
                "completion_tokens": u.get("completion_tokens", 0),
                "decode_tok_per_sec": round(tm.get("decode_tok_per_sec", 0.0), 2),
                "avg_accept_len": round(tm.get("avg_accept_len", 0.0), 3),
                "elapsed_s": round(elapsed, 2),
            }
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            done[idx] = rec

            n_d = len(done)
            n_ok = sum(1 for r in done.values() if r["correct"])
            print(
                f"[{i+1:3d}/{len(rows)}] idx={idx:3d} ({rec['domain'][:12]:12s}) gold={row['gold']} "
                f"pred={str(pred):>4s} {'PASS' if ok else 'FAIL'} ({n_ok}/{n_d}={100*n_ok/n_d:.1f}%) | "
                f"toks={rec['completion_tokens']:5d} | {rec['decode_tok_per_sec']:5.1f} tok/s | {elapsed:.1f}s",
                flush=True,
            )

    recs = [done[r["idx"]] for r in rows if r["idx"] in done]
    update_suite_e_summary(recs)
    n_ok = sum(1 for r in recs if r["correct"])
    print(f"\n=== GPQA DIAMOND SUMMARY: {n_ok}/{len(recs)} ({100*n_ok/max(1,len(recs)):.2f}%) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
