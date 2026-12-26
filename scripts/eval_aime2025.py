#!/usr/bin/env python3
"""
Suite E.1: Resumable 30-problem AIME 2025 benchmark for glimmer-serve.

Uses official Muse-Glimmer-1.5 sampling settings:
  temperature=1.0, top_p=0.95, top_k=64, reasoning_effort="xhigh", max_tokens=32768
  use_prefix_cache=false (independent cold measurement per problem).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data"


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
    if depth == 0:
        return text[start : i - 1].strip()
    return None


def parse_aime_int(text: str) -> int | None:
    if not text:
        return None
    cand = extract_boxed(text)
    if cand is not None:
        m = re.findall(r"-?\d+", cand.replace(",", ""))
        if m:
            try:
                return int(m[-1])
            except ValueError:
                pass
    for pat in [
        r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\$?\\?boxed\{?\s*(\d{1,3})\s*\}?\$?",
        r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\*{0,2}(\d{1,3})\*{0,2}",
    ]:
        ms = re.findall(pat, text, flags=re.IGNORECASE)
        if ms:
            return int(ms[-1])
    nums = re.findall(r"\b(\d{1,3})\b", text)
    if nums:
        return int(nums[-1])
    return None


def query_server(url: str, problem: str, max_tokens: int, seed: int) -> dict:
    payload = {
        "model": "muse-glimmer-1.5-30b-fitq",
        "messages": [
            {
                "role": "user",
                "content": (
                    f"{problem}\n\n"
                    "Solve this AIME problem carefully. The answer is an integer from 0 to 999. "
                    "Put your final integer answer inside \\boxed{}."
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


def update_suite_e_summary(recs: list[dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sp = DATA_DIR / "suite_e_summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    n_ok = sum(1 for r in recs if r["correct"])
    tot_toks = sum(r["completion_tokens"] for r in recs)
    tot_time = sum(r["elapsed_s"] for r in recs)
    summary["aime_2025"] = {
        "correct": n_ok,
        "total": len(recs),
        "accuracy_pct": round(100.0 * n_ok / max(1, len(recs)), 2),
        "total_completion_tokens": tot_toks,
        "mean_completion_tokens": round(tot_toks / max(1, len(recs)), 1),
        "mean_decode_tok_s": round(sum(r["decode_tok_per_sec"] for r in recs) / max(1, len(recs)), 2),
        "mean_tau": round(sum(r["avg_accept_len"] for r in recs) / max(1, len(recs)), 3),
        "peak_decode_tok_s": round(max((r["decode_tok_per_sec"] for r in recs), default=0.0), 2),
        "peak_tau": round(max((r["avg_accept_len"] for r in recs), default=0.0), 3),
        "total_wall_s": round(tot_time, 1),
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "reasoning_effort": "xhigh", "max_tokens": 32768},
    }
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=ROOT / "benchmarks" / "aime_2025_hf.json")
    ap.add_argument("--output", type=Path, default=DATA_DIR / "aime_2025_results.jsonl")
    ap.add_argument("--url", default="http://127.0.0.1:18090/v1/chat/completions")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--limit", type=int, default=30)
    args = ap.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.dataset.open("r", encoding="utf-8") as f:
        problems = [r["row"] for r in json.load(f)["rows"]][: args.limit]

    done: dict[int, dict] = {}
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["problem_idx"]] = rec

    print(f"AIME 2025: {len(problems)} problems ({len(done)} cached in {args.output})", flush=True)
    with args.output.open("a", encoding="utf-8") as out_f:
        for i, p in enumerate(problems):
            pidx = p["problem_idx"]
            gold = int(str(p["answer"]).strip())
            if pidx in done:
                rec = done[pidx]
                print(
                    f"[{i+1:2d}/{len(problems)}] idx={pidx:2d} (cached) gold={gold:3d} "
                    f"pred={str(rec['pred']):>4s} {'PASS' if rec['correct'] else 'FAIL'} "
                    f"toks={rec['completion_tokens']} tok/s={rec['decode_tok_per_sec']:.1f}",
                    flush=True,
                )
                continue

            t0 = time.monotonic()
            resp = query_server(args.url, p["problem"], args.max_tokens, seed=202600 + i)
            elapsed = time.monotonic() - t0
            ch = resp["choices"][0]
            msg = ch["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            pred = parse_aime_int(content)
            if pred is None:
                pred = parse_aime_int(reasoning)
            correct = (pred == gold)
            u = resp.get("usage") or {}
            tm = resp.get("timings") or {}
            rec = {
                "problem_idx": pidx,
                "problem_type": p.get("problem_type", []),
                "gold": gold,
                "pred": pred,
                "correct": correct,
                "finish_reason": ch.get("finish_reason"),
                "prompt_tokens": u.get("prompt_tokens", 0),
                "completion_tokens": u.get("completion_tokens", 0),
                "prefill_ms": round(tm.get("prefill_ms", 0.0), 2),
                "decode_ms": round(tm.get("decode_ms", 0.0), 2),
                "elapsed_s": round(elapsed, 2),
                "decode_tok_per_sec": round(tm.get("decode_tok_per_sec", 0.0), 2),
                "avg_accept_len": round(tm.get("avg_accept_len", 0.0), 3),
                "content_tail": content[-400:],
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            done[pidx] = rec

            n_done = len(done)
            n_ok = sum(1 for r in done.values() if r["correct"])
            print(
                f"[{i+1:2d}/{len(problems)}] idx={pidx:2d} gold={gold:3d} pred={str(pred):>4s} "
                f"{'PASS' if correct else 'FAIL'} ({n_ok}/{n_done}={100*n_ok/n_done:.1f}%) | "
                f"toks={rec['completion_tokens']:5d} | {rec['decode_tok_per_sec']:5.1f} tok/s | "
                f"tau={rec['avg_accept_len']:.2f} | {elapsed:.1f}s | {rec['finish_reason']}",
                flush=True,
            )

    recs = [done[p["problem_idx"]] for p in problems if p["problem_idx"] in done]
    update_suite_e_summary(recs)
    n_ok = sum(1 for r in recs if r["correct"])
    tot_toks = sum(r["completion_tokens"] for r in recs)
    avg_tps = sum(r["decode_tok_per_sec"] for r in recs) / max(1, len(recs))
    avg_tau = sum(r["avg_accept_len"] for r in recs) / max(1, len(recs))
    print(f"\n=== AIME 2025 SUMMARY: {n_ok}/{len(recs)} ({100*n_ok/max(1,len(recs)):.2f}%) | "
          f"{tot_toks} toks | {avg_tps:.2f} tok/s | tau={avg_tau:.2f} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
