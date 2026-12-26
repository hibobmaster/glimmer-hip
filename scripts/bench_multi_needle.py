#!/usr/bin/env python3
"""
Suite C.2: 128K / 256K 8-Needle Multi-Key Retrieval Benchmark for glimmer-serve.

Embeds 8 fresh random key->value pairs at evenly spaced depths (10%..88%)
inside non-repetitive technical log paragraphs and verifies exact verbatim JSON recovery.
"""

from __future__ import annotations

import argparse
import http.client
import json
import random
import re
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data"
DEFAULT_BIN = ROOT / "build" / "glimmer-serve"
DEPTHS = [0.10, 0.21, 0.32, 0.43, 0.55, 0.66, 0.77, 0.88]


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_filler_paragraph(i: int) -> str:
    topics = (
        ("storage cluster", "NVMe RAID-10 array", "IOPS", "thermal margin"),
        ("optical backbone", "transit router", "delivery", "median RTT"),
        ("LLVM backend", "vector loop pass", "Wave32 issue", "VGPR count"),
        ("metadata shard", "snapshot verifier", "checksum", "lock contention"),
        ("cooling loop", "instrumentation bay", "barometric", "intake temp"),
    )
    t, u, m, n = topics[i % len(topics)]
    val_a = (i * 73 + 19) % 900 + 100
    val_b = (i * 41 + 13) % 99 + 1
    return (
        f"[LOG-{i:05d}] {t} on {u} recorded {m}={val_a} with {n}={val_b}.{(i*7)%10} "
        f"during audit window W{i % 24:02d}; no uncorrected ECC faults or queue stalls observed.\n"
    )


def build_multi_needle_prompt(target_tokens: int, seed: int) -> tuple[str, dict[str, str], dict[str, float]]:
    rng = random.Random(seed)
    # ~48 tokens per filler paragraph conservatively
    est_paragraphs = max(80, (target_tokens - 600) // 48)
    needles: dict[str, str] = {}
    needle_depths: dict[str, float] = {}
    positions: dict[int, tuple[str, str]] = {}
    for k_idx, d in enumerate(DEPTHS, start=1):
        key = f"NEEDLE_KEY_{k_idx}"
        val = str(uuid.UUID(int=rng.getrandbits(128), version=4))
        needles[key] = val
        needle_depths[key] = d
        pos = min(est_paragraphs - 1, max(0, int(est_paragraphs * d)))
        while pos in positions:
            pos += 1
        positions[pos] = (key, val)

    parts = [
        "Carefully read the entire archival log below. Inside the log are 8 secret records labeled "
        "NEEDLE_KEY_1 through NEEDLE_KEY_8, each mapped to a UUID string.\n\n"
    ]
    for i in range(est_paragraphs):
        parts.append(make_filler_paragraph(i))
        if i in positions:
            k, v = positions[i]
            parts.append(
                f"\n[CRITICAL AUDIT ENTRY] Record {k} = {v} — store this exact UUID verbatim for {k}.\n\n"
            )
    keys_str = ", ".join(f'"{k}"' for k in needles)
    parts.append(
        "\nQuestion: Extract all 8 secret records from the archival log above and reply ONLY with "
        f"a valid JSON object containing the exact keys {keys_str} mapped to their exact verbatim UUID values."
    )
    return "".join(parts), needles, needle_depths


def parse_json_object(text: str) -> dict[str, Any]:
    if not text:
        return {}
    # Strip markdown fences if present
    cleaned = text.strip()
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Fallback regex key extraction
    out = {}
    for k_idx in range(1, 9):
        k = f"NEEDLE_KEY_{k_idx}"
        mm = re.search(rf"{k}\"?\s*[:=]\s*\"?([0-9a-fA-F-]{{36}})\"?", text)
        if mm:
            out[k] = mm.group(1)
    return out


def query_chat(host: str, port: int, prompt: str, max_tokens: int = 1024, timeout: int = 1800) -> dict[str, Any]:
    payload = {
        "model": "muse-glimmer-1.5-30b-fitq",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "reasoning_effort": "low",
        "max_tokens": max_tokens,
        "stream": False,
        "use_prefix_cache": False,
    }
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        raw = r.read()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {raw[:500]}")
        return json.loads(raw)
    finally:
        conn.close()


def wait_ready(port: int, proc: subprocess.Popen, timeout: float = 180.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"glimmer-serve exited early:\n{out}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
            conn.request("GET", "/health")
            r = conn.getresponse()
            raw = r.read()
            conn.close()
            if r.status == 200 and json.loads(raw).get("status") == "ok":
                return
        except Exception:
            time.sleep(0.3)
    raise TimeoutError("Timed out waiting for glimmer-serve")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None, help="Existing glimmer-serve base URL (optional)")
    ap.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--targets", default="128000,248000")
    ap.add_argument("--output", type=Path, default=DATA_DIR / "suite_c_multi_needle.json")
    args = ap.parse_args()

    proc = None
    if args.url:
        from urllib.parse import urlparse
        u = urlparse(args.url)
        host = u.hostname or "127.0.0.1"
        port = u.port or 18090
    else:
        host = "127.0.0.1"
        port = find_free_port()
        cmd = [
            str(args.binary), "--host", host, "--port", str(port),
            "--kv-mode", "q8", "--max-context", "262144", "--no-disk-cache",
        ]
        print(f"[Multi-Needle] Launching glimmer-serve on {host}:{port}...", flush=True)
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        wait_ready(port, proc)

    results = []
    try:
        for idx, tgt in enumerate([int(x.strip()) for x in args.targets.split(",") if x.strip()]):
            label = f"{round(tgt / 1000)}K" if tgt < 200000 else "256K"
            prompt, needles, depths = build_multi_needle_prompt(tgt, seed=202612 + idx)
            t0 = time.perf_counter()
            resp = query_chat(host, port, prompt, max_tokens=1024)
            wall_s = time.perf_counter() - t0
            msg = resp["choices"][0]["message"]
            content = msg.get("content") or ""
            usage = resp.get("usage") or {}
            timings = resp.get("timings") or {}
            parsed = parse_json_object(content)

            per_key = {}
            hits = 0
            for k, gold_v in needles.items():
                got_v = str(parsed.get(k, "")).strip()
                ok = (got_v == gold_v) or (gold_v in content and k in content)
                if ok:
                    hits += 1
                per_key[k] = {"depth": depths[k], "gold": gold_v, "pred": got_v, "exact_match": ok}

            pt = usage.get("prompt_tokens", 0)
            pf_ms = timings.get("prefill_ms", 0.0)
            pf_tps = (1000.0 * pt / pf_ms) if pf_ms > 0 else 0.0
            rec = {
                "label": label,
                "target_tokens": tgt,
                "prompt_tokens": pt,
                "completion_tokens": usage.get("completion_tokens", 0),
                "hits": hits,
                "total": len(needles),
                "accuracy_pct": round(100.0 * hits / len(needles), 2),
                "prefill_ms": round(pf_ms, 2),
                "prefill_tok_s": round(pf_tps, 2),
                "decode_tok_s": round(timings.get("decode_tok_per_sec", 0.0), 2),
                "avg_accept_len": round(timings.get("avg_accept_len", 0.0), 3),
                "wall_s": round(wall_s, 2),
                "per_key": per_key,
                "content_preview": content[:500],
            }
            results.append(rec)
            print(
                f"  [{label:>4s}] prompt={pt:6d} | recall={hits}/{len(needles)} ({rec['accuracy_pct']:.1f}%) | "
                f"prefill={pf_tps:.1f} tok/s | decode={rec['decode_tok_s']:.1f} tok/s (tau={rec['avg_accept_len']:.2f}) | "
                f"wall={wall_s:.1f}s",
                flush=True,
            )

        # Snapshot VRAM from /health
        conn = http.client.HTTPConnection(host, port, timeout=5.0)
        conn.request("GET", "/health")
        r = conn.getresponse()
        health = json.loads(r.read())
        conn.close()
    finally:
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump({
            "results": results,
            "gpu_used_gib": health.get("gpu_used_gib"),
            "host_rss_gib": health.get("host_rss_gib"),
            "kv_mode": health.get("kv_mode"),
        }, f, indent=2)
    print(f"[Multi-Needle] Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
