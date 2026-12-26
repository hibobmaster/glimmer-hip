#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pillow>=11.0.0",
# ]
# ///
"""
Suite B: 3-Tier Multi-Turn & Multi-Session Agent Prefix-Cache TTFT Benchmark.

Measures on live glimmer-serve:
  1. Cold Prefill (use_prefix_cache=false) at 16K / 64K / 128K / ~244K
  2. Tier-0 (0 ms VRAM) via /v1/responses + previous_response_id continuity
  3. Tier-1 (~3 ms Host RAM, thinking stripped) via stateless /v1/chat/completions
  4. Tier-2 (NVMe SSD) under --prefix-cache-slots 1:
       (a) Multi-session Session A -> Session B -> Session A eviction switch
       (b) Cross-restart cold-RAM NVMe SSD recovery (single server restart recovers A1..A4)
  5. Multimodal image turn reuse & cross-protocol parity across:
       /v1/chat/completions, /v1/responses, and /v1/messages
"""

from __future__ import annotations

import argparse
import base64
import csv
import http.client
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data"
DEFAULT_BIN = ROOT / "build" / "glimmer-serve"
DEFAULT_CACHE_DIR = ROOT / "build" / "bench_prefix_cache_nvme"


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_code_repo_context(tag: str, target_tokens: int) -> str:
    """Deterministic ~target_tokens technical coding-agent context (measured ~85.8 tok/block)."""
    blocks = [
        f"# Repository Snapshot: service-{tag}\n"
        f"You are auditing the distributed storage engine `{tag}`. Review the subsystem telemetry logs below.\n\n"
    ]
    n_blocks = max(16, int(round(target_tokens / 86.0)))
    modules = ("wal", "raft", "compactor", "pagecache", "router", "scheduler", "index", "metrics")
    for i in range(n_blocks):
        mod = modules[(i + sum(ord(c) for c in tag)) % len(modules)]
        p50 = (i * 37 + 11) % 85 + 2
        p99 = p50 + (i * 53 + 7) % 140 + 5
        err = (i * 19) % 17
        blocks.append(
            f"## [{tag}/{mod}] shard_{i:04d}\n"
            f"fn handle_{mod}_{i}(ctx: &mut Ctx, req_id: u64) -> Result<Stats, Err> {{ "
            f"// p50={p50}ms p99={p99}ms retries={err}\n"
            f"    ctx.record_span(\"{mod}.{i}\", req_id, {p50}); Ok(Stats::new({p50}, {p99}, {err})) }}\n"
        )
    return "".join(blocks)


def make_diagram_png_data_uri(size: int = 1024) -> str:
    img = Image.new("RGB", (size, size), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    # Draw crisp geometric chart bars & labels (deterministic visual content)
    colors = [(37, 99, 235), (16, 185, 129), (245, 158, 11), (239, 68, 68)]
    heights = [220, 480, 640, 390]
    margin = 120
    bar_w = 130
    gap = 60
    base_y = size - 140
    draw.line([(margin - 20, base_y), (size - margin + 20, base_y)], fill=(15, 23, 42), width=4)
    draw.line([(margin - 20, 140), (margin - 20, base_y)], fill=(15, 23, 42), width=4)
    for idx, (h, col) in enumerate(zip(heights, colors)):
        x0 = margin + 30 + idx * (bar_w + gap)
        x1 = x0 + bar_w
        y0 = base_y - h
        draw.rectangle([x0, y0, x1, base_y], fill=col, outline=(15, 23, 42), width=3)
    draw.ellipse([size - 260, 80, size - 80, 260], fill=(124, 58, 237), outline=(15, 23, 42), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}", b64


class GlimmerServer:
    def __init__(self, binary: Path, cache_dir: Path, slots: int = 1, disk_gb: float = 32.0,
                 max_context: int = 262144, kv_mode: str = "q8"):
        self.port = find_free_port()
        cmd = [
            str(binary),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--kv-mode", kv_mode,
            "--max-context", str(max_context),
            "--prefix-cache-slots", str(slots),
            "--disk-cache-dir", str(cache_dir),
            "--disk-cache-gb", str(disk_gb),
            "--effort", "low",
        ]
        self.proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        self._wait_ready()

    def _wait_ready(self, timeout: float = 180.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                out = self.proc.stdout.read() if self.proc.stdout else ""
                raise RuntimeError(f"glimmer-serve exited early ({self.proc.returncode}):\n{out}")
            try:
                h = self.get_json("/health", timeout=2.0)
                if h.get("status") == "ok":
                    return
            except Exception:
                time.sleep(0.3)
        raise TimeoutError("Timed out waiting for glimmer-serve /health")

    def get_json(self, path: str, timeout: float = 30.0) -> dict[str, Any]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request("GET", path)
            r = conn.getresponse()
            raw = r.read()
            if r.status != 200:
                raise RuntimeError(f"GET {path} -> {r.status}: {raw[:300]}")
            return json.loads(raw)
        finally:
            conn.close()

    def post_json(self, path: str, payload: dict[str, Any], timeout: float = 900.0) -> tuple[dict[str, Any], float]:
        body = json.dumps(payload).encode("utf-8")
        t0 = time.perf_counter()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            raw = r.read()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if r.status != 200:
                raise RuntimeError(f"POST {path} -> {r.status}: {raw[:500]}")
            return json.loads(raw), elapsed_ms
        finally:
            conn.close()

    def post_sse(self, path: str, payload: dict[str, Any], timeout: float = 900.0) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        t0 = time.perf_counter()
        t_first = None
        events = []
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            if r.status != 200:
                err = r.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"POST SSE {path} -> {r.status}: {err[:500]}")

            cur_event = ""
            while True:
                line_b = r.readline()
                if not line_b:
                    break
                line = line_b.decode("utf-8", errors="replace").rstrip("\r\n")
                if line.startswith("event:"):
                    cur_event = line[6:].strip()
                elif line.startswith("data:"):
                    data_s = line[5:].strip()
                    if data_s == "[DONE]":
                        break
                    if not data_s:
                        continue
                    obj = json.loads(data_s)
                    if t_first is None:
                        # Record TTFT on first text/reasoning delta OR first non-empty token event
                        if path == "/v1/chat/completions":
                            chs = obj.get("choices") or []
                            if chs:
                                d = chs[0].get("delta") or {}
                                if d.get("content") or d.get("reasoning_content"):
                                    t_first = time.perf_counter()
                        elif path == "/v1/responses":
                            t_ev = obj.get("type") or cur_event
                            if t_ev in ("response.output_text.delta", "response.reasoning_text.delta",
                                        "response.reasoning_summary_text.delta", "response.output_item.added"):
                                t_first = time.perf_counter()
                        elif path == "/v1/messages":
                            t_ev = obj.get("type") or cur_event
                            if t_ev == "content_block_delta":
                                t_first = time.perf_counter()
                    events.append((cur_event, obj))
        finally:
            conn.close()
        t_end = time.perf_counter()
        ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else ((t_end - t0) * 1000.0)
        return {
            "ttft_ms": ttft_ms,
            "total_ms": (t_end - t0) * 1000.0,
            "events": events,
        }

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def extract_chat_sse_summary(sse: dict[str, Any]) -> dict[str, Any]:
    usage = {}
    timings = {}
    text_parts = []
    reason_parts = []
    for _, obj in sse["events"]:
        if obj.get("usage"):
            usage = obj["usage"]
        if obj.get("timings"):
            timings = obj["timings"]
        chs = obj.get("choices") or []
        if chs:
            d = chs[0].get("delta") or {}
            if d.get("content"):
                text_parts.append(d["content"])
            if d.get("reasoning_content"):
                reason_parts.append(d["reasoning_content"])
    pt = usage.get("prompt_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", timings.get("cached_tokens", 0))
    return {
        "ttft_ms": round(sse["ttft_ms"], 2),
        "total_ms": round(sse["total_ms"], 2),
        "prompt_tokens": pt,
        "completion_tokens": usage.get("completion_tokens", 0),
        "cached_tokens": cached,
        "hit_rate_pct": round(100.0 * cached / pt, 2) if pt else 0.0,
        "cache_tier": timings.get("cache_tier", "unknown"),
        "prefill_ms": round(timings.get("prefill_ms", 0.0), 2),
        "cache_restore_ms": round(timings.get("cache_restore_ms", 0.0), 3),
        "decode_tok_s": round(timings.get("decode_tok_per_sec", 0.0), 2),
        "avg_accept_len": round(timings.get("avg_accept_len", 0.0), 3),
        "content": "".join(text_parts),
        "reasoning": "".join(reason_parts),
    }


def extract_responses_sse_summary(sse: dict[str, Any]) -> dict[str, Any]:
    resp_obj = {}
    text_parts = []
    for ev_name, obj in sse["events"]:
        t = obj.get("type") or ev_name
        if t == "response.output_text.delta":
            text_parts.append(obj.get("delta", ""))
        elif t in ("response.completed", "response.incomplete") and obj.get("response"):
            resp_obj = obj["response"]
    usage = resp_obj.get("usage") or {}
    timings = resp_obj.get("timings") or {}
    it = usage.get("input_tokens", 0)
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", timings.get("cached_tokens", 0))
    return {
        "response_id": resp_obj.get("id", ""),
        "ttft_ms": round(sse["ttft_ms"], 2),
        "total_ms": round(sse["total_ms"], 2),
        "prompt_tokens": it,
        "completion_tokens": usage.get("output_tokens", 0),
        "cached_tokens": cached,
        "hit_rate_pct": round(100.0 * cached / it, 2) if it else 0.0,
        "cache_tier": timings.get("cache_tier", "unknown"),
        "prefill_ms": round(timings.get("prefill_ms", 0.0), 2),
        "cache_restore_ms": round(timings.get("cache_restore_ms", 0.0), 3),
        "content": "".join(text_parts),
    }


def extract_messages_sse_summary(sse: dict[str, Any]) -> dict[str, Any]:
    input_toks = 0
    cache_read = 0
    cache_create = 0
    output_toks = 0
    signature = ""
    text_parts = []
    for ev_name, obj in sse["events"]:
        t = obj.get("type") or ev_name
        if t == "message_start":
            u = (obj.get("message") or {}).get("usage") or {}
            input_toks = u.get("input_tokens", 0)
            cache_read = u.get("cache_read_input_tokens", 0)
            cache_create = u.get("cache_creation_input_tokens", 0)
        elif t == "content_block_delta":
            d = obj.get("delta") or {}
            if d.get("type") == "text_delta":
                text_parts.append(d.get("text", ""))
            elif d.get("type") == "signature_delta":
                signature += d.get("signature", "")
        elif t == "message_delta":
            u = obj.get("usage") or {}
            if u.get("output_tokens"):
                output_toks = u["output_tokens"]
            if u.get("cache_read_input_tokens"):
                cache_read = max(cache_read, u["cache_read_input_tokens"])
            if u.get("input_tokens"):
                input_toks = u["input_tokens"]
            if u.get("cache_creation_input_tokens"):
                cache_create = max(cache_create, u["cache_creation_input_tokens"])
    tot_in = input_toks + cache_read + cache_create
    return {
        "ttft_ms": round(sse["ttft_ms"], 2),
        "total_ms": round(sse["total_ms"], 2),
        "prompt_tokens": tot_in,
        "uncached_input_tokens": input_toks,
        "cached_tokens": cache_read,
        "cache_creation_tokens": cache_create,
        "completion_tokens": output_toks,
        "hit_rate_pct": round(100.0 * cache_read / tot_in, 2) if tot_in else 0.0,
        "signature": signature,
        "content": "".join(text_parts),
    }


def run_chat_turn(srv: GlimmerServer, messages: list[dict[str, Any]], max_tokens: int = 32,
                  use_prefix_cache: bool = True, effort: str = "low") -> dict[str, Any]:
    payload = {
        "model": "muse-glimmer-1.5-30b-fitq",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
        "stream": True,
        "stream_options": {"include_usage": True},
        "use_prefix_cache": use_prefix_cache,
    }
    sse = srv.post_sse("/v1/chat/completions", payload)
    return extract_chat_sse_summary(sse)


def run_responses_turn(srv: GlimmerServer, input_items: Any, prev_id: str | None = None,
                       max_tokens: int = 32, use_prefix_cache: bool = True, effort: str = "low") -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": "muse-glimmer-1.5-30b-fitq",
        "input": input_items,
        "temperature": 0.0,
        "max_output_tokens": max_tokens,
        "reasoning": {"effort": effort},
        "stream": True,
        "use_prefix_cache": use_prefix_cache,
    }
    if prev_id:
        payload["previous_response_id"] = prev_id
    sse = srv.post_sse("/v1/responses", payload)
    return extract_responses_sse_summary(sse)


def run_messages_turn(srv: GlimmerServer, messages: list[dict[str, Any]], max_tokens: int = 32,
                      use_prefix_cache: bool = True, effort: str = "low") -> dict[str, Any]:
    payload = {
        "model": "muse-glimmer-1.5-30b-fitq",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "thinking": {"type": "enabled", "budget_tokens": 1024 if effort == "low" else 4096},
        "stream": True,
        "use_prefix_cache": use_prefix_cache,
    }
    sse = srv.post_sse("/v1/messages", payload)
    return extract_messages_sse_summary(sse)


def _detect_tier_delta(before: dict[str, Any], after: dict[str, Any]) -> str:
    pc0 = before.get("prefix_cache") or {}
    pc1 = after.get("prefix_cache") or {}
    if pc1.get("tier0_hits", 0) > pc0.get("tier0_hits", 0):
        return "tier0"
    if pc1.get("tier1_hits", 0) > pc0.get("tier1_hits", 0):
        return "tier1"
    if pc1.get("tier2_hits", 0) > pc0.get("tier2_hits", 0):
        return "tier2"
    return "cold"


def run_multimodal_reuse(srv: GlimmerServer) -> list[dict[str, Any]]:
    print("\n=== Suite B.5: Multimodal Image Turn Reuse (3 Protocols) ===", flush=True)
    data_uri, b64_raw = make_diagram_png_data_uri(1024)
    results = []

    # 1. OpenAI Chat Completions
    full0 = srv.get_json("/v1/metrics")
    c_msgs = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Briefly count the vertical bars and name the dominant color of the circle in the top right."},
            {"type": "image_url", "image_url": {"url": data_uri}},
        ],
    }]
    t1 = run_chat_turn(srv, c_msgs, max_tokens=48, use_prefix_cache=True)
    full1 = srv.get_json("/v1/metrics")
    c_msgs.append({"role": "assistant", "content": t1["content"]})
    c_msgs.append({"role": "user", "content": "Which bar index (1-4 from left) is tallest? Reply in one short sentence."})
    t2 = run_chat_turn(srv, c_msgs, max_tokens=32, use_prefix_cache=True)
    full2 = srv.get_json("/v1/metrics")
    m0, m1, m2 = full0["vision"], full1["vision"], full2["vision"]
    saved_d = (full2["prefix_cache"].get("saved_tokens", 0) - full1["prefix_cache"].get("saved_tokens", 0))
    c_cached = t2["cached_tokens"] or saved_d
    c_tier = t2["cache_tier"] if t2["cache_tier"] != "unknown" else _detect_tier_delta(full1, full2)
    rec_chat = {
        "protocol": "/v1/chat/completions",
        "turn1_ttft_ms": t1["ttft_ms"],
        "turn2_ttft_ms": t2["ttft_ms"],
        "turn1_prompt_tokens": t1["prompt_tokens"],
        "turn2_prompt_tokens": t2["prompt_tokens"],
        "turn2_cached_tokens": c_cached,
        "turn2_hit_rate_pct": round(100.0 * c_cached / max(1, t2["prompt_tokens"]), 2),
        "turn2_cache_tier": c_tier,
        "turn1_vit_encodes_delta": m1["encode_count"] - m0["encode_count"],
        "turn2_vit_encodes_delta": m2["encode_count"] - m1["encode_count"],
        "speedup": round(t1["ttft_ms"] / max(0.1, t2["ttft_ms"]), 2),
        "turn1_answer": t1["content"][:160],
        "turn2_answer": t2["content"][:160],
    }
    print(f"  [Chat]      T1={rec_chat['turn1_ttft_ms']:7.1f}ms (vit+{rec_chat['turn1_vit_encodes_delta']}) -> "
          f"T2={rec_chat['turn2_ttft_ms']:6.1f}ms (vit+{rec_chat['turn2_vit_encodes_delta']}, "
          f"hit={rec_chat['turn2_hit_rate_pct']:.1f}%, {rec_chat['turn2_cache_tier']}, {rec_chat['speedup']}x)", flush=True)
    results.append(rec_chat)

    # 2. OpenAI Responses
    data_uri_r, b64_r = make_diagram_png_data_uri(960)
    full0 = srv.get_json("/v1/metrics")
    r1 = run_responses_turn(srv, [{
        "role": "user",
        "content": [
            {"type": "input_text", "text": "Summarize this bar chart and top-right circle concisely."},
            {"type": "input_image", "image_url": data_uri_r},
        ],
    }], max_tokens=48, use_prefix_cache=True)
    full1 = srv.get_json("/v1/metrics")
    r2 = run_responses_turn(srv, [{
        "role": "user",
        "content": [{"type": "input_text", "text": "Which bar is shortest? One sentence."}],
    }], prev_id=r1["response_id"], max_tokens=32, use_prefix_cache=True)
    full2 = srv.get_json("/v1/metrics")
    m0, m1, m2 = full0["vision"], full1["vision"], full2["vision"]
    saved_d = (full2["prefix_cache"].get("saved_tokens", 0) - full1["prefix_cache"].get("saved_tokens", 0))
    r_cached = r2["cached_tokens"] or saved_d
    r_tier = r2["cache_tier"] if r2["cache_tier"] != "unknown" else _detect_tier_delta(full1, full2)
    rec_resp = {
        "protocol": "/v1/responses",
        "turn1_ttft_ms": r1["ttft_ms"],
        "turn2_ttft_ms": r2["ttft_ms"],
        "turn1_prompt_tokens": r1["prompt_tokens"],
        "turn2_prompt_tokens": r2["prompt_tokens"],
        "turn2_cached_tokens": r_cached,
        "turn2_hit_rate_pct": round(100.0 * r_cached / max(1, r2["prompt_tokens"]), 2),
        "turn2_cache_tier": r_tier,
        "turn1_vit_encodes_delta": m1["encode_count"] - m0["encode_count"],
        "turn2_vit_encodes_delta": m2["encode_count"] - m1["encode_count"],
        "speedup": round(r1["ttft_ms"] / max(0.1, r2["ttft_ms"]), 2),
        "turn1_answer": r1["content"][:160],
        "turn2_answer": r2["content"][:160],
    }
    print(f"  [Responses] T1={rec_resp['turn1_ttft_ms']:7.1f}ms (vit+{rec_resp['turn1_vit_encodes_delta']}) -> "
          f"T2={rec_resp['turn2_ttft_ms']:6.1f}ms (vit+{rec_resp['turn2_vit_encodes_delta']}, "
          f"hit={rec_resp['turn2_hit_rate_pct']:.1f}%, {rec_resp['turn2_cache_tier']}, {rec_resp['speedup']}x)", flush=True)
    results.append(rec_resp)

    # 3. Anthropic Messages
    data_uri_m, b64_m = make_diagram_png_data_uri(896)
    full0 = srv.get_json("/v1/metrics")
    a_msgs = [{
        "role": "user",
        "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64_m},
             "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "Briefly describe the shapes visible in this chart image."},
        ],
    }]
    a1 = run_messages_turn(srv, a_msgs, max_tokens=48, use_prefix_cache=True)
    full1 = srv.get_json("/v1/metrics")
    a_msgs.append({"role": "assistant", "content": [{"type": "text", "text": a1["content"]}]})
    a_msgs.append({"role": "user", "content": [{"type": "text", "text": "How many bars are drawn? Answer briefly."}]})
    a2 = run_messages_turn(srv, a_msgs, max_tokens=32, use_prefix_cache=True)
    full2 = srv.get_json("/v1/metrics")
    m0, m1, m2 = full0["vision"], full1["vision"], full2["vision"]
    saved_d = (full2["prefix_cache"].get("saved_tokens", 0) - full1["prefix_cache"].get("saved_tokens", 0))
    a_cached = a2["cached_tokens"] or saved_d
    a_pt = max(a2["prompt_tokens"], a_cached + 1)
    a_tier = _detect_tier_delta(full1, full2)
    rec_ant = {
        "protocol": "/v1/messages",
        "turn1_ttft_ms": a1["ttft_ms"],
        "turn2_ttft_ms": a2["ttft_ms"],
        "turn1_prompt_tokens": a1["prompt_tokens"],
        "turn2_prompt_tokens": a_pt,
        "turn2_cached_tokens": a_cached,
        "turn2_hit_rate_pct": round(100.0 * a_cached / max(1, a_pt), 2),
        "turn2_cache_tier": a_tier,
        "turn1_vit_encodes_delta": m1["encode_count"] - m0["encode_count"],
        "turn2_vit_encodes_delta": m2["encode_count"] - m1["encode_count"],
        "speedup": round(a1["ttft_ms"] / max(0.1, a2["ttft_ms"]), 2),
        "turn1_answer": a1["content"][:160],
        "turn2_answer": a2["content"][:160],
    }
    print(f"  [Messages]  T1={rec_ant['turn1_ttft_ms']:7.1f}ms (vit+{rec_ant['turn1_vit_encodes_delta']}) -> "
          f"T2={rec_ant['turn2_ttft_ms']:6.1f}ms (vit+{rec_ant['turn2_vit_encodes_delta']}, "
          f"hit={rec_ant['turn2_hit_rate_pct']:.1f}%, {rec_ant['turn2_cache_tier']}, {rec_ant['speedup']}x)", flush=True)
    results.append(rec_ant)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--sizes", default="16384,65536,131072,244000")
    ap.add_argument("--keep-cache", action="store_true")
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.cache_dir.exists():
        shutil.rmtree(args.cache_dir)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    label_map = {16384: "16K", 65536: "64K", 131072: "128K", 244000: "256K"}

    # Build distinct Session A documents + Session B evictor document
    docs_a = {s: make_code_repo_context(f"alpha_{s}", s) for s in sizes}
    doc_b = make_code_repo_context("beta_evictor", 2048)

    rows_by_size: dict[int, dict[str, Any]] = {s: {"target_tokens": s, "label": label_map.get(s, f"{s//1024}K")} for s in sizes}
    saved_sessions: dict[int, dict[str, Any]] = {}

    # Stage 1: slots=4 server for Cold, Tier-0 (VRAM), Tier-1 (RAM, thinking stripped), and Multimodal reuse
    # Using slots=4 ensures Tier-1 hits Host RAM directly (not evicted by prompt_end/turn_end pair!).
    print(f"=== Suite B Stage 1: Launching glimmer-serve (slots=4, disk_cache={args.cache_dir}) ===", flush=True)
    srv = GlimmerServer(args.binary, args.cache_dir, slots=4, disk_gb=32.0, max_context=262144, kv_mode="q8")
    try:
        for s in sizes:
            lbl = rows_by_size[s]["label"]
            doc = docs_a[s]
            print(f"\n--- Context Size: {lbl} (target ~{s} tokens) ---", flush=True)

            # 1) Cold Prefill (use_prefix_cache=false)
            t_cold = run_chat_turn(
                srv, [{"role": "user", "content": doc + "\nList the top 2 shards with highest p99 latency."}],
                max_tokens=32, use_prefix_cache=False,
            )
            print(f"  [Cold]   prompt={t_cold['prompt_tokens']:6d} | TTFT={t_cold['ttft_ms']:8.1f} ms | "
                  f"prefill={t_cold['prefill_ms']:8.1f} ms | tier={t_cold['cache_tier']}", flush=True)
            rows_by_size[s]["cold"] = t_cold

            # 2) Tier-0 (0 ms VRAM) via /v1/responses + previous_response_id
            r1 = run_responses_turn(
                srv, [{"role": "user", "content": doc + "\nIdentify the shard count in one sentence."}],
                max_tokens=32, use_prefix_cache=True,
            )
            m_r1 = srv.get_json("/v1/metrics")
            r2 = run_responses_turn(
                srv, [{"role": "user", "content": "Now summarize the error budget in one sentence."}],
                prev_id=r1["response_id"], max_tokens=32, use_prefix_cache=True,
            )
            m_r2 = srv.get_json("/v1/metrics")
            if r2["cache_tier"] == "unknown":
                r2["cache_tier"] = _detect_tier_delta(m_r1, m_r2)
            print(f"  [Tier-0] prompt={r2['prompt_tokens']:6d} | cached={r2['cached_tokens']:6d} ({r2['hit_rate_pct']:5.2f}%) | "
                  f"TTFT={r2['ttft_ms']:7.1f} ms | restore={r2['cache_restore_ms']:6.3f} ms | tier={r2['cache_tier']}", flush=True)
            rows_by_size[s]["tier0"] = r2

            # 3) Tier-1 (Host RAM, thinking stripped) via stateless /v1/chat/completions
            c1_msgs = [{"role": "user", "content": doc + "\nState the module names briefly."}]
            c1 = run_chat_turn(srv, c1_msgs, max_tokens=32, use_prefix_cache=True)
            # Strip reasoning/thinking explicitly -> forces Tier-1 SWA snapshot rollback
            t1_base = [
                c1_msgs[0],
                {"role": "assistant", "content": c1["content"]},
            ]
            c2_msgs = t1_base + [
                {"role": "user", "content": "Name one reliability risk from the logs above."},
            ]
            c2 = run_chat_turn(srv, c2_msgs, max_tokens=32, use_prefix_cache=True)
            print(f"  [Tier-1] prompt={c2['prompt_tokens']:6d} | cached={c2['cached_tokens']:6d} ({c2['hit_rate_pct']:5.2f}%) | "
                  f"TTFT={c2['ttft_ms']:7.1f} ms | restore={c2['cache_restore_ms']:6.3f} ms | tier={c2['cache_tier']}", flush=True)
            rows_by_size[s]["tier1"] = c2
            # Use two distinct unseen Turn-2 follow-ups branching from Turn 1 for Stage 2
            # so neither tier2_restart nor tier2_aba replays a previously persisted Turn-2 prompt (avoiding fake L-1 hits!).
            saved_sessions[s] = {
                "tier2_restart": t1_base + [
                    {"role": "user", "content": "List two latency outliers observed in the shards above."},
                ],
                "tier2_aba": t1_base + [
                    {"role": "user", "content": "Suggest one compaction safeguard based on the telemetry above."},
                ],
            }

        # 5) Multimodal reuse across all 3 protocols
        mm_results = run_multimodal_reuse(srv)
        metrics_before_restart = srv.get_json("/v1/metrics")
    finally:
        srv.close()

    # Stage 2: Full restart with slots=1 -> cold-RAM Tier-2 NVMe recovery + A->B->A eviction switch
    print("\n=== Suite B Stage 2: Restarting glimmer-serve (slots=1) for Tier-2 NVMe Restart & A->B->A ===", flush=True)
    srv2 = GlimmerServer(args.binary, args.cache_dir, slots=1, disk_gb=32.0, max_context=262144, kv_mode="q8")
    try:
        for s in sizes:
            lbl = rows_by_size[s]["label"]
            t2_rst = run_chat_turn(srv2, saved_sessions[s]["tier2_restart"], max_tokens=32, use_prefix_cache=True)
            print(f"  [Tier-2 Restart {lbl:>4s}] prompt={t2_rst['prompt_tokens']:6d} | cached={t2_rst['cached_tokens']:6d} "
                  f"({t2_rst['hit_rate_pct']:5.2f}%) | TTFT={t2_rst['ttft_ms']:7.1f} ms | "
                  f"restore={t2_rst['cache_restore_ms']:6.2f} ms | tier={t2_rst['cache_tier']}", flush=True)
            rows_by_size[s]["tier2_restart"] = t2_rst

            # Now run Session B evictor so Session A is evicted from the single RAM slot -> genuine Tier-2 A->B->A!
            _ = run_chat_turn(srv2, [{"role": "user", "content": doc_b + "\nReply OK."}],
                              max_tokens=8, use_prefix_cache=True)
            t2_aba = run_chat_turn(srv2, saved_sessions[s]["tier2_aba"], max_tokens=32, use_prefix_cache=True)
            print(f"  [Tier-2 A->B->A {lbl:>4s}] prompt={t2_aba['prompt_tokens']:6d} | cached={t2_aba['cached_tokens']:6d} "
                  f"({t2_aba['hit_rate_pct']:5.2f}%) | TTFT={t2_aba['ttft_ms']:7.1f} ms | "
                  f"restore={t2_aba['cache_restore_ms']:6.2f} ms | tier={t2_aba['cache_tier']}", flush=True)
            rows_by_size[s]["tier2_aba"] = t2_aba
        metrics_after_restart = srv2.get_json("/v1/metrics")
    finally:
        srv2.close()

    # Write CSV & JSON
    csv_rows = []
    for s in sizes:
        r = rows_by_size[s]
        for tier_key in ("cold", "tier0", "tier1", "tier2_aba", "tier2_restart"):
            d = r[tier_key]
            csv_rows.append({
                "label": r["label"],
                "target_tokens": s,
                "mode": tier_key,
                "prompt_tokens": d["prompt_tokens"],
                "cached_tokens": d["cached_tokens"],
                "hit_rate_pct": d["hit_rate_pct"],
                "cache_tier": d["cache_tier"],
                "ttft_ms": d["ttft_ms"],
                "prefill_ms": d["prefill_ms"],
                "cache_restore_ms": d["cache_restore_ms"],
                "total_ms": d["total_ms"],
            })

    with (DATA_DIR / "suite_b_prefix_cache.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["label", "target_tokens", "mode", "prompt_tokens", "cached_tokens",
                        "hit_rate_pct", "cache_tier", "ttft_ms", "prefill_ms",
                        "cache_restore_ms", "total_ms"],
        )
        w.writeheader()
        w.writerows(csv_rows)

    def _sanitize_pc_stats(st: dict[str, Any]) -> dict[str, Any]:
        out = dict(st)
        raw_dir = out.get("disk_cache_dir")
        if isinstance(raw_dir, str) and raw_dir:
            try:
                out["disk_cache_dir"] = Path(raw_dir).resolve().relative_to(ROOT).as_posix()
            except ValueError:
                pass
        return out

    summary = {
        "sizes": [rows_by_size[s] for s in sizes],
        "multimodal_reuse": mm_results,
        "disk_cache_stats_pre_restart": _sanitize_pc_stats(metrics_before_restart.get("prefix_cache", {})),
        "disk_cache_stats_post_restart": _sanitize_pc_stats(metrics_after_restart.get("prefix_cache", {})),
    }
    with (DATA_DIR / "suite_b_prefix_cache.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if not args.keep_cache and args.cache_dir.exists():
        shutil.rmtree(args.cache_dir)

    print("\n[Suite B] Saved benchmarks/data/suite_b_prefix_cache.{json,csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
