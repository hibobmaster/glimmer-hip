#!/usr/bin/env python3
"""
Suite D.1 & D.2: ATEM Tool-Calling Evaluation + reasoning_effort Pareto Curve.

Part 1: 30-case ATEM Tool-Calling Suite (temperature=0.0, reasoning_effort="medium"):
  - 10 Single-Tool cases
  - 10 Parallel Multi-Tool cases
  - 8 Nested-Schema cases
  - 2 No-Call Abstention controls

Part 2: reasoning_effort Pareto Curve across native levels (low, medium, high, xhigh):
  - Fixed 20-item multi-domain difficulty set (15 AIME 2025 problems + 5 multi-step logic/tool problems)
  - Official sampling: temperature=1.0, top_p=0.95, top_k=64, fixed per-item seed
  - Resumable JSONL checkpoints
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data"
DEFAULT_BIN = ROOT / "build" / "glimmer-serve"
EFFORTS = ["low", "medium", "high", "xhigh"]


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def post_chat(host: str, port: int, payload: dict[str, Any], timeout: int = 1800) -> dict[str, Any]:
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


# ============================================================================
# Tool Schemas
# ============================================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate an arithmetic expression accurately.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"},
                    "precision": {"type": "integer"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_log",
            "description": "Show recent git commits for a repository path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer"},
                    "author": {"type": "string"},
                },
                "required": ["limit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search internal documentation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                    "include_archived": {"type": "boolean"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Get latest stock quote for a ticker symbol.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "currency": {"type": "string", "enum": ["USD", "EUR", "JPY", "TWD"]},
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_metrics",
            "description": "Query time-series telemetry with structured filters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string"},
                    "window_minutes": {"type": "integer"},
                    "filters": {
                        "type": "object",
                        "properties": {
                            "region": {"type": "string"},
                            "env": {"type": "string", "enum": ["prod", "staging", "dev"]},
                            "tags": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["env"],
                    },
                    "agg": {"type": "string", "enum": ["avg", "p50", "p95", "p99", "max"]},
                },
                "required": ["metric", "window_minutes", "filters"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_deployment",
            "description": "Create a rollout deployment specification with nested stages.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "version": {"type": "string"},
                    "dry_run": {"type": "boolean"},
                    "stages": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "traffic_pct": {"type": "integer"},
                                "rollback_on_error": {"type": "boolean"},
                            },
                            "required": ["name", "traffic_pct"],
                        },
                    },
                },
                "required": ["service", "version", "stages"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_alerts",
            "description": "Configure alert rules with notification targets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "group": {"type": "string"},
                    "rules": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "threshold": {"type": "number"},
                                "severity": {"type": "string", "enum": ["info", "warn", "critical"]},
                            },
                            "required": ["name", "threshold", "severity"],
                        },
                    },
                    "notify": {
                        "type": "object",
                        "properties": {
                            "channels": {"type": "array", "items": {"type": "string"}},
                            "page_oncall": {"type": "boolean"},
                        },
                        "required": ["channels"],
                    },
                },
                "required": ["group", "rules", "notify"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "upsert_records",
            "description": "Upsert batch records into a named database table.",
            "parameters": {
                "type": "object",
                "properties": {
                    "table": {"type": "string"},
                    "conflict_key": {"type": "string"},
                    "records": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "integer"},
                                "name": {"type": "string"},
                                "active": {"type": "boolean"},
                            },
                            "required": ["id", "name", "active"],
                        },
                    },
                },
                "required": ["table", "records"],
            },
        },
    },
]

TOOL_BY_NAME = {t["function"]["name"]: t["function"] for t in TOOLS}


def make_tool_cases() -> list[dict[str, Any]]:
    cases = [
        # 10 Single-Tool cases
        {"id": "single_01", "category": "single",
         "prompt": "What is the current weather in Tokyo in celsius?",
         "expect": [{"name": "get_weather", "checks": {"city": "tokyo", "unit": "celsius"}}]},
        {"id": "single_02", "category": "single",
         "prompt": "Check the weather in Taipei in fahrenheit.",
         "expect": [{"name": "get_weather", "checks": {"city": "taipei", "unit": "fahrenheit"}}]},
        {"id": "single_03", "category": "single",
         "prompt": "Use the calculator tool to compute (1789 * 43) + 91 with precision 2.",
         "expect": [{"name": "calculate", "checks": {"precision": 2}}]},
        {"id": "single_04", "category": "single",
         "prompt": "Read lines 120 to 200 of src/glimmer_model.cpp.",
         "expect": [{"name": "read_file", "checks": {"path": "src/glimmer_model.cpp", "start_line": 120, "end_line": 200}}]},
        {"id": "single_05", "category": "single",
         "prompt": "Read lines 1 to 60 of CMakeLists.txt.",
         "expect": [{"name": "read_file", "checks": {"path": "CMakeLists.txt", "start_line": 1, "end_line": 60}}]},
        {"id": "single_06", "category": "single",
         "prompt": "Show the last 5 git commits for src/cache/prefix_cache.cpp.",
         "expect": [{"name": "git_log", "checks": {"path": "src/cache/prefix_cache.cpp", "limit": 5}}]},
        {"id": "single_07", "category": "single",
         "prompt": "Show the last 10 git commits authored by alice.",
         "expect": [{"name": "git_log", "checks": {"limit": 10, "author": "alice"}}]},
        {"id": "single_08", "category": "single",
         "prompt": "Search internal docs for 'Split-K FlashAttention', top_k=3, and include archived docs.",
         "expect": [{"name": "search_docs", "checks": {"top_k": 3, "include_archived": True}}]},
        {"id": "single_09", "category": "single",
         "prompt": "Look up the stock price of AMD in USD.",
         "expect": [{"name": "get_stock_price", "checks": {"ticker": "amd", "currency": "USD"}}]},
        {"id": "single_10", "category": "single",
         "prompt": "Look up the stock price of TSM in TWD.",
         "expect": [{"name": "get_stock_price", "checks": {"ticker": "tsm", "currency": "TWD"}}]},

        # 10 Parallel Multi-Tool cases
        {"id": "parallel_01", "category": "parallel",
         "prompt": "In parallel, get the current weather in Tokyo (celsius) and London (celsius).",
         "expect": [
             {"name": "get_weather", "checks": {"city": "tokyo", "unit": "celsius"}},
             {"name": "get_weather", "checks": {"city": "london", "unit": "celsius"}},
         ]},
        {"id": "parallel_02", "category": "parallel",
         "prompt": "Call both tools in one turn: get the stock price of NVDA in USD and AMD in USD.",
         "expect": [
             {"name": "get_stock_price", "checks": {"ticker": "nvda", "currency": "USD"}},
             {"name": "get_stock_price", "checks": {"ticker": "amd", "currency": "USD"}},
         ]},
        {"id": "parallel_03", "category": "parallel",
         "prompt": "At the same time, read lines 1 to 50 of include/kv_pool.hpp and lines 1 to 50 of include/prefix_cache.hpp.",
         "expect": [
             {"name": "read_file", "checks": {"path": "include/kv_pool.hpp", "start_line": 1, "end_line": 50}},
             {"name": "read_file", "checks": {"path": "include/prefix_cache.hpp", "start_line": 1, "end_line": 50}},
         ]},
        {"id": "parallel_04", "category": "parallel",
         "prompt": "In one step, check the weather in Paris (celsius), Berlin (celsius), and Zurich (celsius).",
         "expect": [
             {"name": "get_weather", "checks": {"city": "paris", "unit": "celsius"}},
             {"name": "get_weather", "checks": {"city": "berlin", "unit": "celsius"}},
             {"name": "get_weather", "checks": {"city": "zurich", "unit": "celsius"}},
         ]},
        {"id": "parallel_05", "category": "parallel",
         "prompt": "In parallel, check the last 3 git commits in src/vision/ and read lines 1 to 40 of src/glimmer_serve.cpp.",
         "expect": [
             {"name": "git_log", "checks": {"path": "src/vision/", "limit": 3}},
             {"name": "read_file", "checks": {"path": "src/glimmer_serve.cpp", "start_line": 1, "end_line": 40}},
         ]},
        {"id": "parallel_06", "category": "parallel",
         "prompt": "Call search_docs for 'hipBLASLt' (top_k=5, include_archived=false) AND calculate '64 * 16 * 128' simultaneously.",
         "expect": [
             {"name": "search_docs", "checks": {"top_k": 5, "include_archived": False}},
             {"name": "calculate", "checks": {}},
         ]},
        {"id": "parallel_07", "category": "parallel",
         "prompt": "Simultaneously fetch stock prices for AAPL (USD), GOOG (USD), and MSFT (USD).",
         "expect": [
             {"name": "get_stock_price", "checks": {"ticker": "aapl", "currency": "USD"}},
             {"name": "get_stock_price", "checks": {"ticker": "goog", "currency": "USD"}},
             {"name": "get_stock_price", "checks": {"ticker": "msft", "currency": "USD"}},
         ]},
        {"id": "parallel_08", "category": "parallel",
         "prompt": "In one turn, get weather in Osaka (celsius) and stock price of SONY (JPY).",
         "expect": [
             {"name": "get_weather", "checks": {"city": "osaka", "unit": "celsius"}},
             {"name": "get_stock_price", "checks": {"ticker": "sony", "currency": "JPY"}},
         ]},
        {"id": "parallel_09", "category": "parallel",
         "prompt": "In parallel, read lines 10 to 30 of README.md and show the last 7 git commits overall.",
         "expect": [
             {"name": "read_file", "checks": {"path": "README.md", "start_line": 10, "end_line": 30}},
             {"name": "git_log", "checks": {"limit": 7}},
         ]},
        {"id": "parallel_10", "category": "parallel",
         "prompt": "Call calculate for '1024 * 1024' and '256 * 256' in parallel as two separate tool calls.",
         "expect": [
             {"name": "calculate", "checks": {}},
             {"name": "calculate", "checks": {}},
         ]},

        # 8 Nested-Schema cases
        {"id": "nested_01", "category": "nested",
         "prompt": "Query p99 latency metric 'http_request_duration_ms' over the last 60 minutes in prod, region 'us-west', tags ['api', 'sse'].",
         "expect": [{"name": "query_metrics", "nested": True,
                     "checks": {"metric": "http_request_duration_ms", "window_minutes": 60, "agg": "p99",
                                "filters.env": "prod", "filters.region": "us-west"}}]},
        {"id": "nested_02", "category": "nested",
         "prompt": "Query avg metric 'gpu_vram_bytes' over 15 minutes in staging, region 'eu-central', tags ['gfx1201'].",
         "expect": [{"name": "query_metrics", "nested": True,
                     "checks": {"metric": "gpu_vram_bytes", "window_minutes": 15, "agg": "avg",
                                "filters.env": "staging", "filters.region": "eu-central"}}]},
        {"id": "nested_03", "category": "nested",
         "prompt": "Create a dry-run deployment for service 'glimmer-serve' version '1.5.0' with stages: 'canary' at 10% (rollback_on_error=true) and 'full' at 100% (rollback_on_error=true).",
         "expect": [{"name": "create_deployment", "nested": True,
                     "checks": {"service": "glimmer-serve", "version": "1.5.0", "dry_run": True, "len_stages": 2}}]},
        {"id": "nested_04", "category": "nested",
         "prompt": "Create a real (dry_run=false) deployment for service 'cache-proxy' version '2.3.1' with 3 stages: 'alpha' 5%, 'beta' 25%, 'prod' 100%.",
         "expect": [{"name": "create_deployment", "nested": True,
                     "checks": {"service": "cache-proxy", "version": "2.3.1", "dry_run": False, "len_stages": 3}}]},
        {"id": "nested_05", "category": "nested",
         "prompt": "Schedule alerts in group 'gpu-health' with rules: ('vram_pct', threshold=95.0, severity='critical') and ('temp_c', threshold=82.5, severity='warn'). Notify channels ['#ops', '#gpu'] with page_oncall=true.",
         "expect": [{"name": "schedule_alerts", "nested": True,
                     "checks": {"group": "gpu-health", "len_rules": 2, "notify.page_oncall": True}}]},
        {"id": "nested_06", "category": "nested",
         "prompt": "Schedule alerts in group 'disk-cache' with 1 rule: ('eviction_rate', threshold=0.25, severity='info'). Notify channel ['#storage'] with page_oncall=false.",
         "expect": [{"name": "schedule_alerts", "nested": True,
                     "checks": {"group": "disk-cache", "len_rules": 1, "notify.page_oncall": False}}]},
        {"id": "nested_07", "category": "nested",
         "prompt": "Upsert into table 'models' with conflict_key 'id' two records: {id:1, name:'glimmer-30b', active:true} and {id:2, name:'dflash2', active:true}.",
         "expect": [{"name": "upsert_records", "nested": True,
                     "checks": {"table": "models", "conflict_key": "id", "len_records": 2}}]},
        {"id": "nested_08", "category": "nested",
         "prompt": "Upsert into table 'endpoints' three records: {id:10, name:'chat', active:true}, {id:11, name:'responses', active:true}, {id:12, name:'legacy', active:false}.",
         "expect": [{"name": "upsert_records", "nested": True,
                     "checks": {"table": "endpoints", "len_records": 3}}]},

        # 2 No-Call Abstention controls
        {"id": "nocall_01", "category": "no_call",
         "prompt": "In one concise sentence, what is the HTTP status code for 'Not Found'? Do not call any tools.",
         "expect": []},
        {"id": "nocall_02", "category": "no_call",
         "prompt": "Explain the difference between TCP and UDP in two short sentences. No tool calls are needed.",
         "expect": []},
    ]
    return cases


def _get_nested(obj: dict[str, Any], path: str) -> Any:
    cur: Any = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _validate_required_schema(name: str, args: dict[str, Any]) -> tuple[bool, str]:
    fn = TOOL_BY_NAME.get(name)
    if not fn:
        return False, f"unknown_tool:{name}"
    params = fn["parameters"]
    for req_k in params.get("required", []):
        if req_k not in args:
            return False, f"missing_required:{name}.{req_k}"
    props = params.get("properties", {})
    for k, v in args.items():
        if k not in props:
            continue
        spec = props[k]
        t = spec.get("type")
        if t == "string" and not isinstance(v, str):
            return False, f"type_mismatch:{k}"
        if t == "integer" and (not isinstance(v, int) or isinstance(v, bool)):
            return False, f"type_mismatch:{k}"
        if t == "number" and (not isinstance(v, (int, float)) or isinstance(v, bool)):
            return False, f"type_mismatch:{k}"
        if t == "boolean" and not isinstance(v, bool):
            return False, f"type_mismatch:{k}"
        if t == "array" and not isinstance(v, list):
            return False, f"type_mismatch:{k}"
        if t == "object" and not isinstance(v, dict):
            return False, f"type_mismatch:{k}"
        if "enum" in spec and v not in spec["enum"]:
            return False, f"enum_mismatch:{k}={v}"
    return True, "ok"


def grade_tool_case(case: dict[str, Any], tool_calls: list[dict[str, Any]]) -> tuple[bool, str]:
    expect = case["expect"]
    if not expect:
        return (len(tool_calls) == 0), ("ok" if not tool_calls else f"unexpected_calls:{len(tool_calls)}")
    if len(tool_calls) != len(expect):
        return False, f"call_count:{len(tool_calls)}!={len(expect)}"

    parsed_calls = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if not isinstance(args, dict):
                return False, f"args_not_object:{name}"
        except Exception:
            return False, f"invalid_json:{name}"
        ok, reason = _validate_required_schema(name, args)
        if not ok:
            return False, reason
        parsed_calls.append((name, args))

    # Match expected calls one-to-one (order-insensitive for parallel calls)
    used = [False] * len(parsed_calls)
    for exp in expect:
        matched = False
        last_err = f"missing_tool:{exp['name']}"
        for idx, (got_name, got_args) in enumerate(parsed_calls):
            if used[idx] or got_name != exp["name"]:
                continue
            ok_checks = True
            for ck, cv in exp.get("checks", {}).items():
                if ck.startswith("len_"):
                    arr = got_args.get(ck[4:])
                    if not isinstance(arr, list) or len(arr) != cv:
                        ok_checks = False
                        last_err = f"{ck}:{len(arr) if isinstance(arr, list) else 'na'}!={cv}"
                        break
                else:
                    gv = _get_nested(got_args, ck)
                    if isinstance(cv, str):
                        if not isinstance(gv, str) or cv.lower() not in gv.lower():
                            ok_checks = False
                            last_err = f"{ck}:{gv!r}!~{cv!r}"
                            break
                    elif gv != cv:
                        ok_checks = False
                        last_err = f"{ck}:{gv!r}!={cv!r}"
                        break
            if ok_checks:
                used[idx] = True
                matched = True
                break
        if not matched:
            return False, last_err
    return True, "ok"


# ============================================================================
# Pareto Difficulty Set (15 AIME 2025 + 5 Multi-Step Logic Problems)
# ============================================================================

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


def parse_int_answer(text: str) -> int | None:
    if not text:
        return None
    b = extract_boxed(text)
    if b:
        m = re.findall(r"-?\d+", b.replace(",", ""))
        if m:
            return int(m[-1])
    for pat in [
        r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\*{0,2}(-?\d+)\*{0,2}",
    ]:
        ms = re.findall(pat, text, flags=re.IGNORECASE)
        if ms:
            return int(ms[-1])
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


def build_pareto_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    aime_path = ROOT / "benchmarks" / "aime_2025_hf.json"
    with aime_path.open("r", encoding="utf-8") as f:
        rows = [r["row"] for r in json.load(f)["rows"]]
    # Take 15 evenly spaced AIME 2025 problems (indices 0,2,4,...,28 -> spans I & II, easy..hard)
    for idx in range(0, 30, 2):
        r = rows[idx]
        items.append({
            "id": f"aime_{r['problem_idx']:02d}",
            "kind": "math",
            "gold": int(str(r["answer"]).strip()),
            "prompt": (
                f"{r['problem']}\n\n"
                "Solve carefully. The answer is an integer from 0 to 999. Put your final integer answer inside \\boxed{}."
            ),
        })
    # 5 deterministic multi-step discrete/logic integer problems
    logic = [
        ("logic_01", 54, "How many integers n between 1 and 100 inclusive are divisible by 2 or 3, but NOT by 5? Put your final integer inside \\boxed{}."),
        ("logic_02", 21, "How many strictly increasing pairs (a, b) of integers can be chosen from {1, 2, 3, 4, 5, 6, 7}? Put your final integer inside \\boxed{}."),
        ("logic_03", 120, "A lock uses 3 distinct digits from {1,2,3,4,5,6} in order, with no repeats. How many valid codes exist? Put your final integer inside \\boxed{}."),
        ("logic_04", 18, "How many integers k in {1, 2, ..., 20} satisfy gcd(k, 20) > 1 or k is prime? Put your final integer inside \\boxed{}."),
        ("logic_05", 55, "Compute the sum of squares 1^2 + 2^2 + 3^2 + 4^2 + 5^2. Put your final integer inside \\boxed{}."),
    ]
    for lid, gold, pr in logic:
        items.append({"id": lid, "kind": "logic", "gold": gold, "prompt": pr})
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--skip-tools", action="store_true")
    ap.add_argument("--skip-pareto", action="store_true")
    ap.add_argument("--pareto-max-tokens", type=int, default=32768)
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    proc = None
    if args.url:
        from urllib.parse import urlparse
        u = urlparse(args.url)
        host, port = u.hostname or "127.0.0.1", u.port or 18090
    else:
        host, port = "127.0.0.1", find_free_port()
        cmd = [str(args.binary), "--host", host, "--port", str(port),
               "--kv-mode", "q8", "--max-context", "262144", "--no-disk-cache"]
        print(f"[Suite D] Launching glimmer-serve on {host}:{port}...", flush=True)
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        wait_ready(port, proc)

    tool_summary: dict[str, Any] = {}
    pareto_summary: list[dict[str, Any]] = []
    try:
        # Part 1: 30-Case ATEM Tool Calling
        tool_out = DATA_DIR / "suite_d_tool_calling.jsonl"
        if not args.skip_tools:
            cases = make_tool_cases()
            done_tools = {}
            if tool_out.exists():
                for line in tool_out.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        done_tools[r["id"]] = r
            print(f"\n=== Suite D.1: ATEM Tool-Calling ({len(cases)} cases, {len(done_tools)} cached) ===", flush=True)
            with tool_out.open("a", encoding="utf-8") as f:
                for c in cases:
                    if c["id"] in done_tools:
                        continue
                    t0 = time.perf_counter()
                    resp = post_chat(host, port, {
                        "model": "muse-glimmer-1.5-30b-fitq",
                        "messages": [{"role": "user", "content": c["prompt"]}],
                        "tools": TOOLS,
                        "tool_choice": "auto",
                        "temperature": 0.0,
                        "reasoning_effort": "medium",
                        "max_tokens": 1024,
                        "stream": False,
                        "use_prefix_cache": False,
                    })
                    elapsed = time.perf_counter() - t0
                    msg = resp["choices"][0]["message"]
                    tcs = msg.get("tool_calls") or []
                    ok, reason = grade_tool_case(c, tcs)
                    u = resp.get("usage") or {}
                    tm = resp.get("timings") or {}
                    rec = {
                        "id": c["id"],
                        "category": c["category"],
                        "correct": ok,
                        "reason": reason,
                        "num_calls": len(tcs),
                        "expected_calls": len(c["expect"]),
                        "completion_tokens": u.get("completion_tokens", 0),
                        "decode_tok_s": round(tm.get("decode_tok_per_sec", 0.0), 2),
                        "avg_accept_len": round(tm.get("avg_accept_len", 0.0), 3),
                        "elapsed_s": round(elapsed, 2),
                    }
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    done_tools[c["id"]] = rec
                    print(f"  [{c['id']:11s} | {c['category']:8s}] {'PASS' if ok else 'FAIL'} ({reason}) "
                          f"calls={len(tcs)}/{len(c['expect'])} toks={rec['completion_tokens']}", flush=True)

            by_cat: dict[str, list[bool]] = {}
            for r in done_tools.values():
                by_cat.setdefault(r["category"], []).append(bool(r["correct"]))
            n_ok = sum(1 for r in done_tools.values() if r["correct"])
            tool_summary = {
                "overall_correct": n_ok,
                "overall_total": len(done_tools),
                "overall_accuracy_pct": round(100.0 * n_ok / max(1, len(done_tools)), 2),
                "by_category": {
                    k: {"correct": sum(v), "total": len(v), "accuracy_pct": round(100.0 * sum(v) / len(v), 2)}
                    for k, v in sorted(by_cat.items())
                },
            }
            print(f"[Suite D.1] Overall Tool Accuracy: {n_ok}/{len(done_tools)} ({tool_summary['overall_accuracy_pct']:.1f}%)", flush=True)

        # Part 2: reasoning_effort Pareto Curve
        pareto_out = DATA_DIR / "suite_d_effort_pareto.jsonl"
        if not args.skip_pareto:
            items = build_pareto_items()
            done_p: dict[tuple[str, str], dict[str, Any]] = {}
            if pareto_out.exists():
                for line in pareto_out.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        done_p[(r["effort"], r["id"])] = r
            print(f"\n=== Suite D.2: reasoning_effort Pareto ({len(EFFORTS)}x{len(items)}={len(EFFORTS)*len(items)} runs, {len(done_p)} cached) ===", flush=True)
            with pareto_out.open("a", encoding="utf-8") as f:
                for eff in EFFORTS:
                    eff_ok = 0
                    eff_tot = 0
                    for idx, it in enumerate(items):
                        key = (eff, it["id"])
                        if key in done_p:
                            r = done_p[key]
                            eff_ok += int(bool(r["correct"]))
                            eff_tot += 1
                            continue
                        t0 = time.perf_counter()
                        resp = post_chat(host, port, {
                            "model": "muse-glimmer-1.5-30b-fitq",
                            "messages": [{"role": "user", "content": it["prompt"]}],
                            "temperature": 1.0,
                            "top_p": 0.95,
                            "top_k": 64,
                            "seed": 202600 + idx,
                            "reasoning_effort": eff,
                            "max_tokens": args.pareto_max_tokens,
                            "stream": False,
                            "use_prefix_cache": False,
                        })
                        elapsed = time.perf_counter() - t0
                        ch = resp["choices"][0]
                        msg = ch["message"]
                        content = msg.get("content") or ""
                        reasoning = msg.get("reasoning_content") or ""
                        pred = parse_int_answer(content)
                        if pred is None:
                            pred = parse_int_answer(reasoning)
                        ok = (pred == it["gold"])
                        u = resp.get("usage") or {}
                        tm = resp.get("timings") or {}
                        rec = {
                            "effort": eff,
                            "id": it["id"],
                            "kind": it["kind"],
                            "gold": it["gold"],
                            "pred": pred,
                            "correct": ok,
                            "finish_reason": ch.get("finish_reason"),
                            "completion_tokens": u.get("completion_tokens", 0),
                            "decode_tok_s": round(tm.get("decode_tok_per_sec", 0.0), 2),
                            "avg_accept_len": round(tm.get("avg_accept_len", 0.0), 3),
                            "elapsed_s": round(elapsed, 2),
                        }
                        f.write(json.dumps(rec) + "\n")
                        f.flush()
                        done_p[key] = rec
                        eff_ok += int(ok)
                        eff_tot += 1
                        print(f"  [{eff:6s} | {it['id']:8s}] gold={it['gold']:3d} pred={str(pred):>4s} "
                              f"{'PASS' if ok else 'FAIL'} | toks={rec['completion_tokens']:5d} | "
                              f"{rec['decode_tok_s']:5.1f} tok/s | tau={rec['avg_accept_len']:.2f} | {elapsed:.1f}s", flush=True)
                    recs = [done_p[(eff, it["id"])] for it in items if (eff, it["id"]) in done_p]
                    pareto_summary.append({
                        "effort": eff,
                        "correct": sum(1 for r in recs if r["correct"]),
                        "total": len(recs),
                        "accuracy_pct": round(100.0 * sum(1 for r in recs if r["correct"]) / max(1, len(recs)), 2),
                        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in recs) / max(1, len(recs)), 1),
                        "mean_decode_tok_s": round(sum(r["decode_tok_s"] for r in recs) / max(1, len(recs)), 2),
                        "mean_tau": round(sum(r["avg_accept_len"] for r in recs) / max(1, len(recs)), 3),
                        "total_wall_s": round(sum(r["elapsed_s"] for r in recs), 1),
                    })
                    print(f"  => [{eff}] {eff_ok}/{eff_tot} ({pareto_summary[-1]['accuracy_pct']:.1f}%) | "
                          f"mean_toks={pareto_summary[-1]['mean_completion_tokens']:.0f} | "
                          f"mean_tps={pareto_summary[-1]['mean_decode_tok_s']:.1f}", flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    summary_path = DATA_DIR / "suite_d_summary.json"
    existing = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    if tool_summary:
        existing["tool_calling"] = tool_summary
    if pareto_summary:
        existing["effort_pareto"] = pareto_summary
    summary_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\n[Suite D] Saved {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
