#!/usr/bin/env python3
"""
Suite D.3: Live Multi-Turn Agent Harness Verification (codex + oh-my-pi `omp`).

Runs both live CLI harnesses inside strictly isolated temporary HOME/TMPDIR/workspace
directories against a telemetry proxy sitting in front of glimmer-serve, verifying:
  - End-to-end multi-turn bug-fix + unit-test completion
  - Warm-turn prefix-cache hit rate (>95% target)
  - Zero modifications to user's real ~/.codex or ~/.omp directories
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data"
DEFAULT_BIN = ROOT / "build" / "glimmer-serve"
def _resolve_tool(explicit: Path | None, name: str, fallback_rel: str) -> Path:
    if explicit is not None:
        return explicit
    found = shutil.which(name)
    if found:
        return Path(found)
    return Path.home() / fallback_rel


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TelemetryRecorder:
    def __init__(self, target_host: str, target_port: int):
        self.target_host = target_host
        self.target_port = target_port
        self.lock = threading.Lock()
        self.turns: list[dict[str, Any]] = []

    def reset(self) -> None:
        with self.lock:
            self.turns.clear()

    def record(self, entry: dict[str, Any]) -> None:
        with self.lock:
            self.turns.append(entry)

    def snapshot(self) -> list[dict[str, Any]]:
        with self.lock:
            return list(self.turns)


def _extract_usage_from_body(path: str, raw: bytes) -> dict[str, Any]:
    text = raw.decode("utf-8", errors="replace")
    prompt_toks = 0
    cached_toks = 0
    comp_toks = 0
    cache_tier = ""

    def inspect_obj(obj: dict[str, Any]) -> None:
        nonlocal prompt_toks, cached_toks, comp_toks, cache_tier
        if isinstance(obj.get("timings"), dict):
            tm = obj["timings"]
            if tm.get("cache_tier"):
                cache_tier = str(tm["cache_tier"])
            if tm.get("cached_tokens"):
                cached_toks = max(cached_toks, int(tm["cached_tokens"]))
        u = obj.get("usage")
        if isinstance(u, dict):
            if "prompt_tokens" in u:
                prompt_toks = max(prompt_toks, int(u["prompt_tokens"]))
            if "input_tokens" in u:
                pt = int(u["input_tokens"])
                cr = int(u.get("cache_read_input_tokens", 0))
                cc = int(u.get("cache_creation_input_tokens", 0))
                if "/v1/messages" in path:
                    prompt_toks = max(prompt_toks, pt + cr + cc)
                    cached_toks = max(cached_toks, cr)
                else:
                    prompt_toks = max(prompt_toks, pt)
            if "completion_tokens" in u:
                comp_toks = max(comp_toks, int(u["completion_tokens"]))
            if "output_tokens" in u:
                comp_toks = max(comp_toks, int(u["output_tokens"]))
            ptd = u.get("prompt_tokens_details") or {}
            if isinstance(ptd, dict) and "cached_tokens" in ptd:
                cached_toks = max(cached_toks, int(ptd["cached_tokens"]))
            itd = u.get("input_tokens_details") or {}
            if isinstance(itd, dict) and "cached_tokens" in itd:
                cached_toks = max(cached_toks, int(itd["cached_tokens"]))
        # Responses SSE wraps completed response inside {"type":"response.completed","response":{...}}
        if isinstance(obj.get("response"), dict):
            inspect_obj(obj["response"])
        # Anthropic SSE wraps initial usage inside {"type":"message_start","message":{...}}
        if isinstance(obj.get("message"), dict):
            inspect_obj(obj["message"])

    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            inspect_obj(json.loads(stripped))
        except Exception:
            pass
    else:
        for line in text.splitlines():
            if line.startswith("data:"):
                ds = line[5:].strip()
                if ds and ds != "[DONE]":
                    try:
                        inspect_obj(json.loads(ds))
                    except Exception:
                        pass

    return {
        "path": path,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "hit_rate_pct": round(100.0 * cached_toks / prompt_toks, 2) if prompt_toks else 0.0,
        "cache_tier": cache_tier,
    }


def make_proxy_handler(recorder: TelemetryRecorder):
    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def _forward(self) -> None:
            t0 = time.perf_counter()
            if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                chunks = []
                while True:
                    sz_line = self.rfile.readline().strip()
                    if not sz_line:
                        break
                    sz = int(sz_line.split(b";", 1)[0], 16)
                    if sz == 0:
                        self.rfile.readline()
                        break
                    chunks.append(self.rfile.read(sz))
                    self.rfile.readline()
                req_body = b"".join(chunks)
            else:
                clen = int(self.headers.get("Content-Length", "0"))
                req_body = self.rfile.read(clen) if clen > 0 else b""

            fwd_headers = {
                k: v for k, v in self.headers.items()
                if k.lower() not in ("host", "transfer-encoding", "content-length", "connection")
            }
            fwd_headers["Content-Length"] = str(len(req_body))
            fwd_headers["Connection"] = "close"

            conn = http.client.HTTPConnection(recorder.target_host, recorder.target_port, timeout=600)
            try:
                conn.request(self.command, self.path, body=req_body, headers=fwd_headers)
                resp = conn.getresponse()
                resp_body = resp.read()
                self.send_response(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    if k.lower() in ("transfer-encoding", "content-length", "connection"):
                        continue
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(resp_body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(resp_body)
            finally:
                conn.close()

            if self.command == "POST" and any(p in self.path for p in ("/chat/completions", "/responses", "/messages")):
                info = _extract_usage_from_body(self.path, resp_body)
                info["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                info["status"] = resp.status
                recorder.record(info)

        def do_GET(self):
            self._forward()

        def do_POST(self):
            self._forward()

        def do_DELETE(self):
            self._forward()

        def do_PATCH(self):
            self._forward()

        def do_OPTIONS(self):
            self._forward()

    return ProxyHandler


def create_buggy_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    # Give a ~2K-token README/spec so multi-turn prefix caching savings are prominent
    spec_lines = [
        "# IntervalLedger Library Specification\n\n",
        "IntervalLedger computes merged numeric intervals and total covered length.\n\n",
        "## Architecture Notes\n",
    ]
    for i in range(60):
        spec_lines.append(
            f"- Design rule {i:02d}: keep merge operations deterministic, handle touching endpoints "
            f"without dropping adjacent coverage, and preserve input immutability across API calls.\n"
        )
    (repo_dir / "README.md").write_text("".join(spec_lines), encoding="utf-8")

    (repo_dir / "ledger.py").write_text(
        '''"""Simple interval ledger utility."""


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or touching [start, end] closed intervals."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        # BUG: uses strict '<' instead of '<=' so touching intervals fail to merge,
        # and does not take max(prev_end, end) properly for nested intervals!
        if start < prev_end:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def total_covered_length(intervals: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in merge_intervals(intervals))
''',
        encoding="utf-8",
    )
    (repo_dir / "test_ledger.py").write_text(
        '''import unittest
from ledger import merge_intervals, total_covered_length


class TestLedger(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(total_covered_length([]), 0)

    def test_overlap_and_touching(self):
        self.assertEqual(merge_intervals([(1, 4), (4, 6), (8, 10)]), [(1, 6), (8, 10)])
        self.assertEqual(total_covered_length([(1, 4), (4, 6), (8, 10)]), 7)

    def test_nested_interval(self):
        self.assertEqual(merge_intervals([(1, 10), (2, 5), (6, 8)]), [(1, 10)])
        self.assertEqual(total_covered_length([(1, 10), (2, 5), (6, 8)]), 9)


if __name__ == "__main__":
    unittest.main()
''',
        encoding="utf-8",
    )


def summarize_turns(turns: list[dict[str, Any]]) -> dict[str, Any]:
    warm_all = [t for t in turns[1:] if t.get("prompt_tokens", 0) > 0]
    tot_all_pt = sum(t["prompt_tokens"] for t in warm_all)
    tot_all_ct = sum(t["cached_tokens"] for t in warm_all)
    # Main agent conversation turns (excludes tiny <500-token parallel side-channel probes)
    agent_turns = [t for t in turns if t.get("prompt_tokens", 0) >= 500]
    agent_warm = agent_turns[1:]
    tot_ag_pt = sum(t["prompt_tokens"] for t in agent_warm)
    tot_ag_ct = sum(t["cached_tokens"] for t in agent_warm)
    # Steady-state warm turns (after initial file reads enter context)
    steady = agent_turns[2:] if len(agent_turns) >= 3 else agent_warm
    tot_st_pt = sum(t["prompt_tokens"] for t in steady)
    tot_st_ct = sum(t["cached_tokens"] for t in steady)
    return {
        "num_llm_turns": len(turns),
        "agent_turns": len(agent_turns),
        "warm_turns": len(agent_warm),
        "warm_prompt_tokens_total": tot_ag_pt,
        "warm_cached_tokens_total": tot_ag_ct,
        "warm_cache_hit_rate_pct": round(100.0 * tot_ag_ct / tot_ag_pt, 2) if tot_ag_pt else 0.0,
        "steady_state_hit_rate_pct": round(100.0 * tot_st_ct / tot_st_pt, 2) if tot_st_pt else 0.0,
        "raw_warm_cache_hit_rate_pct": round(100.0 * tot_all_ct / tot_all_pt, 2) if tot_all_pt else 0.0,
        "turns": turns,
    }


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


def run_codex_test(proxy_url: str, recorder: TelemetryRecorder, codex_bin: Path) -> dict[str, Any]:
    print("\n=== Suite D.3a: Live codex Multi-Turn Run (isolated temp HOME) ===", flush=True)
    recorder.reset()
    with tempfile.TemporaryDirectory(prefix="glimmer_codex_") as tmp:
        tmp_path = Path(tmp)
        home_dir = tmp_path / "home"
        codex_dir = home_dir / ".codex"
        repo_dir = tmp_path / "repo"
        tmp_dir = tmp_path / "tmp"
        codex_dir.mkdir(parents=True)
        tmp_dir.mkdir(parents=True)
        create_buggy_repo(repo_dir)
        subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)

        (codex_dir / "config.toml").write_text(
            f'''model = "muse-glimmer-1.5-30b-fitq"
model_provider = "glimmer_local"
model_reasoning_effort = "low"

[model_providers.glimmer_local]
name = "glimmer-hip"
base_url = "{proxy_url}/v1"
env_key = "GLIMMER_API_KEY"
wire_api = "responses"
''',
            encoding="utf-8",
        )
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(home_dir),
            "TMPDIR": str(tmp_dir),
            "CODEX_HOME": str(codex_dir),
            "GLIMMER_API_KEY": "glimmer-local",
        }
        cmd = [
            str(codex_bin), "exec",
            "--skip-git-repo-check",
            "--approve-for-me",
            "-C", str(repo_dir),
            "Read README.md, ledger.py, and test_ledger.py. Fix the bug in ledger.py, run python3 -m unittest test_ledger.py to confirm all tests pass, and summarize the fix in one sentence.",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=repo_dir, env=env, capture_output=True, text=True, timeout=300)
        wall_s = time.perf_counter() - t0
        unit = subprocess.run(["python3", "-m", "unittest", "test_ledger.py"], cwd=repo_dir, capture_output=True, text=True)
        turns = recorder.snapshot()
        summary = summarize_turns(turns)
        summary.update({
            "harness": "codex",
            "exit_code": proc.returncode,
            "tests_passed": unit.returncode == 0,
            "wall_s": round(wall_s, 2),
            "stdout_tail": proc.stdout[-500:],
            "stderr_tail": proc.stderr[-500:] if proc.returncode != 0 else "",
        })
        print(f"  [codex] exit={proc.returncode} tests_passed={summary['tests_passed']} "
              f"turns={summary['num_llm_turns']} warm_hit={summary['warm_cache_hit_rate_pct']:.2f}% wall={wall_s:.1f}s", flush=True)
        return summary


def run_omp_test(proxy_url: str, recorder: TelemetryRecorder, omp_bin: Path) -> dict[str, Any]:
    print("\n=== Suite D.3b: Live oh-my-pi (omp) Multi-Turn Run (isolated temp HOME) ===", flush=True)
    recorder.reset()
    with tempfile.TemporaryDirectory(prefix="glimmer_omp_") as tmp:
        tmp_path = Path(tmp)
        home_dir = tmp_path / "home"
        omp_dir = home_dir / ".omp" / "agent"
        repo_dir = tmp_path / "repo"
        tmp_dir = tmp_path / "tmp"
        omp_dir.mkdir(parents=True)
        tmp_dir.mkdir(parents=True)
        create_buggy_repo(repo_dir)

        (omp_dir / "models.yml").write_text(
            f'''providers:
  glimmer-local:
    baseUrl: "{proxy_url}/v1"
    apiKey: "glimmer-local"
    api: openai-completions
    models:
      - id: muse-glimmer-1.5-30b-fitq
        name: Muse-Glimmer-1.5-30B FITQ
        reasoning: true
        input: ["text", "image"]
        contextWindow: 262144
        maxTokens: 8192
''',
            encoding="utf-8",
        )
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(home_dir),
            "TMPDIR": str(tmp_dir),
        }
        cmd = [
            str(omp_bin),
            "--model", "glimmer-local/muse-glimmer-1.5-30b-fitq",
            "--thinking", "low",
            "--offline", "--no-title", "--no-session",
            "--no-extensions", "--no-skills", "--no-rules",
            "--no-context-files", "--no-lsp", "--no-pty",
            "--cwd", str(repo_dir),
            "-p",
            "Read README.md, ledger.py, and test_ledger.py. Fix the bug in ledger.py, run python3 -m unittest test_ledger.py to confirm all tests pass, and summarize the fix in one sentence.",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=repo_dir, env=env, capture_output=True, text=True, timeout=300)
        wall_s = time.perf_counter() - t0
        unit = subprocess.run(["python3", "-m", "unittest", "test_ledger.py"], cwd=repo_dir, capture_output=True, text=True)
        turns = recorder.snapshot()
        summary = summarize_turns(turns)
        summary.update({
            "harness": "omp",
            "exit_code": proc.returncode,
            "tests_passed": unit.returncode == 0,
            "wall_s": round(wall_s, 2),
            "stdout_tail": proc.stdout[-500:],
            "stderr_tail": proc.stderr[-500:] if proc.returncode != 0 else "",
        })
        print(f"  [omp]   exit={proc.returncode} tests_passed={summary['tests_passed']} "
              f"turns={summary['num_llm_turns']} warm_hit={summary['warm_cache_hit_rate_pct']:.2f}% wall={wall_s:.1f}s", flush=True)
        return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--output", type=Path, default=DATA_DIR / "suite_d_live_harnesses.json")
    ap.add_argument("--codex-bin", type=Path, default=None, help="Path to codex binary (auto-detected via PATH if omitted)")
    ap.add_argument("--omp-bin", type=Path, default=None, help="Path to omp binary (auto-detected via PATH if omitted)")
    args = ap.parse_args()

    codex_bin = _resolve_tool(args.codex_bin, "codex", ".local/bin/codex")
    omp_bin = _resolve_tool(args.omp_bin, "omp", ".bun/bin/omp")

    srv_port = find_free_port()
    proxy_port = find_free_port()
    cmd = [
        str(args.binary), "--host", "127.0.0.1", "--port", str(srv_port),
        "--kv-mode", "q8", "--max-context", "262144", "--effort", "low", "--no-disk-cache",
    ]
    print(f"[Suite D.3] Launching glimmer-serve on :{srv_port} + telemetry proxy on :{proxy_port}...", flush=True)
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    recorder = TelemetryRecorder("127.0.0.1", srv_port)
    proxy = ThreadingHTTPServer(("127.0.0.1", proxy_port), make_proxy_handler(recorder))
    pthread = threading.Thread(target=proxy.serve_forever, daemon=True)
    pthread.start()

    try:
        wait_ready(srv_port, proc)
        proxy_url = f"http://127.0.0.1:{proxy_port}"
        codex_res = run_codex_test(proxy_url, recorder, codex_bin)
        omp_res = run_omp_test(proxy_url, recorder, omp_bin)
    finally:
        proxy.shutdown()
        pthread.join(timeout=5)
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out = {"codex": codex_res, "omp": omp_res}
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Suite D.3] Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
