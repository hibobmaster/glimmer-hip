#!/usr/bin/env python3
"""
Suite A runner for glimmer-hip:
  1. Extract upstream 7-domain + Overall FITQ eval table from eval_report.json
  2. Run glimmer-bench --only vram, --only prefill, --only decode, --only vision
  3. Parse and write structured CSV/JSON files into benchmarks/data/
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data"
EVAL_REPORT = ROOT / "models" / "Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB" / "eval_report.json"
BENCH_BIN = ROOT / "build" / "glimmer-bench"


def extract_quant_fidelity() -> dict:
    with EVAL_REPORT.open("r", encoding="utf-8") as f:
        rep = json.load(f)

    # Search for per-domain metrics in eval_report.json
    domain_metrics = {}
    if isinstance(rep.get("domains"), dict):
        domain_metrics = rep["domains"]
    elif isinstance(rep.get("by_domain"), dict):
        domain_metrics = rep["by_domain"]
    elif isinstance(rep.get("metrics_by_domain"), dict):
        domain_metrics = rep["metrics_by_domain"]

    if not domain_metrics:
        # Fallback: scan top-level keys for dicts containing kl_mean/top1_match
        for k, v in rep.items():
            if isinstance(v, dict) and k in ("domain_metrics", "per_domain"):
                domain_metrics = v
                break

    rows = []
    for dom in sorted(domain_metrics.keys()):
        m = domain_metrics[dom]
        rows.append({
            "domain": dom,
            "kl_mean": m.get("kl_mean"),
            "rev_kl_mean": m.get("rev_kl_mean"),
            "top1_match": m.get("top1_match"),
            "top5_match": m.get("top5_match"),
            "ppl_orig": m.get("ppl_orig"),
            "ppl_quant": m.get("ppl_quant"),
            "tokens": m.get("tokens_evaluated") or m.get("scored_tokens"),
        })

    overall = rep["metrics"]
    out = {
        "source": str(EVAL_REPORT.relative_to(ROOT)),
        "activation_route": rep.get("activation_route"),
        "scored_tokens": rep.get("scored_tokens"),
        "total_valid_tokens": rep.get("total_valid_tokens"),
        "rows_total": rep.get("text", {}).get("rows"),
        "passes": rep.get("text", {}).get("passes"),
        "sub_domains_count": len(rep.get("text", {}).get("sub_domains", {})),
        "domains": rows,
        "teacher_noise_floor": {
            "kl_mean": (rep.get("teacher_noise_floor") or {}).get("kl_mean"),
            "rows": (rep.get("teacher_noise_floor") or {}).get("rows"),
        },
        "overall": {
            "kl_mean": overall["kl_mean"],
            "rev_kl_mean": overall["rev_kl_mean"],
            "top1_match": overall["top1_match"],
            "top5_match": overall["top5_match"],
            "ppl_orig": overall["ppl_orig"],
            "ppl_quant": overall["ppl_quant"],
            "delta_ppl": overall["delta_ppl"],
            "rel_delta_ppl_pct": overall["rel_delta_ppl_pct"],
            "hc_flip_rate": overall.get("hc_flip_rate"),
        },
        "eval_report_keys": sorted(rep.keys()),
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (DATA_DIR / "suite_a_quant_fidelity.json").open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Suite A] Extracted quant fidelity: {len(rows)} domains, Overall KL={overall['kl_mean']:.6f}, "
          f"Top-1={overall['top1_match']*100:.3f}%, scored_tokens={rep.get('scored_tokens')}")
    return out


def run_bench_mode(mode: str, raw_log_path: Path) -> str:
    cmd = [str(BENCH_BIN), "--only", mode]
    print(f"[Suite A] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    text = proc.stdout
    if proc.stderr:
        text += "\n[STDERR]\n" + proc.stderr
    with raw_log_path.open("a", encoding="utf-8") as f:
        f.write(f"\n===== MODE: {mode} =====\n")
        f.write(text)
    print(proc.stdout, flush=True)
    return proc.stdout


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    quant = extract_quant_fidelity()

    raw_log = DATA_DIR / "suite_a_raw.log"
    raw_log.write_text("", encoding="utf-8")

    out_vram = run_bench_mode("vram", raw_log)
    out_prefill = run_bench_mode("prefill", raw_log)
    out_decode = run_bench_mode("decode", raw_log)
    out_vision = run_bench_mode("vision", raw_log)

    # Parse VRAM ledger
    vram_rows = []
    main_w = re.search(r"Main Weights:\s+([0-9.]+)\s+GiB VRAM\s+\|\s+Workspace:\s+([0-9.]+)\s+GiB", out_vram)
    draft_w = re.search(r"Drafter Weights:\s+([0-9.]+)\s+GiB VRAM\s+\|\s+Cache/WS:\s+([0-9.]+)\s+GiB", out_vram)
    for m in re.finditer(
        r"\[([^\]]+?)\s*\]\s+KV_VRAM=([0-9.]+)\s+GiB\s+\|\s+KV_Host=([0-9.]+)\s+GiB\s+\|\s+"
        r"Total_GPU=([0-9.]+)\s+GiB\s+\|\s+Host_RSS=([0-9.]+)\s+GiB",
        out_vram,
    ):
        vram_rows.append({
            "mode": m.group(1).strip(),
            "kv_vram_gib": float(m.group(2)),
            "kv_host_gib": float(m.group(3)),
            "total_gpu_gib": float(m.group(4)),
            "host_rss_gib": float(m.group(5)),
        })
    with (DATA_DIR / "suite_a_vram.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "kv_vram_gib", "kv_host_gib", "total_gpu_gib", "host_rss_gib"])
        w.writeheader()
        w.writerows(vram_rows)

    # Parse Prefill
    prefill_rows = []
    for m in re.finditer(r"Prefill\s+(\d+)\s+tok:\s+([0-9.]+)\s+ms\s+\(\s*([0-9.]+)\s+tok/s\)", out_prefill):
        prefill_rows.append({
            "prompt_tokens": int(m.group(1)),
            "kv_mode": "q8@256K",
            "latency_ms": float(m.group(2)),
            "prefill_tok_s": float(m.group(3)),
            "source": "glimmer-bench",
        })
    with (DATA_DIR / "suite_a_prefill.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["prompt_tokens", "kv_mode", "latency_ms", "prefill_tok_s", "source"])
        w.writeheader()
        w.writerows(prefill_rows)

    # Parse Decode (5 domains x T=0.0 & T=1.0)
    decode_rows = []
    last_ar = {}
    for m in re.finditer(
        r"\[([^\|]+?)\s*\|\s*T=0\.0\]\s+AR=\s*([0-9.]+)\s+tok/s\s+\(bw=([0-9.]+)%\)\s*\|\s*"
        r"DFlash-2=\s*([0-9.]+)\s+tok/s\s+\(([0-9.]+)x\)\s*\|\s*tau=([0-9.]+)\s*\|\s*"
        r"step/s=([0-9.]+)\s*\|\s*diff=(\d+)/(\d+)",
        out_decode,
    ):
        dom = m.group(1).strip()
        last_ar[dom] = float(m.group(2))
        decode_rows.append({
            "domain": dom,
            "sampling": "greedy_T0",
            "ar_tok_s": float(m.group(2)),
            "ar_bw_pct": float(m.group(3)),
            "dflash2_tok_s": float(m.group(4)),
            "speedup": float(m.group(5)),
            "tau": float(m.group(6)),
            "step_s": float(m.group(7)),
            "diff": int(m.group(8)),
            "tokens": int(m.group(9)),
        })
    for m in re.finditer(
        r"\[([^\|]+?)\s*\|\s*T=1\.0\]\s+DFlash-2=\s*([0-9.]+)\s+tok/s\s+\(([0-9.]+)x vs AR\)\s*\|\s*"
        r"tau=([0-9.]+)\s*\|\s*step/s=([0-9.]+)\s*\|\s*toks=(\d+)",
        out_decode,
    ):
        dom = m.group(1).strip()
        ar_t = last_ar.get(dom, 0.0)
        decode_rows.append({
            "domain": dom,
            "sampling": "sampled_T1",
            "ar_tok_s": ar_t,
            "ar_bw_pct": "",
            "dflash2_tok_s": float(m.group(2)),
            "speedup": float(m.group(3)),
            "tau": float(m.group(4)),
            "step_s": float(m.group(5)),
            "diff": "",
            "tokens": int(m.group(6)),
        })
    with (DATA_DIR / "suite_a_decode.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["domain", "sampling", "ar_tok_s", "ar_bw_pct", "dflash2_tok_s",
                        "speedup", "tau", "step_s", "diff", "tokens"],
        )
        w.writeheader()
        w.writerows(decode_rows)

    # Parse Vision
    vision_rows = []
    for m in re.finditer(
        r"\[([^\]]+?)\s*\]\s+patches=\s*(\d+)\s*\|\s*img_toks=\s*(\d+)\s*\|\s*pre_ms=\s*([0-9.]+)\s*\|\s*"
        r"total_ms=\s*([0-9.]+)\s*\|\s*compute_ms=\s*([0-9.]+)\s*\|\s*cache_hit_ms=([0-9.]+)\s*\|\s*"
        r"trans_mib=\s*([0-9.]+)\s*\|\s*peak_gpu=([0-9.]+)\s+GiB\s*\|\s*idle_gpu=([0-9.]+)\s+GiB\s*\|\s*"
        r"dbl_buf=(true|false)",
        out_vision,
    ):
        vision_rows.append({
            "resolution": m.group(1).strip(),
            "num_patches": int(m.group(2)),
            "num_image_tokens": int(m.group(3)),
            "preprocess_ms": float(m.group(4)),
            "total_ms": float(m.group(5)),
            "compute_ms": float(m.group(6)),
            "cache_hit_ms": float(m.group(7)),
            "transient_vram_mib": float(m.group(8)),
            "peak_gpu_gib": float(m.group(9)),
            "idle_gpu_gib": float(m.group(10)),
            "double_buffered": m.group(11) == "true",
        })
    with (DATA_DIR / "suite_a_vision.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["resolution", "num_patches", "num_image_tokens", "preprocess_ms",
                        "total_ms", "compute_ms", "cache_hit_ms", "transient_vram_mib",
                        "peak_gpu_gib", "idle_gpu_gib", "double_buffered"],
        )
        w.writeheader()
        w.writerows(vision_rows)

    summary = {
        "static_vram_gib": {
            "main_weights": float(main_w.group(1)) if main_w else 0.0,
            "main_workspace": float(main_w.group(2)) if main_w else 0.0,
            "drafter_weights": float(draft_w.group(1)) if draft_w else 0.0,
            "drafter_cache_ws": float(draft_w.group(2)) if draft_w else 0.0,
            "vision_permanent": 0.0,
        },
        "vram_modes": vram_rows,
        "prefill": prefill_rows,
        "decode": decode_rows,
        "vision": vision_rows,
        "quant_fidelity_overall": quant["overall"],
    }
    with (DATA_DIR / "suite_a_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[Suite A] Done: {len(vram_rows)} vram, {len(prefill_rows)} prefill, "
          f"{len(decode_rows)} decode, {len(vision_rows)} vision rows saved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
