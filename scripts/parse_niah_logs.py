#!/usr/bin/env python3
"""Parse Suite C.1 NIAH logs into suite_c_niah.csv and update suite_a_prefill.csv / suite_a_summary.json."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "data"


def parse_log(text: str, engine_tag: str) -> list[dict]:
    cur_suite = ""
    rows = []
    for line in text.splitlines():
        ms = re.search(r"=== NIAH Suite:\s*([^(]+?)\s*\(", line)
        if ms:
            cur_suite = ms.group(1).strip()
            continue
        md = re.search(
            r"\[Depth\s+(\d+)%\]\s+len=(\d+)\s+\|\s+UUID=([0-9a-f-]+)\s+\|\s+(PASS|FAIL)\s+\|\s+"
            r"prefill=([0-9.]+)s\s+\(([0-9.]+)\s+tok/s\)\s+\|\s+"
            r"decode=(\d+)\s+toks\s+\(([0-9.]+)\s+tok/s,\s+tau=([0-9.]+)\)",
            line,
        )
        if md and cur_suite:
            rows.append({
                "suite": cur_suite,
                "depth_pct": int(md.group(1)),
                "prompt_tokens": int(md.group(2)),
                "uuid": md.group(3),
                "passed": md.group(4) == "PASS",
                "prefill_s": float(md.group(5)),
                "prefill_tok_s": float(md.group(6)),
                "decode_toks": int(md.group(7)),
                "decode_tok_s": float(md.group(8)),
                "tau": float(md.group(9)),
                "engine": engine_tag,
            })
    return rows


def main() -> int:
    log_files = [
        DATA / "niah_final_256k.log",
        DATA / "niah_final_512k.log",
        DATA / "niah_final_1m.log",
    ]
    combined = []
    for lf in log_files:
        if lf.is_file():
            combined.append(lf.read_text(encoding="utf-8"))
    full_text = "\n".join(combined)
    (DATA / "niah_final.log").write_text(full_text, encoding="utf-8")

    rows = parse_log(full_text, "final")

    suite_order = {"256K q8": 0, "512K q4": 1, "1M q4-tiered": 2}
    rows.sort(key=lambda r: (suite_order.get(r["suite"], 99), r["depth_pct"]))

    out_csv = DATA / "suite_c_niah.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["suite", "depth_pct", "prompt_tokens", "uuid", "passed",
                        "prefill_s", "prefill_tok_s", "decode_toks", "decode_tok_s", "tau", "engine"],
        )
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_csv.relative_to(ROOT)}")

    # Update suite_a_prefill.csv & suite_a_summary.json STRICTLY from engine == "final"
    pf_csv = DATA / "suite_a_prefill.csv"
    with pf_csv.open("r", newline="", encoding="utf-8") as f:
        existing = [r for r in csv.DictReader(f) if r.get("source") == "glimmer-bench"]

    mode_map = {
        "256K q8": ("q8@256K", 260000),
        "512K q4": ("q4@512K", 520000),
        "1M q4-tiered": ("q4-tiered@1M", 1044000),
    }
    for suite_name, (kv_mode, _p) in mode_map.items():
        sub = [r for r in rows if r["suite"] == suite_name and r["engine"] == "final"]
        if not sub:
            continue
        existing.append({
            "prompt_tokens": int(median([r["prompt_tokens"] for r in sub])),
            "kv_mode": kv_mode,
            "latency_ms": round(median([r["prefill_s"] * 1000.0 for r in sub]), 1),
            "prefill_tok_s": round(median([r["prefill_tok_s"] for r in sub]), 1),
            "source": "niah-final",
        })

    existing.sort(key=lambda r: int(r["prompt_tokens"]))
    with pf_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["prompt_tokens", "kv_mode", "latency_ms", "prefill_tok_s", "source"])
        w.writeheader()
        w.writerows(existing)

    sa_path = DATA / "suite_a_summary.json"
    if sa_path.is_file():
        sa = json.loads(sa_path.read_text(encoding="utf-8"))
        sa["prefill"] = [
            {
                "prompt_tokens": int(r["prompt_tokens"]),
                "kv_mode": r["kv_mode"],
                "latency_ms": float(r["latency_ms"]),
                "prefill_tok_s": float(r["prefill_tok_s"]),
                "source": r["source"],
            }
            for r in existing
        ]
        sa_path.write_text(json.dumps(sa, indent=2), encoding="utf-8")
    print(f"Updated {pf_csv.relative_to(ROOT)} ({len(existing)} total prefill points)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
