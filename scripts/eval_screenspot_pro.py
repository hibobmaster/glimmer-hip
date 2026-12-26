#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "huggingface_hub>=0.30.0",
#   "pillow>=11.0.0",
# ]
# ///
"""
Suite F.2: Deterministic stratified single-GPU ScreenSpot-Pro (Original, Single-Turn No-Tool)
evaluation (n=230/1581, k=1, seed=42).

Downloads annotations from likaixin/ScreenSpot-Pro into benchmarks/datasets/screenspot_pro/,
performs deterministic Hamilton largest-remainder stratified sampling across all 26 suites
(23 professional apps + 3 OS suites, spanning all 6 categories) balanced proportionally across
text/icon UI types with seed=42, downloads only the required PNG screenshots, applies lossless
PNG preprocessing (proportional downscale only if max(W, H) > 4096), prompts for normalized
[0, 1000] JSON point coordinates, grades exact point-in-box in original pixel space, writes
resumable JSONL checkpoints under benchmarks/data/screenspot_pro_results.jsonl, and updates
benchmarks/data/suite_f_summary.json with exact 95% Wilson confidence intervals.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import random
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data"
CACHE_DIR = ROOT / "benchmarks" / "datasets" / "screenspot_pro"
REPO_ID = "likaixin/ScreenSpot-Pro"

SEED = 42
TARGET_N = 230
MAX_IMAGE_EDGE = 4096


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def largest_remainder_alloc(counts: dict[str, int], target: int) -> dict[str, int]:
    """Deterministic Hamilton largest-remainder proportional allocation."""
    total = sum(counts.values())
    assert total >= target > 0
    exact = {k: (counts[k] * target) / total for k in sorted(counts)}
    alloc = {k: min(counts[k], int(math.floor(exact[k]))) for k in exact}
    rem = target - sum(alloc.values())
    order = sorted(
        (k for k in exact if alloc[k] < counts[k]),
        key=lambda k: (-(exact[k] - math.floor(exact[k])), k),
    )
    for k in order[:rem]:
        alloc[k] += 1
    assert sum(alloc.values()) == target
    return alloc


def fetch_vision_metrics(metrics_url: str) -> dict[str, float]:
    try:
        with urllib.request.urlopen(metrics_url, timeout=10) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        v = obj.get("vision") or {}
        return {
            "encode_count": float(v.get("encode_count", 0)),
            "total_encode_ms": float(v.get("total_encode_ms", 0.0)),
            "cache_hits": float(v.get("cache_hits", 0)),
        }
    except Exception:
        return {"encode_count": 0.0, "total_encode_ms": 0.0, "cache_hits": 0.0}


def load_annotations() -> list[dict[str, Any]]:
    ann_dir = CACHE_DIR / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    files = sorted(
        f for f in api.list_repo_files(REPO_ID, repo_type="dataset")
        if f.startswith("annotations/") and f.endswith(".json")
    )
    assert len(files) >= 20, f"Unexpected ScreenSpot-Pro annotations count: {len(files)}"
    all_items: list[dict[str, Any]] = []
    for rel in files:
        local_p = CACHE_DIR / rel
        if not local_p.is_file():
            hf_hub_download(
                repo_id=REPO_ID,
                filename=rel,
                repo_type="dataset",
                local_dir=str(CACHE_DIR),
            )
        arr = json.loads(local_p.read_text(encoding="utf-8"))
        for it in arr:
            all_items.append(it)
    return all_items


def sample_stratified(all_items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    total_n = len(all_items)
    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in all_items:
        by_app[str(it["application"])].append(it)

    app_counts = {a: len(v) for a, v in by_app.items()}
    app_alloc = largest_remainder_alloc(app_counts, TARGET_N)

    rng = random.Random(SEED)
    selected: list[dict[str, Any]] = []
    for app in sorted(by_app.keys()):
        items = by_app[app]
        target_app = app_alloc[app]
        by_ui: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_ui[str(it["ui_type"])].append(it)
        ui_counts = {u: len(v) for u, v in by_ui.items()}
        ui_alloc = largest_remainder_alloc(ui_counts, target_app)
        for ui in sorted(by_ui.keys()):
            bucket = sorted(by_ui[ui], key=lambda x: str(x["id"]))
            selected.extend(rng.sample(bucket, ui_alloc[ui]))

    assert len(selected) == TARGET_N, f"Expected {TARGET_N}, got {len(selected)}"
    # Assign stable original sample_idx before grouping by image path for ViT cache locality
    for i, it in enumerate(selected):
        it["_sample_idx"] = i
    return selected, total_n


def pick_sanity_items(all_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    wanted_groups = ["CAD", "Creative", "Dev", "OS", "Office"]
    picks: list[dict[str, Any]] = []
    for g in wanted_groups:
        cands = sorted(
            (it for it in all_items if str(it["group"]) == g),
            key=lambda x: str(x["id"]),
        )
        if cands:
            it = dict(cands[0])
            it["_sample_idx"] = len(picks)
            picks.append(it)
    return picks


def ensure_image_local(img_filename: str) -> Path:
    rel = f"images/{img_filename}"
    local_p = CACHE_DIR / rel
    if not local_p.is_file():
        hf_hub_download(
            repo_id=REPO_ID,
            filename=rel,
            repo_type="dataset",
            local_dir=str(CACHE_DIR),
        )
    return local_p


def encode_screenshot_png(img_path: Path) -> tuple[str, tuple[int, int], tuple[int, int]]:
    with Image.open(img_path) as im:
        orig_w, orig_h = im.size
        rgb = im.convert("RGB")
        if max(orig_w, orig_h) > MAX_IMAGE_EDGE:
            scale = MAX_IMAGE_EDGE / float(max(orig_w, orig_h))
            sent_w = max(1, int(round(orig_w * scale)))
            sent_h = max(1, int(round(orig_h * scale)))
            rgb = rgb.resize((sent_w, sent_h), Image.Resampling.LANCZOS)
        else:
            sent_w, sent_h = orig_w, orig_h
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}", (orig_w, orig_h), (sent_w, sent_h)


def build_prompt(instruction: str) -> str:
    return (
        "You are a GUI grounding assistant. Inspect the desktop screenshot carefully and locate the exact UI element described below.\n\n"
        f"Instruction: {instruction}\n\n"
        "Return the target click coordinates as a JSON object using normalized integer coordinates in [0, 1000], "
        "where (0, 0) is the top-left corner of the image and (1000, 1000) is the bottom-right corner of the image.\n"
        "Put the final answer on the last line strictly in this format:\n"
        '{"x": <integer 0..1000>, "y": <integer 0..1000>}'
    )


def parse_xy_coords(text: str) -> tuple[float | None, float | None]:
    if not text:
        return (None, None)

    # 1. Last JSON object containing numeric "x" and "y"
    obj_matches = re.findall(r"\{[^{}]*\}", text)
    for raw in reversed(obj_matches):
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if isinstance(obj, dict):
            if "x" in obj and "y" in obj:
                try:
                    return (float(obj["x"]), float(obj["y"]))
                except Exception:
                    pass
            if "point" in obj and isinstance(obj["point"], list) and len(obj["point"]) == 2:
                try:
                    return (float(obj["point"][0]), float(obj["point"][1]))
                except Exception:
                    pass

    # 2. Fallback: regex {"x": ..., "y": ...} with lenient spacing/quotes
    ms = re.findall(
        r"""["']?x["']?\s*[:=]\s*(-?\d+(?:\.\d+)?)\s*[,;]\s*["']?y["']?\s*[:=]\s*(-?\d+(?:\.\d+)?)""",
        text,
        flags=re.IGNORECASE,
    )
    if ms:
        return (float(ms[-1][0]), float(ms[-1][1]))

    # 3. Fallback: final [x, y] or (x, y) pair
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines[-5:]):
        m = re.findall(r"[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]", ln)
        if m:
            return (float(m[-1][0]), float(m[-1][1]))

    return (None, None)


def query_server(url: str, data_uri: str, instruction: str, max_tokens: int, seed: int) -> dict[str, Any]:
    payload = {
        "model": "muse-glimmer-1.5-30b-fitq",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": build_prompt(instruction)},
                ],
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
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.loads(resp.read().decode("utf-8"))


def summarize_subset(recs: list[dict[str, Any]], total_n: int | None = None) -> dict[str, Any]:
    n = len(recs)
    k = sum(1 for r in recs if r["correct"])
    lo, hi = wilson_ci95(k, n)
    out: dict[str, Any] = {
        "correct": k,
        "n": n,
        "accuracy_pct": round(100.0 * k / max(1, n), 2),
        "ci95_low": lo,
        "ci95_high": hi,
    }
    if total_n is not None:
        out["N"] = total_n
    return out


def write_summary_atomic(recs: list[dict[str, Any]], all_items: list[dict[str, Any]], max_tokens: int) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sp = DATA_DIR / "suite_f_summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}

    tot_by_ui: dict[str, int] = defaultdict(int)
    tot_by_grp: dict[str, int] = defaultdict(int)
    tot_by_app: dict[str, int] = defaultdict(int)
    for it in all_items:
        tot_by_ui[str(it["ui_type"])] += 1
        tot_by_grp[str(it["group"])] += 1
        tot_by_app[str(it["application"])] += 1

    cold_vit_ms = [r["vit_encode_ms_delta"] for r in recs if r.get("vit_encodes_delta", 0) > 0]
    n = max(1, len(recs))
    overall = summarize_subset(recs, len(all_items))
    overall.update({
        "mean_vit_encode_ms": round(sum(cold_vit_ms) / max(1, len(cold_vit_ms)), 1) if cold_vit_ms else 0.0,
        "total_vit_encodes": sum(r.get("vit_encodes_delta", 0) for r in recs),
        "total_vit_cache_hits": sum(r.get("vit_cache_hits_delta", 0) for r in recs),
        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in recs) / n, 1),
        "mean_decode_tok_s": round(sum(r["decode_tok_per_sec"] for r in recs) / n, 2),
        "mean_tau": round(sum(r["avg_accept_len"] for r in recs) / n, 3),
        "total_wall_s": round(sum(r["elapsed_s"] for r in recs), 1),
    })

    summary["screenspot_pro"] = {
        "dataset": "likaixin/ScreenSpot-Pro",
        "protocol": "original_single_turn_no_tool_stratified_k1",
        "seed": SEED,
        "k": 1,
        "sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "reasoning_effort": "xhigh",
            "max_tokens": max_tokens,
        },
        "overall": overall,
        "unparsed_count": sum(1 for r in recs if r["raw_x"] is None or r["raw_y"] is None),
        "by_ui_type": {
            u: summarize_subset([r for r in recs if r["ui_type"] == u], tot_by_ui[u])
            for u in sorted(tot_by_ui.keys())
        },
        "by_group": {
            g: summarize_subset([r for r in recs if r["group"] == g], tot_by_grp[g])
            for g in sorted(tot_by_grp.keys())
        },
        "by_application": {
            a: summarize_subset([r for r in recs if r["application"] == a], tot_by_app[a])
            for a in sorted(tot_by_app.keys())
        },
    }
    tmp = sp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, sp)


def run_item(url: str, metrics_url: str, item: dict[str, Any], max_tokens: int) -> tuple[dict[str, Any], str]:
    img_path = ensure_image_local(str(item["img_filename"]))
    data_uri, (orig_w, orig_h), (sent_w, sent_h) = encode_screenshot_png(img_path)

    m_before = fetch_vision_metrics(metrics_url)
    t0 = time.monotonic()
    resp = query_server(url, data_uri, str(item["instruction"]), max_tokens, seed=SEED + int(item["_sample_idx"]))
    elapsed = time.monotonic() - t0
    m_after = fetch_vision_metrics(metrics_url)

    ch = resp["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    raw_x, raw_y = parse_xy_coords(content)
    if raw_x is None or raw_y is None:
        raw_x, raw_y = parse_xy_coords(reasoning)

    x1, y1, x2, y2 = [float(v) for v in item["bbox"]]
    if raw_x is not None and raw_y is not None:
        pred_x = (raw_x / 1000.0) * orig_w
        pred_y = (raw_y / 1000.0) * orig_h
        ok = (x1 <= pred_x <= x2) and (y1 <= pred_y <= y2)
    else:
        pred_x = None
        pred_y = None
        ok = False

    u = resp.get("usage") or {}
    tm = resp.get("timings") or {}
    rec = {
        "id": str(item["id"]),
        "application": str(item["application"]),
        "group": str(item["group"]),
        "ui_type": str(item["ui_type"]),
        "platform": str(item.get("platform", "")),
        "img_filename": str(item["img_filename"]),
        "orig_size": [orig_w, orig_h],
        "sent_size": [sent_w, sent_h],
        "bbox": [x1, y1, x2, y2],
        "raw_x": raw_x,
        "raw_y": raw_y,
        "pred_x": round(pred_x, 1) if pred_x is not None else None,
        "pred_y": round(pred_y, 1) if pred_y is not None else None,
        "correct": ok,
        "finish_reason": ch.get("finish_reason"),
        "prompt_tokens": int(u.get("prompt_tokens", 0)),
        "completion_tokens": int(u.get("completion_tokens", 0)),
        "vit_encodes_delta": int(round(m_after["encode_count"] - m_before["encode_count"])),
        "vit_encode_ms_delta": round(m_after["total_encode_ms"] - m_before["total_encode_ms"], 1),
        "vit_cache_hits_delta": int(round(m_after["cache_hits"] - m_before["cache_hits"])),
        "decode_tok_per_sec": round(float(tm.get("decode_tok_per_sec", 0.0)), 2),
        "avg_accept_len": round(float(tm.get("avg_accept_len", 0.0)), 3),
        "elapsed_s": round(elapsed, 2),
    }
    return rec, content


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18090/v1/chat/completions")
    ap.add_argument("--metrics-url", default="http://127.0.0.1:18090/v1/metrics")
    ap.add_argument("--output", type=Path, default=DATA_DIR / "screenspot_pro_results.jsonl")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--sanity-check", action="store_true", help="Run 5-item coordinate convention dry check")
    args = ap.parse_args()

    print("Loading ScreenSpot-Pro annotations...", flush=True)
    all_items = load_annotations()
    print(f"Loaded {len(all_items)} total ScreenSpot-Pro annotations.", flush=True)

    if args.sanity_check:
        picks = pick_sanity_items(all_items)
        print(f"\n=== SCREENSPOT-PRO 5-ITEM COORDINATE SANITY GATE ===", flush=True)
        passed = 0
        for i, it in enumerate(picks, 1):
            rec, content = run_item(args.url, args.metrics_url, it, args.max_tokens)
            if rec["correct"]:
                passed += 1
            print(
                f"[{i}/{len(picks)}] {rec['id']} ({rec['group']}/{rec['ui_type']}) "
                f"orig={rec['orig_size']} sent={rec['sent_size']}\n"
                f"  raw_xy=({rec['raw_x']}, {rec['raw_y']}) -> px=({rec['pred_x']}, {rec['pred_y']}) "
                f"bbox={rec['bbox']} -> {'PASS' if rec['correct'] else 'FAIL'}\n"
                f"  vit={rec['vit_encode_ms_delta']:.0f}ms toks={rec['completion_tokens']} "
                f"tps={rec['decode_tok_per_sec']:.1f} t={rec['elapsed_s']:.1f}s\n"
                f"  content={content.strip()[:220]!r}",
                flush=True,
            )
        print(f"=== SANITY GATE RESULT: {passed}/{len(picks)} ===", flush=True)
        return 0

    selected, total_n = sample_stratified(all_items)
    # Sort execution order by img_filename for deterministic ViT LRU cache locality
    ordered = sorted(selected, key=lambda x: (str(x["img_filename"]), str(x["id"])))

    # Pre-download only required screenshots
    unique_imgs = sorted({str(it["img_filename"]) for it in ordered})
    print(f"Stratified n={len(ordered)}/{total_n} across {len({it['application'] for it in ordered})} suites "
          f"and {len(unique_imgs)} unique screenshots. Ensuring images are cached...", flush=True)
    for rel in unique_imgs:
        ensure_image_local(rel)
    print("All required screenshots cached locally.", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict[str, Any]] = {}
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r

    print(f"ScreenSpot-Pro stratified run: {len(ordered)} items ({len(done)} cached in {args.output})", flush=True)
    with args.output.open("a", encoding="utf-8") as out_f:
        for idx, it in enumerate(ordered):
            item_id = str(it["id"])
            if item_id in done:
                continue
            rec, _ = run_item(args.url, args.metrics_url, it, args.max_tokens)
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            done[item_id] = rec

            n_d = len(done)
            n_ok = sum(1 for r in done.values() if r["correct"])
            print(
                f"[{idx+1:3d}/{len(ordered)}] {rec['application'][:14]:14s} ({rec['group'][:6]:6s}/{rec['ui_type']:4s}) "
                f"raw=({rec['raw_x']},{rec['raw_y']}) {'PASS' if rec['correct'] else 'FAIL'} "
                f"({n_ok}/{n_d}={100*n_ok/n_d:.1f}%) | vit={rec['vit_encode_ms_delta']:6.0f}ms "
                f"({'HIT' if rec['vit_cache_hits_delta']>0 else 'ENC'}) | "
                f"toks={rec['completion_tokens']:4d} | {rec['decode_tok_per_sec']:5.1f} t/s | {rec['elapsed_s']:.1f}s",
                flush=True,
            )

    expected_ids = {str(it["id"]) for it in selected}
    recs = [done[i] for i in expected_ids if i in done]
    write_summary_atomic(recs, all_items, args.max_tokens)

    ov = summarize_subset(recs, total_n)
    print(
        f"\n=== SCREENSPOT-PRO STRATIFIED SUMMARY (Original, Single-Turn No-Tool, k=1, seed={SEED}) ===\n"
        f"  Overall : {ov['correct']}/{ov['n']} (N={total_n}) = {ov['accuracy_pct']:.2f}% "
        f"[95% CI: {ov['ci95_low']:.2f}%-{ov['ci95_high']:.2f}%]",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
