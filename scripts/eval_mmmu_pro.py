#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "datasets>=3.0.0",
#   "pillow>=11.0.0",
# ]
# ///
"""
Suite F.1: Deterministic stratified single-GPU MMMU-Pro evaluation (n=300/3460, k=1, seed=42).

Samples 5 items per subject across all 30 subjects from both:
  - MMMU/MMMU_Pro "standard (10 options)" (test, N=1,730) -> n=150
  - MMMU/MMMU_Pro "vision" (test, N=1,730)                -> n=150

Encodes all images losslessly as PNG data URIs, evaluates glimmer-serve at Meta's
official recommended parameters (T=1.0, top_p=0.95, top_k=64, reasoning_effort="xhigh"),
writes resumable JSONL checkpoints under benchmarks/data/mmmu_pro_results.jsonl, and
updates benchmarks/data/suite_f_summary.json with exact 95% Wilson confidence intervals.
"""

from __future__ import annotations

import argparse
import ast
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

from datasets import load_dataset
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data"

SEED = 42
PER_SUBJECT = 5
EXPECTED_SUBJECTS = 30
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


def pil_to_png_data_uri(img: Image.Image) -> str:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        rgb = bg
    else:
        rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > MAX_IMAGE_EDGE:
        scale = MAX_IMAGE_EDGE / float(max(w, h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def coerce_pil_image(val: Any) -> Image.Image | None:
    if val is None:
        return None
    if isinstance(val, Image.Image):
        return val
    if isinstance(val, dict):
        if val.get("bytes"):
            return Image.open(io.BytesIO(val["bytes"]))
        if val.get("path"):
            return Image.open(val["path"])
    return None


def parse_options(raw_opts: Any) -> list[str]:
    if isinstance(raw_opts, list):
        return [str(x) for x in raw_opts]
    if isinstance(raw_opts, str):
        parsed = ast.literal_eval(raw_opts)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    raise ValueError(f"Unsupported options format: {type(raw_opts)}")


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


def parse_mcq_answer(text: str, options: list[str]) -> str | None:
    if not text:
        return None
    n_opts = len(options)
    valid_letters = [chr(ord("A") + i) for i in range(n_opts)]
    valid_set = set(valid_letters)
    ltr_class = "".join(valid_letters)

    def _clean_letter(s: str) -> str | None:
        s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|operatorname)\{([^{}]*)\}", r"\1", s).strip()
        s = s.strip("()*$ \t\r\n.")
        if s.upper() in valid_set:
            return s.upper()
        m = re.match(rf"^([{ltr_class}])\s*[\.\):\-]", s.upper())
        if m:
            return m.group(1)
        m = re.search(rf"\b([{ltr_class}])\b", s.upper())
        if m:
            return m.group(1)
        return None

    # 1. Last \boxed{...}
    boxed = extract_boxed(text)
    if boxed is not None:
        c = _clean_letter(boxed)
        if c:
            return c
        # Exact option text match inside \boxed{}
        b_norm = re.sub(r"\s+", " ", boxed.strip()).lower()
        for i, opt in enumerate(options):
            if re.sub(r"\s+", " ", opt.strip()).lower() == b_norm:
                return valid_letters[i]

    # 2. Explicit final answer phrase
    pat = (
        r"(?:final\s+answer|answer|correct\s+(?:answer|option|choice)|option|choice)"
        rf"\s*(?:is|:|=)\s*\**\(?([{ltr_class}])\)?(?:\b|\.)"
    )
    ms = re.findall(pat, text, flags=re.IGNORECASE)
    if ms:
        return ms[-1].upper()

    # 3. Last non-empty line standalone letter or token
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        last = re.sub(r"[*`_]", "", lines[-1]).strip()
        if last.upper().rstrip(".") in valid_set:
            return last.upper().rstrip(".")
        c = _clean_letter(last)
        if c:
            return c

    # 4. Exact case-insensitive match of last line against option strings
    if lines:
        last_norm = re.sub(r"\s+", " ", lines[-1].strip().rstrip(".")).lower()
        for i, opt in enumerate(options):
            opt_norm = re.sub(r"\s+", " ", opt.strip()).lower()
            if opt_norm and last_norm == opt_norm:
                return valid_letters[i]

    return None


def build_multimodal_content(config_key: str, row: dict[str, Any], options: list[str]) -> tuple[list[dict[str, Any]], int]:
    letters = [chr(ord("A") + i) for i in range(len(options))]
    opts_block = "\n".join(f"{ltr}) {opt}" for ltr, opt in zip(letters, options))
    last_ltr = letters[-1]
    parts: list[dict[str, Any]] = []
    num_images = 0

    if config_key == "standard_10":
        question = str(row["question"])
        imgs: dict[int, Image.Image] = {}
        for k in range(1, 8):
            im = coerce_pil_image(row.get(f"image_{k}"))
            if im is not None:
                imgs[k] = im
        used: set[int] = set()
        tokens = re.split(r"(<image\s+[1-7]>)", question)
        for tok in tokens:
            if not tok:
                continue
            m = re.fullmatch(r"<image\s+([1-7])>", tok)
            if m:
                k = int(m.group(1))
                if k in imgs:
                    parts.append({"type": "image_url", "image_url": {"url": pil_to_png_data_uri(imgs[k])}})
                    used.add(k)
                    num_images += 1
                else:
                    parts.append({"type": "text", "text": tok})
            else:
                parts.append({"type": "text", "text": tok})
        for k in sorted(imgs):
            if k not in used:
                parts.append({"type": "image_url", "image_url": {"url": pil_to_png_data_uri(imgs[k])}})
                num_images += 1
        tail = (
            f"\n\nOptions:\n{opts_block}\n\n"
            f"Analyze the question and image(s) carefully. Select the single best option (A through {last_ltr}) "
            "and put only the final letter inside \\boxed{} on the last line (e.g., \\boxed{A})."
        )
        parts.append({"type": "text", "text": tail})
    else:
        im = coerce_pil_image(row.get("image"))
        if im is None:
            raise ValueError(f"Missing image in MMMU-Pro vision row {row.get('id')}")
        parts.append({"type": "image_url", "image_url": {"url": pil_to_png_data_uri(im)}})
        num_images = 1
        text = (
            "Read the question shown in the image and inspect all visual details carefully.\n\n"
            f"Options:\n{opts_block}\n\n"
            f"Select the single best option (A through {last_ltr}) "
            "and put only the final letter inside \\boxed{} on the last line (e.g., \\boxed{A})."
        )
        parts.append({"type": "text", "text": text})

    return parts, num_images


def sample_stratified(config_key: str, hf_config_name: str) -> tuple[list[dict[str, Any]], int]:
    ds = load_dataset("MMMU/MMMU_Pro", hf_config_name, split="test")
    total_n = len(ds)
    by_subject: dict[str, list[int]] = defaultdict(list)
    for idx in range(total_n):
        by_subject[str(ds[idx]["subject"])].append(idx)

    subjects = sorted(by_subject.keys())
    assert len(subjects) == EXPECTED_SUBJECTS, f"{config_key}: expected {EXPECTED_SUBJECTS} subjects, got {len(subjects)}"

    rng = random.Random(SEED)
    selected: list[dict[str, Any]] = []
    for subj in subjects:
        idxs = sorted(by_subject[subj], key=lambda i: str(ds[i]["id"]))
        assert len(idxs) >= PER_SUBJECT, f"{config_key}/{subj}: only {len(idxs)} items (<{PER_SUBJECT})"
        chosen = rng.sample(idxs, PER_SUBJECT)
        for i in chosen:
            row = ds[i]
            selected.append({"config": config_key, "row": row})

    assert len(selected) == EXPECTED_SUBJECTS * PER_SUBJECT
    return selected, total_n


def query_server(url: str, content: list[dict[str, Any]], max_tokens: int, seed: int) -> dict[str, Any]:
    payload = {
        "model": "muse-glimmer-1.5-30b-fitq",
        "messages": [{"role": "user", "content": content}],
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


def summarize_group(recs: list[dict[str, Any]], total_available: int) -> dict[str, Any]:
    n = len(recs)
    k = sum(1 for r in recs if r["correct"])
    lo, hi = wilson_ci95(k, n)
    vit_ms = [r["vit_encode_ms_delta"] for r in recs if r.get("vit_encodes_delta", 0) > 0]
    return {
        "correct": k,
        "n": n,
        "N": total_available,
        "accuracy_pct": round(100.0 * k / max(1, n), 2),
        "ci95_low": lo,
        "ci95_high": hi,
        "mean_vit_encode_ms": round(sum(vit_ms) / max(1, len(vit_ms)), 1) if vit_ms else 0.0,
        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in recs) / max(1, n), 1),
        "mean_decode_tok_s": round(sum(r["decode_tok_per_sec"] for r in recs) / max(1, n), 2),
        "mean_tau": round(sum(r["avg_accept_len"] for r in recs) / max(1, n), 3),
        "total_wall_s": round(sum(r["elapsed_s"] for r in recs), 1),
    }


def write_summary_atomic(recs: list[dict[str, Any]], n_std_total: int, n_vis_total: int, max_tokens: int) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sp = DATA_DIR / "suite_f_summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}

    std_recs = [r for r in recs if r["config"] == "standard_10"]
    vis_recs = [r for r in recs if r["config"] == "vision"]
    by_subj: dict[str, list[bool]] = defaultdict(list)
    for r in recs:
        by_subj[r["subject"]].append(bool(r["correct"]))

    summary["mmmu_pro"] = {
        "dataset": "MMMU/MMMU_Pro",
        "protocol": "stratified_single_gpu_k1",
        "seed": SEED,
        "k": 1,
        "sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "reasoning_effort": "xhigh",
            "max_tokens": max_tokens,
        },
        "standard_10": summarize_group(std_recs, n_std_total),
        "vision": summarize_group(vis_recs, n_vis_total),
        "combined": summarize_group(recs, n_std_total + n_vis_total),
        "unparsed_count": sum(1 for r in recs if r["pred"] is None),
        "by_subject": {
            s: {
                "correct": sum(v),
                "n": len(v),
                "accuracy_pct": round(100.0 * sum(v) / len(v), 2),
            }
            for s, v in sorted(by_subj.items())
        },
    }
    tmp = sp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, sp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18090/v1/chat/completions")
    ap.add_argument("--metrics-url", default="http://127.0.0.1:18090/v1/metrics")
    ap.add_argument("--output", type=Path, default=DATA_DIR / "mmmu_pro_results.jsonl")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--limit-per-config", type=int, default=0, help="Optional cap per config for smoke testing")
    ap.add_argument("--no-summary", action="store_true", help="Do not update suite_f_summary.json")
    args = ap.parse_args()

    print("Loading & stratifying MMMU/MMMU_Pro (seed=42, 5/subject x 30 subjects x 2 configs)...", flush=True)
    std_items, n_std_total = sample_stratified("standard_10", "standard (10 options)")
    vis_items, n_vis_total = sample_stratified("vision", "vision")
    if args.limit_per_config > 0:
        std_items = std_items[: args.limit_per_config]
        vis_items = vis_items[: args.limit_per_config]
    items = std_items + vis_items

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict[str, Any]] = {}
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["key"]] = r

    print(
        f"MMMU-Pro stratified run: {len(items)} items ({len(std_items)} std10 + {len(vis_items)} vision; "
        f"{len(done)} cached in {args.output})",
        flush=True,
    )

    with args.output.open("a", encoding="utf-8") as out_f:
        for idx, item in enumerate(items):
            cfg = item["config"]
            row = item["row"]
            key = f"{cfg}:{row['id']}"
            if key in done:
                continue

            options = parse_options(row["options"])
            gold = str(row["answer"]).strip().upper()
            content, num_images = build_multimodal_content(cfg, row, options)

            m_before = fetch_vision_metrics(args.metrics_url)
            t0 = time.monotonic()
            resp = query_server(args.url, content, args.max_tokens, seed=SEED + idx)
            elapsed = time.monotonic() - t0
            m_after = fetch_vision_metrics(args.metrics_url)

            ch = resp["choices"][0]
            msg = ch["message"]
            resp_text = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            pred = parse_mcq_answer(resp_text, options)
            if pred is None:
                pred = parse_mcq_answer(reasoning, options)
            ok = pred == gold
            u = resp.get("usage") or {}
            tm = resp.get("timings") or {}

            rec = {
                "key": key,
                "config": cfg,
                "id": str(row["id"]),
                "subject": str(row["subject"]),
                "num_images": num_images,
                "num_options": len(options),
                "gold": gold,
                "pred": pred,
                "correct": ok,
                "finish_reason": ch.get("finish_reason"),
                "prompt_tokens": int(u.get("prompt_tokens", 0)),
                "completion_tokens": int(u.get("completion_tokens", 0)),
                "vit_encodes_delta": int(round(m_after["encode_count"] - m_before["encode_count"])),
                "vit_encode_ms_delta": round(m_after["total_encode_ms"] - m_before["total_encode_ms"], 1),
                "decode_tok_per_sec": round(float(tm.get("decode_tok_per_sec", 0.0)), 2),
                "avg_accept_len": round(float(tm.get("avg_accept_len", 0.0)), 3),
                "elapsed_s": round(elapsed, 2),
            }
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            done[key] = rec

            n_d = len(done)
            n_ok = sum(1 for r in done.values() if r["correct"])
            print(
                f"[{idx+1:3d}/{len(items)}] {cfg:11s} {str(row['subject'])[:16]:16s} "
                f"img={num_images} gold={gold} pred={str(pred):>4s} {'PASS' if ok else 'FAIL'} "
                f"({n_ok}/{n_d}={100*n_ok/n_d:.1f}%) | vit={rec['vit_encode_ms_delta']:6.0f}ms | "
                f"toks={rec['completion_tokens']:5d} | {rec['decode_tok_per_sec']:5.1f} t/s | {elapsed:.1f}s",
                flush=True,
            )

    expected_keys = {f"{it['config']}:{it['row']['id']}" for it in items}
    recs = [done[k] for k in expected_keys if k in done]
    if not args.no_summary:
        write_summary_atomic(recs, n_std_total, n_vis_total, args.max_tokens)

    c_std = summarize_group([r for r in recs if r["config"] == "standard_10"], n_std_total)
    c_vis = summarize_group([r for r in recs if r["config"] == "vision"], n_vis_total)
    c_all = summarize_group(recs, n_std_total + n_vis_total)
    print(
        f"\n=== MMMU-PRO STRATIFIED SUMMARY (k=1, seed={SEED}) ===\n"
        f"  Standard-10 : {c_std['correct']}/{c_std['n']} (N={n_std_total}) = {c_std['accuracy_pct']:.2f}% "
        f"[95% CI: {c_std['ci95_low']:.2f}%-{c_std['ci95_high']:.2f}%]\n"
        f"  Vision      : {c_vis['correct']}/{c_vis['n']} (N={n_vis_total}) = {c_vis['accuracy_pct']:.2f}% "
        f"[95% CI: {c_vis['ci95_low']:.2f}%-{c_vis['ci95_high']:.2f}%]\n"
        f"  Combined    : {c_all['correct']}/{c_all['n']} (N={n_std_total+n_vis_total}) = {c_all['accuracy_pct']:.2f}% "
        f"[95% CI: {c_all['ci95_low']:.2f}%-{c_all['ci95_high']:.2f}%]",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
