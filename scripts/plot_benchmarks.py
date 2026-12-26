#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.10.0",
#   "pillow>=11.0.0",
#   "numpy>=2.0.0",
# ]
# ///
"""
Render all 5 publication-grade benchmark figures for glimmer-hip strictly from benchmarks/data/*.

Outputs (180 DPI PNGs under benchmarks/figures/):
  01_roofline_prefill_and_decode.png
  02_vram_ledger_and_vision_latency.png
  03_prefix_cache_ttft_and_tiers.png
  04_long_context_retrieval_and_effort_pareto.png
  05_quality_and_quant_fidelity.png
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "data"
FIGURES = ROOT / "benchmarks" / "figures"

INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
SLATE = "#64748b"
TEAL = "#0d7c66"
BLUE = "#1d4ed8"
AMBER = "#d97706"
PURPLE = "#7c3aed"
RED = "#dc2626"
SOFT = "#f8fafc"


def read_csv(name: str) -> list[dict[str, str]]:
    with (DATA / name).open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(name: str) -> dict:
    with (DATA / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def make_fig(title: str, subtitle: str, footer: str, *, nrows: int = 1, ncols: int = 2,
             width: float = 12.6, height: float = 5.9, left: float = 0.08, right: float = 0.96,
             bottom: float = 0.17, top: float = 0.76, wspace: float = 0.25,
             gridspec_kw: dict | None = None):
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), dpi=180,
                             gridspec_kw=gridspec_kw)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=wspace)
    fig.text(0.04, 1 - 0.36 / height, title, fontsize=17.5, weight="bold", color=INK)
    fig.text(0.04, 1 - 0.69 / height, subtitle, fontsize=10.8, color=MUTED)
    fig.text(0.04, 0.19 / height, footer, fontsize=9.2, color=MUTED)
    for ax in (axes.flat if hasattr(axes, "flat") else [axes]):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0, colors=MUTED, labelsize=9.8, pad=6)
        ax.set_axisbelow(True)
    return fig, axes


def save_fig(fig, name: str, legend_ax=None, legend_ncol: int = 3) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    if legend_ax is not None:
        handles, labels = legend_ax.get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper left",
                       bbox_to_anchor=(0.04, 1 - 0.92 / fig.get_figheight()),
                       ncol=legend_ncol, frameon=False, fontsize=10, labelcolor=INK)
    out = FIGURES / name
    fig.savefig(out)
    plt.close(fig)
    print(f"  Rendered {out.relative_to(ROOT)}")


def fmt_ctx(n: int) -> str:
    if n >= 1_000_000:
        return "1M"
    if 250_000 <= n <= 265_000:
        return "256K"
    if 510_000 <= n <= 525_000:
        return "512K"
    if n >= 1000:
        return f"{round(n / 1024)}K"
    return str(n)


def plot_01_roofline() -> None:
    prefill = sorted(read_csv("suite_a_prefill.csv"), key=lambda r: int(r["prompt_tokens"]))
    decode = read_csv("suite_a_decode.csv")

    fig, axes = make_fig(
        "glimmer-hip Roofline: 2K–1M Prefill & 5-Domain DFlash-2 Decode",
        "AMD Radeon RX 9070 XT (gfx1201, 16 GiB GDDR6, 640 GB/s)  ·  Muse-Glimmer-1.5-30B FITQ 3.80 bpw + DFlash-2 t4",
        "Left: Path B streaming FITQ unpack + hipBLASLt INT8 TN prefill (2K–128K q8, 256K q8, 512K q4, 1M q4-tiered). Right: 512-token decode across 5 domains.",
        height=6.1, left=0.075, right=0.96, bottom=0.18, top=0.73, wspace=0.25,
    )

    # Panel A: Prefill curve
    ax = axes[0]
    ax.set_title("Prefill throughput scaling  ·  tokens/s (2K–1M)", loc="left",
                 fontsize=12, weight="bold", color=INK, pad=10)
    xs = list(range(len(prefill)))
    ys = [float(r["prefill_tok_s"]) for r in prefill]
    lbls = [fmt_ctx(int(r["prompt_tokens"])) for r in prefill]
    ax.plot(xs, ys, "o-", color=TEAL, lw=2.4, ms=7, label="Prefill tok/s")
    ax.fill_between(xs, 0, ys, color=TEAL, alpha=0.08)
    for i, y in enumerate(ys):
        ax.annotate(f"{y:,.0f}", (i, y), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=8.8, color=TEAL, weight="bold")
    ax.set_xticks(xs, lbls)
    ax.set_ylim(0, max(ys) * 1.18)
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.set_ylabel("Tokens / second", color=MUTED, fontsize=10)
    ax.grid(axis="y", color=GRID)

    # Panel B: 5-domain AR vs DFlash-2
    ax = axes[1]
    ax.set_title("AR (M=1) vs. DFlash-2 (M=16) decode  ·  5 domains", loc="left",
                 fontsize=12, weight="bold", color=INK, pad=10)
    greedy = [r for r in decode if r["sampling"] == "greedy_T0"]
    sampled = {r["domain"]: r for r in decode if r["sampling"] == "sampled_T1"}
    short_names = [
        r["domain"].split("(")[0].strip()
        .replace("Structured JSON / Tool Plan", "JSON /\nTool Plan")
        .replace("Technical Prose / Systems", "Tech\nProse")
        for r in greedy
    ]
    x = np.arange(len(greedy))
    w = 0.26
    ar_vals = [float(r["ar_tok_s"]) for r in greedy]
    df_g = [float(r["dflash2_tok_s"]) for r in greedy]
    df_s = [float(sampled[r["domain"]]["dflash2_tok_s"]) for r in greedy]

    b1 = ax.bar(x - w, ar_vals, width=w, color=SLATE, label="Pure AR (T=0)")
    b2 = ax.bar(x, df_g, width=w, color=TEAL, label="DFlash-2 (T=0, diff=0)")
    b3 = ax.bar(x + w, df_s, width=w, color=BLUE, label="DFlash-2 (T=1.0, top_p=0.95)")
    for b, col in ((b1, SLATE), (b2, TEAL), (b3, BLUE)):
        ax.bar_label(b, fmt="%.0f", padding=3, fontsize=7.6, color=col, weight="bold")
    for i, r in enumerate(greedy):
        tau = float(r["tau"])
        ax.text(i, max(df_g[i], df_s[i]) + max(df_g + df_s) * 0.06, f"τ={tau:.2f}",
                ha="center", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_xticks(x, short_names, fontsize=8.8)
    ax.set_ylim(0, max(df_g + df_s) * 1.24)
    ax.set_ylabel("Tokens / second", color=MUTED, fontsize=10)
    ax.grid(axis="y", color=GRID)

    save_fig(fig, "01_roofline_prefill_and_decode.png", legend_ax=axes[1], legend_ncol=3)


def plot_02_vram_and_vision() -> None:
    sa = read_json("suite_a_summary.json")
    vram_rows = read_csv("suite_a_vram.csv")
    vis_rows = read_csv("suite_a_vision.csv")
    st = sa["static_vram_gib"]
    static_base = st["main_weights"] + st["main_workspace"] + st["drafter_weights"] + st["drafter_cache_ws"]

    fig, axes = make_fig(
        "Dual-Model 16 GiB VRAM Budget & Layer-Streamed ViT-G/14 Latency",
        "Zero-permanent-VRAM 50-layer int8row ViT-G/14  ·  Simultaneous 30B main + DFlash-2 drafter residency",
        "Left: idle VRAM across all 3 KV modes against 15.92 GiB usable cap (0 B permanent Vision VRAM). Right: cold streamed ViT encode vs. warm Host-RAM LRU cache hit.",
        height=5.9, left=0.11, right=0.955, bottom=0.17, top=0.73, wspace=0.30,
    )

    # Panel A: VRAM stacked horizontal bars
    ax = axes[0]
    ax.set_title("GPU VRAM ledger  ·  3 KV pool modes (GiB)", loc="left",
                 fontsize=12, weight="bold", color=INK, pad=10)
    y = np.arange(len(vram_rows))
    kv_vals = [float(r["kv_vram_gib"]) for r in vram_rows]
    tot_vals = [float(r["total_gpu_gib"]) for r in vram_rows]
    overhead_vals = [max(0.0, t - static_base - k) for t, k in zip(tot_vals, kv_vals)]
    free_vals = [max(0.0, 15.92 - t) for t in tot_vals]
    labels = [r["mode"].split("(")[0].strip() for r in vram_rows]

    ax.barh(y, [static_base] * len(y), height=0.48, color=SLATE, label="Main + DFlash-2 weights & WS")
    ax.barh(y, kv_vals, left=[static_base] * len(y), height=0.48, color=TEAL, label="KV pool VRAM")
    ax.barh(y, overhead_vals, left=[static_base + k for k in kv_vals], height=0.48, color=AMBER, label="HIP runtime overhead")
    ax.barh(y, free_vals, left=tot_vals, height=0.48, color="#d1fae5", edgecolor=TEAL, lw=1.0, label="Free VRAM")

    for i, t in enumerate(tot_vals):
        rss = float(vram_rows[i]["host_rss_gib"])
        ax.text(16.15, i, f"{t:.2f} GiB\n(RSS {rss:.2f})", ha="left", va="center",
                fontsize=8.2, color=INK, weight="bold")
    ax.axvline(15.92, color=RED, lw=1.2, ls="--")
    ax.text(15.80, 2.48, "15.92 GiB cap", ha="right", va="bottom", fontsize=7.8, color=RED, weight="bold")
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.55, 2.65)
    ax.invert_yaxis()
    ax.set_xlim(0, 19.6)
    ax.set_xlabel("GiB", color=MUTED, fontsize=10)
    ax.grid(axis="x", color=GRID)

    # Panel B: Vision encode latency
    ax = axes[1]
    ax.set_title("Layer-streamed ViT-G/14 encode latency  ·  ms", loc="left",
                 fontsize=12, weight="bold", color=INK, pad=10)
    vx = np.arange(len(vis_rows))
    vw = 0.34
    pre_ms = [float(r["preprocess_ms"]) for r in vis_rows]
    enc_ms = [float(r["total_ms"]) for r in vis_rows]
    hit_ms = [float(r["cache_hit_ms"]) for r in vis_rows]
    vlbls = [f"{r['resolution']}\n({r['num_image_tokens']} tok)" for r in vis_rows]

    bp = ax.bar(vx - vw / 2, pre_ms, width=vw, color=AMBER, label="CPU Lanczos-3 preprocess")
    be = ax.bar(vx + vw / 2, enc_ms, width=vw, color=BLUE, label="Streamed 50L ViT encode")
    ax.bar_label(bp, fmt="%.0f", padding=3, fontsize=8.4, color=AMBER, weight="bold")
    ax.bar_label(be, fmt="%.0f", padding=3, fontsize=8.4, color=BLUE, weight="bold")
    for i, r in enumerate(vis_rows):
        ax.text(i + vw / 2, enc_ms[i] + max(enc_ms) * 0.08,
                f"peak {float(r['peak_gpu_gib']):.2f} GiB\ncache {float(r['cache_hit_ms']):.2f} ms",
                ha="center", va="bottom", fontsize=7.6, color=MUTED)
    ax.set_xticks(vx, vlbls)
    ax.set_ylim(0, max(enc_ms + pre_ms) * 1.30)
    ax.set_ylabel("Latency (ms)", color=MUTED, fontsize=10)
    ax.grid(axis="y", color=GRID)

    save_fig(fig, "02_vram_ledger_and_vision_latency.png", legend_ax=axes[0], legend_ncol=4)


def plot_03_prefix_cache() -> None:
    sb = read_json("suite_b_prefix_cache.json")
    sizes = sb["sizes"]
    mm = sb["multimodal_reuse"]

    fig, axes = make_fig(
        "3-Tier Prefix Cache TTFT (VRAM → Host RAM → NVMe SSD) & Multimodal Reuse",
        "Multi-turn coding-agent loop  ·  Tier-2 measured via --prefix-cache-slots 1 eviction & cold-RAM restart recovery",
        "Left: log-scale TTFT across Cold, Tier-0 (VRAM), Tier-1 (RAM, thinking stripped), Tier-2 A→B→A eviction, and Tier-2 post-restart. Right: multimodal Turn 1 vs Turn 2 TTFT.",
        height=6.0, left=0.08, right=0.96, bottom=0.17, top=0.73, wspace=0.25,
    )

    # Panel A: log-scale TTFT grouped bars
    ax = axes[0]
    ax.set_title("TTFT by context size & cache tier  ·  ms (log scale)", loc="left",
                 fontsize=12, weight="bold", color=INK, pad=10)
    x = np.arange(len(sizes))
    modes = [
        ("cold", "Cold (disabled)", SLATE),
        ("tier2_restart", "Tier-2 NVMe (restart)", RED),
        ("tier2_aba", "Tier-2 NVMe (A→B→A)", AMBER),
        ("tier1", "Tier-1 RAM", BLUE),
        ("tier0", "Tier-0 VRAM", TEAL),
    ]
    bw = 0.16
    for idx, (mkey, mlbl, col) in enumerate(modes):
        vals = [max(1.0, float(s[mkey]["ttft_ms"])) for s in sizes]
        pos = x + (idx - 2) * bw
        bars = ax.bar(pos, vals, width=bw, color=col, label=mlbl)
        for p, v in zip(pos, vals):
            txt = f"{v/1000:.1f}s" if v >= 1000 else f"{v:.0f}"
            ax.text(p, v * 1.12, txt, ha="center", va="bottom", fontsize=6.4, color=col, rotation=90)
    ax.set_yscale("log")
    ax.set_xticks(x, [s["label"] for s in sizes])
    ax.set_ylabel("Client TTFT (ms, log scale)", color=MUTED, fontsize=10)
    max_v = max(float(s["cold"]["ttft_ms"]) for s in sizes)
    ax.set_ylim(10, max_v * 3.8)
    ax.grid(axis="y", color=GRID, which="major")

    # Panel B: Multimodal Turn 1 vs Turn 2 across 3 protocols
    ax = axes[1]
    ax.set_title("Multimodal image turn reuse  ·  3 API protocols", loc="left",
                 fontsize=12, weight="bold", color=INK, pad=10)
    mx = np.arange(len(mm))
    mw = 0.34
    t1 = [float(r["turn1_ttft_ms"]) for r in mm]
    t2 = [float(r["turn2_ttft_ms"]) for r in mm]
    plbls = [r["protocol"].replace("/v1/", "/") for r in mm]

    b1 = ax.bar(mx - mw / 2, t1, width=mw, color=SLATE, label="Turn 1 (cold + ViT)")
    b2 = ax.bar(mx + mw / 2, t2, width=mw, color=TEAL, label="Turn 2 (warm, 0 ViT)")
    ax.bar_label(b1, fmt="%.0f ms", padding=3, fontsize=8.0, color=SLATE, weight="bold")
    ax.bar_label(b2, fmt="%.0f ms", padding=3, fontsize=8.0, color=TEAL, weight="bold")
    for i, r in enumerate(mm):
        ax.text(i, max(t1[i], t2[i]) + max(t1) * 0.08,
                f"{r['speedup']:.1f}× faster\nhit {r['turn2_hit_rate_pct']:.1f}% · ViT+{r['turn2_vit_encodes_delta']}",
                ha="center", va="bottom", fontsize=7.6, color=TEAL, weight="bold")
    ax.set_xticks(mx, plbls)
    ax.set_ylim(0, max(t1) * 1.32)
    ax.set_ylabel("Client TTFT (ms)", color=MUTED, fontsize=10)
    ax.grid(axis="y", color=GRID)

    save_fig(fig, "03_prefix_cache_ttft_and_tiers.png", legend_ax=axes[0], legend_ncol=5)


def plot_04_retrieval_and_pareto() -> None:
    niah = read_csv("suite_c_niah.csv")
    mn = read_json("suite_c_multi_needle.json")
    sd = read_json("suite_d_summary.json")

    fig, axes = make_fig(
        "Long-Context Retrieval (256K–1M) & ATEM / Effort Pareto",
        "Dynamic UUID single-needle NIAH + 8-needle multi-key extraction  ·  reasoning_effort sweep (low → xhigh)",
        "Left: recall across NIAH regimes and 8-needle retrieval. Right: accuracy vs. mean output tokens across native Muse-Glimmer-1.5 reasoning_effort levels.",
        height=5.9, left=0.075, right=0.96, bottom=0.17, top=0.73, wspace=0.25,
    )

    # Panel A: Retrieval recall bars
    ax = axes[0]
    ax.set_title("Long-context retrieval recall  ·  %", loc="left",
                 fontsize=12, weight="bold", color=INK, pad=10)
    ret_labels = []
    ret_vals = []
    ret_notes = []
    for grp_label in ("256K q8", "512K q4", "1M q4-tiered"):
        sub = [r for r in niah if r["suite"] == grp_label]
        if sub:
            ok = sum(1 for r in sub if r["passed"] == "True")
            ret_labels.append(f"NIAH\n{grp_label}")
            ret_vals.append(100.0 * ok / len(sub))
            ret_notes.append(f"{ok}/{len(sub)}")
    for r in mn.get("results", []):
        ret_labels.append(f"8-Needle\n{r['label']}")
        ret_vals.append(float(r["accuracy_pct"]))
        ret_notes.append(f"{r['hits']}/{r['total']}")

    # Append ATEM Tool Calling summary bar
    tc = sd.get("tool_calling")
    if tc:
        ret_labels.append("ATEM\nTools")
        ret_vals.append(float(tc["overall_accuracy_pct"]))
        ret_notes.append(f"{tc['overall_correct']}/{tc['overall_total']}")

    rx = np.arange(len(ret_labels))
    cols = [TEAL if i < 3 else (BLUE if i < 5 else PURPLE) for i in range(len(ret_labels))]
    bars = ax.bar(rx, ret_vals, width=0.58, color=cols)
    for b, note, v in zip(bars, ret_notes, ret_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%\n({note})",
                ha="center", va="bottom", fontsize=8.0, color=INK, weight="bold")
    ax.set_xticks(rx, ret_labels, fontsize=8.5)
    ax.set_ylim(0, 120)
    ax.set_ylabel("Accuracy / Recall (%)", color=MUTED, fontsize=10)
    ax.grid(axis="y", color=GRID)

    # Panel B: reasoning_effort Pareto curve
    ax = axes[1]
    ax.set_title("reasoning_effort Pareto curve  ·  accuracy vs. tokens", loc="left",
                 fontsize=12, weight="bold", color=INK, pad=10)
    ep = sd.get("effort_pareto", [])
    if ep:
        ex = [float(r["mean_completion_tokens"]) for r in ep]
        ey = [float(r["accuracy_pct"]) for r in ep]
        ax.plot(ex, ey, "o-", color=BLUE, lw=2.3, ms=8.5, label="Pareto frontier (20-item set)")
        offsets = {
            "low": (18, -26),
            "medium": (0, 12),
            "high": (-22, -30),
            "xhigh": (10, 12),
        }
        for r in ep:
            dx, dy = offsets.get(r["effort"], (0, 11))
            ax.annotate(
                f"{r['effort']}\n({r['correct']}/{r['total']}, {r['mean_decode_tok_s']:.0f} t/s)",
                (float(r["mean_completion_tokens"]), float(r["accuracy_pct"])),
                xytext=(dx, dy), textcoords="offset points",
                ha="center", fontsize=8.2, color=INK, weight="bold",
            )
        ax.set_xlim(min(ex) * 0.65 if ex else 0, max(ex) * 1.22 if ex else 1000)
        ax.set_ylim(max(0, min(ey) - 14), min(109, max(ey) + 12))
    ax.set_xlabel("Mean completion tokens per problem", color=MUTED, fontsize=10)
    ax.set_ylabel("Accuracy (%)", color=MUTED, fontsize=10)
    ax.grid(True, color=GRID)

    save_fig(fig, "04_long_context_retrieval_and_effort_pareto.png", legend_ax=axes[1], legend_ncol=2)


def plot_05_quality_and_quant() -> None:
    se = read_json("suite_e_summary.json")
    qa = read_json("suite_a_quant_fidelity.json")
    sf_path = DATA / "suite_f_summary.json"
    sf = json.loads(sf_path.read_text(encoding="utf-8")) if sf_path.exists() else {}

    fig, axes = make_fig(
        "Quality Benchmarks & Upstream FITQ Quantization Fidelity",
        "Official sampling (T=1.0, p=0.95, k=64)  ·  Suite E full-set, Suite F stratified k=1 (seed=42, 95% Wilson CI)  ·  1,073,440 fitq eval tokens",
        "Left: single-GPU glimmer-serve evaluations. Suite F runs are standalone stratified k=1 measurements (not directly comparable to full-set k=4 cluster runs). Right: FITQ vs. BF16.",
        width=13.4, height=6.1, left=0.068, right=0.935, bottom=0.19, top=0.73, wspace=0.28,
    )

    # Panel A: Suite E + Suite F quality bars
    ax = axes[0]
    ax.set_title("Single-GPU end-to-end task evaluations  ·  %", loc="left",
                 fontsize=11.6, weight="bold", color=INK, pad=10)
    q_labels, q_vals, q_notes, q_cols, q_errs = [], [], [], [], []
    if "aime_2025" in se:
        a = se["aime_2025"]
        q_labels.append("AIME 2025\n(xhigh, n=30)")
        q_vals.append(float(a["accuracy_pct"]))
        q_notes.append(f"{a['correct']}/{a['total']}")
        q_cols.append(TEAL)
        q_errs.append(None)
    if "humaneval" in se:
        h = se["humaneval"]
        q_labels.append("HumanEval\n(base, n=164)")
        q_vals.append(float(h["base_pass_at_1_pct"]))
        q_notes.append(f"{h['base_passed']}/{h['total']}")
        q_cols.append(BLUE)
        q_errs.append(None)
        q_labels.append("HumanEval+\n(plus, n=164)")
        q_vals.append(float(h["plus_pass_at_1_pct"]))
        q_notes.append(f"{h['plus_passed']}/{h['total']}")
        q_cols.append(PURPLE)
        q_errs.append(None)
    if "gpqa_diamond" in se:
        g = se["gpqa_diamond"]
        q_labels.append("GPQA Diamond\n(xhigh, n=198)")
        q_vals.append(float(g["accuracy_pct"]))
        q_notes.append(f"{g['correct']}/{g['total']}")
        q_cols.append(AMBER)
        q_errs.append(None)

    split_idx = len(q_labels)
    if "mmmu_pro" in sf:
        m = sf["mmmu_pro"]["combined"]
        val = float(m["accuracy_pct"])
        lo, hi = float(m["ci95_low"]), float(m["ci95_high"])
        q_labels.append(f"MMMU-Pro\n(n={m['n']}/{m['N']})")
        q_vals.append(val)
        q_notes.append(f"[{lo:.1f}–{hi:.1f}]")
        q_cols.append("#0891b2")
        q_errs.append((max(0.0, val - lo), max(0.0, hi - val)))
    if "screenspot_pro" in sf:
        ss = sf["screenspot_pro"]["overall"]
        val = float(ss["accuracy_pct"])
        lo, hi = float(ss["ci95_low"]), float(ss["ci95_high"])
        q_labels.append(f"ScreenSpot-Pro\n(n={ss['n']}/{ss['N']})")
        q_vals.append(val)
        q_notes.append(f"[{lo:.1f}–{hi:.1f}]")
        q_cols.append("#be185d")
        q_errs.append((max(0.0, val - lo), max(0.0, hi - val)))

    qx = np.arange(len(q_labels))
    bars = ax.bar(qx, q_vals, width=0.58, color=q_cols)
    for i, (b, note, v, err) in enumerate(zip(bars, q_notes, q_vals, q_errs)):
        top_y = v
        if err is not None:
            ax.errorbar(
                i, v, yerr=[[err[0]], [err[1]]],
                fmt="none", ecolor=INK, elinewidth=1.4, capsize=4, capthick=1.4, zorder=5,
            )
            top_y = v + err[1]
        ax.text(b.get_x() + b.get_width() / 2, top_y + 2.2, f"{v:.1f}%\n{note}",
                ha="center", va="bottom", fontsize=7.6, color=INK, weight="bold")

    if split_idx < len(q_labels):
        ax.axvline(split_idx - 0.5, color=SLATE, lw=1.0, ls="--", alpha=0.65)
        ax.text((split_idx - 1) / 2, 117.5, "Suite E · Full-set text",
                ha="center", va="top", fontsize=7.8, color=MUTED, weight="bold")
        ax.text(split_idx + (len(q_labels) - 1 - split_idx) / 2, 117.5, "Suite F · Stratified k=1\n(95% Wilson CI)",
                ha="center", va="top", fontsize=7.4, color=MUTED, weight="bold")

    ax.set_xticks(qx, q_labels, fontsize=7.6)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Accuracy / pass@1 (%)", color=MUTED, fontsize=10)
    ax.grid(axis="y", color=GRID)

    # Panel B: Upstream 7-domain KL + Top-1 match
    ax = axes[1]
    ax.set_title("FITQ vs. BF16 fidelity (fitq eval --preset full)", loc="left",
                 fontsize=11.6, weight="bold", color=INK, pad=10)
    doms = qa["domains"] + [{"domain": "overall", **qa["overall"]}]
    dx = np.arange(len(doms))
    kls = [float(d["kl_mean"]) for d in doms]
    t1s = [float(d["top1_match"]) * 100.0 for d in doms]
    dlbls = [d["domain"].replace("long_context", "long\nctx").replace("multilingual", "multi\nling") for d in doms]
    dcols = [SLATE] * len(qa["domains"]) + [TEAL]

    ax.bar(dx, kls, width=0.56, color=dcols, alpha=0.85, label="Forward KL (lower is better)")
    ax.set_xticks(dx, dlbls, fontsize=8.2)
    ax.set_ylabel("Forward KL divergence", color=SLATE, fontsize=10, weight="bold")
    ax.set_ylim(0, max(kls) * 1.28)
    ax.grid(axis="y", color=GRID)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(GRID)
    ax2.spines["bottom"].set_visible(False)
    ax2.tick_params(length=0, colors=BLUE, labelsize=9.5, pad=5)
    ax2.plot(dx, t1s, "o-", color=BLUE, lw=2.0, ms=6, label="Top-1 match %")
    ax2.set_ylim(90, 100.5)
    ax2.set_ylabel("Top-1 agreement (%)", color=BLUE, fontsize=10, weight="bold")
    for i, t in enumerate(t1s):
        ax2.annotate(f"{t:.1f}%", (i, t), xytext=(0, 7), textcoords="offset points",
                     ha="center", fontsize=7.0, color=BLUE, weight="bold",
                     bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.8))

    # Merge legends from both primary & twin axes
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper left",
               bbox_to_anchor=(0.04, 1 - 0.92 / fig.get_figheight()),
               ncol=2, frameon=False, fontsize=10, labelcolor=INK)
    save_fig(fig, "05_quality_and_quant_fidelity.png")


def main() -> int:
    print("Rendering glimmer-hip benchmark figures...")
    plot_01_roofline()
    plot_02_vram_and_vision()
    plot_03_prefix_cache()
    plot_04_retrieval_and_pareto()
    plot_05_quality_and_quant()
    print("All 5 figures generated under benchmarks/figures/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
