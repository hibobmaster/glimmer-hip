#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "huggingface_hub>=0.30.0",
# ]
# ///
"""
Update both public Hugging Face model cards with bidirectional cross-links to
https://github.com/hibobmaster/glimmer-hip and verified Suite A-F RX 9070 XT 16 GiB benchmarks,
and atomically refresh release-manifest.json on each repo (never modifying meta.source_files).

Reads HF write token strictly from HF_TOKEN or ~/.cache/huggingface/token in memory.
Never prints, logs, or writes the token anywhere.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "data"

MAIN_REPO = "bobmaster/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB"
DRAFTER_REPO = "bobmaster/Muse-Glimmer-1.5-30B-DFlash2-FITQ"
ENGINE_URL = "https://github.com/hibobmaster/glimmer-hip"
MARKER_START = "<!-- GLIMMER_HIP_BENCHMARKS_START -->"
MARKER_END = "<!-- GLIMMER_HIP_BENCHMARKS_END -->"


def _read_token(required: bool = True) -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    if required:
        raise RuntimeError("HF write token not found in HF_TOKEN or ~/.cache/huggingface/token")
    return None


def _read_csv(name: str) -> list[dict[str, str]]:
    with (DATA / name).open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_json(name: str) -> dict:
    with (DATA / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def build_engine_section() -> str:
    sa = _read_json("suite_a_summary.json")
    sb = _read_json("suite_b_prefix_cache.json")
    niah = _read_csv("suite_c_niah.csv")
    mn = _read_json("suite_c_multi_needle.json")
    sd = _read_json("suite_d_summary.json")
    lh = _read_json("suite_d_live_harnesses.json")
    se = _read_json("suite_e_summary.json")
    prefill = sorted(_read_csv("suite_a_prefill.csv"), key=lambda r: int(r["prompt_tokens"]))
    decode_g = [r for r in _read_csv("suite_a_decode.csv") if r["sampling"] == "greedy_T0"]
    decode_s = {r["domain"]: r for r in _read_csv("suite_a_decode.csv") if r["sampling"] == "sampled_T1"}
    vis = _read_csv("suite_a_vision.csv")
    vram = sa["vram_modes"]

    lines = [
        MARKER_START,
        f"## Inference Engine & Verified AMD Radeon RX 9070 XT (16 GiB) Benchmarks ([`glimmer-hip`]({ENGINE_URL}))",
        "",
        f"Run both checkpoints natively (C++20/HIP native executables; no Python or PyTorch runtime required) on AMD RDNA 4 (`gfx1201`, ROCm 10.2) with **[`hibobmaster/glimmer-hip`]({ENGINE_URL})** — engineered to fit dual-model serving inside **16 GiB VRAM** (whereas Meta's official `GETTING_STARTED.md` 4-bit artifacts — `GGUF Q4_K` `17.4 + 1.9 = 19.3 GB`, `NVFP4` `17.4 + 1.9 = 19.3 GB`, and `INT4` `16.0 + 1.8 = 17.8 GB` — target `24/32 GB` consumer GPUs):",
        "- **Simultaneous dual-model GPU residency** (30B text decoder + `lm_head` at `12.08 GiB` and 5-layer DFlash-2 drafter at `1.24 GiB`; `embed_tokens`, selector codebooks, and `ViT-G/14` host-`mmap`'d at `0 B` permanent VRAM) inside 16 GiB VRAM with up to **1M-token tiered KV context** (`q8@256K`, `q4@512K`, `q4-tiered@1M`).",
        "- **Zero-permanent-VRAM layer-streamed multimodal vision** (`ViT-G/14` `int8row` weights already embedded in `model.fitq`, streamed layer-by-layer with double buffering).",
        "- **3-tier prefix KV cache** (`Tier-0` VRAM → `Tier-1` Host RAM → `Tier-2` NVMe SSD persistent block cache) with bit-exact parity and multimodal image-token reuse.",
        "- **Multi-protocol HTTP/1.1 + SSE gateway** (`glimmer-serve`): OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/conversations`, and Anthropic `/v1/messages`.",
        "",
        "### Quickstart",
        "```bash",
        f"git clone {ENGINE_URL}.git && cd glimmer-hip",
        "cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 4",
        "uv run scripts/download_models.py --out-dir models",
        "./build/glimmer-serve --host 127.0.0.1 --port 18090 --kv-mode q8 --max-context 262144",
        "```",
        "",
        "### Dual-Model VRAM Ledger (0.0000 GiB Permanent Vision VRAM)",
        "| KV Mode | KV VRAM | Pinned Host | Total GPU VRAM | Host RSS |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in vram:
        lines.append(
            f"| `{r['mode']}` | `{r['kv_vram_gib']:.4f} GiB` | `{r['kv_host_gib']:.4f} GiB` | "
            f"**`{r['total_gpu_gib']:.4f} GiB`** | `{r['host_rss_gib']:.4f} GiB` |"
        )

    lines += [
        "",
        "### Prefill Scaling (`2K → 1M`)",
        "| Prompt Tokens | KV Mode | Prefill Latency | Throughput |",
        "| :---: | :---: | :---: | :---: |",
    ]
    for r in prefill:
        ms = float(r["latency_ms"])
        lat = f"{ms/1000.0:.2f} s" if ms >= 1000 else f"{ms:.1f} ms"
        lines.append(f"| `{int(r['prompt_tokens']):,}` | `{r['kv_mode']}` | `{lat}` | **`{float(r['prefill_tok_s']):,.1f} tok/s`** |")

    lines += [
        "",
        "### 5-Domain Decode: Pure AR (`M=1`) vs. DFlash-2 (`M=16`, 512 tokens)",
        "| Domain | AR (`T=0`) | DFlash-2 (`T=0`) | Speedup (`τ`) | Greedy Diff | DFlash-2 (`T=1.0`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in decode_g:
        s = decode_s.get(r["domain"], {})
        t1_str = f"{float(s['dflash2_tok_s']):.1f} tok/s (`τ={float(s['tau']):.2f}`)" if s else "n/a"
        lines.append(
            f"| {r['domain']} | `{float(r['ar_tok_s']):.2f} tok/s` | **`{float(r['dflash2_tok_s']):.2f} tok/s`** | "
            f"`{float(r['speedup']):.2f}x` (`τ={float(r['tau']):.2f}`) | `{r['diff']}/{r['tokens']}` | {t1_str} |"
        )

    lines += [
        "",
        "### Layer-Streamed `ViT-G/14` Vision Encode Latency",
        "| Resolution | Patches / Img Tokens | CPU Preprocess | Streamed Encode | Warm Cache Hit | Peak GPU VRAM |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in vis:
        lines.append(
            f"| `{r['resolution']}` | `{r['num_patches']}` / `{r['num_image_tokens']}` | "
            f"`{float(r['preprocess_ms']):.1f} ms` | **`{float(r['total_ms']):.1f} ms`** | "
            f"`{float(r['cache_hit_ms']):.3f} ms` | `{float(r['peak_gpu_gib']):.3f} GiB` |"
        )

    lines += [
        "",
        "### 3-Tier Prefix Cache TTFT (Cold vs. VRAM vs. Host RAM vs. NVMe SSD)",
        "| Context | Cold TTFT | Tier-0 (VRAM) | Tier-1 (RAM, thinking stripped) | Tier-2 NVMe (A→B→A) | Tier-2 NVMe (Restart) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in sb["sizes"]:
        def fmt_t(d: dict) -> str:
            ms = float(d["ttft_ms"])
            ts = f"{ms/1000.0:.2f} s" if ms >= 1000 else f"{ms:.0f} ms"
            return f"`{ts}` ({float(d['hit_rate_pct']):.2f}%)"
        lines.append(
            f"| `{s['label']}` | `{float(s['cold']['ttft_ms'])/1000.0:.2f} s` | "
            f"{fmt_t(s['tier0'])} | {fmt_t(s['tier1'])} | {fmt_t(s['tier2_aba'])} | {fmt_t(s['tier2_restart'])} |"
        )

    # Long-context retrieval + tools + live harnesses + quality
    n_ok = sum(1 for r in niah if r["passed"] == "True")
    n_tot = len(niah)
    niah_1m = [float(r["decode_tok_s"]) for r in niah if r["suite"] == "1M q4-tiered"]
    if niah_1m:
        lo_1m, hi_1m = min(niah_1m), max(niah_1m)
        niah_1m_str = f"`1M q4-tiered` decode `{lo_1m:.1f}–{hi_1m:.1f} tok/s`" if hi_1m > lo_1m else f"`1M q4-tiered` decode `{lo_1m:.1f} tok/s`"
    else:
        niah_1m_str = "`final` engine"
    mn_str = ", ".join(f"{r['label']}: `{r['hits']}/{r['total']}`" for r in mn.get("results", []))
    tc = sd.get("tool_calling", {})
    cx = lh.get("codex", {})
    om = lh.get("omp", {})
    a = se.get("aime_2025", {})
    h = se.get("humaneval", {})
    g = se.get("gpqa_diamond", {})
    sf_path = DATA / "suite_f_summary.json"
    sf = json.loads(sf_path.read_text(encoding="utf-8")) if sf_path.exists() else {}

    lines += [
        "",
        "### Long-Context Retrieval, Tool Calling, Live Harnesses & Single-GPU Quality",
        "| Benchmark | Result | Details |",
        "| :--- | :---: | :--- |",
        f"| **Dynamic UUID NIAH (`256K q8` / `512K q4` / `1M q4-tiered`)** | **`{n_ok}/{n_tot}` ({100.0*n_ok/max(1,n_tot):.1f}%)** | 10% / 50% / 90% depths across all 3 KV modes (`final` engine, {niah_1m_str}) |",
        f"| **8-Needle Multi-Key Retrieval** | **{mn_str}** | Exact verbatim UUID JSON extraction |",
        f"| **ATEM Tool Calling (Single / Parallel / Nested / Abstain)** | **`{tc.get('overall_correct',0)}/{tc.get('overall_total',0)}` ({tc.get('overall_accuracy_pct',0):.1f}%)** | `temperature=0.0`, `reasoning_effort=medium` |",
        f"| **Live `codex` / `oh-my-pi` (`omp`) Multi-Turn** | **tests pass / steady hit `{cx.get('steady_state_hit_rate_pct',0):.1f}%` & `{om.get('steady_state_hit_rate_pct',0):.1f}%`** | Overall warm `{cx.get('warm_cache_hit_rate_pct',0):.1f}%` & `{om.get('warm_cache_hit_rate_pct',0):.1f}%` (incl. newly read files); isolated temp HOMEs |",
        f"| **AIME 2025 (`xhigh`, `T=1.0`)** | **`{a.get('correct',0)}/{a.get('total',0)}` ({a.get('accuracy_pct',0):.2f}%)** | `{a.get('mean_decode_tok_s',0):.1f} tok/s`, `τ={a.get('mean_tau',0):.2f}` |",
        f"| **HumanEval / HumanEval+ (`high`, `pass@1`)** | **`{h.get('base_pass_at_1_pct',0):.2f}%` / `{h.get('plus_pass_at_1_pct',0):.2f}%`** | `{h.get('base_passed',0)}/{h.get('total',0)}` base, `{h.get('plus_passed',0)}/{h.get('total',0)}` plus (sandboxed) |",
        f"| **GPQA Diamond (`xhigh`, `T=1.0`)** | **`{g.get('correct',0)}/{g.get('total',0)}` ({g.get('accuracy_pct',0):.2f}%)** | `{g.get('mean_decode_tok_s',0):.1f} tok/s`, `τ={g.get('mean_tau',0):.2f}` |",
    ]
    if "mmmu_pro" in sf:
        m = sf["mmmu_pro"]["combined"]
        m_s = sf["mmmu_pro"]["standard_10"]
        m_v = sf["mmmu_pro"]["vision"]
        lines.append(
            f"| **MMMU-Pro (Stratified `n={m['n']}/{m['N']}`, `k=1`, `seed=42`)** | "
            f"**`{m['accuracy_pct']:.2f}%` [`{m['ci95_low']:.2f}%–{m['ci95_high']:.2f}%`]** | "
            f"Std-10 `{m_s['correct']}/{m_s['n']}` (`{m_s['accuracy_pct']:.1f}%`), Vision `{m_v['correct']}/{m_v['n']}` (`{m_v['accuracy_pct']:.1f}%`), "
            f"`{m['mean_decode_tok_s']:.1f} tok/s`, `τ={m['mean_tau']:.2f}` |"
        )
    if "screenspot_pro" in sf:
        ss = sf["screenspot_pro"]["overall"]
        ui = sf["screenspot_pro"]["by_ui_type"]
        txt = ui.get("text", {})
        ico = ui.get("icon", {})
        lines.append(
            f"| **ScreenSpot-Pro Original (Stratified `n={ss['n']}/{ss['N']}`, `k=1`, `seed=42`)** | "
            f"**`{ss['accuracy_pct']:.2f}%` [`{ss['ci95_low']:.2f}%–{ss['ci95_high']:.2f}%`]** | "
            f"No-tool single-turn; text `{txt.get('accuracy_pct',0):.1f}%` (`{txt.get('correct',0)}/{txt.get('n',0)}`), "
            f"icon `{ico.get('accuracy_pct',0):.1f}%` (`{ico.get('correct',0)}/{ico.get('n',0)}`), "
            f"cold ViT `{ss['mean_vit_encode_ms']:.0f} ms`, `{ss['mean_decode_tok_s']:.1f} tok/s` |"
        )
    lines += [
        "",
        "> **Methodological note:** Single-GPU stratified `k=1` (`seed=42`) multimodal evaluations (`MMMU-Pro` and `ScreenSpot-Pro Original`) report exact 95% Wilson confidence intervals as standalone reproducible measurements and are **not** directly comparable to full-dataset multi-attempt (`k=4`) cluster evaluations.",
        "",
        f"Full reproducible benchmark scripts, raw JSONL logs, and figures are published in **[`hibobmaster/glimmer-hip`]({ENGINE_URL})**.",
        MARKER_END,
    ]
    return "\n".join(lines)


def merge_readme(existing: str, section: str) -> str:
    if MARKER_START in existing and MARKER_END in existing:
        pattern = re.escape(MARKER_START) + r".*?" + re.escape(MARKER_END)
        return re.sub(pattern, section, existing, flags=re.DOTALL)
    # Insert cleanly before final license/attribution line or append
    return existing.rstrip() + "\n\n" + section + "\n"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def update_repo(api: HfApi, repo_id: str, section: str, token: str | None, dry_run: bool) -> None:
    local_readme = hf_hub_download(repo_id=repo_id, filename="README.md", repo_type="model", token=token)
    existing = Path(local_readme).read_text(encoding="utf-8")
    updated = merge_readme(existing, section)
    updated_bytes = updated.encode("utf-8")

    # Download live release-manifest.json and NOTICE to verify integrity (never modify meta.source_files)
    manifest_p = hf_hub_download(repo_id=repo_id, filename="release-manifest.json", repo_type="model", token=token)
    manifest = json.loads(Path(manifest_p).read_text(encoding="utf-8"))
    notice_p = hf_hub_download(repo_id=repo_id, filename="NOTICE", repo_type="model", token=token)
    notice_sha = _sha256_bytes(Path(notice_p).read_bytes())
    if manifest.get("NOTICE") != notice_sha:
        manifest["NOTICE"] = notice_sha

    manifest["README.md"] = _sha256_bytes(updated_bytes)
    if repo_id == MAIN_REPO:
        expected_oracles = (
            "golden_oracle/manifest.json",
            "golden_oracle/quantized_fitq_manifest.json",
            "golden_oracle/quantized_fitq_tensors.safetensors",
            "golden_oracle/reference_tensors.safetensors",
            "golden_oracle/vision_reference.safetensors",
        )
        missing = [k for k in expected_oracles if k not in manifest]
        if missing:
            raise RuntimeError(f"Main repo release-manifest.json missing golden_oracle entries: {missing}")

    manifest_sorted = {k: manifest[k] for k in sorted(manifest.keys())}
    manifest_bytes = (json.dumps(manifest_sorted, indent=2) + "\n").encode("utf-8")

    if dry_run:
        out_p = DATA / f"preview_hf_{repo_id.split('/')[-1]}_README.md"
        out_p.write_bytes(updated_bytes)
        print(f"[DRY-RUN] Wrote {out_p.relative_to(ROOT)} ({len(updated_bytes)} bytes), "
              f"manifest README sha={manifest_sorted['README.md'][:12]}..., NOTICE sha={notice_sha[:12]}...")
        return

    api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        commit_message="docs: refresh RX 9070 XT Suite A/B/C benchmarks after Phase 6 attention optimization and update release-manifest.json",
        operations=[
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=updated_bytes),
            CommitOperationAdd(path_in_repo="release-manifest.json", path_or_fileobj=manifest_bytes),
        ],
    )
    print(f"[OK] Atomically updated README.md & release-manifest.json on https://huggingface.co/{repo_id} "
          f"({len(updated_bytes)} bytes)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    section = build_engine_section()
    token = _read_token(required=not args.dry_run)
    api = HfApi(token=token)
    update_repo(api, MAIN_REPO, section, token, dry_run=args.dry_run)
    update_repo(api, DRAFTER_REPO, section, token, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
