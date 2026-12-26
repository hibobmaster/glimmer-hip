# glimmer-hip

Pure **C++20 + native HIP** inference engine for **[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** (FITQ 3.80 bpw) with **DFlash-2 speculative decoding**, **1M-token tiered KV context**, **zero-permanent-VRAM layer-streamed multimodal vision**, a **3-tier (`VRAM → Host RAM → NVMe SSD`) prefix cache**, and a **multi-protocol HTTP/SSE gateway** — purpose-built for a single **AMD Radeon RX 9070 XT (RDNA 4 `gfx1201`, 16 GiB VRAM)**.

The entire runtime stack — streaming `.fitq` loader, RDNA 4 WMMA/hipBLASLt kernels, BPE tokenizer, ATEM template engine & parser, vision encoder, prefix cache, and HTTP/1.1 + Chunked + SSE server — is written directly in C++20 and HIP (no Python or PyTorch runtime required), compiling to native executables (`glimmer-serve`, `glimmer-bench`) linked only against ROCm and standard C system libraries.

## Public Checkpoints

| Role | Hugging Face Checkpoint | Format & Contents |
| :--- | :--- | :--- |
| **Main Model** | [bobmaster/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB](https://huggingface.co/bobmaster/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB) | FITQ 1.0 (`3.80 bpw`), 52-layer text model + embedded 50-layer `int8row` `ViT-G/14` vision tower |
| **Speculative Drafter** | [bobmaster/Muse-Glimmer-1.5-30B-DFlash2-FITQ](https://huggingface.co/bobmaster/Muse-Glimmer-1.5-30B-DFlash2-FITQ) | FITQ 1.0 (`t4`), 5-layer block-16 DFlash-2 diffusion drafter + BF16 `CandidateSelector` codebooks |

Both the 30B text decoder + `lm_head` (`12.08 GiB`) and 5-layer DFlash-2 drafter (`1.24 GiB`) stay simultaneously GPU-resident inside 16 GiB VRAM across every KV regime (with `embed_tokens`, selector codebooks, and `ViT-G/14` weights host-`mmap`'d at `0 B` permanent VRAM).

> **Format Compatibility:** `glimmer-hip` and both checkpoints target **FITQ 1.0** (`.fitq` container version `1`, matching [`Morrowmake/fitq` tag `v1.0.5`](https://github.com/Morrowmake/fitq/tree/v1.0.5)). Upstream `Morrowmake/fitq` `main` has moved to FITQ 2.0, which is a different container revision.

### 16 GiB vs. Official 24/32 GB Deployment Footprint

Meta's official [`GETTING_STARTED.md`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md) 4-bit release artifacts are designed for `24/32 GB` consumer GPUs:

| Distribution | Format | Weights (`Model + Drafter`) | Target VRAM Tier |
| :--- | :--- | :---: | :---: |
| Official `GGUF Q4_K` + `mmproj` | GGUF | `17.4 + 1.9 = 19.3 GB` | `24/32 GB` |
| Official `NVFP4` | NVIDIA ModelOpt | `17.4 + 1.9 = 19.3 GB` | `24/32 GB` |
| Official `INT4` | Packed INT4 | `16.0 + 1.8 = 17.8 GB` | `24/32 GB` |
| **`glimmer-hip` (`FITQ 1.0 3.80 bpw` + `t4`)** | `.fitq` v1 | **`12.08 + 1.24 = 13.32 GiB` VRAM** *(embeddings, codebooks & `ViT-G/14` host-`mmap`'d)* | **`16 GiB` (+ `256K–1M` KV)** |

## Key Highlights (AMD Radeon RX 9070 XT, 16 GiB, ROCm 10.2)

- **16 GiB Dual-Model Residency + 1M Tiered Context:**
  - `q8@256K` (pure VRAM): **`15.48 GiB`** GPU VRAM, `0.40 GiB` Host RSS.
  - `q4@512K` (pure VRAM): **`15.58 GiB`** GPU VRAM, `0.40 GiB` Host RSS.
  - `q4-tiered@1M` (`384K` VRAM + `664K` pinned host overflow): **`15.13 GiB`** GPU VRAM, `2.68 GiB` Host RSS.
- **RDNA 4 Roofline Performance:**
  - **Prefill:** **`1,977.7 tok/s`** (`2K`), `1,885.5 tok/s` (`8K`), `1,669.7 tok/s` (`32K`), `1,213.7 tok/s` (`128K`), `892.2 tok/s` (`260K q8`), `585.6 tok/s` (`520K q4`), `336.5 tok/s` (`1M q4-tiered`).
  - **Decode (512 tokens, 5 domains):** Pure AR `M=1` **`33.46–33.47 tok/s`** (`67.8%` peak GDDR6 bandwidth); DFlash-2 `M=16` **`47.6–126.5 tok/s`** greedy (**`0/512` diffs**, up to **`3.78×`**, $\tau = 6.08$) and **`48.0–115.8 tok/s`** at `T=1.0`.
- **Zero-Permanent-VRAM Layer-Streamed Vision (`ViT-G/14`):**
  - **`0.0000 GiB` permanent GPU VRAM**; streams the 809 `int8row` + `exact` vision tensors already inside `model.fitq` layer-by-layer through a transient double-buffered staging arena (peak GPU VRAM **`15.61–15.71 GiB`**).
  - End-to-end encode latency: **`225.7 ms`** (`256×256`, `81` tokens), **`1,943.8 ms`** (`1024×1024`, `1,296` tokens), **`14.62 s`** (`2048×1536`, `4,015` tokens), and **`0.000 ms`** on Host-RAM LRU cache hits.
- **3-Tier Prefix KV Cache (`VRAM → Host RAM → NVMe SSD`):**
  - `Tier-0` (VRAM): `0.000 ms` restore (`186–229 ms` total TTFT up to `246K`, **`99.90%–99.99%`** hit rate).
  - `Tier-1` (Host RAM SWA snapshots, even when `thinking` is stripped): **`3.50–3.64 ms`** restore (`218–310 ms` TTFT up to `246K`).
  - `Tier-2` (NVMe SSD persistent `256`-token `.gkv` blocks + atomic `.swa` anchors): **`179.1–741.2 ms`** restore across `A→B→A` session evictions and full server restarts (**`272.5 s → 1.06 s` at `246K`**, **`257×` faster**).
  - **Multimodal Turn-2 reuse:** **`12.1×–17.9×`** TTFT speedup across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` with **`0` ViT re-encodes**.
- **Verified Long-Context, Tool Calling & Quality:**
  - **Dynamic UUID NIAH (`256K q8` / `512K q4` / `1M q4-tiered`):** **`9 / 9 (100.0%)`** on the final engine (`1M` decode **`23.0–26.1 tok/s`** across 10%/50%/90% depths).
  - **8-Needle Multi-Key Retrieval (`128K` / `256K`):** **`16 / 16 (100.0%)`** exact verbatim UUID JSON extraction (`1,272.1` / `983.1 tok/s` prefill, `82.4` / `70.2 tok/s` decode).
  - **ATEM Tool Calling (`single` / `parallel` / `nested` / `no_call`):** **`30 / 30 (100.0%)`**.
  - **AIME 2025 (`xhigh`, `T=1.0`):** **`29 / 30 (96.67%)`** at **`91.01 tok/s`** mean (`140.32 tok/s` peak, $\tau = 4.97$).
  - **HumanEval / HumanEval+ (`high`, `pass@1`):** **`96.34%` / `92.07%`** (`158/164` base, `151/164` plus) at **`107.83 tok/s`**.
  - **GPQA Diamond (`xhigh`, `T=1.0`):** **`175 / 198 (88.38%)`** at **`78.16 tok/s`**.
  - **MMMU-Pro (Stratified `n=300/3460`, `k=1`, `seed=42`, `xhigh`, `T=1.0`):** **`77.00%` `[95% CI: 71.91%–81.40%]`** (`Standard-10`: `114/150 = 76.00%`, `Vision`: `117/150 = 78.00%`) at **`75.54 tok/s`** ($\tau = 4.16$).
  - **ScreenSpot-Pro Original (Stratified `n=230/1581`, `k=1`, `seed=42`, single-turn no-tool, `xhigh`, `T=1.0`):** **`73.04%` `[95% CI: 66.96%–78.36%]`** (`text`: `81.56%`, `icon`: `59.55%`) at **`63.84 tok/s`** ($\tau = 3.60$), `15.09 s` mean cold high-res ViT encode.

  *(Single-GPU stratified `k=1` multimodal evaluations are standalone reproducible measurements with exact 95% Wilson CIs and are not directly comparable to full-dataset multi-attempt `k=4` cluster evaluations.)*

![glimmer-hip Roofline: 2K-1M Prefill and 5-Domain DFlash-2 Decode](benchmarks/figures/01_roofline_prefill_and_decode.png)

![3-Tier Prefix Cache TTFT and Multimodal Reuse](benchmarks/figures/03_prefix_cache_ttft_and_tiers.png)

See **[benchmarks/README.md](benchmarks/README.md)** for all 5 figures, complete domain-level tables, live harness telemetry, and reproduction commands. See **[DESIGN.md](DESIGN.md)** for kernel, memory, vision, cache, and protocol architecture details.

## Supported HTTP API Endpoints

`glimmer-serve` implements a standards-compliant HTTP/1.1 + `Transfer-Encoding: chunked` + SSE + CORS server supporting both text and native multimodal image inputs across all protocols:

| Category | Supported Endpoints |
| :--- | :--- |
| **System & Telemetry** | `GET /health` · `GET /v1/metrics` · `GET /v1/models` · `GET /models` · `GET /v1/models/{id}` · `POST /admin/reconfigure` |
| **OpenAI Chat & Completions** | `POST /v1/chat/completions` · `POST /v1/completions` |
| **OpenAI Responses** | `POST /v1/responses` · `GET/DELETE /v1/responses/{id}` · `GET /v1/responses/{id}/input_items` · `POST /v1/responses/input_tokens` · `POST /v1/responses/compact` |
| **Conversations** | `POST/GET /v1/conversations` · `GET/POST/DELETE /v1/conversations/{id}` · `GET/POST/DELETE /v1/conversations/{id}/items` · `GET/PATCH/DELETE /v1/conversations/{id}/items/{item_id}` · `POST /v1/conversations/{id}/compact` |
| **Anthropic Messages** | `POST /v1/messages` · `POST /v1/messages/count_tokens` |

Key API features:
- **4-Level Native Reasoning Effort:** `low` (`8`), `medium` (`32`), `high` (`256`), and `xhigh` (`512`). At the HTTP adapter layer, external `"minimal"` / `"none"` / `"off"` values and omitted/disabled Anthropic `thinking` fields map gracefully to `"low"`.
- **Exact Continuity Splicing:** `previous_response_id` / `conversation` (Responses API) and `thinking.signature` (Anthropic Messages) splice exact prior token IDs from `PrefixCache`'s continuity registry for `Tier-0`/`Tier-2` prefix hits.
- **Per-Request Ablation Controls:** All 4 generation endpoints accept `"use_prefix_cache": false` and `"use_speculative_decode": false` (alias `"use_speculative": false`) for zero-reload benchmarking.
- **Runtime KV Hot-Switch:** `POST /admin/reconfigure` switches between `q8@256K`, `q4@512K`, and `q4-tiered@1M` without reloading model weights.

## Quickstart

### Prerequisites

- **GPU:** AMD Radeon RX 9070 XT (`gfx1201`, 16 GiB VRAM)
- **Software:** ROCm 10.2 (`HIP`, `hipBLASLt`, `rocPRIM`; optional `rocJPEG` for hardware VCN JPEG decode), CMake `>= 3.21`, Ninja, `zlib`, `libwebp` (`webpdecoder`), and optional `libnettle` (fast SHA-256)
- **Host RAM:** 16–22+ GiB (`q4-tiered@1M` uses `2.68 GiB` RSS; `Tier-1` snapshot slots allocate lazily at `118 MiB`/slot)
- **Optional (download/benchmarks only):** [`uv`](https://docs.astral.sh/uv/) or Python 3.10+

### 1. Build & Verify Unit Tests

```bash
git clone https://github.com/hibobmaster/glimmer-hip.git
cd glimmer-hip

cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
```

*(Keep `-j 4` on 22 GiB hosts to avoid peak linker memory pressure; `-fno-offload-lto -fno-gpu-rdc` are pre-configured in `CMakeLists.txt`.)*

### 2. Download & Verify FITQ Checkpoints

```bash
uv run scripts/download_models.py --out-dir models
# Add --oracle to also download all 3 golden_oracle/ reference safetensors (BF16 text, FITQ, vision)
# and link ./golden_oracle for full oracle parity checks.
# Add --verify-payload-sha256 for full streaming SHA-256 verification of *.fitq files.
```

Optional FITQ 1.0 spec vectors (note `--branch v1.0.5`):

```bash
git clone --branch v1.0.5 https://github.com/Morrowmake/fitq.git reference/fitq
```

Run the 7-test suite (`ctest` passes `7/7` both with and without `--oracle` / `reference/fitq`, gracefully skipping only missing external-file subchecks):

```bash
ctest --test-dir build --output-on-failure
```

### 3. Launch `glimmer-serve`

```bash
./build/glimmer-serve \
  --host 127.0.0.1 \
  --port 18090 \
  --kv-mode q8 \
  --max-context 262144 \
  --effort xhigh
```

All CLI flags:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model DIR` | `models/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB` | Path to main FITQ package |
| `--drafter DIR` | `models/Muse-Glimmer-1.5-30B-DFlash2-FITQ` | Path to DFlash-2 drafter FITQ package |
| `--model-id NAME` | `muse-glimmer-1.5-30b-fitq` | Primary model ID returned by `/v1/models` |
| `--host HOST` | `127.0.0.1` | Bind address |
| `--port PORT` | `18090` | Listen port (`0` for ephemeral port) |
| `--kv-mode MODE` | `q8` | KV regime: `q8`, `q4`, or `q4-tiered` |
| `--max-context N` | `262144` | Maximum context length in tokens |
| `--vram-cap N` | `0` (`393216` in `q4-tiered`) | Global KV tokens kept in GPU VRAM for `q4-tiered` |
| `--max-output-tokens N` | `32768` | Server-side default/cap for output tokens |
| `--effort LEVEL` | `xhigh` | Default reasoning effort: `low`, `medium`, `high`, `xhigh` |
| `--no-speculative` | off | Disable DFlash-2 speculative decoding (pure AR `M=1`) |
| `--no-vision` | off | Disable layer-streamed `ViT-G/14` multimodal image inputs |
| `--prefix-cache-slots N` | `16` | Max lazy-allocated `Tier-1` Host-RAM SWA slots (`118 MiB` each) |
| `--no-prefix-cache` | off | Disable all 3 prefix cache tiers |
| `--disk-cache-dir DIR` | `cache/prefix_kv` | Directory for `Tier-2` NVMe SSD `.gkv` blocks & `.swa` anchors |
| `--disk-cache-gb GB` | `32` | `Tier-2` NVMe SSD storage quota in GiB |
| `--no-disk-cache` | off | Disable `Tier-2` NVMe SSD persistent cache |

### 4. Example Requests

```bash
# OpenAI Chat Completions
curl -s http://127.0.0.1:18090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-1.5-30b-fitq",
    "reasoning_effort": "medium",
    "messages": [{"role": "user", "content": "Explain why RDNA 4 Wave32 fits 16x16 WMMA efficiently."}],
    "max_tokens": 256
  }'

# Multimodal Vision (base64 data URI)
curl -s http://127.0.0.1:18090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-1.5-30b-fitq",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe this image."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_PNG>"}}
      ]
    }],
    "max_tokens": 128
  }'

# OpenAI Responses API
curl -s http://127.0.0.1:18090/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-1.5-30b-fitq",
    "input": [{"role": "user", "content": [{"type": "input_text", "text": "List 3 primes above 100."}]}],
    "max_output_tokens": 128
  }'

# Anthropic Messages API
curl -s http://127.0.0.1:18090/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-1.5-30b-fitq",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Compute 17 * 23."}]
  }'

# Hot-switch KV regime to 1M tiered (no weight reload) & inspect metrics
curl -s http://127.0.0.1:18090/admin/reconfigure \
  -H 'Content-Type: application/json' \
  -d '{"kv_mode": "q4-tiered", "max_context": 1048576, "vram_cap": 393216}'

curl -s http://127.0.0.1:18090/v1/metrics | jq .
```

## Repository Structure

```text
.
├── CMakeLists.txt              # C++20/HIP build configuration (gfx1201)
├── DESIGN.md                   # Systems, kernel, KV, vision & cache architecture
├── LICENSE                     # Apache License 2.0
├── NOTICE                      # Meta Muse-Glimmer-1.5 & Morrowmake FITQ attributions
├── include/                    # Public headers (model, drafter, KV, cache, vision, server)
├── src/
│   ├── fitq_loader.cpp         # Streaming FITQ 1.0 loader, verifier & GpuArena allocator
│   ├── kernels_fitq.hip        # Online FWHT, sudot4 GEMV, WMMA IU8 GEMM & hipBLASLt prefill
│   ├── kernels_glimmer.hip     # RMSNorm, QK-norm/RoPE/KV-write, GQA-16 WMMA FlashDecoding
│   ├── kernels_dflash2.hip     # Dynamic causal conv, bidirectional attention & top-16
│   ├── kv_pool.cpp             # Hybrid 39L local SWA + 13L global q8/q4/q4-tiered KV pool
│   ├── glimmer_model.cpp       # 52-layer Muse-Glimmer-1.5 forward & hipGraph execution
│   ├── dflash2_runner.cpp      # 5-layer DFlash-2 draft/verify loop & rejection sampling
│   ├── tokenizer.cpp           # Pure C++20 BPE tokenizer (vocab=202,048)
│   ├── atem_server.cpp         # ATEM chat template renderer & special-token parser
│   ├── cache/prefix_cache.cpp  # 3-tier VRAM / Host-RAM / NVMe SSD prefix cache
│   ├── vision/                 # Image decoder (rocJPEG/CPU) & layer-streamed ViT-G/14
│   ├── server/                 # Multi-protocol HTTP/1.1 + SSE server & ConversationStore
│   ├── glimmer_serve.cpp       # Production CLI HTTP gateway
│   └── glimmer_bench.cpp       # VRAM, prefill, decode, vision & NIAH benchmark binary
├── tests/                      # 7 CTest verification suites (kernels, oracle, parity, API, vision)
├── scripts/                    # Model downloader, Suite A-F benchmark runners & plotters
└── benchmarks/
    ├── README.md               # Full benchmark report with all 5 figures & tables
    ├── data/                   # Raw CSV/JSON/JSONL/log measurements
    └── figures/                # 5 publication-grade PNG charts
```

## License & Attribution

`glimmer-hip` is licensed under the **[Apache License, Version 2.0](LICENSE)**. See **[NOTICE](NOTICE)** for third-party attributions to **Meta `Muse-Glimmer-1.5`** and **Morrowmake `FITQ 1.0`** (`FORMAT.md` and conformance vectors licensed separately under CC BY 4.0).
