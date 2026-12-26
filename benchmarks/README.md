# glimmer-hip Benchmark Report (RX 9070 XT, 16 GiB)

All measurements in this report were captured on a single workstation using the raw datasets committed under [`data/`](data/) and plotted directly by [`../scripts/plot_benchmarks.py`](../scripts/plot_benchmarks.py).

## Hardware, Toolchain & Deployment Footprint

- **GPU:** AMD Radeon RX 9070 XT (`gfx1201`, RDNA 4, Wave32, 64 CUs / 32 WGPs, `640 GB/s` GDDR6, `~389 TOPS` INT8 WMMA, 16 GiB VRAM)
- **Host:** 22 GiB RAM, NVMe SSD
- **Stack:** ROCm 10.2 (`HIP 7.17`, `hipBLASLt 1.5.0`, `rocPRIM`, optional `rocJPEG 1.13.0`), CMake 4.2.3, Ninja, `-j 4`, `--offload-arch=gfx1201 -fno-offload-lto -fno-gpu-rdc`
- **Checkpoints:**
  - Main: `Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB` (`model.fitq`, FITQ 1.0 `.fitq` v1, includes 50-layer `int8row` `ViT-G/14`)
  - Drafter: `Muse-Glimmer-1.5-30B-DFlash2-FITQ` (`drafter.fitq`, FITQ 1.0 `t4`)

### 16 GiB vs. Official 24/32 GB Deployment Footprint

Meta's official [`GETTING_STARTED.md`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md) 4-bit release artifacts target `24/32 GB` consumer GPUs (`GGUF Q4_K`: `17.4 + 1.9 = 19.3 GB`; `NVFP4`: `17.4 + 1.9 = 19.3 GB`; `INT4`: `16.0 + 1.8 = 17.8 GB`). `glimmer-hip` pairs a `3.80 bpw` FITQ 1.0 text trunk (`12.08 GiB` VRAM) and `t4` DFlash-2 drafter (`1.24 GiB` VRAM) with host-`mmap`'d `embed_tokens`, selector codebooks, and layer-streamed `ViT-G/14` (`0 B` permanent VRAM) to fit dual-model serving + `256K–1M` KV inside **16 GiB VRAM**.

This report is organized into three transparent parts:
- **Part I — 16 GiB Engine Roofline, Cache, Long-Context & Live Agent Systems (`Suites A–D`)**
- **Part II — Full-Set BF16 Distribution Fidelity (`fitq eval --preset full`, `1,073,440` identical paired tokens vs. Meta BF16)**
- **Part III — Single-GPU End-to-End Task Evaluations (`Suite E` full-set open text baselines + `Suite F` stratified multimodal subsets with 95% Wilson CIs)**

---

# Part I — 16 GiB Engine Roofline, Cache, Long-Context & Live Agent Systems (`Suites A–D`)

## Suite A — Roofline Throughput, VRAM Ledger & Vision Latency

![glimmer-hip Roofline: 2K-1M Prefill and 5-Domain DFlash-2 Decode](figures/01_roofline_prefill_and_decode.png)

### Prefill Throughput Scaling (`2K → 1M`)

| Prompt Tokens | KV Mode | Latency | Throughput (`tok/s`) | Source |
| :---: | :---: | :---: | :---: | :---: |
| `2,048` | `q8@256K` | `1.04 s` | **`1,977.7`** | `glimmer-bench` |
| `8,192` | `q8@256K` | `4.34 s` | **`1,885.5`** | `glimmer-bench` |
| `32,768` | `q8@256K` | `19.62 s` | **`1,669.7`** | `glimmer-bench` |
| `131,072` | `q8@256K` | `107.99 s` | **`1,213.7`** | `glimmer-bench` |
| `260,000` | `q8@256K` | `291.40 s` | **`892.2`** | `niah-final` |
| `520,000` | `q4@512K` | `888.10 s` | **`585.6`** | `niah-final` |
| `1,044,000` | `q4-tiered@1M` | `3,102.10 s` | **`336.5`** | `niah-final` |

### 5-Domain Decode: Pure AR (`M=1`) vs. DFlash-2 (`M=16`, 512 tokens)

| Domain | AR `T=0` (`tok/s`) | GDDR6 BW % | DFlash-2 `T=0` (`tok/s`) | Speedup | $\tau$ | `step/s` | Greedy Diff | DFlash-2 `T=1.0` (`tok/s`, $\tau$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Coding (`C++20 LRU Cache`) | `33.46` | `67.8%` | **`55.19`** | `1.65×` | `2.65` | `20.85` | `0/512` | `52.25` (`2.57`) |
| Math (`Olympiad Number Theory`) | `33.47` | `67.8%` | **`126.45`** | `3.78×` | `6.08` | `20.79` | `0/512` | `115.78` (`5.74`) |
| Science (`Quantum & Thermo`) | `33.47` | `67.8%` | **`62.53`** | `1.87×` | `3.01` | `20.80` | `0/512` | `58.76` (`2.89`) |
| Structured JSON / Tool Plan | `33.46` | `67.8%` | **`58.98`** | `1.76×` | `2.84` | `20.78` | `0/512` | `65.75` (`3.23`) |
| Technical Prose / Systems | `33.46` | `67.8%` | **`47.62`** | `1.42×` | `2.29` | `20.78` | `0/512` | `47.98` (`2.35`) |

![VRAM Ledger and Layer-Streamed ViT-G/14 Vision Latency](figures/02_vram_ledger_and_vision_latency.png)

### Dual-Model VRAM / Host RAM Ledger (`0.0000 GiB` Permanent Vision VRAM)

Static VRAM breakdown: `12.0805 GiB` main text weights, `0.0508 GiB` main workspace, `1.2438 GiB` DFlash-2 drafter weights, `0.0438 GiB` drafter SWA ring + workspace, `0.0000 GiB` permanent vision.

| KV Mode | KV VRAM | Pinned Host | Total GPU VRAM | Host RSS |
| :--- | :---: | :---: | :---: | :---: |
| `q8@256K` (Pure VRAM) | `1.8075 GiB` | `0.0000 GiB` | **`15.4824 GiB`** | `0.3962 GiB` |
| `q4@512K` (Pure VRAM) | `1.9091 GiB` | `0.0000 GiB` | **`15.5840 GiB`** | `0.3962 GiB` |
| `q4-tiered@1M` (`384K` VRAM + `664K` Pinned) | `1.4520 GiB` | `2.2852 GiB` | **`15.1270 GiB`** | `2.6814 GiB` |

### Layer-Streamed `ViT-G/14` Vision Encode Latency

| Resolution | Patches / Image Tokens | Preprocess | Streamed Encode | Compute | Warm Cache Hit | Transient VRAM | Peak GPU VRAM | Double-Buffered |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `256×256` | `324` / `81` | `1.15 ms` | **`225.72 ms`** | `225.56 ms` | `0.000 ms` | `73.6 MiB` | `15.6094 GiB` | Yes |
| `1024×1024` | `5,184` / `1,296` | `27.08 ms` | **`1,943.78 ms`** | `1,940.68 ms` | `0.000 ms` | `117.2 MiB` | `15.6523 GiB` | Yes |
| `2048×1536` | `16,060` / `4,015` | `89.16 ms` | **`14,617.32 ms`** | `14,613.55 ms` | `0.000 ms` | `179.5 MiB` | `15.7129 GiB` | No (single-buf) |

---

## Suite B — 3-Tier Prefix Cache TTFT & Multimodal Reuse

![3-Tier Prefix Cache TTFT and Multimodal Reuse](figures/03_prefix_cache_ttft_and_tiers.png)

### Text Prefix Reuse (`Cold` vs. `Tier-0` VRAM vs. `Tier-1` Host RAM vs. `Tier-2` NVMe SSD)

| Context | Cold TTFT (`prefill`) | Tier-0 VRAM (Hit %) | Tier-1 RAM, thinking stripped (Restore / Hit %) | Tier-2 NVMe A→B→A (Restore / Hit %) | Tier-2 NVMe Restart (Restore / Hit %) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`16K`** (`~16.5K`) | `9.45 s` (`9.39 s`) | **`229.3 ms`** (`99.90%`) | **`217.5 ms`** (`3.50 ms` / `99.89%`) | **`394.1 ms`** (`179.1 ms` / `99.88%`) | **`450.8 ms`** (`211.6 ms` / `99.88%`) |
| **`64K`** (`~65.3K`) | `44.97 s` (`44.89 s`) | **`185.9 ms`** (`99.98%`) | **`232.8 ms`** (`3.55 ms` / `99.97%`) | **`526.8 ms`** (`289.1 ms` / `99.97%`) | **`534.9 ms`** (`298.6 ms` / `99.97%`) |
| **`128K`** (`~131.5K`) | `110.85 s` (`110.75 s`) | **`227.4 ms`** (`99.99%`) | **`265.0 ms`** (`3.56 ms` / `99.99%`) | **`784.2 ms`** (`511.4 ms` / `99.98%`) | **`984.1 ms`** (`719.5 ms` / `99.98%`) |
| **`256K`** (`~246.4K`) | `272.49 s` (`272.37 s`) | **`225.3 ms`** (`99.99%`) | **`309.5 ms`** (`3.64 ms` / `99.99%`) | **`1,040.5 ms`** (`741.2 ms` / `99.99%`) | **`1,059.7 ms`** (`737.1 ms` / `99.99%`) |

Post-restart Stage 2 aggregate cache telemetry: `12/12 (100%)` request hit rate (`12` `tier2`), `99.76%` token hit rate (`926,495 / 928,746` saved), `1,820` `.gkv` blocks + `62` `.swa` anchors (`9.84 GiB` / `32 GiB` quota, `0` evictions), `avg_disk_save_ms = 50.6 ms`.

### Multimodal Turn-2 Reuse Across All 3 API Protocols

| Protocol | Turn-1 TTFT (`ViT Δ`) | Turn-2 TTFT (`ViT Δ`) | Turn-2 Cache Tier & Hit % | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| `POST /v1/chat/completions` | `3,274.2 ms` (`+1`) | **`183.5 ms`** (`+0`) | `tier0` (`98.13%`, `1,470 / 1,498`) | **`17.85×`** |
| `POST /v1/responses` | `2,569.1 ms` (`+1`) | **`156.7 ms`** (`+0`) | `tier0` (`98.92%`, `1,370 / 1,385`) | **`16.40×`** |
| `POST /v1/messages` | `2,163.7 ms` (`+1`) | **`178.7 ms`** (`+0`) | `tier0` (`98.51%`, `1,190 / 1,208`) | **`12.11×`** |

---

## Suite C — Long-Context Single & Multi-Needle Retrieval

![Long-Context Retrieval and Reasoning Effort Pareto](figures/04_long_context_retrieval_and_effort_pareto.png)

### Dynamic UUID NIAH (`9 / 9 = 100.0%`)

| Regime | Depth | Prompt Tokens | Prefill (`tok/s`) | Decode (`tok/s`, $\tau$) | Result | Engine |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `256K q8` | `10%` | `260,000` | `291.1 s` (`893.2`) | `54.2` (`4.11`) | **PASS** | final |
| `256K q8` | `50%` | `260,000` | `291.4 s` (`892.2`) | `52.1` (`3.95`) | **PASS** | final |
| `256K q8` | `90%` | `260,000` | `291.5 s` (`891.9`) | `56.4` (`4.26`) | **PASS** | final |
| `512K q4` | `10%` | `520,000` | `888.1 s` (`585.6`) | `45.2` (`4.33`) | **PASS** | final |
| `512K q4` | `50%` | `520,000` | `888.0 s` (`585.6`) | `42.4` (`4.06`) | **PASS** | final |
| `512K q4` | `90%` | `520,000` | `888.2 s` (`585.5`) | `43.1` (`4.12`) | **PASS** | final |
| `1M q4-tiered` | `10%` | `1,044,000` | `3,102.0 s` (`336.6`) | `23.0` (`3.53`) | **PASS** | final |
| `1M q4-tiered` | `50%` | `1,044,000` | `3,102.1 s` (`336.5`) | `25.1` (`3.84`) | **PASS** | final |
| `1M q4-tiered` | `90%` | `1,044,000` | `3,102.6 s` (`336.5`) | `26.1` (`4.00`) | **PASS** | final |

### 8-Needle Multi-Key Retrieval (`16 / 16 = 100.0%`)

| Target | Prompt Tokens | KV Mode | Prefill (`tok/s`) | Decode (`tok/s`, $\tau$) | Exact Verbatim Hits |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `128K` | `106,867` | `q8` | `84.01 s` (`1,272.1`) | `82.37` (`5.06`) | **`8 / 8 (100.0%)`** |
| `256K` | `206,866` | `q8` | `210.42 s` (`983.1`) | `70.17` (`4.98`) | **`8 / 8 (100.0%)`** |

---

## Suite D — ATEM Tool Calling, `reasoning_effort` Pareto & Live Agent Harnesses

### ATEM Tool Calling (`30 / 30 = 100.0%`)

| Category | Accuracy |
| :--- | :---: |
| `single` | `10 / 10 (100.0%)` |
| `parallel` | `10 / 10 (100.0%)` |
| `nested` | `8 / 8 (100.0%)` |
| `no_call` (abstain) | `2 / 2 (100.0%)` |
| **Overall** | **`30 / 30 (100.0%)`** |

### `reasoning_effort` Accuracy-vs-Tokens Pareto (`n = 20`)

| Effort | Accuracy | Mean Output Tokens | Mean Decode (`tok/s`) | Mean $\tau$ | Wall Time |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `low` | `17 / 20 (85.0%)` | `1,573.0` | `113.02` | `5.84` | `377.9 s` |
| `medium` | **`20 / 20 (100.0%)`** | `2,080.5` | `102.43` | `5.32` | `496.9 s` |
| `high` | **`20 / 20 (100.0%)`** | `4,751.4` | `97.47` | `5.18` | `1,121.9 s` |
| `xhigh` | **`20 / 20 (100.0%)`** | `5,137.1` | `99.58` | `5.31` | `1,220.3 s` |

### Live Multi-Turn Agent Harnesses (Isolated Temp `HOME`s)

| Harness | API Protocol | Agent Turns | Unit Tests | Warm Hit % | Steady-State Hit % | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `codex` | `/v1/responses` | `4` | **PASS** | `93.81%` | **`99.24%`** | `12.04 s` |
| `oh-my-pi` (`omp`) | `/v1/chat/completions` | `4` (`10` LLM calls) | **PASS** | `93.45%` | **`99.29%`** | `16.99 s` |

---

# Part II — Full-Set BF16 Distribution Fidelity (`fitq eval --preset full`)

Paired token-for-token comparison of the `3.80 bpw` FITQ 1.0 main checkpoint (`a8` activation route) against Meta's original BF16 model across **`1,073,440` identical scored tokens** (`340` short up to `4K` + `80` long up to `16K`, `21` subdomains).

Teacher noise floor: `8.80e-05` KL (`16` rows). Overall: `kl_mean = 0.02338`, `rev_kl_mean = 0.02374`, `top1_match = 96.46%`, `top5_match = 99.80%`, `ppl = 3.1461 → 3.1646` (`+0.59%`), `hc_flip_rate = 0.00099`.

| Domain | Scored Tokens | Forward KL | Reverse KL | Top-1 Match | Top-5 Match | PPL (`orig → quant`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `agentic` | `69,437` | `0.01386` | `0.01405` | `97.32%` | `99.87%` | `2.0966 → 2.1009` |
| `chat` | `109,994` | `0.06934` | `0.06783` | `93.88%` | `99.20%` | `4.2319 → 4.2349` |
| `code` | `44,661` | `0.03471` | `0.03713` | `97.67%` | `99.76%` | `1.5483 → 1.5475` |
| `long_context` | `662,444` | `0.01330` | `0.01405` | `96.71%` | `99.93%` | `3.4148 → 3.4426` |
| `multilingual` | `63,286` | `0.08205` | `0.08058` | `93.45%` | `99.16%` | `5.0977 → 5.1069` |
| `stem` | `68,493` | `0.00277` | `0.00279` | `98.25%` | `100.00%` | `1.9140 → 1.9182` |
| `structured` | `55,125` | `0.01394` | `0.01433` | `97.66%` | `99.94%` | `2.0513 → 2.0687` |
| **Overall** | **`1,073,440`** | **`0.02338`** | **`0.02374`** | **`96.46%`** | **`99.80%`** | **`3.1461 → 3.1646`** |

---

# Part III — Single-GPU End-to-End Task Evaluations (`Suites E & F`)

![Quality Benchmarks and Upstream FITQ Fidelity](figures/05_quality_and_quant_fidelity.png)

## Suite E — Full-Set Open Text Baselines (Competition Math, Coding & Science)

| Benchmark | Sampling & Effort | Score | Mean Output Tokens | Mean Decode (`tok/s`) | Mean $\tau$ | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AIME 2025** (`n = 30`) | `T=1.0, p=0.95, k=64, xhigh` | **`29 / 30 (96.67%)`** | `7,591.2` | **`91.01`** (peak `140.32`) | `4.97` (peak `7.48`) | `2,823.3 s` |
| **HumanEval / HumanEval+** (`n = 164`) | `T=1.0, p=0.95, k=64, high` | **`96.34%` / `92.07%`** (`158` / `151`) | `1,673.2` | **`107.83`** | `5.62` | `3,166.7 s` |
| **GPQA Diamond** (`n = 198`) | `T=1.0, p=0.95, k=64, xhigh` | **`175 / 198 (88.38%)`** | `6,655.7` | **`78.16`** | `4.23` | `19,957.8 s` |

## Suite F — Stratified Single-GPU Multimodal Evaluations (`k = 1`, `seed = 42`, 95% Wilson CI)

> **Methodological note:** Single-GPU stratified `k=1` (`seed=42`) runs below are standalone reproducible measurements reported with exact sample ratios (`n/N`) and 95% Wilson confidence intervals. They are **not** directly comparable to full-dataset multi-attempt (`k=4`) cluster evaluations.

### `MMMU-Pro` (`MMMU/MMMU_Pro`, `T=1.0, p=0.95, k=64, xhigh, max_tokens=16384`)

Deterministic stratified sample: `5` items/subject × `30` subjects from both `standard (10 options)` and `vision` (`seed=42`, `k=1`). All images encoded losslessly as PNG data URIs; `standard (10 options)` images interleaved at `<image k>` markers.

| Split | Sample (`n/N`) | Accuracy | 95% Wilson CI | Mean ViT Encode | Mean Output Tokens | Mean Decode (`tok/s`) | Mean $\tau$ | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard-10` | `150 / 1,730` | **`114/150 (76.00%)`** | `[68.57%–82.13%]` | `1,204.8 ms` | `4,025.9` | `76.14` | `4.14` | `9,675.9 s` |
| `Vision` | `150 / 1,730` | **`117/150 (78.00%)`** | `[70.72%–83.88%]` | `7,797.2 ms` | `3,594.1` | `74.94` | `4.19` | `9,932.2 s` |
| **Combined `MMMU-Pro`** | **`300 / 3,460`** | **`231/300 (77.00%)`** | **`[71.91%–81.40%]`** | `4,501.0 ms` | `3,810.0` | **`75.54`** | **`4.16`** | `19,608.1 s` |

*(Note: `0` unparsed outputs; `21/300` items reached `max_tokens=16384` [`finish_reason="length"`], of which `2` matched the gold letter via fallback extraction.)*

### `ScreenSpot-Pro (Original, Single-Turn No-Tool)` (`likaixin/ScreenSpot-Pro`, `T=1.0, p=0.95, k=64, xhigh, max_tokens=8192`)

Deterministic Hamilton largest-remainder stratified sample across all `26` suites (`23` professional apps + `3` OS suites, `6` categories) balanced proportionally across `text` and `icon` targets (`seed=42`, `k=1`). Lossless PNG preprocessing (proportional downscale only if `max(W, H) > 4096`), unambiguous normalized `[0, 1000]` JSON point prompting, deterministic `point-in-box` grading in original pixel space (`0` unparsed, `0` truncated).

| Subset | Sample (`n/N`) | Accuracy | 95% Wilson CI |
| :--- | :---: | :---: | :---: |
| **Overall (`ScreenSpot-Pro Original`)** | **`230 / 1,581`** | **`168/230 (73.04%)`** | **`[66.96%–78.36%]`** |
| UI Type: `text` | `141 / 977` | `115/141 (81.56%)` | `[74.35%–87.09%]` |
| UI Type: `icon` | `89 / 604` | `53/89 (59.55%)` | `[49.16%–69.15%]` |
| Category: `CAD` | `38 / 261` | `23/38 (60.53%)` | `[44.72%–74.40%]` |
| Category: `Creative` | `49 / 341` | `40/49 (81.63%)` | `[68.64%–90.02%]` |
| Category: `Dev` | `44 / 299` | `30/44 (68.18%)` | `[53.44%–80.00%]` |
| Category: `OS` | `29 / 196` | `22/29 (75.86%)` | `[57.89%–87.78%]` |
| Category: `Office` | `33 / 230` | `28/33 (84.85%)` | `[69.08%–93.35%]` |
| Category: `Scientific` | `37 / 254` | `25/37 (67.57%)` | `[51.46%–80.37%]` |

Runtime telemetry (`n = 230`): `228` cold ViT encodes (`2` LRU cache hits), mean cold high-res ViT encode **`15,092.0 ms`**, mean completion tokens **`714.8`**, mean decode **`63.84 tok/s`**, mean $\tau =$ **`3.60`**, total wall time **`6,919.4 s`**.

---

## Reproduction Commands

```bash
# Build & download checkpoints
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 4
uv run scripts/download_models.py --out-dir models

# Suite A (VRAM, prefill, decode, vision, upstream FITQ eval report extraction)
python3 scripts/bench_suite_a.py

# Suite B (3-tier prefix cache TTFT + multimodal reuse across all 3 protocols)
uv run scripts/bench_prefix_cache.py

# Suite C (single & 8-needle retrieval)
./build/glimmer-bench --only niah-256k
./build/glimmer-bench --only niah-512k
./build/glimmer-bench --only niah-1m
python3 scripts/parse_niah_logs.py
python3 scripts/bench_multi_needle.py

# Suite D (ATEM tool calling, reasoning_effort Pareto, live codex & omp)
python3 scripts/eval_tool_calling.py
python3 scripts/bench_live_harnesses.py

# Suite E (resumable per-item JSONL text evaluations)
python3 scripts/eval_aime2025.py
python3 scripts/eval_humaneval.py
python3 scripts/eval_gpqa.py

# Suite F (stratified single-GPU multimodal evaluations, k=1, seed=42)
uv run scripts/eval_screenspot_pro.py --sanity-check
uv run scripts/eval_screenspot_pro.py
uv run scripts/eval_mmmu_pro.py

# Regenerate all 5 figures from benchmarks/data/
uv run scripts/plot_benchmarks.py
```
