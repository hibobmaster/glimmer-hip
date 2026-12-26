# glimmer-hip Architecture & Systems Design

`glimmer-hip` is a pure C++20 + native HIP inference engine engineered around the exact hardware limits of the **AMD Radeon RX 9070 XT (`gfx1201`, RDNA 4, Wave32, 64 CUs / 32 WGPs, `640 GB/s` GDDR6, `~389 TOPS` INT8 WMMA, 16 GiB VRAM)** running ROCm 10.2.

Every subsystem — weight loading, quantization kernels, hybrid KV storage, speculative drafting, multimodal vision, prefix caching, and HTTP/SSE serving — is designed around two invariants:

1. **Strict 16 GiB Dual-Model Residency:** Both the 30B main model and 5-layer DFlash-2 drafter remain simultaneously GPU-resident with **zero GTT spill** and **`0 B` permanent vision VRAM**.
2. **Verified Numerical & Speculative Parity:** Optimizations preserve exact parity with the reference model semantics (`0/512` greedy speculative diffs, `0.000000e+00` prefix-cache logit drift, `cos_sim >= 0.999` 52-layer text oracle parity, and `0.985–0.996+` 50-layer `int8row` `ViT-G/14` vision feature parity — exceeding PyTorch's own BF16-vs-FP32 floor of `0.9777–0.9858`).

## 1. End-to-End Architecture

```mermaid
flowchart TD
    Clients["Clients (OpenAI SDK, Anthropic SDK, curl, Agent Harnesses)"] --> HTTP["HttpServer (HTTP/1.1 + Chunked + SSE + CORS)"]
    HTTP --> ATEM["ATEM Renderer & Parser + BpeTokenizer (vocab=202,048)"]
    HTTP --> Store["ConversationStore + TokenContinuityEntry Registry"]
    ATEM --> PC["3-Tier PrefixCache (Tier-0 VRAM / Tier-1 RAM / Tier-2 NVMe SSD)"]
    PC --> Vision["GlimmerVisionEncoder (Host-mmap'd ViT-G/14, 0 B Permanent VRAM)"]
    Vision -->|"Lazy PendingImageSpan"| Model["GlimmerModel (52L FITQ 3.80 bpw + HybridKvPool up to 1M)"]
    PC -->|"LCP & SWA Restore"| Model
    Model -->|"5 Taps {1,13,25,37,49}"| Drafter["DFlash2Runner (5L t4 Block-16 Diffusion + CandidateSelector)"]
    Drafter -->|"Verify M=16 hipGraph"| Model
```

## 2. Single-Slab `GpuArena` Memory Layout (16 GiB Budget)

All model weights and static workspaces are loaded via `pread` through a 16 MiB pinned staging buffer followed by `posix_fadvise(POSIX_FADV_DONTNEED)` (keeping host page-cache bloat near zero) and placed sequentially into contiguous `GpuArena` allocations. This eliminates hundreds of megabytes of per-tensor `hipMalloc` allocator fragmentation.

| Component | GPU VRAM (`GiB`) | Host RAM / Storage |
| :--- | :---: | :--- |
| Main model text weights (`52` layers + `lm_head` + norms) | `12.0805` | `pread` into single `weight_arena_` |
| Main model static workspace (`M<=512` + `15.25 MiB` shared slab + `32.50 MiB` contiguous global prefill alias) | `0.0508` | Aliased for `d_logits_f32_`, Split-K & `hipBLASLt` |
| DFlash-2 drafter weights (`5` layers `t4` + `fc` + selector proj) | `1.2438` | Single `weight_arena_` |
| DFlash-2 SWA-2048 ring (`ring_size=2064`) + workspace | `0.0438` | `40.0 MiB` active ring |
| `embed_tokens` (`int8row`) & selector codebooks (`[202048, 256]` BF16) | `0.0000` | Host-`mmap`'d (`< 20 µs` row lookup) |
| 50-layer `ViT-G/14` + `vision_adapter` + `vision_projection` (`809` tensors) | `0.0000` | Host-`mmap`'d (`1.79 GiB` in `model.fitq`) |
| **Total Static Overhead (excl. KV pool & HIP runtime)** | **`13.4189`** | — |

Measured end-to-end process footprints across all three KV regimes:

| KV Regime | Local SWA + Global KV VRAM | Pinned Host Overflow | Total GPU VRAM | Host RSS |
| :--- | :---: | :---: | :---: | :---: |
| `q8@256K` (pure VRAM) | `1.8075 GiB` | `0.0000 GiB` | `15.4824 GiB` | `0.3962 GiB` |
| `q4@512K` (pure VRAM) | `1.9091 GiB` | `0.0000 GiB` | `15.5840 GiB` | `0.3962 GiB` |
| `q4-tiered@1M` (`384K` VRAM + `664K` pinned host) | `1.4520 GiB` | `2.2852 GiB` | `15.1270 GiB` | `2.6814 GiB` |

## 3. FITQ 1.0 Loader & RDNA 4 (`gfx1201`) Kernel Stack

### 3.1 Strict FITQ 1.0 Verification (`src/fitq_loader.cpp`)
- Validates container magic, version `1`, `64`-byte header alignment, minimal padding, and exact top-level schema.
- Verifies `meta.signature` (SHA-256 over the header with the signature digits masked to 64 `'0'`s), `meta.weights_sha256` (over raw JSON spans), and `meta.source_files` byte sizes and SHA-256 digests when `verify_payload = true`.
- Enforces main ↔ drafter pairing (`model_type`, `config_sha256`, and optional `weights_sha256`).

### 3.2 Quantized Linear Kernels (`src/kernels_fitq.hip`)
- **Online `R_in` FWHT + Per-Token INT8 Activation Quantization:** `wave32_fwht32_reg` executes the first 5 Walsh-Hadamard stages (`stride 1..16`) purely in registers via Wave32 DPP / `permlanex16`, producing a shared `QuantizedActA8` (`d_a`, `d_scale`, `d_sum_a`) reused across projections that share `sign_in` (`q/k/v/gate` and `mlp.gate/mlp.up`).
- **Pure AR Decode (`M = 1`):** `fitq_gemv_a8_hip` uses RDNA 4 `sudot4` dot products, 2× software-pipelined weight prefetch (`T2/T4/T6`), 2× unroll (`T2P5/T3/T3P5/T5`), register-level inverse FWHT, and optional Split-K reduction. Reaches `33.46–33.47 tok/s` (`67.8%` of `640 GB/s` theoretical GDDR6 peak).
- **Speculative Verify (`M = 2..31`, typically `M = 16`):** `fitq_gemm_wmma_a8_hip` drives `gfx1201` `iu8_16x16x16` WMMA instructions with `K_STAGE=16` double-buffered `8 KiB` LDS (16× fewer barriers per `K` loop). `fitq_linear_a8_siblings_hip` fuses up to 4 sibling projections sharing identical `QuantizedActA8`, code, `K`, and `rot_out` into a single launch.
- **Prefill (`Path B` Streaming Unpack + `hipBLASLt` INT8 TN):** For large prompt chunks (`kMaxChunk = 512`), FITQ weights are unpacked on-the-fly into the aliased `d_prefill_slab` (`0` extra VRAM) and multiplied via `hipBLASLt` INT8 TN kernels, lifting `2K–32K` prefill to **`1,670–1,978 tok/s`**. A single shared `hipblasLtHandle_t` (`fitq_get_hipblaslt_handle()`) is also reused by the vision encoder to avoid allocating a duplicate `~164 MiB` cu/hipBLAS context.

### 3.3 `hipGraph` Capture (`src/glimmer_model.cpp`, `src/dflash2_runner.cpp`)
- Fixed `M = 1` AR decode, `M = 16` DFlash-2 verify, and the 5-layer DFlash-2 diffusion draft step are captured into reusable `hipGraphExec_t` graphs.
- Sequence positions are updated via pinned host scalar slots (`h_start_pos_pinned_`, `h_draft_pos_pinned_`) copied asynchronously into device scalars (`d_start_pos_`, `d_draft_pos_`), avoiding stack-local async copies and CPU launch overhead.

## 4. Hybrid 1M KV Pool & Attention (`src/kv_pool.cpp`, `src/kernels_glimmer.hip`)

Muse-Glimmer-1.5 uses a `3:1` hybrid attention layout across 52 layers:
- **39 Local SWA-2048 Layers (`layer_idx % 4 != 3`):** Stored in BF16 ring buffers (`ring_size = 2048 + 128 = 2176` prevents intra-chunk read/write aliasing during prefill). NeoX half-split RoPE (`theta = 500,000`) is applied only on local layers.
- **13 Global NoPE Layers (`layer_idx % 4 == 3`):** No positional encoding. Stored in one of four configurable formats:
  - `BF16` (reference oracle parity verification)
  - `Q8` (group-32 symmetric INT8 + FP16 scale — `256K` pure VRAM)
  - `Q4` (group-32 symmetric INT4 + FP16 scale — `512K` pure VRAM)
  - `Q4_TIERED` (`vram_cap` tokens in VRAM, remaining `[vram_cap, max_ctx)` tokens in zero-copy pinned host RAM — `1M` context)

**Attention Kernel (`gqa16_wmma_flash_attn_gated_hip` — Phase 6 RDNA 4 Roofline Kernel):**
- Unified register-resident BF16 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12`) FlashDecoding kernel (`gqa16_wmma_flash_kernel<KvFmt, NUM_WAVES>`) templated by KV format (`kLocalBf16`, `kGlobalBf16`, `kGlobalQ8`, `kGlobalQ4`, `kGlobalQ4Tiered`) covering all 16 query heads per KV head simultaneously and fusing the sigmoid output gate `SDPA(Q, K, V) * sigmoid(gate)`.
- **Zero `ds_bpermute_b32` & Zero `smem_p`:** Replaces LDS-pipe `__shfl` calls (`168 ds_bpermute_b32`/tile) with pure VALU DPP (`0xB1`, `0x4E`) and `v_permlane16_b32` / `v_permlanex16_b32` primitives for both online-softmax reductions and an in-register Wave32 `16×16` BF16 `P` transpose.
- **Transposed `smem_v_t[2][128][24]` + 1-Barrier Ping-Pong LDS:** Stores `V` transposed so `PV` WMMA loads `8` vectorized `ds_load_b128` fragments per tile instead of `128 ds_load_u16` (`20.5 KiB` LDS/block, cutting `s_wait_dscnt` from `291` to `16` per tile), with software-pipelined raw KV prefetch overlapped with WMMA and **1 `__syncthreads()` per tile**.
- **Shuffle-Free Coalesced `Q4` / `Q8` Dequant:** All 32 lanes directly load `dk16[lane]` / `dv16[lane]` (`64 B` coalesced per head) plus wave-uniform `uint64_t` group-32 scales, eliminating the divergent `if (lane < 8)` path and all 8 cross-lane shuffles per token.
- **Dual-Path Dispatch & Contiguous Global Prefill Arena Aliasing:**
  - `NUM_WAVES = 16` (`Br = 16`, `512` threads): Local SWA (`64` blocks across 32 WGPs = 100% occupancy) and single-pass `M = 1..16` (`graph_m1_`, `graph_m16_`), cutting `M = 16` KV reads in half (`2× → 1×`).
  - `NUM_WAVES = 32` (`Br = 32`, `1024` threads, split K/V prefetch waves): Global prefill (`M > 16`) with `attn_chunk = 64` (`128` blocks across 32 WGPs = 100% occupancy) backed by a contiguous `32.50 MiB` alias spanning the dead tail of `d_mlp_gate_` (`d_k_`, `d_v_`, `+7.00 MiB`) + `d_norm_` (`6.50 MiB`) + `d_act_a_` (`3.25 MiB`) + `d_shared_slab_` (`15.25 MiB`, `+0.75 MiB` total workspace delta).
- Verified with `hipcc -Rpass-analysis=kernel-resource-usage`: `175–182` VGPRs, **`VGPRs Spill: 0`**, **`ScratchSize: 0`**, `8 waves/SIMD` across all 10 template instantiations, and **`0.000000e+00` ULP** Split-K parity across `M = 1`, `M = 16`, and `M = 512`.

## 5. DFlash-2 Speculative Decoding (`src/dflash2_runner.cpp`, `src/kernels_dflash2.hip`)

- **5-Layer Block-16 Diffusion Drafter:** Consumes hidden-state taps from main-model layers `{1, 13, 25, 37, 49}`, concatenates `[5 * 6656]`, projects through `fc` + `hidden_norm`, and maintains a 5-layer SWA-2048 KV ring (`ring_size = 2064`, `40.0 MiB` active).
- **Per-Layer Operators:** Grouped dynamic causal convolution (`kernel_size=2`, `group_size=16`, `block_size=16`), weighted uncentered QK RMSNorm + NeoX RoPE, and GQA-4 (`32Q/8KV`) attention that attends **causally** to cached context tokens and **bidirectionally** across the 16 parallel noise slots.
- **Host-`mmap`'d `CandidateSelector`:** Computes `selector_hidden_proj` (`[15, 256]` FP32) and scores shortlisted candidate rows against the host-`mmap`'d `[202048, 256]` BF16 codebooks (`0 GiB` VRAM, `< 20 µs` CPU lookup).
- **Lossless Verification:** Greedy (`T = 0`) reproduces pure AR token-for-token (`0/512` diffs). Stochastic mode (`T > 0`) runs rejection sampling over the top-16 draft proposal distribution.

## 6. 3-Tier Prefix KV Cache & Continuity (`src/cache/prefix_cache.cpp`)

`PrefixCache` delivers up to `99.99%` steady-state prefix reuse (`93.5%–99.3%` in live multi-turn coding agents) with **`0 B` permanent GPU VRAM overhead**:

1. **`Tier-0` (In-VRAM, `0.000 ms` restore):** Live 13-layer Global NoPE LCP + live 39-layer Local SWA ring (+ live 5-layer DFlash-2 ring when synced).
2. **`Tier-1` (Host RAM LRU, `~3.6 ms` restore):** Lazy-allocated pinned host snapshots captured at **both** `prompt_end` (pre-reasoning) and `turn_end` (post-generation). Each slot stores `78.0 MiB` main SWA + `40.0 MiB` drafter SWA = **`118.0 MiB` exact**. When a client strips assistant `thinking` text on Turn 2, `prompt_end` enables an exact rollback hit without re-prefilling the prompt.
3. **`Tier-2` (NVMe SSD Persistent Block Cache):** Content-addressed append-only storage under `disk_cache_dir`:
   - `blocks/<hash>.gkv`: immutable `256`-token Global KV blocks chained by `(prev_hash, weights_sha256, kv_format, block_index, tokens)`.
   - `anchors/<hash>.swa`: atomic SWA ring manifests + tail KV tokens + integrity checksums.
   - Streamed via `2 × 4 MiB` double-buffered pinned DMA staging slots with `POSIX_FADV_DONTNEED` to keep Linux page-cache usage bounded. Quota enforcement removes least-recently-used anchors and unreferenced blocks automatically.

**Hit-Rate Maximization Features:**
- **`TokenContinuityEntry` Registry:** Stores exact committed token IDs keyed by response ID (`previous_response_id`) or Anthropic `thinking.signature`, enabling exact token-ID splicing (`splice_continuation_tokens`) so re-tokenization never drifts across turns.
- **Session-Pinned Date:** Preserves the session's initial `Current date:` header across midnight rollover using `cached_prefix_heads()`.
- **Insertion-Ordered Tool JSON:** Preserves exact key order inside assistant `tool_calls[].arguments` during ATEM round-trips.
- **Cooperative Abortable Prefill:** Polls `is_client_disconnected(fd)` / `should_abort()` between prefill chunks and layers, preserving clean completed Global KV prefixes via `notify_aborted()` when a client disconnects.

## 7. Zero-Permanent-VRAM Layer-Streamed Vision (`src/vision/`)

`model.fitq` already embeds the complete 50-layer `MuseGlimmerVisionModel` (`D = 1536`, `I = 8960`, `16` heads, `head_dim = 96`, `809` tensors, `1.79 GiB` `int8row` + `exact`).

1. **Decoding & Exact Preprocessing (`src/vision/image_decoder.cpp`):**
   - Decodes base64 data URIs, raw base64, local paths, and HTTP image payloads across JPEG (optional `rocJPEG` hardware VCN decode with CPU fallback), PNG, WebP, and BMP.
   - Implements aspect-ratio-preserving `smart_resize` (multiple of `patch_size * merge_size = 28`, capped at `max_image_tokens = 4096`), RGB normalization `(x/255 - 0.5) / 0.5`, and temporal-major `(temporal=2, C=3, patch_h=14, patch_w=14)` (`1,176` floats/patch) flattening.
   - Expands each image placeholder into `<|image_start|>` + `<|patch|>` × `N_img_tokens` + `<|image_end|>`.
2. **Double-Buffered Layer Streaming (`src/vision/glimmer_vision.cpp`, `src/vision/kernels_vision.hip`):**
   - `init()` performs **zero GPU allocations** (`0 B` permanent VRAM).
   - During `encode()`, fixed scratch aliases onto the idle `GlimmerModel::workspace_arena_`, and a transient RAII `GpuArena` allocates only the active staging buffers (`2 × 35.5 MiB` double-buffered for `N <= 8192`, `1 × 35.5 MiB` single-buffered for larger inputs) plus `[N, 1536]` activations, releasing them immediately on return.
   - Copy stream (`dma_stream_`) overlaps H2D layer transfers with `compute_stream_` execution (`int8row` dequant → BF16 GEMM via the shared `hipBLASLt` handle).
   - Executes `patch_embedder` + 2D-interpolated `[32×32, 1536]` position embeddings → `ln_pre` → `window_index` permutation (`window_size = 448`) → 1-indexed axial 2D RoPE → 50 ViT blocks (`3:1` window/full attention, full at layers `3, 7, ..., 47, 49`) → inverse un-permutation → `ln_post` → channel-first `pixel_shuffle` (`4 × 1536 → 6144`) → dual-GELU `vision_adapter` (`6144 → 4096 → 4096`) → `vision_projection` (`4096 → 6656`) → weightless `perception_emb_norm` (`eps = 1e-5`).
3. **Multimodal 3-Tier Prefix Cache & Lazy Resolution:**
   - `<|patch|>` spans in `PrefixCache`'s logical token-ID vector are replaced with deterministic **negative content-hashed token IDs** derived from `SHA-256(image_bytes || grid_thw)`.
   - `HttpServer` maintains a `256`-entry thread-safe **image-source metadata LRU** (`ImageMetaCache`, keyed by `SHA-256(source || max_image_tokens)` plus `(st_size, st_mtim)` for local paths) so stateless `/v1/chat/completions` turns reuse precomputed grid metadata and negative IDs with **zero Base64/pixel decode** on repeated images, decoding only on a true KV + Vision cache miss.
   - Computed `[N_img_tokens, 6656]` BF16 features live in a bounded **`384 MiB` / `64`-entry Host-RAM LRU** (`GlimmerVisionEncoder`, lazily `0 B` on text-only workloads), protecting in-flight pinned entries (`use_count() > 1`) from intra-request eviction.
   - `PendingImageSpan::resolve_embeds` checks `vision.lookup_cached()` before any lazy pixel decode, and is invoked **only** if a prefix-cache miss requires re-prefilling that image span, so Turn 2+ follow-ups and `A→B→A` / restart cache hits perform **`0` ViT re-encodes**.

## 8. Multi-Protocol HTTP/SSE Gateway (`src/server/`, `src/atem_server.cpp`)

- **`HttpServer` (`src/server/http_server.cpp`):** Multi-threaded HTTP/1.1 server supporting `Transfer-Encoding: chunked` requests, `OPTIONS` CORS preflight, SSE streaming, strict `Content-Length` validation, RAII socket lifetime, and serialized GPU access under `gpu_mu_`. Concurrent `GET /health` and `GET /v1/metrics` probes never block on `gpu_mu_`, reading instead from `PrefixCache`'s `meta_mu_`-guarded shadow stats snapshot and `glimmer-serve`'s `runtime_mu_`-guarded `KvRuntimeSnapshot`.
- **`ConversationStore` (`src/server/conversation_store.cpp`):** In-memory bounded store (`max_conversations = 1024`, `max_responses = 4096`) backing `/v1/responses*` and `/v1/conversations*` lifecycle CRUD, item pagination, and model-assisted compaction.
- **ATEM Protocol Layer (`src/atem_server.cpp`):** Implements Muse-Glimmer-1.5's special-token recipient state machine (`self`, `commentary`, `user`), typed JSON tool calls, native 4-level reasoning strengths (`low=8`, `medium=32`, `high=256`, `xhigh=512`), protocol-level effort compatibility mapping (`minimal`/`none`/`off` → `low`), and overflow errors (`context_length_exceeded` / `model_context_window_exceeded`) when prompts exceed `max_context`.
