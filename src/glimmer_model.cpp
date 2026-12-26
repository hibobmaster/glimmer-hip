#include "glimmer_model.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace glimmer {

namespace {

inline void hip_check_m(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("GlimmerModel HIP error in ") + what + ": " + hipGetErrorString(err));
    }
}

void copy_bf16_gpu_to_f32_host(const uint16_t* d_src, int count, float* h_dst, hipStream_t stream) {
    std::vector<uint16_t> tmp(static_cast<size_t>(count));
    hip_check_m(hipMemcpyAsync(tmp.data(), d_src, static_cast<size_t>(count) * 2, hipMemcpyDeviceToHost, stream),
                "debug D2H");
    hip_check_m(hipStreamSynchronize(stream), "debug sync");
    for (int i = 0; i < count; ++i) h_dst[i] = bf16_bits_to_f32(tmp[i]);
}

} // namespace

GlimmerModel::~GlimmerModel() {
    release();
}

void GlimmerModel::invalidate_graphs() {
    auto clear = [](CapturedGraph& g) {
        if (g.exec)  { (void)hipGraphExecDestroy(g.exec); g.exec = nullptr; }
        if (g.graph) { (void)hipGraphDestroy(g.graph); g.graph = nullptr; }
        g.valid = false;
    };
    clear(graph_m1_);
    clear(graph_m16_);
}

void GlimmerModel::release_workspace() {
    invalidate_graphs();
    for (int i = 0; i < 2; ++i) {
        if (abort_pace_ev_[i]) { (void)hipEventDestroy(abort_pace_ev_[i]); abort_pace_ev_[i] = nullptr; }
    }
    if (embed_copy_done_) { (void)hipEventDestroy(embed_copy_done_); embed_copy_done_ = nullptr; }
    embed_copy_pending_ = false;
    if (default_stream_) { (void)hipStreamDestroy(default_stream_); default_stream_ = nullptr; }
    if (h_embed_pinned_) { (void)hipHostFree(h_embed_pinned_); h_embed_pinned_ = nullptr; }
    if (h_start_pos_pinned_) { (void)hipHostFree(h_start_pos_pinned_); h_start_pos_pinned_ = nullptr; }
    attn_scratch_.release();
    global_prefill_attn_scratch_.release();
    workspace_arena_.release();
    d_hidden_ = d_norm_ = d_q_ = d_k_ = d_v_ = d_gate_ = nullptr;
    d_attn_out_ = d_proj_out_ = d_mlp_gate_ = d_mlp_up_ = nullptr;
    d_act_a_ = nullptr; d_act_scale_ = nullptr; d_act_sum_a_ = nullptr;
    d_shared_slab_ = d_act_scratch_ = d_logits_f32_ = nullptr;
    shared_slab_bytes_ = 0;
    d_tap_buf_ = nullptr; d_argmax_ids_ = nullptr; d_start_pos_ = nullptr;
    workspace_vram_bytes_ = 0;
}

void GlimmerModel::release() {
    release_workspace();
    kv_pool_.release_all();
    for (auto& lw : layers_) {
        free_gpu_exact(lw.input_layernorm);
        free_gpu_exact(lw.post_attention_layernorm);
        free_gpu_exact(lw.pre_feedforward_layernorm);
        free_gpu_exact(lw.post_feedforward_layernorm);
        free_gpu_matrix(lw.q_proj);
        free_gpu_matrix(lw.k_proj);
        free_gpu_matrix(lw.v_proj);
        free_gpu_matrix(lw.gate_proj);
        free_gpu_matrix(lw.o_proj);
        free_gpu_matrix(lw.mlp_gate_proj);
        free_gpu_matrix(lw.mlp_up_proj);
        free_gpu_matrix(lw.mlp_down_proj);
    }
    layers_.clear();
    free_gpu_exact(final_norm_);
    free_gpu_matrix(lm_head_);
    sign_pool_.clear();
    weight_arena_.release();
    fitq_.close();
    weights_vram_bytes_ = 0;
}

void GlimmerModel::allocate_workspace() {
    release_workspace();
    hip_check_m(hipStreamCreateWithFlags(&default_stream_, hipStreamNonBlocking), "hipStreamCreate");
    hip_check_m(hipHostMalloc(&h_embed_pinned_, static_cast<size_t>(kMaxChunk) * cfg_.hidden_size * sizeof(uint16_t),
                              hipHostMallocDefault), "hipHostMalloc(embed_pinned)");
    hip_check_m(hipHostMalloc(&h_start_pos_pinned_, sizeof(int32_t),
                              hipHostMallocDefault), "hipHostMalloc(start_pos_pinned)");
    hip_check_m(hipEventCreateWithFlags(&embed_copy_done_, hipEventDisableTiming), "hipEventCreate(embed)");
    hip_check_m(hipEventCreateWithFlags(&abort_pace_ev_[0], hipEventDisableTiming), "hipEventCreate(abort0)");
    hip_check_m(hipEventCreateWithFlags(&abort_pace_ev_[1], hipEventDisableTiming), "hipEventCreate(abort1)");
    embed_copy_pending_ = false;

    auto align256 = [](size_t b) { return (b + 255ULL) & ~255ULL; };
    const size_t hid_b = static_cast<size_t>(kMaxChunk) * cfg_.hidden_size * sizeof(uint16_t);
    const size_t mlp_b = static_cast<size_t>(kMaxChunk) * cfg_.intermediate_size * sizeof(uint16_t);
    const size_t act_a_elems = static_cast<size_t>(kMaxChunk) * cfg_.hidden_size; // 3.25 MiB (down_proj M>=64 aliases d_shared_slab_!)
    const size_t act_a_b = act_a_elems * sizeof(int8_t);
    const size_t scale_b = static_cast<size_t>(kMaxChunk) * sizeof(float);
    const size_t sum_a_b = static_cast<size_t>(kMaxChunk) * sizeof(int32_t);
    const size_t tap_b = static_cast<size_t>(5) * kMaxLogitsM * cfg_.hidden_size * sizeof(uint16_t);
    const size_t argmax_b = static_cast<size_t>(kMaxLogitsM) * sizeof(int32_t);
    // 15.25 MiB shared slab: backs d_logits_f32_ (12.33 MiB), local attn_scratch_ (8.13 MiB),
    // down_proj A8 (9.75 MiB), Path B hipBLASLt, and forms the tail of the contiguous 32.50 MiB
    // global prefill AttnSplitScratch (d_k_ + d_v_ + 7 MiB tail + d_norm_ + d_act_a_ + d_shared_slab_).
    const size_t logits_b = static_cast<size_t>(kMaxLogitsM) * cfg_.vocab_size * sizeof(float);
    const size_t min_slab_b = (kGlobalPrefillBr >= 64)
        ? static_cast<size_t>(15616ULL * 1024ULL)  // 15.25 MiB (+0.75 MiB) -> 32.50 MiB contiguous
        : static_cast<size_t>(14848ULL * 1024ULL); // 14.50 MiB (+0 B)     -> 31.75 MiB contiguous
    const size_t slab_b = std::max(logits_b, min_slab_b);

    size_t total_arena = align256(hid_b) * 2 + align256(mlp_b) + align256(act_a_b) +
                         align256(scale_b) + align256(sum_a_b) + align256(slab_b) +
                         align256(tap_b) + align256(argmax_b) + 1024ULL;
    workspace_arena_.reserve(total_arena);

    auto a_alloc = [&](auto*& p, size_t elems) {
        p = static_cast<std::remove_reference_t<decltype(p)>>(workspace_arena_.alloc(elems * sizeof(*p), 256));
    };

    // Front region (live or independent of Global Attention)
    a_alloc(d_hidden_, static_cast<size_t>(kMaxChunk) * cfg_.hidden_size);
    a_alloc(d_act_scale_, static_cast<size_t>(kMaxChunk));
    a_alloc(d_act_sum_a_, static_cast<size_t>(kMaxChunk));
    a_alloc(d_tap_buf_, static_cast<size_t>(5) * kMaxLogitsM * cfg_.hidden_size);
    a_alloc(d_argmax_ids_, static_cast<size_t>(kMaxLogitsM));
    a_alloc(d_start_pos_, 1);

    // Contiguous tail region: dead tail of d_mlp_gate_ (d_k_, d_v_, +7 MiB) + d_norm_ + d_act_a_
    // + d_shared_slab_ = 32.50 MiB (Br=64) or 31.75 MiB (Br=56/48) contiguous global prefill scratch!
    a_alloc(d_mlp_gate_, static_cast<size_t>(kMaxChunk) * cfg_.intermediate_size);
    // Live attention projections occupy the first 12.0 MiB of d_mlp_gate_; d_k_/d_v_ sit immediately after.
    size_t q_elems = static_cast<size_t>(kMaxChunk) * cfg_.num_attention_heads * cfg_.head_dim;
    size_t kv_elems = static_cast<size_t>(kMaxChunk) * cfg_.num_key_value_heads * cfg_.head_dim;
    d_q_ = d_mlp_gate_;
    d_gate_ = d_q_ + q_elems;
    d_attn_out_ = d_gate_ + q_elems;
    d_k_ = d_attn_out_ + q_elems;
    d_v_ = d_k_ + kv_elems;
    // For M <= 64 (decode / small chunks), second slice of d_mlp_gate_ serves as d_mlp_up_!
    d_mlp_up_ = d_mlp_gate_ + static_cast<size_t>(64) * cfg_.intermediate_size;

    a_alloc(d_norm_, static_cast<size_t>(kMaxChunk) * cfg_.hidden_size);
    d_proj_out_ = d_norm_; // non-overlapping: d_proj_out_ only live after o_proj/down_proj before residual add!

    a_alloc(d_act_a_, act_a_elems);

    a_alloc(d_shared_slab_, slab_b / sizeof(float));
    shared_slab_bytes_ = slab_b;
    d_logits_f32_ = d_shared_slab_;
    d_act_scratch_ = d_shared_slab_;

    // Alias AttnSplitScratch directly into d_shared_slab_ (idle during layers 0..51 -> saves 8.13 MiB VRAM!)
    attn_scratch_.bind_alias(d_shared_slab_, shared_slab_bytes_ / sizeof(float), kMaxLogitsM);

    // Alias contiguous global prefill scratch across [d_k_, d_shared_slab_ + shared_slab_bytes_)
    const uintptr_t g_begin = reinterpret_cast<uintptr_t>(d_k_);
    const uintptr_t g_end = reinterpret_cast<uintptr_t>(d_shared_slab_) + shared_slab_bytes_;
    const uintptr_t g_expected = align256(mlp_b - (3ULL * q_elems * sizeof(uint16_t))) +
                                 align256(hid_b) + align256(act_a_b) + slab_b;
    if (g_end <= g_begin || (g_end - g_begin) < g_expected || (g_begin % sizeof(float)) != 0) {
        throw std::runtime_error("GlimmerModel::allocate_workspace: global prefill scratch is not contiguous");
    }
    const size_t global_scratch_floats = static_cast<size_t>(g_end - g_begin) / sizeof(float);
    global_prefill_attn_scratch_.bind_alias(
        reinterpret_cast<float*>(d_k_), global_scratch_floats, kGlobalPrefillBr);
    workspace_vram_bytes_ = workspace_arena_.capacity;
}

void GlimmerModel::load(const std::string& model_dir, bool verify_payload, bool keep_vision_resident) {
    release();

    // Parse config.json
    std::ifstream cfs(model_dir + "/config.json");
    if (!cfs) throw std::runtime_error("GlimmerModel: cannot open config.json in " + model_dir);
    std::string ctxt((std::istreambuf_iterator<char>(cfs)), std::istreambuf_iterator<char>());
    JsonValue cj = JsonParser::parse(ctxt);
    const auto& tc = cj.at("text_config");
    cfg_.vocab_size = static_cast<int>(tc.at("vocab_size").as_int());
    cfg_.hidden_size = static_cast<int>(tc.at("hidden_size").as_int());
    cfg_.intermediate_size = static_cast<int>(tc.at("intermediate_size").as_int());
    cfg_.num_hidden_layers = static_cast<int>(tc.at("num_hidden_layers").as_int());
    cfg_.num_attention_heads = static_cast<int>(tc.at("num_attention_heads").as_int());
    cfg_.num_key_value_heads = static_cast<int>(tc.at("num_key_value_heads").as_int());
    cfg_.head_dim = static_cast<int>(tc.at("head_dim").as_int());
    cfg_.sliding_window = static_cast<int>(tc.at("sliding_window").as_int());
    cfg_.rope_theta = static_cast<float>(tc.at("rope_parameters").at("rope_theta").as_double());
    cfg_.qk_scale_factor = static_cast<float>(tc.at("qk_scale_factor").as_double());
    cfg_.rms_norm_eps = static_cast<float>(tc.at("rms_norm_eps").as_double());
    cfg_.post_norm_eps = static_cast<float>(tc.at("post_norm_eps").as_double());
    cfg_.output_multiplier = static_cast<float>(tc.at("output_multiplier").as_double());
    cfg_.final_logit_softcapping = static_cast<float>(tc.at("final_logit_softcapping").as_double());
    cfg_.bos_token_id = static_cast<int>(tc.at("bos_token_id").as_int());
    cfg_.eos_token_id = static_cast<int>(tc.at("eos_token_id").as_int());
    cfg_.pad_token_id = static_cast<int>(tc.at("pad_token_id").as_int());

    // Open FITQ container (mmap, checks signature & weights_sha256; optional full payload verify)
    fitq_.open(model_dir, verify_payload);

    // Host-resident int8row embedding table (0 GiB GPU VRAM!)
    embed_table_ = fitq_.get_host_int8row(fitq_.names().embedding);

    // Reserve a single contiguous VRAM slab for all text weights (eliminates ~400 MiB HIP allocator fragmentation!)
    const std::string& lp = fitq_.names().layers;
    std::unordered_map<std::string, bool> seen_signs;
    size_t arena_est = 0;
    auto est_mat = [&](const std::string& nm) {
        arena_est += fitq_.estimate_record_vram_bytes(nm);
        const auto& r = fitq_.record(nm);
        if (r.rot_in > 1 && !seen_signs.count(r.sign_in)) {
            seen_signs[r.sign_in] = true;
            arena_est += fitq_.estimate_record_vram_bytes(r.sign_in);
        }
    };
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        std::string p = lp + std::to_string(l) + ".";
        arena_est += fitq_.estimate_record_vram_bytes(p + "input_layernorm.weight");
        arena_est += fitq_.estimate_record_vram_bytes(p + "post_attention_layernorm.weight");
        arena_est += fitq_.estimate_record_vram_bytes(p + "pre_feedforward_layernorm.weight");
        arena_est += fitq_.estimate_record_vram_bytes(p + "post_feedforward_layernorm.weight");
        est_mat(p + "self_attn.q_proj.weight");
        est_mat(p + "self_attn.k_proj.weight");
        est_mat(p + "self_attn.v_proj.weight");
        est_mat(p + "self_attn.gate_proj.weight");
        est_mat(p + "self_attn.o_proj.weight");
        est_mat(p + "mlp.gate_proj.weight");
        est_mat(p + "mlp.up_proj.weight");
        est_mat(p + "mlp.down_proj.weight");
    }
    arena_est += fitq_.estimate_record_vram_bytes("model.language_model.norm.weight");
    est_mat(fitq_.names().head);
    weight_arena_.reserve(arena_est + 65536ULL);

    // Stream 52 text decoder layers + final_norm + lm_head to GPU VRAM slab!
    size_t vram = 0;
    size_t sign_vram = 0;
    layers_.resize(static_cast<size_t>(cfg_.num_hidden_layers));

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        auto& lw = layers_[l];
        lw.is_local = HybridKvPool::is_local_layer(l);
        std::string p = lp + std::to_string(l) + ".";

        lw.input_layernorm = fitq_.upload_exact_to_gpu(p + "input_layernorm.weight", &weight_arena_);
        lw.post_attention_layernorm = fitq_.upload_exact_to_gpu(p + "post_attention_layernorm.weight", &weight_arena_);
        lw.pre_feedforward_layernorm = fitq_.upload_exact_to_gpu(p + "pre_feedforward_layernorm.weight", &weight_arena_);
        lw.post_feedforward_layernorm = fitq_.upload_exact_to_gpu(p + "post_feedforward_layernorm.weight", &weight_arena_);
        vram += lw.input_layernorm.nbytes + lw.post_attention_layernorm.nbytes +
                lw.pre_feedforward_layernorm.nbytes + lw.post_feedforward_layernorm.nbytes;

        lw.q_proj = fitq_.upload_matrix_to_gpu(p + "self_attn.q_proj.weight", sign_pool_, &sign_vram, &weight_arena_);
        lw.k_proj = fitq_.upload_matrix_to_gpu(p + "self_attn.k_proj.weight", sign_pool_, &sign_vram, &weight_arena_);
        lw.v_proj = fitq_.upload_matrix_to_gpu(p + "self_attn.v_proj.weight", sign_pool_, &sign_vram, &weight_arena_);
        lw.gate_proj = fitq_.upload_matrix_to_gpu(p + "self_attn.gate_proj.weight", sign_pool_, &sign_vram, &weight_arena_);
        lw.o_proj = fitq_.upload_matrix_to_gpu(p + "self_attn.o_proj.weight", sign_pool_, &sign_vram, &weight_arena_);
        lw.mlp_gate_proj = fitq_.upload_matrix_to_gpu(p + "mlp.gate_proj.weight", sign_pool_, &sign_vram, &weight_arena_);
        lw.mlp_up_proj = fitq_.upload_matrix_to_gpu(p + "mlp.up_proj.weight", sign_pool_, &sign_vram, &weight_arena_);
        lw.mlp_down_proj = fitq_.upload_matrix_to_gpu(p + "mlp.down_proj.weight", sign_pool_, &sign_vram, &weight_arena_);

        vram += lw.q_proj.vram_bytes + lw.k_proj.vram_bytes + lw.v_proj.vram_bytes +
                lw.gate_proj.vram_bytes + lw.o_proj.vram_bytes +
                lw.mlp_gate_proj.vram_bytes + lw.mlp_up_proj.vram_bytes + lw.mlp_down_proj.vram_bytes;
    }

    final_norm_ = fitq_.upload_exact_to_gpu("model.language_model.norm.weight", &weight_arena_);
    vram += final_norm_.nbytes;

    lm_head_ = fitq_.upload_matrix_to_gpu(fitq_.names().head, sign_pool_, &sign_vram, &weight_arena_);
    vram += lm_head_.vram_bytes + sign_vram;
    weights_vram_bytes_ = vram;

    if (keep_vision_resident) {
        fitq_.advise_dontneed_non_vision();
    } else {
        fitq_.advise_dontneed_all_payload();
    }
    allocate_workspace();
    fitq_hipblaslt_warmup(default_stream_);
}

void GlimmerModel::configure_kv(KvMode mode, int max_ctx, int vram_cap) {
    invalidate_graphs();
    kv_pool_.configure(mode, max_ctx, vram_cap);
}

void GlimmerModel::lookup_raw_embeddings_bf16(const int32_t* token_ids, int count, uint16_t* host_out_bf16) const {
    for (int i = 0; i < count; ++i) {
        embed_table_.lookup_bf16(token_ids[i], host_out_bf16 + static_cast<size_t>(i) * cfg_.hidden_size);
    }
}

bool GlimmerModel::run_layers_gpu(
    int M,
    int start_pos,
    const int32_t* d_start_pos,
    int kv_len_hint,
    bool compute_last_logits,
    bool compute_all_logits,
    uint16_t* d_tap_out,
    int tap_token_offset,
    int tap_token_stride,
    ForwardDebugHooks* debug,
    int debug_token_offset,
    int debug_total_tokens,
    hipStream_t stream,
    const std::function<bool()>& should_abort,
    bool skip_embed_norm,
    AbortPaceState* pace_state) {
    const int D = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;

    // 1. Apply weightless pow embed_norm (eps = 1e-5) unless caller already normed text tokens
    //    before injecting post-perception_emb_norm multimodal image embeddings.
    if (!skip_embed_norm) {
        rmsnorm_weightless_pow_bf16_hip(d_hidden_, d_hidden_, M, D, cfg_.rms_norm_eps, stream);
    }
    if (debug && debug->capture_embed) {
        copy_bf16_gpu_to_f32_host(d_hidden_, M * D,
                                  debug->embed_out.data() + static_cast<size_t>(debug_token_offset) * D, stream);
    }

    // Alias idle d_shared_slab_ (15.25 MiB, idle during layers 0..51!) for Split-K and Path B hipBLASLt prefill.
    FitqSplitScratch split_scratch{
        reinterpret_cast<int32_t*>(d_shared_slab_),
        shared_slab_bytes_ / sizeof(int32_t),
        d_shared_slab_,
        shared_slab_bytes_
    };

    // Dynamic sign_in activation quantizer helper (avoids re-rotating when sign_in_name matches!)
    auto run_proj = [&](const GpuFitqMatrix& mat, const uint16_t* d_in, std::string& cur_sign_in,
                        const uint16_t*& cur_in_ptr, uint16_t* d_out_bf16, float* d_out_f32) {
        if (cur_in_ptr != d_in || cur_sign_in != mat.sign_in_name || mat.rot_in == 1) {
            fwht_quant_act_bf16_hip(d_in, mat.d_in_signs, M, mat.K, mat.rot_in,
                                    d_act_a_, d_act_scale_, d_act_sum_a_, d_act_scratch_, stream);
            cur_sign_in = mat.sign_in_name;
            cur_in_ptr = d_in;
        }
        QuantizedActA8 act{d_act_a_, d_act_scale_, d_act_sum_a_, M, mat.K};
        fitq_linear_a8_hip(mat, act, d_out_bf16, d_out_f32, stream, &split_scratch);
    };

    // Double-buffered layer pacing when should_abort is provided on large prefill chunks:
    // persisted across chunks via pace_state so at most 2*pace_stride layers remain in flight
    // across chunk boundaries (~20-30 ms), guaranteeing < 50 ms abort latency with zero GPU bubble.
    const bool enable_layer_abort = (should_abort != nullptr && d_start_pos == nullptr && M >= 64);
    const int pace_stride = (start_pos >= 65536) ? 2 : 3;
    AbortPaceState local_pace{};
    AbortPaceState& pace = pace_state ? *pace_state : local_pace;

    // 2. 52 Decoder Layers
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        if (enable_layer_abort && (l % pace_stride) == 0) {
            hip_check_m(hipEventRecord(abort_pace_ev_[pace.slot], stream), "abort pace record");
            if (pace.prev_pending) {
                int prev_slot = pace.slot ^ 1;
                while (hipEventQuery(abort_pace_ev_[prev_slot]) == hipErrorNotReady) {
                    if (should_abort()) {
                        (void)hipStreamSynchronize(stream);
                        return false;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            if (should_abort()) {
                (void)hipStreamSynchronize(stream);
                return false;
            }
            pace.prev_pending = true;
            pace.slot ^= 1;
        }
        // Capture 5-Tap states BEFORE layer input_layernorm! (0-based layers 1, 13, 25, 37, 49)
        for (int ti = 0; ti < 5; ++ti) {
            if (l == cfg_.tap_layers[ti]) {
                if (d_tap_out != nullptr) {
                    size_t dst_off = (static_cast<size_t>(ti) * tap_token_stride + tap_token_offset) * D;
                    hip_check_m(hipMemcpyAsync(d_tap_out + dst_off, d_hidden_,
                                               static_cast<size_t>(M) * D * sizeof(uint16_t),
                                               hipMemcpyDeviceToDevice, stream), "tap D2D");
                }
                if (debug && debug->capture_taps) {
                    size_t dst_off = (static_cast<size_t>(ti) * debug_total_tokens + debug_token_offset) * D;
                    copy_bf16_gpu_to_f32_host(d_hidden_, M * D, debug->tap_states.data() + dst_off, stream);
                }
            }
        }

        const auto& lw = layers_[l];
        std::string cur_sign;
        const uint16_t* cur_in = nullptr;

        // 2a. input_layernorm (centered, 1+w, eps=1e-5)
        rmsnorm_centered_bf16_hip(d_hidden_, reinterpret_cast<const uint16_t*>(lw.input_layernorm.d_data),
                                  d_norm_, M, D, cfg_.rms_norm_eps, stream);

        // 2b. Q, K, V, Gate projections (dynamically fused when sharing sign_in!)
        bool fuse_qkVG = (lw.q_proj.rot_in > 1 &&
                          lw.q_proj.sign_in_name == lw.k_proj.sign_in_name &&
                          lw.q_proj.sign_in_name == lw.v_proj.sign_in_name &&
                          lw.q_proj.sign_in_name == lw.gate_proj.sign_in_name);
        if (fuse_qkVG) {
            fwht_quant_act_bf16_hip(d_norm_, lw.q_proj.d_in_signs, M, lw.q_proj.K, lw.q_proj.rot_in,
                                    d_act_a_, d_act_scale_, d_act_sum_a_, d_act_scratch_, stream);
            QuantizedActA8 act{d_act_a_, d_act_scale_, d_act_sum_a_, M, lw.q_proj.K};
            const GpuFitqMatrix* mats[4] = {&lw.q_proj, &lw.k_proj, &lw.v_proj, &lw.gate_proj};
            uint16_t* outs[4] = {d_q_, d_k_, d_v_, d_gate_};
            fitq_linear_a8_siblings_hip(mats, outs, nullptr, 4, act, stream, &split_scratch);
        } else {
            run_proj(lw.q_proj, d_norm_, cur_sign, cur_in, d_q_, nullptr);
            run_proj(lw.k_proj, d_norm_, cur_sign, cur_in, d_k_, nullptr);
            run_proj(lw.v_proj, d_norm_, cur_sign, cur_in, d_v_, nullptr);
            run_proj(lw.gate_proj, d_norm_, cur_sign, cur_in, d_gate_, nullptr);
        }

        // 2c-2d. Fused QK norm + RoPE + KV write + GQA-16 WMMA FlashAttention + Sigmoid Gate.
        //   - Local SWA (39 layers):   attn_chunk = 128 (4 splits = 8.125 MiB in d_shared_slab_; no ring collision)
        //   - Global NoPE (13 layers): single QK/KV write for full M (no ring wrap), then attn_chunk = kGlobalPrefillBr
        //     (64 -> 32 splits = 32.50 MiB in contiguous global_prefill_attn_scratch_!)
        //     100% bit-identical Split-K reductions across M=1, M=16, and M=512!
        KvLayerView kv = kv_pool_.layer_view(l);
        const int attn_chunk = lw.is_local ? 128 : kGlobalPrefillBr;
        if (d_start_pos != nullptr || M <= attn_chunk) {
            qk_norm_rope_kv_write_hip(
                d_q_, d_k_, d_v_, kv, M, start_pos, d_start_pos,
                /*apply_rope=*/lw.is_local, cfg_.rope_theta, cfg_.qk_scale_factor, cfg_.rms_norm_eps, stream);
            AttnSplitScratch& s_ref = (!lw.is_local && d_start_pos == nullptr)
                ? global_prefill_attn_scratch_
                : attn_scratch_;
            gqa16_wmma_flash_attn_gated_hip(
                d_q_, d_gate_, kv, M, start_pos, d_start_pos, kv_len_hint,
                d_attn_out_, s_ref, stream);
        } else if (!lw.is_local) {
            qk_norm_rope_kv_write_hip(
                d_q_, d_k_, d_v_, kv, M, start_pos, nullptr,
                /*apply_rope=*/false, cfg_.rope_theta, cfg_.qk_scale_factor, cfg_.rms_norm_eps, stream);
            const size_t q_row = static_cast<size_t>(cfg_.num_attention_heads) * cfg_.head_dim;
            for (int a_off = 0; a_off < M; a_off += attn_chunk) {
                int a_m = std::min(attn_chunk, M - a_off);
                gqa16_wmma_flash_attn_gated_hip(
                    d_q_ + static_cast<size_t>(a_off) * q_row,
                    d_gate_ + static_cast<size_t>(a_off) * q_row,
                    kv, a_m, start_pos + a_off, nullptr, start_pos + a_off + a_m,
                    d_attn_out_ + static_cast<size_t>(a_off) * q_row, global_prefill_attn_scratch_, stream);
            }
        } else {
            const size_t q_row = static_cast<size_t>(cfg_.num_attention_heads) * cfg_.head_dim;
            const size_t kv_row = static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim;
            for (int a_off = 0; a_off < M; a_off += attn_chunk) {
                int a_m = std::min(attn_chunk, M - a_off);
                qk_norm_rope_kv_write_hip(
                    d_q_ + static_cast<size_t>(a_off) * q_row,
                    d_k_ + static_cast<size_t>(a_off) * kv_row,
                    d_v_ + static_cast<size_t>(a_off) * kv_row,
                    kv, a_m, start_pos + a_off, nullptr,
                    /*apply_rope=*/true, cfg_.rope_theta, cfg_.qk_scale_factor, cfg_.rms_norm_eps, stream);
                gqa16_wmma_flash_attn_gated_hip(
                    d_q_ + static_cast<size_t>(a_off) * q_row,
                    d_gate_ + static_cast<size_t>(a_off) * q_row,
                    kv, a_m, start_pos + a_off, nullptr, start_pos + a_off + a_m,
                    d_attn_out_ + static_cast<size_t>(a_off) * q_row, attn_scratch_, stream);
            }
        }

        // 2e. o_proj + fused post_attention_layernorm (centered, 1+w, eps=1e-8) + residual add
        cur_sign.clear(); cur_in = nullptr;
        run_proj(lw.o_proj, d_attn_out_, cur_sign, cur_in, d_proj_out_, nullptr);
        rmsnorm_centered_residual_bf16_hip(
            d_proj_out_, reinterpret_cast<const uint16_t*>(lw.post_attention_layernorm.d_data),
            d_hidden_, M, D, cfg_.post_norm_eps, stream);

        // 2f. pre_feedforward_layernorm (centered, 1+w, eps=1e-5)
        rmsnorm_centered_bf16_hip(d_hidden_, reinterpret_cast<const uint16_t*>(lw.pre_feedforward_layernorm.d_data),
                                  d_norm_, M, D, cfg_.rms_norm_eps, stream);

        // 2g. MLP gate_proj & up_proj + SwiGLU!
        // For M >= 64 (prefill): run gate_proj into d_mlp_gate_, then fused in-place SwiGLU up_proj
        // inside hipBLASLt epilogue (0 bytes d_mlp_up_, eliminates 52 SwiGLU launches + 1 GB DRAM traffic!).
        // For M <= 64 (decode / small chunks): fuse gate+up into aliased d_mlp_gate_ + d_mlp_up_!
        bool fuse_mlp = (lw.mlp_gate_proj.rot_in > 1 &&
                         lw.mlp_gate_proj.sign_in_name == lw.mlp_up_proj.sign_in_name);
        if (M >= 64) {
            fwht_quant_act_bf16_hip(d_norm_, lw.mlp_gate_proj.d_in_signs, M, lw.mlp_gate_proj.K,
                                    lw.mlp_gate_proj.rot_in, d_act_a_, d_act_scale_, d_act_sum_a_, nullptr, stream);
            QuantizedActA8 act_g{d_act_a_, d_act_scale_, d_act_sum_a_, M, lw.mlp_gate_proj.K};
            fitq_linear_a8_hip(lw.mlp_gate_proj, act_g, d_mlp_gate_, nullptr, stream, &split_scratch);
            if (!fuse_mlp) {
                fwht_quant_act_bf16_hip(d_norm_, lw.mlp_up_proj.d_in_signs, M, lw.mlp_up_proj.K,
                                        lw.mlp_up_proj.rot_in, d_act_a_, d_act_scale_, d_act_sum_a_, nullptr, stream);
            }
            QuantizedActA8 act_u{d_act_a_, d_act_scale_, d_act_sum_a_, M, lw.mlp_up_proj.K};
            if (!fitq_linear_a8_swiglu_inplace_hip(lw.mlp_up_proj, act_u, d_mlp_gate_, stream, &split_scratch)) {
                // Fallback (e.g. GLIMMER_PREFILL_ENGINE=wmma): compute up + swiglu in 64-row slices using d_mlp_up_!
                for (int u_off = 0; u_off < M; u_off += 64) {
                    int u_m = std::min(64, M - u_off);
                    QuantizedActA8 sub_u{
                        d_act_a_ + static_cast<size_t>(u_off) * lw.mlp_up_proj.K,
                        d_act_scale_ + u_off, d_act_sum_a_ + u_off, u_m, lw.mlp_up_proj.K};
                    // Alias up slice right into d_shared_slab_ (15.25 MiB >= 2.44 MiB for 64*19968 bf16!)
                    uint16_t* tmp_up = reinterpret_cast<uint16_t*>(d_shared_slab_);
                    fitq_linear_a8_hip(lw.mlp_up_proj, sub_u, tmp_up, nullptr, stream, nullptr);
                    swiglu_bf16_hip(d_mlp_gate_ + static_cast<size_t>(u_off) * I, tmp_up,
                                    d_mlp_gate_ + static_cast<size_t>(u_off) * I, u_m * I, stream);
                }
            }
        } else if (fuse_mlp) {
            fwht_quant_act_bf16_hip(d_norm_, lw.mlp_gate_proj.d_in_signs, M, lw.mlp_gate_proj.K,
                                    lw.mlp_gate_proj.rot_in, d_act_a_, d_act_scale_, d_act_sum_a_, nullptr, stream);
            QuantizedActA8 act{d_act_a_, d_act_scale_, d_act_sum_a_, M, lw.mlp_gate_proj.K};
            const GpuFitqMatrix* mats[2] = {&lw.mlp_gate_proj, &lw.mlp_up_proj};
            uint16_t* outs[2] = {d_mlp_gate_, d_mlp_up_};
            fitq_linear_a8_siblings_hip(mats, outs, nullptr, 2, act, stream, &split_scratch);
            swiglu_bf16_hip(d_mlp_gate_, d_mlp_up_, d_mlp_gate_, M * I, stream);
        } else {
            cur_sign.clear(); cur_in = nullptr;
            run_proj(lw.mlp_gate_proj, d_norm_, cur_sign, cur_in, d_mlp_gate_, nullptr);
            run_proj(lw.mlp_up_proj, d_norm_, cur_sign, cur_in, d_mlp_up_, nullptr);
            swiglu_bf16_hip(d_mlp_gate_, d_mlp_up_, d_mlp_gate_, M * I, stream);
        }

        // 2h. MLP down_proj + fused post_feedforward_layernorm (centered, 1+w, eps=1e-8) + residual add
        // For M >= 64 (prefill): quantize d_mlp_gate_ -> d_shared_slab_ (9.75 MiB <= 15.25 MiB, zero scratch!),
        // then immediately reuse the dead 19.5 MiB d_mlp_gate_ as the Path B hipBLASLt slab for full M=512!
        cur_sign.clear(); cur_in = nullptr;
        if (M >= 64 && lw.mlp_down_proj.rot_in <= 128 &&
            static_cast<size_t>(M) * I <= shared_slab_bytes_) {
            int8_t* d_down_a = reinterpret_cast<int8_t*>(d_shared_slab_);
            fwht_quant_act_bf16_hip(d_mlp_gate_, lw.mlp_down_proj.d_in_signs, M, lw.mlp_down_proj.K,
                                    lw.mlp_down_proj.rot_in, d_down_a, d_act_scale_, d_act_sum_a_,
                                    nullptr, stream);
            QuantizedActA8 d_act{d_down_a, d_act_scale_, d_act_sum_a_, M, lw.mlp_down_proj.K};
            const size_t mlp_gate_bytes = static_cast<size_t>(kMaxChunk) * I * sizeof(uint16_t);
            FitqSplitScratch down_scratch{
                reinterpret_cast<int32_t*>(d_mlp_gate_),
                mlp_gate_bytes / sizeof(int32_t),
                d_mlp_gate_,
                mlp_gate_bytes
            };
            fitq_linear_a8_hip(lw.mlp_down_proj, d_act, d_proj_out_, nullptr, stream, &down_scratch);
        } else if (static_cast<size_t>(M) * I <= static_cast<size_t>(kMaxChunk) * D) {
            run_proj(lw.mlp_down_proj, d_mlp_gate_, cur_sign, cur_in, d_proj_out_, nullptr);
        } else {
            const int max_slice = std::max(1, (kMaxChunk * D) / I);
            for (int d_off = 0; d_off < M; d_off += max_slice) {
                int d_m = std::min(max_slice, M - d_off);
                fwht_quant_act_bf16_hip(d_mlp_gate_ + static_cast<size_t>(d_off) * I,
                                        lw.mlp_down_proj.d_in_signs, d_m, lw.mlp_down_proj.K,
                                        lw.mlp_down_proj.rot_in, d_act_a_, d_act_scale_, d_act_sum_a_,
                                        d_act_scratch_, stream);
                QuantizedActA8 d_act{d_act_a_, d_act_scale_, d_act_sum_a_, d_m, lw.mlp_down_proj.K};
                fitq_linear_a8_hip(lw.mlp_down_proj, d_act, d_proj_out_ + static_cast<size_t>(d_off) * D,
                                   nullptr, stream, &split_scratch);
            }
        }
        rmsnorm_centered_residual_bf16_hip(
            d_proj_out_, reinterpret_cast<const uint16_t*>(lw.post_feedforward_layernorm.d_data),
            d_hidden_, M, D, cfg_.post_norm_eps, stream);

        if (debug) {
            if (l == 0 && debug->capture_layer0) {
                copy_bf16_gpu_to_f32_host(d_hidden_, M * D,
                                          debug->layer0_out.data() + static_cast<size_t>(debug_token_offset) * D, stream);
            }
            if (l == 3 && debug->capture_layer3) {
                copy_bf16_gpu_to_f32_host(d_hidden_, M * D,
                                          debug->layer3_out.data() + static_cast<size_t>(debug_token_offset) * D, stream);
            }
        }
    }

    // 3. Final Uncentered Norm (w directly, NO 1+, eps=1e-5) + FP32 lm_head + Softcap
    if (compute_all_logits) {
        rmsnorm_uncentered_bf16_hip(d_hidden_, reinterpret_cast<const uint16_t*>(final_norm_.d_data),
                                    d_norm_, M, D, cfg_.rms_norm_eps, /*use_pow=*/true, stream);
        compute_lm_head_f32(d_norm_, M, d_logits_f32_, /*apply_softcap=*/true, stream);
        argmax_f32_hip(d_logits_f32_, M, cfg_.vocab_size, d_argmax_ids_, stream);
    } else if (compute_last_logits) {
        const uint16_t* last_h = d_hidden_ + static_cast<size_t>(M - 1) * D;
        rmsnorm_uncentered_bf16_hip(last_h, reinterpret_cast<const uint16_t*>(final_norm_.d_data),
                                    d_norm_, 1, D, cfg_.rms_norm_eps, /*use_pow=*/true, stream);
        compute_lm_head_f32(d_norm_, 1, d_logits_f32_, /*apply_softcap=*/true, stream);
        argmax_f32_hip(d_logits_f32_, 1, cfg_.vocab_size, d_argmax_ids_, stream);
    }
    return true;
}

void GlimmerModel::compute_lm_head_f32(
    const uint16_t* d_hidden_bf16, int M, float* d_out_logits_f32, bool apply_softcap, hipStream_t stream) {
    fwht_quant_act_bf16_hip(d_hidden_bf16, lm_head_.d_in_signs, M, lm_head_.K, lm_head_.rot_in,
                            d_act_a_, d_act_scale_, d_act_sum_a_, d_act_scratch_, stream);
    QuantizedActA8 act{d_act_a_, d_act_scale_, d_act_sum_a_, M, lm_head_.K};
    fitq_linear_a8_hip(lm_head_, act, nullptr, d_out_logits_f32, stream);
    if (apply_softcap) {
        logit_softcap_f32_hip(d_out_logits_f32, M * cfg_.vocab_size,
                              cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
    }
}

void GlimmerModel::compute_lm_head_rows_f32(
    const uint16_t* d_hidden_bf16, int M, const int32_t* d_row_ids, int K_cand,
    float* d_out_logits_f32, bool apply_softcap, hipStream_t stream) {
    fwht_quant_act_bf16_hip(d_hidden_bf16, lm_head_.d_in_signs, M, lm_head_.K, lm_head_.rot_in,
                            d_act_a_, d_act_scale_, d_act_sum_a_, d_act_scratch_, stream);
    QuantizedActA8 act{d_act_a_, d_act_scale_, d_act_sum_a_, M, lm_head_.K};
    fitq_linear_a8_rows_hip(lm_head_, act, d_row_ids, K_cand, d_out_logits_f32, stream);
    if (apply_softcap) {
        logit_softcap_f32_hip(d_out_logits_f32, M * K_cand,
                              cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
    }
}

int GlimmerModel::forward_tokens(
    const int32_t* token_ids,
    int n_tokens,
    int start_pos,
    bool compute_last_logits,
    bool compute_all_logits,
    uint16_t* d_tap_out,
    int tap_token_stride,
    ForwardDebugHooks* debug,
    hipStream_t stream,
    const std::function<bool()>& should_abort,
    bool* aborted_mid_chunk,
    const std::vector<MultimodalEmbedSpan>* mm_spans) {
    if (aborted_mid_chunk) *aborted_mid_chunk = false;
    if (!stream) stream = default_stream_;
    if (n_tokens <= 0) return 0;
    if (compute_all_logits && n_tokens > kMaxLogitsM) {
        throw std::runtime_error("GlimmerModel: compute_all_logits requires n_tokens <= kMaxLogitsM");
    }
    if (start_pos + n_tokens > kv_pool_.max_ctx()) {
        throw std::runtime_error("GlimmerModel: sequence exceeds KV pool max_ctx=" + std::to_string(kv_pool_.max_ctx()));
    }

    const int D = cfg_.hidden_size;
    if (tap_token_stride <= 0) tap_token_stride = n_tokens;

    if (debug) {
        if (debug->capture_embed) {
            debug->embed_raw.resize(static_cast<size_t>(n_tokens) * D);
            debug->embed_out.resize(static_cast<size_t>(n_tokens) * D);
        }
        if (debug->capture_layer0) debug->layer0_out.resize(static_cast<size_t>(n_tokens) * D);
        if (debug->capture_layer3) debug->layer3_out.resize(static_cast<size_t>(n_tokens) * D);
        if (debug->capture_taps)   debug->tap_states.resize(static_cast<size_t>(5) * n_tokens * D);
    }

    AbortPaceState pace_state{};
    int completed = 0;
    for (int off = 0; off < n_tokens; off += kMaxChunk) {
        if (should_abort && should_abort()) {
            (void)hipStreamSynchronize(stream);
            kv_pool_.set_seq_len(start_pos + completed);
            return completed;
        }

        int chunk = std::min(kMaxChunk, n_tokens - off);
        bool is_last_chunk = (off + chunk == n_tokens);

        // Wait until previous async H2D from h_embed_pinned_ has finished before overwriting!
        if (embed_copy_pending_) {
            if (should_abort) {
                while (hipEventQuery(embed_copy_done_) == hipErrorNotReady) {
                    if (should_abort()) {
                        (void)hipStreamSynchronize(stream);
                        embed_copy_pending_ = false;
                        kv_pool_.set_seq_len(start_pos + completed);
                        return completed;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            } else {
                hip_check_m(hipEventSynchronize(embed_copy_done_), "embed copy sync");
            }
            embed_copy_pending_ = false;
        }
        const int chunk_start_pos = start_pos + off;
        const int chunk_end_pos = chunk_start_pos + chunk;
        bool has_mm = false;
        if (mm_spans && !mm_spans->empty()) {
            for (const auto& sp : *mm_spans) {
                if (sp.num_tokens > 0 && sp.start_pos < chunk_end_pos && sp.start_pos + sp.num_tokens > chunk_start_pos) {
                    has_mm = true;
                    break;
                }
            }
        }
        // Lookup embeddings on host (0 GiB VRAM!) into pinned staging buffer
        if (!has_mm) {
            for (int i = 0; i < chunk; ++i) {
                const int32_t tid = token_ids[off + i];
                if (tid < 0 || tid == 200092) {
                    throw std::runtime_error("GlimmerModel: uncovered image placeholder token id=" +
                                             std::to_string(tid) + " at pos=" +
                                             std::to_string(chunk_start_pos + i));
                }
            }
            lookup_raw_embeddings_bf16(token_ids + off, chunk, h_embed_pinned_);
        } else {
            // Replace negative content-hashed IDs & kPatchId (200092) with token 0 before text embed lookup
            for (int i = 0; i < chunk; ++i) {
                const int32_t tid = token_ids[off + i];
                const int32_t safe_id = (tid < 0 || tid == 200092) ? 0 : tid;
                embed_table_.lookup_bf16(safe_id, h_embed_pinned_ + static_cast<size_t>(i) * D);
            }
        }
        if (debug && debug->capture_embed) {
            for (int i = 0; i < chunk * D; ++i) {
                debug->embed_raw[static_cast<size_t>(off) * D + i] = bf16_bits_to_f32(h_embed_pinned_[i]);
            }
        }
        hip_check_m(hipMemcpyAsync(d_hidden_, h_embed_pinned_,
                                   static_cast<size_t>(chunk) * D * sizeof(uint16_t),
                                   hipMemcpyHostToDevice, stream), "embed H2D");
        if (has_mm) {
            // Norm text embeddings BEFORE overwriting image positions (image embeds already passed perception_emb_norm!)
            rmsnorm_weightless_pow_bf16_hip(d_hidden_, d_hidden_, chunk, D, cfg_.rms_norm_eps, stream);
            // Verify every negative placeholder token in this chunk is covered by a span
            for (int i = 0; i < chunk; ++i) {
                const int32_t tid = token_ids[off + i];
                if (tid < 0 || tid == 200092) {
                    const int pos = chunk_start_pos + i;
                    bool covered = false;
                    for (const auto& sp : *mm_spans) {
                        if (pos >= sp.start_pos && pos < sp.start_pos + sp.num_tokens && sp.embeds_bf16 != nullptr) {
                            covered = true;
                            break;
                        }
                    }
                    if (!covered) {
                        throw std::runtime_error("GlimmerModel: uncovered image placeholder token at pos=" +
                                                 std::to_string(pos));
                    }
                }
            }
            for (const auto& sp : *mm_spans) {
                const int lo = std::max(sp.start_pos, chunk_start_pos);
                const int hi = std::min(sp.start_pos + sp.num_tokens, chunk_end_pos);
                if (hi <= lo) continue;
                const int cnt = hi - lo;
                const size_t src_off = static_cast<size_t>(lo - sp.start_pos) * D;
                const size_t dst_off = static_cast<size_t>(lo - chunk_start_pos) * D;
                hip_check_m(hipMemcpyAsync(d_hidden_ + dst_off, sp.embeds_bf16 + src_off,
                                           static_cast<size_t>(cnt) * D * sizeof(uint16_t),
                                           hipMemcpyHostToDevice, stream), "mm embed H2D");
            }
            // Wait for host->device copy of image embeddings before caller may reuse host buffer
            hip_check_m(hipStreamSynchronize(stream), "mm embed sync");
        }
        hip_check_m(hipEventRecord(embed_copy_done_, stream), "embed event record");
        embed_copy_pending_ = true;

        bool ok = run_layers_gpu(
            chunk, start_pos + off, /*d_start_pos=*/nullptr, start_pos + off + chunk,
            /*compute_last_logits=*/is_last_chunk && compute_last_logits,
            /*compute_all_logits=*/compute_all_logits,
            d_tap_out, off, tap_token_stride,
            debug, off, n_tokens, stream, should_abort, /*skip_embed_norm=*/has_mm,
            &pace_state);
        if (!ok) {
            embed_copy_pending_ = false;
            if (aborted_mid_chunk) *aborted_mid_chunk = true;
            kv_pool_.set_seq_len(start_pos + completed);
            return completed;
        }
        completed = off + chunk;
    }
    kv_pool_.set_seq_len(start_pos + completed);
    return completed;
}

void GlimmerModel::forward_fixed_graph(
    const int32_t* token_ids,
    int M,
    int start_pos,
    bool compute_all_logits,
    uint16_t* d_tap_out,
    hipStream_t stream) {
    if (!stream) stream = default_stream_;
    if (M != 1 && M != 16) {
        forward_tokens(token_ids, M, start_pos, !compute_all_logits, compute_all_logits,
                       d_tap_out, M, nullptr, stream);
        return;
    }
    if (start_pos + M > kv_pool_.max_ctx()) {
        throw std::runtime_error("GlimmerModel: sequence exceeds KV pool max_ctx");
    }

    // Bucket split-K hint so hipGraph uses optimal split count as context grows.
    // Buckets 512 / 1024 / 2048 all share fixed_blocks_per_split = 4 (64 tok/split),
    // making M=1 AR and M=16 DFlash-2 bit-identical even across bucket boundaries!
    int kv_len = start_pos + M;
    int bucket = (kv_len < 512) ? 512
               : (kv_len < 1024) ? 1024
               : (kv_len < 2048) ? 2048
               : (kv_len < 4096) ? 4096
               : (kv_len < 16384) ? 16384
               : (kv_len < 65536) ? 65536
               : kv_pool_.max_ctx();

    CapturedGraph& g = (M == 1) ? graph_m1_ : graph_m16_;

    // Stage embeddings and dynamic start_pos in pinned host memory BEFORE graph launch
    if (embed_copy_pending_) {
        hip_check_m(hipEventSynchronize(embed_copy_done_), "graph embed sync");
        embed_copy_pending_ = false;
    }
    lookup_raw_embeddings_bf16(token_ids, M, h_embed_pinned_);
    *h_start_pos_pinned_ = start_pos;
    hip_check_m(hipMemcpyAsync(d_hidden_, h_embed_pinned_,
                               static_cast<size_t>(M) * cfg_.hidden_size * sizeof(uint16_t),
                               hipMemcpyHostToDevice, stream), "graph embed H2D");
    hip_check_m(hipMemcpyAsync(d_start_pos_, h_start_pos_pinned_, sizeof(int32_t),
                               hipMemcpyHostToDevice, stream), "graph start_pos H2D");
    hip_check_m(hipEventRecord(embed_copy_done_, stream), "graph embed event");
    embed_copy_pending_ = true;

    bool need_capture = (!g.valid || g.M != M || g.all_logits != compute_all_logits ||
                         g.tap_ptr != d_tap_out || g.kv_bucket != bucket);

    if (need_capture) {
        if (g.exec)  { (void)hipGraphExecDestroy(g.exec); g.exec = nullptr; }
        if (g.graph) { (void)hipGraphDestroy(g.graph); g.graph = nullptr; }
        g.valid = false;

        hip_check_m(hipStreamSynchronize(stream), "pre-capture sync");
        hip_check_m(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed), "hipStreamBeginCapture");
        run_layers_gpu(
            M, 0, d_start_pos_, bucket,
            /*compute_last_logits=*/!compute_all_logits,
            /*compute_all_logits=*/compute_all_logits,
            d_tap_out, 0, M,
            nullptr, 0, 0, stream);
        hip_check_m(hipStreamEndCapture(stream, &g.graph), "hipStreamEndCapture");
        hip_check_m(hipGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "hipGraphInstantiate");
        g.M = M;
        g.all_logits = compute_all_logits;
        g.tap_ptr = d_tap_out;
        g.kv_bucket = bucket;
        g.valid = true;
    }

    hip_check_m(hipGraphLaunch(g.exec, stream), "hipGraphLaunch");
    kv_pool_.set_seq_len(start_pos + M);
}

} // namespace glimmer
