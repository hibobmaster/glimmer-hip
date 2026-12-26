#include "dflash2_runner.hpp"
#include "prefix_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace glimmer {

namespace {

inline void hip_check_d(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("DFlash2Runner HIP error in ") + what + ": " + hipGetErrorString(err));
    }
}

// Fast deterministic Philox/SplitMix64 PRNG for lossless stochastic rejection sampling
inline uint64_t next_u64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline float next_uniform_f32(uint64_t& state) {
    return static_cast<float>((next_u64(state) >> 40) * (1.0 / 16777216.0));
}

// Compute filtered target distribution (temperature + top_k + top_p) over a float logit row [V]
struct FilteredDist {
    std::vector<int32_t> ids;
    std::vector<float> probs;
    float prob_of(int32_t tok) const {
        for (size_t i = 0; i < ids.size(); ++i) if (ids[i] == tok) return probs[i];
        return 0.0f;
    }
};

FilteredDist compute_filtered_target_dist(const float* logits, int V, const SamplingParams& sp) {
    FilteredDist d;
    if (sp.temperature <= 0.0f) {
        int32_t best_id = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best_id = i; }
        }
        d.ids = {best_id};
        d.probs = {1.0f};
        return d;
    }

    int k = (sp.top_k > 0 && sp.top_k < V) ? sp.top_k : V;
    // Partial sort indices for top_k (fast O(V + k log k) via nth_element on top-K buffer)
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(static_cast<size_t>(k) + 1);
    float thresh = -1e38f;
    for (int i = 0; i < V; ++i) {
        float v = logits[i];
        if (static_cast<int>(top.size()) < k) {
            top.emplace_back(v, i);
            if (static_cast<int>(top.size()) == k) {
                std::make_heap(top.begin(), top.end(), [](const auto& a, const auto& b) {
                    return a.first > b.first; // min-heap on score
                });
                thresh = top.front().first;
            }
        } else if (v > thresh) {
            std::pop_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            top.back() = {v, i};
            std::push_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            thresh = top.front().first;
        }
    }
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    float inv_t = 1.0f / sp.temperature;
    float mx = top[0].first * inv_t;
    double sum = 0.0;
    d.ids.resize(top.size());
    d.probs.resize(top.size());
    for (size_t i = 0; i < top.size(); ++i) {
        d.ids[i] = top[i].second;
        float p = std::exp(top[i].first * inv_t - mx);
        d.probs[i] = p;
        sum += p;
    }
    float inv_sum = static_cast<float>(1.0 / sum);
    for (float& p : d.probs) p *= inv_sum;

    // Top-p nucleus truncation
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        float cum = 0.0f;
        size_t keep = d.probs.size();
        for (size_t i = 0; i < d.probs.size(); ++i) {
            cum += d.probs[i];
            if (cum >= sp.top_p) { keep = i + 1; break; }
        }
        d.ids.resize(keep);
        d.probs.resize(keep);
        float renorm = 0.0f;
        for (float p : d.probs) renorm += p;
        for (float& p : d.probs) p /= renorm;
    }
    return d;
}

int32_t sample_from_dist(const FilteredDist& d, uint64_t& rng) {
    if (d.ids.size() == 1) return d.ids[0];
    float u = next_uniform_f32(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        acc += d.probs[i];
        if (u <= acc) return d.ids[i];
    }
    return d.ids.back();
}

} // namespace

DFlash2Runner::~DFlash2Runner() {
    release();
}

void DFlash2Runner::invalidate_draft_graph() {
    if (draft_graph_exec_) { (void)hipGraphExecDestroy(draft_graph_exec_); draft_graph_exec_ = nullptr; }
    if (draft_graph_)      { (void)hipGraphDestroy(draft_graph_); draft_graph_ = nullptr; }
    draft_graph_valid_ = false;
}

void DFlash2Runner::release_workspace() {
    invalidate_draft_graph();
    if (h_noise_pinned_) { (void)hipHostFree(h_noise_pinned_); h_noise_pinned_ = nullptr; }
    if (h_draft_pos_pinned_) { (void)hipHostFree(h_draft_pos_pinned_); h_draft_pos_pinned_ = nullptr; }
    workspace_arena_.release();
    d_kv_k_ring_ = d_kv_v_ring_ = nullptr;
    d_ctx_cat_ = d_ctx_hid_ = d_ctx_k_ = d_ctx_v_ = nullptr;
    d_h_ = d_norm_ = d_conv_k_ = d_conv_io_ = nullptr;
    d_q_ = d_k_noise_ = d_v_noise_ = d_attn_out_ = d_proj_out_ = nullptr;
    d_mlp_gate_ = d_mlp_up_ = nullptr;
    d_sel_proj_ = nullptr;
    d_act_a_ = nullptr;
    d_act_scale_ = nullptr;
    d_act_sum_a_ = nullptr;
    d_act_scratch_ = nullptr;
    d_top16_ids_ = nullptr;
    d_top16_vals_ = nullptr;
    d_draft_pos_ = nullptr;
    cache_vram_bytes_ = 0;
}

void DFlash2Runner::release() {
    release_workspace();
    free_gpu_matrix(fc_);
    free_gpu_exact(hidden_norm_);
    for (auto& lw : layers_) {
        free_gpu_exact(lw.input_layernorm);
        free_gpu_exact(lw.post_attention_layernorm);
        free_gpu_exact(lw.q_norm);
        free_gpu_exact(lw.k_norm);
        free_gpu_exact(lw.attention_conv_base_kernel);
        free_gpu_exact(lw.mlp_conv_base_kernel);
        free_gpu_matrix(lw.attention_conv_proj);
        free_gpu_matrix(lw.mlp_conv_proj);
        free_gpu_matrix(lw.q_proj);
        free_gpu_matrix(lw.k_proj);
        free_gpu_matrix(lw.v_proj);
        free_gpu_matrix(lw.o_proj);
        free_gpu_matrix(lw.mlp_gate_proj);
        free_gpu_matrix(lw.mlp_up_proj);
        free_gpu_matrix(lw.mlp_down_proj);
    }
    layers_.clear();
    free_gpu_exact(final_norm_);
    free_gpu_matrix(selector_hidden_proj_);
    sign_pool_.clear();
    weight_arena_.release();
    h_pred_codebook_ = nullptr;
    h_succ_codebook_ = nullptr;
    fitq_.close();
    weights_vram_bytes_ = 0;
}

void DFlash2Runner::allocate_workspace() {
    release_workspace();

    const int D = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int B = cfg_.block_size; // 16

    // Single contiguous GpuArena for the 5-layer SWA KV ring + static drafter workspace
    // with non-overlapping buffer aliasing (saves ~34 MiB vs original 25 hipMalloc allocations!).
    const size_t ring_elems = static_cast<size_t>(cfg_.num_hidden_layers) * kRingSize *
                              cfg_.num_key_value_heads * cfg_.head_dim;
    const size_t q_elems = static_cast<size_t>(B) * cfg_.num_attention_heads * cfg_.head_dim;
    const size_t kv_elems = static_cast<size_t>(B) * cfg_.num_key_value_heads * cfg_.head_dim;
    const size_t ctx_kv_elems = static_cast<size_t>(kMaxCtxChunk) * cfg_.num_key_value_heads * cfg_.head_dim;

    // Union slab shared across non-overlapping phases:
    //   Phase A (ingest_context_taps): d_ctx_cat_ + d_ctx_hid_ + d_ctx_k_ + d_ctx_v_ (~1.28 MiB)
    //   Phase B (draft attention):     d_q_ + d_k_noise_ + d_v_noise_ + d_attn_out_ (~0.31 MiB)
    //   Phase C (draft MLP):           d_mlp_gate_ + d_mlp_up_ (~1.22 MiB)
    const size_t union_bf16_elems = std::max({
        static_cast<size_t>(kMaxCtxChunk) * 5 * D + static_cast<size_t>(kMaxCtxChunk) * D + 2 * ctx_kv_elems,
        2 * q_elems + 2 * kv_elems,
        static_cast<size_t>(2) * B * I
    });

    const size_t align = 256;
    auto align_up = [&](size_t n) { return (n + align - 1) & ~(align - 1); };
    size_t total_bytes = 0;
    auto plan = [&](size_t elems, size_t elem_sz) {
        total_bytes = align_up(total_bytes) + elems * elem_sz;
    };

    plan(ring_elems, sizeof(uint16_t));                                    // d_kv_k_ring_
    plan(ring_elems, sizeof(uint16_t));                                    // d_kv_v_ring_
    plan(union_bf16_elems, sizeof(uint16_t));                              // ctx / attn / mlp union
    plan(static_cast<size_t>(B) * D, sizeof(uint16_t));                    // d_h_
    plan(static_cast<size_t>(B) * D, sizeof(uint16_t));                    // d_norm_ (aliased with d_proj_out_)
    plan(static_cast<size_t>(B) * 1664, sizeof(uint16_t));                 // d_conv_k_
    plan(static_cast<size_t>(B) * D, sizeof(uint16_t));                    // d_conv_io_
    plan(static_cast<size_t>(B - 1) * cfg_.selector_rank, sizeof(float));  // d_sel_proj_
    plan(static_cast<size_t>(kMaxCtxChunk) * 5 * D, sizeof(int8_t));       // d_act_a_
    plan(static_cast<size_t>(kMaxCtxChunk), sizeof(float));                // d_act_scale_
    plan(static_cast<size_t>(kMaxCtxChunk), sizeof(int32_t));              // d_act_sum_a_
    plan(static_cast<size_t>(kMaxCtxChunk) * 5 * D, sizeof(float));        // d_act_scratch_
    plan(static_cast<size_t>(B - 1) * 16, sizeof(int32_t));                // d_top16_ids_
    plan(static_cast<size_t>(B - 1) * 16, sizeof(float));                  // d_top16_vals_
    plan(1, sizeof(int32_t));                                              // d_draft_pos_

    workspace_arena_.reserve(total_bytes);

    auto alloc = [&](auto*& p, size_t elems) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(p)>>;
        p = static_cast<T*>(workspace_arena_.alloc(elems * sizeof(T), align));
    };

    alloc(d_kv_k_ring_, ring_elems);
    alloc(d_kv_v_ring_, ring_elems);

    hip_check_d(hipHostMalloc(&h_noise_pinned_, static_cast<size_t>(B) * D * sizeof(uint16_t),
                              hipHostMallocDefault), "hipHostMalloc(noise)");
    hip_check_d(hipHostMalloc(&h_draft_pos_pinned_, sizeof(int32_t),
                              hipHostMallocDefault), "hipHostMalloc(draft_pos_pinned)");

    uint16_t* union_buf = nullptr;
    alloc(union_buf, union_bf16_elems);
    d_ctx_cat_ = union_buf;
    d_ctx_hid_ = d_ctx_cat_ + static_cast<size_t>(kMaxCtxChunk) * 5 * D;
    d_ctx_k_ = d_ctx_hid_ + static_cast<size_t>(kMaxCtxChunk) * D;
    d_ctx_v_ = d_ctx_k_ + ctx_kv_elems;

    d_q_ = union_buf;
    d_k_noise_ = d_q_ + q_elems;
    d_v_noise_ = d_k_noise_ + kv_elems;
    d_attn_out_ = d_v_noise_ + kv_elems;

    d_mlp_gate_ = union_buf;
    d_mlp_up_ = d_mlp_gate_ + static_cast<size_t>(B) * I;

    alloc(d_h_, static_cast<size_t>(B) * D);
    alloc(d_norm_, static_cast<size_t>(B) * D);
    d_proj_out_ = d_norm_; // non-overlapping: d_proj_out_ only live after o_proj/down_proj!
    alloc(d_conv_k_, static_cast<size_t>(B) * 1664);
    alloc(d_conv_io_, static_cast<size_t>(B) * D);
    alloc(d_sel_proj_, static_cast<size_t>(B - 1) * cfg_.selector_rank);

    alloc(d_act_a_, static_cast<size_t>(kMaxCtxChunk) * 5 * D);
    alloc(d_act_scale_, static_cast<size_t>(kMaxCtxChunk));
    alloc(d_act_sum_a_, static_cast<size_t>(kMaxCtxChunk));
    alloc(d_act_scratch_, static_cast<size_t>(kMaxCtxChunk) * 5 * D);

    alloc(d_top16_ids_, static_cast<size_t>(B - 1) * 16);
    alloc(d_top16_vals_, static_cast<size_t>(B - 1) * 16);
    alloc(d_draft_pos_, 1);

    cache_vram_bytes_ = workspace_arena_.capacity;
}

void DFlash2Runner::load(const std::string& drafter_dir, const GlimmerModel& target, bool verify_payload) {
    release();

    // Parse drafter config.json
    std::ifstream cfs(drafter_dir + "/config.json");
    if (!cfs) throw std::runtime_error("DFlash2Runner: cannot open config.json in " + drafter_dir);
    std::string ctxt((std::istreambuf_iterator<char>(cfs)), std::istreambuf_iterator<char>());
    JsonValue cj = JsonParser::parse(ctxt);
    cfg_.hidden_size = static_cast<int>(cj.at("hidden_size").as_int());
    cfg_.intermediate_size = static_cast<int>(cj.at("intermediate_size").as_int());
    cfg_.num_hidden_layers = static_cast<int>(cj.at("num_hidden_layers").as_int());
    cfg_.num_attention_heads = static_cast<int>(cj.at("num_attention_heads").as_int());
    cfg_.num_key_value_heads = static_cast<int>(cj.at("num_key_value_heads").as_int());
    cfg_.head_dim = static_cast<int>(cj.at("head_dim").as_int());
    cfg_.sliding_window = static_cast<int>(cj.at("sliding_window").as_int());
    cfg_.rope_theta = static_cast<float>(cj.at("rope_parameters").at("rope_theta").as_double());
    cfg_.rms_norm_eps = static_cast<float>(cj.at("rms_norm_eps").as_double());
    const auto& dc = cj.at("dflash_config");
    cfg_.block_size = static_cast<int>(dc.at("block_size").as_int());
    cfg_.mask_token_id = static_cast<int>(dc.at("mask_token_id").as_int());
    cfg_.conv_kernel_size = static_cast<int>(dc.at("conv_kernel_size").as_int());
    cfg_.conv_group_size = static_cast<int>(dc.at("conv_group_size").as_int());
    cfg_.selector_rank = static_cast<int>(dc.at("selector_rank").as_int());
    cfg_.selector_top_k = static_cast<int>(dc.at("selector_top_k").as_int());

    fitq_.open(drafter_dir, verify_payload);
    // Strict FORMAT.md §4.2.4 pairing check against target model!
    fitq_.verify_drafter_pair(target.fitq_file());

    // Reserve single contiguous VRAM slab for drafter weights!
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
    est_mat("fc.weight");
    arena_est += fitq_.estimate_record_vram_bytes("hidden_norm.weight");
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        std::string p = lp + std::to_string(l) + ".";
        arena_est += fitq_.estimate_record_vram_bytes(p + "input_layernorm.weight");
        arena_est += fitq_.estimate_record_vram_bytes(p + "post_attention_layernorm.weight");
        arena_est += fitq_.estimate_record_vram_bytes(p + "self_attn.q_norm.weight");
        arena_est += fitq_.estimate_record_vram_bytes(p + "self_attn.k_norm.weight");
        arena_est += fitq_.estimate_record_vram_bytes(p + "attention_conv.base_kernel");
        arena_est += fitq_.estimate_record_vram_bytes(p + "mlp_conv.base_kernel");
        est_mat(p + "attention_conv.kernel_projection.weight");
        est_mat(p + "mlp_conv.kernel_projection.weight");
        est_mat(p + "self_attn.q_proj.weight");
        est_mat(p + "self_attn.k_proj.weight");
        est_mat(p + "self_attn.v_proj.weight");
        est_mat(p + "self_attn.o_proj.weight");
        est_mat(p + "mlp.gate_proj.weight");
        est_mat(p + "mlp.up_proj.weight");
        est_mat(p + "mlp.down_proj.weight");
    }
    arena_est += fitq_.estimate_record_vram_bytes("norm.weight");
    est_mat("candidate_selector.hidden_projection.weight");
    weight_arena_.reserve(arena_est + 65536ULL);

    size_t vram = 0;
    size_t sign_vram = 0;

    fc_ = fitq_.upload_matrix_to_gpu("fc.weight", sign_pool_, &sign_vram, &weight_arena_);
    hidden_norm_ = fitq_.upload_exact_to_gpu("hidden_norm.weight", &weight_arena_);
    vram += fc_.vram_bytes + hidden_norm_.nbytes;

    layers_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        auto& lw = layers_[l];
        std::string p = lp + std::to_string(l) + ".";
        lw.input_layernorm = fitq_.upload_exact_to_gpu(p + "input_layernorm.weight", &weight_arena_);
        lw.post_attention_layernorm = fitq_.upload_exact_to_gpu(p + "post_attention_layernorm.weight", &weight_arena_);
        lw.q_norm = fitq_.upload_exact_to_gpu(p + "self_attn.q_norm.weight", &weight_arena_);
        lw.k_norm = fitq_.upload_exact_to_gpu(p + "self_attn.k_norm.weight", &weight_arena_);
        lw.attention_conv_base_kernel = fitq_.upload_exact_to_gpu(p + "attention_conv.base_kernel", &weight_arena_);
        lw.mlp_conv_base_kernel = fitq_.upload_exact_to_gpu(p + "mlp_conv.base_kernel", &weight_arena_);
        vram += lw.input_layernorm.nbytes + lw.post_attention_layernorm.nbytes +
                lw.q_norm.nbytes + lw.k_norm.nbytes +
                lw.attention_conv_base_kernel.nbytes + lw.mlp_conv_base_kernel.nbytes;

        lw.attention_conv_proj = fitq_.upload_matrix_to_gpu(p + "attention_conv.kernel_projection.weight", sign_pool_, &sign_vram, &weight_arena_);
        lw.mlp_conv_proj = fitq_.upload_matrix_to_gpu(p + "mlp_conv.kernel_projection.weight", sign_pool_, &sign_vram, &weight_arena_);
        lw.q_proj = fitq_.upload_matrix_to_gpu(p + "self_attn.q_proj.weight", sign_pool_, &sign_vram, &weight_arena_);
        lw.k_proj = fitq_.upload_matrix_to_gpu(p + "self_attn.k_proj.weight", sign_pool_, &sign_vram, &weight_arena_);
        lw.v_proj = fitq_.upload_matrix_to_gpu(p + "self_attn.v_proj.weight", sign_pool_, &sign_vram, &weight_arena_);
        lw.o_proj = fitq_.upload_matrix_to_gpu(p + "self_attn.o_proj.weight", sign_pool_, &sign_vram, &weight_arena_);
        lw.mlp_gate_proj = fitq_.upload_matrix_to_gpu(p + "mlp.gate_proj.weight", sign_pool_, &sign_vram, &weight_arena_);
        lw.mlp_up_proj = fitq_.upload_matrix_to_gpu(p + "mlp.up_proj.weight", sign_pool_, &sign_vram, &weight_arena_);
        lw.mlp_down_proj = fitq_.upload_matrix_to_gpu(p + "mlp.down_proj.weight", sign_pool_, &sign_vram, &weight_arena_);
        vram += lw.attention_conv_proj.vram_bytes + lw.mlp_conv_proj.vram_bytes +
                lw.q_proj.vram_bytes + lw.k_proj.vram_bytes + lw.v_proj.vram_bytes + lw.o_proj.vram_bytes +
                lw.mlp_gate_proj.vram_bytes + lw.mlp_up_proj.vram_bytes + lw.mlp_down_proj.vram_bytes;
    }

    final_norm_ = fitq_.upload_exact_to_gpu("norm.weight", &weight_arena_);
    selector_hidden_proj_ = fitq_.upload_matrix_to_gpu("candidate_selector.hidden_projection.weight", sign_pool_, &sign_vram, &weight_arena_);
    vram += final_norm_.nbytes + selector_hidden_proj_.vram_bytes + sign_vram;
    weights_vram_bytes_ = vram;

    // Keep the two [202048, 256] BF16 codebooks host-resident via mmap (0 GiB VRAM, bit-exact BF16!)
    h_pred_codebook_ = reinterpret_cast<const uint16_t*>(
        fitq_.part_ptr(fitq_.record("candidate_selector.predecessor_codebook"), "data"));
    h_succ_codebook_ = reinterpret_cast<const uint16_t*>(
        fitq_.part_ptr(fitq_.record("candidate_selector.successor_codebook"), "data"));

    allocate_workspace();
}

void DFlash2Runner::reset_cache() {
    // Ring positions are overwritten before read based on draft_pos; no memset needed!
}

void DFlash2Runner::run_fc_and_selector_proj_test(
    const uint16_t* d_taps_5_m_d, int M,
    std::vector<float>& out_fc_before_norm,
    std::vector<float>& out_hidden_norm,
    std::vector<float>& out_selector_last,
    hipStream_t stream) {
    const int D = cfg_.hidden_size;
    out_fc_before_norm.resize(static_cast<size_t>(M) * D);
    out_hidden_norm.resize(static_cast<size_t>(M) * D);
    std::vector<uint16_t> tmp;

    for (int off = 0; off < M; off += kMaxCtxChunk) {
        int chunk = std::min(kMaxCtxChunk, M - off);
        concat_5taps_bf16_hip(d_taps_5_m_d + static_cast<size_t>(off) * D, M, chunk, D, d_ctx_cat_, stream);
        fwht_quant_act_bf16_hip(d_ctx_cat_, fc_.d_in_signs, chunk, fc_.K, fc_.rot_in,
                                d_act_a_, d_act_scale_, d_act_sum_a_, d_act_scratch_, stream);
        QuantizedActA8 act{d_act_a_, d_act_scale_, d_act_sum_a_, chunk, fc_.K};
        fitq_linear_a8_hip(fc_, act, d_ctx_hid_, nullptr, stream);

        tmp.resize(static_cast<size_t>(chunk) * D);
        hip_check_d(hipMemcpyAsync(tmp.data(), d_ctx_hid_, tmp.size() * 2, hipMemcpyDeviceToHost, stream), "fc D2H");
        hip_check_d(hipStreamSynchronize(stream), "fc sync");
        for (size_t i = 0; i < tmp.size(); ++i) {
            out_fc_before_norm[static_cast<size_t>(off) * D + i] = bf16_bits_to_f32(tmp[i]);
        }

        rmsnorm_uncentered_bf16_hip(d_ctx_hid_, reinterpret_cast<const uint16_t*>(hidden_norm_.d_data),
                                    d_ctx_hid_, chunk, D, cfg_.rms_norm_eps, /*use_pow=*/false, stream);
        hip_check_d(hipMemcpyAsync(tmp.data(), d_ctx_hid_, tmp.size() * 2, hipMemcpyDeviceToHost, stream), "hn D2H");
        hip_check_d(hipStreamSynchronize(stream), "hn sync");
        for (size_t i = 0; i < tmp.size(); ++i) {
            out_hidden_norm[static_cast<size_t>(off) * D + i] = bf16_bits_to_f32(tmp[i]);
        }

        if (off + chunk == M) {
            // candidate_selector.hidden_projection on last token (already in d_ctx_hid_[chunk-1])
            const uint16_t* last_h = d_ctx_hid_ + static_cast<size_t>(chunk - 1) * D;
            fwht_quant_act_bf16_hip(last_h, selector_hidden_proj_.d_in_signs, 1, selector_hidden_proj_.K,
                                    selector_hidden_proj_.rot_in, d_act_a_, d_act_scale_, d_act_sum_a_, d_act_scratch_, stream);
            QuantizedActA8 sact{d_act_a_, d_act_scale_, d_act_sum_a_, 1, selector_hidden_proj_.K};
            fitq_linear_a8_hip(selector_hidden_proj_, sact, nullptr, d_sel_proj_, stream);
            out_selector_last.resize(cfg_.selector_rank);
            hip_check_d(hipMemcpyAsync(out_selector_last.data(), d_sel_proj_, cfg_.selector_rank * sizeof(float),
                                       hipMemcpyDeviceToHost, stream), "sel D2H");
            hip_check_d(hipStreamSynchronize(stream), "sel sync");
        }
    }
}

void DFlash2Runner::ingest_context_taps(
    const uint16_t* d_taps, int tap_stride, int n_ctx, int ctx_start_pos, hipStream_t stream) {
    if (n_ctx <= 0) return;
    const int D = cfg_.hidden_size;
    const size_t ring_layer_stride = static_cast<size_t>(kRingSize) * cfg_.num_key_value_heads * cfg_.head_dim;
    FitqSplitScratch split_scratch{
        reinterpret_cast<int32_t*>(d_act_scratch_),
        static_cast<size_t>(kMaxCtxChunk) * 5 * static_cast<size_t>(D)
    };

    for (int off = 0; off < n_ctx; off += kMaxCtxChunk) {
        int chunk = std::min(kMaxCtxChunk, n_ctx - off);
        // Concatenate 5 taps for tokens [off .. off + chunk)
        concat_5taps_bf16_hip(d_taps + static_cast<size_t>(off) * D, tap_stride, chunk, D, d_ctx_cat_, stream);

        // fc (33280 -> 6656) + hidden_norm (uncentered T5-style RMSNorm)
        fwht_quant_act_bf16_hip(d_ctx_cat_, fc_.d_in_signs, chunk, fc_.K, fc_.rot_in,
                                d_act_a_, d_act_scale_, d_act_sum_a_, d_act_scratch_, stream);
        QuantizedActA8 fc_act{d_act_a_, d_act_scale_, d_act_sum_a_, chunk, fc_.K};
        fitq_linear_a8_hip(fc_, fc_act, d_ctx_hid_, nullptr, stream, &split_scratch);
        rmsnorm_uncentered_bf16_hip(d_ctx_hid_, reinterpret_cast<const uint16_t*>(hidden_norm_.d_data),
                                    d_ctx_hid_, chunk, D, cfg_.rms_norm_eps, /*use_pow=*/false, stream);

        // Populate context K/V for each of the 5 drafter layers (each has its OWN sign_in!)
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            const auto& lw = layers_[l];
            // k_proj
            fwht_quant_act_bf16_hip(d_ctx_hid_, lw.k_proj.d_in_signs, chunk, lw.k_proj.K, lw.k_proj.rot_in,
                                    d_act_a_, d_act_scale_, d_act_sum_a_, d_act_scratch_, stream);
            QuantizedActA8 kact{d_act_a_, d_act_scale_, d_act_sum_a_, chunk, lw.k_proj.K};
            fitq_linear_a8_hip(lw.k_proj, kact, d_ctx_k_, nullptr, stream, &split_scratch);

            // v_proj (distinct sign_in!)
            fwht_quant_act_bf16_hip(d_ctx_hid_, lw.v_proj.d_in_signs, chunk, lw.v_proj.K, lw.v_proj.rot_in,
                                    d_act_a_, d_act_scale_, d_act_sum_a_, d_act_scratch_, stream);
            QuantizedActA8 vact{d_act_a_, d_act_scale_, d_act_sum_a_, chunk, lw.v_proj.K};
            fitq_linear_a8_hip(lw.v_proj, vact, d_ctx_v_, nullptr, stream, &split_scratch);

            // k_norm + RoPE + write to drafter SWA ring
            uint16_t* k_ring_l = d_kv_k_ring_ + static_cast<size_t>(l) * ring_layer_stride;
            uint16_t* v_ring_l = d_kv_v_ring_ + static_cast<size_t>(l) * ring_layer_stride;
            draft_qk_norm_rope_hip(
                nullptr, d_ctx_k_, d_ctx_v_, nullptr,
                reinterpret_cast<const uint16_t*>(lw.k_norm.d_data),
                k_ring_l, v_ring_l, chunk, ctx_start_pos + off, nullptr,
                /*write_to_ring=*/true, kRingSize, cfg_.rope_theta, cfg_.rms_norm_eps, stream);
        }
    }
}

void DFlash2Runner::run_draft_backbone_gpu(GlimmerModel& target, const int32_t* d_pos_ptr, hipStream_t stream) {
    const int B = cfg_.block_size; // 16
    const int D = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const size_t ring_layer_stride = static_cast<size_t>(kRingSize) * cfg_.num_key_value_heads * cfg_.head_dim;

    FitqSplitScratch split_scratch{
        reinterpret_cast<int32_t*>(d_act_scratch_),
        static_cast<size_t>(kMaxCtxChunk) * 5 * static_cast<size_t>(D)
    };

    // Each drafter matrix has its own distinct sign_in (never share across drafter linears!)
    auto run_lin = [&](const GpuFitqMatrix& mat, const uint16_t* d_in, int M, uint16_t* out_bf16, float* out_f32) {
        fwht_quant_act_bf16_hip(d_in, mat.d_in_signs, M, mat.K, mat.rot_in,
                                d_act_a_, d_act_scale_, d_act_sum_a_, d_act_scratch_, stream);
        QuantizedActA8 act{d_act_a_, d_act_scale_, d_act_sum_a_, M, mat.K};
        fitq_linear_a8_hip(mat, act, out_bf16, out_f32, stream, &split_scratch);
    };

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = layers_[l];

        // --- 1. Attention Sublayer with Grouped Dynamic Causal Conv ---
        rmsnorm_uncentered_bf16_hip(d_h_, reinterpret_cast<const uint16_t*>(lw.input_layernorm.d_data),
                                    d_norm_, B, D, cfg_.rms_norm_eps, /*use_pow=*/false, stream);
        run_lin(lw.attention_conv_proj, d_norm_, B, d_conv_k_, nullptr);
        grouped_dynamic_conv_bf16_hip(d_norm_, d_conv_k_,
                                      reinterpret_cast<const uint16_t*>(lw.attention_conv_base_kernel.d_data),
                                      d_conv_io_, B, D, /*side=*/0, stream);

        run_lin(lw.q_proj, d_conv_io_, B, d_q_, nullptr);
        run_lin(lw.k_proj, d_conv_io_, B, d_k_noise_, nullptr);
        run_lin(lw.v_proj, d_conv_io_, B, d_v_noise_, nullptr);

        draft_qk_norm_rope_hip(
            d_q_, d_k_noise_, d_v_noise_,
            reinterpret_cast<const uint16_t*>(lw.q_norm.d_data),
            reinterpret_cast<const uint16_t*>(lw.k_norm.d_data),
            d_k_noise_, d_v_noise_, B, 0, d_pos_ptr,
            /*write_to_ring=*/false, kRingSize, cfg_.rope_theta, cfg_.rms_norm_eps, stream);

        const uint16_t* k_ring_l = d_kv_k_ring_ + static_cast<size_t>(l) * ring_layer_stride;
        const uint16_t* v_ring_l = d_kv_v_ring_ + static_cast<size_t>(l) * ring_layer_stride;
        draft_bidir_attn_hip(
            d_q_, k_ring_l, v_ring_l, d_k_noise_, d_v_noise_,
            0, d_pos_ptr, kRingSize, cfg_.sliding_window, d_attn_out_, stream);

        run_lin(lw.o_proj, d_attn_out_, B, d_proj_out_, nullptr);
        grouped_dynamic_conv_bf16_hip(d_proj_out_, d_conv_k_,
                                      reinterpret_cast<const uint16_t*>(lw.attention_conv_base_kernel.d_data),
                                      d_conv_io_, B, D, /*side=*/1, stream);
        residual_add_bf16_hip(d_h_, d_conv_io_, B * D, stream);

        // --- 2. MLP Sublayer with Grouped Dynamic Causal Conv ---
        rmsnorm_uncentered_bf16_hip(d_h_, reinterpret_cast<const uint16_t*>(lw.post_attention_layernorm.d_data),
                                    d_norm_, B, D, cfg_.rms_norm_eps, /*use_pow=*/false, stream);
        run_lin(lw.mlp_conv_proj, d_norm_, B, d_conv_k_, nullptr);
        grouped_dynamic_conv_bf16_hip(d_norm_, d_conv_k_,
                                      reinterpret_cast<const uint16_t*>(lw.mlp_conv_base_kernel.d_data),
                                      d_conv_io_, B, D, /*side=*/0, stream);

        run_lin(lw.mlp_gate_proj, d_conv_io_, B, d_mlp_gate_, nullptr);
        run_lin(lw.mlp_up_proj, d_conv_io_, B, d_mlp_up_, nullptr);
        swiglu_bf16_hip(d_mlp_gate_, d_mlp_up_, d_mlp_gate_, B * I, stream);
        run_lin(lw.mlp_down_proj, d_mlp_gate_, B, d_proj_out_, nullptr);

        grouped_dynamic_conv_bf16_hip(d_proj_out_, d_conv_k_,
                                      reinterpret_cast<const uint16_t*>(lw.mlp_conv_base_kernel.d_data),
                                      d_conv_io_, B, D, /*side=*/1, stream);
        residual_add_bf16_hip(d_h_, d_conv_io_, B * D, stream);
    }

    // Final norm on positions 1..15 (15 drafted slots)
    const uint16_t* h_pred = d_h_ + D;
    rmsnorm_uncentered_bf16_hip(h_pred, reinterpret_cast<const uint16_t*>(final_norm_.d_data),
                                d_norm_, B - 1, D, cfg_.rms_norm_eps, /*use_pow=*/false, stream);

    // DFlash-2 CandidateSelector is trained against RAW target lm_head unary logits
    // (dflash_config omits output_multiplier & final_logit_softcapping -> 1.0 & None!)
    target.compute_lm_head_f32(d_norm_, B - 1, target.d_logits_f32(), /*apply_softcap=*/false, stream);

    // Extract Top-16 unary candidates per position on GPU!
    topk16_f32_hip(target.d_logits_f32(), B - 1, target.config().vocab_size, d_top16_ids_, d_top16_vals_, stream);

    // CandidateSelector hidden projection [15, 6656] -> [15, 256] FP32
    run_lin(selector_hidden_proj_, d_norm_, B - 1, nullptr, d_sel_proj_);
}

void DFlash2Runner::draft_step(
    GlimmerModel& target,
    int32_t anchor_token_id,
    int draft_pos,
    const SamplingParams& sp,
    uint64_t& rng_state,
    DraftProposal& out,
    hipStream_t stream) {
    if (!stream) stream = target.default_stream();
    const int B = cfg_.block_size; // 16
    const int D = cfg_.hidden_size;

    // 1. Construct raw noise_embeds = [anchor, mask, ..., mask] BYPASSING embed_norm!
    int32_t noise_ids[16];
    noise_ids[0] = anchor_token_id;
    for (int i = 1; i < B; ++i) noise_ids[i] = cfg_.mask_token_id;
    target.lookup_raw_embeddings_bf16(noise_ids, B, h_noise_pinned_);

    *h_draft_pos_pinned_ = draft_pos;
    hip_check_d(hipMemcpyAsync(d_h_, h_noise_pinned_, static_cast<size_t>(B) * D * sizeof(uint16_t),
                               hipMemcpyHostToDevice, stream), "noise H2D");
    hip_check_d(hipMemcpyAsync(d_draft_pos_, h_draft_pos_pinned_, sizeof(int32_t),
                               hipMemcpyHostToDevice, stream), "draft_pos H2D");

    // 2. Capture & launch hipGraph for the fixed 16-token 5-layer diffusion + lm_head + top16 + selector_proj!
    if (!draft_graph_valid_) {
        hip_check_d(hipStreamSynchronize(stream), "pre-draft-capture sync");
        hip_check_d(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed), "draft BeginCapture");
        run_draft_backbone_gpu(target, d_draft_pos_, stream);
        hip_check_d(hipStreamEndCapture(stream, &draft_graph_), "draft EndCapture");
        hip_check_d(hipGraphInstantiate(&draft_graph_exec_, draft_graph_, nullptr, nullptr, 0), "draft GraphInst");
        draft_graph_valid_ = true;
    }
    hip_check_d(hipGraphLaunch(draft_graph_exec_, stream), "draft GraphLaunch");

    // 3. Copy tiny results back to host: top16_ids (960 B), top16_vals (960 B), sel_proj (15 KB)
    int32_t h_top_ids[15][16];
    float h_top_vals[15][16];
    float h_sel[15][256];
    hip_check_d(hipMemcpyAsync(h_top_ids, d_top16_ids_, sizeof(h_top_ids), hipMemcpyDeviceToHost, stream), "top_ids D2H");
    hip_check_d(hipMemcpyAsync(h_top_vals, d_top16_vals_, sizeof(h_top_vals), hipMemcpyDeviceToHost, stream), "top_vals D2H");
    hip_check_d(hipMemcpyAsync(h_sel, d_sel_proj_, sizeof(h_sel), hipMemcpyDeviceToHost, stream), "sel_proj D2H");
    hip_check_d(hipStreamSynchronize(stream), "draft sync");

    // 4. CandidateSelector sequential pairwise path walk (rank=256, top_k=16):
    //    S_t(a, b) = U_t(b) + <predecessor_codebook[a] * H_t, successor_codebook[b]>
    int32_t prev_id = anchor_token_id;
    const int R = cfg_.selector_rank; // 256
    float ctx_vec[256];

    for (int t = 0; t < 15; ++t) {
        const uint16_t* pred_row = h_pred_codebook_ + static_cast<size_t>(prev_id) * R;
        for (int r = 0; r < R; ++r) {
            ctx_vec[r] = bf16_bits_to_f32(pred_row[r]) * h_sel[t][r];
        }

        float scores[16];
        for (int k = 0; k < 16; ++k) {
            int32_t cid = h_top_ids[t][k];
            out.cand_ids[t][k] = cid;
            const uint16_t* succ_row = h_succ_codebook_ + static_cast<size_t>(cid) * R;
            float bil = 0.0f;
            for (int r = 0; r < R; ++r) bil += ctx_vec[r] * bf16_bits_to_f32(succ_row[r]);
            scores[k] = h_top_vals[t][k] + bil;
        }

        if (sp.temperature <= 0.0f) {
            int best_k = 0;
            for (int k = 1; k < 16; ++k) {
                if (scores[k] > scores[best_k]) best_k = k;
            }
            out.draft_ids[t] = h_top_ids[t][best_k];
            out.chosen_prob[t] = 1.0f;
            for (int k = 0; k < 16; ++k) out.cand_probs[t][k] = (k == best_k) ? 1.0f : 0.0f;
        } else {
            // Normalize draft distribution strictly on the 16-candidate support for unbiased rejection sampling!
            float inv_t = 1.0f / sp.temperature;
            float mx = scores[0] * inv_t;
            for (int k = 1; k < 16; ++k) mx = std::max(mx, scores[k] * inv_t);
            float sum = 0.0f;
            for (int k = 0; k < 16; ++k) {
                out.cand_probs[t][k] = std::exp(scores[k] * inv_t - mx);
                sum += out.cand_probs[t][k];
            }
            for (int k = 0; k < 16; ++k) out.cand_probs[t][k] /= sum;
            float u = next_uniform_f32(rng_state);
            float acc = 0.0f;
            int pick = 15;
            for (int k = 0; k < 16; ++k) {
                acc += out.cand_probs[t][k];
                if (u <= acc) { pick = k; break; }
            }
            out.draft_ids[t] = h_top_ids[t][pick];
            out.chosen_prob[t] = out.cand_probs[t][pick];
        }
        prev_id = out.draft_ids[t];
    }
}

SpeculativeStats DFlash2Runner::generate(
    GlimmerModel& target,
    const std::vector<int32_t>& prompt_ids,
    int max_new_tokens,
    const SamplingParams& sp,
    bool use_speculative,
    const std::vector<int32_t>& stop_token_ids,
    std::vector<int32_t>& generated_ids,
    const std::function<bool(int32_t)>& on_token,
    hipStream_t stream,
    PrefixCache* prefix_cache,
    const std::function<bool()>& should_abort,
    const std::vector<PendingImageSpan>* pending_images) {
    if (!stream) stream = target.default_stream();
    SpeculativeStats stats;
    generated_ids.clear();
    if (prompt_ids.empty() || max_new_tokens <= 0) return stats;

    auto is_stop = [&](int32_t tok) {
        for (int32_t s : stop_token_ids) if (tok == s) return true;
        return false;
    };

    const int V = target.config().vocab_size;
    const int D = target.config().hidden_size;
    uint64_t rng = sp.seed;
    const int prompt_len = static_cast<int>(prompt_ids.size());
    const bool use_cache = (prefix_cache != nullptr && prefix_cache->enabled());

    if (should_abort && should_abort()) {
        stats.aborted = true;
        return stats;
    }

    // 0. Hybrid Prefix KV Cache lookup (Tier-0 live VRAM or Tier-1 Host-RAM SWA restore)
    int hit_tokens = 0;
    if (use_cache) {
        PrefixCacheLookup hit = prefix_cache->prepare_prefix(
            target, is_loaded() ? this : nullptr, prompt_ids, use_speculative, stream);
        hit_tokens = hit.hit_tokens;
        stats.cached_tokens = hit.hit_tokens;
        stats.cache_tier = static_cast<int>(hit.tier);
        stats.cache_restore_ms = hit.restore_ms;
    } else {
        target.reset_kv();
        reset_cache();
    }

    // 0b. Lazily encode ONLY images overlapping the uncached prefill suffix [hit_tokens .. prompt_len).
    //     On Tier-0 / Tier-1 / Tier-2 NVMe hits, resolve_embeds() is NEVER called (0 ViT executions!).
    std::vector<MultimodalEmbedSpan> resolved_mm_spans;
    if (pending_images && !pending_images->empty()) {
        resolved_mm_spans.reserve(pending_images->size());
        for (const auto& pi : *pending_images) {
            if (pi.num_tokens <= 0 || pi.start_pos + pi.num_tokens <= hit_tokens) continue;
            if (!pi.resolve_embeds) {
                throw std::runtime_error("DFlash2Runner: pending image span missing resolve_embeds");
            }
            const uint16_t* emb = pi.resolve_embeds();
            if (!emb) {
                throw std::runtime_error("DFlash2Runner: resolve_embeds returned null");
            }
            resolved_mm_spans.push_back(MultimodalEmbedSpan{pi.start_pos, pi.num_tokens, emb});
        }
    }
    const std::vector<MultimodalEmbedSpan>* mm_ptr = resolved_mm_spans.empty() ? nullptr : &resolved_mm_spans;

    // 1. Abortable chunked prefill over uncached suffix [hit_tokens .. prompt_len)
    auto t_prefill0 = std::chrono::steady_clock::now();
    const int suffix_len = prompt_len - hit_tokens;
    const int tap_keep = use_speculative ? std::min(suffix_len, cfg_.sliding_window) : 0;
    const int no_tap_len = suffix_len - tap_keep;

    if (no_tap_len > 0) {
        bool mid_abort = false;
        int done = target.forward_tokens(
            prompt_ids.data() + hit_tokens, no_tap_len, hit_tokens,
            /*compute_last_logits=*/!use_speculative && (tap_keep == 0),
            /*compute_all_logits=*/false, nullptr, 0, nullptr, stream,
            should_abort, &mid_abort, mm_ptr);
        if (done < no_tap_len || (should_abort && should_abort())) {
            hip_check_d(hipStreamSynchronize(stream), "abort prefill sync");
            stats.aborted = true;
            if (use_cache) {
                int clean_len = hit_tokens + done;
                int dirty_end = mid_abort ? std::min(prompt_len, clean_len + GlimmerModel::kMaxChunk) : clean_len;
                prefix_cache->notify_aborted(prompt_ids, clean_len, dirty_end, /*drafter_synced=*/false, 0);
            }
            return stats;
        }
    }

    if (use_speculative && tap_keep > 0) {
        // Chunk tap capture by <= kMaxChunk (<= 32.5 MiB temporary VRAM vs 130 MiB for 2048 tokens)
        // and check should_abort between every chunk!
        const int tap_base = hit_tokens + no_tap_len;
        const int tap_buf_toks = std::min(tap_keep, GlimmerModel::kMaxChunk);
        uint16_t* d_prompt_taps = nullptr;
        hip_check_d(hipMalloc(&d_prompt_taps, static_cast<size_t>(5) * tap_buf_toks * D * sizeof(uint16_t)),
                    "hipMalloc(prompt_taps)");
        struct HipFreeGuard {
            uint16_t* ptr;
            ~HipFreeGuard() { if (ptr) (void)hipFree(ptr); }
        } tap_guard{d_prompt_taps};

        for (int off = 0; off < tap_keep; off += tap_buf_toks) {
            if (should_abort && should_abort()) {
                hip_check_d(hipStreamSynchronize(stream), "abort tap prefill sync");
                stats.aborted = true;
                if (use_cache) {
                    int clean_len = tap_base + off;
                    prefix_cache->notify_aborted(prompt_ids, clean_len, clean_len,
                                                 /*drafter_synced=*/(off > 0 || (hit_tokens > 0 && no_tap_len == 0)),
                                                 clean_len);
                }
                return stats;
            }
            int chunk = std::min(tap_buf_toks, tap_keep - off);
            bool is_last = (off + chunk == tap_keep);
            bool mid_abort = false;
            int done = target.forward_tokens(
                prompt_ids.data() + tap_base + off, chunk, tap_base + off,
                /*compute_last_logits=*/is_last, /*compute_all_logits=*/false,
                d_prompt_taps, chunk, nullptr, stream, should_abort, &mid_abort, mm_ptr);
            if (done < chunk) {
                hip_check_d(hipStreamSynchronize(stream), "abort tap mid sync");
                stats.aborted = true;
                if (use_cache) {
                    int clean_len = tap_base + off + done;
                    int dirty_end = mid_abort ? std::min(prompt_len, clean_len + chunk) : clean_len;
                    prefix_cache->notify_aborted(prompt_ids, clean_len, dirty_end,
                                                 /*drafter_synced=*/false, 0);
                }
                return stats;
            }
            ingest_context_taps(d_prompt_taps, chunk, chunk, tap_base + off, stream);
        }
        hip_check_d(hipStreamSynchronize(stream), "prompt tap sync");
    } else {
        hip_check_d(hipStreamSynchronize(stream), "prefill sync");
    }

    auto t_prefill1 = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();

    // Track committed KV state & save Tier-1 `prompt_end` snapshot BEFORE reasoning generation!
    std::vector<int32_t> committed_tokens = prompt_ids;
    int dirty_main_end = prompt_len;
    bool drafter_synced = use_speculative && is_loaded();
    int drafter_len = drafter_synced ? prompt_len : 0;

    if (use_cache) {
        prefix_cache->commit_active_state(committed_tokens, dirty_main_end, drafter_synced, drafter_len);
        (void)prefix_cache->save_snapshot(
            target, drafter_synced ? this : nullptr, committed_tokens, drafter_synced,
            SnapshotAnchor::PromptEnd, stream);
    }

    // Sample first token from prefill logits
    std::vector<float> h_logits_1(V);
    int32_t cur_tok = 0;
    if (sp.temperature <= 0.0f) {
        hip_check_d(hipMemcpy(&cur_tok, target.d_argmax_ids(), sizeof(int32_t), hipMemcpyDeviceToHost), "argmax0");
    } else {
        hip_check_d(hipMemcpy(h_logits_1.data(), target.d_logits_f32(), static_cast<size_t>(V) * 4,
                              hipMemcpyDeviceToHost), "logits0");
        cur_tok = sample_from_dist(compute_filtered_target_dist(h_logits_1.data(), V, sp), rng);
    }

    generated_ids.push_back(cur_tok);
    stats.total_tokens = 1;
    if (on_token && !on_token(cur_tok)) {
        if (should_abort && should_abort()) stats.aborted = true;
        return stats;
    }
    if (is_stop(cur_tok) || max_new_tokens == 1) return stats;

    // 2. Decode loop (timed AFTER prefill!)
    auto t0 = std::chrono::steady_clock::now();
    int cur_pos = prompt_len; // position of cur_tok (anchor)

    if (!use_speculative) {
        // Pure Autoregressive Decode (M=1 hipGraph!)
        while (static_cast<int>(generated_ids.size()) < max_new_tokens &&
               cur_pos + 1 < target.kv_pool().max_ctx()) {
            if (should_abort && should_abort()) {
                stats.aborted = true;
                break;
            }
            target.forward_fixed_graph(&cur_tok, 1, cur_pos, false, nullptr, stream);
            int32_t next_tok = 0;
            if (sp.temperature <= 0.0f) {
                hip_check_d(hipMemcpyAsync(&next_tok, target.d_argmax_ids(), sizeof(int32_t),
                                           hipMemcpyDeviceToHost, stream), "ar argmax");
                hip_check_d(hipStreamSynchronize(stream), "ar sync");
            } else {
                hip_check_d(hipMemcpyAsync(h_logits_1.data(), target.d_logits_f32(), static_cast<size_t>(V) * 4,
                                           hipMemcpyDeviceToHost, stream), "ar logits");
                hip_check_d(hipStreamSynchronize(stream), "ar sync");
                next_tok = sample_from_dist(compute_filtered_target_dist(h_logits_1.data(), V, sp), rng);
            }
            committed_tokens.push_back(cur_tok);
            ++cur_pos;
            dirty_main_end = std::max(dirty_main_end, cur_pos);
            drafter_synced = false;

            cur_tok = next_tok;
            generated_ids.push_back(cur_tok);
            stats.total_tokens++;
            stats.total_steps++;
            if (on_token && !on_token(cur_tok)) {
                if (should_abort && should_abort()) stats.aborted = true;
                break;
            }
            if (is_stop(cur_tok)) break;
        }
    } else {
        // DFlash-2 16-Token Speculative Decoding (hipGraph Draft + hipGraph M=16 Verify!)
        std::vector<float> h_logits_16;
        if (sp.temperature > 0.0f) h_logits_16.resize(static_cast<size_t>(16) * V);
        int32_t h_argmax_16[16];
        DraftProposal prop;

        while (static_cast<int>(generated_ids.size()) < max_new_tokens &&
               cur_pos + 16 <= target.kv_pool().max_ctx()) {
            if (should_abort && should_abort()) {
                stats.aborted = true;
                break;
            }

            // a) Draft 15 tokens conditioned on anchor `cur_tok` at `cur_pos`
            draft_step(target, cur_tok, cur_pos, sp, rng, prop, stream);

            // b) Verify [cur_tok, draft_0 .. draft_14] (16 tokens) in 1 WMMA M=16 hipGraphLaunch!
            int32_t verify_ids[16];
            verify_ids[0] = cur_tok;
            for (int i = 0; i < 15; ++i) verify_ids[i + 1] = prop.draft_ids[i];

            target.forward_fixed_graph(verify_ids, 16, cur_pos, /*compute_all_logits=*/true,
                                       target.d_tap_buf(), stream);
            dirty_main_end = std::max(dirty_main_end, cur_pos + 16);

            int n_accept = 0;
            int32_t bonus_tok = 0;

            if (sp.temperature <= 0.0f) {
                hip_check_d(hipMemcpyAsync(h_argmax_16, target.d_argmax_ids(), sizeof(h_argmax_16),
                                           hipMemcpyDeviceToHost, stream), "v argmax");
                hip_check_d(hipStreamSynchronize(stream), "v sync");

                for (int i = 0; i < 15; ++i) {
                    if (h_argmax_16[i] == prop.draft_ids[i]) {
                        ++n_accept;
                    } else {
                        bonus_tok = h_argmax_16[i];
                        break;
                    }
                }
                if (n_accept == 15) bonus_tok = h_argmax_16[15];
            } else {
                hip_check_d(hipMemcpyAsync(h_logits_16.data(), target.d_logits_f32(),
                                           static_cast<size_t>(16) * V * 4, hipMemcpyDeviceToHost, stream), "v logits");
                hip_check_d(hipStreamSynchronize(stream), "v sync");

                bool rejected = false;
                for (int i = 0; i < 15; ++i) {
                    auto p_tgt = compute_filtered_target_dist(h_logits_16.data() + static_cast<size_t>(i) * V, V, sp);
                    int32_t d_tok = prop.draft_ids[i];
                    float pt = p_tgt.prob_of(d_tok);
                    float pd = std::max(prop.chosen_prob[i], 1e-12f);
                    float accept_prob = std::min(1.0f, pt / pd);
                    if (next_uniform_f32(rng) < accept_prob) {
                        ++n_accept;
                    } else {
                        // Exact residual distribution: max(0, p_target(v) - p_draft(v))
                        FilteredDist res;
                        double rsum = 0.0;
                        for (size_t j = 0; j < p_tgt.ids.size(); ++j) {
                            int32_t vid = p_tgt.ids[j];
                            float pd_v = 0.0f;
                            for (int k = 0; k < 16; ++k) {
                                if (prop.cand_ids[i][k] == vid) { pd_v = prop.cand_probs[i][k]; break; }
                            }
                            float diff = p_tgt.probs[j] - pd_v;
                            if (diff > 0.0f) {
                                res.ids.push_back(vid);
                                res.probs.push_back(diff);
                                rsum += diff;
                            }
                        }
                        if (rsum > 1e-12) {
                            for (float& p : res.probs) p = static_cast<float>(p / rsum);
                            bonus_tok = sample_from_dist(res, rng);
                        } else {
                            bonus_tok = sample_from_dist(p_tgt, rng);
                        }
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    auto p_last = compute_filtered_target_dist(h_logits_16.data() + static_cast<size_t>(15) * V, V, sp);
                    bonus_tok = sample_from_dist(p_last, rng);
                }
            }

            // c) Commit accepted tokens + bonus token
            bool stop_hit = false;
            bool aborted_in_cb = false;
            int n_emit_draft = 0;
            for (int i = 0; i < n_accept; ++i) {
                int32_t tok = prop.draft_ids[i];
                if (static_cast<int>(generated_ids.size()) >= max_new_tokens) { stop_hit = true; break; }
                generated_ids.push_back(tok);
                stats.total_tokens++;
                n_emit_draft = i + 1;
                if (on_token && !on_token(tok)) {
                    stop_hit = true;
                    if (should_abort && should_abort()) aborted_in_cb = true;
                    break;
                }
                if (is_stop(tok)) { stop_hit = true; break; }
            }
            if (!stop_hit && static_cast<int>(generated_ids.size()) < max_new_tokens) {
                generated_ids.push_back(bonus_tok);
                stats.total_tokens++;
                if (on_token && !on_token(bonus_tok)) {
                    stop_hit = true;
                    if (should_abort && should_abort()) aborted_in_cb = true;
                }
                if (is_stop(bonus_tok)) stop_hit = true;
            }
            stats.total_accepted_draft += n_accept;
            stats.total_steps++;

            // Sync committed Main KV + Drafter SWA ring for [cur_pos .. cur_pos + n_main_commit)
            const int n_main_commit = 1 + n_emit_draft; // cur_tok + actually emitted accepted draft tokens
            for (int i = 0; i < n_main_commit; ++i) committed_tokens.push_back(verify_ids[i]);
            target.kv_pool().set_seq_len(cur_pos + n_main_commit);

            if (!aborted_in_cb) {
                // Feed committed tap states [0 .. n_main_commit-1] (already on GPU in target.d_tap_buf()!) to drafter!
                ingest_context_taps(target.d_tap_buf(), 16, n_main_commit, cur_pos, stream);
                drafter_len = cur_pos + n_main_commit;
            } else {
                drafter_synced = false;
                stats.aborted = true;
            }

            if (stop_hit || static_cast<int>(generated_ids.size()) >= max_new_tokens) break;

            cur_pos += n_main_commit;
            cur_tok = bonus_tok;
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    // Adjust total_tokens for decode throughput (exclude the 1 prefill token from decode tok/s)
    stats.total_tokens = std::max(0, static_cast<int>(generated_ids.size()) - 1);

    // 3. Commit active state & save Tier-1 `turn_end` snapshot (after generation!)
    if (use_cache) {
        hip_check_d(hipStreamSynchronize(stream), "turn_end sync");
        prefix_cache->commit_active_state(committed_tokens, dirty_main_end, drafter_synced, drafter_len);
        if (!stats.aborted && static_cast<int>(committed_tokens.size()) > prompt_len) {
            (void)prefix_cache->save_snapshot(
                target, drafter_synced ? this : nullptr, committed_tokens, drafter_synced,
                SnapshotAnchor::TurnEnd, stream);
        }
    }
    return stats;
}

} // namespace glimmer
