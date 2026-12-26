#include "vision/glimmer_vision.hpp"
#include "glimmer_model.hpp"
#include "json_min.hpp"
#include "kernels_fitq.cuh"
#include "kernels_glimmer.cuh"
#include "vision/kernels_vision.cuh"

#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace glimmer {

namespace {

inline size_t align256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

inline void hip_check_v(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("GlimmerVisionEncoder HIP error in ") + what + ": " +
                                 hipGetErrorString(err));
    }
}

} // namespace

struct HipBlasLtVisionCtx {
    static constexpr size_t kWorkspaceBytes = 4ULL * 1024ULL * 1024ULL;

    struct PlanKey {
        int M, K, N;
        bool has_bias;
        bool operator==(const PlanKey& o) const {
            return M == o.M && K == o.K && N == o.N && has_bias == o.has_bias;
        }
    };
    struct PlanHash {
        size_t operator()(const PlanKey& k) const {
            return (static_cast<size_t>(k.M) * 1000003u) ^
                   (static_cast<size_t>(k.K) * 1009u) ^
                   (static_cast<size_t>(k.N) * 37u) ^
                   (k.has_bias ? 1u : 0u);
        }
    };
    struct Plan {
        hipblasLtMatmulDesc_t desc = nullptr;
        hipblasLtMatrixLayout_t layA = nullptr;
        hipblasLtMatrixLayout_t layB = nullptr;
        hipblasLtMatrixLayout_t layC = nullptr;
        hipblasLtMatmulAlgo_t algo{};
        size_t required_ws = 0;
        bool valid = false;
    };

    hipblasLtHandle_t handle = nullptr;
    bool owns_handle = false;
    std::unordered_map<PlanKey, Plan, PlanHash> plans;

    HipBlasLtVisionCtx() {
        // Borrow GlimmerModel's existing hipblasLtHandle_t to avoid +164 MiB duplicate context VRAM!
        if (void* shared = fitq_get_hipblaslt_handle()) {
            handle = static_cast<hipblasLtHandle_t>(shared);
            owns_handle = false;
        } else {
            if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS || !handle) {
                throw std::runtime_error("GlimmerVisionEncoder: hipblasLtCreate failed");
            }
            owns_handle = true;
        }
    }

    ~HipBlasLtVisionCtx() {
        for (auto& kv : plans) {
            if (kv.second.layA) (void)hipblasLtMatrixLayoutDestroy(kv.second.layA);
            if (kv.second.layB) (void)hipblasLtMatrixLayoutDestroy(kv.second.layB);
            if (kv.second.layC) (void)hipblasLtMatrixLayoutDestroy(kv.second.layC);
            if (kv.second.desc) (void)hipblasLtMatmulDescDestroy(kv.second.desc);
        }
        plans.clear();
        if (handle && owns_handle) {
            (void)hipblasLtDestroy(handle);
        }
        handle = nullptr;
    }

    Plan* get_plan(int M, int K, int N, bool has_bias, size_t max_ws) {
        PlanKey key{M, K, N, has_bias};
        auto it = plans.find(key);
        if (it != plans.end()) {
            return it->second.valid ? &it->second : nullptr;
        }
        Plan p{};
        hipblasOperation_t opT = HIPBLAS_OP_T;
        hipblasOperation_t opN = HIPBLAS_OP_N;
        hipblasLtEpilogue_t lt_epi = has_bias ? HIPBLASLT_EPILOGUE_BIAS : HIPBLASLT_EPILOGUE_DEFAULT;
        hipblasLtMatmulPreference_t pref = nullptr;

        auto fail = [&]() -> Plan* {
            if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
            if (p.layA) (void)hipblasLtMatrixLayoutDestroy(p.layA);
            if (p.layB) (void)hipblasLtMatrixLayoutDestroy(p.layB);
            if (p.layC) (void)hipblasLtMatrixLayoutDestroy(p.layC);
            if (p.desc) (void)hipblasLtMatmulDescDestroy(p.desc);
            p = {};
            plans.emplace(key, p);
            return nullptr;
        };

        // Column-major view of row-major Y[M, N] = X[M, K] @ W[N, K]^T (+ bias):
        //   Y_col[N, M] = W_col[K, N]^T @ X_col[K, M] (+ bias)
        if (hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &lt_epi, sizeof(lt_epi)) != HIPBLAS_STATUS_SUCCESS) {
            return fail();
        }
        if (has_bias) {
            hipDataType bias_dt = HIP_R_16BF;
            if (hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                                &bias_dt, sizeof(bias_dt)) != HIPBLAS_STATUS_SUCCESS) {
                return fail();
            }
        }
        if (hipblasLtMatrixLayoutCreate(&p.layA, HIP_R_16BF, K, N, K) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&p.layB, HIP_R_16BF, K, M, K) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&p.layC, HIP_R_16BF, N, M, N) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &max_ws, sizeof(max_ws)) != HIPBLAS_STATUS_SUCCESS) {
            return fail();
        }
        hipblasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
            handle, p.desc, p.layA, p.layB, p.layC, p.layC, pref, 1, &heur, &returned);
        (void)hipblasLtMatmulPreferenceDestroy(pref);
        if (st != HIPBLAS_STATUS_SUCCESS || returned <= 0) {
            return fail();
        }
        p.algo = heur.algo;
        p.required_ws = heur.workspaceSize;
        p.valid = true;
        auto [ins, _] = plans.emplace(key, p);
        return &ins->second;
    }

    void gemm_bf16(const uint16_t* d_x, const uint16_t* d_w, uint16_t* d_y,
                   int M, int K, int N, void* ws, size_t ws_bytes, hipStream_t stream) {
        Plan* p = get_plan(M, K, N, /*has_bias=*/false, ws_bytes);
        if (!p || p->required_ws > ws_bytes) {
            throw std::runtime_error("GlimmerVisionEncoder: hipBLASLt no algo for M=" +
                                     std::to_string(M) + " K=" + std::to_string(K) +
                                     " N=" + std::to_string(N));
        }
        const float alpha = 1.0f;
        const float beta = 0.0f;
        hipblasStatus_t st = hipblasLtMatmul(
            handle, p->desc, &alpha,
            d_w, p->layA,
            d_x, p->layB,
            &beta,
            d_y, p->layC,
            d_y, p->layC,
            &p->algo, ws, ws_bytes, stream);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("GlimmerVisionEncoder: hipblasLtMatmul failed");
        }
    }

    // Fused D = BF16(FP32(X @ W^T) + bias) matching PyTorch F.linear(x, w, b) rounding!
    void gemm_bf16_bias(const uint16_t* d_x, const uint16_t* d_w, const uint16_t* d_bias, uint16_t* d_y,
                        int M, int K, int N, void* ws, size_t ws_bytes, hipStream_t stream) {
        Plan* p = get_plan(M, K, N, /*has_bias=*/true, ws_bytes);
        if (p && p->required_ws <= ws_bytes) {
            const void* bp = d_bias;
            if (hipblasLtMatmulDescSetAttribute(p->desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                &bp, sizeof(bp)) == HIPBLAS_STATUS_SUCCESS) {
                const float alpha = 1.0f;
                const float beta = 0.0f;
                if (hipblasLtMatmul(handle, p->desc, &alpha,
                                    d_w, p->layA, d_x, p->layB,
                                    &beta, d_y, p->layC, d_y, p->layC,
                                    &p->algo, ws, ws_bytes, stream) == HIPBLAS_STATUS_SUCCESS) {
                    return;
                }
            }
        }
        // Fallback if no fused bias heuristic exists for this shape
        gemm_bf16(d_x, d_w, d_y, M, K, N, ws, ws_bytes, stream);
        vision_kernels::vision_bias_rope_bf16_hip(d_y, d_bias, nullptr, nullptr, M, 0, 1, N, false, stream);
    }
};

GlimmerVisionEncoder::GlimmerVisionEncoder() = default;

GlimmerVisionEncoder::~GlimmerVisionEncoder() {
    release();
}

void GlimmerVisionEncoder::release() {
    for (int i = 0; i < 2; ++i) {
        if (dma_done_[i]) { (void)hipEventDestroy(dma_done_[i]); dma_done_[i] = nullptr; }
        if (compute_done_[i]) { (void)hipEventDestroy(compute_done_[i]); compute_done_[i] = nullptr; }
        if (h_stage_[i]) {
            if (h_stage_pinned_[i]) (void)hipHostFree(h_stage_[i]);
            else std::free(h_stage_[i]);
            h_stage_[i] = nullptr;
            h_stage_pinned_[i] = false;
        }
    }
    h_stage_cap_ = 0;
    if (dma_stream_) { (void)hipStreamDestroy(dma_stream_); dma_stream_ = nullptr; }
    if (compute_stream_) { (void)hipStreamDestroy(compute_stream_); compute_stream_ = nullptr; }
    blas_ctx_.reset();
    layers_.clear();
    fitq_ = nullptr;
    host_model_ = nullptr;
    ready_ = false;
    clear_cache();
}

void GlimmerVisionEncoder::clear_cache() {
    std::lock_guard<std::mutex> lk(mu_);
    cache_lru_.clear();
    cache_map_.clear();
    cache_bytes_ = 0;
}

VisionMetricsSnapshot GlimmerVisionEncoder::metrics() const {
    std::lock_guard<std::mutex> lk(mu_);
    VisionMetricsSnapshot s;
    s.ready = ready_;
    s.encodes = encodes_;
    s.total_encode_ms = total_encode_ms_;
    s.cache_hits = cache_hits_;
    s.cache_entries = cache_lru_.size();
    s.cache_host_bytes = cache_bytes_;
    return s;
}

void GlimmerVisionEncoder::init(const FitqFile& fitq, const std::string& model_dir, GlimmerModel* host_model) {
    release();

    // Parse config.json
    std::ifstream cfs(model_dir + "/config.json");
    if (!cfs) throw std::runtime_error("GlimmerVisionEncoder: cannot open config.json in " + model_dir);
    std::string ctxt((std::istreambuf_iterator<char>(cfs)), std::istreambuf_iterator<char>());
    JsonValue cj = JsonParser::parse(ctxt);
    const auto& vc = cj.at("vision_config");
    const auto& tc = cj.at("text_config");

    cfg_.hidden_size = static_cast<int>(vc.at("hidden_size").as_int());
    cfg_.intermediate_size = static_cast<int>(vc.at("intermediate_size").as_int());
    cfg_.num_hidden_layers = static_cast<int>(vc.at("num_hidden_layers").as_int());
    cfg_.num_attention_heads = static_cast<int>(vc.at("num_attention_heads").as_int());
    cfg_.head_dim = cfg_.hidden_size / cfg_.num_attention_heads;
    cfg_.patch_size = static_cast<int>(vc.at("patch_size").as_int());
    cfg_.patch_temporal = static_cast<int>(vc.at("patch_temporal").as_int());
    cfg_.merge_size = static_cast<int>(vc.at("merge_size").as_int());
    cfg_.pos_emb_height = static_cast<int>(vc.at("pos_emb_height").as_int());
    cfg_.pos_emb_width = static_cast<int>(vc.at("pos_emb_width").as_int());
    cfg_.layer_norm_eps = static_cast<float>(vc.at("layer_norm_eps").as_double());
    cfg_.rope_theta = static_cast<float>(vc.at("rope_parameters").at("rope_theta").as_double());
    cfg_.out_hidden_size = static_cast<int>(cj.at("out_hidden_size").as_int());
    cfg_.projector_hidden_size = static_cast<int>(cj.at("projector_hidden_size").as_int());
    cfg_.text_hidden_size = static_cast<int>(tc.at("hidden_size").as_int());
    cfg_.text_rms_norm_eps = static_cast<float>(tc.at("rms_norm_eps").as_double());

    cfg_.is_full_attention.clear();
    if (vc.contains("layer_types") && vc.at("layer_types").is_array()) {
        for (const auto& lt : vc.at("layer_types").as_array()) {
            cfg_.is_full_attention.push_back(lt.as_string() == "full_attention");
        }
    } else {
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            cfg_.is_full_attention.push_back(((i + 1) % 4 == 0) || (i == cfg_.num_hidden_layers - 1));
        }
    }

    fitq_ = &fitq;
    host_model_ = host_model;

    auto index_rec = [&](const std::string& name) -> RecordRef {
        if (!fitq.has_record(name)) {
            throw std::runtime_error("GlimmerVisionEncoder: missing vision tensor in FITQ: " + name);
        }
        const auto& r = fitq.record(name);
        RecordRef ref;
        if (r.kind == "int8row") {
            ref.is_int8row = true;
            ref.rows = static_cast<int>(r.shape[0]);
            ref.cols = static_cast<int>(r.shape[1]);
            ref.u8.host_ptr = fitq.part_ptr(r, "u8");
            ref.u8.nbytes = static_cast<size_t>(r.parts.at("u8").nbytes);
            ref.scale.host_ptr = fitq.part_ptr(r, "scale");
            ref.scale.nbytes = static_cast<size_t>(r.parts.at("scale").nbytes);
        } else if (r.kind == "exact") {
            ref.is_int8row = false;
            ref.rows = static_cast<int>(r.shape[0]);
            ref.cols = r.shape.size() >= 2 ? static_cast<int>(r.shape[1]) : 1;
            ref.data.host_ptr = fitq.part_ptr(r, "data");
            ref.data.nbytes = static_cast<size_t>(r.parts.at("data").nbytes);
        } else {
            throw std::runtime_error("GlimmerVisionEncoder: unexpected kind '" + r.kind + "' for " + name);
        }
        return ref;
    };

    auto assign_offsets = [](std::initializer_list<RecordRef*> refs) -> size_t {
        size_t off = 0;
        for (RecordRef* rr : refs) {
            if (rr->is_int8row) {
                rr->u8.offset = off;
                off += align256(rr->u8.nbytes);
                rr->scale.offset = off;
                off += align256(rr->scale.nbytes);
            } else {
                rr->data.offset = off;
                off += align256(rr->data.nbytes);
            }
        }
        return align256(off);
    };

    patch_embed_w_ = index_rec("model.vision_tower.patch_embedder.patch_embedding.weight");
    pos_embed_w_   = index_rec("model.vision_tower.patch_embedder.position_embedding_table.weight");
    ln_pre_w_      = index_rec("model.vision_tower.ln_pre.weight");
    ln_pre_b_      = index_rec("model.vision_tower.ln_pre.bias");
    stage0_bytes_  = assign_offsets({&patch_embed_w_, &pos_embed_w_, &ln_pre_w_, &ln_pre_b_});

    layers_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
    max_layer_bytes_ = 0;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
        auto& lr = layers_[static_cast<size_t>(l)];
        lr.norm1_w = index_rec(p + "norm1.weight");
        lr.norm1_b = index_rec(p + "norm1.bias");
        lr.q_w     = index_rec(p + "attn.q_proj.weight");
        lr.q_b     = index_rec(p + "attn.q_proj.bias");
        lr.k_w     = index_rec(p + "attn.k_proj.weight");
        lr.k_b     = index_rec(p + "attn.k_proj.bias");
        lr.v_w     = index_rec(p + "attn.v_proj.weight");
        lr.v_b     = index_rec(p + "attn.v_proj.bias");
        lr.proj_w  = index_rec(p + "attn.proj.weight");
        lr.proj_b  = index_rec(p + "attn.proj.bias");
        lr.norm2_w = index_rec(p + "norm2.weight");
        lr.norm2_b = index_rec(p + "norm2.bias");
        lr.fc1_w   = index_rec(p + "mlp.fc1.weight");
        lr.fc1_b   = index_rec(p + "mlp.fc1.bias");
        lr.fc2_w   = index_rec(p + "mlp.fc2.weight");
        lr.fc2_b   = index_rec(p + "mlp.fc2.bias");
        lr.packed_bytes = assign_offsets({
            &lr.norm1_w, &lr.norm1_b,
            &lr.q_w, &lr.q_b, &lr.k_w, &lr.k_b, &lr.v_w, &lr.v_b, &lr.proj_w, &lr.proj_b,
            &lr.norm2_w, &lr.norm2_b,
            &lr.fc1_w, &lr.fc1_b, &lr.fc2_w, &lr.fc2_b
        });
        max_layer_bytes_ = std::max(max_layer_bytes_, lr.packed_bytes);
    }

    ln_post_w_     = index_rec("model.vision_tower.ln_post.weight");
    ln_post_b_     = index_rec("model.vision_tower.ln_post.bias");
    adapter_fc1_w_ = index_rec("model.vision_adapter.fc1.weight");
    adapter_fc2_w_ = index_rec("model.vision_adapter.fc2.weight");
    vision_proj_w_ = index_rec("model.vision_projection.weight");

    // Pack post-stage: ln_post + adapter_fc1 (24 MiB), then adapter_fc2 (16 MiB) + vision_proj (26 MiB) fit separately in a 36 MiB slot!
    post_stage_bytes_ = assign_offsets({&ln_post_w_, &ln_post_b_, &adapter_fc1_w_});
    (void)assign_offsets({&adapter_fc2_w_});
    (void)assign_offsets({&vision_proj_w_});

    ready_ = true;
}

void GlimmerVisionEncoder::ensure_runtime() {
    if (!blas_ctx_) {
        blas_ctx_ = std::make_unique<HipBlasLtVisionCtx>();
    }
    if (!compute_stream_) {
        hip_check_v(hipStreamCreateWithFlags(&compute_stream_, hipStreamNonBlocking), "create compute stream");
    }
    if (!dma_stream_) {
        hip_check_v(hipStreamCreateWithFlags(&dma_stream_, hipStreamNonBlocking), "create dma stream");
    }
    for (int i = 0; i < 2; ++i) {
        if (!dma_done_[i]) {
            hip_check_v(hipEventCreateWithFlags(&dma_done_[i], hipEventDisableTiming), "create dma event");
        }
        if (!compute_done_[i]) {
            hip_check_v(hipEventCreateWithFlags(&compute_done_[i], hipEventDisableTiming), "create compute event");
        }
    }
    const size_t need_cap = std::max({stage0_bytes_, max_layer_bytes_, post_stage_bytes_,
                                      align256(adapter_fc2_w_.u8.nbytes) + align256(adapter_fc2_w_.scale.nbytes),
                                      align256(vision_proj_w_.u8.nbytes) + align256(vision_proj_w_.scale.nbytes)});
    if (h_stage_cap_ < need_cap) {
        for (int i = 0; i < 2; ++i) {
            if (h_stage_[i]) {
                if (h_stage_pinned_[i]) (void)hipHostFree(h_stage_[i]);
                else std::free(h_stage_[i]);
                h_stage_[i] = nullptr;
                h_stage_pinned_[i] = false;
            }
            if (hipHostMalloc(&h_stage_[i], need_cap, hipHostMallocDefault) == hipSuccess) {
                h_stage_pinned_[i] = true;
            } else {
                (void)hipGetLastError();
                h_stage_[i] = static_cast<uint8_t*>(std::aligned_alloc(4096, (need_cap + 4095ULL) & ~4095ULL));
                h_stage_pinned_[i] = false;
            }
            if (!h_stage_[i]) {
                throw std::runtime_error("GlimmerVisionEncoder: failed to allocate host staging buffer");
            }
        }
        h_stage_cap_ = need_cap;
    }
}

void GlimmerVisionEncoder::compute_window_index(
    int grid_h, int grid_w, int window_size, int patch_size,
    std::vector<int32_t>& out_window_index,
    std::vector<int32_t>& out_cu_window_seqlens,
    std::vector<int32_t>& out_reverse_indices)
{
    // Exact match to transformers.vision_utils.get_vision_window_index with spatial_merge_size=1
    const int win_p = window_size / patch_size; // 448 / 14 = 32
    const int pad_h = win_p - (grid_h % win_p);
    const int pad_w = win_p - (grid_w % win_p);
    const int num_wh = (grid_h + pad_h) / win_p;
    const int num_ww = (grid_w + pad_w) / win_p;

    const int N = grid_h * grid_w;
    out_window_index.clear();
    out_window_index.reserve(static_cast<size_t>(N));
    out_cu_window_seqlens.clear();
    out_cu_window_seqlens.push_back(0);

    int cum = 0;
    for (int wh = 0; wh < num_wh; ++wh) {
        for (int ww = 0; ww < num_ww; ++ww) {
            int cnt = 0;
            for (int ih = 0; ih < win_p; ++ih) {
                int h = wh * win_p + ih;
                if (h >= grid_h) continue;
                for (int iw = 0; iw < win_p; ++iw) {
                    int w = ww * win_p + iw;
                    if (w >= grid_w) continue;
                    out_window_index.push_back(h * grid_w + w);
                    ++cnt;
                }
            }
            if (cnt > 0) {
                cum += cnt;
                out_cu_window_seqlens.push_back(cum);
            }
        }
    }

    out_reverse_indices.assign(static_cast<size_t>(N), 0);
    for (int i = 0; i < N; ++i) {
        out_reverse_indices[static_cast<size_t>(out_window_index[static_cast<size_t>(i)])] = i;
    }
}

namespace {

template <typename Rec>
void copy_rec_to_stage(const Rec& r, uint8_t* dst) {
    if (r.is_int8row) {
        std::memcpy(dst + r.u8.offset, r.u8.host_ptr, r.u8.nbytes);
        std::memcpy(dst + r.scale.offset, r.scale.host_ptr, r.scale.nbytes);
    } else {
        std::memcpy(dst + r.data.offset, r.data.host_ptr, r.data.nbytes);
    }
}

} // namespace

std::vector<uint16_t> GlimmerVisionEncoder::encode(
    const PreprocessedImage& img,
    VisionEncodeStats* stats,
    std::vector<float>* out_vision_tower_f32)
{
    if (!ready_) {
        throw std::runtime_error("GlimmerVisionEncoder::encode called before init()");
    }
    const auto t0 = std::chrono::steady_clock::now();
    ensure_runtime();

    const int N = img.num_patches();
    const int grid_h = img.grid_h;
    const int grid_w = img.grid_w;
    const int D = cfg_.hidden_size;           // 1536
    const int I = cfg_.intermediate_size;     // 8960
    const int H = cfg_.num_attention_heads;   // 16
    const int HD = cfg_.head_dim;             // 96
    const int P_dim = img.patch_dim;          // 1176
    const int M_tok = N / (cfg_.merge_size * cfg_.merge_size);
    const int D_out_tower = cfg_.out_hidden_size;     // 6144
    const int D_proj_mid = cfg_.projector_hidden_size; // 4096
    const int D_text = cfg_.text_hidden_size;         // 6656

    if (N <= 0 || img.patches_bf16.size() < static_cast<size_t>(N) * P_dim) {
        throw std::invalid_argument("GlimmerVisionEncoder::encode: invalid PreprocessedImage");
    }

    // Fixed working scratch sizes (51.0 MiB total -> aliases GlimmerModel::workspace_arena_ with 0 B new VRAM!)
    constexpr int kPatchChunk = 1024;
    constexpr int kQChunk = 1024;
    constexpr int kMlpChunk = 512;
    constexpr int kOutTile = 2048;

    const size_t w_bf16_b = align256(static_cast<size_t>(I) * D * sizeof(uint16_t));           // 26.25 MiB (fits fc1 [8960,1536], adapter fc1 tile [2048,6144], q+k+v+proj [4*1536,1536]=18MiB!)
    const size_t mlp_h_b = align256(static_cast<size_t>(kMlpChunk) * I * sizeof(uint16_t));    // 8.75 MiB (also fits pixel_shuffle [512,6144]=6MiB & adapter_mid [512,4096]=4MiB!)
    const size_t xn_b = align256(static_cast<size_t>(kQChunk) * D * sizeof(uint16_t));         // 3.00 MiB (also fits patches chunk 1024*1176*2=2.30 MiB & proj_mid [512,4096] slice)
    const size_t q_b = align256(static_cast<size_t>(kQChunk) * D * sizeof(uint16_t));          // 3.00 MiB
    const size_t ao_b = align256(static_cast<size_t>(kQChunk) * D * sizeof(uint16_t));         // 3.00 MiB
    const size_t lt_ws_b = HipBlasLtVisionCtx::kWorkspaceBytes;                                // 4.00 MiB
    const size_t fixed_total = w_bf16_b + mlp_h_b + xn_b + q_b + ao_b + lt_ws_b;               // 48.00 MiB exact!

    bool aliased_scratch = false;
    uint8_t* fixed_base = nullptr;
    GpuArena fallback_fixed_arena;
    if (host_model_) {
        auto [ptr, cap] = host_model_->scratch_arena_view();
        if (ptr && cap >= fixed_total) {
            fixed_base = ptr;
            aliased_scratch = true;
        }
    }
    if (!fixed_base) {
        fallback_fixed_arena.reserve(fixed_total);
        fixed_base = fallback_fixed_arena.base;
    }

    size_t foff = 0;
    auto falloc = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = fixed_base + foff;
        foff += align256(bytes);
        return p;
    };
    auto* d_w_bf16 = reinterpret_cast<uint16_t*>(falloc(w_bf16_b));
    auto* d_mlp_h  = reinterpret_cast<uint16_t*>(falloc(mlp_h_b));
    auto* d_xn     = reinterpret_cast<uint16_t*>(falloc(xn_b));
    auto* d_q      = reinterpret_cast<uint16_t*>(falloc(q_b));
    auto* d_ao     = reinterpret_cast<uint16_t*>(falloc(ao_b));
    void* d_lt_ws  = falloc(lt_ws_b);

    // Check if any layer is full_attention so we know kv buffer size
    const bool use_double_buf = (N <= 8192);
    const size_t slot_stride = align256(std::max({stage0_bytes_, max_layer_bytes_, post_stage_bytes_}));
    const size_t weight_stage_b = (use_double_buf ? 2ULL : 1ULL) * slot_stride;
    const size_t act_x_b = align256(static_cast<size_t>(N) * D * sizeof(uint16_t));
    const size_t kv_buf_b = align256(static_cast<size_t>(N) * D * sizeof(uint16_t));
    const size_t rope_b = align256(static_cast<size_t>(N) * (HD / 2) * sizeof(uint16_t));
    const size_t idx_b = align256(static_cast<size_t>(N) * sizeof(int32_t));
    // Allocate d_x2 separately so gather/reverse_indices never alias! (3.0 MiB at N=1024; 48 MiB at N=16384 -> reuse d_k!)
    const size_t transient_total = weight_stage_b + act_x_b + kv_buf_b * 2 + rope_b * 2 + idx_b * 2 + 4096ULL;

    GpuArena transient_arena;
    transient_arena.reserve(transient_total);
    auto* d_weight_base = static_cast<uint8_t*>(transient_arena.alloc(weight_stage_b, 256));
    uint8_t* d_slot[2] = {d_weight_base, use_double_buf ? (d_weight_base + slot_stride) : d_weight_base};
    auto* d_x       = static_cast<uint16_t*>(transient_arena.alloc(act_x_b, 256));
    auto* d_k       = static_cast<uint16_t*>(transient_arena.alloc(kv_buf_b, 256));
    auto* d_v       = static_cast<uint16_t*>(transient_arena.alloc(kv_buf_b, 256));
    auto* d_cos     = static_cast<uint16_t*>(transient_arena.alloc(rope_b, 256));
    auto* d_sin     = static_cast<uint16_t*>(transient_arena.alloc(rope_b, 256));
    auto* d_win_idx = static_cast<int32_t*>(transient_arena.alloc(idx_b, 256));
    auto* d_rev_idx = static_cast<int32_t*>(transient_arena.alloc(idx_b, 256));

    // Synchronize streams on scope exit before transient_arena releases VRAM,
    // and drop model.vision_* mmap pages to keep steady-state Host RSS < 3.0 GiB!
    struct StreamGuard {
        hipStream_t s1, s2;
        const FitqFile* fitq;
        ~StreamGuard() {
            if (s1) (void)hipStreamSynchronize(s1);
            if (s2) (void)hipStreamSynchronize(s2);
            if (fitq) fitq->advise_dontneed_vision();
        }
    } sg{compute_stream_, dma_stream_, fitq_};

    // Precompute window_index, cu_window_seqlens, reverse_indices on host
    std::vector<int32_t> h_win_idx, h_cu_win, h_rev_idx;
    compute_window_index(grid_h, grid_w, cfg_.pos_emb_height * cfg_.patch_size, cfg_.patch_size,
                         h_win_idx, h_cu_win, h_rev_idx);

    auto pack_stage0 = [&](uint8_t* dst) {
        copy_rec_to_stage(patch_embed_w_, dst);
        copy_rec_to_stage(pos_embed_w_, dst);
        copy_rec_to_stage(ln_pre_w_, dst);
        copy_rec_to_stage(ln_pre_b_, dst);
    };
    auto pack_layer = [&](int l, uint8_t* dst) {
        const auto& lr = layers_[static_cast<size_t>(l)];
        copy_rec_to_stage(lr.norm1_w, dst); copy_rec_to_stage(lr.norm1_b, dst);
        copy_rec_to_stage(lr.q_w, dst);     copy_rec_to_stage(lr.q_b, dst);
        copy_rec_to_stage(lr.k_w, dst);     copy_rec_to_stage(lr.k_b, dst);
        copy_rec_to_stage(lr.v_w, dst);     copy_rec_to_stage(lr.v_b, dst);
        copy_rec_to_stage(lr.proj_w, dst);  copy_rec_to_stage(lr.proj_b, dst);
        copy_rec_to_stage(lr.norm2_w, dst); copy_rec_to_stage(lr.norm2_b, dst);
        copy_rec_to_stage(lr.fc1_w, dst);   copy_rec_to_stage(lr.fc1_b, dst);
        copy_rec_to_stage(lr.fc2_w, dst);   copy_rec_to_stage(lr.fc2_b, dst);
    };
    auto pack_post = [&](uint8_t* dst) {
        copy_rec_to_stage(ln_post_w_, dst);
        copy_rec_to_stage(ln_post_b_, dst);
        copy_rec_to_stage(adapter_fc1_w_, dst);
    };

    auto exact_ptr = [](const uint8_t* slot, const RecordRef& r) -> const uint16_t* {
        return reinterpret_cast<const uint16_t*>(slot + r.data.offset);
    };
    auto dequant_to = [&](const uint8_t* slot, const RecordRef& r, uint16_t* dst) {
        vision_kernels::dequant_int8row_to_bf16_hip(
            slot + r.u8.offset,
            reinterpret_cast<const uint16_t*>(slot + r.scale.offset),
            dst, r.rows, r.cols, compute_stream_);
    };

    auto sample_gpu_used_gib = []() -> double {
        size_t fb = 0, tb = 0;
        if (hipMemGetInfo(&fb, &tb) != hipSuccess) return 0.0;
        return static_cast<double>(tb - fb) / 1073741824.0;
    };
    double peak_gpu_used_gib = sample_gpu_used_gib();

    auto t_comp0 = std::chrono::steady_clock::now();

    // --- Stage 0: patch_embedder + ln_pre + window_index + Axial 2D RoPE ---
    hip_check_v(hipMemcpyAsync(d_win_idx, h_win_idx.data(), h_win_idx.size() * 4,
                               hipMemcpyHostToDevice, compute_stream_), "win_idx H2D");
    hip_check_v(hipMemcpyAsync(d_rev_idx, h_rev_idx.data(), h_rev_idx.size() * 4,
                               hipMemcpyHostToDevice, compute_stream_), "rev_idx H2D");

    pack_stage0(h_stage_[0]);
    hip_check_v(hipMemcpyAsync(d_slot[0], h_stage_[0], stage0_bytes_, hipMemcpyHostToDevice, dma_stream_), "stage0 H2D");
    hip_check_v(hipEventRecord(dma_done_[0], dma_stream_), "stage0 ev");

    // Prefetch layer 0 immediately into slot 1 when double-buffered!
    if (use_double_buf && cfg_.num_hidden_layers > 0) {
        pack_layer(0, h_stage_[1]);
        hip_check_v(hipMemcpyAsync(d_slot[1], h_stage_[1], layers_[0].packed_bytes,
                                   hipMemcpyHostToDevice, dma_stream_), "layer0 prefetch");
        hip_check_v(hipEventRecord(dma_done_[1], dma_stream_), "layer0 ev");
    }

    hip_check_v(hipStreamWaitEvent(compute_stream_, dma_done_[0], 0), "wait stage0");
    // patch_embedding [1536, 1176] -> BF16
    dequant_to(d_slot[0], patch_embed_w_, d_w_bf16);
    for (int off = 0; off < N; off += kPatchChunk) {
        const int m = std::min(kPatchChunk, N - off);
        hip_check_v(hipMemcpyAsync(d_xn, img.patches_bf16.data() + static_cast<size_t>(off) * P_dim,
                                   static_cast<size_t>(m) * P_dim * sizeof(uint16_t),
                                   hipMemcpyHostToDevice, compute_stream_), "patches H2D");
        blas_ctx_->gemm_bf16(d_xn, d_w_bf16, d_x + static_cast<size_t>(off) * D,
                             m, P_dim, D, d_lt_ws, lt_ws_b, compute_stream_);
    }

    // position_embedding_table [1024, 1536] -> BF16 + bilinear zeros interpolation (grid_thw[:, [0,2,1]])
    dequant_to(d_slot[0], pos_embed_w_, d_w_bf16);
    vision_kernels::vision_add_pos_embed_bilinear_zeros_bf16_hip(
        d_x, d_w_bf16, N, grid_h, grid_w, cfg_.pos_emb_height, D, compute_stream_);

    // ln_pre -> write into d_k temporarily, then gather by window_index back into d_x!
    vision_kernels::vision_layernorm_bf16_hip(
        d_x, exact_ptr(d_slot[0], ln_pre_w_), exact_ptr(d_slot[0], ln_pre_b_),
        d_k, N, D, cfg_.layer_norm_eps, compute_stream_);
    vision_kernels::vision_gather_rows_bf16_hip(d_k, d_win_idx, d_x, N, D, compute_stream_);

    // Precompute 1-indexed flipped Axial 2D RoPE cos/sin
    vision_kernels::vision_compute_axial_rope_bf16_hip(
        d_win_idx, grid_h, grid_w, N, HD, cfg_.rope_theta, d_cos, d_sin, compute_stream_);
    hip_check_v(hipEventRecord(compute_done_[0], compute_stream_), "stage0 done");

    // --- 50 ViT Encoder Layers (Ping-Pong Double-Buffered!) ---
    const size_t mat_d_d_elems = static_cast<size_t>(D) * D; // 1536*1536 = 4.5 MiB BF16 (4 of them = 18 MiB <= 26.25 MiB!)
    uint16_t* d_wq = d_w_bf16;
    uint16_t* d_wk = d_wq + mat_d_d_elems;
    uint16_t* d_wv = d_wk + mat_d_d_elems;
    uint16_t* d_wp = d_wv + mat_d_d_elems;

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const int cur_slot = use_double_buf ? ((l + 1) & 1) : 0;
        const int next_slot = use_double_buf ? (cur_slot ^ 1) : 0;

        if (use_double_buf) {
            if (l + 1 < cfg_.num_hidden_layers) {
                // Ensure previous DMA reading h_stage_[next_slot] has finished on CPU before repacking it!
                hip_check_v(hipEventSynchronize(dma_done_[next_slot]), "cpu wait dma_done");
                hip_check_v(hipStreamWaitEvent(dma_stream_, compute_done_[next_slot], 0), "dma wait comp");
                pack_layer(l + 1, h_stage_[next_slot]);
                hip_check_v(hipMemcpyAsync(d_slot[next_slot], h_stage_[next_slot],
                                           layers_[static_cast<size_t>(l + 1)].packed_bytes,
                                           hipMemcpyHostToDevice, dma_stream_), "layer prefetch");
                hip_check_v(hipEventRecord(dma_done_[next_slot], dma_stream_), "layer dma ev");
            }
            hip_check_v(hipStreamWaitEvent(compute_stream_, dma_done_[cur_slot], 0), "comp wait layer");
        } else {
            hip_check_v(hipStreamSynchronize(compute_stream_), "single-buf sync");
            pack_layer(l, h_stage_[0]);
            hip_check_v(hipMemcpyAsync(d_slot[0], h_stage_[0],
                                       layers_[static_cast<size_t>(l)].packed_bytes,
                                       hipMemcpyHostToDevice, compute_stream_), "layer single H2D");
        }

        const auto& lr = layers_[static_cast<size_t>(l)];
        const uint8_t* sbase = d_slot[cur_slot];
        const bool is_full = cfg_.is_full_attention[static_cast<size_t>(l)];

        // Dequant Q, K, V, Proj weights once per layer (18 MiB <= 26.25 MiB!)
        dequant_to(sbase, lr.q_w, d_wq);
        dequant_to(sbase, lr.k_w, d_wk);
        dequant_to(sbase, lr.v_w, d_wv);
        dequant_to(sbase, lr.proj_w, d_wp);

        if (!is_full) {
            // Window attention: each window <= 1024 patches (window_size = 32*14 = 448)
            for (size_t wi = 0; wi + 1 < h_cu_win.size(); ++wi) {
                const int w0 = h_cu_win[wi];
                const int wlen = h_cu_win[wi + 1] - w0;
                uint16_t* xw = d_x + static_cast<size_t>(w0) * D;
                for (int off = 0; off < wlen; off += kQChunk) {
                    const int m = std::min(kQChunk, wlen - off);
                    vision_kernels::vision_layernorm_bf16_hip(
                        xw + static_cast<size_t>(off) * D,
                        exact_ptr(sbase, lr.norm1_w), exact_ptr(sbase, lr.norm1_b),
                        d_xn, m, D, cfg_.layer_norm_eps, compute_stream_);
                    blas_ctx_->gemm_bf16_bias(d_xn, d_wk, exact_ptr(sbase, lr.k_b),
                                              d_k + static_cast<size_t>(off) * D, m, D, D, d_lt_ws, lt_ws_b, compute_stream_);
                    blas_ctx_->gemm_bf16_bias(d_xn, d_wv, exact_ptr(sbase, lr.v_b),
                                              d_v + static_cast<size_t>(off) * D, m, D, D, d_lt_ws, lt_ws_b, compute_stream_);
                    vision_kernels::vision_bias_rope_bf16_hip(
                        d_k + static_cast<size_t>(off) * D, nullptr,
                        d_cos, d_sin, m, w0 + off, H, HD, /*apply_rope=*/true, compute_stream_);
                }
                for (int off = 0; off < wlen; off += kQChunk) {
                    const int m = std::min(kQChunk, wlen - off);
                    vision_kernels::vision_layernorm_bf16_hip(
                        xw + static_cast<size_t>(off) * D,
                        exact_ptr(sbase, lr.norm1_w), exact_ptr(sbase, lr.norm1_b),
                        d_xn, m, D, cfg_.layer_norm_eps, compute_stream_);
                    blas_ctx_->gemm_bf16_bias(d_xn, d_wq, exact_ptr(sbase, lr.q_b),
                                              d_q, m, D, D, d_lt_ws, lt_ws_b, compute_stream_);
                    vision_kernels::vision_bias_rope_bf16_hip(
                        d_q, nullptr,
                        d_cos, d_sin, m, w0 + off, H, HD, /*apply_rope=*/true, compute_stream_);
                    vision_kernels::vision_flash_attn_bidir_bf16_hip(
                        d_q, d_k, d_v, d_ao, m, wlen, H, HD, compute_stream_);
                    blas_ctx_->gemm_bf16_bias(d_ao, d_wp, exact_ptr(sbase, lr.proj_b),
                                              d_xn, m, D, D, d_lt_ws, lt_ws_b, compute_stream_);
                    vision_kernels::vision_bias_residual_bf16_hip(
                        xw + static_cast<size_t>(off) * D, d_xn, nullptr,
                        m, D, compute_stream_);
                }
            }
        } else {
            // Full attention across all N patches (chunked by kQChunk=1024)
            for (int off = 0; off < N; off += kQChunk) {
                const int m = std::min(kQChunk, N - off);
                vision_kernels::vision_layernorm_bf16_hip(
                    d_x + static_cast<size_t>(off) * D,
                    exact_ptr(sbase, lr.norm1_w), exact_ptr(sbase, lr.norm1_b),
                    d_xn, m, D, cfg_.layer_norm_eps, compute_stream_);
                blas_ctx_->gemm_bf16_bias(d_xn, d_wk, exact_ptr(sbase, lr.k_b),
                                          d_k + static_cast<size_t>(off) * D, m, D, D, d_lt_ws, lt_ws_b, compute_stream_);
                blas_ctx_->gemm_bf16_bias(d_xn, d_wv, exact_ptr(sbase, lr.v_b),
                                          d_v + static_cast<size_t>(off) * D, m, D, D, d_lt_ws, lt_ws_b, compute_stream_);
                vision_kernels::vision_bias_rope_bf16_hip(
                    d_k + static_cast<size_t>(off) * D, nullptr,
                    d_cos, d_sin, m, off, H, HD, /*apply_rope=*/true, compute_stream_);
            }
            for (int off = 0; off < N; off += kQChunk) {
                const int m = std::min(kQChunk, N - off);
                vision_kernels::vision_layernorm_bf16_hip(
                    d_x + static_cast<size_t>(off) * D,
                    exact_ptr(sbase, lr.norm1_w), exact_ptr(sbase, lr.norm1_b),
                    d_xn, m, D, cfg_.layer_norm_eps, compute_stream_);
                blas_ctx_->gemm_bf16_bias(d_xn, d_wq, exact_ptr(sbase, lr.q_b),
                                          d_q, m, D, D, d_lt_ws, lt_ws_b, compute_stream_);
                vision_kernels::vision_bias_rope_bf16_hip(
                    d_q, nullptr,
                    d_cos, d_sin, m, off, H, HD, /*apply_rope=*/true, compute_stream_);
                vision_kernels::vision_flash_attn_bidir_bf16_hip(
                    d_q, d_k, d_v, d_ao, m, N, H, HD, compute_stream_);
                blas_ctx_->gemm_bf16_bias(d_ao, d_wp, exact_ptr(sbase, lr.proj_b),
                                          d_xn, m, D, D, d_lt_ws, lt_ws_b, compute_stream_);
                vision_kernels::vision_bias_residual_bf16_hip(
                    d_x + static_cast<size_t>(off) * D, d_xn, nullptr,
                    m, D, compute_stream_);
            }
        }

        // MLP sub-block (chunked by kMlpChunk=512 -> d_mlp_h is always 8.75 MiB!)
        for (int off = 0; off < N; off += kMlpChunk) {
            const int m = std::min(kMlpChunk, N - off);
            vision_kernels::vision_layernorm_bf16_hip(
                d_x + static_cast<size_t>(off) * D,
                exact_ptr(sbase, lr.norm2_w), exact_ptr(sbase, lr.norm2_b),
                d_xn, m, D, cfg_.layer_norm_eps, compute_stream_);
            dequant_to(sbase, lr.fc1_w, d_w_bf16);
            blas_ctx_->gemm_bf16_bias(d_xn, d_w_bf16, exact_ptr(sbase, lr.fc1_b),
                                      d_mlp_h, m, D, I, d_lt_ws, lt_ws_b, compute_stream_);
            vision_kernels::vision_bias_gelu_exact_bf16_hip(
                d_mlp_h, nullptr, m, I, compute_stream_);
            dequant_to(sbase, lr.fc2_w, d_w_bf16);
            blas_ctx_->gemm_bf16_bias(d_mlp_h, d_w_bf16, exact_ptr(sbase, lr.fc2_b),
                                      d_xn, m, I, D, d_lt_ws, lt_ws_b, compute_stream_);
            vision_kernels::vision_bias_residual_bf16_hip(
                d_x + static_cast<size_t>(off) * D, d_xn, nullptr,
                m, D, compute_stream_);
        }
        if (l == 0) {
            peak_gpu_used_gib = std::max(peak_gpu_used_gib, sample_gpu_used_gib());
        }

        if (use_double_buf) {
            hip_check_v(hipEventRecord(compute_done_[cur_slot], compute_stream_), "layer comp done");
        }
    }

    // --- Stage Final: reverse_indices -> ln_post -> pixel_shuffle -> adapter (double GELU!) -> projection -> perception_emb_norm ---
    if (use_double_buf) {
        hip_check_v(hipStreamSynchronize(dma_stream_), "post cpu wait dma");
        hip_check_v(hipStreamWaitEvent(dma_stream_, compute_done_[0], 0), "post wait c0");
        hip_check_v(hipStreamWaitEvent(dma_stream_, compute_done_[1], 0), "post wait c1");
        pack_post(h_stage_[0]);
        hip_check_v(hipMemcpyAsync(d_slot[0], h_stage_[0], post_stage_bytes_,
                                   hipMemcpyHostToDevice, dma_stream_), "post H2D");
        hip_check_v(hipEventRecord(dma_done_[0], dma_stream_), "post ev");
        hip_check_v(hipStreamWaitEvent(compute_stream_, dma_done_[0], 0), "comp wait post");
    } else {
        hip_check_v(hipStreamSynchronize(compute_stream_), "post single sync");
        pack_post(h_stage_[0]);
        hip_check_v(hipMemcpyAsync(d_slot[0], h_stage_[0], post_stage_bytes_,
                                   hipMemcpyHostToDevice, compute_stream_), "post single H2D");
    }

    // Un-permute window_index -> d_k, then ln_post -> d_x
    vision_kernels::vision_gather_rows_bf16_hip(d_x, d_rev_idx, d_k, N, D, compute_stream_);
    vision_kernels::vision_layernorm_bf16_hip(
        d_k, exact_ptr(d_slot[0], ln_post_w_), exact_ptr(d_slot[0], ln_post_b_),
        d_x, N, D, cfg_.layer_norm_eps, compute_stream_);

    // Helper: stream adapter_fc2 and vision_proj sequentially into d_slot[0] (or d_slot[1])
    // Note: keep post_stage alive in d_slot[0] while running tiled fc1, then overwrite with fc2 and proj!
    auto* d_tower_buf = d_mlp_h; // [<=512, 6144] = 6.0 MiB <= 8.75 MiB
    constexpr int kPostChunk = 256;
    std::vector<uint16_t> h_out_bf16(static_cast<size_t>(M_tok) * D_text);
    if (out_vision_tower_f32) {
        out_vision_tower_f32->resize(static_cast<size_t>(M_tok) * D_out_tower);
    }

    // Store post-ln_post pixel_shuffle outputs into host? Better: compute pixel_shuffle per kPostChunk directly from d_x (which is untouched!).
    // Store adapter_fc1 output [M_tok, 4096] on host (small: 64*4096*2 = 512 KiB!) so each weight matrix streams ONCE!
    std::vector<uint16_t> h_fc1_out(static_cast<size_t>(M_tok) * D_proj_mid);
    auto run_tiled_linear_bf16 = [&](const uint8_t* slot, const RecordRef& wrec,
                                     const uint16_t* d_in, uint16_t* d_out, int M, int K, int N_out,
                                     bool apply_gelu) {
        for (int n0 = 0; n0 < N_out; n0 += kOutTile) {
            const int nc = std::min(kOutTile, N_out - n0);
            vision_kernels::dequant_int8row_to_bf16_hip(
                slot + wrec.u8.offset + static_cast<size_t>(n0) * K,
                reinterpret_cast<const uint16_t*>(slot + wrec.scale.offset) + n0,
                d_w_bf16, nc, K, compute_stream_);
            // Write tiled output into d_xn ([<=256, 2048] = 1 MiB <= 3 MiB), then copy columns to d_out
            blas_ctx_->gemm_bf16(d_in, d_w_bf16, d_xn, M, K, nc, d_lt_ws, lt_ws_b, compute_stream_);
            if (apply_gelu) {
                vision_kernels::vision_bias_gelu_exact_bf16_hip(d_xn, nullptr, M, nc, compute_stream_);
            }
            hip_check_v(hipMemcpy2DAsync(
                d_out + n0, static_cast<size_t>(N_out) * 2,
                d_xn, static_cast<size_t>(nc) * 2,
                static_cast<size_t>(nc) * 2, static_cast<size_t>(M),
                hipMemcpyDeviceToDevice, compute_stream_), "tile copy2d");
        }
    };

    // 1. pixel_shuffle + vision_adapter.fc1 + GELU
    std::vector<uint16_t> h_tower_tmp;
    if (out_vision_tower_f32) h_tower_tmp.resize(static_cast<size_t>(kPostChunk) * D_out_tower);
    for (int m0 = 0; m0 < M_tok; m0 += kPostChunk) {
        const int mc = std::min(kPostChunk, M_tok - m0);
        vision_kernels::vision_pixel_shuffle_bf16_hip(
            d_x, d_tower_buf, grid_h, grid_w, D, m0, mc, compute_stream_);
        if (out_vision_tower_f32) {
            hip_check_v(hipMemcpyAsync(h_tower_tmp.data(), d_tower_buf,
                                       static_cast<size_t>(mc) * D_out_tower * 2,
                                       hipMemcpyDeviceToHost, compute_stream_), "tower D2H");
            hip_check_v(hipStreamSynchronize(compute_stream_), "tower sync");
            for (size_t i = 0; i < static_cast<size_t>(mc) * D_out_tower; ++i) {
                (*out_vision_tower_f32)[static_cast<size_t>(m0) * D_out_tower + i] = bf16_bits_to_f32(h_tower_tmp[i]);
            }
        }
        run_tiled_linear_bf16(d_slot[0], adapter_fc1_w_, d_tower_buf, d_q,
                              mc, D_out_tower, D_proj_mid, /*apply_gelu=*/true);
        hip_check_v(hipMemcpyAsync(h_fc1_out.data() + static_cast<size_t>(m0) * D_proj_mid,
                                   d_q, static_cast<size_t>(mc) * D_proj_mid * 2,
                                   hipMemcpyDeviceToHost, compute_stream_), "fc1 D2H");
        hip_check_v(hipStreamSynchronize(compute_stream_), "fc1 sync");
    }

    // 2. vision_adapter.fc2 + GELU (NOTE: GELU after BOTH fc1 and fc2!)
    copy_rec_to_stage(adapter_fc2_w_, h_stage_[0]);
    const size_t fc2_bytes = align256(adapter_fc2_w_.u8.nbytes) + align256(adapter_fc2_w_.scale.nbytes);
    hip_check_v(hipMemcpyAsync(d_slot[0], h_stage_[0], fc2_bytes,
                               hipMemcpyHostToDevice, compute_stream_), "fc2 H2D");
    std::vector<uint16_t> h_fc2_out(static_cast<size_t>(M_tok) * D_proj_mid);
    for (int m0 = 0; m0 < M_tok; m0 += kPostChunk) {
        const int mc = std::min(kPostChunk, M_tok - m0);
        hip_check_v(hipMemcpyAsync(d_tower_buf,
                                   h_fc1_out.data() + static_cast<size_t>(m0) * D_proj_mid,
                                   static_cast<size_t>(mc) * D_proj_mid * 2,
                                   hipMemcpyHostToDevice, compute_stream_), "fc2 in H2D");
        run_tiled_linear_bf16(d_slot[0], adapter_fc2_w_, d_tower_buf, d_q,
                              mc, D_proj_mid, D_proj_mid, /*apply_gelu=*/true);
        hip_check_v(hipMemcpyAsync(h_fc2_out.data() + static_cast<size_t>(m0) * D_proj_mid,
                                   d_q, static_cast<size_t>(mc) * D_proj_mid * 2,
                                   hipMemcpyDeviceToHost, compute_stream_), "fc2 D2H");
        hip_check_v(hipStreamSynchronize(compute_stream_), "fc2 sync");
    }

    // 3. vision_projection (4096 -> 6656) + perception_emb_norm (weightless pow RMSNorm, eps=1e-5)
    copy_rec_to_stage(vision_proj_w_, h_stage_[0]);
    const size_t proj_bytes = align256(vision_proj_w_.u8.nbytes) + align256(vision_proj_w_.scale.nbytes);
    hip_check_v(hipMemcpyAsync(d_slot[0], h_stage_[0], proj_bytes,
                               hipMemcpyHostToDevice, compute_stream_), "proj H2D");
    for (int m0 = 0; m0 < M_tok; m0 += kPostChunk) {
        const int mc = std::min(kPostChunk, M_tok - m0);
        hip_check_v(hipMemcpyAsync(d_q,
                                   h_fc2_out.data() + static_cast<size_t>(m0) * D_proj_mid,
                                   static_cast<size_t>(mc) * D_proj_mid * 2,
                                   hipMemcpyHostToDevice, compute_stream_), "proj in H2D");
        run_tiled_linear_bf16(d_slot[0], vision_proj_w_, d_q, d_tower_buf,
                              mc, D_proj_mid, D_text, /*apply_gelu=*/false);
        rmsnorm_weightless_pow_bf16_hip(d_tower_buf, d_tower_buf, mc, D_text,
                                        cfg_.text_rms_norm_eps, compute_stream_);
        hip_check_v(hipMemcpyAsync(h_out_bf16.data() + static_cast<size_t>(m0) * D_text,
                                   d_tower_buf, static_cast<size_t>(mc) * D_text * 2,
                                   hipMemcpyDeviceToHost, compute_stream_), "proj D2H");
        hip_check_v(hipStreamSynchronize(compute_stream_), "proj sync");
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double comp_ms = std::chrono::duration<double, std::milli>(t1 - t_comp0).count();
    {
        std::lock_guard<std::mutex> lk(mu_);
        ++encodes_;
        total_encode_ms_ += total_ms;
    }
    if (stats) {
        stats->total_ms = total_ms;
        stats->compute_ms = comp_ms;
        stats->num_patches = N;
        stats->num_image_tokens = M_tok;
        stats->peak_transient_vram_bytes = transient_arena.capacity + (aliased_scratch ? 0ULL : fallback_fixed_arena.capacity);
        stats->peak_gpu_used_gib = peak_gpu_used_gib;
        stats->aliased_model_scratch = aliased_scratch;
        stats->used_double_buffer = use_double_buf;
        stats->cache_hit = false;
    }
    return h_out_bf16;
}

std::shared_ptr<const std::vector<uint16_t>> GlimmerVisionEncoder::lookup_cache_locked(const std::string& key) {
    auto it = cache_map_.find(key);
    if (it == cache_map_.end()) return nullptr;
    cache_lru_.splice(cache_lru_.begin(), cache_lru_, it->second);
    return it->second->embeds;
}

void GlimmerVisionEncoder::insert_cache_locked(
    const std::string& key, std::shared_ptr<const std::vector<uint16_t>> embeds)
{
    if (!embeds) return;
    const size_t nbytes = embeds->size() * sizeof(uint16_t);
    if (nbytes > kMaxCacheBytes) return;

    auto it = cache_map_.find(key);
    if (it != cache_map_.end()) {
        cache_bytes_ -= it->second->nbytes;
        it->second->embeds = std::move(embeds);
        it->second->nbytes = nbytes;
        cache_bytes_ += nbytes;
        cache_lru_.splice(cache_lru_.begin(), cache_lru_, it->second);
    } else {
        cache_lru_.push_front(CacheEntry{key, std::move(embeds), nbytes});
        cache_map_.emplace(key, cache_lru_.begin());
        cache_bytes_ += nbytes;
    }
    // Protect active-request images (use_count > 1, e.g. pinned in an in-flight request) from intra-request eviction.
    while (cache_lru_.size() > kMaxCacheEntries || cache_bytes_ > kMaxCacheBytes) {
        auto victim = cache_lru_.end();
        for (auto rit = cache_lru_.rbegin(); rit != cache_lru_.rend(); ++rit) {
            if (rit->embeds.use_count() <= 1) {
                victim = std::prev(rit.base());
                break;
            }
        }
        if (victim == cache_lru_.end()) {
            break;
        }
        cache_bytes_ -= victim->nbytes;
        cache_map_.erase(victim->key);
        cache_lru_.erase(victim);
    }
}

std::shared_ptr<const std::vector<uint16_t>> GlimmerVisionEncoder::lookup_cached(
    const std::string& cache_key_hex)
{
    if (cache_key_hex.empty()) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    auto hit = lookup_cache_locked(cache_key_hex);
    if (hit) {
        ++cache_hits_;
    }
    return hit;
}

std::shared_ptr<const std::vector<uint16_t>> GlimmerVisionEncoder::encode_or_cached(
    const PreprocessedImage& img,
    VisionEncodeStats* stats)
{
    if (!img.cache_key_hex.empty()) {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto hit = lookup_cache_locked(img.cache_key_hex)) {
            ++cache_hits_;
            if (stats) {
                *stats = {};
                stats->num_patches = img.num_patches();
                stats->num_image_tokens = img.num_image_tokens(cfg_.merge_size);
                stats->cache_hit = true;
            }
            return hit;
        }
    }
    auto vec = std::make_shared<std::vector<uint16_t>>(encode(img, stats, nullptr));
    if (!img.cache_key_hex.empty()) {
        std::lock_guard<std::mutex> lk(mu_);
        insert_cache_locked(img.cache_key_hex, vec);
    }
    return vec;
}

std::shared_ptr<const std::vector<uint16_t>> GlimmerVisionEncoder::encode_or_cached(
    const DecodedImage& dec,
    const GlimmerImagePreprocessConfig& pre_cfg,
    const std::string& cache_key_hex,
    VisionEncodeStats* stats)
{
    if (!cache_key_hex.empty()) {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto hit = lookup_cache_locked(cache_key_hex)) {
            ++cache_hits_;
            if (stats) {
                *stats = {};
                stats->num_image_tokens = static_cast<int>(hit->size() / cfg_.text_hidden_size);
                stats->cache_hit = true;
            }
            return hit;
        }
    }
    PreprocessedImage pre = preprocess_image_for_glimmer(dec, pre_cfg, /*keep_fp32=*/false);
    auto vec = std::make_shared<std::vector<uint16_t>>(encode(pre, stats, nullptr));
    const std::string& key = cache_key_hex.empty() ? pre.cache_key_hex : cache_key_hex;
    if (!key.empty()) {
        std::lock_guard<std::mutex> lk(mu_);
        insert_cache_locked(key, vec);
    }
    return vec;
}

} // namespace glimmer
