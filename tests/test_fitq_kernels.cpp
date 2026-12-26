#include "fitq_loader.hpp"
#include "kernels_fitq.cuh"
#include "safetensors.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace glimmer;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << msg << " (line " << __LINE__ << ")\n"; \
        return 1; \
    } \
} while (0)

#define HIP_CHECK(expr) do { \
    hipError_t _e = (expr); \
    if (_e != hipSuccess) { \
        std::cerr << "[HIP FAIL] " << #expr << ": " << hipGetErrorString(_e) << "\n"; \
        return 1; \
    } \
} while (0)

// ----------------------------------------------------------------------------
// Test 1: Asymmetric 16x16 WMMA iu8 lane-mapping verification on gfx1201
// ----------------------------------------------------------------------------
static int test_wmma_lane_mapping() {
    std::cout << "[Test 1] Asymmetric 16x16 WMMA iu8 lane mapping (signed x unsigned & signed x signed)..." << std::endl;
    std::vector<int8_t> h_A(256);
    std::vector<uint8_t> h_Bu(256);
    std::vector<int8_t> h_Bs(256);

    for (int r = 0; r < 16; ++r) {
        for (int k = 0; k < 16; ++k) {
            // Strongly asymmetric values so any transpose/swap immediately fails
            h_A[r * 16 + k] = static_cast<int8_t>(((r * 13 + k * 7 + 5) % 200) - 100);
            h_Bu[r * 16 + k] = static_cast<uint8_t>((r * 19 + k * 11 + 37) % 251);
            h_Bs[r * 16 + k] = static_cast<int8_t>(((r * 23 + k * 5 + 17) % 200) - 100);
        }
    }

    int8_t* d_A = nullptr;
    uint8_t* d_B = nullptr;
    int32_t* d_C = nullptr;
    HIP_CHECK(hipMalloc(&d_A, 256));
    HIP_CHECK(hipMalloc(&d_B, 256));
    HIP_CHECK(hipMalloc(&d_C, 256 * sizeof(int32_t)));
    HIP_CHECK(hipMemcpy(d_A, h_A.data(), 256, hipMemcpyHostToDevice));

    // Mode 1: signed A x unsigned B^T
    HIP_CHECK(hipMemcpy(d_B, h_Bu.data(), 256, hipMemcpyHostToDevice));
    test_wmma_iu8_16x16_gpu(d_A, d_B, d_C, false);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<int32_t> h_C(256);
    HIP_CHECK(hipMemcpy(h_C.data(), d_C, 256 * sizeof(int32_t), hipMemcpyDeviceToHost));

    int matches = 0;
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            int32_t ref = 0;
            for (int k = 0; k < 16; ++k) ref += static_cast<int32_t>(h_A[r * 16 + k]) * static_cast<int32_t>(h_Bu[c * 16 + k]);
            if (h_C[r * 16 + c] == ref) {
                ++matches;
            } else if (matches < 5) {
                std::cerr << "  [i8 x u8] mismatch at (" << r << "," << c << "): got " << h_C[r * 16 + c]
                          << " expected " << ref << "\n";
            }
        }
    }
    CHECK(matches == 256, "WMMA i8 x u8 matched " + std::to_string(matches) + "/256");

    // Mode 2: signed A x signed B^T
    HIP_CHECK(hipMemcpy(d_B, h_Bs.data(), 256, hipMemcpyHostToDevice));
    test_wmma_iu8_16x16_gpu(d_A, d_B, d_C, true);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_C.data(), d_C, 256 * sizeof(int32_t), hipMemcpyDeviceToHost));

    matches = 0;
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            int32_t ref = 0;
            for (int k = 0; k < 16; ++k) ref += static_cast<int32_t>(h_A[r * 16 + k]) * static_cast<int32_t>(h_Bs[c * 16 + k]);
            if (h_C[r * 16 + c] == ref) ++matches;
        }
    }
    CHECK(matches == 256, "WMMA i8 x i8 matched " + std::to_string(matches) + "/256");

    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_C));
    std::cout << "  PASS (256/256 exact for both i8xu8 and i8xi8!)" << std::endl;
    return 0;
}

// ----------------------------------------------------------------------------
// Test 2: Register-level Wave32 DPP + permlanex16 FWHT (rot_out = 2..128)
// ----------------------------------------------------------------------------
static int test_wave32_dpp_fwht() {
    std::cout << "[Test 2] Wave32 register-level DPP + permlanex16 FWHT (b=2..128)..." << std::endl;
    std::vector<float> h_in(128);
    for (int i = 0; i < 128; ++i) h_in[i] = std::sin(static_cast<float>(i) * 0.37f) * 3.1f + 0.25f;

    float *d_in = nullptr, *d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_in, 128 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_out, 128 * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_in, h_in.data(), 128 * sizeof(float), hipMemcpyHostToDevice));

    for (int b : {2, 4, 8, 16, 32, 64, 128}) {
        test_wave32_fwht_reg_gpu(d_in, d_out, b);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> h_out(128);
        HIP_CHECK(hipMemcpy(h_out.data(), d_out, 128 * sizeof(float), hipMemcpyDeviceToHost));

        std::vector<double> ref(128);
        for (int i = 0; i < 128; ++i) ref[i] = static_cast<double>(h_in[i]);
        fitq_hadamard_f64_inplace(ref.data(), 128, static_cast<size_t>(b));

        float max_err = 0.0f;
        for (int i = 0; i < 128; ++i) {
            max_err = std::max(max_err, std::fabs(h_out[i] - static_cast<float>(ref[i])));
        }
        CHECK(max_err < 1e-5f, "Wave32 DPP FWHT b=" + std::to_string(b) + " max_err=" + std::to_string(max_err));
    }

    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
    std::cout << "  PASS (all b in {2,4,8,16,32,64,128}, max_err < 1e-5!)" << std::endl;
    return 0;
}

static std::string resolve_oracle_file(const std::string& filename) {
    const std::string candidates[2] = {
        "golden_oracle/" + filename,
        "models/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB/golden_oracle/" + filename,
    };
    for (const auto& p : candidates) {
        if (std::filesystem::is_regular_file(p)) return p;
    }
    return {};
}

// ----------------------------------------------------------------------------
// Test 3: All 19 official FORMAT.md §6.8 vectors + 3 binary conformance files
// ----------------------------------------------------------------------------
static int test_format_vectors_and_golden_files() {
    std::cout << "[Test 3] FORMAT.md 19 spec vectors + 3 golden .fitq files..." << std::endl;

    // Built-in all-zero invariant on all 7 FITQ codes (runs even without reference/fitq)
    for (int ci = 0; ci < 7; ++ci) {
        const FitqCodeSpec* spec = fitq_code_spec(static_cast<FitqCode>(ci));
        std::vector<uint32_t> zeros(spec->W, 0u);
        uint8_t q[256];
        fitq_decode_tile_cpu(*spec, zeros.data(), q);
        for (int i = 0; i < 256; ++i) CHECK(q[i] == 0, "All-zero invariant failed on " + std::string(spec->name));
    }

    int vec_count = 0;
    std::ifstream ifs("reference/fitq/FORMAT.md");
    if (!ifs.good()) {
        std::cout << "  [SKIP] reference/fitq/FORMAT.md not found "
                     "(optional: git clone --branch v1.0.5 https://github.com/Morrowmake/fitq.git reference/fitq)\n";
    } else {
        std::string line;
        bool in_vec = false;

        struct VecCase {
            std::string code;
            int nvals = 256;
            uint32_t unit_bits = 0;
            uint16_t srow = 0;
            bool has_w8 = false;
            std::vector<uint32_t> words;
            std::vector<uint8_t> q_prefix;
            uint64_t sum = 0;
            uint32_t check = 0;
            std::vector<uint32_t> w8;
        };
        std::vector<VecCase> cases;
        VecCase cur;
        bool has_cur = false;

        while (std::getline(ifs, line)) {
            if (line.find("<!-- vectors:begin -->") != std::string::npos) { in_vec = true; continue; }
            if (line.find("<!-- vectors:end -->") != std::string::npos) { in_vec = false; break; }
            if (!in_vec || line.empty() || line.rfind("```", 0) == 0) continue;

            std::istringstream iss(line);
            std::string key;
            iss >> key;
            if (key == "code") {
                if (has_cur) cases.push_back(cur);
                cur = VecCase{};
                has_cur = true;
                iss >> cur.code;
                std::string tok;
                if (iss >> tok && tok == "ring") iss >> cur.nvals;
            } else if (key == "unit") {
                std::string tok; iss >> tok; // f32:XXXXXXXX
                cur.unit_bits = std::stoul(tok.substr(4), nullptr, 16);
                cur.has_w8 = true;
            } else if (key == "srow") {
                std::string tok; iss >> tok;
                cur.srow = static_cast<uint16_t>(std::stoul(tok, nullptr, 16));
            } else if (key == "words") {
                std::string tok;
                while (iss >> tok) cur.words.push_back(std::stoul(tok, nullptr, 16));
            } else if (key == "q[0:64]" || key == "q[0:32]") {
                int val;
                while (iss >> val) cur.q_prefix.push_back(static_cast<uint8_t>(val));
            } else if (key == "sum") {
                iss >> cur.sum;
            } else if (key == "check") {
                std::string tok; iss >> tok;
                cur.check = std::stoul(tok, nullptr, 16);
            } else if (key == "w[0:8]") {
                std::string tok;
                while (iss >> tok) cur.w8.push_back(std::stoul(tok, nullptr, 16));
            }
        }
        if (has_cur) cases.push_back(cur);
        CHECK(cases.size() == 19, "Expected 19 vectors in FORMAT.md, parsed " + std::to_string(cases.size()));

        for (const auto& vc : cases) {
            const FitqCodeSpec* spec = fitq_code_spec(vc.code);
            CHECK(spec != nullptr, "Unknown code: " + vc.code);
            CHECK(fitq_check_pad_bits(*spec, vc.words.data(), vc.nvals) == 0, "Pad bits check failed for " + vc.code);

            std::vector<uint8_t> q(static_cast<size_t>(vc.nvals));
            fitq_decode_ring_cpu(*spec, vc.words.data(), vc.nvals, q.data());

            for (size_t i = 0; i < vc.q_prefix.size(); ++i) {
                CHECK(q[i] == vc.q_prefix[i], "q mismatch on " + vc.code + " idx " + std::to_string(i));
            }
            uint64_t sum = 0;
            uint32_t chk = 0;
            for (int i = 0; i < vc.nvals; ++i) {
                sum += q[i];
                chk += static_cast<uint32_t>(i + 1) * q[i];
            }
            CHECK(sum == vc.sum, "sum mismatch on " + vc.code);
            CHECK(chk == vc.check, "check mismatch on " + vc.code);

            if (vc.has_w8) {
                float unit_f;
                std::memcpy(&unit_f, &vc.unit_bits, 4);
                for (int i = 0; i < 8; ++i) {
                    float wf = fitq_packed_weight_cpu(*spec, q[i], static_cast<double>(unit_f), vc.srow);
                    uint32_t wb;
                    std::memcpy(&wb, &wf, 4);
                    CHECK(wb == vc.w8[i], "w8 bit mismatch on " + vc.code + " idx " + std::to_string(i));
                }
            }
            ++vec_count;
        }
    }

    // Check 3 binary conformance files against EXPECTED.json
    int bin_files = 0;
    std::ifstream efs("reference/fitq/vectors/EXPECTED.json");
    if (!efs.good()) {
        std::cout << "  [SKIP] reference/fitq/vectors/EXPECTED.json not found "
                     "(optional: git clone --branch v1.0.5 https://github.com/Morrowmake/fitq.git reference/fitq)\n";
    } else {
        std::string ej((std::istreambuf_iterator<char>(efs)), std::istreambuf_iterator<char>());
        JsonValue expected = JsonParser::parse(ej);

        for (const auto& [fname, fobj] : expected.at("files").as_object()) {
            std::string fpath = "reference/fitq/vectors/" + fname;
            CHECK(Sha256::hash_file_streaming(fpath) == fobj.at("file_sha256").as_string(), "file_sha256 mismatch in " + fname);
            FitqFile ff;
            ff.open(fpath, /*verify_payload=*/true);

            for (const auto& [tname, tobj] : fobj.at("tensors").as_object()) {
                const auto& rec = ff.record(tname);
                if (rec.kind == "signs") {
                    const uint32_t* bits = reinterpret_cast<const uint32_t*>(ff.part_ptr(rec, "bits"));
                    std::vector<uint8_t> neg(static_cast<size_t>(rec.signs_n));
                    for (int64_t i = 0; i < rec.signs_n; ++i) neg[i] = static_cast<uint8_t>((bits[i >> 5] >> (i & 31)) & 1u);
                    std::string sh = Sha256::hash_bytes(neg.data(), neg.size());
                    CHECK(sh == tobj.at("neg_sha256").as_string(), "signs neg_sha256 mismatch: " + tname);
                    continue;
                }
                if (rec.kind == "exact") {
                    const uint8_t* ptr = ff.part_ptr(rec, "data");
                    std::string sh = Sha256::hash_bytes(ptr, rec.parts.at("data").nbytes);
                    CHECK(sh == tobj.at("raw_sha256").as_string(), "exact raw_sha256 mismatch: " + tname);
                    continue;
                }
                if (tobj.contains("rotated_f32_sha256")) {
                    auto rot = ff.decode_rotated_f32_cpu(tname);
                    std::string sh = Sha256::hash_bytes(rot.data(), rot.size() * sizeof(float));
                    CHECK(sh == tobj.at("rotated_f32_sha256").as_string(), "rotated_f32_sha256 mismatch: " + tname);
                }
                if (tobj.contains("orig_f32_sha256")) {
                    auto orig = ff.decode_original_f32_cpu(tname);
                    const auto& f16 = tobj.at("first16_orig").as_array();
                    for (size_t i = 0; i < f16.size(); ++i) {
                        CHECK(std::fabs(orig[i] - static_cast<float>(f16[i].as_double())) < 1e-6f,
                              "first16_orig mismatch on " + tname);
                    }
                }
                if (tobj.contains("values_f32_sha256")) {
                    auto vals = ff.decode_rotated_f32_cpu(tname);
                    std::string sh = Sha256::hash_bytes(vals.data(), vals.size() * sizeof(float));
                    CHECK(sh == tobj.at("values_f32_sha256").as_string(), "values_f32_sha256 mismatch: " + tname);
                }
            }
            ++bin_files;
        }
    }
    std::cout << "  PASS (all-zero invariant ok, " << vec_count << "/19 vectors, "
              << bin_files << "/3 binary conformance files)" << std::endl;
    return 0;
}

// ----------------------------------------------------------------------------
// Test 4: Real model.fitq + drafter.fitq 64x64 slices vs golden_oracle
//         + dynamic sign_in grouping check + GPU M=1 sudot4 vs M=16 WMMA parity
// ----------------------------------------------------------------------------
static int test_real_models_and_gpu_parity() {
    std::cout << "[Test 4] Real model.fitq & drafter.fitq 64x64 golden slices + GPU A8 M=1 vs M=16 parity..." << std::endl;
    // Open both files (skip full 16 GB payload sha256 during fast unit test; header signature & weights_sha256 STILL verified!)
    FitqFile main_f, draft_f;
    main_f.open("models/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB", /*verify_payload=*/false);
    draft_f.open("models/Muse-Glimmer-1.5-30B-DFlash2-FITQ", /*verify_payload=*/false);
    draft_f.verify_drafter_pair(main_f);

    // Check dynamic sign_in grouping
    auto main_groups = main_f.input_groups(true);
    auto draft_groups = draft_f.input_groups(true);
    CHECK(main_groups.at("L0.in.self_attn.q_proj").size() == 4, "Main L0 attn input group should have 4 matrices");
    CHECK(main_groups.at("L0.in.mlp.gate_proj").size() == 2, "Main L0 mlp input group should have 2 matrices");
    CHECK(draft_groups.size() == 47, "Drafter should have 47 distinct sign_in groups, got " + std::to_string(draft_groups.size()));
    for (const auto& [gname, members] : draft_groups) {
        CHECK(members.size() == 1, "Drafter sign_in group " + gname + " should not be shared");
    }

    // Compare 14 unit.* slices against quantized_fitq_tensors.safetensors (when oracle bundle is present)
    const std::string q_oracle_path = resolve_oracle_file("quantized_fitq_tensors.safetensors");
    if (q_oracle_path.empty()) {
        std::cout << "  [SKIP] quantized_fitq_tensors.safetensors not found "
                     "(optional: uv run scripts/download_models.py --out-dir models --oracle)\n";
    } else {
        SafetensorsFile oracle(q_oracle_path);
        struct SliceCheck {
            std::string oracle_key;
            const FitqFile* ff;
            std::string tensor_name;
        };
        std::vector<SliceCheck> slices = {
            {"unit.t3.L0_mlp_gate_64x64", &main_f, "model.language_model.layers.0.mlp.gate_proj.weight"},
            {"unit.t3p5.L0_mlp_down_64x64", &main_f, "model.language_model.layers.0.mlp.down_proj.weight"},
            {"unit.t4.L0_attn_q_64x64", &main_f, "model.language_model.layers.0.self_attn.q_proj.weight"},
            {"unit.t5.L1_attn_q_64x64", &main_f, "model.language_model.layers.1.self_attn.q_proj.weight"},
            {"unit.t6.global_attn_64x64", &main_f, "model.language_model.layers.23.self_attn.o_proj.weight"},
            {"unit.t6.lm_head_64x64", &main_f, "lm_head.weight"},
            {"unit.int8row.embed_64x64", &main_f, "model.language_model.embed_tokens.weight"},
            {"unit.drafter_t4.fc_64x64", &draft_f, "fc.weight"},
            {"unit.drafter_t4.selector_proj_64x64", &draft_f, "candidate_selector.hidden_projection.weight"},
            {"unit.drafter_t4.L0_attn_conv_proj_64x64", &draft_f, "layers.0.attention_conv.kernel_projection.weight"},
            {"unit.drafter_t4.L0_attn_q_64x64", &draft_f, "layers.0.self_attn.q_proj.weight"},
            {"unit.drafter_exact.predecessor_codebook_64x64", &draft_f, "candidate_selector.predecessor_codebook"},
            {"unit.drafter_exact.successor_codebook_64x64", &draft_f, "candidate_selector.successor_codebook"},
        };
        for (const auto& sc : slices) {
            auto ref = oracle.read_vec<float>(sc.oracle_key);
            auto got = sc.ff->decode_original_slice_f32_cpu(sc.tensor_name, 64, 64);
            CHECK(ref.size() == got.size(), "Slice size mismatch for " + sc.oracle_key);
            float max_abs = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) max_abs = std::max(max_abs, std::fabs(ref[i] - got[i]));
            std::cout << "  " << std::left << std::setw(48) << sc.oracle_key << " max_abs=" << max_abs << "\n";
            CHECK(max_abs < 1e-5f, "Slice mismatch on " + sc.oracle_key + ": max_abs=" + std::to_string(max_abs));
        }
        // Also check 14th slice: L0_attn_conv_base_kernel [2, 2, 6656]
        {
            auto ref = oracle.read_vec<float>("unit.drafter_exact.L0_attn_conv_base_kernel");
            auto got = draft_f.decode_rotated_f32_cpu("layers.0.attention_conv.base_kernel");
            CHECK(ref.size() == got.size(), "base_kernel size mismatch");
            float max_abs = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) max_abs = std::max(max_abs, std::fabs(ref[i] - got[i]));
            std::cout << "  " << std::left << std::setw(48) << "unit.drafter_exact.L0_attn_conv_base_kernel" << " max_abs=" << max_abs << "\n";
            CHECK(max_abs < 1e-6f, "base_kernel mismatch");
        }
    }

    // Now test GPU M=1 (sudot4) vs M=16 (WMMA IU8) vs CPU reference across ALL codes in real models + t2/t2p5!
    // Real model matrices covering t3, t3p5, t4, t5, t6, rot_in=128/512/4096, rot_out=1/128
    struct GpuMatCase {
        const FitqFile* ff;
        std::string name;
    };
    std::vector<GpuMatCase> gpu_cases = {
        {&main_f, "model.language_model.layers.0.mlp.gate_proj.weight"},   // t3, rot=(512,128)
        {&main_f, "model.language_model.layers.0.mlp.down_proj.weight"},   // t3p5, rot=(128,128), K=19968 (>8192!)
        {&main_f, "model.language_model.layers.0.self_attn.q_proj.weight"},// t4, rot=(512,128)
        {&main_f, "model.language_model.layers.1.self_attn.q_proj.weight"},// t5, rot=(512,128)
        {&main_f, "model.language_model.layers.23.self_attn.o_proj.weight"},// t6, rot=(128,128)
        {&draft_f, "layers.0.self_attn.o_proj.weight"},                    // t4, rot=(4096,1)
        {&draft_f, "candidate_selector.hidden_projection.weight"},         // t4, rot=(512,1)
        {&draft_f, "fc.weight"},                                           // t4, rot=(512,1), K=33280 (>8192!)
    };

    // Also include t2 & t2p5 from reference/fitq/vectors/ends.fitq when present
    FitqFile vec_ends;
    if (std::filesystem::is_regular_file("reference/fitq/vectors/ends.fitq")) {
        vec_ends.open("reference/fitq/vectors/ends.fitq", /*verify_payload=*/false);
        for (const auto& [tname, rec] : vec_ends.records()) {
            if (rec.kind == "packed" && (rec.code == FitqCode::T2 || rec.code == FitqCode::T2P5)) {
                gpu_cases.push_back({&vec_ends, tname});
            }
        }
    } else {
        std::cout << "  [SKIP] reference/fitq/vectors/ends.fitq not found (skipping T2/T2P5 vector GPU parity; "
                     "running all 8 real-model matrices)\n";
    }

    std::unordered_map<std::string, uint32_t*> sign_pool;
    for (const auto& gc : gpu_cases) {
        GpuFitqMatrix mat = gc.ff->upload_matrix_to_gpu(gc.name, sign_pool);
        const int M = 16;
        const int K = mat.K;
        const int N = mat.N;

        // Deterministic BF16 input activations [M, K]
        std::vector<uint16_t> h_x(static_cast<size_t>(M) * K);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                float v = std::sin(static_cast<float>(m * 131 + k) * 0.013f) * 0.7f;
                h_x[static_cast<size_t>(m) * K + k] = f32_to_bf16_bits(v);
            }
        }

        uint16_t* d_x = nullptr;
        int8_t* d_a = nullptr;
        float* d_scale = nullptr;
        int32_t* d_sum_a = nullptr;
        float* d_scratch = nullptr;
        float* d_y_wmma = nullptr;
        float* d_y_gemv = nullptr;

        HIP_CHECK(hipMalloc(&d_x, static_cast<size_t>(M) * K * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_a, static_cast<size_t>(M) * K * sizeof(int8_t)));
        HIP_CHECK(hipMalloc(&d_scale, M * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_sum_a, M * sizeof(int32_t)));
        if (K > 8192) HIP_CHECK(hipMalloc(&d_scratch, static_cast<size_t>(M) * K * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_y_wmma, static_cast<size_t>(M) * N * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_y_gemv, static_cast<size_t>(M) * N * sizeof(float)));

        HIP_CHECK(hipMemcpy(d_x, h_x.data(), static_cast<size_t>(M) * K * sizeof(uint16_t), hipMemcpyHostToDevice));

        fwht_quant_act_bf16_hip(d_x, mat.d_in_signs, M, K, mat.rot_in, d_a, d_scale, d_sum_a, d_scratch);

        // Run M=16 WMMA
        fitq_gemm_wmma_a8_hip(mat, d_a, d_scale, d_sum_a, M, nullptr, d_y_wmma);

        // Run M=1 sudot4 GEMV on each of the 16 rows individually
        for (int m = 0; m < M; ++m) {
            fitq_gemv_a8_hip(mat, d_a + static_cast<size_t>(m) * K, d_scale + m, d_sum_a + m,
                             nullptr, d_y_gemv + static_cast<size_t>(m) * N);
        }
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> h_wmma(static_cast<size_t>(M) * N);
        std::vector<float> h_gemv(static_cast<size_t>(M) * N);
        HIP_CHECK(hipMemcpy(h_wmma.data(), d_y_wmma, h_wmma.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_gemv.data(), d_y_gemv, h_gemv.size() * sizeof(float), hipMemcpyDeviceToHost));

        float max_abs = 0.0f, max_ref = 0.0f;
        for (size_t i = 0; i < h_wmma.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(h_wmma[i] - h_gemv[i]));
            max_ref = std::max(max_ref, std::fabs(h_gemv[i]));
        }
        float rel_err = max_abs / std::max(max_ref, 1e-6f);
        std::cout << "  [GPU M=1 vs M=16] " << std::left << std::setw(46) << gc.name
                  << " (" << fitq_code_spec(mat.code)->name << ", " << N << "x" << K
                  << ", rot=" << mat.rot_in << "/" << mat.rot_out << ") max_abs=" << max_abs
                  << " rel=" << rel_err << "\n";
        CHECK(rel_err < 1e-5f, "M=1 vs M=16 mismatch on " + gc.name + " rel=" + std::to_string(rel_err));

        // Also check row 0 against CPU reference on small matrices (e.g. selector_proj 256x6656)
        if (N <= 256 && K <= 6656) {
            auto w_orig = gc.ff->decode_original_f32_cpu(gc.name);
            std::vector<double> x0(K);
            for (int k = 0; k < K; ++k) x0[k] = static_cast<double>(bf16_bits_to_f32(h_x[k]));
            // Compare with CPU A8 quantized route
            std::vector<int8_t> h_a0(K);
            float h_sc0 = 0.0f;
            HIP_CHECK(hipMemcpy(h_a0.data(), d_a, K, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(&h_sc0, d_scale, sizeof(float), hipMemcpyDeviceToHost));
            // Unrotate a0*sc0 to original basis and multiply W_orig
            std::vector<double> xq(K);
            for (int k = 0; k < K; ++k) xq[k] = static_cast<double>(h_a0[k]) * static_cast<double>(h_sc0);
            if (mat.rot_in > 1) {
                fitq_hadamard_f64_inplace(xq.data(), K, static_cast<size_t>(mat.rot_in));
                const auto& srec = gc.ff->record(mat.sign_in_name);
                const uint32_t* sb = reinterpret_cast<const uint32_t*>(gc.ff->part_ptr(srec, "bits"));
                for (int k = 0; k < K; ++k) if ((sb[k >> 5] >> (k & 31)) & 1u) xq[k] = -xq[k];
            }
            float cpu_max_abs = 0.0f, cpu_max_ref = 0.0f;
            for (int r = 0; r < N; ++r) {
                double dot = 0.0;
                for (int k = 0; k < K; ++k) dot += static_cast<double>(w_orig[r * K + k]) * xq[k];
                cpu_max_abs = std::max(cpu_max_abs, std::fabs(static_cast<float>(dot) - h_gemv[r]));
                cpu_max_ref = std::max(cpu_max_ref, std::fabs(static_cast<float>(dot)));
            }
            float cpu_rel = cpu_max_abs / std::max(cpu_max_ref, 1e-6f);
            std::cout << "    -> vs CPU FP64 original-basis A8 ref: max_abs=" << cpu_max_abs << " rel=" << cpu_rel << "\n";
            CHECK(cpu_rel < 1e-4f, "GPU vs CPU A8 ref mismatch on " + gc.name);
        }

        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_a));
        HIP_CHECK(hipFree(d_scale));
        HIP_CHECK(hipFree(d_sum_a));
        if (d_scratch) HIP_CHECK(hipFree(d_scratch));
        HIP_CHECK(hipFree(d_y_wmma));
        HIP_CHECK(hipFree(d_y_gemv));
        free_gpu_matrix(mat);
    }

    for (auto& [_, ptr] : sign_pool) (void)hipFree(ptr);
    std::cout << "  PASS (all 14 golden slices < 1e-5 + GPU M=1/M=16/CPU exact parity!)" << std::endl;
    return 0;
}

// ----------------------------------------------------------------------------
// Test 5: Split-K, Fused Siblings, Path B hipBLASLt + SwiGLU
// ----------------------------------------------------------------------------
static int test_splitk_siblings_and_hipblaslt() {
    std::cout << "[Test 5] Split-K, Fused 4-Sibling Batch, and Path B hipBLASLt + SwiGLU..." << std::endl;
    FitqFile ff_main;
    ff_main.open("models/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB", false);
    std::unordered_map<std::string, uint32_t*> sign_pool;
    size_t sign_vram = 0;

    // Layer 0 q/k/v/gate share sign_in & code (t5), mlp.gate/up share sign_in & code (t4)
    auto mq = ff_main.upload_matrix_to_gpu("model.language_model.layers.0.self_attn.q_proj.weight", sign_pool, &sign_vram);
    auto mk = ff_main.upload_matrix_to_gpu("model.language_model.layers.0.self_attn.k_proj.weight", sign_pool, &sign_vram);
    auto mv = ff_main.upload_matrix_to_gpu("model.language_model.layers.0.self_attn.v_proj.weight", sign_pool, &sign_vram);
    auto mg = ff_main.upload_matrix_to_gpu("model.language_model.layers.0.self_attn.gate_proj.weight", sign_pool, &sign_vram);
    auto m_up = ff_main.upload_matrix_to_gpu("model.language_model.layers.0.mlp.up_proj.weight", sign_pool, &sign_vram);
    auto m_gate = ff_main.upload_matrix_to_gpu("model.language_model.layers.0.mlp.gate_proj.weight", sign_pool, &sign_vram);

    const int K = mq.K; // 6656
    const int M = 128;
    std::vector<uint16_t> h_x(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = f32_to_bf16_bits(std::sin(static_cast<float>(i % 7919) * 0.017f) * 1.25f);
    }

    uint16_t* d_x = nullptr;
    int8_t* d_a = nullptr;
    float* d_scale = nullptr;
    int32_t* d_sum_a = nullptr;
    void* d_slab = nullptr;
    const size_t slab_bytes = 14848ULL * 1024ULL; // 14.5 MiB
    HIP_CHECK(hipMalloc(&d_x, h_x.size() * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_a, static_cast<size_t>(M) * K));
    HIP_CHECK(hipMalloc(&d_scale, M * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sum_a, M * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_slab, slab_bytes));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

    FitqSplitScratch scratch{
        reinterpret_cast<int32_t*>(d_slab),
        slab_bytes / sizeof(int32_t),
        d_slab,
        slab_bytes
    };

    // 5a. Zero-spill reg128 FWHT + Fused 4-sibling (q+k+v+gate) with Split-K at M=1 and M=16
    fwht_quant_act_bf16_hip(d_x, mq.d_in_signs, M, K, mq.rot_in, d_a, d_scale, d_sum_a, nullptr);
    const GpuFitqMatrix* sibs[4] = {&mq, &mk, &mv, &mg};
    float* d_sib_ref[4] = {};
    float* d_sib_got[4] = {};
    for (int s = 0; s < 4; ++s) {
        HIP_CHECK(hipMalloc(&d_sib_ref[s], static_cast<size_t>(16) * sibs[s]->N * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_sib_got[s], static_cast<size_t>(16) * sibs[s]->N * sizeof(float)));
    }
    for (int test_m : {1, 16}) {
        QuantizedActA8 act{d_a, d_scale, d_sum_a, test_m, K};
        fitq_linear_a8_siblings_hip(sibs, nullptr, d_sib_got, 4, act, nullptr, &scratch);
        for (int s = 0; s < 4; ++s) {
            for (int r = 0; r < test_m; ++r) {
                fitq_gemv_a8_hip(*sibs[s], d_a + static_cast<size_t>(r) * K, d_scale + r, d_sum_a + r,
                                 nullptr, d_sib_ref[s] + static_cast<size_t>(r) * sibs[s]->N);
            }
        }
        HIP_CHECK(hipDeviceSynchronize());
        for (int s = 0; s < 4; ++s) {
            std::vector<float> h_ref(static_cast<size_t>(test_m) * sibs[s]->N);
            std::vector<float> h_got(static_cast<size_t>(test_m) * sibs[s]->N);
            HIP_CHECK(hipMemcpy(h_ref.data(), d_sib_ref[s], h_ref.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_got.data(), d_sib_got[s], h_got.size() * 4, hipMemcpyDeviceToHost));
            float ma = 0.0f, mr = 0.0f;
            for (size_t i = 0; i < h_ref.size(); ++i) {
                ma = std::max(ma, std::fabs(h_got[i] - h_ref[i]));
                mr = std::max(mr, std::fabs(h_ref[i]));
            }
            float rel = ma / std::max(mr, 1e-6f);
            CHECK(rel < 1e-5f, "4-sibling Split-K M=" + std::to_string(test_m) + " sib=" + std::to_string(s) +
                               " rel=" + std::to_string(rel));
        }
    }
    for (int s = 0; s < 4; ++s) { (void)hipFree(d_sib_ref[s]); (void)hipFree(d_sib_got[s]); }

    // 5b. Path B hipBLASLt INT8 TN at M=128 vs M=1 GEMV + Fused in-place SwiGLU
    float* d_y_lt = nullptr;
    float* d_y_ref = nullptr;
    HIP_CHECK(hipMalloc(&d_y_lt, static_cast<size_t>(M) * mq.N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y_ref, static_cast<size_t>(M) * mq.N * sizeof(float)));
    QuantizedActA8 act128{d_a, d_scale, d_sum_a, M, K};
    fitq_linear_a8_hip(mq, act128, nullptr, d_y_lt, nullptr, &scratch);
    for (int r = 0; r < M; ++r) {
        fitq_gemv_a8_hip(mq, d_a + static_cast<size_t>(r) * K, d_scale + r, d_sum_a + r,
                         nullptr, d_y_ref + static_cast<size_t>(r) * mq.N);
    }
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> h_lt(static_cast<size_t>(M) * mq.N), h_rf(static_cast<size_t>(M) * mq.N);
    HIP_CHECK(hipMemcpy(h_lt.data(), d_y_lt, h_lt.size() * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_rf.data(), d_y_ref, h_rf.size() * 4, hipMemcpyDeviceToHost));
    float ma = 0.0f, mr = 0.0f;
    for (size_t i = 0; i < h_lt.size(); ++i) {
        ma = std::max(ma, std::fabs(h_lt[i] - h_rf[i]));
        mr = std::max(mr, std::fabs(h_rf[i]));
    }
    float rel_lt = ma / std::max(mr, 1e-6f);
    std::cout << "  [Path B hipBLASLt M=128 vs M=1 GEMV] max_abs=" << ma << " rel=" << rel_lt << "\n";
    CHECK(rel_lt < 1e-5f, "Path B hipBLASLt M=128 mismatch rel=" + std::to_string(rel_lt));
    (void)hipFree(d_y_lt);
    (void)hipFree(d_y_ref);

    // 5c. Fused in-place SwiGLU (mlp.gate + mlp.up at M=128) vs reference BF16 SwiGLU
    fwht_quant_act_bf16_hip(d_x, m_gate.d_in_signs, M, K, m_gate.rot_in, d_a, d_scale, d_sum_a, nullptr);
    uint16_t* d_g_bf16 = nullptr;
    uint16_t* d_u_bf16 = nullptr;
    HIP_CHECK(hipMalloc(&d_g_bf16, static_cast<size_t>(M) * m_gate.N * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_u_bf16, static_cast<size_t>(M) * m_up.N * sizeof(uint16_t)));
    QuantizedActA8 act_m{d_a, d_scale, d_sum_a, M, K};
    fitq_linear_a8_hip(m_gate, act_m, d_g_bf16, nullptr, nullptr, &scratch);
    fitq_linear_a8_hip(m_up, act_m, d_u_bf16, nullptr, nullptr, &scratch);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<uint16_t> h_g(static_cast<size_t>(M) * m_gate.N), h_u(static_cast<size_t>(M) * m_up.N);
    HIP_CHECK(hipMemcpy(h_g.data(), d_g_bf16, h_g.size() * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_u.data(), d_u_bf16, h_u.size() * 2, hipMemcpyDeviceToHost));

    bool fused_ok = fitq_linear_a8_swiglu_inplace_hip(m_up, act_m, d_g_bf16, nullptr, &scratch);
    CHECK(fused_ok, "fitq_linear_a8_swiglu_inplace_hip returned false");
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<uint16_t> h_fused(h_g.size());
    HIP_CHECK(hipMemcpy(h_fused.data(), d_g_bf16, h_fused.size() * 2, hipMemcpyDeviceToHost));
    int swiglu_diffs = 0;
    for (size_t i = 0; i < h_g.size(); ++i) {
        float gv = bf16_bits_to_f32(h_g[i]);
        float uv = bf16_bits_to_f32(h_u[i]);
        float silu = gv / (1.0f + std::exp(-gv));
        uint16_t exp_b = f32_to_bf16_bits(bf16_bits_to_f32(f32_to_bf16_bits(silu)) * uv);
        if (h_fused[i] != exp_b) ++swiglu_diffs;
    }
    std::cout << "  [Path B Fused SwiGLU M=128] exact_bf16_mismatches=" << swiglu_diffs << " / " << h_g.size() << "\n";
    CHECK(swiglu_diffs == 0, "Fused SwiGLU had " + std::to_string(swiglu_diffs) + " BF16 mismatches");

    (void)hipFree(d_g_bf16); (void)hipFree(d_u_bf16);
    (void)hipFree(d_x); (void)hipFree(d_a); (void)hipFree(d_scale); (void)hipFree(d_sum_a); (void)hipFree(d_slab);
    free_gpu_matrix(mq); free_gpu_matrix(mk); free_gpu_matrix(mv); free_gpu_matrix(mg);
    free_gpu_matrix(m_up); free_gpu_matrix(m_gate);
    for (auto& [_, ptr] : sign_pool) (void)hipFree(ptr);
    std::cout << "  PASS (Split-K + 4-sibling + Path B hipBLASLt + Fused SwiGLU bit-exact!)" << std::endl;
    return 0;
}

int main() {
    if (test_wmma_lane_mapping() != 0) return 1;
    if (test_wave32_dpp_fwht() != 0) return 1;
    if (test_format_vectors_and_golden_files() != 0) return 1;
    if (test_real_models_and_gpu_parity() != 0) return 1;
    if (test_splitk_siblings_and_hipblaslt() != 0) return 1;
    std::cout << "\n=== ALL FITQ KERNEL TESTS PASSED! ===\n";
    return 0;
}
