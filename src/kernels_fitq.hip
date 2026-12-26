#include "kernels_fitq.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hipblaslt/hipblaslt.h>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace glimmer {

namespace {

typedef int int32x8 __attribute__((ext_vector_type(8)));
typedef int int32x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_dev(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

__device__ __forceinline__ float f16_to_f32_dev(uint16_t h) {
    __half hh = *reinterpret_cast<const __half*>(&h);
    return __half2float(hh);
}

// ============================================================================
// 1. Register-level Wave32 DPP + permlanex16 Inverse FWHT (rot_out <= 128)
//    Zero LDS round-trip, zero __syncthreads()!
//    Lane l (0..31) holds strided v0=x[l], v1=x[l+32], v2=x[l+64], v3=x[l+96].
// ============================================================================
__device__ __forceinline__ float dpp_xor1(float v) {
    // quad_perm [1,0,3,2] = 1 | (0<<2) | (3<<4) | (2<<6) = 0xB1
    int iv = __builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true);
    return __int_as_float(iv);
}

__device__ __forceinline__ float dpp_xor2(float v) {
    // quad_perm [2,3,0,1] = 2 | (3<<2) | (0<<4) | (1<<6) = 0x4E
    int iv = __builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true);
    return __int_as_float(iv);
}

__device__ __forceinline__ float permlane_xor16(float v) {
    int iv = __float_as_int(v);
    int ov = __builtin_amdgcn_permlanex16(iv, iv, 0x76543210u, 0xFEDCBA98u, false, false);
    return __int_as_float(ov);
}

__device__ __forceinline__ int32_t permlane_xor16_i32(int32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
}

// Register-level Wave32 Sylvester FWHT for the first 5 stages (stride 1, 2, 4, 8, 16).
// Zero LDS round-trip, zero __syncthreads()! (Does NOT apply 1/sqrt(32) scaling.)
__device__ __forceinline__ void wave32_fwht32_reg(float& v, int lane) {
    auto stage = [&](int mask, auto xchg) {
        bool neg = (lane & mask) != 0;
        float p = xchg(v);
        v = neg ? (p - v) : (v + p);
    };
    stage(1,  [](float x) { return dpp_xor1(x); });
    stage(2,  [](float x) { return dpp_xor2(x); });
    stage(4,  [](float x) { return __shfl_xor(x, 4, 32); });
    stage(8,  [](float x) { return __shfl_xor(x, 8, 32); });
    stage(16, [](float x) { return permlane_xor16(x); });
}

// Register-level Wave32 Sylvester FWHT for the first 7 stages (128-wide, unscaled).
// Lane l holds v0=x[l], v1=x[l+32], v2=x[l+64], v3=x[l+96]. Zero LDS, zero barriers!
__device__ __forceinline__ void wave32_fwht128_unscaled_reg(
    float& v0, float& v1, float& v2, float& v3, int lane) {
    auto stage = [&](int mask, auto xchg) {
        bool neg = (lane & mask) != 0;
        float p0 = xchg(v0); v0 = neg ? (p0 - v0) : (v0 + p0);
        float p1 = xchg(v1); v1 = neg ? (p1 - v1) : (v1 + p1);
        float p2 = xchg(v2); v2 = neg ? (p2 - v2) : (v2 + p2);
        float p3 = xchg(v3); v3 = neg ? (p3 - v3) : (v3 + p3);
    };
    stage(1,  [](float x) { return dpp_xor1(x); });
    stage(2,  [](float x) { return dpp_xor2(x); });
    stage(4,  [](float x) { return __shfl_xor(x, 4, 32); });
    stage(8,  [](float x) { return __shfl_xor(x, 8, 32); });
    stage(16, [](float x) { return permlane_xor16(x); });
    {
        float a0 = v0 + v1, a1 = v0 - v1;
        float a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0; v1 = a1; v2 = a2; v3 = a3;
    }
    {
        float a0 = v0 + v2, a2 = v0 - v2;
        float a1 = v1 + v3, a3 = v1 - v3;
        v0 = a0; v1 = a1; v2 = a2; v3 = a3;
    }
}

__device__ __forceinline__ void wave32_fwht_4vals_reg(
    float& v0, float& v1, float& v2, float& v3, int lane, int rot_b) {
    if (rot_b <= 1) return;

    auto stage = [&](int mask, auto xchg) {
        bool neg = (lane & mask) != 0;
        float p0 = xchg(v0); v0 = neg ? (p0 - v0) : (v0 + p0);
        float p1 = xchg(v1); v1 = neg ? (p1 - v1) : (v1 + p1);
        float p2 = xchg(v2); v2 = neg ? (p2 - v2) : (v2 + p2);
        float p3 = xchg(v3); v3 = neg ? (p3 - v3) : (v3 + p3);
    };

    if (rot_b >= 2)  stage(1,  [](float x) { return dpp_xor1(x); });
    if (rot_b >= 4)  stage(2,  [](float x) { return dpp_xor2(x); });
    if (rot_b >= 8)  stage(4,  [](float x) { return __shfl_xor(x, 4, 32); });
    if (rot_b >= 16) stage(8,  [](float x) { return __shfl_xor(x, 8, 32); });
    if (rot_b >= 32) stage(16, [](float x) { return permlane_xor16(x); });
    if (rot_b >= 64) {
        float a0 = v0 + v1, a1 = v0 - v1;
        float a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0; v1 = a1; v2 = a2; v3 = a3;
    }
    if (rot_b >= 128) {
        float a0 = v0 + v2, a2 = v0 - v2;
        float a1 = v1 + v3, a3 = v1 - v3;
        v0 = a0; v1 = a1; v2 = a2; v3 = a3;
    }

    float inv = rsqrtf(static_cast<float>(rot_b));
    v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
}

// ============================================================================
// 2. FITQ Zero-Loop Bit-Exact Tile Step Decoder (all 7 codes, 256-val tiles)
// ============================================================================
__device__ __constant__ uint32_t kSyavK[4] = {
    0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu
};
__device__ __constant__ uint32_t kFitqK0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
__device__ __constant__ uint32_t kFitqK1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

__device__ __forceinline__ uint32_t syav_step_dev(uint32_t x, int phase) {
    uint32_t r1 = x * kSyavK[phase & 3];
    uint32_t y = r1 & 0x87878787u;
    // FORMAT.md §9.3 exact shift-add identity: y * 0x11 == y + (y << 4)
    return (y + (y << 4)) + r1;
}

__device__ __forceinline__ uint32_t coarse_q2_dev(uint32_t x, int phase) {
    uint32_t A = x * kFitqK0[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t coarse_q3_dev(uint32_t x, int phase) {
    uint32_t A = x * kFitqK0[phase & 3];
    uint32_t B = x * kFitqK1[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t fine_f3_dev(const uint32_t* wf, int t) {
    int g = t >> 3;
    int s = t & 7;
    if (s == 0) return wf[3 * g + 0] & 0x07070707u;
    if (s == 1) return (wf[3 * g + 0] >> 3) & 0x07070707u;
    if (s == 2) return wf[3 * g + 1] & 0x07070707u;
    if (s == 3) return (wf[3 * g + 1] >> 3) & 0x07070707u;
    if (s == 4) return wf[3 * g + 2] & 0x07070707u;
    if (s == 5) return (wf[3 * g + 2] >> 3) & 0x07070707u;
    if (s == 6) return ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
    return ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
}

template <FitqCode Code>
__device__ __forceinline__ constexpr int code_tile_words() {
    if constexpr (Code == FitqCode::T2) return 16;
    if constexpr (Code == FitqCode::T2P5) return 20;
    if constexpr (Code == FitqCode::T3) return 24;
    if constexpr (Code == FitqCode::T3P5) return 28;
    if constexpr (Code == FitqCode::T4) return 32;
    if constexpr (Code == FitqCode::T5) return 40;
    if constexpr (Code == FitqCode::T6) return 48;
    return 0;
}

template <FitqCode Code>
__device__ __forceinline__ uint32_t decode_tile_step_dev(const uint32_t* tw, int t) {
    if constexpr (Code == FitqCode::T2) {
        int start = ((t + 1) * 8 - 32 + 512) & 511;
        int wi = start >> 5;
        int bi = start & 31;
        uint32_t w0 = tw[wi];
        uint32_t x = (bi == 0) ? w0 : ((w0 << bi) | (tw[(wi + 1) & 15] >> (32 - bi)));
        return syav_step_dev(x, t);
    } else if constexpr (Code == FitqCode::T2P5) {
        int start = (t + 1) * 10 - 32 + 640;
        if (start >= 640) start -= 640;
        int wi = start >> 5;
        int bi = start & 31;
        uint32_t w0 = tw[wi];
        uint32_t x = (bi == 0) ? w0 : ((w0 << bi) | (tw[(wi + 1 == 20) ? 0 : (wi + 1)] >> (32 - bi)));
        return syav_step_dev(x, t);
    } else if constexpr (Code == FitqCode::T3) {
        int start = (t + 1) * 12 - 32 + 768;
        if (start >= 768) start -= 768;
        int wi = start >> 5;
        int bi = start & 31;
        uint32_t w0 = tw[wi];
        uint32_t x = (bi == 0) ? w0 : ((w0 << bi) | (tw[(wi + 1 == 24) ? 0 : (wi + 1)] >> (32 - bi)));
        return syav_step_dev(x, t);
    } else if constexpr (Code == FitqCode::T3P5) {
        int start = (t + 1) * 6 - 24 + 384;
        if (start >= 384) start -= 384;
        int wi = start >> 5;
        int bi = start & 31;
        uint32_t w0 = tw[wi];
        uint32_t bits32 = (bi == 0) ? w0 : ((w0 << bi) | (tw[(wi + 1 == 12) ? 0 : (wi + 1)] >> (32 - bi)));
        uint32_t x = bits32 >> 8;
        uint32_t cv = coarse_q2_dev(x, t);
        uint32_t fv = (tw[12 + (t >> 2)] >> (2 * (t & 3))) & 0x03030303u;
        return cv + (fv << 2);
    } else if constexpr (Code == FitqCode::T4) {
        int start = ((t + 1) * 8 - 32 + 512) & 511;
        int wi = start >> 5;
        int bi = start & 31;
        uint32_t w0 = tw[wi];
        uint32_t x = (bi == 0) ? w0 : ((w0 << bi) | (tw[(wi + 1) & 15] >> (32 - bi)));
        uint32_t cv = coarse_q3_dev(x, t);
        uint32_t fv = (tw[16 + (t >> 2)] >> (2 * (t & 3))) & 0x03030303u;
        return cv + (fv << 2);
    } else if constexpr (Code == FitqCode::T5) {
        int start = ((t + 1) * 8 - 32 + 512) & 511;
        int wi = start >> 5;
        int bi = start & 31;
        uint32_t w0 = tw[wi];
        uint32_t x = (bi == 0) ? w0 : ((w0 << bi) | (tw[(wi + 1) & 15] >> (32 - bi)));
        uint32_t cv = coarse_q3_dev(x, t);
        uint32_t fv = fine_f3_dev(tw + 16, t);
        return (cv << 2) + 7u * fv;
    } else if constexpr (Code == FitqCode::T6) {
        int start = ((t + 1) * 8 - 32 + 512) & 511;
        int wi = start >> 5;
        int bi = start & 31;
        uint32_t w0 = tw[wi];
        uint32_t x = (bi == 0) ? w0 : ((w0 << bi) | (tw[(wi + 1) & 15] >> (32 - bi)));
        uint32_t cv = coarse_q3_dev(x, t);
        uint32_t u = tw[16 + (t >> 1)];
        uint32_t fv = (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
        return (cv << 2) + 3u * fv;
    }
    return 0u;
}

// Branchless raw-word loader + decoder for row r in [0..15] of a 16x16 FITQ tile.
// Supports 2x software-pipelined register prefetch across all production codes (T2/T3/T3P5/T4/T5/T6)!
template <FitqCode Code>
struct TileRowWords {
    uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0;
};

template <FitqCode Code>
__device__ __forceinline__ TileRowWords<Code> load_tile_row_words(const uint32_t* __restrict__ tw, int r) {
    TileRowWords<Code> rw;
    if constexpr (Code == FitqCode::T2) {
        rw.w0 = tw[(r - 1) & 15];
        rw.w1 = tw[r];
    } else if constexpr (Code == FitqCode::T3) {
        int g = r >> 1;
        bool odd = (r & 1) != 0;
        int i0 = odd ? (3 * g) : ((g == 0) ? 23 : (3 * g - 1));
        int i1 = odd ? (3 * g + 1) : (3 * g);
        int i2 = odd ? (3 * g + 2) : (3 * g + 1);
        rw.w0 = tw[i0];
        rw.w1 = tw[i1];
        rw.w2 = tw[i2];
    } else if constexpr (Code == FitqCode::T3P5) {
        int base_bit = 24 * r + 366;
        if (base_bit >= 384) base_bit -= 384;
        int wi0 = base_bit >> 5;
        int wi1 = (wi0 + 1 >= 12) ? (wi0 - 11) : (wi0 + 1);
        int wi2 = (wi0 + 2 >= 12) ? (wi0 - 10) : (wi0 + 2);
        rw.w0 = tw[wi0];
        rw.w1 = tw[wi1];
        rw.w2 = tw[wi2];
        rw.w3 = tw[12 + r];
    } else if constexpr (Code == FitqCode::T4) {
        rw.w0 = tw[(r - 1) & 15];
        rw.w1 = tw[r];
        rw.w2 = tw[16 + r];
    } else if constexpr (Code == FitqCode::T5) {
        int g = r >> 1;
        rw.w0 = tw[(r - 1) & 15];
        rw.w1 = tw[r];
        rw.w2 = tw[16 + 3 * g + 0];
        rw.w3 = tw[16 + 3 * g + 1];
        rw.w4 = tw[16 + 3 * g + 2];
    } else if constexpr (Code == FitqCode::T6) {
        rw.w0 = tw[(r - 1) & 15];
        rw.w1 = tw[r];
        rw.w2 = tw[16 + 2 * r + 0];
        rw.w3 = tw[16 + 2 * r + 1];
    }
    return rw;
}

template <FitqCode Code>
__device__ __forceinline__ void decode_tile_row_words(const TileRowWords<Code>& rw, int r, uint32_t q4[4]) {
    if constexpr (Code == FitqCode::T2) {
        uint32_t wp = rw.w0, wc = rw.w1;
        q4[0] = syav_step_dev((wp << 8)  | (wc >> 24), 0);
        q4[1] = syav_step_dev((wp << 16) | (wc >> 16), 1);
        q4[2] = syav_step_dev((wp << 24) | (wc >> 8),  2);
        q4[3] = syav_step_dev(wc,                      3);
    } else if constexpr (Code == FitqCode::T3) {
        bool odd = (r & 1) != 0;
        uint32_t a = rw.w0, b = rw.w1, c = rw.w2;
        uint32_t x0 = odd ? ((a << 28) | (b >> 4))  : ((a << 12) | (b >> 20));
        uint32_t x1 = odd ? ((b << 8)  | (c >> 24)) : ((a << 24) | (b >> 8));
        uint32_t x2 = odd ? ((b << 20) | (c >> 12)) : ((b << 4)  | (c >> 28));
        uint32_t x3 = odd ? c                       : ((b << 16) | (c >> 16));
        q4[0] = syav_step_dev(x0, 0);
        q4[1] = syav_step_dev(x1, 1);
        q4[2] = syav_step_dev(x2, 2);
        q4[3] = syav_step_dev(x3, 3);
    } else if constexpr (Code == FitqCode::T3P5) {
        int base_bit = 24 * r + 366;
        if (base_bit >= 384) base_bit -= 384;
        int bi0 = base_bit & 31;
        uint64_t lo64 = (static_cast<uint64_t>(rw.w0) << 32) | static_cast<uint64_t>(rw.w1);
        uint64_t stream64 = (lo64 << bi0) | (bi0 ? (static_cast<uint64_t>(rw.w2) >> (32 - bi0)) : 0ULL);
        uint32_t x0 = static_cast<uint32_t>(stream64 >> 40);
        uint32_t x1 = static_cast<uint32_t>((stream64 >> 34) & 0xFFFFFFu);
        uint32_t x2 = static_cast<uint32_t>((stream64 >> 28) & 0xFFFFFFu);
        uint32_t x3 = static_cast<uint32_t>((stream64 >> 22) & 0xFFFFFFu);
        uint32_t fw = rw.w3;
        q4[0] = coarse_q2_dev(x0, 0) + ((fw & 0x03030303u) << 2);
        q4[1] = coarse_q2_dev(x1, 1) + (((fw >> 2) & 0x03030303u) << 2);
        q4[2] = coarse_q2_dev(x2, 2) + (((fw >> 4) & 0x03030303u) << 2);
        q4[3] = coarse_q2_dev(x3, 3) + (((fw >> 6) & 0x03030303u) << 2);
    } else if constexpr (Code == FitqCode::T4) {
        uint32_t wp = rw.w0, wc = rw.w1, fw = rw.w2;
        q4[0] = coarse_q3_dev((wp << 8)  | (wc >> 24), 0) + ((fw & 0x03030303u) << 2);
        q4[1] = coarse_q3_dev((wp << 16) | (wc >> 16), 1) + (((fw >> 2) & 0x03030303u) << 2);
        q4[2] = coarse_q3_dev((wp << 24) | (wc >> 8),  2) + (((fw >> 4) & 0x03030303u) << 2);
        q4[3] = coarse_q3_dev(wc,                      3) + (((fw >> 6) & 0x03030303u) << 2);
    } else if constexpr (Code == FitqCode::T5) {
        // 100% branchless T5 fine bit unpack (eliminates 8-way Wave32 divergence in fine_f3_dev!)
        bool odd = (r & 1) != 0;
        uint32_t wp = rw.w0, wc = rw.w1;
        uint32_t f_w0 = rw.w2, f_w1 = rw.w3, f_w2 = rw.w4;
        uint32_t f_wb = odd ? f_w2 : f_w0;
        uint32_t f0 = f_wb & 0x07070707u;
        uint32_t f1 = (f_wb >> 3) & 0x07070707u;
        uint32_t f2 = odd ? (((f_w0 >> 6) & 0x03030303u) | ((f_w1 >> 4) & 0x04040404u)) : (f_w1 & 0x07070707u);
        uint32_t f3 = odd ? (((f_w1 >> 7) & 0x01010101u) | ((f_w2 >> 5) & 0x06060606u)) : ((f_w1 >> 3) & 0x07070707u);
        q4[0] = (coarse_q3_dev((wp << 8)  | (wc >> 24), 0) << 2) + 7u * f0;
        q4[1] = (coarse_q3_dev((wp << 16) | (wc >> 16), 1) << 2) + 7u * f1;
        q4[2] = (coarse_q3_dev((wp << 24) | (wc >> 8),  2) << 2) + 7u * f2;
        q4[3] = (coarse_q3_dev(wc,                      3) << 2) + 7u * f3;
    } else if constexpr (Code == FitqCode::T6) {
        uint32_t wp = rw.w0, wc = rw.w1, f01 = rw.w2, f23 = rw.w3;
        q4[0] = (coarse_q3_dev((wp << 8)  | (wc >> 24), 0) << 2) + 3u * (f01 & 0x0F0F0F0Fu);
        q4[1] = (coarse_q3_dev((wp << 16) | (wc >> 16), 1) << 2) + 3u * ((f01 >> 4) & 0x0F0F0F0Fu);
        q4[2] = (coarse_q3_dev((wp << 24) | (wc >> 8),  2) << 2) + 3u * (f23 & 0x0F0F0F0Fu);
        q4[3] = (coarse_q3_dev(wc,                      3) << 2) + 3u * ((f23 >> 4) & 0x0F0F0F0Fu);
    }
}

// Fast 4-step row decoder (16 uint8 weights = 4 u32 words) for row r in [0..15] of a 16x16 tile
template <FitqCode Code>
__device__ __forceinline__ void decode_tile_row4_dev(const uint32_t* tw, int r, uint32_t q4[4]) {
    if constexpr (Code == FitqCode::T2P5) {
        int t0 = 4 * r;
        q4[0] = decode_tile_step_dev<Code>(tw, t0 + 0);
        q4[1] = decode_tile_step_dev<Code>(tw, t0 + 1);
        q4[2] = decode_tile_step_dev<Code>(tw, t0 + 2);
        q4[3] = decode_tile_step_dev<Code>(tw, t0 + 3);
    } else {
        auto rw = load_tile_row_words<Code>(tw, r);
        decode_tile_row_words<Code>(rw, r, q4);
    }
}

// ============================================================================
// 3. Unit Test Kernels (WMMA lane mapping + Wave32 DPP FWHT + Tile decode)
// ============================================================================
__global__ void wmma_iu8_test_16x16_kernel(
    const int8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    int32_t* __restrict__ C,
    bool b_is_signed) {
    // Single Wave32 computing C[16,16] = A[16,16] * B[16,16]^T
    // Verify RDNA4 gfx1201 column-distributed accumulator layout:
    //   lane = threadIdx.x % 32, half = lane / 16, col = lane % 16, row = half * 8 + j (j = 0..7)
    int lane = threadIdx.x & 31;
    int half = lane >> 4;
    int idx = lane & 15;

    // A fragment: row = idx, k = half*8 .. half*8+7
    int32x2 va;
    va[0] = *reinterpret_cast<const int32_t*>(A + idx * 16 + half * 8 + 0);
    va[1] = *reinterpret_cast<const int32_t*>(A + idx * 16 + half * 8 + 4);

    // B fragment: B^T row (= B col) = idx, k = half*8 .. half*8+7
    int32x2 vb;
    vb[0] = *reinterpret_cast<const int32_t*>(B + idx * 16 + half * 8 + 0);
    vb[1] = *reinterpret_cast<const int32_t*>(B + idx * 16 + half * 8 + 4);

    int32x8 vc = {0, 0, 0, 0, 0, 0, 0, 0};
    if (b_is_signed) {
        vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va, true, vb, vc, false);
    } else {
        vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va, false, vb, vc, false);
    }

    int col = lane & 15;
    int row_base = (lane >> 4) * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        C[(row_base + j) * 16 + col] = vc[j];
    }
}

__global__ void test_wave32_fwht_reg_kernel(const float* in, float* out, int rot_b) {
    int lane = threadIdx.x & 31;
    float v0 = in[lane + 0];
    float v1 = in[lane + 32];
    float v2 = in[lane + 64];
    float v3 = in[lane + 96];
    wave32_fwht_4vals_reg(v0, v1, v2, v3, lane, rot_b);
    out[lane + 0] = v0;
    out[lane + 32] = v1;
    out[lane + 64] = v2;
    out[lane + 96] = v3;
}

template <FitqCode Code>
__global__ void fitq_decode_rotated_tiles_kernel(
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row,
    float unit,
    int32_t centre256,
    int K_full,
    int N_blk,
    int K_blk,
    float* __restrict__ out_rot) {
    int ti = blockIdx.y;
    int tj = blockIdx.x;
    int r = threadIdx.x; // 0..15
    if (r >= 16) return;
    int nt_k_full = K_full / 16;
    const uint32_t* tw = streams + (static_cast<size_t>(ti) * nt_k_full + tj) * code_tile_words<Code>();
    uint32_t q4[4];
    decode_tile_row4_dev<Code>(tw, r, q4);
    int row = ti * 16 + r;
    float sr = f16_to_f32_dev(s_row[row]);
    float c = static_cast<float>(centre256) * (1.0f / 256.0f);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint32_t w = q4[s];
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            uint8_t q = static_cast<uint8_t>((w >> (8 * v)) & 0xFFu);
            float val = ((static_cast<float>(q) - c) * unit) * sr;
            out_rot[static_cast<size_t>(row) * K_blk + tj * 16 + s * 4 + v] = val;
        }
    }
}

// ============================================================================
// 4. Online Input Rotation R_in(x) + Per-Token INT8 Quantization + sum_a
// ============================================================================
__device__ __forceinline__ float block_reduce_max_f32(float val, float* smem_red) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwaves = blockDim.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor(val, off, 32));
    }
    if (lane == 0) smem_red[wid] = val;
    __syncthreads();
    if (wid == 0) {
        val = (lane < nwaves) ? smem_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor(val, off, 32));
        }
        if (lane == 0) smem_red[0] = val;
    }
    __syncthreads();
    return smem_red[0];
}

__device__ __forceinline__ int32_t block_reduce_sum_i32(int32_t val, int32_t* smem_red) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwaves = blockDim.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor(val, off, 32);
    }
    if (lane == 0) smem_red[wid] = val;
    __syncthreads();
    if (wid == 0) {
        val = (lane < nwaves) ? smem_red[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_xor(val, off, 32);
        }
        if (lane == 0) smem_red[0] = val;
    }
    __syncthreads();
    return smem_red[0];
}

// Zero-spill, zero-LDS 2-pass register FWHT + Quantize for rot_in <= 128, (K & 127) == 0.
// Eliminates global d_scratch_rot VRAM spills for down_proj (K=19968, rot_in=128) and unlocks full CU occupancy!
template <typename InputT>
__global__ __launch_bounds__(512)
void fwht_quant_act_reg128_kernel(
    const InputT* __restrict__ x,
    const uint32_t* __restrict__ in_signs,
    int K,
    int rot_in,
    int8_t* __restrict__ a_out,
    float* __restrict__ scale_out,
    int32_t* __restrict__ sum_a_out) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwaves = nt >> 5;
    int nblks = K >> 7;

    __shared__ float smem_red_f[32];
    __shared__ int32_t smem_red_i[32];

    const InputT* x_row = x + static_cast<size_t>(m) * K;
    int8_t* a_row = a_out + static_cast<size_t>(m) * K;

    auto read_4 = [&](int base, float& v0, float& v1, float& v2, float& v3) {
        if constexpr (sizeof(InputT) == 2) {
            v0 = bf16_to_f32_dev(x_row[base + lane + 0]);
            v1 = bf16_to_f32_dev(x_row[base + lane + 32]);
            v2 = bf16_to_f32_dev(x_row[base + lane + 64]);
            v3 = bf16_to_f32_dev(x_row[base + lane + 96]);
        } else {
            v0 = x_row[base + lane + 0];
            v1 = x_row[base + lane + 32];
            v2 = x_row[base + lane + 64];
            v3 = x_row[base + lane + 96];
        }
        if (rot_in > 1 && in_signs != nullptr) {
            int sb = base >> 5;
            uint32_t s0 = in_signs[sb + 0];
            uint32_t s1 = in_signs[sb + 1];
            uint32_t s2 = in_signs[sb + 2];
            uint32_t s3 = in_signs[sb + 3];
            if ((s0 >> lane) & 1u) v0 = -v0;
            if ((s1 >> lane) & 1u) v1 = -v1;
            if ((s2 >> lane) & 1u) v2 = -v2;
            if ((s3 >> lane) & 1u) v3 = -v3;
        }
    };

    // Pass 1: compute per-token global amax in registers (0 VRAM spill, 0 LDS!)
    float local_max = 0.0f;
    for (int blk = wid; blk < nblks; blk += nwaves) {
        float v0, v1, v2, v3;
        read_4(blk << 7, v0, v1, v2, v3);
        wave32_fwht_4vals_reg(v0, v1, v2, v3, lane, rot_in);
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    float amax = fmaxf(block_reduce_max_f32(local_max, smem_red_f), 1e-8f);
    float inv_scale = 127.0f / amax;

    // Pass 2: re-read BF16/FP32 from L1/L2 cache, quantize to int8, and reduce sum_a
    int32_t local_sum = 0;
    for (int blk = wid; blk < nblks; blk += nwaves) {
        int base = blk << 7;
        float v0, v1, v2, v3;
        read_4(base, v0, v1, v2, v3);
        wave32_fwht_4vals_reg(v0, v1, v2, v3, lane, rot_in);
        int32_t q0 = max(-127, min(127, static_cast<int32_t>(nearbyintf(v0 * inv_scale))));
        int32_t q1 = max(-127, min(127, static_cast<int32_t>(nearbyintf(v1 * inv_scale))));
        int32_t q2 = max(-127, min(127, static_cast<int32_t>(nearbyintf(v2 * inv_scale))));
        int32_t q3 = max(-127, min(127, static_cast<int32_t>(nearbyintf(v3 * inv_scale))));
        a_row[base + lane + 0]  = static_cast<int8_t>(q0);
        a_row[base + lane + 32] = static_cast<int8_t>(q1);
        a_row[base + lane + 64] = static_cast<int8_t>(q2);
        a_row[base + lane + 96] = static_cast<int8_t>(q3);
        local_sum += q0 + q1 + q2 + q3;
    }
    int32_t total_sum = block_reduce_sum_i32(local_sum, smem_red_i);
    if (tid == 0) {
        scale_out[m] = amax * (1.0f / 127.0f);
        sum_a_out[m] = total_sum;
    }
}

// Fast single-block-per-token FWHT + Quantize (uses 128-wide register FWHT for stages 0..6,
// then LDS only for stages s >= 7; zero global VRAM spill even for K > 8192 via 2-pass L2 cache!)
template <typename InputT>
__global__ __launch_bounds__(256)
void fwht_quant_act_kernel(
    const InputT* __restrict__ x,
    const uint32_t* __restrict__ in_signs,
    int K,
    int rot_in,
    int8_t* __restrict__ a_out,
    float* __restrict__ scale_out,
    int32_t* __restrict__ sum_a_out) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwaves = nt >> 5;

    __shared__ float smem_buf[8192]; // 32 KiB LDS
    __shared__ float smem_red_f[16];
    __shared__ int32_t smem_red_i[16];

    const InputT* x_row = x + static_cast<size_t>(m) * K;
    int8_t* a_row = a_out + static_cast<size_t>(m) * K;
    float inv_sqrt_b = (rot_in > 1) ? rsqrtf(static_cast<float>(rot_in)) : 1.0f;

    auto read_signed = [&](int j) -> float {
        float v;
        if constexpr (sizeof(InputT) == 2) {
            v = bf16_to_f32_dev(x_row[j]);
        } else {
            v = x_row[j];
        }
        if (rot_in > 1 && in_signs != nullptr) {
            if ((in_signs[j >> 5] >> (j & 31)) & 1u) v = -v;
        }
        return v;
    };

    auto load_and_fwht_chunk = [&](int base, int csz) {
        int log_b = (rot_in > 1) ? (__ffs(rot_in) - 1) : 0;
        if (rot_in >= 128 && (csz & 127) == 0) {
            // Fuse stages 0..6 (128-wide) completely in Wave32 registers (cuts 2 barriers + 2 LDS passes!)
            int nblks = csz >> 7;
            for (int blk = wid; blk < nblks; blk += nwaves) {
                int j0 = blk << 7;
                int g0 = base + j0;
                float v0, v1, v2, v3;
                if constexpr (sizeof(InputT) == 2) {
                    v0 = bf16_to_f32_dev(x_row[g0 + lane + 0]);
                    v1 = bf16_to_f32_dev(x_row[g0 + lane + 32]);
                    v2 = bf16_to_f32_dev(x_row[g0 + lane + 64]);
                    v3 = bf16_to_f32_dev(x_row[g0 + lane + 96]);
                } else {
                    v0 = x_row[g0 + lane + 0];
                    v1 = x_row[g0 + lane + 32];
                    v2 = x_row[g0 + lane + 64];
                    v3 = x_row[g0 + lane + 96];
                }
                if (in_signs != nullptr) {
                    int sb = g0 >> 5;
                    if ((in_signs[sb + 0] >> lane) & 1u) v0 = -v0;
                    if ((in_signs[sb + 1] >> lane) & 1u) v1 = -v1;
                    if ((in_signs[sb + 2] >> lane) & 1u) v2 = -v2;
                    if ((in_signs[sb + 3] >> lane) & 1u) v3 = -v3;
                }
                wave32_fwht128_unscaled_reg(v0, v1, v2, v3, lane);
                smem_buf[j0 + lane + 0]  = v0;
                smem_buf[j0 + lane + 32] = v1;
                smem_buf[j0 + lane + 64] = v2;
                smem_buf[j0 + lane + 96] = v3;
            }
            __syncthreads();
            int half_c = csz >> 1;
            for (int s = 7; s < log_b; ++s) {
                int len = 1 << s;
                int stride_mask = len - 1;
                for (int pair = tid; pair < half_c; pair += nt) {
                    int idx0 = ((pair & ~stride_mask) << 1) | (pair & stride_mask);
                    int idx1 = idx0 + len;
                    float u = smem_buf[idx0];
                    float v = smem_buf[idx1];
                    smem_buf[idx0] = u + v;
                    smem_buf[idx1] = u - v;
                }
                __syncthreads();
            }
        } else if (rot_in >= 32 && (csz & 31) == 0) {
            for (int base_w = tid - lane; base_w < csz; base_w += nt) {
                int j = base_w + lane;
                float v = read_signed(base + j);
                wave32_fwht32_reg(v, lane);
                smem_buf[j] = v;
            }
            __syncthreads();
            int half_c = csz >> 1;
            for (int s = 5; s < log_b; ++s) {
                int len = 1 << s;
                int stride_mask = len - 1;
                for (int pair = tid; pair < half_c; pair += nt) {
                    int idx0 = ((pair & ~stride_mask) << 1) | (pair & stride_mask);
                    int idx1 = idx0 + len;
                    float u = smem_buf[idx0];
                    float v = smem_buf[idx1];
                    smem_buf[idx0] = u + v;
                    smem_buf[idx1] = u - v;
                }
                __syncthreads();
            }
        } else {
            for (int j = tid; j < csz; j += nt) {
                smem_buf[j] = read_signed(base + j);
            }
            __syncthreads();
            if (rot_in > 1) {
                int half_c = csz >> 1;
                for (int s = 0; s < log_b; ++s) {
                    int len = 1 << s;
                    int stride_mask = len - 1;
                    for (int pair = tid; pair < half_c; pair += nt) {
                        int idx0 = ((pair & ~stride_mask) << 1) | (pair & stride_mask);
                        int idx1 = idx0 + len;
                        float u = smem_buf[idx0];
                        float v = smem_buf[idx1];
                        smem_buf[idx0] = u + v;
                        smem_buf[idx1] = u - v;
                    }
                    __syncthreads();
                }
            }
        }
    };

    if (K <= 8192) {
        load_and_fwht_chunk(0, K);

        float local_max = 0.0f;
        for (int j = tid; j < K; j += nt) {
            float v = smem_buf[j] * inv_sqrt_b;
            smem_buf[j] = v;
            local_max = fmaxf(local_max, fabsf(v));
        }
        float amax = fmaxf(block_reduce_max_f32(local_max, smem_red_f), 1e-8f);
        float inv_scale = 127.0f / amax;

        int32_t local_sum = 0;
        for (int j = tid; j < K; j += nt) {
            int32_t q = static_cast<int32_t>(nearbyintf(smem_buf[j] * inv_scale));
            q = max(-127, min(127, q));
            a_row[j] = static_cast<int8_t>(q);
            local_sum += q;
        }
        int32_t total_sum = block_reduce_sum_i32(local_sum, smem_red_i);
        if (tid == 0) {
            scale_out[m] = amax * (1.0f / 127.0f);
            sum_a_out[m] = total_sum;
        }
    } else {
        // K > 8192 with rot_in > 128 (e.g. fc K=33280, rot_in=512): zero-spill 2-pass L2-cached FWHT!
        int chunk_max = (8192 / rot_in) * rot_in;
        if (chunk_max < rot_in) chunk_max = rot_in;

        // Pass 1: find global per-token amax with 0 global scratch writes
        float local_max = 0.0f;
        for (int base = 0; base < K; base += chunk_max) {
            int csz = min(chunk_max, K - base);
            load_and_fwht_chunk(base, csz);
            for (int j = tid; j < csz; j += nt) {
                local_max = fmaxf(local_max, fabsf(smem_buf[j] * inv_sqrt_b));
            }
            __syncthreads();
        }
        float amax = fmaxf(block_reduce_max_f32(local_max, smem_red_f), 1e-8f);
        float inv_scale = (127.0f / amax) * inv_sqrt_b;

        // Pass 2: re-read BF16/FP32 from L2 cache, quantize directly to a_row
        int32_t local_sum = 0;
        for (int base = 0; base < K; base += chunk_max) {
            int csz = min(chunk_max, K - base);
            load_and_fwht_chunk(base, csz);
            for (int j = tid; j < csz; j += nt) {
                int32_t q = static_cast<int32_t>(nearbyintf(smem_buf[j] * inv_scale));
                q = max(-127, min(127, q));
                a_row[base + j] = static_cast<int8_t>(q);
                local_sum += q;
            }
            __syncthreads();
        }
        int32_t total_sum = block_reduce_sum_i32(local_sum, smem_red_i);
        if (tid == 0) {
            scale_out[m] = amax * (1.0f / 127.0f);
            sum_a_out[m] = total_sum;
        }
    }
}

// ============================================================================
// 5. Fused Sibling Descriptor + Integer-Exact Split-K Epilogue
//    Up to 4 sibling matrices sharing identical QuantizedActA8, Code, K, rot_out.
// ============================================================================
struct FitqSiblingDesc {
    const uint32_t* streams;
    const uint16_t* s_row;
    const uint32_t* out_signs;
    uint16_t* y_bf16;
    float* y_f32;
    int N;
    int blk_offset;
    float unit;
    int32_t centre256;
};

struct FitqSiblingBatch {
    FitqSiblingDesc desc[4];
    int count;
    int total_blk128;
};

__device__ __forceinline__ int find_sibling_idx(const FitqSiblingBatch& batch, int blk128) {
    if (batch.count <= 1) return 0;
    int s = 0;
    if (batch.count > 1 && blk128 >= batch.desc[1].blk_offset) s = 1;
    if (batch.count > 2 && blk128 >= batch.desc[2].blk_offset) s = 2;
    if (batch.count > 3 && blk128 >= batch.desc[3].blk_offset) s = 3;
    return s;
}

// 1-Wave32 (32 threads) integer-exact Split-K reduction + centering + scaling +
// register-level Wave32 DPP inverse FWHT (0 bytes LDS, 0 barriers!)
__global__ __launch_bounds__(32)
void fitq_splitk_reduce_epilogue_kernel(
    FitqSiblingBatch batch,
    int M,
    int rot_out,
    int k_splits,
    const int32_t* __restrict__ partial, // [k_splits, M, total_blk128 * 128]
    const float* __restrict__ d_scale,
    const int32_t* __restrict__ d_sum_a) {
    int blk128 = blockIdx.x;
    int gm = blockIdx.y;
    if (gm >= M) return;
    int lane = threadIdx.x & 31;

    int s = find_sibling_idx(batch, blk128);
    const FitqSiblingDesc& d = batch.desc[s];
    int loc_blk = blk128 - d.blk_offset;
    int base_row = loc_blk * 128;
    int N = d.N;
    size_t n_stride = static_cast<size_t>(batch.total_blk128) * 128;
    size_t split_stride = static_cast<size_t>(M) * n_stride;
    size_t col_base = static_cast<size_t>(gm) * n_stride + static_cast<size_t>(blk128) * 128 + lane;

    int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (int sp = 0; sp < k_splits; ++sp) {
        const int32_t* p = partial + static_cast<size_t>(sp) * split_stride + col_base;
        acc0 += p[0];
        acc1 += p[32];
        acc2 += p[64];
        acc3 += p[96];
    }

    float scale_gm = d_scale[gm];
    int64_t sum_a_c = static_cast<int64_t>(d.centre256) * static_cast<int64_t>(d_sum_a[gm]);

    auto to_ytilde = [&](int idx_in_128, int32_t acc) -> float {
        int r = base_row + idx_in_128;
        if (r >= N) return 0.0f;
        int64_t centered256 = 256LL * static_cast<int64_t>(acc) - sum_a_c;
        float row_mult = (d.unit * f16_to_f32_dev(d.s_row[r])) * (1.0f / 256.0f);
        return static_cast<float>(centered256) * (scale_gm * row_mult);
    };

    float v0 = to_ytilde(lane + 0, acc0);
    float v1 = to_ytilde(lane + 32, acc1);
    float v2 = to_ytilde(lane + 64, acc2);
    float v3 = to_ytilde(lane + 96, acc3);

    if (rot_out > 1) {
        wave32_fwht_4vals_reg(v0, v1, v2, v3, lane, rot_out);
    }

    auto write_out = [&](int idx_in_128, float val) {
        int g_row = base_row + idx_in_128;
        if (g_row < N) {
            if (rot_out > 1 && d.out_signs && ((d.out_signs[g_row >> 5] >> (g_row & 31)) & 1u)) val = -val;
            if (d.y_bf16) d.y_bf16[static_cast<size_t>(gm) * N + g_row] = f32_to_bf16_dev(val);
            if (d.y_f32)  d.y_f32[static_cast<size_t>(gm) * N + g_row] = val;
        }
    };
    write_out(lane + 0, v0);
    write_out(lane + 32, v1);
    write_out(lane + 64, v2);
    write_out(lane + 96, v3);
}

// ============================================================================
// 5b. Fused FITQ A8 GEMV (M = 1) using RDNA4 sudot4 + Register DPP Inverse FWHT
//     Supports 1..4 siblings and optional Split-K (SplitK=true writes int32 partials).
//     Grid: (total_blk128, k_splits), Block: 256 threads (8 waves).
// ============================================================================
template <FitqCode Code, bool SplitK>
__global__ __launch_bounds__(256)
void fitq_gemv_a8_batch_kernel(
    FitqSiblingBatch batch,
    int K,
    int rot_out,
    int k_splits,
    const int8_t* __restrict__ a,
    const float* __restrict__ d_scale,
    const int32_t* __restrict__ d_sum_a,
    int32_t* __restrict__ partial_out) {
    int blk128 = blockIdx.x;
    int split_id = SplitK ? blockIdx.y : 0;
    int s = find_sibling_idx(batch, blk128);
    const FitqSiblingDesc& d = batch.desc[s];
    int loc_blk = blk128 - d.blk_offset;
    int base_row = loc_blk * 128;
    int N = d.N;

    int tid = threadIdx.x;
    int wave = tid >> 5;   // 0..7 -> row-tile inside 128-row block
    int lane = tid & 31;
    int half = lane >> 4;  // 0 or 1 -> K-tile parity
    int r_loc = lane & 15; // 0..15 -> row inside tile

    int ti = loc_blk * 8 + wave;
    int row = base_row + wave * 16 + r_loc;
    int nt_k = K >> 4;
    constexpr int W = code_tile_words<Code>();

    int tj_begin = 0;
    int tj_end = nt_k;
    if constexpr (SplitK) {
        int pairs = nt_k >> 1;
        int pairs_per_split = (pairs + k_splits - 1) / k_splits;
        tj_begin = (split_id * pairs_per_split) * 2;
        tj_end = (split_id + 1 == k_splits) ? nt_k : min(nt_k, ((split_id + 1) * pairs_per_split) * 2);
    }

    int32_t acc = 0;
    if (row < N && tj_begin < tj_end) {
        const uint32_t* row_tiles = d.streams + static_cast<size_t>(ti) * nt_k * W;
        const int32_t* a32 = reinterpret_cast<const int32_t*>(a);
        if constexpr (Code != FitqCode::T2P5) {
            int tj0 = tj_begin + half;
            if (tj0 < tj_end) {
                const uint32_t* tw = row_tiles + static_cast<size_t>(tj0) * W;
                const int32_t* ap = a32 + tj0 * 4;
                TileRowWords<Code> cur_rw = load_tile_row_words<Code>(tw, r_loc);
                int32_t a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];

                for (int tj = tj0; tj < tj_end; tj += 2) {
                    int n_tj = tj + 2;
                    TileRowWords<Code> nxt_rw;
                    int32_t na0 = 0, na1 = 0, na2 = 0, na3 = 0;
                    if (n_tj < tj_end) {
                        const uint32_t* ntw = row_tiles + static_cast<size_t>(n_tj) * W;
                        const int32_t* nap = a32 + n_tj * 4;
                        nxt_rw = load_tile_row_words<Code>(ntw, r_loc);
                        na0 = nap[0]; na1 = nap[1]; na2 = nap[2]; na3 = nap[3];
                    }

                    uint32_t q4[4];
                    decode_tile_row_words<Code>(cur_rw, r_loc, q4);
                    acc = __builtin_amdgcn_sudot4(true, a0, false, static_cast<int32_t>(q4[0]), acc, false);
                    acc = __builtin_amdgcn_sudot4(true, a1, false, static_cast<int32_t>(q4[1]), acc, false);
                    acc = __builtin_amdgcn_sudot4(true, a2, false, static_cast<int32_t>(q4[2]), acc, false);
                    acc = __builtin_amdgcn_sudot4(true, a3, false, static_cast<int32_t>(q4[3]), acc, false);

                    cur_rw = nxt_rw;
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3;
                }
            }
        } else {
            for (int tj = tj_begin + half; tj < tj_end; tj += 2) {
                const uint32_t* tw = row_tiles + static_cast<size_t>(tj) * W;
                uint32_t q4[4];
                decode_tile_row4_dev<Code>(tw, r_loc, q4);
                const int32_t* ap = a32 + tj * 4;
                acc = __builtin_amdgcn_sudot4(true, ap[0], false, static_cast<int32_t>(q4[0]), acc, false);
                acc = __builtin_amdgcn_sudot4(true, ap[1], false, static_cast<int32_t>(q4[1]), acc, false);
                acc = __builtin_amdgcn_sudot4(true, ap[2], false, static_cast<int32_t>(q4[2]), acc, false);
                acc = __builtin_amdgcn_sudot4(true, ap[3], false, static_cast<int32_t>(q4[3]), acc, false);
            }
        }
    }

    // Reduce across the two half-waves
    acc += __shfl_xor(acc, 16, 32);

    if constexpr (SplitK) {
        if (half == 0) {
            size_t n_stride = static_cast<size_t>(batch.total_blk128) * 128;
            partial_out[static_cast<size_t>(split_id) * n_stride + static_cast<size_t>(blk128) * 128 + wave * 16 + r_loc] =
                (row < N) ? acc : 0;
        }
        return;
    }

    float y_tilde = 0.0f;
    if (half == 0 && row < N) {
        int64_t centered256 = 256LL * static_cast<int64_t>(acc) -
                              static_cast<int64_t>(d.centre256) * static_cast<int64_t>(d_sum_a[0]);
        float sr = f16_to_f32_dev(d.s_row[row]);
        float row_mult = (d.unit * sr) * (1.0f / 256.0f);
        y_tilde = static_cast<float>(centered256) * (d_scale[0] * row_mult);
    }

    if (rot_out <= 1) {
        if (half == 0 && row < N) {
            if (d.y_bf16) d.y_bf16[row] = f32_to_bf16_dev(y_tilde);
            if (d.y_f32)  d.y_f32[row] = y_tilde;
        }
        return;
    }

    __shared__ float smem_y[128];
    if (half == 0) {
        smem_y[wave * 16 + r_loc] = y_tilde;
    }
    __syncthreads();

    if (wave == 0) {
        float v0 = smem_y[lane + 0];
        float v1 = smem_y[lane + 32];
        float v2 = smem_y[lane + 64];
        float v3 = smem_y[lane + 96];

        wave32_fwht_4vals_reg(v0, v1, v2, v3, lane, rot_out);

        auto write_out = [&](int idx_in_128, float val) {
            int g_row = base_row + idx_in_128;
            if (g_row < N) {
                if (d.out_signs && ((d.out_signs[g_row >> 5] >> (g_row & 31)) & 1u)) val = -val;
                if (d.y_bf16) d.y_bf16[g_row] = f32_to_bf16_dev(val);
                if (d.y_f32)  d.y_f32[g_row] = val;
            }
        };
        write_out(lane + 0, v0);
        write_out(lane + 32, v1);
        write_out(lane + 64, v2);
        write_out(lane + 96, v3);
    }
}

// ============================================================================
// 6. Fused FITQ A8 WMMA GEMM (M >= 1) using RDNA4 wmma_i32_16x16x16_iu8_w32_gfx12
//    Grid: (total_blk128, ceil(M/16), k_splits), Block: 256 threads (8 waves).
//    Dual-K-tile branchless row4 decode + permlane_xor16 + 2x register prefetch!
//    Supports 1..4 siblings and optional integer-exact Split-K!
// ============================================================================
template <FitqCode Code, bool SplitK>
__global__ __launch_bounds__(256)
void fitq_gemm_wmma_a8_batch_kernel(
    FitqSiblingBatch batch,
    int M,
    int K,
    int rot_out,
    int k_splits,
    const int8_t* __restrict__ a,
    const float* __restrict__ d_scale,
    const int32_t* __restrict__ d_sum_a,
    int32_t* __restrict__ partial_out) {
    int blk128 = blockIdx.x;
    int m_tile = blockIdx.y;
    int split_id = SplitK ? blockIdx.z : 0;
    int m_base = m_tile * 16;

    int s = find_sibling_idx(batch, blk128);
    const FitqSiblingDesc& d = batch.desc[s];
    int loc_blk = blk128 - d.blk_offset;
    int base_row = loc_blk * 128;
    int N = d.N;

    int tid = threadIdx.x;
    int wave = tid >> 5;   // 0..7 -> 16-row N-tile inside 128-row block
    int lane = tid & 31;
    int half = lane >> 4;  // 0 or 1
    int idx = lane & 15;   // 0..15

    int ti = loc_blk * 8 + wave;
    int n_row = base_row + wave * 16 + idx;
    int nt_k = K >> 4;
    constexpr int W = code_tile_words<Code>();

    int tj_begin = 0;
    int tj_end = nt_k;
    if constexpr (SplitK) {
        int pairs = nt_k >> 1;
        int pairs_per_split = (pairs + k_splits - 1) / k_splits;
        tj_begin = (split_id * pairs_per_split) * 2;
        tj_end = (split_id + 1 == k_splits) ? nt_k : min(nt_k, ((split_id + 1) * pairs_per_split) * 2);
    }

    // Double-buffered multi-K LDS staging for A: 16 rows x 256 cols (64 int32/row = 4 KiB/buffer),
    // aliased with epilogue smem.y[16][128] (8 KiB) so total LDS is only 8 KiB!
    constexpr int K_STAGE = 16;
    __shared__ union {
        int32_t a[2][16 * 64]; // 8 KiB
        float y[16][128];      // 8 KiB
    } smem;

    int m_load = tid >> 4;          // 0..15
    int c_base = (tid & 15) * 4;    // 0, 4, ..., 60 (4 int32 = 1 K-tile per thread)
    int gm_load = m_base + m_load;
    bool valid_m_load = (gm_load < M);
    const int32_t* a_row_ptr = valid_m_load
        ? reinterpret_cast<const int32_t*>(a + static_cast<size_t>(gm_load) * K)
        : nullptr;
    int tj_end4 = tj_end * 4;

    // Preload stage 0 into smem.a[0]
    if (tj_begin < tj_end) {
        int col = tj_begin * 4 + c_base;
        int32_t* dst = &smem.a[0][m_load * 64 + c_base];
        if (valid_m_load && col < tj_end4) {
            dst[0] = a_row_ptr[col + 0];
            dst[1] = a_row_ptr[col + 1];
            dst[2] = a_row_ptr[col + 2];
            dst[3] = a_row_ptr[col + 3];
        } else {
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
        }
    }
    __syncthreads();

    int32x8 vc = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* row_tiles = d.streams + static_cast<size_t>(ti) * nt_k * W;
    bool valid_tile = (base_row + wave * 16 < N);

    for (int st = 0, tj_base = tj_begin; tj_base < tj_end; ++st, tj_base += K_STAGE) {
        int cur = st & 1;
        int nxt = cur ^ 1;
        int next_tj_base = tj_base + K_STAGE;

        int32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        if (next_tj_base < tj_end && valid_m_load) {
            int col = next_tj_base * 4 + c_base;
            if (col < tj_end4) {
                r0 = a_row_ptr[col + 0];
                r1 = a_row_ptr[col + 1];
                r2 = a_row_ptr[col + 2];
                r3 = a_row_ptr[col + 3];
            }
        }

        int s_lim = min(K_STAGE, tj_end - tj_base);
        int s_even = s_lim & ~1;
        const int32_t* a_lds_row = &smem.a[cur][idx * 64 + half * 2];

        if constexpr (Code != FitqCode::T2P5) {
            TileRowWords<Code> cur_rw;
            if (s_even > 0 && valid_tile) {
                cur_rw = load_tile_row_words<Code>(row_tiles + static_cast<size_t>(tj_base + half) * W, idx);
            }
            for (int st_i = 0; st_i < s_even; st_i += 2) {
                TileRowWords<Code> nxt_rw;
                if (st_i + 2 < s_even && valid_tile) {
                    nxt_rw = load_tile_row_words<Code>(row_tiles + static_cast<size_t>(tj_base + st_i + 2 + half) * W, idx);
                }

                int32x2 va0 = {a_lds_row[st_i * 4 + 0], a_lds_row[st_i * 4 + 1]};
                int32x2 va1 = {a_lds_row[(st_i + 1) * 4 + 0], a_lds_row[(st_i + 1) * 4 + 1]};

                int32x2 vb0 = {0, 0}, vb1 = {0, 0};
                if (valid_tile) {
                    uint32_t q4[4];
                    decode_tile_row_words<Code>(cur_rw, idx, q4);
                    int32_t send0 = (half == 0) ? static_cast<int32_t>(q4[2]) : static_cast<int32_t>(q4[0]);
                    int32_t send1 = (half == 0) ? static_cast<int32_t>(q4[3]) : static_cast<int32_t>(q4[1]);
                    int32_t recv0 = permlane_xor16_i32(send0);
                    int32_t recv1 = permlane_xor16_i32(send1);
                    vb0[0] = (half == 0) ? static_cast<int32_t>(q4[0]) : recv0;
                    vb0[1] = (half == 0) ? static_cast<int32_t>(q4[1]) : recv1;
                    vb1[0] = (half == 0) ? recv0 : static_cast<int32_t>(q4[2]);
                    vb1[1] = (half == 0) ? recv1 : static_cast<int32_t>(q4[3]);
                }
                vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va0, false, vb0, vc, false);
                vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va1, false, vb1, vc, false);
                cur_rw = nxt_rw;
            }
        } else {
            for (int st_i = 0; st_i < s_even; st_i += 2) {
                int32x2 va0 = {a_lds_row[st_i * 4 + 0], a_lds_row[st_i * 4 + 1]};
                int32x2 va1 = {a_lds_row[(st_i + 1) * 4 + 0], a_lds_row[(st_i + 1) * 4 + 1]};
                int32x2 vb0 = {0, 0}, vb1 = {0, 0};
                if (valid_tile) {
                    uint32_t q4[4];
                    decode_tile_row4_dev<Code>(row_tiles + static_cast<size_t>(tj_base + st_i + half) * W, idx, q4);
                    int32_t send0 = (half == 0) ? static_cast<int32_t>(q4[2]) : static_cast<int32_t>(q4[0]);
                    int32_t send1 = (half == 0) ? static_cast<int32_t>(q4[3]) : static_cast<int32_t>(q4[1]);
                    int32_t recv0 = permlane_xor16_i32(send0);
                    int32_t recv1 = permlane_xor16_i32(send1);
                    vb0[0] = (half == 0) ? static_cast<int32_t>(q4[0]) : recv0;
                    vb0[1] = (half == 0) ? static_cast<int32_t>(q4[1]) : recv1;
                    vb1[0] = (half == 0) ? recv0 : static_cast<int32_t>(q4[2]);
                    vb1[1] = (half == 0) ? recv1 : static_cast<int32_t>(q4[3]);
                }
                vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va0, false, vb0, vc, false);
                vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va1, false, vb1, vc, false);
            }
        }

        if (s_even < s_lim) {
            int st_i = s_even;
            int32x2 va = {a_lds_row[st_i * 4 + 0], a_lds_row[st_i * 4 + 1]};
            int32x2 vb = {0, 0};
            if (valid_tile) {
                const uint32_t* tw = row_tiles + static_cast<size_t>(tj_base + st_i) * W;
                int step0 = 4 * idx + 2 * half;
                vb[0] = static_cast<int32_t>(decode_tile_step_dev<Code>(tw, step0));
                vb[1] = static_cast<int32_t>(decode_tile_step_dev<Code>(tw, step0 + 1));
            }
            vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va, false, vb, vc, false);
        }

        if (next_tj_base < tj_end) {
            int32_t* dst = &smem.a[nxt][m_load * 64 + c_base];
            dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
            __syncthreads();
        }
    }

    if constexpr (SplitK) {
        size_t n_stride = static_cast<size_t>(batch.total_blk128) * 128;
        size_t split_base = static_cast<size_t>(split_id) * M * n_stride;
        size_t col = static_cast<size_t>(blk128) * 128 + wave * 16 + idx;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int gm = m_base + half * 8 + j;
            if (gm < M) {
                partial_out[split_base + static_cast<size_t>(gm) * n_stride + col] = (n_row < N) ? vc[j] : 0;
            }
        }
        return;
    }

    // Epilogue: vc[j] corresponds to (m = m_base + half*8 + j, n = base_row + wave*16 + idx)
    float sr = (n_row < N) ? f16_to_f32_dev(d.s_row[n_row]) : 0.0f;
    float row_mult = d.unit * sr * (1.0f / 256.0f);

    if (rot_out <= 1) {
        if (n_row < N) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int gm = m_base + half * 8 + j;
                if (gm < M) {
                    int64_t centered256 = 256LL * static_cast<int64_t>(vc[j]) -
                                          static_cast<int64_t>(d.centre256) * static_cast<int64_t>(d_sum_a[gm]);
                    float val = static_cast<float>(centered256) * (d_scale[gm] * row_mult);
                    if (d.y_bf16) d.y_bf16[static_cast<size_t>(gm) * N + n_row] = f32_to_bf16_dev(val);
                    if (d.y_f32)  d.y_f32[static_cast<size_t>(gm) * N + n_row] = val;
                }
            }
        }
        return;
    }

    __syncthreads();

    int n_loc = wave * 16 + idx;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int m_loc = half * 8 + j;
        int gm = m_base + m_loc;
        float val = 0.0f;
        if (gm < M && n_row < N) {
            int64_t centered256 = 256LL * static_cast<int64_t>(vc[j]) -
                                  static_cast<int64_t>(d.centre256) * static_cast<int64_t>(d_sum_a[gm]);
            val = static_cast<float>(centered256) * (d_scale[gm] * row_mult);
        }
        smem.y[m_loc][n_loc] = val;
    }
    __syncthreads();

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int m_loc = wave * 2 + sub;
        int gm = m_base + m_loc;
        if (gm < M) {
            float v0 = smem.y[m_loc][lane + 0];
            float v1 = smem.y[m_loc][lane + 32];
            float v2 = smem.y[m_loc][lane + 64];
            float v3 = smem.y[m_loc][lane + 96];

            wave32_fwht_4vals_reg(v0, v1, v2, v3, lane, rot_out);

            auto write_m = [&](int idx_in_128, float val) {
                int g_row = base_row + idx_in_128;
                if (g_row < N) {
                    if (d.out_signs && ((d.out_signs[g_row >> 5] >> (g_row & 31)) & 1u)) val = -val;
                    if (d.y_bf16) d.y_bf16[static_cast<size_t>(gm) * N + g_row] = f32_to_bf16_dev(val);
                    if (d.y_f32)  d.y_f32[static_cast<size_t>(gm) * N + g_row] = val;
                }
            };
            write_m(lane + 0, v0);
            write_m(lane + 32, v1);
            write_m(lane + 64, v2);
            write_m(lane + 96, v3);
        }
    }
}

// ============================================================================
// 6b. High-Throughput Prefill FITQ A8 WMMA GEMM (M >= 32): M_BLOCK = 64, K_STAGE = 8!
//     - Dual-K-tile branchless row4 decode + permlane_xor16 + 2x register prefetch
//     - Reuses (vb0, vb1) across all 4 M-tiles (8 WMMAs per single row4 decode!)
//     - Aliased smem.a (16 KiB) / smem.y (8 KiB) -> total LDS <= 16 KiB (high occupancy!)
//     - Supports 1..4 fused sibling matrices in a single launch!
//     Grid: (total_blk128, ceil(M/64)), Block: 256 threads (8 waves).
// ============================================================================
template <FitqCode Code>
__global__ __launch_bounds__(256)
void fitq_gemm_wmma_a8_m64_batch_kernel(
    FitqSiblingBatch batch,
    int M,
    int K,
    int rot_out,
    const int8_t* __restrict__ a,
    const float* __restrict__ d_scale,
    const int32_t* __restrict__ d_sum_a) {
    int blk128 = blockIdx.x;
    int m_base = blockIdx.y * 64;

    int s = find_sibling_idx(batch, blk128);
    const FitqSiblingDesc& d = batch.desc[s];
    int loc_blk = blk128 - d.blk_offset;
    int base_row = loc_blk * 128;
    int N = d.N;

    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int half = lane >> 4;
    int idx = lane & 15;

    int ti = loc_blk * 8 + wave;
    int n_row = base_row + wave * 16 + idx;
    int nt_k = K >> 4;
    int nt_k4 = nt_k * 4;
    constexpr int W = code_tile_words<Code>();

    // Double-buffered K_STAGE=8 LDS for 64x128 A tile (2 * 64 * 32 int32 = 16 KiB),
    // aliased with chunked 16-row epilogue smem.y[16][128] (8 KiB) -> 16 KiB total LDS!
    constexpr int K_STAGE = 8;
    __shared__ union {
        int32_t a[2][64 * 32]; // 16 KiB
        float y[16][128];      // 8 KiB
    } smem;

    int m_load = tid >> 2;          // 0..63
    int c_base = (tid & 3) * 8;     // 0, 8, 16, 24 (8 int32 = 2 K-tiles per thread)
    int gm_load = m_base + m_load;
    bool valid_m_load = (gm_load < M);
    const int32_t* a_row_ptr = valid_m_load
        ? reinterpret_cast<const int32_t*>(a + static_cast<size_t>(gm_load) * K)
        : nullptr;

    auto load_a_stage = [&](int tj_b, int32_t reg[8]) {
        int col = tj_b * 4 + c_base;
        if (valid_m_load && col + 7 < nt_k4) {
            int4 v0 = *reinterpret_cast<const int4*>(a_row_ptr + col);
            int4 v1 = *reinterpret_cast<const int4*>(a_row_ptr + col + 4);
            reg[0] = v0.x; reg[1] = v0.y; reg[2] = v0.z; reg[3] = v0.w;
            reg[4] = v1.x; reg[5] = v1.y; reg[6] = v1.z; reg[7] = v1.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                reg[i] = (valid_m_load && col + i < nt_k4) ? a_row_ptr[col + i] : 0;
            }
        }
    };

    {
        int32_t init_r[8];
        load_a_stage(0, init_r);
        int32_t* dst = &smem.a[0][m_load * 32 + c_base];
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = init_r[i];
    }
    __syncthreads();

    int32x8 vc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    int32x8 vc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    int32x8 vc2 = {0, 0, 0, 0, 0, 0, 0, 0};
    int32x8 vc3 = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* row_tiles = d.streams + static_cast<size_t>(ti) * nt_k * W;
    bool valid_tile = (base_row + wave * 16 < N);

    for (int st = 0, tj_base = 0; tj_base < nt_k; ++st, tj_base += K_STAGE) {
        int cur = st & 1;
        int nxt = cur ^ 1;
        int next_tj_base = tj_base + K_STAGE;

        int32_t next_r[8];
        if (next_tj_base < nt_k) {
            load_a_stage(next_tj_base, next_r);
        }

        int s_lim = min(K_STAGE, nt_k - tj_base);
        int s_even = s_lim & ~1;
        const int32_t* a0_row = &smem.a[cur][(0  + idx) * 32 + half * 2];
        const int32_t* a1_row = &smem.a[cur][(16 + idx) * 32 + half * 2];
        const int32_t* a2_row = &smem.a[cur][(32 + idx) * 32 + half * 2];
        const int32_t* a3_row = &smem.a[cur][(48 + idx) * 32 + half * 2];

        if constexpr (Code != FitqCode::T2P5) {
            TileRowWords<Code> cur_rw;
            if (s_even > 0 && valid_tile) {
                cur_rw = load_tile_row_words<Code>(row_tiles + static_cast<size_t>(tj_base + half) * W, idx);
            }
            for (int st_i = 0; st_i < s_even; st_i += 2) {
                TileRowWords<Code> nxt_rw;
                if (st_i + 2 < s_even && valid_tile) {
                    nxt_rw = load_tile_row_words<Code>(row_tiles + static_cast<size_t>(tj_base + st_i + 2 + half) * W, idx);
                }

                int32x2 vb0 = {0, 0}, vb1 = {0, 0};
                if (valid_tile) {
                    uint32_t q4[4];
                    decode_tile_row_words<Code>(cur_rw, idx, q4);
                    int32_t send0 = (half == 0) ? static_cast<int32_t>(q4[2]) : static_cast<int32_t>(q4[0]);
                    int32_t send1 = (half == 0) ? static_cast<int32_t>(q4[3]) : static_cast<int32_t>(q4[1]);
                    int32_t recv0 = permlane_xor16_i32(send0);
                    int32_t recv1 = permlane_xor16_i32(send1);
                    vb0[0] = (half == 0) ? static_cast<int32_t>(q4[0]) : recv0;
                    vb0[1] = (half == 0) ? static_cast<int32_t>(q4[1]) : recv1;
                    vb1[0] = (half == 0) ? recv0 : static_cast<int32_t>(q4[2]);
                    vb1[1] = (half == 0) ? recv1 : static_cast<int32_t>(q4[3]);
                }

                int o0 = st_i * 4;
                int o1 = o0 + 4;
                vc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a0_row[o0], a0_row[o0 + 1]}, false, vb0, vc0, false);
                vc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a1_row[o0], a1_row[o0 + 1]}, false, vb0, vc1, false);
                vc2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a2_row[o0], a2_row[o0 + 1]}, false, vb0, vc2, false);
                vc3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a3_row[o0], a3_row[o0 + 1]}, false, vb0, vc3, false);

                vc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a0_row[o1], a0_row[o1 + 1]}, false, vb1, vc0, false);
                vc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a1_row[o1], a1_row[o1 + 1]}, false, vb1, vc1, false);
                vc2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a2_row[o1], a2_row[o1 + 1]}, false, vb1, vc2, false);
                vc3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a3_row[o1], a3_row[o1 + 1]}, false, vb1, vc3, false);

                cur_rw = nxt_rw;
            }
        } else {
            for (int st_i = 0; st_i < s_even; st_i += 2) {
                int32x2 vb0 = {0, 0}, vb1 = {0, 0};
                if (valid_tile) {
                    uint32_t q4[4];
                    decode_tile_row4_dev<Code>(row_tiles + static_cast<size_t>(tj_base + st_i + half) * W, idx, q4);
                    int32_t send0 = (half == 0) ? static_cast<int32_t>(q4[2]) : static_cast<int32_t>(q4[0]);
                    int32_t send1 = (half == 0) ? static_cast<int32_t>(q4[3]) : static_cast<int32_t>(q4[1]);
                    int32_t recv0 = permlane_xor16_i32(send0);
                    int32_t recv1 = permlane_xor16_i32(send1);
                    vb0[0] = (half == 0) ? static_cast<int32_t>(q4[0]) : recv0;
                    vb0[1] = (half == 0) ? static_cast<int32_t>(q4[1]) : recv1;
                    vb1[0] = (half == 0) ? recv0 : static_cast<int32_t>(q4[2]);
                    vb1[1] = (half == 0) ? recv1 : static_cast<int32_t>(q4[3]);
                }
                int o0 = st_i * 4;
                int o1 = o0 + 4;
                vc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a0_row[o0], a0_row[o0 + 1]}, false, vb0, vc0, false);
                vc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a1_row[o0], a1_row[o0 + 1]}, false, vb0, vc1, false);
                vc2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a2_row[o0], a2_row[o0 + 1]}, false, vb0, vc2, false);
                vc3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a3_row[o0], a3_row[o0 + 1]}, false, vb0, vc3, false);

                vc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a0_row[o1], a0_row[o1 + 1]}, false, vb1, vc0, false);
                vc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a1_row[o1], a1_row[o1 + 1]}, false, vb1, vc1, false);
                vc2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a2_row[o1], a2_row[o1 + 1]}, false, vb1, vc2, false);
                vc3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a3_row[o1], a3_row[o1 + 1]}, false, vb1, vc3, false);
            }
        }

        if (s_even < s_lim) {
            int st_i = s_even;
            int32x2 vb = {0, 0};
            if (valid_tile) {
                const uint32_t* tw = row_tiles + static_cast<size_t>(tj_base + st_i) * W;
                int step0 = 4 * idx + 2 * half;
                vb[0] = static_cast<int32_t>(decode_tile_step_dev<Code>(tw, step0));
                vb[1] = static_cast<int32_t>(decode_tile_step_dev<Code>(tw, step0 + 1));
            }
            int o0 = st_i * 4;
            vc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a0_row[o0], a0_row[o0 + 1]}, false, vb, vc0, false);
            vc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a1_row[o0], a1_row[o0 + 1]}, false, vb, vc1, false);
            vc2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a2_row[o0], a2_row[o0 + 1]}, false, vb, vc2, false);
            vc3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, int32x2{a3_row[o0], a3_row[o0 + 1]}, false, vb, vc3, false);
        }

        if (next_tj_base < nt_k) {
            int32_t* dst = &smem.a[nxt][m_load * 32 + c_base];
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = next_r[i];
            __syncthreads();
        }
    }

    float sr = (n_row < N) ? f16_to_f32_dev(d.s_row[n_row]) : 0.0f;
    float row_mult = d.unit * sr * (1.0f / 256.0f);
    int32x8 vcs[4] = {vc0, vc1, vc2, vc3};

    if (rot_out <= 1) {
        if (n_row < N) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int gm = m_base + u * 16 + half * 8 + j;
                    if (gm < M) {
                        int64_t centered256 = 256LL * static_cast<int64_t>(vcs[u][j]) -
                                              static_cast<int64_t>(d.centre256) * static_cast<int64_t>(d_sum_a[gm]);
                        float val = static_cast<float>(centered256) * (d_scale[gm] * row_mult);
                        if (d.y_bf16) d.y_bf16[static_cast<size_t>(gm) * N + n_row] = f32_to_bf16_dev(val);
                        if (d.y_f32)  d.y_f32[static_cast<size_t>(gm) * N + n_row] = val;
                    }
                }
            }
        }
        return;
    }

    // Ensure all waves finished reading smem.a before aliasing smem.y!
    __syncthreads();

    int n_loc = wave * 16 + idx;
    for (int u = 0; u < 4; ++u) {
        int mu_base = m_base + u * 16;
        if (mu_base >= M) break;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int m_loc = half * 8 + j;
            int gm = mu_base + m_loc;
            float val = 0.0f;
            if (gm < M && n_row < N) {
                int64_t centered256 = 256LL * static_cast<int64_t>(vcs[u][j]) -
                                      static_cast<int64_t>(d.centre256) * static_cast<int64_t>(d_sum_a[gm]);
                val = static_cast<float>(centered256) * (d_scale[gm] * row_mult);
            }
            smem.y[m_loc][n_loc] = val;
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int m_loc = wave * 2 + sub;
            int gm = mu_base + m_loc;
            if (gm < M) {
                float v0 = smem.y[m_loc][lane + 0];
                float v1 = smem.y[m_loc][lane + 32];
                float v2 = smem.y[m_loc][lane + 64];
                float v3 = smem.y[m_loc][lane + 96];
                wave32_fwht_4vals_reg(v0, v1, v2, v3, lane, rot_out);
                auto write_m = [&](int idx_in_128, float val) {
                    int g_row = base_row + idx_in_128;
                    if (g_row < N) {
                        if (d.out_signs && ((d.out_signs[g_row >> 5] >> (g_row & 31)) & 1u)) val = -val;
                        if (d.y_bf16) d.y_bf16[static_cast<size_t>(gm) * N + g_row] = f32_to_bf16_dev(val);
                        if (d.y_f32)  d.y_f32[static_cast<size_t>(gm) * N + g_row] = val;
                    }
                };
                write_m(lane + 0, v0);
                write_m(lane + 32, v1);
                write_m(lane + 64, v2);
                write_m(lane + 96, v3);
            }
        }
        if (u + 1 < 4) {
            __syncthreads();
        }
    }
}

// ============================================================================
// 6c. Path B Prefill: Streaming Coalesced FITQ Unpack (q^0x80 -> int8_t) +
//     hipBLASLt 1.5.0 gfx1201 INT8 TN (I8xI8 -> I32) + 0-LDS Register FWHT Epilogue
// ============================================================================
template <FitqCode Code>
__global__ __launch_bounds__(128)
void fitq_unpack_to_i8_kernel(
    const uint32_t* __restrict__ streams,
    int n0_tile,
    int nc_tiles,
    int nt_k,
    int8_t* __restrict__ w_i8_out) {
    // Grid: ((nt_k + 7) / 8, nc_tiles), Block: 128 threads (8 half-waves x 16 rows)
    int kt_blk = blockIdx.x;
    int ti_loc = blockIdx.y;
    if (ti_loc >= nc_tiles) return;

    int tid = threadIdx.x;
    int kt = tid >> 4;  // 0..7
    int r = tid & 15;   // 0..15
    int tj = kt_blk * 8 + kt;
    int ti = n0_tile + ti_loc;
    constexpr int W = code_tile_words<Code>();

    __shared__ uint4 smem_t[16][9]; // padded stride eliminates 16-way LDS bank conflicts on transpose!
    if (tj < nt_k) {
        const uint32_t* tw = streams + (static_cast<size_t>(ti) * nt_k + tj) * W;
        uint32_t q4[4];
        decode_tile_row4_dev<Code>(tw, r, q4);
        smem_t[r][kt] = make_uint4(q4[0] ^ 0x80808080u, q4[1] ^ 0x80808080u,
                                   q4[2] ^ 0x80808080u, q4[3] ^ 0x80808080u);
    }
    __syncthreads();

    int r_out = tid >> 3;   // 0..15
    int kt_out = tid & 7;   // 0..7 (8 consecutive uint4 = 128B coalesced store!)
    int tj_out = kt_blk * 8 + kt_out;
    if (tj_out < nt_k) {
        size_t row_off = static_cast<size_t>(ti_loc * 16 + r_out) * static_cast<size_t>(nt_k);
        reinterpret_cast<uint4*>(w_i8_out)[row_off + tj_out] = smem_t[r_out][kt_out];
    }
}

// 4-Wave32 (128 threads = 4 rows of M per block) integer-exact epilogue for hipBLASLt I8xI8->I32 output:
// 256 * sum(a * q) - centre256 * sum_a = 256 * c_signed + (32768 - centre256) * sum_a!
__global__ __launch_bounds__(128)
void fitq_i32_epilogue_kernel(
    const int32_t* __restrict__ c_i32, // [M, nc] row-major (signed dot products)
    const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    const float* __restrict__ d_scale,
    const int32_t* __restrict__ d_sum_a,
    int M,
    int N_full,
    int n0,
    int nc,
    int rot_out,
    float unit,
    int32_t centre256,
    uint16_t* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint16_t* __restrict__ swiglu_gate_inplace) {
    int blk128 = blockIdx.x;
    int wave = threadIdx.x >> 5;
    int gm = blockIdx.y * 4 + wave;
    if (gm >= M) return;
    int lane = threadIdx.x & 31;
    int loc_base = blk128 * 128;
    int g_base = n0 + loc_base;

    const int32_t* crow = c_i32 + static_cast<size_t>(gm) * nc + loc_base + lane;
    float scale_gm = d_scale[gm];
    int64_t bias_c = static_cast<int64_t>(32768 - centre256) * static_cast<int64_t>(d_sum_a[gm]);

    auto to_ytilde = [&](int idx_in_128, int32_t c_val) -> float {
        int loc = loc_base + idx_in_128;
        int gr = g_base + idx_in_128;
        if (loc >= nc || gr >= N_full) return 0.0f;
        int64_t centered256 = 256LL * static_cast<int64_t>(c_val) + bias_c;
        float row_mult = unit * f16_to_f32_dev(s_row[gr]) * (1.0f / 256.0f);
        return static_cast<float>(centered256) * (scale_gm * row_mult);
    };

    float v0 = to_ytilde(lane + 0,  (loc_base + lane + 0  < nc) ? crow[0]  : 0);
    float v1 = to_ytilde(lane + 32, (loc_base + lane + 32 < nc) ? crow[32] : 0);
    float v2 = to_ytilde(lane + 64, (loc_base + lane + 64 < nc) ? crow[64] : 0);
    float v3 = to_ytilde(lane + 96, (loc_base + lane + 96 < nc) ? crow[96] : 0);

    if (rot_out > 1) {
        wave32_fwht_4vals_reg(v0, v1, v2, v3, lane, rot_out);
    }

    auto write_out = [&](int idx_in_128, float val) {
        int loc = loc_base + idx_in_128;
        int gr = g_base + idx_in_128;
        if (loc < nc && gr < N_full) {
            if (rot_out > 1 && out_signs && ((out_signs[gr >> 5] >> (gr & 31)) & 1u)) val = -val;
            size_t out_idx = static_cast<size_t>(gm) * N_full + gr;
            if (swiglu_gate_inplace) {
                float g = bf16_to_f32_dev(swiglu_gate_inplace[out_idx]);
                float u = bf16_to_f32_dev(f32_to_bf16_dev(val));
                float silu = g / (1.0f + expf(-g));
                float res = bf16_to_f32_dev(f32_to_bf16_dev(silu)) * u;
                swiglu_gate_inplace[out_idx] = f32_to_bf16_dev(res);
            } else {
                if (y_bf16) y_bf16[out_idx] = f32_to_bf16_dev(val);
                if (y_f32)  y_f32[out_idx] = val;
            }
        }
    };
    write_out(lane + 0, v0);
    write_out(lane + 32, v1);
    write_out(lane + 64, v2);
    write_out(lane + 96, v3);
}

struct HipBlasLtInt8Engine {
    std::mutex mu;
    hipblasLtHandle_t handle = nullptr;
    bool initialized = false;
    bool available = false;

    struct CachedPlan {
        hipblasLtMatmulDesc_t op_desc = nullptr;
        hipblasLtMatrixLayout_t a_desc = nullptr;
        hipblasLtMatrixLayout_t b_desc = nullptr;
        hipblasLtMatrixLayout_t c_desc = nullptr;
        hipblasLtMatmulAlgo_t algo{};
        bool use_f32_scale = false;
        bool valid = false;
    };
    std::unordered_map<uint64_t, CachedPlan> plans;

    void ensure_init() {
        if (initialized) return;
        initialized = true;
        if (hipblasLtCreate(&handle) == HIPBLAS_STATUS_SUCCESS) {
            available = true;
        }
    }

    ~HipBlasLtInt8Engine() {
        for (auto& kv : plans) {
            auto& p = kv.second;
            if (p.op_desc) (void)hipblasLtMatmulDescDestroy(p.op_desc);
            if (p.a_desc)  (void)hipblasLtMatrixLayoutDestroy(p.a_desc);
            if (p.b_desc)  (void)hipblasLtMatrixLayoutDestroy(p.b_desc);
            if (p.c_desc)  (void)hipblasLtMatrixLayoutDestroy(p.c_desc);
        }
        plans.clear();
        if (handle) { (void)hipblasLtDestroy(handle); handle = nullptr; }
    }

    CachedPlan* get_plan(int nc, int M, int K, size_t max_ws) {
        ensure_init();
        if (!available) return nullptr;
        uint64_t key = (static_cast<uint64_t>(nc) << 40) | (static_cast<uint64_t>(M) << 20) | static_cast<uint64_t>(K);
        auto it = plans.find(key);
        if (it != plans.end()) return it->second.valid ? &it->second : nullptr;

        CachedPlan plan;
        auto try_build = [&](hipDataType scale_t, bool is_f32) -> bool {
            hipblasLtMatmulDesc_t od = nullptr;
            hipblasLtMatrixLayout_t ad = nullptr, bd = nullptr, cd = nullptr;
            hipblasLtMatmulPreference_t pref = nullptr;
            hipblasOperation_t opA = HIPBLAS_OP_T, opB = HIPBLAS_OP_N;
            if (hipblasLtMatmulDescCreate(&od, HIPBLAS_COMPUTE_32I, scale_t) != HIPBLAS_STATUS_SUCCESS) return false;
            hipblasLtMatmulDescSetAttribute(od, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
            hipblasLtMatmulDescSetAttribute(od, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
            if (hipblasLtMatrixLayoutCreate(&ad, HIP_R_8I, K, nc, K) != HIPBLAS_STATUS_SUCCESS ||
                hipblasLtMatrixLayoutCreate(&bd, HIP_R_8I, K, M, K) != HIPBLAS_STATUS_SUCCESS ||
                hipblasLtMatrixLayoutCreate(&cd, HIP_R_32I, nc, M, nc) != HIPBLAS_STATUS_SUCCESS ||
                hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) {
                if (od) (void)hipblasLtMatmulDescDestroy(od);
                if (ad) (void)hipblasLtMatrixLayoutDestroy(ad);
                if (bd) (void)hipblasLtMatrixLayoutDestroy(bd);
                if (cd) (void)hipblasLtMatrixLayoutDestroy(cd);
                if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
                return false;
            }
            hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
            hipblasLtMatmulHeuristicResult_t res{};
            int ret_cnt = 0;
            hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(handle, od, ad, bd, cd, cd, pref, 1, &res, &ret_cnt);
            (void)hipblasLtMatmulPreferenceDestroy(pref);
            if (st != HIPBLAS_STATUS_SUCCESS || ret_cnt <= 0 || res.state != HIPBLAS_STATUS_SUCCESS) {
                (void)hipblasLtMatmulDescDestroy(od);
                (void)hipblasLtMatrixLayoutDestroy(ad);
                (void)hipblasLtMatrixLayoutDestroy(bd);
                (void)hipblasLtMatrixLayoutDestroy(cd);
                return false;
            }
            plan.op_desc = od; plan.a_desc = ad; plan.b_desc = bd; plan.c_desc = cd;
            plan.algo = res.algo;
            plan.use_f32_scale = is_f32;
            plan.valid = true;
            return true;
        };

        if (!try_build(HIP_R_32I, false)) {
            (void)try_build(HIP_R_32F, true);
        }
        auto [ins_it, _] = plans.emplace(key, plan);
        return ins_it->second.valid ? &ins_it->second : nullptr;
    }

    bool run_gemm_tn_i8_i32(int nc, int M, int K,
                            const int8_t* d_w_i8, const int8_t* d_a_i8, int32_t* d_c_i32,
                            void* d_ws, size_t ws_bytes, hipStream_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        CachedPlan* plan = get_plan(nc, M, K, ws_bytes);
        if (!plan) return false;
        hipblasStatus_t st;
        if (plan->use_f32_scale) {
            float alpha = 1.0f, beta = 0.0f;
            st = hipblasLtMatmul(handle, plan->op_desc, &alpha, d_w_i8, plan->a_desc,
                                 d_a_i8, plan->b_desc, &beta, d_c_i32, plan->c_desc,
                                 d_c_i32, plan->c_desc, &plan->algo, d_ws, ws_bytes, stream);
        } else {
            int32_t alpha = 1, beta = 0;
            st = hipblasLtMatmul(handle, plan->op_desc, &alpha, d_w_i8, plan->a_desc,
                                 d_a_i8, plan->b_desc, &beta, d_c_i32, plan->c_desc,
                                 d_c_i32, plan->c_desc, &plan->algo, d_ws, ws_bytes, stream);
        }
        return st == HIPBLAS_STATUS_SUCCESS;
    }
};

static HipBlasLtInt8Engine& lt_engine() {
    static HipBlasLtInt8Engine eng;
    return eng;
}

static bool use_hipblaslt_prefill() {
    static int mode = -1;
    if (mode < 0) {
        const char* env = std::getenv("GLIMMER_PREFILL_ENGINE");
        if (env && std::string(env) == "wmma") mode = 0;
        else mode = 1; // Path B (hipBLASLt 1.5.0 gfx1201 INT8 TN) won A/B by 2.4x-3.6x with 0.000e+00 error!
    }
    return mode == 1;
}

template <FitqCode Code>
static bool try_launch_hipblaslt_prefill(
    const FitqSiblingDesc& d, int M, int K, int rot_out,
    const int8_t* d_a, const float* d_scale, const int32_t* d_sum_a,
    const FitqSplitScratch* split, hipStream_t stream,
    uint16_t* swiglu_gate_inplace = nullptr) {
    if (!split || !split->d_prefill_slab || split->prefill_slab_bytes < (12ULL << 20)) return false;
    if ((d.N & 15) != 0 || (K & 15) != 0) return false;

    // Partition aliased prefill slab: 0 ws for M>=128 (non-GSU gfx1201 INT8 TN uses 0 ws!) + C_i32 + W_i8!
    const size_t ws_bytes = (M >= 128) ? 0ULL : (2ULL << 20);
    const size_t avail = split->prefill_slab_bytes - ws_bytes;
    // Split avail between W_i8 (nc * K bytes) and C_i32 (nc * M * 4 bytes) optimally!
    size_t bytes_per_n = static_cast<size_t>(K) + static_cast<size_t>(M) * sizeof(int32_t);
    int n_chunk = static_cast<int>(avail / bytes_per_n);
    n_chunk = (n_chunk / 128) * 128; // align to rot_out=128!
    if (n_chunk < 128) return false;
    if (n_chunk > d.N) n_chunk = ((d.N + 127) / 128) * 128;

    size_t w_bytes = ((static_cast<size_t>(n_chunk) * static_cast<size_t>(K) + 255ULL) & ~255ULL);
    size_t c_bytes = ((static_cast<size_t>(n_chunk) * static_cast<size_t>(M) * sizeof(int32_t) + 255ULL) & ~255ULL);
    if (w_bytes + c_bytes + ws_bytes > split->prefill_slab_bytes) {
        n_chunk -= 128;
        if (n_chunk < 128) return false;
        w_bytes = ((static_cast<size_t>(n_chunk) * static_cast<size_t>(K) + 255ULL) & ~255ULL);
        c_bytes = ((static_cast<size_t>(n_chunk) * static_cast<size_t>(M) * sizeof(int32_t) + 255ULL) & ~255ULL);
    }

    uint8_t* base = static_cast<uint8_t*>(split->d_prefill_slab);
    int8_t* d_w_i8 = reinterpret_cast<int8_t*>(base);
    int32_t* d_c_i32 = reinterpret_cast<int32_t*>(base + w_bytes);
    void* d_ws = (ws_bytes > 0) ? static_cast<void*>(base + w_bytes + c_bytes) : nullptr;

    int nt_k = K >> 4;
    for (int n0 = 0; n0 < d.N; n0 += n_chunk) {
        int nc = std::min(n_chunk, d.N - n0);
        dim3 ugrid((nt_k + 7) / 8, nc / 16);
        hipLaunchKernelGGL(fitq_unpack_to_i8_kernel<Code>, ugrid, dim3(128), 0, stream,
                           d.streams, n0 / 16, nc / 16, nt_k, d_w_i8);
        if (!lt_engine().run_gemm_tn_i8_i32(nc, M, K, d_w_i8, d_a, d_c_i32, d_ws, ws_bytes, stream)) {
            return false;
        }
        dim3 egrid((nc + 127) / 128, (M + 3) / 4);
        hipLaunchKernelGGL(fitq_i32_epilogue_kernel, egrid, dim3(128), 0, stream,
                           d_c_i32, d.s_row, d.out_signs, d_scale, d_sum_a,
                           M, d.N, n0, nc, rot_out, d.unit, d.centre256,
                           d.y_bf16, d.y_f32, swiglu_gate_inplace);
    }
    return true;
}

// Plain8 GEMM/GEMV fallback (for spec conformance with plain8 matrices, e.g., vectors/ends.fitq)
__global__ __launch_bounds__(256)
void plain8_linear_a8_kernel(
    const uint8_t* __restrict__ u8_w,
    const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    int M, int N, int K, int rot_out,
    const int8_t* __restrict__ a,
    const float* __restrict__ d_scale,
    const int32_t* __restrict__ d_sum_a,
    uint16_t* __restrict__ y_bf16,
    float* __restrict__ y_f32) {
    int blk128 = blockIdx.x;
    int gm = blockIdx.y;
    if (gm >= M) return;
    int base_row = blk128 * 128;
    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int half = lane >> 4;
    int r_loc = lane & 15;
    int row = base_row + wave * 16 + r_loc;

    int32_t acc = 0;
    if (row < N) {
        const int32_t* w32 = reinterpret_cast<const int32_t*>(u8_w + static_cast<size_t>(row) * K);
        const int32_t* a32 = reinterpret_cast<const int32_t*>(a + static_cast<size_t>(gm) * K);
        int k4 = K >> 2;
        for (int i = half; i < k4; i += 2) {
            acc = __builtin_amdgcn_sudot4(true, a32[i], false, w32[i], acc, false);
        }
    }
    acc += __shfl_xor(acc, 16, 32);

    float y_tilde = 0.0f;
    if (half == 0 && row < N) {
        int64_t centered = static_cast<int64_t>(acc) - 128LL * static_cast<int64_t>(d_sum_a[gm]);
        y_tilde = static_cast<float>(centered) * (d_scale[gm] * f16_to_f32_dev(s_row[row]));
    }
    if (rot_out <= 1) {
        if (half == 0 && row < N) {
            if (y_bf16) y_bf16[static_cast<size_t>(gm) * N + row] = f32_to_bf16_dev(y_tilde);
            if (y_f32)  y_f32[static_cast<size_t>(gm) * N + row] = y_tilde;
        }
        return;
    }
    __shared__ float smem_y[128];
    if (half == 0) smem_y[wave * 16 + r_loc] = y_tilde;
    __syncthreads();
    if (wave == 0) {
        float v0 = smem_y[lane + 0], v1 = smem_y[lane + 32], v2 = smem_y[lane + 64], v3 = smem_y[lane + 96];
        wave32_fwht_4vals_reg(v0, v1, v2, v3, lane, rot_out);
        auto wr = [&](int off, float val) {
            int g_row = base_row + off;
            if (g_row < N) {
                if (out_signs && ((out_signs[g_row >> 5] >> (g_row & 31)) & 1u)) val = -val;
                if (y_bf16) y_bf16[static_cast<size_t>(gm) * N + g_row] = f32_to_bf16_dev(val);
                if (y_f32)  y_f32[static_cast<size_t>(gm) * N + g_row] = val;
            }
        };
        wr(lane + 0, v0); wr(lane + 32, v1); wr(lane + 64, v2); wr(lane + 96, v3);
    }
}

// Subset-row FITQ dot product (rot_out == 1, e.g. lm_head shortlisted candidates for DFlash-2)
template <FitqCode Code>
__global__ __launch_bounds__(256)
void fitq_linear_a8_rows_kernel(
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row,
    int K,
    float unit,
    int32_t centre256,
    const int8_t* __restrict__ a,
    const float* __restrict__ d_scale,
    const int32_t* __restrict__ d_sum_a,
    const int32_t* __restrict__ row_ids,
    int K_cand,
    float* __restrict__ out_f32) {
    // 1 wave (32 lanes) per (m, cand_idx) pair
    int m = blockIdx.y;
    int cand = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (cand >= K_cand) return;
    int lane = threadIdx.x & 31;

    int row = row_ids[m * K_cand + cand];
    int ti = row >> 4;
    int r_loc = row & 15;
    int nt_k = K >> 4;
    constexpr int W = code_tile_words<Code>();

    const uint32_t* row_tiles = streams + static_cast<size_t>(ti) * nt_k * W;
    const int32_t* a32 = reinterpret_cast<const int32_t*>(a + static_cast<size_t>(m) * K);

    int32_t acc = 0;
    for (int tj = lane; tj < nt_k; tj += 32) {
        const uint32_t* tw = row_tiles + static_cast<size_t>(tj) * W;
        uint32_t q4[4];
        decode_tile_row4_dev<Code>(tw, r_loc, q4);
        const int32_t* ap = a32 + tj * 4;
        acc = __builtin_amdgcn_sudot4(true, ap[0], false, static_cast<int32_t>(q4[0]), acc, false);
        acc = __builtin_amdgcn_sudot4(true, ap[1], false, static_cast<int32_t>(q4[1]), acc, false);
        acc = __builtin_amdgcn_sudot4(true, ap[2], false, static_cast<int32_t>(q4[2]), acc, false);
        acc = __builtin_amdgcn_sudot4(true, ap[3], false, static_cast<int32_t>(q4[3]), acc, false);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off, 32);
    }
    if (lane == 0) {
        int64_t centered256 = 256LL * static_cast<int64_t>(acc) -
                              static_cast<int64_t>(centre256) * static_cast<int64_t>(d_sum_a[m]);
        float sr = f16_to_f32_dev(s_row[row]);
        float row_mult = (unit * sr) * (1.0f / 256.0f);
        out_f32[m * K_cand + cand] = static_cast<float>(centered256) * (d_scale[m] * row_mult);
    }
}

#define DISPATCH_FITQ_CODE(code, FN, ...) \
    switch (code) { \
        case FitqCode::T2:   FN<FitqCode::T2>(__VA_ARGS__); break; \
        case FitqCode::T2P5: FN<FitqCode::T2P5>(__VA_ARGS__); break; \
        case FitqCode::T3:   FN<FitqCode::T3>(__VA_ARGS__); break; \
        case FitqCode::T3P5: FN<FitqCode::T3P5>(__VA_ARGS__); break; \
        case FitqCode::T4:   FN<FitqCode::T4>(__VA_ARGS__); break; \
        case FitqCode::T5:   FN<FitqCode::T5>(__VA_ARGS__); break; \
        case FitqCode::T6:   FN<FitqCode::T6>(__VA_ARGS__); break; \
        default: throw std::runtime_error("Unsupported FITQ code in kernel dispatch"); \
    }

} // namespace

void test_wmma_iu8_16x16_gpu(
    const int8_t* d_A, const uint8_t* d_B, int32_t* d_C, bool b_is_signed, hipStream_t stream) {
    hipLaunchKernelGGL(wmma_iu8_test_16x16_kernel, dim3(1), dim3(32), 0, stream, d_A, d_B, d_C, b_is_signed);
}

void test_wave32_fwht_reg_gpu(const float* d_in, float* d_out, int rot_b, hipStream_t stream) {
    hipLaunchKernelGGL(test_wave32_fwht_reg_kernel, dim3(1), dim3(32), 0, stream, d_in, d_out, rot_b);
}

template <FitqCode Code>
static void launch_decode_rot(const GpuFitqMatrix& mat, float* d_out, int N_blk, int K_blk, hipStream_t stream) {
    dim3 grid(K_blk / 16, N_blk / 16);
    hipLaunchKernelGGL(fitq_decode_rotated_tiles_kernel<Code>, grid, dim3(32), 0, stream,
                       mat.d_streams, mat.d_s_row, mat.unit, mat.centre256, mat.K, N_blk, K_blk, d_out);
}

void fitq_decode_rotated_tiles_gpu(
    const GpuFitqMatrix& mat, float* d_out_rot, int N_blk, int K_blk, hipStream_t stream) {
    DISPATCH_FITQ_CODE(mat.code, launch_decode_rot, mat, d_out_rot, N_blk, K_blk, stream);
}

void fwht_quant_act_bf16_hip(
    const uint16_t* d_x_bf16, const uint32_t* d_in_signs, int M, int K, int rot_in,
    int8_t* d_a_out, float* d_scale_out, int32_t* d_sum_a_out, float* /*d_scratch_rot*/, hipStream_t stream) {
    if (rot_in <= 128 && (K & 127) == 0) {
        int threads = (K >= 8192) ? 512 : 256;
        hipLaunchKernelGGL(fwht_quant_act_reg128_kernel<uint16_t>, dim3(M), dim3(threads), 0, stream,
                           d_x_bf16, d_in_signs, K, rot_in, d_a_out, d_scale_out, d_sum_a_out);
        return;
    }
    hipLaunchKernelGGL(fwht_quant_act_kernel<uint16_t>, dim3(M), dim3(256), 0, stream,
                       d_x_bf16, d_in_signs, K, rot_in, d_a_out, d_scale_out, d_sum_a_out);
}

void fwht_quant_act_f32_hip(
    const float* d_x_f32, const uint32_t* d_in_signs, int M, int K, int rot_in,
    int8_t* d_a_out, float* d_scale_out, int32_t* d_sum_a_out, float* /*d_scratch_rot*/, hipStream_t stream) {
    if (rot_in <= 128 && (K & 127) == 0) {
        int threads = (K >= 8192) ? 512 : 256;
        hipLaunchKernelGGL(fwht_quant_act_reg128_kernel<float>, dim3(M), dim3(threads), 0, stream,
                           d_x_f32, d_in_signs, K, rot_in, d_a_out, d_scale_out, d_sum_a_out);
        return;
    }
    hipLaunchKernelGGL(fwht_quant_act_kernel<float>, dim3(M), dim3(256), 0, stream,
                       d_x_f32, d_in_signs, K, rot_in, d_a_out, d_scale_out, d_sum_a_out);
}

static int choose_k_splits(int total_blk128, int m_blocks, int M, int K, const FitqSplitScratch* split) {
    if (!split || !split->d_buf || split->max_ints == 0) return 1;
    int base_blocks = total_blk128 * m_blocks;
    if (base_blocks >= 128) return 1;
    int nt_k = K >> 4;
    if (nt_k < 64) return 1;

    size_t n_stride = static_cast<size_t>(total_blk128) * 128;
    size_t per_split = static_cast<size_t>(M) * n_stride;
    if (per_split == 0) return 1;
    int max_by_buf = static_cast<int>(split->max_ints / per_split);
    int max_by_k = std::max(1, nt_k / 16);
    int cap = std::min({max_by_buf, max_by_k, 16});
    if (cap < 2) return 1;

    // Pick smallest power-of-2 k_splits achieving >= 192 blocks (~3 blocks/CU on RX 9070 XT)
    int ks = 1;
    while (ks * 2 <= cap && ks * base_blocks < 192) {
        ks *= 2;
    }
    return ks;
}

static FitqSiblingBatch make_single_batch(const GpuFitqMatrix& mat, uint16_t* d_y_bf16, float* d_y_f32) {
    FitqSiblingBatch batch{};
    batch.count = 1;
    batch.total_blk128 = (mat.N + 127) / 128;
    batch.desc[0] = {mat.d_streams, mat.d_s_row, mat.d_out_signs, d_y_bf16, d_y_f32,
                     mat.N, 0, mat.unit, mat.centre256};
    return batch;
}

template <FitqCode Code>
static void launch_gemv_batch(const FitqSiblingBatch& batch, int K, int rot_out,
                              const int8_t* d_a, const float* d_scale, const int32_t* d_sum_a,
                              const FitqSplitScratch* split, hipStream_t stream) {
    int ks = choose_k_splits(batch.total_blk128, 1, 1, K, split);
    if (ks > 1) {
        dim3 grid(batch.total_blk128, ks);
        hipLaunchKernelGGL((fitq_gemv_a8_batch_kernel<Code, true>), grid, dim3(256), 0, stream,
                           batch, K, rot_out, ks, d_a, d_scale, d_sum_a, split->d_buf);
        dim3 rgrid(batch.total_blk128, 1);
        hipLaunchKernelGGL(fitq_splitk_reduce_epilogue_kernel, rgrid, dim3(32), 0, stream,
                           batch, 1, rot_out, ks, split->d_buf, d_scale, d_sum_a);
        return;
    }
    hipLaunchKernelGGL((fitq_gemv_a8_batch_kernel<Code, false>), dim3(batch.total_blk128), dim3(256), 0, stream,
                       batch, K, rot_out, 1, d_a, d_scale, d_sum_a, nullptr);
}

void fitq_gemv_a8_hip(
    const GpuFitqMatrix& mat, const int8_t* d_a, const float* d_scale, const int32_t* d_sum_a,
    uint16_t* d_y_bf16, float* d_y_f32, hipStream_t stream, const FitqSplitScratch* split) {
    if (mat.is_plain8) {
        dim3 grid((mat.N + 127) / 128, 1);
        hipLaunchKernelGGL(plain8_linear_a8_kernel, grid, dim3(256), 0, stream,
                           reinterpret_cast<const uint8_t*>(mat.d_streams), mat.d_s_row, mat.d_out_signs,
                           1, mat.N, mat.K, mat.rot_out, d_a, d_scale, d_sum_a, d_y_bf16, d_y_f32);
        return;
    }
    FitqSiblingBatch batch = make_single_batch(mat, d_y_bf16, d_y_f32);
    DISPATCH_FITQ_CODE(mat.code, launch_gemv_batch, batch, mat.K, mat.rot_out, d_a, d_scale, d_sum_a, split, stream);
}

template <FitqCode Code>
static void launch_gemm_batch(const FitqSiblingBatch& batch, int M, int K, int rot_out,
                              const int8_t* d_a, const float* d_scale, const int32_t* d_sum_a,
                              const FitqSplitScratch* split, hipStream_t stream) {
    if (M >= 32) {
        if (M >= 64 && use_hipblaslt_prefill() && split && split->d_prefill_slab) {
            bool all_ok = true;
            for (int i = 0; i < batch.count; ++i) {
                if (!try_launch_hipblaslt_prefill<Code>(batch.desc[i], M, K, rot_out, d_a, d_scale, d_sum_a, split, stream)) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) return;
        }
        dim3 grid(batch.total_blk128, (M + 63) / 64);
        hipLaunchKernelGGL(fitq_gemm_wmma_a8_m64_batch_kernel<Code>, grid, dim3(256), 0, stream,
                           batch, M, K, rot_out, d_a, d_scale, d_sum_a);
        return;
    }
    int m_blks = (M + 15) / 16;
    int ks = choose_k_splits(batch.total_blk128, m_blks, M, K, split);
    if (ks > 1) {
        dim3 grid(batch.total_blk128, m_blks, ks);
        hipLaunchKernelGGL((fitq_gemm_wmma_a8_batch_kernel<Code, true>), grid, dim3(256), 0, stream,
                           batch, M, K, rot_out, ks, d_a, d_scale, d_sum_a, split->d_buf);
        dim3 rgrid(batch.total_blk128, M);
        hipLaunchKernelGGL(fitq_splitk_reduce_epilogue_kernel, rgrid, dim3(32), 0, stream,
                           batch, M, rot_out, ks, split->d_buf, d_scale, d_sum_a);
        return;
    }
    dim3 grid(batch.total_blk128, m_blks);
    hipLaunchKernelGGL((fitq_gemm_wmma_a8_batch_kernel<Code, false>), grid, dim3(256), 0, stream,
                       batch, M, K, rot_out, 1, d_a, d_scale, d_sum_a, nullptr);
}

void fitq_gemm_wmma_a8_hip(
    const GpuFitqMatrix& mat, const int8_t* d_a, const float* d_scale, const int32_t* d_sum_a,
    int M, uint16_t* d_y_bf16, float* d_y_f32, hipStream_t stream, const FitqSplitScratch* split) {
    if (mat.is_plain8) {
        dim3 grid((mat.N + 127) / 128, M);
        hipLaunchKernelGGL(plain8_linear_a8_kernel, grid, dim3(256), 0, stream,
                           reinterpret_cast<const uint8_t*>(mat.d_streams), mat.d_s_row, mat.d_out_signs,
                           M, mat.N, mat.K, mat.rot_out, d_a, d_scale, d_sum_a, d_y_bf16, d_y_f32);
        return;
    }
    FitqSiblingBatch batch = make_single_batch(mat, d_y_bf16, d_y_f32);
    DISPATCH_FITQ_CODE(mat.code, launch_gemm_batch, batch, M, mat.K, mat.rot_out, d_a, d_scale, d_sum_a, split, stream);
}

void fitq_linear_a8_hip(
    const GpuFitqMatrix& mat, const QuantizedActA8& act,
    uint16_t* d_y_bf16, float* d_y_f32, hipStream_t stream, const FitqSplitScratch* split) {
    if (act.M == 1) {
        fitq_gemv_a8_hip(mat, act.d_a, act.d_scale, act.d_sum_a, d_y_bf16, d_y_f32, stream, split);
    } else {
        fitq_gemm_wmma_a8_hip(mat, act.d_a, act.d_scale, act.d_sum_a, act.M, d_y_bf16, d_y_f32, stream, split);
    }
}

void fitq_linear_a8_siblings_hip(
    const GpuFitqMatrix* const* mats,
    uint16_t* const* y_bf16s,
    float* const* y_f32s,
    int count,
    const QuantizedActA8& act,
    hipStream_t stream,
    const FitqSplitScratch* split) {
    if (count <= 0) return;
    if (count == 1 || count > 4) {
        for (int i = 0; i < count; ++i) {
            fitq_linear_a8_hip(*mats[i], act, y_bf16s ? y_bf16s[i] : nullptr,
                               y_f32s ? y_f32s[i] : nullptr, stream, split);
        }
        return;
    }
    const GpuFitqMatrix& m0 = *mats[0];
    bool can_fuse = (!m0.is_plain8);
    for (int i = 0; i < count && can_fuse; ++i) {
        const GpuFitqMatrix& mi = *mats[i];
        if (mi.is_plain8 || mi.code != m0.code || mi.K != m0.K || mi.rot_out != m0.rot_out) {
            can_fuse = false;
        }
        if (i + 1 < count && (mi.N & 127) != 0) {
            can_fuse = false;
        }
    }
    if (!can_fuse) {
        for (int i = 0; i < count; ++i) {
            fitq_linear_a8_hip(*mats[i], act, y_bf16s ? y_bf16s[i] : nullptr,
                               y_f32s ? y_f32s[i] : nullptr, stream, split);
        }
        return;
    }

    FitqSiblingBatch batch{};
    batch.count = count;
    int off = 0;
    for (int i = 0; i < count; ++i) {
        const GpuFitqMatrix& mi = *mats[i];
        batch.desc[i] = {mi.d_streams, mi.d_s_row, mi.d_out_signs,
                         y_bf16s ? y_bf16s[i] : nullptr,
                         y_f32s ? y_f32s[i] : nullptr,
                         mi.N, off, mi.unit, mi.centre256};
        off += (mi.N + 127) / 128;
    }
    batch.total_blk128 = off;

    if (act.M == 1) {
        DISPATCH_FITQ_CODE(m0.code, launch_gemv_batch, batch, m0.K, m0.rot_out,
                           act.d_a, act.d_scale, act.d_sum_a, split, stream);
    } else {
        DISPATCH_FITQ_CODE(m0.code, launch_gemm_batch, batch, act.M, m0.K, m0.rot_out,
                           act.d_a, act.d_scale, act.d_sum_a, split, stream);
    }
}

template <FitqCode Code>
static void launch_rows(const GpuFitqMatrix& mat, const QuantizedActA8& act,
                        const int32_t* d_row_ids, int K_cand, float* d_out_f32, hipStream_t stream) {
    dim3 grid((K_cand + 7) / 8, act.M);
    hipLaunchKernelGGL(fitq_linear_a8_rows_kernel<Code>, grid, dim3(256), 0, stream,
                       mat.d_streams, mat.d_s_row, mat.K, mat.unit, mat.centre256,
                       act.d_a, act.d_scale, act.d_sum_a, d_row_ids, K_cand, d_out_f32);
}

template <FitqCode Code>
static void launch_swiglu_inplace(const GpuFitqMatrix& up_mat, const QuantizedActA8& act,
                                  uint16_t* d_gate_inplace, const FitqSplitScratch* split,
                                  hipStream_t stream, bool* ok_out) {
    FitqSiblingDesc d{up_mat.d_streams, up_mat.d_s_row, up_mat.d_out_signs, nullptr, nullptr,
                      up_mat.N, 0, up_mat.unit, up_mat.centre256};
    *ok_out = try_launch_hipblaslt_prefill<Code>(d, act.M, up_mat.K, up_mat.rot_out,
                                                 act.d_a, act.d_scale, act.d_sum_a, split, stream,
                                                 d_gate_inplace);
}

bool fitq_linear_a8_swiglu_inplace_hip(
    const GpuFitqMatrix& up_mat, const QuantizedActA8& act,
    uint16_t* d_gate_inplace, hipStream_t stream, const FitqSplitScratch* split) {
    if (act.M < 64 || up_mat.is_plain8 || !use_hipblaslt_prefill() || !split || !split->d_prefill_slab) {
        return false;
    }
    bool ok = false;
    DISPATCH_FITQ_CODE(up_mat.code, launch_swiglu_inplace, up_mat, act, d_gate_inplace, split, stream, &ok);
    return ok;
}

void fitq_hipblaslt_warmup(hipStream_t stream) {
    if (!use_hipblaslt_prefill()) return;
    auto& eng = lt_engine();
    std::lock_guard<std::mutex> lk(eng.mu);
    eng.ensure_init();
    if (!eng.available) return;
    // Trigger .dat.zlib catalog load once at startup on a tiny valid INT8 TN shape
    (void)eng.get_plan(128, 128, 128, 2ULL << 20);
    (void)stream;
}

void* fitq_get_hipblaslt_handle() {
    auto& eng = lt_engine();
    std::lock_guard<std::mutex> lk(eng.mu);
    eng.ensure_init();
    return eng.available ? static_cast<void*>(eng.handle) : nullptr;
}

void fitq_linear_a8_rows_hip(
    const GpuFitqMatrix& mat, const QuantizedActA8& act,
    const int32_t* d_row_ids, int K_cand, float* d_out_f32, hipStream_t stream) {
    DISPATCH_FITQ_CODE(mat.code, launch_rows, mat, act, d_row_ids, K_cand, d_out_f32, stream);
}

} // namespace glimmer
