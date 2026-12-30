// BitLUT-Edge v3.0: Pure C++17 AVX-512 FWHT + Persistent-OMP 2-Step INT8 Hierarchical T-MAC Engine
// Zero third-party dependencies. Supports:
//   - mmap .blut v3 weights (per-linear group_size 64/128/256, mixed 2-bit / 3-bit / 4-bit)
//   - Zero-allocation register-resident AVX-512 Block-128 Fast Walsh-Hadamard Transform (FWHT)
//   - AVX-512 vectorized ActivationLUT::build (g_act=64, [-63,+63])
//   - Exact INT16 bit-plane fusion (a0 + 2*a1 + 4*a2 / + 8*a3) cutting FP32 widens by 3x-4x
//   - Single persistent #pragma omp parallel region across all layers + lm_head (zero fork/join overhead)
//   - Parallel AVX-512 GQA Attention, RoPE, SwiGLU, FP16 KV Cache, bench, generate, 8/10-way concurrency.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <iostream>
#if defined(_OPENMP)
#include <omp.h>
#endif
#include <random>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

// ============================================================================
// Binary .blut v3 Format Definitions
// ============================================================================
#pragma pack(push, 1)
struct BlutHeader {
    char     magic[4];
    uint32_t version;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t vocab_size;
    uint32_t group_size;
    uint32_t emb_group_size;
    uint32_t emb_core_vocab;
    uint32_t hadamard_blk;
    float    rope_theta;
    float    rms_norm_eps;
    float    alpha_2b;
    float    beta_2b;
};
#pragma pack(pop)
static_assert(sizeof(BlutHeader) == 64, "BlutHeader must be 64 bytes");

struct LinearMixedView {
    uint32_t bits;       // 2 or 3
    uint32_t M;
    uint32_t K;
    uint32_t n_mt;       // M / 64
    uint32_t n_g;        // K / group_size
    uint32_t group_size; // 64, 128, or 256
    const uint8_t*  p01;     // [n_mt, n_g, kq_g, 64] 64B aligned
    const uint8_t*  p2;      // [n_mt, n_g, kq_g/2, 64] (only when bits == 3)
    const uint16_t* scales;  // [n_mt, n_g, 64] fp16
    const int8_t*   zeros;   // [n_mt, n_g, 64] int8 (z = z_q * s / 32)
};

struct LayerWeights {
    const float* in_norm;
    const float* post_norm;
    const float* q_bias;
    const float* k_bias;
    const float* v_bias;
    LinearMixedView q_proj;
    LinearMixedView k_proj;
    LinearMixedView v_proj;
    LinearMixedView o_proj;
    LinearMixedView gate_proj;
    LinearMixedView up_proj;
    LinearMixedView down_proj;
    std::vector<float> signs_qkv;
    std::vector<float> signs_o;
    std::vector<float> signs_gu;
    std::vector<float> signs_down;
};

static void make_rademacher_signs(std::vector<float>& dst, uint32_t K, uint64_t seed) {
    dst.resize(K);
    uint64_t z = seed;
    for (uint32_t i = 0; i < K; ++i) {
        z += 0x9E3779B97F4A7C15ULL;
        uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x = x ^ (x >> 31);
        dst[i] = (x & 1ULL) ? 1.0f : -1.0f;
    }
}

static inline uint64_t hadamard_seed(uint32_t layer_idx, uint32_t proj_group_id) {
    return 0xB171073DULL + static_cast<uint64_t>(layer_idx) * 131ULL + static_cast<uint64_t>(proj_group_id) * 17ULL;
}

struct BlutModel {
    BlutHeader hdr{};
    void*  mmap_ptr = nullptr;
    size_t mmap_size = 0;
    int    fd = -1;

    const float*    final_norm = nullptr;
    const uint8_t*  emb_c_p01 = nullptr;
    const uint8_t*  emb_c_p23 = nullptr;
    const uint16_t* emb_c_scales = nullptr;
    const uint8_t*  emb_t_p01 = nullptr;
    const uint16_t* emb_t_scales = nullptr;
    const int8_t*   emb_t_zeros = nullptr;

    std::vector<LayerWeights> layers;
    std::vector<float> rope_inv_freq;

    bool load(const std::string& path) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { perror("open .blut"); return false; }
        struct stat st{};
        if (fstat(fd, &st) < 0) { perror("fstat"); close(fd); return false; }
        mmap_size = static_cast<size_t>(st.st_size);
        mmap_ptr = mmap(nullptr, mmap_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mmap_ptr == MAP_FAILED) { perror("mmap"); close(fd); return false; }
        madvise(mmap_ptr, mmap_size, MADV_WILLNEED);

        const uint8_t* base = static_cast<const uint8_t*>(mmap_ptr);
        const uint8_t* p = base;
        std::memcpy(&hdr, p, sizeof(BlutHeader));
        p += 64;
        if (std::memcmp(hdr.magic, "BLUT", 4) != 0 || hdr.version != 3) {
            std::cerr << "Invalid .blut magic or version (" << hdr.version << ", expected 3)\n";
            return false;
        }

        uint32_t D = hdr.hidden_size;
        uint32_t I = hdr.intermediate_size;
        uint32_t V = hdr.vocab_size;
        uint32_t Vc = hdr.emb_core_vocab;
        uint32_t Vt = V - Vc;
        uint32_t eg = hdr.emb_group_size;
        uint32_t n_eg = D / eg;
        uint32_t kv_dim = (D / hdr.num_heads) * hdr.num_kv_heads;

        final_norm = reinterpret_cast<const float*>(p);
        p += D * sizeof(float);

        size_t c_mt = Vc / 64;
        size_t t_mt = Vt / 64;
        size_t kq_eg = eg / 4;

        emb_c_p01 = p;    p += c_mt * n_eg * kq_eg * 64;
        emb_c_p23 = p;    p += c_mt * n_eg * kq_eg * 64;
        emb_c_scales = reinterpret_cast<const uint16_t*>(p); p += c_mt * n_eg * 64 * sizeof(uint16_t);

        emb_t_p01 = p;    p += t_mt * n_eg * kq_eg * 64;
        emb_t_scales = reinterpret_cast<const uint16_t*>(p); p += t_mt * n_eg * 64 * sizeof(uint16_t);
        emb_t_zeros = reinterpret_cast<const int8_t*>(p);    p += t_mt * n_eg * 64;

        auto align64 = [&]() {
            size_t off = static_cast<size_t>(p - base);
            size_t pad = (64 - (off % 64)) % 64;
            p += pad;
        };

        auto read_linear = [&](LinearMixedView& lv, uint32_t M, uint32_t K) {
            uint32_t sub[4];
            std::memcpy(sub, p, 16);
            p += 16;
            lv.bits = sub[0];
            lv.n_mt = sub[1];
            lv.n_g  = sub[2];
            lv.group_size = (sub[3] != 0) ? sub[3] : hdr.group_size;
            lv.M = M;
            lv.K = K;
            align64();
            size_t kq_g = lv.group_size / 4;
            lv.p01 = p;
            p += static_cast<size_t>(lv.n_mt) * lv.n_g * kq_g * 64;
            if (lv.bits == 3) {
                lv.p2 = p;
                p += static_cast<size_t>(lv.n_mt) * lv.n_g * (kq_g / 2) * 64;
            } else {
                lv.p2 = nullptr;
            }
            lv.scales = reinterpret_cast<const uint16_t*>(p);
            p += static_cast<size_t>(lv.n_mt) * lv.n_g * 64 * sizeof(uint16_t);
            lv.zeros = reinterpret_cast<const int8_t*>(p);
            p += static_cast<size_t>(lv.n_mt) * lv.n_g * 64;
        };

        layers.resize(hdr.num_layers);
        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            auto& lw = layers[l];
            lw.in_norm   = reinterpret_cast<const float*>(p); p += D * sizeof(float);
            lw.post_norm = reinterpret_cast<const float*>(p); p += D * sizeof(float);
            lw.q_bias    = reinterpret_cast<const float*>(p); p += D * sizeof(float);
            lw.k_bias    = reinterpret_cast<const float*>(p); p += kv_dim * sizeof(float);
            lw.v_bias    = reinterpret_cast<const float*>(p); p += kv_dim * sizeof(float);
            read_linear(lw.q_proj,    D,      D);
            read_linear(lw.k_proj,    kv_dim, D);
            read_linear(lw.v_proj,    kv_dim, D);
            read_linear(lw.o_proj,    D,      D);
            read_linear(lw.gate_proj, I,      D);
            read_linear(lw.up_proj,   I,      D);
            read_linear(lw.down_proj, D,      I);

            if (hdr.hadamard_blk > 0) {
                make_rademacher_signs(lw.signs_qkv,  D, hadamard_seed(l, 0));
                make_rademacher_signs(lw.signs_o,    D, hadamard_seed(l, 1));
                make_rademacher_signs(lw.signs_gu,   D, hadamard_seed(l, 2));
                make_rademacher_signs(lw.signs_down, I, hadamard_seed(l, 3));
            }
        }

        uint32_t head_dim = D / hdr.num_heads;
        rope_inv_freq.resize(head_dim / 2);
        for (uint32_t i = 0; i < head_dim / 2; ++i) {
            rope_inv_freq[i] = 1.0f / std::pow(hdr.rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
        }

        size_t consumed = static_cast<size_t>(p - base);
        if (consumed != mmap_size) {
            std::cerr << "Warning: consumed " << consumed << " vs file size " << mmap_size << "\n";
        }
        return true;
    }

    ~BlutModel() {
        if (mmap_ptr && mmap_ptr != MAP_FAILED) munmap(mmap_ptr, mmap_size);
        if (fd >= 0) close(fd);
    }
};

// ============================================================================
// FP16 Conversion Helpers
// ============================================================================
static inline float fp16_to_fp32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
#endif
}

static inline uint16_t fp32_to_fp16(float f) {
#if defined(__F16C__)
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (exp << 10) | mant);
#endif
}

// ============================================================================
// Zero-Allocation AVX-512 Block-128 Fast Walsh-Hadamard Transform (FWHT)
// ============================================================================
static inline void fwht_block128_one(float* dst, const float* src, const float* signs) {
    constexpr float INV_SQRT128 = 0.08838834764831844f;
#if defined(__AVX512F__)
    const __m512 v_scale = _mm512_set1_ps(INV_SQRT128);
    const __m512 s1 = _mm512_set_ps(-1,1,-1,1, -1,1,-1,1, -1,1,-1,1, -1,1,-1,1);
    const __m512 s2 = _mm512_set_ps(-1,-1,1,1, -1,-1,1,1, -1,-1,1,1, -1,-1,1,1);
    const __m512 s4 = _mm512_set_ps(-1,-1,-1,-1, 1,1,1,1, -1,-1,-1,-1, 1,1,1,1);
    const __m512 s8 = _mm512_set_ps(-1,-1,-1,-1,-1,-1,-1,-1, 1,1,1,1,1,1,1,1);
    const __m512i perm4 = _mm512_set_epi32(11,10,9,8, 15,14,13,12, 3,2,1,0, 7,6,5,4);

    auto fwht16 = [&](__m512 v) -> __m512 {
        __m512 p = _mm512_permute_ps(v, 0xB1);
        v = _mm512_fmadd_ps(v, s1, p);
        p = _mm512_permute_ps(v, 0x4E);
        v = _mm512_fmadd_ps(v, s2, p);
        p = _mm512_permutexvar_ps(perm4, v);
        v = _mm512_fmadd_ps(v, s4, p);
        p = _mm512_shuffle_f32x4(v, v, 0x4E);
        v = _mm512_fmadd_ps(v, s8, p);
        return v;
    };

    __m512 v0 = fwht16(_mm512_mul_ps(_mm512_loadu_ps(src +   0), _mm512_loadu_ps(signs +   0)));
    __m512 v1 = fwht16(_mm512_mul_ps(_mm512_loadu_ps(src +  16), _mm512_loadu_ps(signs +  16)));
    __m512 v2 = fwht16(_mm512_mul_ps(_mm512_loadu_ps(src +  32), _mm512_loadu_ps(signs +  32)));
    __m512 v3 = fwht16(_mm512_mul_ps(_mm512_loadu_ps(src +  48), _mm512_loadu_ps(signs +  48)));
    __m512 v4 = fwht16(_mm512_mul_ps(_mm512_loadu_ps(src +  64), _mm512_loadu_ps(signs +  64)));
    __m512 v5 = fwht16(_mm512_mul_ps(_mm512_loadu_ps(src +  80), _mm512_loadu_ps(signs +  80)));
    __m512 v6 = fwht16(_mm512_mul_ps(_mm512_loadu_ps(src +  96), _mm512_loadu_ps(signs +  96)));
    __m512 v7 = fwht16(_mm512_mul_ps(_mm512_loadu_ps(src + 112), _mm512_loadu_ps(signs + 112)));

    __m512 t0 = _mm512_add_ps(v0, v1), t1 = _mm512_sub_ps(v0, v1);
    __m512 t2 = _mm512_add_ps(v2, v3), t3 = _mm512_sub_ps(v2, v3);
    __m512 t4 = _mm512_add_ps(v4, v5), t5 = _mm512_sub_ps(v4, v5);
    __m512 t6 = _mm512_add_ps(v6, v7), t7 = _mm512_sub_ps(v6, v7);

    v0 = _mm512_add_ps(t0, t2); v2 = _mm512_sub_ps(t0, t2);
    v1 = _mm512_add_ps(t1, t3); v3 = _mm512_sub_ps(t1, t3);
    v4 = _mm512_add_ps(t4, t6); v6 = _mm512_sub_ps(t4, t6);
    v5 = _mm512_add_ps(t5, t7); v7 = _mm512_sub_ps(t5, t7);

    _mm512_storeu_ps(dst +   0, _mm512_mul_ps(_mm512_add_ps(v0, v4), v_scale));
    _mm512_storeu_ps(dst +  16, _mm512_mul_ps(_mm512_add_ps(v1, v5), v_scale));
    _mm512_storeu_ps(dst +  32, _mm512_mul_ps(_mm512_add_ps(v2, v6), v_scale));
    _mm512_storeu_ps(dst +  48, _mm512_mul_ps(_mm512_add_ps(v3, v7), v_scale));
    _mm512_storeu_ps(dst +  64, _mm512_mul_ps(_mm512_sub_ps(v0, v4), v_scale));
    _mm512_storeu_ps(dst +  80, _mm512_mul_ps(_mm512_sub_ps(v1, v5), v_scale));
    _mm512_storeu_ps(dst +  96, _mm512_mul_ps(_mm512_sub_ps(v2, v6), v_scale));
    _mm512_storeu_ps(dst + 112, _mm512_mul_ps(_mm512_sub_ps(v3, v7), v_scale));
#else
    float tmp[128];
    for (uint32_t i = 0; i < 128; ++i) tmp[i] = src[i] * signs[i];
    for (uint32_t len = 1; len < 128; len <<= 1) {
        for (uint32_t i = 0; i < 128; i += 2 * len) {
            for (uint32_t j = 0; j < len; ++j) {
                float u = tmp[i + j], v = tmp[i + j + len];
                tmp[i + j] = u + v;
                tmp[i + j + len] = u - v;
            }
        }
    }
    for (uint32_t i = 0; i < 128; ++i) dst[i] = tmp[i] * INV_SQRT128;
#endif
}

// ============================================================================
// AVX-512 Vectorized LUT Precomputation: Unified Sub-Group (g_act = 64, [-63,+63])
// ============================================================================
struct ActivationLUT {
    static constexpr uint32_t MAX_K = 16384;
    static constexpr uint32_t SUB_G = 64;
    static constexpr uint32_t KQ_SUB = 16; // 64 / 4
    static constexpr float LUT_RANGE = 63.0f;
    alignas(64) int8_t  lut[MAX_K / 4 * 16];
    alignas(64) float   scale_x[MAX_K / SUB_G];
    alignas(64) float   sum_x[MAX_K / SUB_G];

    inline void build_subgroup_ptr(const float* xg, uint32_t sg, float lut_range = 63.0f) {
        float max_q = 0.0f;
        float sx_sum = 0.0f;
        for (uint32_t kq = 0; kq < KQ_SUB; ++kq) {
            float x0 = xg[4 * kq + 0];
            float x1 = xg[4 * kq + 1];
            float x2 = xg[4 * kq + 2];
            float x3 = xg[4 * kq + 3];
            sx_sum += x0 + x1 + x2 + x3;
            float qsum = std::fabs(x0) + std::fabs(x1) + std::fabs(x2) + std::fabs(x3);
            if (qsum > max_q) max_q = qsum;
        }
        sum_x[sg] = sx_sum;
        if (max_q < 1e-12f) {
            scale_x[sg] = 0.0f;
            std::memset(&lut[(sg * KQ_SUB) * 16], 0, KQ_SUB * 16);
            return;
        }
        float sx = max_q / lut_range;
        float inv_sx = lut_range / max_q;
        scale_x[sg] = sx;

#if defined(__AVX512F__)
        const __m512 S0 = _mm512_set_ps(+1,-1,+1,-1, +1,-1,+1,-1, +1,-1,+1,-1, +1,-1,+1,-1);
        const __m512 S1 = _mm512_set_ps(+1,+1,-1,-1, +1,+1,-1,-1, +1,+1,-1,-1, +1,+1,-1,-1);
        const __m512 S2 = _mm512_set_ps(+1,+1,+1,+1, -1,-1,-1,-1, +1,+1,+1,+1, -1,-1,-1,-1);
        const __m512 S3 = _mm512_set_ps(+1,+1,+1,+1, +1,+1,+1,+1, -1,-1,-1,-1, -1,-1,-1,-1);
        const int lim = static_cast<int>(lut_range);
        const __m512i v_lim  = _mm512_set1_epi32(lim);
        const __m512i v_nlim = _mm512_set1_epi32(-lim);

        for (uint32_t kq = 0; kq < KQ_SUB; ++kq) {
            __m512 v = _mm512_mul_ps(_mm512_set1_ps(xg[4 * kq + 0] * inv_sx), S0);
            v = _mm512_fmadd_ps(_mm512_set1_ps(xg[4 * kq + 1] * inv_sx), S1, v);
            v = _mm512_fmadd_ps(_mm512_set1_ps(xg[4 * kq + 2] * inv_sx), S2, v);
            v = _mm512_fmadd_ps(_mm512_set1_ps(xg[4 * kq + 3] * inv_sx), S3, v);
            __m512i vi = _mm512_cvtps_epi32(v);
            vi = _mm512_max_epi32(_mm512_min_epi32(vi, v_lim), v_nlim);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(&lut[(sg * KQ_SUB + kq) * 16]), _mm512_cvtsepi32_epi8(vi));
        }
#else
        const int lim = static_cast<int>(lut_range);
        for (uint32_t kq = 0; kq < KQ_SUB; ++kq) {
            float x0 = xg[4 * kq + 0] * inv_sx;
            float x1 = xg[4 * kq + 1] * inv_sx;
            float x2 = xg[4 * kq + 2] * inv_sx;
            float x3 = xg[4 * kq + 3] * inv_sx;
            int8_t* dst = &lut[(sg * KQ_SUB + kq) * 16];
            float p00 = -x0 - x1, p01 = +x0 - x1, p10 = -x0 + x1, p11 = +x0 + x1;
            float q00 = -x2 - x3, q01 = +x2 - x3, q10 = -x2 + x3, q11 = +x2 + x3;
            auto cvt = [lim](float v) -> int8_t {
                int iv = static_cast<int>(std::lrintf(v));
                if (iv > lim) iv = lim;
                if (iv < -lim) iv = -lim;
                return static_cast<int8_t>(iv);
            };
            dst[0]  = cvt(p00 + q00); dst[1]  = cvt(p01 + q00); dst[2]  = cvt(p10 + q00); dst[3]  = cvt(p11 + q00);
            dst[4]  = cvt(p00 + q01); dst[5]  = cvt(p01 + q01); dst[6]  = cvt(p10 + q01); dst[7]  = cvt(p11 + q01);
            dst[8]  = cvt(p00 + q10); dst[9]  = cvt(p01 + q10); dst[10] = cvt(p10 + q10); dst[11] = cvt(p11 + q10);
            dst[12] = cvt(p00 + q11); dst[13] = cvt(p01 + q11); dst[14] = cvt(p10 + q11); dst[15] = cvt(p11 + q11);
        }
#endif
    }

    // Must be called inside an active #pragma omp parallel region (or serial when n_threads==1)
    inline void build_subgroup(const float* x, uint32_t sg, float lut_range = 63.0f) {
        build_subgroup_ptr(x + sg * SUB_G, sg, lut_range);
    }

    inline void build_parallel(const float* x, uint32_t K_in, float lut_range = 63.0f) {
        uint32_t n_sub = K_in / SUB_G;
        #pragma omp for schedule(static)
        for (uint32_t sg = 0; sg < n_sub; ++sg) {
            build_subgroup_ptr(x + sg * SUB_G, sg, lut_range);
        }
    }

    inline void fwht_and_build_parallel(const float* src, const float* signs, uint32_t K_in, float lut_range = 63.0f) {
        uint32_t n_blk = K_in / 128;
        #pragma omp for schedule(static)
        for (uint32_t blk = 0; blk < n_blk; ++blk) {
            alignas(64) float rot[128];
            fwht_block128_one(rot, src + blk * 128, signs + blk * 128);
            build_subgroup_ptr(rot,      blk * 2 + 0, lut_range);
            build_subgroup_ptr(rot + 64, blk * 2 + 1, lut_range);
        }
    }

    inline void swiglu_fwht_and_build_parallel(const float* hb, const float* hb2, const float* signs, uint32_t K_in, float lut_range = 63.0f) {
        uint32_t n_blk = K_in / 128;
        #pragma omp for schedule(static)
        for (uint32_t blk = 0; blk < n_blk; ++blk) {
            alignas(64) float tmp[128];
            alignas(64) float rot[128];
            const float* g_ptr = hb  + blk * 128;
            const float* u_ptr = hb2 + blk * 128;
            for (uint32_t i = 0; i < 128; ++i) {
                float g = g_ptr[i];
                tmp[i] = (g / (1.0f + std::exp(-g))) * u_ptr[i];
            }
            fwht_block128_one(rot, tmp, signs + blk * 128);
            build_subgroup_ptr(rot,      blk * 2 + 0, lut_range);
            build_subgroup_ptr(rot + 64, blk * 2 + 1, lut_range);
        }
    }
};

// ============================================================================
// Core AVX-512 2-Step INT8 Hierarchical T-MAC GEMV (Exact INT16 Bit-Plane Fusion)
// Called INSIDE an active persistent #pragma omp parallel region!
// ============================================================================

// Scalar fallback kernels for non-AVX-512 platforms (portable reference path).
// Iterates rows innermost so each 64-byte packed weight line is loaded once.
static inline void gemv_2bit_tile_scalar(
    const LinearMixedView& W,
    const ActivationLUT& alut,
    float* y64,
    const float* bias64,
    float alpha,
    float beta,
    uint32_t mt
) {
    const uint32_t n_g   = W.n_g;
    const uint32_t n_sub = W.group_size / 64;
    const uint32_t kq_g  = W.group_size / 4;
    const uint8_t*  p01_base = W.p01    + static_cast<size_t>(mt) * n_g * kq_g * 64;
    const uint16_t* s_base   = W.scales + static_cast<size_t>(mt) * n_g * 64;
    const int8_t*   z_base   = W.zeros  + static_cast<size_t>(mt) * n_g * 64;
    alignas(64) float y[64], d[64];
    for (uint32_t r = 0; r < 64; ++r) y[r] = bias64 ? bias64[r] : 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    const float32x4_t v_alpha = vdupq_n_f32(alpha);
    const float32x4_t v_beta  = vdupq_n_f32(beta);
    for (uint32_t g = 0; g < n_g; ++g) {
        for (uint32_t r = 0; r < 64; ++r) d[r] = 0.0f;
        float sumx_g = 0.0f;
        for (uint32_t sub = 0; sub < n_sub; ++sub) {
            const uint32_t sg = g * n_sub + sub;
            const float sx = alut.scale_x[sg];
            sumx_g += alut.sum_x[sg];
            const uint8_t* p01 = p01_base + (static_cast<size_t>(g) * kq_g + sub * 16) * 64;
            const int8_t* lutbase = alut.lut + static_cast<size_t>(sg) * 16 * 16;
            const float32x4_t vsx = vdupq_n_f32(sx);
            for (uint32_t rb = 0; rb < 64; rb += 16) {
                int16x8_t a0l = vdupq_n_s16(0), a0h = vdupq_n_s16(0);
                int16x8_t a1l = vdupq_n_s16(0), a1h = vdupq_n_s16(0);
                for (uint32_t k = 0; k < 16; ++k) {
                    const uint8x16_t b = vld1q_u8(p01 + k * 64 + rb);
                    const uint8x16_t lo = vandq_u8(b, mask_0f);
                    const uint8x16_t hi = vshrq_n_u8(b, 4);
                    const int8x16_t lutv = vld1q_s8(lutbase + k * 16);
                    const int8x16_t r0 = vqtbl1q_s8(lutv, lo);
                    const int8x16_t r1 = vqtbl1q_s8(lutv, hi);
                    a0l = vaddq_s16(a0l, vmovl_s8(vget_low_s8(r0)));
                    a0h = vaddq_s16(a0h, vmovl_s8(vget_high_s8(r0)));
                    a1l = vaddq_s16(a1l, vmovl_s8(vget_low_s8(r1)));
                    a1h = vaddq_s16(a1h, vmovl_s8(vget_high_s8(r1)));
                }
                auto add4 = [&](uint32_t off, int16x4_t f0, int16x4_t f1) {
                    float32x4_t dv = vld1q_f32(d + rb + off);
                    float32x4_t v0 = vcvtq_f32_s32(vmovl_s16(f0));
                    float32x4_t v1 = vcvtq_f32_s32(vmovl_s16(f1));
                    float32x4_t c = vfmaq_f32(vmulq_f32(v_alpha, v1), v_beta, v0);
                    vst1q_f32(d + rb + off, vfmaq_f32(dv, vsx, c));
                };
                add4(0,  vget_low_s16(a0l),  vget_low_s16(a1l));
                add4(4,  vget_high_s16(a0l), vget_high_s16(a1l));
                add4(8,  vget_low_s16(a0h),  vget_low_s16(a1h));
                add4(12, vget_high_s16(a0h), vget_high_s16(a1h));
            }
        }
        const uint16_t* sg_ptr = s_base + static_cast<size_t>(g) * 64;
        const int8_t*   zg_ptr = z_base + static_cast<size_t>(g) * 64;
        for (uint32_t r = 0; r < 64; ++r) {
            float sw = fp16_to_fp32(sg_ptr[r]);
            float zq = static_cast<float>(zg_ptr[r]);
            y[r] += sw * (d[r] + (zq * (1.0f / 32.0f)) * sumx_g);
        }
    }
#else
    const uint32_t kq_g_unused = kq_g; (void)kq_g_unused;
    for (uint32_t g = 0; g < n_g; ++g) {
        for (uint32_t r = 0; r < 64; ++r) d[r] = 0.0f;
        float sumx_g = 0.0f;
        for (uint32_t sub = 0; sub < n_sub; ++sub) {
            const uint32_t sg = g * n_sub + sub;
            const float sx = alut.scale_x[sg];
            sumx_g += alut.sum_x[sg];
            float f0[64], f1[64];
            for (uint32_t r = 0; r < 64; ++r) { f0[r] = 0.0f; f1[r] = 0.0f; }
            const uint8_t* p01 = p01_base + (static_cast<size_t>(g) * kq_g + sub * 16) * 64;
            const int8_t* lutbase = alut.lut + static_cast<size_t>(sg) * 16 * 16;
            for (uint32_t k = 0; k < 16; ++k) {
                const uint8_t* pk = p01 + k * 64;
                const int8_t* lut = lutbase + k * 16;
                for (uint32_t r = 0; r < 64; ++r) {
                    uint8_t b = pk[r];
                    f0[r] += lut[b & 0x0F];
                    f1[r] += lut[b >> 4];
                }
            }
            for (uint32_t r = 0; r < 64; ++r) d[r] += sx * (alpha * f1[r] + beta * f0[r]);
        }
        const uint16_t* sg_ptr = s_base + static_cast<size_t>(g) * 64;
        const int8_t*   zg_ptr = z_base + static_cast<size_t>(g) * 64;
        for (uint32_t r = 0; r < 64; ++r) {
            float sw = fp16_to_fp32(sg_ptr[r]);
            float zq = static_cast<float>(zg_ptr[r]);
            y[r] += sw * (d[r] + (zq * (1.0f / 32.0f)) * sumx_g);
        }
    }
#endif
    for (uint32_t r = 0; r < 64; ++r) y64[r] = y[r];
}

static inline void gemv_3bit_tile_scalar(
    const LinearMixedView& W,
    const ActivationLUT& alut,
    float* y64,
    const float* bias64,
    uint32_t mt
) {
    const uint32_t n_g   = W.n_g;
    const uint32_t n_sub = W.group_size / 64;
    const uint32_t kq_g  = W.group_size / 4;
    const uint32_t kq2_g = kq_g / 2;
    const uint8_t*  p01_base = W.p01    + static_cast<size_t>(mt) * n_g * kq_g * 64;
    const uint8_t*  p2_base  = W.p2     + static_cast<size_t>(mt) * n_g * kq2_g * 64;
    const uint16_t* s_base   = W.scales + static_cast<size_t>(mt) * n_g * 64;
    const int8_t*   z_base   = W.zeros  + static_cast<size_t>(mt) * n_g * 64;
    alignas(64) float y[64], d[64];
    for (uint32_t r = 0; r < 64; ++r) y[r] = bias64 ? bias64[r] : 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    for (uint32_t g = 0; g < n_g; ++g) {
        for (uint32_t r = 0; r < 64; ++r) d[r] = 0.0f;
        float sumx_g = 0.0f;
        for (uint32_t sub = 0; sub < n_sub; ++sub) {
            const uint32_t sg = g * n_sub + sub;
            const float sx = 0.5f * alut.scale_x[sg];
            sumx_g += alut.sum_x[sg];
            const uint8_t* p01 = p01_base + (static_cast<size_t>(g) * kq_g + sub * 16) * 64;
            const uint8_t* p2  = p2_base  + (static_cast<size_t>(g) * kq2_g + sub * 8) * 64;
            const int8_t* lutbase = alut.lut + static_cast<size_t>(sg) * 16 * 16;
            const float32x4_t vsx = vdupq_n_f32(sx);
            const float32x4_t v2 = vdupq_n_f32(2.0f), v4 = vdupq_n_f32(4.0f);
            for (uint32_t rb = 0; rb < 64; rb += 16) {
                int16x8_t a0l = vdupq_n_s16(0), a0h = vdupq_n_s16(0);
                int16x8_t a1l = vdupq_n_s16(0), a1h = vdupq_n_s16(0);
                int16x8_t a2l = vdupq_n_s16(0), a2h = vdupq_n_s16(0);
                for (uint32_t k = 0; k < 16; ++k) {
                    const uint8x16_t b = vld1q_u8(p01 + k * 64 + rb);
                    const uint8x16_t b2 = vld1q_u8(p2 + (k >> 1) * 64 + rb);
                    const uint8x16_t lo = vandq_u8(b, mask_0f);
                    const uint8x16_t hi = vshrq_n_u8(b, 4);
                    const uint8x16_t i2 = (k & 1) ? vshrq_n_u8(b2, 4) : vandq_u8(b2, mask_0f);
                    const int8x16_t lutv = vld1q_s8(lutbase + k * 16);
                    const int8x16_t r0 = vqtbl1q_s8(lutv, lo);
                    const int8x16_t r1 = vqtbl1q_s8(lutv, hi);
                    const int8x16_t r2 = vqtbl1q_s8(lutv, i2);
                    a0l = vaddq_s16(a0l, vmovl_s8(vget_low_s8(r0)));
                    a0h = vaddq_s16(a0h, vmovl_s8(vget_high_s8(r0)));
                    a1l = vaddq_s16(a1l, vmovl_s8(vget_low_s8(r1)));
                    a1h = vaddq_s16(a1h, vmovl_s8(vget_high_s8(r1)));
                    a2l = vaddq_s16(a2l, vmovl_s8(vget_low_s8(r2)));
                    a2h = vaddq_s16(a2h, vmovl_s8(vget_high_s8(r2)));
                }
                auto add4 = [&](uint32_t off, int16x4_t f0, int16x4_t f1, int16x4_t f2) {
                    float32x4_t dv = vld1q_f32(d + rb + off);
                    float32x4_t v0 = vcvtq_f32_s32(vmovl_s16(f0));
                    float32x4_t v1 = vcvtq_f32_s32(vmovl_s16(f1));
                    float32x4_t v2f = vcvtq_f32_s32(vmovl_s16(f2));
                    float32x4_t c = vfmaq_f32(vfmaq_f32(v0, v2, v1), v4, v2f);
                    vst1q_f32(d + rb + off, vfmaq_f32(dv, vsx, c));
                };
                add4(0,  vget_low_s16(a0l),  vget_low_s16(a1l),  vget_low_s16(a2l));
                add4(4,  vget_high_s16(a0l), vget_high_s16(a1l), vget_high_s16(a2l));
                add4(8,  vget_low_s16(a0h),  vget_low_s16(a1h),  vget_low_s16(a2h));
                add4(12, vget_high_s16(a0h), vget_high_s16(a1h), vget_high_s16(a2h));
            }
        }
        const uint16_t* sg_ptr = s_base + static_cast<size_t>(g) * 64;
        const int8_t*   zg_ptr = z_base + static_cast<size_t>(g) * 64;
        for (uint32_t r = 0; r < 64; ++r) {
            float sw = fp16_to_fp32(sg_ptr[r]);
            float zq = static_cast<float>(zg_ptr[r]);
            y[r] += sw * (d[r] + (zq * (1.0f / 32.0f)) * sumx_g);
        }
    }
#else
    for (uint32_t g = 0; g < n_g; ++g) {
        for (uint32_t r = 0; r < 64; ++r) d[r] = 0.0f;
        float sumx_g = 0.0f;
        for (uint32_t sub = 0; sub < n_sub; ++sub) {
            const uint32_t sg = g * n_sub + sub;
            const float sx = 0.5f * alut.scale_x[sg];
            sumx_g += alut.sum_x[sg];
            float f0[64], f1[64], f2[64];
            for (uint32_t r = 0; r < 64; ++r) { f0[r] = 0.0f; f1[r] = 0.0f; f2[r] = 0.0f; }
            const uint8_t* p01 = p01_base + (static_cast<size_t>(g) * kq_g + sub * 16) * 64;
            const uint8_t* p2  = p2_base  + (static_cast<size_t>(g) * kq2_g + sub * 8) * 64;
            const int8_t* lutbase = alut.lut + static_cast<size_t>(sg) * 16 * 16;
            for (uint32_t k = 0; k < 16; ++k) {
                const uint8_t* pk  = p01 + k * 64;
                const uint8_t* pk2 = p2 + (k >> 1) * 64;
                const int8_t* lut = lutbase + k * 16;
                if (k & 1) {
                    for (uint32_t r = 0; r < 64; ++r) {
                        uint8_t b = pk[r];
                        f0[r] += lut[b & 0x0F];
                        f1[r] += lut[b >> 4];
                        f2[r] += lut[pk2[r] >> 4];
                    }
                } else {
                    for (uint32_t r = 0; r < 64; ++r) {
                        uint8_t b = pk[r];
                        f0[r] += lut[b & 0x0F];
                        f1[r] += lut[b >> 4];
                        f2[r] += lut[pk2[r] & 0x0F];
                    }
                }
            }
            for (uint32_t r = 0; r < 64; ++r) d[r] += sx * (f0[r] + 2.0f * f1[r] + 4.0f * f2[r]);
        }
        const uint16_t* sg_ptr = s_base + static_cast<size_t>(g) * 64;
        const int8_t*   zg_ptr = z_base + static_cast<size_t>(g) * 64;
        for (uint32_t r = 0; r < 64; ++r) {
            float sw = fp16_to_fp32(sg_ptr[r]);
            float zq = static_cast<float>(zg_ptr[r]);
            y[r] += sw * (d[r] + (zq * (1.0f / 32.0f)) * sumx_g);
        }
    }
#endif
    for (uint32_t r = 0; r < 64; ++r) y64[r] = y[r];
}

static inline void gemv_2bit_tmac_tile(
    const LinearMixedView& W,
    const ActivationLUT& alut,
    float* y,
    const float* bias,
    float alpha,
    float beta,
    uint32_t mt
) {
    const uint32_t n_g   = W.n_g;
    const uint32_t n_sub = W.group_size / 64;
    const uint32_t kq_per_g = W.group_size / 4;

#if defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i idx_lo = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
    const __m512i idx_hi = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
    const __m512 v_alpha = _mm512_set1_ps(alpha);
    const __m512 v_beta  = _mm512_set1_ps(beta);
    const __m512 v_inv32 = _mm512_set1_ps(1.0f / 32.0f);

    __m512 y0 = bias ? _mm512_loadu_ps(bias + mt * 64 + 0)  : _mm512_setzero_ps();
    __m512 y1 = bias ? _mm512_loadu_ps(bias + mt * 64 + 16) : _mm512_setzero_ps();
    __m512 y2 = bias ? _mm512_loadu_ps(bias + mt * 64 + 32) : _mm512_setzero_ps();
    __m512 y3 = bias ? _mm512_loadu_ps(bias + mt * 64 + 48) : _mm512_setzero_ps();

    const uint8_t*  p_base = W.p01    + static_cast<size_t>(mt) * n_g * kq_per_g * 64;
    const uint16_t* s_base = W.scales + static_cast<size_t>(mt) * n_g * 64;
    const int8_t*   z_base = W.zeros  + static_cast<size_t>(mt) * n_g * 64;

    for (uint32_t g = 0; g < n_g; ++g) {
        __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps();
        __m512 d2 = _mm512_setzero_ps(), d3 = _mm512_setzero_ps();
        float sumx_g = 0.0f;

        for (uint32_t sub = 0; sub < n_sub; ++sub) {
            uint32_t sg_idx = g * n_sub + sub;
            sumx_g += alut.sum_x[sg_idx];

            __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
            __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();

            const uint8_t* p_ptr = p_base + static_cast<size_t>(sg_idx) * 16 * 64;
            const int8_t*  l_ptr = alut.lut + static_cast<size_t>(sg_idx) * 16 * 16;

            _mm_prefetch(reinterpret_cast<const char*>(p_ptr + 16 * 64), _MM_HINT_T0);

            for (uint32_t kq = 0; kq < 16; kq += 2) {
                __m512i lut0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(l_ptr + kq * 16)));
                __m512i pk0  = _mm512_load_si512(reinterpret_cast<const __m512i*>(p_ptr + kq * 64));
                __m512i s0   = _mm512_shuffle_epi8(lut0, _mm512_and_si512(pk0, mask_0f));
                __m512i s1   = _mm512_shuffle_epi8(lut0, _mm512_and_si512(_mm512_srli_epi16(pk0, 4), mask_0f));

                __m512i lut1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(l_ptr + (kq + 1) * 16)));
                __m512i pk1  = _mm512_load_si512(reinterpret_cast<const __m512i*>(p_ptr + (kq + 1) * 64));
                s0 = _mm512_add_epi8(s0, _mm512_shuffle_epi8(lut1, _mm512_and_si512(pk1, mask_0f)));
                s1 = _mm512_add_epi8(s1, _mm512_shuffle_epi8(lut1, _mm512_and_si512(_mm512_srli_epi16(pk1, 4), mask_0f)));

                a0_lo = _mm512_add_epi16(a0_lo, _mm512_srai_epi16(_mm512_slli_epi16(s0, 8), 8));
                a0_hi = _mm512_add_epi16(a0_hi, _mm512_srai_epi16(s0, 8));
                a1_lo = _mm512_add_epi16(a1_lo, _mm512_srai_epi16(_mm512_slli_epi16(s1, 8), 8));
                a1_hi = _mm512_add_epi16(a1_hi, _mm512_srai_epi16(s1, 8));
            }
            {
                __m512i u0 = _mm512_unpacklo_epi16(a0_lo, a0_hi);
                __m512i u1 = _mm512_unpackhi_epi16(a0_lo, a0_hi);
                a0_lo = _mm512_permutex2var_epi64(u0, idx_lo, u1);
                a0_hi = _mm512_permutex2var_epi64(u0, idx_hi, u1);
                __m512i v0 = _mm512_unpacklo_epi16(a1_lo, a1_hi);
                __m512i v1 = _mm512_unpackhi_epi16(a1_lo, a1_hi);
                a1_lo = _mm512_permutex2var_epi64(v0, idx_lo, v1);
                a1_hi = _mm512_permutex2var_epi64(v0, idx_hi, v1);
            }
            const __m512 v_sx = _mm512_set1_ps(alut.scale_x[sg_idx]);
            auto acc_sub = [&](__m512& dv, __m256i a0_16, __m256i a1_16) {
                __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(a0_16));
                __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(a1_16));
                __m512 dot_c = _mm512_fmadd_ps(v_alpha, f1, _mm512_mul_ps(v_beta, f0));
                dv = _mm512_fmadd_ps(v_sx, dot_c, dv);
            };
            acc_sub(d0, _mm512_castsi512_si256(a0_lo), _mm512_castsi512_si256(a1_lo));
            acc_sub(d1, _mm512_extracti64x4_epi64(a0_lo, 1), _mm512_extracti64x4_epi64(a1_lo, 1));
            acc_sub(d2, _mm512_castsi512_si256(a0_hi), _mm512_castsi512_si256(a1_hi));
            acc_sub(d3, _mm512_extracti64x4_epi64(a0_hi, 1), _mm512_extracti64x4_epi64(a1_hi, 1));
        }

        const __m512 v_sumx = _mm512_set1_ps(sumx_g);
        const uint16_t* sg = s_base + static_cast<size_t>(g) * 64;
        const int8_t*   zg = z_base + static_cast<size_t>(g) * 64;
        auto fin16 = [&](__m512& yv, __m512 dv, const uint16_t* sp, const int8_t* zp) {
            __m512 sw = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
            __m512 zq = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(zp))));
            __m512 term = _mm512_fmadd_ps(_mm512_mul_ps(zq, v_inv32), v_sumx, dv);
            yv = _mm512_fmadd_ps(sw, term, yv);
        };
        fin16(y0, d0, sg + 0,  zg + 0);
        fin16(y1, d1, sg + 16, zg + 16);
        fin16(y2, d2, sg + 32, zg + 32);
        fin16(y3, d3, sg + 48, zg + 48);
    }

    _mm512_storeu_ps(y + mt * 64 + 0,  y0);
    _mm512_storeu_ps(y + mt * 64 + 16, y1);
    _mm512_storeu_ps(y + mt * 64 + 32, y2);
    _mm512_storeu_ps(y + mt * 64 + 48, y3);
#else
    gemv_2bit_tile_scalar(W, alut, y + mt * 64, bias ? bias + mt * 64 : nullptr, alpha, beta, mt);
#endif
}

static inline void gemv_3bit_tmac_tile(
    const LinearMixedView& W,
    const ActivationLUT& alut,
    float* y,
    const float* bias,
    uint32_t mt
) {
    const uint32_t n_g   = W.n_g;
    const uint32_t n_sub = W.group_size / 64;
    const uint32_t kq_per_g  = W.group_size / 4;
    const uint32_t kq2_per_g = kq_per_g / 2;

#if defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i idx_lo = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
    const __m512i idx_hi = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
    const __m512 v_inv32 = _mm512_set1_ps(1.0f / 32.0f);

    __m512 y0 = bias ? _mm512_loadu_ps(bias + mt * 64 + 0)  : _mm512_setzero_ps();
    __m512 y1 = bias ? _mm512_loadu_ps(bias + mt * 64 + 16) : _mm512_setzero_ps();
    __m512 y2 = bias ? _mm512_loadu_ps(bias + mt * 64 + 32) : _mm512_setzero_ps();
    __m512 y3 = bias ? _mm512_loadu_ps(bias + mt * 64 + 48) : _mm512_setzero_ps();

    const uint8_t*  p01_base = W.p01    + static_cast<size_t>(mt) * n_g * kq_per_g * 64;
    const uint8_t*  p2_base  = W.p2     + static_cast<size_t>(mt) * n_g * kq2_per_g * 64;
    const uint16_t* s_base   = W.scales + static_cast<size_t>(mt) * n_g * 64;
    const int8_t*   z_base   = W.zeros  + static_cast<size_t>(mt) * n_g * 64;

    for (uint32_t g = 0; g < n_g; ++g) {
        __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps();
        __m512 d2 = _mm512_setzero_ps(), d3 = _mm512_setzero_ps();
        float sumx_g = 0.0f;

        for (uint32_t sub = 0; sub < n_sub; ++sub) {
            uint32_t sg_idx = g * n_sub + sub;
            sumx_g += alut.sum_x[sg_idx];

            __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
            __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
            __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();

            const uint8_t* p01_ptr = p01_base + static_cast<size_t>(sg_idx) * 16 * 64;
            const uint8_t* p2_ptr  = p2_base  + static_cast<size_t>(sg_idx) * 8 * 64;
            const int8_t*  l_ptr   = alut.lut + static_cast<size_t>(sg_idx) * 16 * 16;

            _mm_prefetch(reinterpret_cast<const char*>(p01_ptr + 16 * 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2_ptr  +  8 * 64), _MM_HINT_T0);

            for (uint32_t p = 0; p < 8; ++p) {
                __m512i pk2_pair = _mm512_load_si512(reinterpret_cast<const __m512i*>(p2_ptr + p * 64));
                uint32_t kq0 = 2 * p;
                __m512i lut0   = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(l_ptr + kq0 * 16)));
                __m512i pk01_0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(p01_ptr + kq0 * 64));
                __m512i s0 = _mm512_shuffle_epi8(lut0, _mm512_and_si512(pk01_0, mask_0f));
                __m512i s1 = _mm512_shuffle_epi8(lut0, _mm512_and_si512(_mm512_srli_epi16(pk01_0, 4), mask_0f));
                __m512i s2 = _mm512_shuffle_epi8(lut0, _mm512_and_si512(pk2_pair, mask_0f));

                uint32_t kq1 = kq0 + 1;
                __m512i lut1   = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(l_ptr + kq1 * 16)));
                __m512i pk01_1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(p01_ptr + kq1 * 64));
                s0 = _mm512_add_epi8(s0, _mm512_shuffle_epi8(lut1, _mm512_and_si512(pk01_1, mask_0f)));
                s1 = _mm512_add_epi8(s1, _mm512_shuffle_epi8(lut1, _mm512_and_si512(_mm512_srli_epi16(pk01_1, 4), mask_0f)));
                s2 = _mm512_add_epi8(s2, _mm512_shuffle_epi8(lut1, _mm512_and_si512(_mm512_srli_epi16(pk2_pair, 4), mask_0f)));

                a0_lo = _mm512_add_epi16(a0_lo, _mm512_srai_epi16(_mm512_slli_epi16(s0, 8), 8));
                a0_hi = _mm512_add_epi16(a0_hi, _mm512_srai_epi16(s0, 8));
                a1_lo = _mm512_add_epi16(a1_lo, _mm512_srai_epi16(_mm512_slli_epi16(s1, 8), 8));
                a1_hi = _mm512_add_epi16(a1_hi, _mm512_srai_epi16(s1, 8));
                a2_lo = _mm512_add_epi16(a2_lo, _mm512_srai_epi16(_mm512_slli_epi16(s2, 8), 8));
                a2_hi = _mm512_add_epi16(a2_hi, _mm512_srai_epi16(s2, 8));
            }
            // Exact INT16 bit-plane fusion BEFORE de-interleaving (only 1 de-interleave for all 3 planes!)
            __m512i c_ev = _mm512_add_epi16(_mm512_add_epi16(a0_lo, _mm512_slli_epi16(a1_lo, 1)), _mm512_slli_epi16(a2_lo, 2));
            __m512i c_od = _mm512_add_epi16(_mm512_add_epi16(a0_hi, _mm512_slli_epi16(a1_hi, 1)), _mm512_slli_epi16(a2_hi, 2));
            __m512i u0 = _mm512_unpacklo_epi16(c_ev, c_od);
            __m512i u1 = _mm512_unpackhi_epi16(c_ev, c_od);
            __m512i c_lo = _mm512_permutex2var_epi64(u0, idx_lo, u1);
            __m512i c_hi = _mm512_permutex2var_epi64(u0, idx_hi, u1);

            const __m512 v_sx_half = _mm512_set1_ps(0.5f * alut.scale_x[sg_idx]);
            d0 = _mm512_fmadd_ps(v_sx_half, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(c_lo))), d0);
            d1 = _mm512_fmadd_ps(v_sx_half, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(c_lo, 1))), d1);
            d2 = _mm512_fmadd_ps(v_sx_half, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(c_hi))), d2);
            d3 = _mm512_fmadd_ps(v_sx_half, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(c_hi, 1))), d3);
        }

        const __m512 v_sumx = _mm512_set1_ps(sumx_g);
        const uint16_t* sg = s_base + static_cast<size_t>(g) * 64;
        const int8_t*   zg = z_base + static_cast<size_t>(g) * 64;
        auto fin16 = [&](__m512& yv, __m512 dv, const uint16_t* sp, const int8_t* zp) {
            __m512 sw = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
            __m512 zq = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(zp))));
            __m512 term = _mm512_fmadd_ps(_mm512_mul_ps(zq, v_inv32), v_sumx, dv);
            yv = _mm512_fmadd_ps(sw, term, yv);
        };
        fin16(y0, d0, sg + 0,  zg + 0);
        fin16(y1, d1, sg + 16, zg + 16);
        fin16(y2, d2, sg + 32, zg + 32);
        fin16(y3, d3, sg + 48, zg + 48);
    }

    _mm512_storeu_ps(y + mt * 64 + 0,  y0);
    _mm512_storeu_ps(y + mt * 64 + 16, y1);
    _mm512_storeu_ps(y + mt * 64 + 32, y2);
    _mm512_storeu_ps(y + mt * 64 + 48, y3);
#else
    gemv_3bit_tile_scalar(W, alut, y + mt * 64, bias ? bias + mt * 64 : nullptr, mt);
#endif
}

// Dispatch helpers for inside an active #pragma omp parallel region
static inline void gemv_mixed_omp_nowait(
    const LinearMixedView& W,
    const ActivationLUT& alut,
    float* y,
    const float* bias,
    float alpha,
    float beta
) {
    const uint32_t n_mt = W.n_mt;
    if (W.bits == 3) {
        #pragma omp for schedule(static) nowait
        for (uint32_t mt = 0; mt < n_mt; ++mt) {
            gemv_3bit_tmac_tile(W, alut, y, bias, mt);
        }
    } else {
        #pragma omp for schedule(static) nowait
        for (uint32_t mt = 0; mt < n_mt; ++mt) {
            gemv_2bit_tmac_tile(W, alut, y, bias, alpha, beta, mt);
        }
    }
}

static inline void gemv_mixed_omp(
    const LinearMixedView& W,
    const ActivationLUT& alut,
    float* y,
    const float* bias,
    float alpha,
    float beta
) {
    const uint32_t n_mt = W.n_mt;
    if (W.bits == 3) {
        #pragma omp for schedule(static)
        for (uint32_t mt = 0; mt < n_mt; ++mt) {
            gemv_3bit_tmac_tile(W, alut, y, bias, mt);
        }
    } else {
        #pragma omp for schedule(static)
        for (uint32_t mt = 0; mt < n_mt; ++mt) {
            gemv_2bit_tmac_tile(W, alut, y, bias, alpha, beta, mt);
        }
    }
}


// ============================================================================
// Batched AVX-512 T-MAC LUT-GEMM Kernels (v4.0 — L1-Resident Pre-Extracted Nibble Reuse)
// Loads packed weights ONCE from DRAM and unpacks nibbles ONCE per subgroup for up to B=64 tokens!
// ============================================================================
static constexpr uint32_t PREFILL_MAX_B = 64;

static inline void gemm_2bit_tmac_tile_batch(
    const LinearMixedView& W,
    const ActivationLUT* aluts,
    uint32_t B,
    float* Y_batch,
    uint32_t M_stride,
    const float* bias,
    float alpha,
    float beta,
    uint32_t mt
) {
    const uint32_t n_g      = W.n_g;
    const uint32_t n_sub    = W.group_size / 64;
    const uint32_t kq_per_g = W.group_size / 4;

#if defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i idx_lo  = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
    const __m512i idx_hi  = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
    const __m512 v_alpha  = _mm512_set1_ps(alpha);
    const __m512 v_beta   = _mm512_set1_ps(beta);
    const __m512 v_inv32  = _mm512_set1_ps(1.0f / 32.0f);

    alignas(64) float Y_tile[PREFILL_MAX_B][64];
    alignas(64) float D_tile[PREFILL_MAX_B][64];
    alignas(64) float sumx_b[PREFILL_MAX_B];

    if (bias) {
        __m512 b0 = _mm512_loadu_ps(bias + mt * 64 + 0);
        __m512 b1 = _mm512_loadu_ps(bias + mt * 64 + 16);
        __m512 b2 = _mm512_loadu_ps(bias + mt * 64 + 32);
        __m512 b3 = _mm512_loadu_ps(bias + mt * 64 + 48);
        for (uint32_t b = 0; b < B; ++b) {
            _mm512_store_ps(Y_tile[b] + 0,  b0);
            _mm512_store_ps(Y_tile[b] + 16, b1);
            _mm512_store_ps(Y_tile[b] + 32, b2);
            _mm512_store_ps(Y_tile[b] + 48, b3);
        }
    } else {
        std::memset(Y_tile, 0, B * 64 * sizeof(float));
    }

    const uint8_t*  p_base = W.p01    + static_cast<size_t>(mt) * n_g * kq_per_g * 64;
    const uint16_t* s_base = W.scales + static_cast<size_t>(mt) * n_g * 64;
    const int8_t*   z_base = W.zeros  + static_cast<size_t>(mt) * n_g * 64;

    alignas(64) __m512i i0_arr[16];
    alignas(64) __m512i i1_arr[16];

    for (uint32_t g = 0; g < n_g; ++g) {
        std::memset(D_tile, 0, B * 64 * sizeof(float));
        std::memset(sumx_b, 0, B * sizeof(float));

        for (uint32_t sub = 0; sub < n_sub; ++sub) {
            uint32_t sg_idx = g * n_sub + sub;
            const uint8_t* p_ptr = p_base + static_cast<size_t>(sg_idx) * 16 * 64;

            // Pre-extract 16 nibble index vectors ONCE for all B tokens!
            for (uint32_t kq = 0; kq < 16; ++kq) {
                __m512i pk = _mm512_load_si512(reinterpret_cast<const __m512i*>(p_ptr + kq * 64));
                i0_arr[kq] = _mm512_and_si512(pk, mask_0f);
                i1_arr[kq] = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask_0f);
            }

            for (uint32_t b = 0; b < B; ++b) {
                sumx_b[b] += aluts[b].sum_x[sg_idx];
                const int8_t* l_ptr = aluts[b].lut + static_cast<size_t>(sg_idx) * 16 * 16;

                __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
                __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();

                for (uint32_t kq = 0; kq < 16; kq += 2) {
                    __m512i lut0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(l_ptr + kq * 16)));
                    __m512i s0   = _mm512_shuffle_epi8(lut0, i0_arr[kq]);
                    __m512i s1   = _mm512_shuffle_epi8(lut0, i1_arr[kq]);

                    __m512i lut1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(l_ptr + (kq + 1) * 16)));
                    s0 = _mm512_add_epi8(s0, _mm512_shuffle_epi8(lut1, i0_arr[kq + 1]));
                    s1 = _mm512_add_epi8(s1, _mm512_shuffle_epi8(lut1, i1_arr[kq + 1]));

                    a0_lo = _mm512_add_epi16(a0_lo, _mm512_srai_epi16(_mm512_slli_epi16(s0, 8), 8));
                    a0_hi = _mm512_add_epi16(a0_hi, _mm512_srai_epi16(s0, 8));
                    a1_lo = _mm512_add_epi16(a1_lo, _mm512_srai_epi16(_mm512_slli_epi16(s1, 8), 8));
                    a1_hi = _mm512_add_epi16(a1_hi, _mm512_srai_epi16(s1, 8));
                }
                __m512i u0 = _mm512_unpacklo_epi16(a0_lo, a0_hi);
                __m512i u1 = _mm512_unpackhi_epi16(a0_lo, a0_hi);
                a0_lo = _mm512_permutex2var_epi64(u0, idx_lo, u1);
                a0_hi = _mm512_permutex2var_epi64(u0, idx_hi, u1);
                __m512i v0 = _mm512_unpacklo_epi16(a1_lo, a1_hi);
                __m512i v1 = _mm512_unpackhi_epi16(a1_lo, a1_hi);
                a1_lo = _mm512_permutex2var_epi64(v0, idx_lo, v1);
                a1_hi = _mm512_permutex2var_epi64(v0, idx_hi, v1);

                const __m512 v_sx = _mm512_set1_ps(aluts[b].scale_x[sg_idx]);
                auto acc_sub = [&](float* dp, __m256i a0_16, __m256i a1_16) {
                    __m512 dv = _mm512_load_ps(dp);
                    __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(a0_16));
                    __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(a1_16));
                    __m512 dot_c = _mm512_fmadd_ps(v_alpha, f1, _mm512_mul_ps(v_beta, f0));
                    _mm512_store_ps(dp, _mm512_fmadd_ps(v_sx, dot_c, dv));
                };
                acc_sub(D_tile[b] + 0,  _mm512_castsi512_si256(a0_lo), _mm512_castsi512_si256(a1_lo));
                acc_sub(D_tile[b] + 16, _mm512_extracti64x4_epi64(a0_lo, 1), _mm512_extracti64x4_epi64(a1_lo, 1));
                acc_sub(D_tile[b] + 32, _mm512_castsi512_si256(a0_hi), _mm512_castsi512_si256(a1_hi));
                acc_sub(D_tile[b] + 48, _mm512_extracti64x4_epi64(a0_hi, 1), _mm512_extracti64x4_epi64(a1_hi, 1));
            }
        }

        const uint16_t* sg = s_base + static_cast<size_t>(g) * 64;
        const int8_t*   zg = z_base + static_cast<size_t>(g) * 64;
        __m512 sw0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sg + 0)));
        __m512 sw1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sg + 16)));
        __m512 sw2 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sg + 32)));
        __m512 sw3 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sg + 48)));
        __m512 zq0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(zg + 0)))),  v_inv32);
        __m512 zq1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(zg + 16)))), v_inv32);
        __m512 zq2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(zg + 32)))), v_inv32);
        __m512 zq3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(zg + 48)))), v_inv32);

        for (uint32_t b = 0; b < B; ++b) {
            __m512 v_sumx = _mm512_set1_ps(sumx_b[b]);
            _mm512_store_ps(Y_tile[b] + 0,  _mm512_fmadd_ps(sw0, _mm512_fmadd_ps(zq0, v_sumx, _mm512_load_ps(D_tile[b] + 0)),  _mm512_load_ps(Y_tile[b] + 0)));
            _mm512_store_ps(Y_tile[b] + 16, _mm512_fmadd_ps(sw1, _mm512_fmadd_ps(zq1, v_sumx, _mm512_load_ps(D_tile[b] + 16)), _mm512_load_ps(Y_tile[b] + 16)));
            _mm512_store_ps(Y_tile[b] + 32, _mm512_fmadd_ps(sw2, _mm512_fmadd_ps(zq2, v_sumx, _mm512_load_ps(D_tile[b] + 32)), _mm512_load_ps(Y_tile[b] + 32)));
            _mm512_store_ps(Y_tile[b] + 48, _mm512_fmadd_ps(sw3, _mm512_fmadd_ps(zq3, v_sumx, _mm512_load_ps(D_tile[b] + 48)), _mm512_load_ps(Y_tile[b] + 48)));
        }
    }

    for (uint32_t b = 0; b < B; ++b) {
        float* dst = Y_batch + static_cast<size_t>(b) * M_stride + mt * 64;
        _mm512_storeu_ps(dst + 0,  _mm512_load_ps(Y_tile[b] + 0));
        _mm512_storeu_ps(dst + 16, _mm512_load_ps(Y_tile[b] + 16));
        _mm512_storeu_ps(dst + 32, _mm512_load_ps(Y_tile[b] + 32));
        _mm512_storeu_ps(dst + 48, _mm512_load_ps(Y_tile[b] + 48));
    }
#else
    for (uint32_t b = 0; b < B; ++b) {
        gemv_2bit_tile_scalar(W, aluts[b], Y_batch + static_cast<size_t>(b) * M_stride + mt * 64,
                              bias ? bias + mt * 64 : nullptr, alpha, beta, mt);
    }
#endif
}

static inline void gemm_3bit_tmac_tile_batch(
    const LinearMixedView& W,
    const ActivationLUT* aluts,
    uint32_t B,
    float* Y_batch,
    uint32_t M_stride,
    const float* bias,
    uint32_t mt
) {
    const uint32_t n_g       = W.n_g;
    const uint32_t n_sub     = W.group_size / 64;
    const uint32_t kq_per_g  = W.group_size / 4;
    const uint32_t kq2_per_g = kq_per_g / 2;

#if defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i idx_lo  = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
    const __m512i idx_hi  = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
    const __m512 v_inv32  = _mm512_set1_ps(1.0f / 32.0f);

    alignas(64) float Y_tile[PREFILL_MAX_B][64];
    alignas(64) float D_tile[PREFILL_MAX_B][64];
    alignas(64) float sumx_b[PREFILL_MAX_B];

    if (bias) {
        __m512 b0 = _mm512_loadu_ps(bias + mt * 64 + 0);
        __m512 b1 = _mm512_loadu_ps(bias + mt * 64 + 16);
        __m512 b2 = _mm512_loadu_ps(bias + mt * 64 + 32);
        __m512 b3 = _mm512_loadu_ps(bias + mt * 64 + 48);
        for (uint32_t b = 0; b < B; ++b) {
            _mm512_store_ps(Y_tile[b] + 0,  b0);
            _mm512_store_ps(Y_tile[b] + 16, b1);
            _mm512_store_ps(Y_tile[b] + 32, b2);
            _mm512_store_ps(Y_tile[b] + 48, b3);
        }
    } else {
        std::memset(Y_tile, 0, B * 64 * sizeof(float));
    }

    const uint8_t*  p01_base = W.p01    + static_cast<size_t>(mt) * n_g * kq_per_g * 64;
    const uint8_t*  p2_base  = W.p2     + static_cast<size_t>(mt) * n_g * kq2_per_g * 64;
    const uint16_t* s_base   = W.scales + static_cast<size_t>(mt) * n_g * 64;
    const int8_t*   z_base   = W.zeros  + static_cast<size_t>(mt) * n_g * 64;

    alignas(64) __m512i i0_arr[16];
    alignas(64) __m512i i1_arr[16];
    alignas(64) __m512i i2_arr[16];

    for (uint32_t g = 0; g < n_g; ++g) {
        std::memset(D_tile, 0, B * 64 * sizeof(float));
        std::memset(sumx_b, 0, B * sizeof(float));

        for (uint32_t sub = 0; sub < n_sub; ++sub) {
            uint32_t sg_idx = g * n_sub + sub;
            const uint8_t* p01_ptr = p01_base + static_cast<size_t>(sg_idx) * 16 * 64;
            const uint8_t* p2_ptr  = p2_base  + static_cast<size_t>(sg_idx) * 8 * 64;

            // Pre-extract 3x16 nibble index vectors ONCE for all B tokens (3 KB in L1)!
            for (uint32_t p = 0; p < 8; ++p) {
                __m512i pk2_pair = _mm512_load_si512(reinterpret_cast<const __m512i*>(p2_ptr + p * 64));
                uint32_t kq0 = 2 * p, kq1 = kq0 + 1;
                __m512i pk01_0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(p01_ptr + kq0 * 64));
                __m512i pk01_1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(p01_ptr + kq1 * 64));
                i0_arr[kq0] = _mm512_and_si512(pk01_0, mask_0f);
                i1_arr[kq0] = _mm512_and_si512(_mm512_srli_epi16(pk01_0, 4), mask_0f);
                i2_arr[kq0] = _mm512_and_si512(pk2_pair, mask_0f);
                i0_arr[kq1] = _mm512_and_si512(pk01_1, mask_0f);
                i1_arr[kq1] = _mm512_and_si512(_mm512_srli_epi16(pk01_1, 4), mask_0f);
                i2_arr[kq1] = _mm512_and_si512(_mm512_srli_epi16(pk2_pair, 4), mask_0f);
            }

            uint32_t b = 0;
            for (; b + 1 < B; b += 2) {
                sumx_b[b]     += aluts[b].sum_x[sg_idx];
                sumx_b[b + 1] += aluts[b + 1].sum_x[sg_idx];
                const int8_t* lp0 = aluts[b].lut     + static_cast<size_t>(sg_idx) * 256;
                const int8_t* lp1 = aluts[b + 1].lut + static_cast<size_t>(sg_idx) * 256;
                if (b + 3 < B) {
                    _mm_prefetch(reinterpret_cast<const char*>(aluts[b + 2].lut + static_cast<size_t>(sg_idx) * 256), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(aluts[b + 3].lut + static_cast<size_t>(sg_idx) * 256), _MM_HINT_T0);
                }

                __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
                __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
                __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();
                __m512i b0_lo = _mm512_setzero_si512(), b0_hi = _mm512_setzero_si512();
                __m512i b1_lo = _mm512_setzero_si512(), b1_hi = _mm512_setzero_si512();
                __m512i b2_lo = _mm512_setzero_si512(), b2_hi = _mm512_setzero_si512();

                for (uint32_t kq = 0; kq < 16; kq += 2) {
                    __m512i w0_0 = i0_arr[kq], w1_0 = i1_arr[kq], w2_0 = i2_arr[kq];
                    __m512i w0_1 = i0_arr[kq + 1], w1_1 = i1_arr[kq + 1], w2_1 = i2_arr[kq + 1];

                    __m512i l0a = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lp0 + kq * 16)));
                    __m512i l1a = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lp0 + (kq + 1) * 16)));
                    __m512i s0 = _mm512_add_epi8(_mm512_shuffle_epi8(l0a, w0_0), _mm512_shuffle_epi8(l1a, w0_1));
                    __m512i s1 = _mm512_add_epi8(_mm512_shuffle_epi8(l0a, w1_0), _mm512_shuffle_epi8(l1a, w1_1));
                    __m512i s2 = _mm512_add_epi8(_mm512_shuffle_epi8(l0a, w2_0), _mm512_shuffle_epi8(l1a, w2_1));
                    a0_lo = _mm512_add_epi16(a0_lo, _mm512_srai_epi16(_mm512_slli_epi16(s0, 8), 8));
                    a0_hi = _mm512_add_epi16(a0_hi, _mm512_srai_epi16(s0, 8));
                    a1_lo = _mm512_add_epi16(a1_lo, _mm512_srai_epi16(_mm512_slli_epi16(s1, 8), 8));
                    a1_hi = _mm512_add_epi16(a1_hi, _mm512_srai_epi16(s1, 8));
                    a2_lo = _mm512_add_epi16(a2_lo, _mm512_srai_epi16(_mm512_slli_epi16(s2, 8), 8));
                    a2_hi = _mm512_add_epi16(a2_hi, _mm512_srai_epi16(s2, 8));

                    __m512i l0b = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lp1 + kq * 16)));
                    __m512i l1b = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lp1 + (kq + 1) * 16)));
                    __m512i t0 = _mm512_add_epi8(_mm512_shuffle_epi8(l0b, w0_0), _mm512_shuffle_epi8(l1b, w0_1));
                    __m512i t1 = _mm512_add_epi8(_mm512_shuffle_epi8(l0b, w1_0), _mm512_shuffle_epi8(l1b, w1_1));
                    __m512i t2 = _mm512_add_epi8(_mm512_shuffle_epi8(l0b, w2_0), _mm512_shuffle_epi8(l1b, w2_1));
                    b0_lo = _mm512_add_epi16(b0_lo, _mm512_srai_epi16(_mm512_slli_epi16(t0, 8), 8));
                    b0_hi = _mm512_add_epi16(b0_hi, _mm512_srai_epi16(t0, 8));
                    b1_lo = _mm512_add_epi16(b1_lo, _mm512_srai_epi16(_mm512_slli_epi16(t1, 8), 8));
                    b1_hi = _mm512_add_epi16(b1_hi, _mm512_srai_epi16(t1, 8));
                    b2_lo = _mm512_add_epi16(b2_lo, _mm512_srai_epi16(_mm512_slli_epi16(t2, 8), 8));
                    b2_hi = _mm512_add_epi16(b2_hi, _mm512_srai_epi16(t2, 8));
                }
                {
                    __m512i c_ev = _mm512_add_epi16(_mm512_add_epi16(a0_lo, _mm512_slli_epi16(a1_lo, 1)), _mm512_slli_epi16(a2_lo, 2));
                    __m512i c_od = _mm512_add_epi16(_mm512_add_epi16(a0_hi, _mm512_slli_epi16(a1_hi, 1)), _mm512_slli_epi16(a2_hi, 2));
                    __m512i u0 = _mm512_unpacklo_epi16(c_ev, c_od), u1 = _mm512_unpackhi_epi16(c_ev, c_od);
                    __m512i c_lo = _mm512_permutex2var_epi64(u0, idx_lo, u1), c_hi = _mm512_permutex2var_epi64(u0, idx_hi, u1);
                    const __m512 vsx = _mm512_set1_ps(0.5f * aluts[b].scale_x[sg_idx]);
                    _mm512_store_ps(D_tile[b] + 0,  _mm512_fmadd_ps(vsx, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(c_lo))),      _mm512_load_ps(D_tile[b] + 0)));
                    _mm512_store_ps(D_tile[b] + 16, _mm512_fmadd_ps(vsx, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(c_lo, 1))), _mm512_load_ps(D_tile[b] + 16)));
                    _mm512_store_ps(D_tile[b] + 32, _mm512_fmadd_ps(vsx, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(c_hi))),      _mm512_load_ps(D_tile[b] + 32)));
                    _mm512_store_ps(D_tile[b] + 48, _mm512_fmadd_ps(vsx, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(c_hi, 1))), _mm512_load_ps(D_tile[b] + 48)));
                }
                {
                    __m512i c_ev = _mm512_add_epi16(_mm512_add_epi16(b0_lo, _mm512_slli_epi16(b1_lo, 1)), _mm512_slli_epi16(b2_lo, 2));
                    __m512i c_od = _mm512_add_epi16(_mm512_add_epi16(b0_hi, _mm512_slli_epi16(b1_hi, 1)), _mm512_slli_epi16(b2_hi, 2));
                    __m512i u0 = _mm512_unpacklo_epi16(c_ev, c_od), u1 = _mm512_unpackhi_epi16(c_ev, c_od);
                    __m512i c_lo = _mm512_permutex2var_epi64(u0, idx_lo, u1), c_hi = _mm512_permutex2var_epi64(u0, idx_hi, u1);
                    const __m512 vsx = _mm512_set1_ps(0.5f * aluts[b + 1].scale_x[sg_idx]);
                    _mm512_store_ps(D_tile[b + 1] + 0,  _mm512_fmadd_ps(vsx, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(c_lo))),      _mm512_load_ps(D_tile[b + 1] + 0)));
                    _mm512_store_ps(D_tile[b + 1] + 16, _mm512_fmadd_ps(vsx, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(c_lo, 1))), _mm512_load_ps(D_tile[b + 1] + 16)));
                    _mm512_store_ps(D_tile[b + 1] + 32, _mm512_fmadd_ps(vsx, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(c_hi))),      _mm512_load_ps(D_tile[b + 1] + 32)));
                    _mm512_store_ps(D_tile[b + 1] + 48, _mm512_fmadd_ps(vsx, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(c_hi, 1))), _mm512_load_ps(D_tile[b + 1] + 48)));
                }
            }
            for (; b < B; ++b) {
                sumx_b[b] += aluts[b].sum_x[sg_idx];
                const int8_t* l_ptr = aluts[b].lut + static_cast<size_t>(sg_idx) * 256;
                __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
                __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
                __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();
                for (uint32_t kq = 0; kq < 16; kq += 2) {
                    __m512i lut0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(l_ptr + kq * 16)));
                    __m512i s0 = _mm512_shuffle_epi8(lut0, i0_arr[kq]);
                    __m512i s1 = _mm512_shuffle_epi8(lut0, i1_arr[kq]);
                    __m512i s2 = _mm512_shuffle_epi8(lut0, i2_arr[kq]);
                    __m512i lut1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(l_ptr + (kq + 1) * 16)));
                    s0 = _mm512_add_epi8(s0, _mm512_shuffle_epi8(lut1, i0_arr[kq + 1]));
                    s1 = _mm512_add_epi8(s1, _mm512_shuffle_epi8(lut1, i1_arr[kq + 1]));
                    s2 = _mm512_add_epi8(s2, _mm512_shuffle_epi8(lut1, i2_arr[kq + 1]));
                    a0_lo = _mm512_add_epi16(a0_lo, _mm512_srai_epi16(_mm512_slli_epi16(s0, 8), 8));
                    a0_hi = _mm512_add_epi16(a0_hi, _mm512_srai_epi16(s0, 8));
                    a1_lo = _mm512_add_epi16(a1_lo, _mm512_srai_epi16(_mm512_slli_epi16(s1, 8), 8));
                    a1_hi = _mm512_add_epi16(a1_hi, _mm512_srai_epi16(s1, 8));
                    a2_lo = _mm512_add_epi16(a2_lo, _mm512_srai_epi16(_mm512_slli_epi16(s2, 8), 8));
                    a2_hi = _mm512_add_epi16(a2_hi, _mm512_srai_epi16(s2, 8));
                }
                __m512i c_ev = _mm512_add_epi16(_mm512_add_epi16(a0_lo, _mm512_slli_epi16(a1_lo, 1)), _mm512_slli_epi16(a2_lo, 2));
                __m512i c_od = _mm512_add_epi16(_mm512_add_epi16(a0_hi, _mm512_slli_epi16(a1_hi, 1)), _mm512_slli_epi16(a2_hi, 2));
                __m512i u0 = _mm512_unpacklo_epi16(c_ev, c_od);
                __m512i u1 = _mm512_unpackhi_epi16(c_ev, c_od);
                __m512i c_lo = _mm512_permutex2var_epi64(u0, idx_lo, u1);
                __m512i c_hi = _mm512_permutex2var_epi64(u0, idx_hi, u1);

                const __m512 v_sx_half = _mm512_set1_ps(0.5f * aluts[b].scale_x[sg_idx]);
                _mm512_store_ps(D_tile[b] + 0,  _mm512_fmadd_ps(v_sx_half, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(c_lo))),      _mm512_load_ps(D_tile[b] + 0)));
                _mm512_store_ps(D_tile[b] + 16, _mm512_fmadd_ps(v_sx_half, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(c_lo, 1))), _mm512_load_ps(D_tile[b] + 16)));
                _mm512_store_ps(D_tile[b] + 32, _mm512_fmadd_ps(v_sx_half, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(c_hi))),      _mm512_load_ps(D_tile[b] + 32)));
                _mm512_store_ps(D_tile[b] + 48, _mm512_fmadd_ps(v_sx_half, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(c_hi, 1))), _mm512_load_ps(D_tile[b] + 48)));
            }
        }

        const uint16_t* sg = s_base + static_cast<size_t>(g) * 64;
        const int8_t*   zg = z_base + static_cast<size_t>(g) * 64;
        __m512 sw0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sg + 0)));
        __m512 sw1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sg + 16)));
        __m512 sw2 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sg + 32)));
        __m512 sw3 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sg + 48)));
        __m512 zq0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(zg + 0)))),  v_inv32);
        __m512 zq1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(zg + 16)))), v_inv32);
        __m512 zq2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(zg + 32)))), v_inv32);
        __m512 zq3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(zg + 48)))), v_inv32);

        for (uint32_t b = 0; b < B; ++b) {
            __m512 v_sumx = _mm512_set1_ps(sumx_b[b]);
            _mm512_store_ps(Y_tile[b] + 0,  _mm512_fmadd_ps(sw0, _mm512_fmadd_ps(zq0, v_sumx, _mm512_load_ps(D_tile[b] + 0)),  _mm512_load_ps(Y_tile[b] + 0)));
            _mm512_store_ps(Y_tile[b] + 16, _mm512_fmadd_ps(sw1, _mm512_fmadd_ps(zq1, v_sumx, _mm512_load_ps(D_tile[b] + 16)), _mm512_load_ps(Y_tile[b] + 16)));
            _mm512_store_ps(Y_tile[b] + 32, _mm512_fmadd_ps(sw2, _mm512_fmadd_ps(zq2, v_sumx, _mm512_load_ps(D_tile[b] + 32)), _mm512_load_ps(Y_tile[b] + 32)));
            _mm512_store_ps(Y_tile[b] + 48, _mm512_fmadd_ps(sw3, _mm512_fmadd_ps(zq3, v_sumx, _mm512_load_ps(D_tile[b] + 48)), _mm512_load_ps(Y_tile[b] + 48)));
        }
    }

    for (uint32_t b = 0; b < B; ++b) {
        float* dst = Y_batch + static_cast<size_t>(b) * M_stride + mt * 64;
        _mm512_storeu_ps(dst + 0,  _mm512_load_ps(Y_tile[b] + 0));
        _mm512_storeu_ps(dst + 16, _mm512_load_ps(Y_tile[b] + 16));
        _mm512_storeu_ps(dst + 32, _mm512_load_ps(Y_tile[b] + 32));
        _mm512_storeu_ps(dst + 48, _mm512_load_ps(Y_tile[b] + 48));
    }
#else
    for (uint32_t b = 0; b < B; ++b) {
        gemv_3bit_tile_scalar(W, aluts[b], Y_batch + static_cast<size_t>(b) * M_stride + mt * 64,
                              bias ? bias + mt * 64 : nullptr, mt);
    }
#endif
}

static inline void gemm_mixed_omp_nowait(
    const LinearMixedView& W,
    const ActivationLUT* aluts,
    uint32_t B,
    float* Y_batch,
    uint32_t M_stride,
    const float* bias,
    float alpha,
    float beta
) {
    const uint32_t n_mt = W.n_mt;
    if (W.bits == 3) {
        #pragma omp for schedule(static) nowait
        for (uint32_t mt = 0; mt < n_mt; ++mt) {
            gemm_3bit_tmac_tile_batch(W, aluts, B, Y_batch, M_stride, bias, mt);
        }
    } else {
        #pragma omp for schedule(static) nowait
        for (uint32_t mt = 0; mt < n_mt; ++mt) {
            gemm_2bit_tmac_tile_batch(W, aluts, B, Y_batch, M_stride, bias, alpha, beta, mt);
        }
    }
}

static inline void gemm_mixed_omp(
    const LinearMixedView& W,
    const ActivationLUT* aluts,
    uint32_t B,
    float* Y_batch,
    uint32_t M_stride,
    const float* bias,
    float alpha,
    float beta
) {
    const uint32_t n_mt = W.n_mt;
    if (W.bits == 3) {
        #pragma omp for schedule(static)
        for (uint32_t mt = 0; mt < n_mt; ++mt) {
            gemm_3bit_tmac_tile_batch(W, aluts, B, Y_batch, M_stride, bias, mt);
        }
    } else {
        #pragma omp for schedule(static)
        for (uint32_t mt = 0; mt < n_mt; ++mt) {
            gemm_2bit_tmac_tile_batch(W, aluts, B, Y_batch, M_stride, bias, alpha, beta, mt);
        }
    }
}

// ============================================================================
// Tiered Tied Embedding Lookup & 2-Step INT8 AVX-512 LM-Head LUT-GEMV
// ============================================================================
static void embed_lookup(const BlutModel& m, uint32_t token_id, float* out) {
    const uint32_t D = m.hdr.hidden_size;
    const uint32_t eg = m.hdr.emb_group_size;
    const uint32_t n_eg = D / eg;
    const uint32_t kq_eg = eg / 4;

    if (token_id < m.hdr.emb_core_vocab) {
        uint32_t mt = token_id / 64;
        uint32_t r  = token_id % 64;
        const uint8_t*  p01_b = m.emb_c_p01 + static_cast<size_t>(mt) * n_eg * kq_eg * 64;
        const uint8_t*  p23_b = m.emb_c_p23 + static_cast<size_t>(mt) * n_eg * kq_eg * 64;
        const uint16_t* s_b   = m.emb_c_scales + static_cast<size_t>(mt) * n_eg * 64;
        for (uint32_t g = 0; g < n_eg; ++g) {
            float sw = fp16_to_fp32(s_b[g * 64 + r]);
            const uint8_t* p01 = p01_b + static_cast<size_t>(g) * kq_eg * 64;
            const uint8_t* p23 = p23_b + static_cast<size_t>(g) * kq_eg * 64;
            for (uint32_t kq = 0; kq < kq_eg; ++kq) {
                uint8_t b01 = p01[kq * 64 + r];
                uint8_t b23 = p23[kq * 64 + r];
                for (int j = 0; j < 4; ++j) {
                    int q = ((b01 >> j) & 1) | (((b01 >> (j + 4)) & 1) << 1)
                          | (((b23 >> j) & 1) << 2) | (((b23 >> (j + 4)) & 1) << 3);
                    out[g * eg + kq * 4 + j] = (static_cast<float>(q) - 7.5f) * sw;
                }
            }
        }
    } else {
        uint32_t tid = token_id - m.hdr.emb_core_vocab;
        uint32_t mt = tid / 64;
        uint32_t r  = tid % 64;
        const uint8_t*  p_b = m.emb_t_p01 + static_cast<size_t>(mt) * n_eg * kq_eg * 64;
        const uint16_t* s_b = m.emb_t_scales + static_cast<size_t>(mt) * n_eg * 64;
        const int8_t*   z_b = m.emb_t_zeros  + static_cast<size_t>(mt) * n_eg * 64;
        const float lv[4] = {-(m.hdr.alpha_2b + m.hdr.beta_2b), -(m.hdr.alpha_2b - m.hdr.beta_2b),
                             +(m.hdr.alpha_2b - m.hdr.beta_2b), +(m.hdr.alpha_2b + m.hdr.beta_2b)};
        for (uint32_t g = 0; g < n_eg; ++g) {
            float sw = fp16_to_fp32(s_b[g * 64 + r]);
            float zw = static_cast<float>(z_b[g * 64 + r]) * (sw / 32.0f);
            const uint8_t* p = p_b + static_cast<size_t>(g) * kq_eg * 64;
            for (uint32_t kq = 0; kq < kq_eg; ++kq) {
                uint8_t b = p[kq * 64 + r];
                for (int j = 0; j < 4; ++j) {
                    int q = ((b >> j) & 1) | (((b >> (j + 4)) & 1) << 1);
                    out[g * eg + kq * 4 + j] = zw + sw * lv[q];
                }
            }
        }
    }
}

static inline void lm_head_gemv_omp(const BlutModel& m, const float* x, float* logits, ActivationLUT& alut) {
    const uint32_t D = m.hdr.hidden_size;
    const uint32_t eg = m.hdr.emb_group_size;
    const uint32_t n_eg = D / eg;
    const uint32_t n_sub = eg / 64;
    const uint32_t kq_eg = eg / 4;
    const uint32_t Vc = m.hdr.emb_core_vocab;
    const uint32_t Vt = m.hdr.vocab_size - Vc;
    const uint32_t c_mt = Vc / 64;
    const uint32_t t_mt = Vt / 64;

    alut.build_parallel(x, D, 63.0f);

#if defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i idx_lo = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
    const __m512i idx_hi = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
    const __m512 v_alpha = _mm512_set1_ps(m.hdr.alpha_2b);
    const __m512 v_beta  = _mm512_set1_ps(m.hdr.beta_2b);
    const __m512 v_inv32 = _mm512_set1_ps(1.0f / 32.0f);

    #pragma omp for schedule(static) nowait
    for (uint32_t mt = 0; mt < c_mt; ++mt) {
        __m512 y0 = _mm512_setzero_ps(), y1 = _mm512_setzero_ps();
        __m512 y2 = _mm512_setzero_ps(), y3 = _mm512_setzero_ps();
        const uint8_t*  p01_b = m.emb_c_p01 + static_cast<size_t>(mt) * n_eg * kq_eg * 64;
        const uint8_t*  p23_b = m.emb_c_p23 + static_cast<size_t>(mt) * n_eg * kq_eg * 64;
        const uint16_t* s_b   = m.emb_c_scales + static_cast<size_t>(mt) * n_eg * 64;

        for (uint32_t g = 0; g < n_eg; ++g) {
            __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps();
            __m512 d2 = _mm512_setzero_ps(), d3 = _mm512_setzero_ps();
            for (uint32_t sub = 0; sub < n_sub; ++sub) {
                uint32_t sg_idx = g * n_sub + sub;
                __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
                __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
                __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();
                __m512i a3_lo = _mm512_setzero_si512(), a3_hi = _mm512_setzero_si512();

                const uint8_t* p01 = p01_b + static_cast<size_t>(sg_idx) * 16 * 64;
                const uint8_t* p23 = p23_b + static_cast<size_t>(sg_idx) * 16 * 64;
                const int8_t*  lp  = alut.lut + static_cast<size_t>(sg_idx) * 16 * 16;

                _mm_prefetch(reinterpret_cast<const char*>(p01 + 16 * 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p23 + 16 * 64), _MM_HINT_T0);

                for (uint32_t kq = 0; kq < 16; kq += 2) {
                    __m512i lut0  = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lp + kq * 16)));
                    __m512i p01_0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(p01 + kq * 64));
                    __m512i p23_0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(p23 + kq * 64));
                    __m512i s0 = _mm512_shuffle_epi8(lut0, _mm512_and_si512(p01_0, mask_0f));
                    __m512i s1 = _mm512_shuffle_epi8(lut0, _mm512_and_si512(_mm512_srli_epi16(p01_0, 4), mask_0f));
                    __m512i s2 = _mm512_shuffle_epi8(lut0, _mm512_and_si512(p23_0, mask_0f));
                    __m512i s3 = _mm512_shuffle_epi8(lut0, _mm512_and_si512(_mm512_srli_epi16(p23_0, 4), mask_0f));

                    __m512i lut1  = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lp + (kq + 1) * 16)));
                    __m512i p01_1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(p01 + (kq + 1) * 64));
                    __m512i p23_1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(p23 + (kq + 1) * 64));
                    s0 = _mm512_add_epi8(s0, _mm512_shuffle_epi8(lut1, _mm512_and_si512(p01_1, mask_0f)));
                    s1 = _mm512_add_epi8(s1, _mm512_shuffle_epi8(lut1, _mm512_and_si512(_mm512_srli_epi16(p01_1, 4), mask_0f)));
                    s2 = _mm512_add_epi8(s2, _mm512_shuffle_epi8(lut1, _mm512_and_si512(p23_1, mask_0f)));
                    s3 = _mm512_add_epi8(s3, _mm512_shuffle_epi8(lut1, _mm512_and_si512(_mm512_srli_epi16(p23_1, 4), mask_0f)));

                    a0_lo = _mm512_add_epi16(a0_lo, _mm512_srai_epi16(_mm512_slli_epi16(s0, 8), 8));
                    a0_hi = _mm512_add_epi16(a0_hi, _mm512_srai_epi16(s0, 8));
                    a1_lo = _mm512_add_epi16(a1_lo, _mm512_srai_epi16(_mm512_slli_epi16(s1, 8), 8));
                    a1_hi = _mm512_add_epi16(a1_hi, _mm512_srai_epi16(s1, 8));
                    a2_lo = _mm512_add_epi16(a2_lo, _mm512_srai_epi16(_mm512_slli_epi16(s2, 8), 8));
                    a2_hi = _mm512_add_epi16(a2_hi, _mm512_srai_epi16(s2, 8));
                    a3_lo = _mm512_add_epi16(a3_lo, _mm512_srai_epi16(_mm512_slli_epi16(s3, 8), 8));
                    a3_hi = _mm512_add_epi16(a3_hi, _mm512_srai_epi16(s3, 8));
                }
                __m512i c_ev = _mm512_add_epi16(
                    _mm512_add_epi16(a0_lo, _mm512_slli_epi16(a1_lo, 1)),
                    _mm512_add_epi16(_mm512_slli_epi16(a2_lo, 2), _mm512_slli_epi16(a3_lo, 3)));
                __m512i c_od = _mm512_add_epi16(
                    _mm512_add_epi16(a0_hi, _mm512_slli_epi16(a1_hi, 1)),
                    _mm512_add_epi16(_mm512_slli_epi16(a2_hi, 2), _mm512_slli_epi16(a3_hi, 3)));
                __m512i u0 = _mm512_unpacklo_epi16(c_ev, c_od);
                __m512i u1 = _mm512_unpackhi_epi16(c_ev, c_od);
                __m512i c_lo = _mm512_permutex2var_epi64(u0, idx_lo, u1);
                __m512i c_hi = _mm512_permutex2var_epi64(u0, idx_hi, u1);

                const __m512 v_sx_half = _mm512_set1_ps(0.5f * alut.scale_x[sg_idx]);
                d0 = _mm512_fmadd_ps(v_sx_half, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(c_lo))), d0);
                d1 = _mm512_fmadd_ps(v_sx_half, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(c_lo, 1))), d1);
                d2 = _mm512_fmadd_ps(v_sx_half, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(c_hi))), d2);
                d3 = _mm512_fmadd_ps(v_sx_half, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(c_hi, 1))), d3);
            }
            const uint16_t* sg = s_b + static_cast<size_t>(g) * 64;
            y0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sg + 0))),  d0, y0);
            y1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sg + 16))), d1, y1);
            y2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sg + 32))), d2, y2);
            y3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sg + 48))), d3, y3);
        }
        _mm512_storeu_ps(logits + mt * 64 + 0,  y0);
        _mm512_storeu_ps(logits + mt * 64 + 16, y1);
        _mm512_storeu_ps(logits + mt * 64 + 32, y2);
        _mm512_storeu_ps(logits + mt * 64 + 48, y3);
    }

    #pragma omp for schedule(static)
    for (uint32_t mt = 0; mt < t_mt; ++mt) {
        __m512 y0 = _mm512_setzero_ps(), y1 = _mm512_setzero_ps();
        __m512 y2 = _mm512_setzero_ps(), y3 = _mm512_setzero_ps();
        const uint8_t*  p_b = m.emb_t_p01 + static_cast<size_t>(mt) * n_eg * kq_eg * 64;
        const uint16_t* s_b = m.emb_t_scales + static_cast<size_t>(mt) * n_eg * 64;
        const int8_t*   z_b = m.emb_t_zeros  + static_cast<size_t>(mt) * n_eg * 64;

        for (uint32_t g = 0; g < n_eg; ++g) {
            __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps();
            __m512 d2 = _mm512_setzero_ps(), d3 = _mm512_setzero_ps();
            float sumx_g = 0.0f;
            for (uint32_t sub = 0; sub < n_sub; ++sub) {
                uint32_t sg_idx = g * n_sub + sub;
                sumx_g += alut.sum_x[sg_idx];
                __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
                __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
                const uint8_t* p_ptr = p_b + static_cast<size_t>(sg_idx) * 16 * 64;
                const int8_t*  lp    = alut.lut + static_cast<size_t>(sg_idx) * 16 * 16;
                for (uint32_t kq = 0; kq < 16; kq += 2) {
                    __m512i lut0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lp + kq * 16)));
                    __m512i pk0  = _mm512_load_si512(reinterpret_cast<const __m512i*>(p_ptr + kq * 64));
                    __m512i s0   = _mm512_shuffle_epi8(lut0, _mm512_and_si512(pk0, mask_0f));
                    __m512i s1   = _mm512_shuffle_epi8(lut0, _mm512_and_si512(_mm512_srli_epi16(pk0, 4), mask_0f));
                    __m512i lut1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lp + (kq + 1) * 16)));
                    __m512i pk1  = _mm512_load_si512(reinterpret_cast<const __m512i*>(p_ptr + (kq + 1) * 64));
                    s0 = _mm512_add_epi8(s0, _mm512_shuffle_epi8(lut1, _mm512_and_si512(pk1, mask_0f)));
                    s1 = _mm512_add_epi8(s1, _mm512_shuffle_epi8(lut1, _mm512_and_si512(_mm512_srli_epi16(pk1, 4), mask_0f)));
                    a0_lo = _mm512_add_epi16(a0_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(s0)));
                    a0_hi = _mm512_add_epi16(a0_hi, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(s0, 1)));
                    a1_lo = _mm512_add_epi16(a1_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(s1)));
                    a1_hi = _mm512_add_epi16(a1_hi, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(s1, 1)));
                }
                const __m512 v_sx = _mm512_set1_ps(alut.scale_x[sg_idx]);
                auto acc2 = [&](__m512& dv, __m256i x0, __m256i x1) {
                    __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(x0));
                    __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(x1));
                    __m512 dot_c = _mm512_fmadd_ps(v_alpha, f1, _mm512_mul_ps(v_beta, f0));
                    dv = _mm512_fmadd_ps(v_sx, dot_c, dv);
                };
                acc2(d0, _mm512_castsi512_si256(a0_lo), _mm512_castsi512_si256(a1_lo));
                acc2(d1, _mm512_extracti64x4_epi64(a0_lo, 1), _mm512_extracti64x4_epi64(a1_lo, 1));
                acc2(d2, _mm512_castsi512_si256(a0_hi), _mm512_castsi512_si256(a1_hi));
                acc2(d3, _mm512_extracti64x4_epi64(a0_hi, 1), _mm512_extracti64x4_epi64(a1_hi, 1));
            }
            const __m512 v_sumx = _mm512_set1_ps(sumx_g);
            const uint16_t* sg = s_b + static_cast<size_t>(g) * 64;
            const int8_t*   zg = z_b + static_cast<size_t>(g) * 64;
            auto fin2 = [&](__m512& yv, __m512 dv, const uint16_t* sp, const int8_t* zp) {
                __m512 sw = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
                __m512 zq = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(zp))));
                __m512 term = _mm512_fmadd_ps(_mm512_mul_ps(zq, v_inv32), v_sumx, dv);
                yv = _mm512_fmadd_ps(sw, term, yv);
            };
            fin2(y0, d0, sg + 0,  zg + 0);
            fin2(y1, d1, sg + 16, zg + 16);
            fin2(y2, d2, sg + 32, zg + 32);
            fin2(y3, d3, sg + 48, zg + 48);
        }
        float* dst = logits + Vc + mt * 64;
        _mm512_storeu_ps(dst + 0,  y0);
        _mm512_storeu_ps(dst + 16, y1);
        _mm512_storeu_ps(dst + 32, y2);
        _mm512_storeu_ps(dst + 48, y3);
    }
#else
    // Portable scalar LM-head (non-AVX-512): 4-bit core vocabulary + 2-bit tail
    const uint32_t kq_sub = 16;
    #pragma omp for schedule(static)
    for (uint32_t mt = 0; mt < c_mt; ++mt) {
        alignas(64) float yv[64], d[64], f0[64], f1[64], f2[64], f3[64];
        const uint8_t*  p01_b = m.emb_c_p01 + static_cast<size_t>(mt) * n_eg * kq_eg * 64;
        const uint8_t*  p23_b = m.emb_c_p23 + static_cast<size_t>(mt) * n_eg * kq_eg * 64;
        const uint16_t* s_b   = m.emb_c_scales + static_cast<size_t>(mt) * n_eg * 64;
        for (uint32_t r = 0; r < 64; ++r) yv[r] = 0.0f;
        for (uint32_t g = 0; g < n_eg; ++g) {
            for (uint32_t r = 0; r < 64; ++r) d[r] = 0.0f;
            for (uint32_t sub = 0; sub < n_sub; ++sub) {
                const uint32_t sg = g * n_sub + sub;
                for (uint32_t r = 0; r < 64; ++r) { f0[r] = 0.0f; f1[r] = 0.0f; f2[r] = 0.0f; f3[r] = 0.0f; }
                for (uint32_t k = 0; k < kq_sub; ++k) {
                    const uint8_t* pk0 = p01_b + (static_cast<size_t>(g) * kq_eg + sub * 16 + k) * 64;
                    const uint8_t* pk1 = p23_b + (static_cast<size_t>(g) * kq_eg + sub * 16 + k) * 64;
                    const int8_t* lut = alut.lut + (static_cast<size_t>(sg) * 16 + k) * 16;
                    for (uint32_t r = 0; r < 64; ++r) {
                        uint8_t pa = pk0[r], pb = pk1[r];
                        f0[r] += lut[pa & 0x0F];
                        f1[r] += lut[pa >> 4];
                        f2[r] += lut[pb & 0x0F];
                        f3[r] += lut[pb >> 4];
                    }
                }
                const float sx = 0.5f * alut.scale_x[sg];
                for (uint32_t r = 0; r < 64; ++r)
                    d[r] += sx * (f0[r] + 2.0f * f1[r] + 4.0f * f2[r] + 8.0f * f3[r]);
            }
            const uint16_t* sp = s_b + static_cast<size_t>(g) * 64;
            for (uint32_t r = 0; r < 64; ++r) yv[r] += fp16_to_fp32(sp[r]) * d[r];
        }
        for (uint32_t r = 0; r < 64; ++r) logits[mt * 64 + r] = yv[r];
    }
    #pragma omp for schedule(static)
    for (uint32_t mt = 0; mt < t_mt; ++mt) {
        alignas(64) float yv[64], d[64], f0[64], f1[64];
        const uint8_t*  p_b = m.emb_t_p01 + static_cast<size_t>(mt) * n_eg * kq_eg * 64;
        const uint16_t* s_b = m.emb_t_scales + static_cast<size_t>(mt) * n_eg * 64;
        const int8_t*   z_b = m.emb_t_zeros  + static_cast<size_t>(mt) * n_eg * 64;
        for (uint32_t r = 0; r < 64; ++r) yv[r] = 0.0f;
        for (uint32_t g = 0; g < n_eg; ++g) {
            for (uint32_t r = 0; r < 64; ++r) d[r] = 0.0f;
            float sumx_g = 0.0f;
            for (uint32_t sub = 0; sub < n_sub; ++sub) {
                const uint32_t sg = g * n_sub + sub;
                sumx_g += alut.sum_x[sg];
                for (uint32_t r = 0; r < 64; ++r) { f0[r] = 0.0f; f1[r] = 0.0f; }
                for (uint32_t k = 0; k < kq_sub; ++k) {
                    const uint8_t* pk = p_b + (static_cast<size_t>(g) * kq_eg + sub * 16 + k) * 64;
                    const int8_t* lut = alut.lut + (static_cast<size_t>(sg) * 16 + k) * 16;
                    for (uint32_t r = 0; r < 64; ++r) {
                        uint8_t b = pk[r];
                        f0[r] += lut[b & 0x0F];
                        f1[r] += lut[b >> 4];
                    }
                }
                const float sx = alut.scale_x[sg];
                for (uint32_t r = 0; r < 64; ++r)
                    d[r] += sx * (m.hdr.alpha_2b * f1[r] + m.hdr.beta_2b * f0[r]);
            }
            const uint16_t* sp = s_b + static_cast<size_t>(g) * 64;
            const int8_t*   zp = z_b + static_cast<size_t>(g) * 64;
            for (uint32_t r = 0; r < 64; ++r) {
                float sw = fp16_to_fp32(sp[r]);
                float zq = static_cast<float>(zp[r]);
                yv[r] += sw * (d[r] + (zq * (1.0f / 32.0f)) * sumx_g);
            }
        }
        for (uint32_t r = 0; r < 64; ++r) logits[Vc + mt * 64 + r] = yv[r];
    }
#endif
}

// ============================================================================
// Lightweight Per-Session State & FP16 KV Cache
// ============================================================================
struct InferenceState {
    uint32_t max_seq;
    uint32_t D, I, n_layers, n_heads, n_kv_heads, head_dim, kv_dim, vocab_size;
    std::vector<uint16_t> k_cache;
    std::vector<uint16_t> v_cache;
    std::vector<float> x, xb, xb_rot, xb2, q, k, v, att_out, hb, hb2, hb_rot, logits, att_scores;
    ActivationLUT alut;
    double fwht_ns = 0.0;

    void init(const BlutModel& m, uint32_t max_seq_len = 512) {
        max_seq = max_seq_len;
        D = m.hdr.hidden_size;
        I = m.hdr.intermediate_size;
        n_layers = m.hdr.num_layers;
        n_heads = m.hdr.num_heads;
        n_kv_heads = m.hdr.num_kv_heads;
        head_dim = D / n_heads;
        kv_dim = n_kv_heads * head_dim;
        vocab_size = m.hdr.vocab_size;

        k_cache.assign(static_cast<size_t>(n_layers) * max_seq * kv_dim, 0);
        v_cache.assign(static_cast<size_t>(n_layers) * max_seq * kv_dim, 0);
        x.resize(D); xb.resize(D); xb_rot.resize(D); xb2.resize(D);
        q.resize(D); k.resize(kv_dim); v.resize(kv_dim);
        att_out.resize(D);
        hb.resize(I); hb2.resize(I); hb_rot.resize(I);
        logits.resize(vocab_size);
        att_scores.resize(static_cast<size_t>(n_heads) * max_seq);
        fwht_ns = 0.0;
    }
};

static inline void rms_norm(float* out, const float* x, const float* w, uint32_t D, float eps) {
    float ss = 0.0f;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (uint32_t i = 0; i < D; i += 16) {
        __m512 xv = _mm512_loadu_ps(x + i);
        acc = _mm512_fmadd_ps(xv, xv, acc);
    }
    ss = _mm512_reduce_add_ps(acc);
    float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
    __m512 v_inv = _mm512_set1_ps(inv_rms);
    for (uint32_t i = 0; i < D; i += 16) {
        __m512 xv = _mm512_loadu_ps(x + i);
        __m512 wv = _mm512_loadu_ps(w + i);
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(xv, v_inv), wv));
    }
#else
    for (uint32_t i = 0; i < D; ++i) ss += x[i] * x[i];
    float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
    for (uint32_t i = 0; i < D; ++i) out[i] = x[i] * inv_rms * w[i];
#endif
}

static inline void apply_rope(float* vec, uint32_t n_h, uint32_t head_dim, uint32_t pos, const std::vector<float>& inv_freq) {
    uint32_t half = head_dim / 2;
    for (uint32_t h = 0; h < n_h; ++h) {
        float* vh = vec + h * head_dim;
        for (uint32_t i = 0; i < half; ++i) {
            float angle = static_cast<float>(pos) * inv_freq[i];
            float c = std::cos(angle);
            float s = std::sin(angle);
            float x0 = vh[i];
            float x1 = vh[i + half];
            vh[i]        = x0 * c - x1 * s;
            vh[i + half] = x1 * c + x0 * s;
        }
    }
}

// ============================================================================
// Optional stochastic sampler (temperature + top-p). Default (temp<=0.02) is
// exact greedy argmax, preserving the original assistant streaming behaviour.
// ============================================================================
static float g_sample_temp = 0.0f;
static float g_sample_top_p = 0.90f;
static std::mt19937_64 g_sample_rng(20261229ULL);

static uint32_t select_next_token(const float* logits, uint32_t vocab) {
    if (g_sample_temp <= 0.02f) {
        uint32_t best_id = 0;
        float best_val = logits[0];
        for (uint32_t i = 1; i < vocab; ++i) {
            if (logits[i] > best_val) { best_val = logits[i]; best_id = i; }
        }
        return best_id;
    }
    const float inv_t = 1.0f / g_sample_temp;
    float max_l = -1e30f;
    for (uint32_t i = 0; i < vocab; ++i) {
        float v = logits[i] * inv_t;
        if (v > max_l) max_l = v;
    }
    struct Cand { uint32_t id; float prob; };
    std::vector<Cand> cands;
    cands.reserve(512);
    const float cutoff = max_l - 12.0f;
    double sum_exp = 0.0;
    for (uint32_t i = 0; i < vocab; ++i) {
        float v = logits[i] * inv_t;
        if (v >= cutoff) {
            float p = std::exp(v - max_l);
            cands.push_back({i, p});
            sum_exp += p;
        }
    }
    if (cands.empty()) return 0;
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.prob != b.prob) return a.prob > b.prob;
        return a.id < b.id;
    });
    double top_p = std::min(1.0f, std::max(0.05f, g_sample_top_p));
    double cum = 0.0;
    size_t keep = 0;
    const double p_limit = top_p * sum_exp;
    for (size_t i = 0; i < cands.size(); ++i) {
        cum += cands[i].prob;
        keep = i + 1;
        if (cum >= p_limit) break;
    }
    if (keep < 1) keep = 1;
    std::uniform_real_distribution<double> dist(0.0, cum);
    double r = dist(g_sample_rng);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += cands[i].prob;
        if (r <= acc) return cands[i].id;
    }
    return cands[keep - 1].id;
}

static uint32_t forward_token(
    const BlutModel& m,
    InferenceState& s,
    uint32_t token_id,
    uint32_t pos,
    int n_threads,
    bool compute_logits,
    bool profile_fwht = false,
    float rep_penalty = 1.0f,
    const std::vector<uint32_t>* seen_tokens = nullptr
) {
    const uint32_t D = s.D, I = s.I, head_dim = s.head_dim;
    const uint32_t kv_dim = s.kv_dim;
    const uint32_t kv_mul = s.n_heads / s.n_kv_heads;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const bool use_had = (m.hdr.hadamard_blk == 128);
    const float alpha = m.hdr.alpha_2b;
    const float beta  = m.hdr.beta_2b;

    embed_lookup(m, token_id, s.x.data());

    #pragma omp parallel num_threads(n_threads) if(n_threads > 1)
    {
        for (uint32_t l = 0; l < s.n_layers; ++l) {
            const auto& lw = m.layers[l];

            // 1. Attention RMSNorm (+ fused Residual from previous layer!)
            #pragma omp single
            {
                if (l > 0) {
                    for (uint32_t i = 0; i < D; ++i) s.x[i] += s.xb2[i];
                }
                rms_norm(s.xb.data(), s.x.data(), lw.in_norm, D, m.hdr.rms_norm_eps);
            }
            if (use_had) {
                if (profile_fwht) {
                    #pragma omp single
                    {
                        auto th0 = std::chrono::steady_clock::now();
                        for (uint32_t b = 0; b < D; b += 128)
                            fwht_block128_one(s.xb_rot.data() + b, s.xb.data() + b, lw.signs_qkv.data() + b);
                        s.fwht_ns += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - th0).count();
                    }
                    s.alut.build_parallel(s.xb_rot.data(), D, 63.0f);
                } else {
                    s.alut.fwht_and_build_parallel(s.xb.data(), lw.signs_qkv.data(), D, 63.0f);
                }
            } else {
                s.alut.build_parallel(s.xb.data(), D, 63.0f);
            }
            gemv_mixed_omp_nowait(lw.q_proj, s.alut, s.q.data(), lw.q_bias, alpha, beta);
            gemv_mixed_omp_nowait(lw.k_proj, s.alut, s.k.data(), lw.k_bias, alpha, beta);
            gemv_mixed_omp(lw.v_proj, s.alut, s.v.data(), lw.v_bias, alpha, beta);

            // 2-3. RoPE + Store FP16 KV Cache
            size_t layer_off = static_cast<size_t>(l) * s.max_seq * kv_dim;
            #pragma omp single
            {
                apply_rope(s.q.data(), s.n_heads, head_dim, pos, m.rope_inv_freq);
                apply_rope(s.k.data(), s.n_kv_heads, head_dim, pos, m.rope_inv_freq);
                uint16_t* kc_pos = s.k_cache.data() + layer_off + static_cast<size_t>(pos) * kv_dim;
                uint16_t* vc_pos = s.v_cache.data() + layer_off + static_cast<size_t>(pos) * kv_dim;
                for (uint32_t i = 0; i < kv_dim; ++i) {
                    kc_pos[i] = fp32_to_fp16(s.k[i]);
                    vc_pos[i] = fp32_to_fp16(s.v[i]);
                }
            }

            // 4. Parallel Multi-Head GQA Attention
            #pragma omp for schedule(static)
            for (uint32_t h = 0; h < s.n_heads; ++h) {
                float* att_scores = s.att_scores.data() + static_cast<size_t>(h) * s.max_seq;
                const float* qh = s.q.data() + h * head_dim;
                uint32_t kvh = h / kv_mul;
                float max_score = -1e30f;
                for (uint32_t t = 0; t <= pos; ++t) {
                    const uint16_t* kh = s.k_cache.data() + layer_off + static_cast<size_t>(t) * kv_dim + kvh * head_dim;
#if defined(__AVX512F__)
                    __m512 acc = _mm512_setzero_ps();
                    for (uint32_t d = 0; d < head_dim; d += 16) {
                        __m512 qv = _mm512_loadu_ps(qh + d);
                        __m512 kv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(kh + d)));
                        acc = _mm512_fmadd_ps(qv, kv, acc);
                    }
                    float dot = _mm512_reduce_add_ps(acc) * inv_sqrt_hd;
#else
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < head_dim; ++d) dot += qh[d] * fp16_to_fp32(kh[d]);
                    dot *= inv_sqrt_hd;
#endif
                    att_scores[t] = dot;
                    if (dot > max_score) max_score = dot;
                }
                float sum_exp = 0.0f;
                for (uint32_t t = 0; t <= pos; ++t) {
                    att_scores[t] = std::exp(att_scores[t] - max_score);
                    sum_exp += att_scores[t];
                }
                float inv_sum = 1.0f / sum_exp;
                float* oh = s.att_out.data() + h * head_dim;
                std::memset(oh, 0, head_dim * sizeof(float));
                for (uint32_t t = 0; t <= pos; ++t) {
                    float w = att_scores[t] * inv_sum;
                    const uint16_t* vh = s.v_cache.data() + layer_off + static_cast<size_t>(t) * kv_dim + kvh * head_dim;
#if defined(__AVX512F__)
                    __m512 wv = _mm512_set1_ps(w);
                    for (uint32_t d = 0; d < head_dim; d += 16) {
                        __m512 ov = _mm512_loadu_ps(oh + d);
                        __m512 vv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh + d)));
                        _mm512_storeu_ps(oh + d, _mm512_fmadd_ps(wv, vv, ov));
                    }
#else
                    for (uint32_t d = 0; d < head_dim; ++d) oh[d] += w * fp16_to_fp32(vh[d]);
#endif
                }
            }

            // 5. O_proj Fused FWHT + LUT-Build + GEMV
            if (use_had) {
                if (profile_fwht) {
                    #pragma omp single
                    {
                        auto th0 = std::chrono::steady_clock::now();
                        for (uint32_t b = 0; b < D; b += 128)
                            fwht_block128_one(s.xb_rot.data() + b, s.att_out.data() + b, lw.signs_o.data() + b);
                        s.fwht_ns += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - th0).count();
                    }
                    s.alut.build_parallel(s.xb_rot.data(), D, 63.0f);
                } else {
                    s.alut.fwht_and_build_parallel(s.att_out.data(), lw.signs_o.data(), D, 63.0f);
                }
            } else {
                s.alut.build_parallel(s.att_out.data(), D, 63.0f);
            }
            gemv_mixed_omp(lw.o_proj, s.alut, s.xb2.data(), nullptr, alpha, beta);

            // 6. Residual + MLP RMSNorm + Fused FWHT + LUT-Build for Gate & Up
            #pragma omp single
            {
                for (uint32_t i = 0; i < D; ++i) s.x[i] += s.xb2[i];
                rms_norm(s.xb.data(), s.x.data(), lw.post_norm, D, m.hdr.rms_norm_eps);
            }
            if (use_had) {
                if (profile_fwht) {
                    #pragma omp single
                    {
                        auto th0 = std::chrono::steady_clock::now();
                        for (uint32_t b = 0; b < D; b += 128)
                            fwht_block128_one(s.xb_rot.data() + b, s.xb.data() + b, lw.signs_gu.data() + b);
                        s.fwht_ns += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - th0).count();
                    }
                    s.alut.build_parallel(s.xb_rot.data(), D, 63.0f);
                } else {
                    s.alut.fwht_and_build_parallel(s.xb.data(), lw.signs_gu.data(), D, 63.0f);
                }
            } else {
                s.alut.build_parallel(s.xb.data(), D, 63.0f);
            }
            gemv_mixed_omp_nowait(lw.gate_proj, s.alut, s.hb.data(),  nullptr, alpha, beta);
            gemv_mixed_omp(lw.up_proj,   s.alut, s.hb2.data(), nullptr, alpha, beta);

            // 7. L1-Resident Fused SwiGLU + FWHT-128 + LUT-Build for Down_proj!
            if (use_had && !profile_fwht) {
                s.alut.swiglu_fwht_and_build_parallel(s.hb.data(), s.hb2.data(), lw.signs_down.data(), I, 63.0f);
            } else {
                #pragma omp for schedule(static)
                for (uint32_t i = 0; i < I; ++i) {
                    float g = s.hb[i];
                    s.hb[i] = (g / (1.0f + std::exp(-g))) * s.hb2[i];
                }
                const float* down_in = s.hb.data();
                if (use_had) {
                    #pragma omp single
                    {
                        auto th0 = std::chrono::steady_clock::now();
                        for (uint32_t b = 0; b < I; b += 128)
                            fwht_block128_one(s.hb_rot.data() + b, s.hb.data() + b, lw.signs_down.data() + b);
                        s.fwht_ns += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - th0).count();
                    }
                    down_in = s.hb_rot.data();
                }
                s.alut.build_parallel(down_in, I, 63.0f);
            }
            gemv_mixed_omp(lw.down_proj, s.alut, s.xb2.data(), nullptr, alpha, beta);
        }

        // Final residual from last layer + optional final_norm + lm_head
        if (compute_logits) {
            #pragma omp single
            {
                for (uint32_t i = 0; i < D; ++i) s.x[i] += s.xb2[i];
                rms_norm(s.xb.data(), s.x.data(), m.final_norm, D, m.hdr.rms_norm_eps);
            }
            lm_head_gemv_omp(m, s.xb.data(), s.logits.data(), s.alut);
        }
    }

    if (!compute_logits) return 0;

    if (rep_penalty != 1.0f && seen_tokens != nullptr) {
        for (uint32_t tid : *seen_tokens) {
            if (tid < s.vocab_size) {
                float& v = s.logits[tid];
                v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
            }
        }
    }

    return select_next_token(s.logits.data(), s.vocab_size);
}


// ============================================================================
// Batched Prefill Forward (v4.0 — Processes up to 64 tokens per pass with L1 LUT-GEMM)
// ============================================================================
struct PrefillScratch {
    std::vector<float> X, XB, XB2, Q, K, V, ATT, HB, HB2;
    std::vector<ActivationLUT> aluts;
    void ensure(uint32_t B, uint32_t D, uint32_t I, uint32_t kv_dim) {
        if (aluts.size() < B) aluts.resize(B);
        if (X.size()   < (size_t)B * D)      X.resize((size_t)B * D);
        if (XB.size()  < (size_t)B * D)      XB.resize((size_t)B * D);
        if (XB2.size() < (size_t)B * D)      XB2.resize((size_t)B * D);
        if (Q.size()   < (size_t)B * D)      Q.resize((size_t)B * D);
        if (K.size()   < (size_t)B * kv_dim) K.resize((size_t)B * kv_dim);
        if (V.size()   < (size_t)B * kv_dim) V.resize((size_t)B * kv_dim);
        if (ATT.size() < (size_t)B * D)      ATT.resize((size_t)B * D);
        if (HB.size()  < (size_t)B * I)      HB.resize((size_t)B * I);
        if (HB2.size() < (size_t)B * I)      HB2.resize((size_t)B * I);
    }
};

static uint32_t forward_prefill_batch(
    const BlutModel& m,
    InferenceState& s,
    PrefillScratch& ps,
    const uint32_t* tokens,
    uint32_t n_tokens,
    uint32_t start_pos,
    int n_threads,
    bool compute_last_logits,
    float rep_penalty = 1.0f,
    const std::vector<uint32_t>* seen_tokens = nullptr,
    // Optional callback for PPL evaluation: called with (b_global, logits_ptr) if non-null
    std::vector<float>* all_last_normed_out = nullptr,
    // Optional prefill progress lines on stdout ("PRE <done> <total>") for streaming UIs
    bool stream_progress = false
) {
    const uint32_t D = s.D, I = s.I, head_dim = s.head_dim;
    const uint32_t kv_dim = s.kv_dim;
    const uint32_t kv_mul = s.n_heads / s.n_kv_heads;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const bool use_had = (m.hdr.hadamard_blk == 128);
    const float alpha = m.hdr.alpha_2b;
    const float beta  = m.hdr.beta_2b;

    if (all_last_normed_out) all_last_normed_out->resize(static_cast<size_t>(n_tokens) * D);

    for (uint32_t off = 0; off < n_tokens; off += PREFILL_MAX_B) {
        const uint32_t B = std::min<uint32_t>(PREFILL_MAX_B, n_tokens - off);
        const uint32_t base_pos = start_pos + off;
        const bool is_last_chunk = (off + B == n_tokens);
        ps.ensure(B, D, I, kv_dim);

        #pragma omp parallel num_threads(n_threads) if(n_threads > 1)
        {
            #pragma omp for schedule(static)
            for (uint32_t b = 0; b < B; ++b) {
                embed_lookup(m, tokens[off + b], ps.X.data() + static_cast<size_t>(b) * D);
            }

            for (uint32_t l = 0; l < s.n_layers; ++l) {
                const auto& lw = m.layers[l];

                // 1. Residual + Attention RMSNorm + FWHT + LUT build for all B tokens
                #pragma omp for schedule(static)
                for (uint32_t b = 0; b < B; ++b) {
                    float* xb = ps.X.data() + static_cast<size_t>(b) * D;
                    float* xn = ps.XB.data() + static_cast<size_t>(b) * D;
                    if (l > 0) {
                        const float* r = ps.XB2.data() + static_cast<size_t>(b) * D;
                        for (uint32_t i = 0; i < D; ++i) xb[i] += r[i];
                    }
                    rms_norm(xn, xb, lw.in_norm, D, m.hdr.rms_norm_eps);
                    if (use_had) {
                        alignas(64) float rot[128];
                        for (uint32_t blk = 0; blk < D / 128; ++blk) {
                            fwht_block128_one(rot, xn + blk * 128, lw.signs_qkv.data() + blk * 128);
                            ps.aluts[b].build_subgroup_ptr(rot,      blk * 2 + 0, 63.0f);
                            ps.aluts[b].build_subgroup_ptr(rot + 64, blk * 2 + 1, 63.0f);
                        }
                    } else {
                        for (uint32_t sg = 0; sg < D / 64; ++sg)
                            ps.aluts[b].build_subgroup(xn, sg, 63.0f);
                    }
                }

                // 2. Batched LUT-GEMM for Q, K, V
                gemm_mixed_omp_nowait(lw.q_proj, ps.aluts.data(), B, ps.Q.data(), D,      lw.q_bias, alpha, beta);
                gemm_mixed_omp_nowait(lw.k_proj, ps.aluts.data(), B, ps.K.data(), kv_dim, lw.k_bias, alpha, beta);
                gemm_mixed_omp(       lw.v_proj, ps.aluts.data(), B, ps.V.data(), kv_dim, lw.v_bias, alpha, beta);

                // 3. RoPE + Store FP16 KV Cache for all B tokens
                size_t layer_off = static_cast<size_t>(l) * s.max_seq * kv_dim;
                #pragma omp for schedule(static)
                for (uint32_t b = 0; b < B; ++b) {
                    uint32_t pos = base_pos + b;
                    float* qb = ps.Q.data() + static_cast<size_t>(b) * D;
                    float* kb = ps.K.data() + static_cast<size_t>(b) * kv_dim;
                    const float* vb = ps.V.data() + static_cast<size_t>(b) * kv_dim;
                    apply_rope(qb, s.n_heads,    head_dim, pos, m.rope_inv_freq);
                    apply_rope(kb, s.n_kv_heads, head_dim, pos, m.rope_inv_freq);
                    uint16_t* kc_pos = s.k_cache.data() + layer_off + static_cast<size_t>(pos) * kv_dim;
                    uint16_t* vc_pos = s.v_cache.data() + layer_off + static_cast<size_t>(pos) * kv_dim;
                    for (uint32_t i = 0; i < kv_dim; ++i) {
                        kc_pos[i] = fp32_to_fp16(kb[i]);
                        vc_pos[i] = fp32_to_fp16(vb[i]);
                    }
                }

                // 4. Causal Multi-Head GQA Attention across (b, h)
                #pragma omp for schedule(dynamic, 4)
                for (uint32_t bh = 0; bh < B * s.n_heads; ++bh) {
                    uint32_t b = bh / s.n_heads;
                    uint32_t h = bh % s.n_heads;
                    uint32_t pos = base_pos + b;
                    const float* qh = ps.Q.data() + static_cast<size_t>(b) * D + h * head_dim;
                    uint32_t kvh = h / kv_mul;
                    std::vector<float> scores(pos + 1);
                    float max_score = -1e30f;
                    for (uint32_t t = 0; t <= pos; ++t) {
                        const uint16_t* kh = s.k_cache.data() + layer_off + static_cast<size_t>(t) * kv_dim + kvh * head_dim;
#if defined(__AVX512F__)
                        __m512 acc = _mm512_setzero_ps();
                        for (uint32_t d = 0; d < head_dim; d += 16) {
                            __m512 qv = _mm512_loadu_ps(qh + d);
                            __m512 kv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(kh + d)));
                            acc = _mm512_fmadd_ps(qv, kv, acc);
                        }
                        float dot = _mm512_reduce_add_ps(acc) * inv_sqrt_hd;
#else
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < head_dim; ++d) dot += qh[d] * fp16_to_fp32(kh[d]);
                        dot *= inv_sqrt_hd;
#endif
                        scores[t] = dot;
                        if (dot > max_score) max_score = dot;
                    }
                    float sum_exp = 0.0f;
                    for (uint32_t t = 0; t <= pos; ++t) {
                        scores[t] = std::exp(scores[t] - max_score);
                        sum_exp += scores[t];
                    }
                    float inv_sum = 1.0f / sum_exp;
                    float* oh = ps.ATT.data() + static_cast<size_t>(b) * D + h * head_dim;
                    std::memset(oh, 0, head_dim * sizeof(float));
                    for (uint32_t t = 0; t <= pos; ++t) {
                        float w = scores[t] * inv_sum;
                        const uint16_t* vh = s.v_cache.data() + layer_off + static_cast<size_t>(t) * kv_dim + kvh * head_dim;
#if defined(__AVX512F__)
                        __m512 wv = _mm512_set1_ps(w);
                        for (uint32_t d = 0; d < head_dim; d += 16) {
                            __m512 ov = _mm512_loadu_ps(oh + d);
                            __m512 vv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh + d)));
                            _mm512_storeu_ps(oh + d, _mm512_fmadd_ps(wv, vv, ov));
                        }
#else
                        for (uint32_t d = 0; d < head_dim; ++d) oh[d] += w * fp16_to_fp32(vh[d]);
#endif
                    }
                }

                // 5. O_proj FWHT + LUT + Batched LUT-GEMM
                #pragma omp for schedule(static)
                for (uint32_t b = 0; b < B; ++b) {
                    const float* ab = ps.ATT.data() + static_cast<size_t>(b) * D;
                    if (use_had) {
                        alignas(64) float rot[128];
                        for (uint32_t blk = 0; blk < D / 128; ++blk) {
                            fwht_block128_one(rot, ab + blk * 128, lw.signs_o.data() + blk * 128);
                            ps.aluts[b].build_subgroup_ptr(rot,      blk * 2 + 0, 63.0f);
                            ps.aluts[b].build_subgroup_ptr(rot + 64, blk * 2 + 1, 63.0f);
                        }
                    } else {
                        for (uint32_t sg = 0; sg < D / 64; ++sg)
                            ps.aluts[b].build_subgroup(ab, sg, 63.0f);
                    }
                }
                gemm_mixed_omp(lw.o_proj, ps.aluts.data(), B, ps.XB2.data(), D, nullptr, alpha, beta);

                // 6. Residual + Post-Norm + FWHT + LUT for Gate & Up
                #pragma omp for schedule(static)
                for (uint32_t b = 0; b < B; ++b) {
                    float* xb  = ps.X.data()   + static_cast<size_t>(b) * D;
                    const float* r = ps.XB2.data() + static_cast<size_t>(b) * D;
                    float* xn  = ps.XB.data()  + static_cast<size_t>(b) * D;
                    for (uint32_t i = 0; i < D; ++i) xb[i] += r[i];
                    rms_norm(xn, xb, lw.post_norm, D, m.hdr.rms_norm_eps);
                    if (use_had) {
                        alignas(64) float rot[128];
                        for (uint32_t blk = 0; blk < D / 128; ++blk) {
                            fwht_block128_one(rot, xn + blk * 128, lw.signs_gu.data() + blk * 128);
                            ps.aluts[b].build_subgroup_ptr(rot,      blk * 2 + 0, 63.0f);
                            ps.aluts[b].build_subgroup_ptr(rot + 64, blk * 2 + 1, 63.0f);
                        }
                    } else {
                        for (uint32_t sg = 0; sg < D / 64; ++sg)
                            ps.aluts[b].build_subgroup(xn, sg, 63.0f);
                    }
                }
                gemm_mixed_omp_nowait(lw.gate_proj, ps.aluts.data(), B, ps.HB.data(),  I, nullptr, alpha, beta);
                gemm_mixed_omp(       lw.up_proj,   ps.aluts.data(), B, ps.HB2.data(), I, nullptr, alpha, beta);

                // 7. Fused SwiGLU + FWHT + LUT + Batched Down_proj
                #pragma omp for schedule(static)
                for (uint32_t b = 0; b < B; ++b) {
                    const float* hb  = ps.HB.data()  + static_cast<size_t>(b) * I;
                    const float* hb2 = ps.HB2.data() + static_cast<size_t>(b) * I;
                    alignas(64) float sw[128], rot[128];
                    for (uint32_t blk = 0; blk < I / 128; ++blk) {
                        uint32_t off_i = blk * 128;
                        for (uint32_t j = 0; j < 128; ++j) {
                            float g = hb[off_i + j];
                            sw[j] = (g / (1.0f + std::exp(-g))) * hb2[off_i + j];
                        }
                        if (use_had) {
                            fwht_block128_one(rot, sw, lw.signs_down.data() + off_i);
                            ps.aluts[b].build_subgroup_ptr(rot,      blk * 2 + 0, 63.0f);
                            ps.aluts[b].build_subgroup_ptr(rot + 64, blk * 2 + 1, 63.0f);
                        } else {
                            ps.aluts[b].build_subgroup_ptr(sw,      blk * 2 + 0, 63.0f);
                            ps.aluts[b].build_subgroup_ptr(sw + 64, blk * 2 + 1, 63.0f);
                        }
                    }
                }
                gemm_mixed_omp(lw.down_proj, ps.aluts.data(), B, ps.XB2.data(), D, nullptr, alpha, beta);
            }

            // Final residual + optional save all normed hidden states (for --ppl)
            #pragma omp for schedule(static)
            for (uint32_t b = 0; b < B; ++b) {
                float* xb = ps.X.data() + static_cast<size_t>(b) * D;
                const float* r = ps.XB2.data() + static_cast<size_t>(b) * D;
                for (uint32_t i = 0; i < D; ++i) xb[i] += r[i];
                if (all_last_normed_out) {
                    rms_norm(all_last_normed_out->data() + static_cast<size_t>(off + b) * D, xb, m.final_norm, D, m.hdr.rms_norm_eps);
                }
            }

            if (is_last_chunk && compute_last_logits) {
                #pragma omp single
                {
                    rms_norm(s.xb.data(), ps.X.data() + static_cast<size_t>(B - 1) * D, m.final_norm, D, m.hdr.rms_norm_eps);
                }
                lm_head_gemv_omp(m, s.xb.data(), s.logits.data(), s.alut);
            }
        }
        if (stream_progress) {
            std::cout << "PRE " << (off + B) << " " << n_tokens << "\n" << std::flush;
        }
    }

    if (!compute_last_logits) return 0;

    if (rep_penalty != 1.0f && seen_tokens != nullptr) {
        for (uint32_t tid : *seen_tokens) {
            if (tid < s.vocab_size) {
                float& v = s.logits[tid];
                v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
            }
        }
    }

    return select_next_token(s.logits.data(), s.vocab_size);
}

// ============================================================================
// System Memory Telemetry (/proc/self/status)
// ============================================================================
static void get_proc_mem_mb(double& rss_mb, double& hwm_mb) {
    rss_mb = hwm_mb = 0.0;
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0; iss >> kb; rss_mb = kb / 1024.0;
        } else if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0; iss >> kb; hwm_mb = kb / 1024.0;
        }
    }
}

// ============================================================================
// CLI Entry Point
// ============================================================================
int main(int argc, char** argv) {
    std::string model_path;
    std::string mode = "bench";
    std::string ppl_bin;
    std::string draft_path;
    int draft_k = 4;
    bool stream_out = false;
    std::string json_out;
    std::string dump_logits_path;
    std::vector<uint32_t> prompt_ids;
    std::vector<uint32_t> eos_ids = {151645, 151643};
    std::vector<int> threads_list = {1, 2, 4};
    int prompt_len = 64;
    int gen_tokens = 64;
    int n_concurrent = 8;
    float rep_penalty = 1.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--bench") mode = "bench";
        else if (a == "--stream") stream_out = true;
        else if (a == "--ppl" && i + 1 < argc) { mode = "ppl"; ppl_bin = argv[++i]; }
        else if (a == "--draft" && i + 1 < argc) { mode = "spec"; draft_path = argv[++i]; }
        else if (a == "--draft-k" && i + 1 < argc) draft_k = std::stoi(argv[++i]);
        else if (a == "--generate") mode = "generate";
        else if (a == "--concurrent" && i + 1 < argc) { mode = "concurrent"; n_concurrent = std::stoi(argv[++i]); }
        else if (a == "--dump-logits" && i + 1 < argc) { mode = "dump"; dump_logits_path = argv[++i]; }
        else if (a == "--prompt-ids" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) prompt_ids.push_back(std::stoul(tok));
        } else if (a == "--eos-ids" && i + 1 < argc) {
            eos_ids.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) eos_ids.push_back(std::stoul(tok));
        } else if (a == "--threads" && i + 1 < argc) {
            threads_list.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) threads_list.push_back(std::stoi(tok));
        } else if (a == "--prompt-len" && i + 1 < argc) prompt_len = std::stoi(argv[++i]);
        else if ((a == "--gen-tokens" || a == "--gen-len") && i + 1 < argc) gen_tokens = std::stoi(argv[++i]);
        else if (a == "--rep-penalty" && i + 1 < argc) rep_penalty = std::stof(argv[++i]);
        else if (a == "--temperature" && i + 1 < argc) g_sample_temp = std::stof(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) g_sample_top_p = std::stof(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) g_sample_rng.seed(std::stoull(argv[++i]));
        else if (a == "--json" && i + 1 < argc) json_out = argv[++i];
    }

    if (model_path.empty()) {
        std::cerr << "Usage: bitlut_cli --model <file.blut> [--bench | --generate | --concurrent N | --dump-logits out.bin]\n";
        return 1;
    }

    auto t_load0 = std::chrono::steady_clock::now();
    BlutModel model;
    if (!model.load(model_path)) return 1;
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();

    if (mode != "generate") {
        std::cout << "[BitLUT-Edge v3.0] Loaded " << model_path << " ("
                  << (model.mmap_size / (1024.0 * 1024.0)) << " MiB, D=" << model.hdr.hidden_size
                  << ", I=" << model.hdr.intermediate_size << ", L=" << model.hdr.num_layers
                  << ", Hadamard=" << model.hdr.hadamard_blk << ") via mmap in " << load_ms << " ms\n";
#if defined(__AVX512BW__) && defined(__AVX512VL__)
        std::cout << "[BitLUT-Edge v4.1] Active SIMD Kernel: AVX-512 (FWHT-128 + Persistent-OMP + INT16-Fused 2-Step T-MAC 2b/3b/4b)\n";
#elif defined(__aarch64__) && defined(__ARM_NEON)
        std::cout << "[BitLUT-Edge v4.1] Active SIMD Kernel: ARM NEON (FWHT-128 + OpenMP + INT16-Fused 2-Step T-MAC 2b/3b/4b)\n";
#else
        std::cout << "[BitLUT-Edge v4.1] Active SIMD Kernel: Portable Scalar\n";
#endif
    }

    if (mode == "dump") {
        InferenceState st;
        st.init(model, 256);
        int nt = threads_list.empty() ? 2 : threads_list[0];
        uint32_t next_id = 0;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            bool last = (i + 1 == prompt_ids.size());
            next_id = forward_token(model, st, prompt_ids[i], static_cast<uint32_t>(i), nt, last);
        }
        std::vector<float> logits0 = st.logits;
        uint32_t next_id1 = forward_token(model, st, next_id, static_cast<uint32_t>(prompt_ids.size()), nt, true);
        std::vector<float> logits1 = st.logits;
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&next_id), 4);
        ofs.write(reinterpret_cast<const char*>(&next_id1), 4);
        ofs.write(reinterpret_cast<const char*>(logits0.data()), logits0.size() * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(logits1.data()), logits1.size() * sizeof(float));
        std::cout << "[Dump] step0 next_id=" << next_id << ", step1 next_id=" << next_id1
                  << " -> " << dump_logits_path << "\n";
        return 0;
    }


    if (mode == "spec") {
        BlutModel draft_model;
        if (!draft_model.load(draft_path)) return 1;
        int nt = threads_list.empty() ? 2 : threads_list[0];
        if (prompt_ids.empty()) {
            prompt_ids.resize(prompt_len);
            for (int i = 0; i < prompt_len; ++i) prompt_ids[i] = 785 + (i * 37) % 10000;
        }
        uint32_t max_seq = static_cast<uint32_t>(prompt_ids.size() + gen_tokens + draft_k + 32);
        InferenceState st_t, st_d;
        st_t.init(model, max_seq);
        st_d.init(draft_model, max_seq);
        PrefillScratch ps_t, ps_d;

        std::vector<uint8_t> seen_mask(model.hdr.vocab_size, 0);
        std::vector<uint32_t> seen_list;
        seen_list.reserve(prompt_ids.size() + gen_tokens + 8);
        auto mark_seen = [&](uint32_t tid) {
            if (tid < seen_mask.size() && !seen_mask[tid]) {
                seen_mask[tid] = 1;
                seen_list.push_back(tid);
            }
        };
        for (uint32_t tid : prompt_ids) mark_seen(tid);

        auto apply_rp_and_argmax = [&](std::vector<float>& logits) -> uint32_t {
            if (rep_penalty != 1.0f) {
                for (uint32_t tid : seen_list) {
                    if (tid < logits.size()) {
                        float& v = logits[tid];
                        v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
                    }
                }
            }
            uint32_t best_id = 0;
            float best_val = logits[0];
            for (uint32_t v = 1; v < logits.size(); ++v) {
                if (logits[v] > best_val) { best_val = logits[v]; best_id = v; }
            }
            return best_id;
        };

        // 1. Batched Prefill on both Target & Draft
        auto t0 = std::chrono::steady_clock::now();
        uint32_t cur_tok = forward_prefill_batch(
            model, st_t, ps_t, prompt_ids.data(), static_cast<uint32_t>(prompt_ids.size()),
            0, nt, true, rep_penalty, &seen_list
        );
        (void)forward_prefill_batch(
            draft_model, st_d, ps_d, prompt_ids.data(), static_cast<uint32_t>(prompt_ids.size()),
            0, nt, false
        );
        double t_pre = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        // 2. Speculative Decode Loop (Lossless Greedy Verification!)
        auto t1 = std::chrono::steady_clock::now();
        std::vector<uint32_t> generated;
        generated.reserve(gen_tokens);
        std::vector<uint32_t> draft_toks(draft_k);
        std::vector<uint32_t> verify_in(draft_k + 1);
        std::vector<float> target_normed;
        uint32_t pos = static_cast<uint32_t>(prompt_ids.size());
        uint64_t total_drafted = 0, total_accepted = 0, n_steps = 0;

        auto emit_tok = [&](uint32_t tok) -> bool {
            generated.push_back(tok);
            mark_seen(tok);
            if (stream_out) std::cout << tok << "\n" << std::flush;
            for (uint32_t e : eos_ids) if (tok == e) return true;
            return static_cast<int>(generated.size()) >= gen_tokens;
        };

        bool done = emit_tok(cur_tok);
        while (!done) {
            n_steps++;
            int k_run = std::min(draft_k, gen_tokens - static_cast<int>(generated.size()));
            if (k_run <= 0) break;

            // Draft K tokens quickly with 0.5B
            uint32_t dt = cur_tok;
            for (int j = 0; j < k_run; ++j) {
                dt = forward_token(draft_model, st_d, dt, pos + static_cast<uint32_t>(j), nt, true);
                draft_toks[j] = dt;
            }
            total_drafted += k_run;

            // Verify all (cur_tok + draft_toks[0..k_run-1]) in ONE batched pass on 1.5B Target!
            verify_in[0] = cur_tok;
            for (int j = 0; j < k_run; ++j) verify_in[j + 1] = draft_toks[j];
            forward_prefill_batch(
                model, st_t, ps_t, verify_in.data(), static_cast<uint32_t>(k_run + 1),
                pos, nt, false, 1.0f, nullptr, &target_normed
            );

            // Exact greedy verification step-by-step
            int n_acc = 0;
            uint32_t next_tok = 0;
            for (int j = 0; j <= k_run; ++j) {
                const float* xn = target_normed.data() + static_cast<size_t>(j) * st_t.D;
                #pragma omp parallel num_threads(nt) if(nt > 1)
                {
                    lm_head_gemv_omp(model, xn, st_t.logits.data(), st_t.alut);
                }
                uint32_t t_tok = apply_rp_and_argmax(st_t.logits);
                if (j < k_run && t_tok == draft_toks[j]) {
                    total_accepted++;
                    n_acc++;
                    if (emit_tok(t_tok)) { done = true; break; }
                } else {
                    next_tok = t_tok;
                    if (emit_tok(t_tok)) { done = true; break; }
                    break;
                }
            }
            if (!done) {
                pos += static_cast<uint32_t>(n_acc + 1);
                cur_tok = next_tok;
            }
        }
        double t_dec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        double rss, hwm; get_proc_mem_mb(rss, hwm);
        double acc_rate = total_drafted ? (100.0 * total_accepted / total_drafted) : 0.0;
        double avg_tok_step = n_steps ? (static_cast<double>(generated.size()) / n_steps) : 0.0;

        if (!stream_out) {
            std::cout << "{\"mode\": \"speculative_v5\", \"draft_k\": " << draft_k
                      << ", \"ttft_ms\": " << (t_pre * 1000.0)
                      << ", \"decode_tok_s\": " << (generated.size() / std::max(t_dec, 1e-6))
                      << ", \"accept_rate_pct\": " << acc_rate
                      << ", \"tokens_per_step\": " << avg_tok_step
                      << ", \"total_drafted\": " << total_drafted
                      << ", \"total_accepted\": " << total_accepted
                      << ", \"vm_rss_mb\": " << rss
                      << ", \"vm_hwm_mb\": " << hwm
                      << ", \"gen_ids\": [";
            for (size_t i = 0; i < generated.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << generated[i];
            }
            std::cout << "]}\n";
        }
        return 0;
    }

    if (mode == "generate") {
        InferenceState st;
        st.init(model, static_cast<uint32_t>(prompt_ids.size() + gen_tokens + 16));
        int nt = threads_list.empty() ? 2 : threads_list[0];
        std::vector<uint8_t> seen_mask(model.hdr.vocab_size, 0);
        std::vector<uint32_t> seen_list;
        seen_list.reserve(prompt_ids.size() + gen_tokens);
        auto mark_seen = [&](uint32_t tid) {
            if (tid < seen_mask.size() && !seen_mask[tid]) {
                seen_mask[tid] = 1;
                seen_list.push_back(tid);
            }
        };
        for (uint32_t tid : prompt_ids) mark_seen(tid);
        PrefillScratch ps;
        auto t0 = std::chrono::steady_clock::now();
        uint32_t cur_tok = forward_prefill_batch(
            model, st, ps, prompt_ids.data(), static_cast<uint32_t>(prompt_ids.size()),
            0, nt, true, rep_penalty, &seen_list, nullptr, stream_out
        );
        double t_pre = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        auto t1 = std::chrono::steady_clock::now();
        std::vector<uint32_t> generated;
        generated.reserve(gen_tokens);
        for (int i = 0; i < gen_tokens; ++i) {
            generated.push_back(cur_tok);
            if (stream_out) {
                std::cout << cur_tok << "\n" << std::flush;
            }
            mark_seen(cur_tok);
            bool is_eos = false;
            for (uint32_t e : eos_ids) if (cur_tok == e) is_eos = true;
            if (is_eos) break;
            if (i + 1 < gen_tokens) {
                cur_tok = forward_token(model, st, cur_tok, static_cast<uint32_t>(prompt_ids.size() + i), nt, true, false,
                                        rep_penalty, &seen_list);
            }
        }
        double t_dec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        if (!stream_out) {
            std::cout << "{\"rep_penalty\": " << rep_penalty << ", \"ttft_ms\": " << (t_pre * 1000.0)
                      << ", \"prefill_tok_s\": " << (prompt_ids.size() / std::max(t_pre, 1e-6))
                      << ", \"gen_ids\": [";
            for (size_t i = 0; i < generated.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << generated[i];
            }
            std::cout << "], \"decode_tok_s\": " << (generated.size() / std::max(t_dec, 1e-6)) << "}\n";
        }
        return 0;
    }


    if (mode == "ppl") {
        std::ifstream ifs(ppl_bin, std::ios::binary);
        if (!ifs) { std::cerr << "Cannot open ppl bin: " << ppl_bin << "\n"; return 1; }
        uint32_t n_chunks = 0, seq_len = 0;
        ifs.read(reinterpret_cast<char*>(&n_chunks), 4);
        ifs.read(reinterpret_cast<char*>(&seq_len), 4);
        std::vector<uint32_t> all_toks(static_cast<size_t>(n_chunks) * seq_len);
        ifs.read(reinterpret_cast<char*>(all_toks.data()), all_toks.size() * 4);

        InferenceState st;
        st.init(model, seq_len + 16);
        PrefillScratch ps;
        int nt = threads_list.empty() ? 2 : threads_list[0];

        double nll_full = 0.0, nll_half = 0.0;
        uint64_t cnt_full = 0, cnt_half = 0;
        auto t0 = std::chrono::steady_clock::now();

        std::vector<float> normed_all;
        for (uint32_t c = 0; c < n_chunks; ++c) {
            const uint32_t* chunk = all_toks.data() + static_cast<size_t>(c) * seq_len;
            forward_prefill_batch(model, st, ps, chunk, seq_len, 0, nt, false, 1.0f, nullptr, &normed_all);

            // Compute logits & cross-entropy loss for positions 0 .. seq_len-2
            for (uint32_t pos = 0; pos + 1 < seq_len; ++pos) {
                const float* xn = normed_all.data() + static_cast<size_t>(pos) * st.D;
                #pragma omp parallel num_threads(nt) if(nt > 1)
                {
                    lm_head_gemv_omp(model, xn, st.logits.data(), st.alut);
                }
                uint32_t target = chunk[pos + 1];
                float max_l = st.logits[0];
                for (uint32_t v = 1; v < st.vocab_size; ++v) if (st.logits[v] > max_l) max_l = st.logits[v];
                double sum_e = 0.0;
                for (uint32_t v = 0; v < st.vocab_size; ++v) sum_e += std::exp(static_cast<double>(st.logits[v] - max_l));
                double nll = (std::log(sum_e) + static_cast<double>(max_l)) - static_cast<double>(st.logits[target]);
                nll_full += nll;
                cnt_full += 1;
                if (pos + 1 >= seq_len / 2) {
                    nll_half += nll;
                    cnt_half += 1;
                }
            }
            if ((c + 1) % 8 == 0 || c + 1 == n_chunks) {
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::printf("  [PPL %u/%u] full_ppl=%.4f (tok=%llu) | half_window_ppl=%.4f (tok=%llu) | %.1fs\n",
                            c + 1, n_chunks,
                            std::exp(nll_full / cnt_full), (unsigned long long)cnt_full,
                            std::exp(nll_half / cnt_half), (unsigned long long)cnt_half, dt);
                std::fflush(stdout);
            }
        }
        double full_ppl = std::exp(nll_full / cnt_full);
        double half_ppl = std::exp(nll_half / cnt_half);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double rss, hwm; get_proc_mem_mb(rss, hwm);
        std::printf("FINAL_PPL_JSON: {\"full_ppl\": %.4f, \"full_tokens\": %llu, \"half_window_ppl\": %.4f, \"half_tokens\": %llu, \"wall_sec\": %.2f, \"vm_hwm_mb\": %.2f}\n",
                    full_ppl, (unsigned long long)cnt_full, half_ppl, (unsigned long long)cnt_half, dt, hwm);
        return 0;
    }

    if (mode == "bench") {
        InferenceState st;
        st.init(model, static_cast<uint32_t>(prompt_len + gen_tokens + 16));
        std::vector<uint32_t> ptoks(prompt_len);
        for (int i = 0; i < prompt_len; ++i) ptoks[i] = 785 + (i * 37) % 10000;

        std::ostringstream js;
        js << "{\n  \"engine\": \"BitLUT-Edge v4.0 C++17 Batched-Prefill AVX-512 FWHT + Persistent-OMP + INT16-Fused 2-Step T-MAC\",\n";
        js << "  \"model_mib\": " << (model.mmap_size / (1024.0 * 1024.0)) << ",\n";
        js << "  \"mmap_load_ms\": " << load_ms << ",\n";
        js << "  \"prompt_len\": " << prompt_len << ",\n";
        js << "  \"gen_tokens\": " << gen_tokens << ",\n";
        js << "  \"speed\": {\n";

        for (size_t ti = 0; ti < threads_list.size(); ++ti) {
            int nt = threads_list[ti];
            uint32_t wtok = forward_token(model, st, ptoks[0], 0, nt, true);
            (void)forward_token(model, st, wtok, 1, nt, true);

            PrefillScratch ps;
            auto t0 = std::chrono::steady_clock::now();
            uint32_t cur_tok = forward_prefill_batch(model, st, ps, ptoks.data(), static_cast<uint32_t>(prompt_len), 0, nt, true);
            double t_prefill = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < gen_tokens; ++i) {
                cur_tok = forward_token(model, st, cur_tok, static_cast<uint32_t>(prompt_len + i), nt, true, false);
            }
            double t_decode = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();

            // Separate 8-token FWHT profiling pass (zero instrumentation bias on decode speed!)
            st.fwht_ns = 0.0;
            uint32_t ptok = cur_tok;
            for (int i = 0; i < 8; ++i) {
                ptok = forward_token(model, st, ptok, static_cast<uint32_t>(prompt_len + i), nt, true, true);
            }
            double fwht_per_tok_s = (st.fwht_ns / 1e9) / 8.0;
            double decode_per_tok_s = t_decode / gen_tokens;

            double prefill_tps = prompt_len / t_prefill;
            double decode_tps  = gen_tokens / t_decode;
            double ttft_ms     = t_prefill * 1000.0;
            double fwht_pct    = (fwht_per_tok_s / decode_per_tok_s) * 100.0;
            double rss, hwm;
            get_proc_mem_mb(rss, hwm);

            std::printf("  [BitLUT v3 C++ @ %dT] Prefill=%.2f tok/s (TTFT=%.1fms) | Decode=%.2f tok/s | FWHT=%.2f%% | RSS=%.1fMB | HWM=%.1fMB\n",
                        nt, prefill_tps, ttft_ms, decode_tps, fwht_pct, rss, hwm);
            js << "    \"" << nt << "T\": {\"prefill_tok_s\": " << prefill_tps
               << ", \"decode_tok_s\": " << decode_tps
               << ", \"ttft_ms\": " << ttft_ms
               << ", \"fwht_overhead_pct\": " << fwht_pct
               << ", \"rss_mb\": " << rss
               << ", \"hwm_mb\": " << hwm << "}" << (ti + 1 < threads_list.size() ? "," : "") << "\n";
        }
        js << "  }\n}\n";
        if (!json_out.empty()) {
            std::ofstream ofs(json_out);
            ofs << js.str();
        }
        return 0;
    }

    if (mode == "concurrent") {
        std::cout << "[BitLUT-Edge v3.0] Launching " << n_concurrent
                  << " concurrent independent sessions (shared mmap weights + "
                  << n_concurrent << " independent FP16 KV caches)...\n";
        std::vector<double> session_lat_ms(n_concurrent, 0.0);
        std::vector<uint32_t> last_tokens(n_concurrent, 0);
        std::vector<std::thread> workers;

        auto t_wall0 = std::chrono::steady_clock::now();
        for (int sid = 0; sid < n_concurrent; ++sid) {
            workers.emplace_back([&, sid]() {
                InferenceState st;
                st.init(model, static_cast<uint32_t>(prompt_len + gen_tokens + 16));
                auto ts0 = std::chrono::steady_clock::now();
                uint32_t tok = 785 + sid * 13;
                for (int i = 0; i < prompt_len; ++i) {
                    tok = forward_token(model, st, 785 + ((sid * 17 + i * 31) % 10000), static_cast<uint32_t>(i), 1, (i + 1 == prompt_len));
                }
                for (int i = 0; i < gen_tokens; ++i) {
                    tok = forward_token(model, st, tok, static_cast<uint32_t>(prompt_len + i), 1, true);
                }
                session_lat_ms[sid] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                last_tokens[sid] = tok;
            });
        }
        for (auto& th : workers) th.join();
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
        double total_gen = static_cast<double>(n_concurrent) * gen_tokens;
        double total_all = static_cast<double>(n_concurrent) * (prompt_len + gen_tokens);
        double agg_decode_tps = total_gen / wall_s;
        double agg_total_tps  = total_all / wall_s;
        double avg_lat_ms = 0.0, max_lat_ms = 0.0;
        for (double v : session_lat_ms) { avg_lat_ms += v; if (v > max_lat_ms) max_lat_ms = v; }
        avg_lat_ms /= n_concurrent;
        double rss, hwm;
        get_proc_mem_mb(rss, hwm);

        std::printf("  [%d-Concurrent] Wall=%.2fs | Agg Total=%.2f tok/s | Agg Decode=%.2f tok/s | Avg Session=%.1fms | Max=%.1fms | VmRSS=%.1fMB | VmHWM=%.1fMB\n",
                    n_concurrent, wall_s, agg_total_tps, agg_decode_tps, avg_lat_ms, max_lat_ms, rss, hwm);

        if (!json_out.empty()) {
            std::ofstream ofs(json_out);
            ofs << "{\n"
                << "  \"n_concurrent\": " << n_concurrent << ",\n"
                << "  \"prompt_len\": " << prompt_len << ",\n"
                << "  \"gen_tokens\": " << gen_tokens << ",\n"
                << "  \"wall_time_s\": " << wall_s << ",\n"
                << "  \"agg_total_tok_s\": " << agg_total_tps << ",\n"
                << "  \"agg_decode_tok_s\": " << agg_decode_tps << ",\n"
                << "  \"avg_session_latency_ms\": " << avg_lat_ms << ",\n"
                << "  \"max_session_latency_ms\": " << max_lat_ms << ",\n"
                << "  \"vm_rss_mb\": " << rss << ",\n"
                << "  \"vm_hwm_mb\": " << hwm << "\n"
                << "}\n";
        }
        return 0;
    }
    return 0;
}
