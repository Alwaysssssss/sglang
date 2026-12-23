// SPDX-License-Identifier: Apache-2.0
// One unmasked H3 sequence. FA2 provides all math and tail masking.
// Compiled only against the version pinned by build.sh.
#include "flash.h"
#include "flash_fwd_kernel.h"

// FA2 takes a templated Params object. Expose the single-sequence H3 layout to
// its device code without modifying the generic FA2 implementation. Keep 64-bit
// strides because a contiguous [2^20, 56, 128] tensor exceeds 2^31 elements.
struct ContiguousH3Params : Flash_fwd_params {
    static constexpr index_t q_row_stride = 56 * 128, k_row_stride = q_row_stride,
                             v_row_stride = q_row_stride, o_row_stride = q_row_stride;
    static constexpr index_t q_head_stride = 128, k_head_stride = q_head_stride,
                             v_head_stride = q_head_stride, o_head_stride = q_head_stride;
    static constexpr int h_h_k_ratio = 1;
    static constexpr int *cu_seqlens_q = nullptr, *cu_seqlens_k = nullptr,
                         *leftpad_k = nullptr, *seqused_k = nullptr;
    static constexpr void *knew_ptr = nullptr;
    static constexpr bool unpadded_lse = false, seqlenq_ngroups_swapped = false;
};

// K/V have contiguous head planes. Each plane has n rows, so its stride
// depends on the current request. Keep Q and O in sequence-major layout.
struct HeadMajorH3Params : ContiguousH3Params {
    using Flash_fwd_params::k_row_stride;
    using Flash_fwd_params::v_row_stride;
    using Flash_fwd_params::k_head_stride;
    using Flash_fwd_params::v_head_stride;
};

template<typename H3Traits, typename Params, bool WriteLSE, bool PrefetchKV, bool Grouped>
__global__ void h3_attention(__grid_constant__ const Params p) {
    // One query tile per CTA. Keep the uneven-M/N checks for the last tile.
    const int block = Grouped ? blockIdx.x + blockIdx.z * gridDim.x : blockIdx.x;
    flash::compute_attn_1rowblock<H3Traits, false, false, false, false, false, true,
                                  false, false, WriteLSE, PrefetchKV>(p, 0, blockIdx.y, block);
}

template<typename H3Traits, typename Params = Flash_fwd_params, bool WriteLSE = true,
         bool PrefetchKV = false, bool Grouped = false>
static int launch(int m, int n, void* q, void* k, void* v, void* out, void* lse,
                  cudaStream_t stream, int heads = 56, int row_stride = 56 * 128) {
    if (m <= 0 || m > n || n > (1 << 20)) return cudaErrorInvalidValue;
    Params params{};
    Flash_fwd_params& p = params;
    p.q_ptr = q;
    p.k_ptr = k;
    p.v_ptr = v;
    p.o_ptr = out;
    p.softmax_lse_ptr = lse;
    p.b = 1;
    p.h = p.h_k = heads;
    p.h_h_k_ratio = 1;
    p.q_row_stride = p.k_row_stride = p.v_row_stride = row_stride;
    p.o_row_stride = heads * 128;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = 128;
    if constexpr (std::is_same_v<Params, HeadMajorH3Params>) {
        p.k_head_stride = p.v_head_stride = n * 128;
        p.k_row_stride = p.v_row_stride = 128;
    }
    p.d = p.d_rounded = 128;
    p.total_q = p.seqlen_q = m;
    p.seqlen_k = n;
    p.seqlen_q_rounded = (m + 127) / 128 * 128;
    p.seqlen_k_rounded = (n + 127) / 128 * 128;
    p.scale_softmax = 1.0 / sqrt(128.0);
    p.scale_softmax_log2 = p.scale_softmax * M_LOG2E;
    p.scale_softmax_rp_dropout = p.scale_softmax;
    p.p_dropout = p.rp_dropout = 1;
    p.window_size_left = p.window_size_right = -1;
    p.is_bf16 = p.is_seqlens_k_cumulative = true;
    if constexpr (H3Traits::kSmemSize > 48 * 1024) {
        const auto err = cudaFuncSetAttribute(h3_attention<H3Traits, Params, WriteLSE, PrefetchKV, Grouped>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, H3Traits::kSmemSize);
        if (err != cudaSuccess) return err;
    }
    dim3 grid((m + H3Traits::kBlockM - 1) / H3Traits::kBlockM, p.h);
    if constexpr (Grouped) {
        // Keep up to 32 neighboring Q tiles for each head together.
        if (grid.x > 32) grid = dim3(32, p.h, (grid.x + 31) / 32);
    }
    h3_attention<H3Traits, Params, WriteLSE, PrefetchKV, Grouped>
        <<<grid, H3Traits::kNThreads, H3Traits::kSmemSize, stream>>>(params);
    return cudaGetLastError();
}

// The 32-key variants retain FA2's reduction order. The 64-key variant
// changes the order of FP32 accumulation and the BF16 softmax rounding.
using Base = Flash_fwd_kernel_traits<128, 128, 32, 4, false, false, cutlass::bfloat16_t>;
using Wide32 = Flash_fwd_kernel_traits<128, 256, 32, 8, true, true, cutlass::bfloat16_t>;
using Wide64 = Flash_fwd_kernel_traits<128, 256, 64, 8, false, false, cutlass::bfloat16_t>;

#ifndef H3_FORWARD_WIDTH
extern "C" int h3_bf16_sm89_v1(int m, int n, void* q, void* k, void* v, void* out,
                               void* lse, cudaStream_t stream) {
    return launch<Base>(m, n, q, k, v, out, lse, stream);
}

extern "C" int h3_bf16_sm89_q256_n32(int m, int n, void* q, void* k, void* v, void* out,
                                     void* lse, cudaStream_t stream) {
    return launch<Wide32>(m, n, q, k, v, out, lse, stream);
}

extern "C" int h3_bf16_sm89_q256_n64(int m, int n, void* q, void* k, void* v, void* out,
                                     void* lse, cudaStream_t stream) {
    return launch<Wide64>(m, n, q, k, v, out, lse, stream);
}

extern "C" int h3_bf16_sm89_static_v1(int m, int n, void* q, void* k, void* v, void* out,
                                      void* lse, cudaStream_t stream) {
    return launch<Base, ContiguousH3Params>(m, n, q, k, v, out, lse, stream);
}

extern "C" int h3_bf16_sm89_static_q256_n32(int m, int n, void* q, void* k, void* v,
                                            void* out, void* lse, cudaStream_t stream) {
    return launch<Wide32, ContiguousH3Params>(m, n, q, k, v, out, lse, stream);
}

extern "C" int h3_bf16_sm89_static_q256_n64(int m, int n, void* q, void* k, void* v,
                                            void* out, void* lse, cudaStream_t stream) {
    return launch<Wide64, ContiguousH3Params>(m, n, q, k, v, out, lse, stream);
}

#else
// Separate translation units allow the three forward-only tiles to build
// concurrently. All exports keep the original calling convention. Forward-only
// kernels accept a null LSE pointer and only write the BF16 attention result.
#if H3_FORWARD_WIDTH == 0
using H3ForwardTile = Base;
#define H3_EXPORT(name) h3_bf16_sm89_##name##_v1
#elif H3_FORWARD_WIDTH == 32
using H3ForwardTile = Wide32;
#define H3_EXPORT(name) h3_bf16_sm89_##name##_q256_n32
#elif H3_FORWARD_WIDTH == 64
using H3ForwardTile = Wide64;
#define H3_EXPORT(name) h3_bf16_sm89_##name##_q256_n64
#else
#error Unsupported forward-only tile
#endif

// Ulysses gathers [rows, 3, group_heads, 128] before attention. Read the
// three interleaved views in place and return contiguous rows for scatter.
extern "C" int H3_EXPORT(sp)(int rows, int heads, void* q, void* k, void* v,
                             void* out, cudaStream_t stream) {
    if (heads < 1 || heads > 3) return cudaErrorInvalidValue;
    return launch<H3ForwardTile, Flash_fwd_params, false>(
        rows, rows, q, k, v, out, nullptr, stream, heads, 3 * heads * 128);
}

extern "C" int H3_EXPORT(no_lse)(int m, int n, void* q, void* k, void* v,
                                 void* out, void* lse, cudaStream_t stream) {
    return launch<H3ForwardTile, ContiguousH3Params, false>(m, n, q, k, v, out, lse, stream);
}

extern "C" int H3_EXPORT(head_major)(int m, int n, void* q, void* k, void* v,
                                     void* out, void* lse, cudaStream_t stream) {
    return launch<H3ForwardTile, HeadMajorH3Params, false>(m, n, q, k, v, out, lse, stream);
}

extern "C" int H3_EXPORT(grouped)(int m, int n, void* q, void* k, void* v,
                                  void* out, void* lse, cudaStream_t stream) {
    return launch<H3ForwardTile, ContiguousH3Params, false, false, true>(
        m, n, q, k, v, out, lse, stream);
}

#if H3_FORWARD_WIDTH == 32
extern "C" int H3_EXPORT(prefetch)(int m, int n, void* q, void* k, void* v,
                                   void* out, void* lse, cudaStream_t stream) {
    return launch<H3ForwardTile, ContiguousH3Params, false, true>(m, n, q, k, v, out, lse, stream);
}
#endif
#endif
