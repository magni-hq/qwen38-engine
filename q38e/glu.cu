// gate_up of the MLP with the activation in its output stage: CUTLASS's SM120 NVFP4 product (vLLM's configuration) up to its accumulators, then
// silu(gate) * up and the NVFP4 operand of down_proj straight from registers. Two kernels write and read back 70 KB per row in between.
// The weight's rows come in an order that puts matching gate and up values into the same thread (see glu_order in model.py).
// Rounding is that of the two kernels (BF16 after the product, after silu and after the multiplication), so the output is the same to the bit.
#include "cutlass/cutlass.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include <cuda_bf16.h>
#include <cuda_fp8.h>

using namespace cute;

namespace {
__device__ __forceinline__ float rb(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ unsigned e2m1(float x) {                     // saturating, ties to even
    float a = fabsf(x);
    unsigned c = (a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
    return c | (signbit(x) ? 8u : 0u);
}

using Pair = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using One = Shape<_1, _1, _1>;
using D_ = cutlass::bfloat16_t;
using Tile_ = Shape<_128, _128, _128>;
using Stock = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, Tile_, One, cutlass::epilogue::collective::EpilogueTileAuto, float, float,
    D_, cutlass::layout::RowMajor, 8, D_, cutlass::layout::RowMajor, 8, cutlass::epilogue::collective::EpilogueScheduleAuto,
    cutlass::epilogue::fusion::LinearCombination<D_, float>>::CollectiveOp;

struct Glu : Stock {
    struct Arguments : Stock::Arguments { uint8_t *q, *sf; float alpha, gsf; };
    struct Params : Stock::Params { uint8_t *q, *sf; float alpha, gsf; };
    Params const& mine;

    template <class P>
    static Params to_underlying_arguments(P const& shape, Arguments const& a, void* work) {
        Params p;
        static_cast<typename Stock::Params&>(p) = Stock::to_underlying_arguments(shape, a, work);
        p.q = a.q; p.sf = a.sf; p.alpha = a.alpha; p.gsf = a.gsf;
        return p;
    }
    CUTLASS_DEVICE Glu(Params const& p, typename Stock::TensorStorage& t) : Stock(p, t), mine(p) {}

    template <class PS, class TS, class TC, class AE, class AL, class MMA>
    CUTLASS_DEVICE auto store(typename Stock::LoadPipeline, typename Stock::LoadPipelineState ls, typename Stock::StorePipeline,
                              typename Stock::StorePipelineState ss, PS shape, TS, TC at, cute::Tensor<AE, AL> acc, MMA mma, int thread,
                              typename Stock::TensorStorage&, int = -1) {
        const int M = get<0>(shape), N = get<1>(shape);
        auto where = mma.get_slice(thread).partition_C(
            local_tile(make_identity_tensor(make_shape(M, N)), take<0, 2>(TS{}), make_coord(get<0>(at), get<1>(at))));
        constexpr int NM = decltype(size<1>(acc))::value, NN = decltype(size<2>(acc))::value;
        static_assert(decltype(size<0>(acc))::value == 4 && NN % 4 == 0, "a thread holds rows g, g + 8 and columns 2t, 2t + 1 of 16 x 8 products");
#pragma unroll
        for (int i = 0; i < NM; i++)
#pragma unroll
            for (int b = 0; b < NN / 4; b++) {                              // 16 features: gate 0-7, gate 8-15, up 0-7, up 8-15
                const int col = get<1>(where(0, i, 4 * b)), blk = col / 128 * 4 + (col / 16 % 2) * 2 + b, t2 = col % 8;
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const int row = get<0>(where(2 * r, i, 4 * b));
                    float v[4], m = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float g = rb(mine.alpha * acc(2 * r + j % 2, i, 4 * b + j / 2)), u = rb(mine.alpha * acc(2 * r + j % 2, i, 4 * b + 2 + j / 2));
                        v[j] = rb(rb(silu(g)) * u);
                        m = fmaxf(m, fabsf(v[j]));
                    }
                    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
                    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
                    __nv_fp8_e4m3 s8(m * mine.gsf * (1.f / 6.f));
                    const float s = float(s8), k = s != 0.f ? mine.gsf / s : 0.f;
                    unsigned lo = (e2m1(v[0] * k) | e2m1(v[1] * k) << 4) << (4 * t2), hi = (e2m1(v[2] * k) | e2m1(v[3] * k) << 4) << (4 * t2);
                    lo |= __shfl_xor_sync(~0u, lo, 1); lo |= __shfl_xor_sync(~0u, lo, 2);
                    hi |= __shfl_xor_sync(~0u, hi, 1); hi |= __shfl_xor_sync(~0u, hi, 2);
                    if (t2 == 0 && row < M) {
                        *reinterpret_cast<uint2*>(mine.q + size_t(row) * (N / 4) + blk * 8) = make_uint2(lo, hi);
                        mine.sf[size_t(row >> 7) * (N / 32) * 128 + (blk >> 2) * 512 + (row & 31) * 16 + (row >> 5 & 3) * 4 + (blk & 3)] = s8.__x;
                    }
                }
            }
        return cute::make_tuple(ls, ss);
    }
    CUTLASS_DEVICE auto store_tail(typename Stock::LoadPipeline, typename Stock::LoadPipelineState ls, typename Stock::StorePipeline,
                                   typename Stock::StorePipelineState ss) { return cute::make_tuple(ls, ss); }
};

// Two groups of 128 threads with a tile each: one multiplies while the other writes. 6% faster here than vLLM's 256 threads on one tile.
using Main = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, Pair, cutlass::layout::RowMajor, 32, Pair, cutlass::layout::ColumnMajor, 32, float,
    Tile_, One, cutlass::gemm::collective::StageCountAutoCarveout<int(sizeof(typename Stock::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Glu, cutlass::gemm::PersistentScheduler>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
}  // namespace

template <class S>
static S rows_of(int n) {                                                   // stride of [rows, n], packed, one batch
    S s{};
    get<0>(s) = n;
    return s;
}

extern "C" int q38e_glu_mm(cudaStream_t stream, int M, int N, int K, const void* A, const void* As, const void* B, const void* Bs, float alpha, float gsf,
                           void* q, void* sf) {
    using Scales = typename Main::Sm1xxBlkScaledConfig;
    typename Gemm::Arguments a;
    a.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    a.problem_shape = {M, N, K, 1};
    a.mainloop = {static_cast<cutlass::float_e2m1_t const*>(A), rows_of<typename Kernel::StrideA>(K),
                  static_cast<cutlass::float_e2m1_t const*>(B), rows_of<typename Kernel::StrideB>(K),
                  static_cast<cutlass::float_ue4m3_t const*>(As), Scales::tile_atom_to_shape_SFA(make_shape(M, N, K, 1)),
                  static_cast<cutlass::float_ue4m3_t const*>(Bs), Scales::tile_atom_to_shape_SFB(make_shape(M, N, K, 1))};
    a.epilogue.ptr_C = a.epilogue.ptr_D = static_cast<D_*>(q);              // the stock stage's descriptors want an address; nothing goes through them
    a.epilogue.dC = a.epilogue.dD = rows_of<typename Kernel::StrideD>(N);
    a.epilogue.q = static_cast<uint8_t*>(q); a.epilogue.sf = static_cast<uint8_t*>(sf);
    a.epilogue.alpha = alpha; a.epilogue.gsf = gsf;
    Gemm g;
    if (Gemm::can_implement(a) != cutlass::Status::kSuccess) return -1;
    if (Gemm::get_workspace_size(a) != 0) return -2;
    if (g.initialize(a, nullptr, stream) != cutlass::Status::kSuccess) return -3;
    if (g.run(stream) != cutlass::Status::kSuccess) return -4;
    return cudaGetLastError();
}
