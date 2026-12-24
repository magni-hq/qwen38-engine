// Glue kernels between the big matrix multiplies: each fuses a chain of small ops into one launch.
// Rounding follows the PyTorch path in model.py (BF16 after every op that path rounds), so outputs can be compared.
// Rows: M = sequences x tokens per sequence. row_pos[m] is the row's position, row_slot[m] its cache slot.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace {
using bf = __nv_bfloat16;
constexpr int H = 5120, FFN = 17408, GV = 48, GD = 128;
constexpr float EPS = 1e-6f;

__device__ __forceinline__ float f(bf x) { return __bfloat162float(x); }
__device__ __forceinline__ float rb(float x) { return __bfloat162float(__float2bfloat16(x)); }   // round to BF16
__device__ __forceinline__ uint8_t q8(float x, float inv) { return __nv_fp8_e4m3(x * inv).__x; }  // saturating, RNE
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }

__device__ __forceinline__ void load8(float* o, const bf* p) {          // 8 BF16, 16-byte aligned
    uint4 u = *reinterpret_cast<const uint4*>(p);
    const bf* b = reinterpret_cast<const bf*>(&u);
    for (int i = 0; i < 8; i++) o[i] = f(b[i]);
}
__device__ __forceinline__ void store8(bf* p, const float* v) {
    uint4 u;
    bf* b = reinterpret_cast<bf*>(&u);
    for (int i = 0; i < 8; i++) b[i] = __float2bfloat16(v[i]);
    *reinterpret_cast<uint4*>(p) = u;
}
__device__ __forceinline__ unsigned e2m1(float x) {                     // saturating, ties to even
    float a = fabsf(x);
    unsigned c = (a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
    return c | (signbit(x) ? 8u : 0u);
}
// One 16-value NVFP4 block: packed nibbles to q (8 bytes), FP8 block scale to the swizzled 128x4-tile layout.
template <int BLKS>                                                      // blocks per row
__device__ __forceinline__ void quant4(const float* v, float gsf, uint8_t* q, uint8_t* sf, int row, int blk) {
    sf += size_t(row >> 7) * 128 * BLKS;
    row &= 127;
    float m = 0.f;
    for (int i = 0; i < 16; i++) m = fmaxf(m, fabsf(v[i]));
    __nv_fp8_e4m3 s8(m * gsf * (1.f / 6.f));
    float s = float(s8), r = s != 0.f ? gsf / s : 0.f;
    uint2 w = {0u, 0u};
    for (int i = 0; i < 8; i++) { w.x |= e2m1(v[i] * r) << (4 * i); w.y |= e2m1(v[i + 8] * r) << (4 * i); }
    *reinterpret_cast<uint2*>(q) = w;
    sf[(blk >> 2) * 512 + (row & 31) * 16 + (row >> 5) * 4 + (blk & 3)] = s8.__x;
}
template <int W>
__device__ __forceinline__ float block_sum(float v, float* sh) {        // sum over a block of W warps
    for (int k = 16; k; k >>= 1) v += __shfl_xor_sync(~0u, v, k);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < W; i++) s += sh[i];
    return s;
}

// x += h (if h), then RMSNorm with weight (unit + w), then quantize: FP8 (and BF16 for the GDN b/a gates) or NVFP4.
template <bool Q4>
__global__ void add_norm_quant(const bf* h, bf* x, const bf* w, float unit, float scale, uint8_t* q, uint8_t* sf,
                               bf* y) {
    __shared__ float sh[10];
    const int m = blockIdx.x, b = threadIdx.x;                          // 320 threads, one 16-value block each
    float v[16], g[16];
    bf* xp = x + size_t(m) * H + b * 16;
    load8(v, xp); load8(v + 8, xp + 8);
    if (h) {
        const bf* hp = h + size_t(m) * H + b * 16;
        load8(g, hp); load8(g + 8, hp + 8);
        for (int i = 0; i < 16; i++) v[i] = rb(v[i] + g[i]);
        store8(xp, v); store8(xp + 8, v + 8);
    }
    float s = 0.f;
    for (int i = 0; i < 16; i++) s += v[i] * v[i];
    s = rsqrtf(block_sum<10>(s, sh) * (1.f / H) + EPS);
    load8(g, w + b * 16); load8(g + 8, w + b * 16 + 8);
    for (int i = 0; i < 16; i++) v[i] = rb(v[i] * s * (unit + g[i]));
    if (y) { store8(y + size_t(m) * H + b * 16, v); store8(y + size_t(m) * H + b * 16 + 8, v + 8); }
    if (Q4) {
        quant4<H / 16>(v, scale, q + size_t(m) * (H / 2) + b * 8, sf, m, b);
    } else {
        uint4 u;
        uint8_t* p = reinterpret_cast<uint8_t*>(&u);
        for (int i = 0; i < 16; i++) p[i] = q8(v[i], scale);
        *reinterpret_cast<uint4*>(q + size_t(m) * H + b * 16) = u;
    }
}

// Static FP8 of M rows of N values (a multiple of 16), into rows `stride` apart.
__global__ void quant_rows8(const bf* x, int N, int stride, float inv, uint8_t* q) {
    const int b = blockIdx.x * 256 + threadIdx.x;
    if (b * 16 >= N) return;
    const bf* p = x + size_t(blockIdx.y) * N + b * 16;
    float v[16];
    load8(v, p); load8(v + 8, p + 8);
    uint4 u;
    uint8_t* c = reinterpret_cast<uint8_t*>(&u);
    for (int i = 0; i < 16; i++) c[i] = q8(v[i], inv);
    *reinterpret_cast<uint4*>(q + size_t(blockIdx.y) * stride + b * 16) = u;
}

// silu(gate) * up, then NVFP4 for down_proj. Gate and up come in the order of glu_order (model.py).
__global__ void glu_quant4(const bf* y, float gsf, uint8_t* q, uint8_t* sf) {
    const int m = blockIdx.y, b = blockIdx.x * 128 + threadIdx.x;
    if (b >= FFN / 16) return;
    const bf* p = y + size_t(m) * 2 * FFN + b / 4 * 128 + (b & 2) * 8 + (b & 1) * 64;
    float g[16], u[16];
    load8(g, p); load8(g + 8, p + 8); load8(u, p + 32); load8(u + 8, p + 40);
    for (int i = 0; i < 16; i++) g[i] = rb(rb(silu(g[i])) * u[i]);
    quant4<FFN / 16>(g, gsf, q + size_t(m) * (FFN / 2) + b * 8, sf, m, b);
}

// silu(gate) * up, then static FP8 (drafter).
__global__ void glu_quant8(const bf* y, float inv, uint8_t* q) {
    const int m = blockIdx.y, b = blockIdx.x * 128 + threadIdx.x;
    if (b >= FFN / 16) return;
    const bf* p = y + size_t(m) * 2 * FFN + b * 16;
    float g[16], u[16];
    load8(g, p); load8(g + 8, p + 8); load8(u, p + FFN); load8(u + 8, p + FFN + 8);
    uint4 o;
    uint8_t* c = reinterpret_cast<uint8_t*>(&o);
    for (int i = 0; i < 16; i++) c[i] = q8(rb(rb(silu(g[i])) * u[i]), inv);
    *reinterpret_cast<uint4*>(q + size_t(m) * FFN + b * 16) = o;
}

// DFlash2's two-tap convolution along the block: y[t] = (base0 + d0) x[t] + (base1 + d1) x[t - 1]. The per-group (16
// channels) deltas are coef[t, side, tap, 320]; base is [side, tap, 5120]. BF16 out (y), FP8 out (q), or both.
__global__ void conv2(const bf* x, const bf* coef, int side, const bf* base, float inv, int T, bf* y,
                      uint8_t* q) {
    const int t = blockIdx.y, c = (blockIdx.x * 64 + threadIdx.x) * 8;
    const bf* d = coef + size_t(t) * 1280 + side * 640;
    const bf* b = base + side * 2 * H + c;
    float a[8], p[8], w[8];
    load8(a, x + size_t(t) * H + c); load8(w, b);
    const float d0 = f(d[c / 16]);
    for (int i = 0; i < 8; i++) a[i] *= w[i] + d0;
    if (t % T) {                                                                // the first row of a block has no predecessor
        load8(p, x + size_t(t - 1) * H + c); load8(w, b + H);
        const float d1 = f(d[320 + c / 16]);
        for (int i = 0; i < 8; i++) a[i] += (w[i] + d1) * p[i];
    }
    if (y) store8(y + size_t(t) * H + c, a);
    if (q) {
        uint2 u;
        uint8_t* o = reinterpret_cast<uint8_t*>(&u);
        for (int i = 0; i < 8; i++) o[i] = q8(rb(a[i]), inv);
        *reinterpret_cast<uint2*>(q + size_t(t) * H + c) = u;
    }
}

// How rows map to sequences: T consecutive rows each, or (start given) len[b] <= T rows from start[b], with each row's
// sequence and index within it in seq and idx. Rows beyond the last sequence would be ignored, but callers use them all.
// Where the K/V of a sequence's position p is: in one region of L positions per slot, or (table given) in pages of 64 positions, with
// table [slots, L] naming the page of each stretch. Page 0 takes writes nobody reads.
constexpr int PAGE = 64;
struct Where {
    const int* table;
    int L;
    __device__ __forceinline__ int page(int slot, int p) const { return table ? table[size_t(slot) * L + p / PAGE] : 0; }
    template <class G>
    __device__ __forceinline__ size_t in(int page, int slot, int kv, int p) const {
        return (table ? (size_t(page) * G::NKV + kv) * PAGE + p % PAGE : (size_t(slot) * G::NKV + kv) * L + p) * G::HD;
    }
    template <class G>
    __device__ __forceinline__ size_t at(int slot, int kv, int p) const { return in<G>(page(slot, p), slot, kv, p); }
};
struct Layout {
    const int *start, *len, *seq, *idx;
    int T;
    __device__ int first(int b) const { return start ? start[b] : b * T; }
    __device__ int count(int b) const { return start ? len[b] : T; }
    __device__ int sequence(int m) const { return start ? seq[m] : m / T; }
    __device__ int index(int m) const { return start ? idx[m] : m % T; }
};

// Where a verify step finds and leaves its state when several draft paths of one sequence share it (TreeCache in model.py);
// null pointers mean the sequence's own slot. rd, wr: conv history and journal slots; s_rd, s_wr: recurrent state (s_wr < 0:
// this path does not commit); ctx: K/V slot of everything before the step's own rows.
struct Route {
    const int *rd, *wr, *s_rd, *s_wr, *ctx;
    static __device__ size_t at(const int* p, int b, size_t own) { return p ? size_t(p[b]) : own; }
};

using u64 = unsigned long long;
// Sampling, see sample.py. Noise is Philox4x32-10 of (token, position, use) keyed by the seed; uses: 0 draft, 1 accept, 2 sample.
__device__ __forceinline__ uint32_t philox(u64 seed, uint32_t pos, uint32_t token, uint32_t use) {
    uint32_t c0 = token, c1 = pos, c2 = use, c3 = 0, k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
    for (int i = 0; i < 10; i++) {
        const uint32_t h0 = __umulhi(0xD2511F53u, c0), l0 = 0xD2511F53u * c0, h1 = __umulhi(0xCD9E8D57u, c2), l1 = 0xCD9E8D57u * c2;
        c0 = h1 ^ c1 ^ k0; c1 = l1; c2 = h0 ^ c3 ^ k1; c3 = l0;
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    return c0;
}
__device__ __forceinline__ float gumbel(u64 seed, uint32_t pos, uint32_t token, uint32_t use) {
    const float u = (float(philox(seed, pos, token, use)) + .5f) * 0x1p-32f * .99999994f;
    return -logf(-log1pf(-u));                                           // the rare large values keep full precision
}
__device__ __forceinline__ u64 rank_key(float x, uint32_t token) {  // orders by x, then by lowest token id
    const int i = __float_as_int(x);
    return u64(i < 0 ? ~uint32_t(i) : uint32_t(i) | 0x80000000u) << 32 | uint32_t(~token);
}

// One block per row of logits. Bins of 1/64 below the row's maximum resolve every BF16 value above 2, so cutting the
// histogram at top-k / top-p equals sorting, except that tokens tied at the cutoff are all kept.
//
// With drafts (row i of a sequence judges draft i, its last row none): accept draft d with probability min(1, p/q),
// otherwise sample from max(p - q, 0). The row's output equals the draft exactly when it is accepted, and is distributed
// as p either way. q holds the drafter's probabilities of its 16 candidates.
constexpr int SBINS = 2048;
__global__ void sample(const bf* x, int V, const int* row_pos, const int* row_slot, const float* temp, const float* top_p,
                       const int* top_k, const int64_t* seed, Layout rows, int S, const int64_t* draft, const float* dq,
                       const int64_t* dcand, int64_t* out) {
    __shared__ float mass[SBINS + 1];
    __shared__ int cnt[SBINS + 1];
    __shared__ u64 best;
    __shared__ int lim;
    __shared__ float kept;
    const int m = blockIdx.x, t = threadIdx.x, s = row_slot[m];
    x += size_t(m) * V;
    if (t == 0) best = 0;
    __syncthreads();
    u64 b = 0;
    float v[8];
    for (int i = t * 8; i < V; i += blockDim.x * 8) {
        load8(v, x + i);
        for (int j = 0; j < 8; j++) { const u64 k = rank_key(v[j], i + j); b = k > b ? k : b; }
    }
    atomicMax(&best, b);
    __syncthreads();
    const uint32_t arg = ~uint32_t(best);
    __syncthreads();                                                    // everyone has read best before it is reset below
    const float tau = temp[s], P = top_p[s];
    const int K = top_k[s];
    if (tau == 0.f) {
        if (t == 0) out[m] = arg;
        return;
    }
    const float top = f(x[arg]), inv = 1.f / tau;
    auto bin = [&](float y) { const float d = (top - y) * 64.f; return d < float(SBINS) ? int(d) : SBINS; };
    for (int i = t; i <= SBINS; i += blockDim.x) { mass[i] = 0.f; cnt[i] = 0; }
    __syncthreads();
    float tm = 0.f;
    int tc = 0;
    for (int i = t * 8; i < V; i += blockDim.x * 8) {
        load8(v, x + i);
        for (int j = 0; j < 8; j++) {
            const int h = bin(v[j]);
            const float p = expf((v[j] - top) * inv);
            if (h == SBINS) { tm += p; tc++; }
            else { atomicAdd(&mass[h], p); atomicAdd(&cnt[h], 1); }
        }
    }
    atomicAdd(&mass[SBINS], tm);
    atomicAdd(&cnt[SBINS], tc);
    __syncthreads();
    if (t == 0) {
        int last = SBINS, n = 0;
        float sum = 0.f;
        for (int i = 0; i <= SBINS; i++) {
            n += cnt[i]; sum += mass[i];
            if (K > 0 && n >= K) { last = i; break; }
        }
        if (P < 1.f) {
            const float want = P * sum;
            sum = 0.f;
            for (int i = 0; i < last; i++) {
                sum += mass[i];
                if (sum >= want) last = i;
            }
        }
        sum = 0.f;
        for (int i = 0; i <= last; i++) sum += mass[i];
        lim = last; kept = sum;
    }
    if (t == 0) best = 0;
    __syncthreads();
    const float norm = 1.f / kept;
    const int sq = draft ? rows.sequence(m) : 0, ix = draft ? rows.index(m) : 0;
    const bool drafted = draft && ix < rows.count(sq) - 1;
    uint32_t dc[16], d = 0;
    if (drafted) {
        const size_t o = size_t(sq) * S + ix;
        d = uint32_t(draft[o]);
        dq += o * 16;
        float q = 1.f;
        for (int j = 0; j < 16; j++) { dc[j] = uint32_t(dcand[o * 16 + j]); if (dc[j] == d) q = dq[j]; }
        const float y = f(x[d]), p = bin(y) <= lim ? expf((y - top) * inv) * norm : 0.f;
        if ((float(philox(seed[s], row_pos[m], 0, 1)) + .5f) * 0x1p-32f * q < p) {
            if (t == 0) out[m] = d;
            return;
        }
    }
    b = 0;
    for (int i = t * 8; i < V; i += blockDim.x * 8) {
        load8(v, x + i);
        for (int j = 0; j < 8; j++)
            if (bin(v[j]) <= lim) {
                float w = (v[j] - top) * inv;
                if (drafted)
                    for (int c = 0; c < 16; c++)
                        if (dc[c] == uint32_t(i + j) && dq[c] > 0.f) w = logf(fmaxf(expf(w) - dq[c] * kept, 0.f));
                if (w == -INFINITY) continue;
                const u64 k = rank_key(w + gumbel(seed[s], row_pos[m], i + j, 2), i + j);
                b = k > b ? k : b;
            }
    }
    atomicMax(&best, b);
    __syncthreads();
    if (t == 0) out[m] = best ? uint32_t(~uint32_t(best)) : d;           // nothing left only if p = q up to rounding
}

// The 16 largest of each row of logits, best first. Every thread keeps its 2 best, so a value is missed only when one thread's
// 1/512 of the vocabulary holds 3 of the top 16 (about 1 row in 500, and then a low one): fine for draft candidates.
__global__ void top16(const bf* x, int V, float* val, int64_t* id) {            // 512 threads
    __shared__ u64 key[1024];
    const int m = blockIdx.x, t = threadIdx.x;
    x += size_t(m) * V;
    u64 a = 0, b = 0;
    float v[8];
    for (int i = t * 8; i < V; i += 512 * 8) {
        load8(v, x + i);
        for (int j = 0; j < 8; j++) {
            const u64 k = rank_key(v[j], i + j);
            if (k > a) { b = a; a = k; } else if (k > b) b = k;
        }
    }
    key[t] = a; key[t + 512] = b;
    __syncthreads();
    for (int e = 0; e < 2; e++) {
        const u64 k = e ? b : a;
        int above = 0;
        for (int i = 0; i < 1024 && above < 16; i++) above += key[i] > k;
        if (above < 16) {
            const uint32_t token = ~uint32_t(k);
            val[m * 16 + above] = f(x[token]);
            id[m * 16 + above] = token;
        }
    }
}

// Draft path through 16 candidates per step, score[step, predecessor, successor], with the target's filter and noise.
// conf[step] estimates the chance that this draft and all before it are accepted, never increasing along the path. When
// sampling, it depends on the drafts before this one and on this step's distribution but not on the token drawn, so dropping
// drafts by confidence leaves the output distribution exact.
__global__ void walk(const float* score, const int64_t* cand, int S, const int* pos0, const int* slot, const float* temp,
                     const float* top_p, const int* top_k, const int64_t* seed, int64_t* out, float* dq, float* conf) {   // 16 threads per sequence
    const size_t b = blockIdx.x;
    const int t = threadIdx.x, sl = slot[b], K = top_k[sl] > 0 ? top_k[sl] : 16;
    const float T = temp[sl], P = top_p[sl], inv = T > 0.f ? 1.f / T : 1.f;
    score += b * S * 256; cand += b * S * 16; out += b * S; dq += b * S * 16; conf += b * S;
    constexpr unsigned ALL = 0xffffu;
    float before = 1.f, least = 1.f;
    for (int s = 0, prev = 0; s < S; s++) {
        float x = score[(s * 16 + prev) * 16 + t], peak = x, raw, self = 0.f;
        for (int k = 8; k; k >>= 1) peak = fmaxf(peak, __shfl_xor_sync(ALL, peak, k));
        raw = expf(x - peak);
        float all = raw;
        for (int k = 8; k; k >>= 1) all += __shfl_xor_sync(ALL, all, k);
        raw /= all;                                                      // the drafter's unfiltered probability
        const uint32_t token = uint32_t(cand[s * 16 + t]);
        if (T > 0.f) {
            float top = x;
            for (int k = 8; k; k >>= 1) top = fmaxf(top, __shfl_xor_sync(ALL, top, k));
            x = (x - top) * inv;
            const float p = expf(x);
            int above = 0;
            for (int r = 1; r < 16; r++) above += __shfl_sync(ALL, x, (t + r) & 15) > x;
            const float pk = above < K ? p : 0.f;
            float sum = pk, over = 0.f;
            for (int k = 8; k; k >>= 1) sum += __shfl_xor_sync(ALL, sum, k);
            for (int r = 1; r < 16; r++) {
                const float q = __shfl_sync(ALL, pk, (t + r) & 15);
                if (q > pk) over += q;
            }
            const bool keep = above < K && over < P * sum;
            float z = keep ? p : 0.f;
            for (int k = 8; k; k >>= 1) z += __shfl_xor_sync(ALL, z, k);
            const float q = keep ? p / z : 0.f;
            dq[s * 16 + t] = q;
            self = q * q;
            for (int k = 8; k; k >>= 1) self += __shfl_xor_sync(ALL, self, k);
            self = sqrtf(self);
            x = keep ? x + gumbel(seed[sl], pos0[b] + s, token, 0) : -INFINITY;
        }
        int best = t;
        for (int k = 8; k; k >>= 1) {
            const float y = __shfl_xor_sync(ALL, x, k);
            const int j = __shfl_xor_sync(ALL, best, k);
            if (y > x || (y == x && j < best)) { x = y; best = j; }
        }
        prev = best;
        if (T == 0.f) dq[s * 16 + t] = t == best;                        // a greedy draft is a certain one
        raw = __shfl_sync(ALL, raw, best);
        least = fminf(least, before * (T > 0.f ? self : raw));
        before *= T > 0.f ? .5f * (raw + self) : raw;
        if (t == 0) conf[s] = least;
        if (t == best) out[s] = token;
    }
}

// The K most valuable paths through score[S, 16 predecessors, 16 successors]: the greedy one, then those that leave it once for
// one of the next 7 successors and go on greedily, by the number of tokens they are expected to add. Thread 0 walks the greedy
// path, thread 1 + 7 s + r the one that takes successor r + 2 at step s.
__global__ void paths(const float* score, const int64_t* cand, int S, int K, int64_t* out) {
    __shared__ float gain[128];
    const int t = threadIdx.x, n = 7 * S + 1, leave = t ? (t - 1) / 7 : S, alt = t ? (t - 1) % 7 + 1 : 0;
    int path[16];
    float p = 1.f, sum = 0.f;
    if (t < n)
        for (int s = 0, prev = 0; s < S; s++) {
            const float* x = score + (s * 16 + prev) * 16;
            float v[16], top = -INFINITY, all = 0.f;
            for (int j = 0; j < 16; j++) { v[j] = x[j]; top = fmaxf(top, v[j]); }
            for (int j = 0; j < 16; j++) { v[j] = expf(v[j] - top); all += v[j]; }
            const int want = s == leave ? alt : 0;
            for (int j = 0; j < 16; j++) {
                int above = 0;
                for (int i = 0; i < 16; i++) above += v[i] > v[j] || (v[i] == v[j] && i < j);
                if (above == want) prev = j;
            }
            p *= v[prev] / all;
            if (s >= leave) sum += p;
            path[s] = prev;
        }
    gain[t] = t == 0 ? INFINITY : (t < n ? sum : -1.f);
    __syncthreads();
    int above = 0;
    for (int i = 0; i < n; i++) above += gain[i] > gain[t] || (gain[i] == gain[t] && i < t);
    if (t < n && above < K)
        for (int s = 0; s < S; s++) out[above * S + s] = cand[s * 16 + path[s]];
}

// GDN output: per-head RMSNorm, times silu(z), FP8 for out_proj. z sits behind the 10240 q/k/v columns of inp.
__global__ void gdn_post(const bf* o, const bf* inp, float zscale, const bf* w, float inv, uint8_t* q) {
    const int m = blockIdx.y, t = blockIdx.x * 192 + threadIdx.x;       // 16 threads per head, 8 values each
    float v[8], z[8], g[8], s = 0.f;
    load8(v, o + size_t(m) * GV * GD + t * 8);
    load8(z, inp + size_t(m) * 16384 + 10240 + t * 8);
    load8(g, w + (t & 15) * 8);
    for (int i = 0; i < 8; i++) s += v[i] * v[i];
    for (int k = 8; k; k >>= 1) s += __shfl_xor_sync(~0u, s, k);
    s = rsqrtf(s * (1.f / GD) + EPS);
    uint2 u;
    uint8_t* p = reinterpret_cast<uint8_t*>(&u);
    for (int i = 0; i < 8; i++) p[i] = q8(rb(rb(rb(v[i] * s) * g[i]) * silu(rb(z[i] * zscale))), inv);
    *reinterpret_cast<uint2*>(q + size_t(m) * GV * GD + t * 8) = u;
}

// Attention geometry: the target (gated, partial rotary, weights stored as 1 + w) and the DSpine drafter (plain).
struct Target { static constexpr int NQ = 24, NKV = 4, HD = 256, ROT = 64, GATE = 1; };
struct Draft { static constexpr int NQ = 32, NKV = 8, HD = 128, ROT = 128, GATE = 0; };

// Part 1: q/k norm, rotary embedding, KV append. inp row = NQ x (q, [gate]), NKV x k, NKV x v. HD / 8 threads per head.
template <class G>
__global__ void attn_prep(const bf* inp, float ks, float vs, const bf* qw, const bf* kw, const int* row_pos,
                          const int* row_slot, bf* qo, bf* K, bf* V, Where where) {
    constexpr int HD = G::HD, NQ = G::NQ, NKV = G::NKV, TH = HD / 8, QS = HD * (1 + G::GATE), HALF = G::ROT / 16;
    const int m = blockIdx.x, hd = threadIdx.x / TH, l = threadIdx.x % TH;
    const bool isq = hd < NQ;
    const bf* r = inp + size_t(m) * (NQ * QS + 2 * NKV * HD);
    const bf* src = isq ? r + hd * QS : r + NQ * QS + (hd - NQ) * HD;
    const bf* w = isq ? qw : kw;
    const float sc = isq ? 1.f : ks, unit = G::GATE;
    float v[8], g[8], s = 0.f;
    load8(v, src + l * 8); load8(g, w + l * 8);
    for (int i = 0; i < 8; i++) { v[i] = rb(v[i] * sc); s += v[i] * v[i]; }
    for (int k = TH / 2; k; k >>= 1) s += __shfl_xor_sync(~0u, s, k);
    s = rsqrtf(s * (1.f / HD) + EPS);
    for (int i = 0; i < 8; i++) v[i] = rb(v[i] * s * (unit + g[i]));
    const int pos = row_pos[m];
    if (l < 2 * HALF) {
        float pv[8], pg[8];
        const int pl = l ^ HALF;                                        // partner half of the rotary pair
        load8(pv, src + pl * 8); load8(pg, w + pl * 8);
        for (int i = 0; i < 8; i++) {
            float o = rb(rb(pv[i] * sc) * s * (unit + pg[i]));
            float a = float(pos) * powf(1e7f, -float((l & (HALF - 1)) * 8 + i) / (G::ROT / 2)), c, n;
            sincosf(a, &n, &c);
            v[i] = v[i] * rb(c) + (l < HALF ? -o : o) * rb(n);
        }
    }
    if (isq) {
        store8(qo + (size_t(m) * NQ + hd) * HD + l * 8, v);
    } else {
        const size_t at = where.at<G>(row_slot[m], hd - NQ, pos) + l * 8;
        store8(K + at, v);
        load8(v, r + NQ * QS + NKV * HD + (hd - NQ) * HD + l * 8);
        for (int i = 0; i < 8; i++) v[i] *= vs;
        store8(V + at, v);
    }
}

// Part 2: one CTA per (row, q head) over positions max(0, pos - window + 1) .. end - 1 (end = pos + 1 when causal) in chunks of 256, online softmax; then the output gate (target)
// and FP8 for o_proj. The live length comes from row_pos, so one captured graph serves every context length.
template <class G>
__global__ void attn_run(const bf* qi, const bf* inp, const bf* K, const bf* V, const int* row_pos, const int* row_end,
                         const int* row_slot, Where where, int window, float inv, uint8_t* out) {
    constexpr int HD = G::HD, NQ = G::NQ, NKV = G::NKV, TH = HD / 8, LANES = 256 / TH, QS = HD * (1 + G::GATE);
    __shared__ float q[HD], wt[256], acc_s[LANES][HD], sh[8];
    const int hd = blockIdx.x, m = blockIdx.y, t = threadIdx.x, d = t % TH, lane = t / TH;
    const int n = row_end ? row_end[m] : row_pos[m] + 1, first = max(0, row_pos[m] - window + 1);
    const auto at = [&](int p) { return where.at<G>(row_slot[m], hd / (NQ / NKV), p); };
    if (lane == 0) load8(q + d * 8, qi + (size_t(m) * NQ + hd) * HD + d * 8);
    __syncthreads();
    float acc[8] = {}, top = -1e30f, tot = 0.f;
    const float scale = HD == 256 ? 1.f / 16.f : 0.08838834764831845f;
    for (int c = first; c < n; c += 256) {
        float s = -1e30f;
        if (c + t < n) {
            const bf* kp = K + at(c + t);
            s = 0.f;
            for (int j = 0; j < HD / 8; j++) {
                float k[8];
                load8(k, kp + j * 8);
                for (int i = 0; i < 8; i++) s += q[j * 8 + i] * k[i];
            }
            s *= scale;
        }
        float mx = s;
        for (int k = 16; k; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, k));
        if ((t & 31) == 0) sh[t >> 5] = mx;
        __syncthreads();
        mx = top;
        for (int i = 0; i < 8; i++) mx = fmaxf(mx, sh[i]);
        const float keep = expf(top - mx), w = c + t < n ? expf(s - mx) : 0.f;
        top = mx;
        wt[t] = w;
        __syncthreads();
        tot = tot * keep + block_sum<8>(w, sh);
        for (int i = 0; i < 8; i++) acc[i] *= keep;
        for (int j = lane; j < 256 && c + j < n; j += LANES) {
            float v[8];
            load8(v, V + at(c + j) + d * 8);
            for (int i = 0; i < 8; i++) acc[i] += wt[j] * v[i];
        }
        __syncthreads();
    }
    for (int i = 0; i < 8; i++) acc_s[lane][d * 8 + i] = acc[i];
    __syncthreads();
    if (lane) return;
    float g[8];
    if (G::GATE) load8(g, inp + size_t(m) * (NQ * QS + 2 * NKV * HD) + hd * QS + HD + d * 8);
    uint2 u;
    uint8_t* p = reinterpret_cast<uint8_t*>(&u);
    for (int i = 0; i < 8; i++) {
        float o = 0.f;
        for (int k = 0; k < LANES; k++) o += acc_s[k][d * 8 + i];
        o = rb(o / tot);
        p[i] = q8(G::GATE ? rb(o * rb(sigm(g[i]))) : o, inv);
    }
    *reinterpret_cast<uint2*>(out + (size_t(m) * NQ + hd) * HD + d * 8) = u;
}

// ---- GDN over T tokens per sequence with lazy commit. Nothing speculative is ever written to the recurrent state: each
// step replays the sequence's pend[slot] accepted but uncommitted tokens from a ring journal (decay, k, per-row innovation),
// then runs its own T (or its Layout's count) tokens in registers and journals them behind the pending ones. The state is stored only when at least
// `lim` tokens are pending. Rejected entries are simply overwritten by the next step. The ring has R >= lim - 1 + 2 T rows, so
// a step never overwrites what it replays. The caller advances base/pend (Ring in model.py); everything stays on the GPU.

// Conv history shift + causal conv + SiLU, q/k L2 norm, gates. Scratch rows are b * T + t, journals are per slot. hist is
// [slots, HS, 10240] raw inputs: the 3 before the last step's tokens, then those tokens; n_acc of them were accepted. After a step longer
// than HS - 3 the last 3 accepted ones are in the last 3 rows (batch.py, _decode_paths).
__global__ void gdn_conv(const bf* inp, int stride, const bf* ba, const bf* cw, const float* alog, const bf* dtb,
                         const int* slot, const int* n_acc, const int* base, const int* pend, Layout rows, Route via, int R, int HS, bf* hist,
                         float* qn, float* kn, float* jk, bf* v, float* gate) {
    constexpr int C = 10240, MAXT = 16;
    const int b = blockIdx.y, e = blockIdx.x * 32 + threadIdx.x, c = e * 8;      // 16 threads per 128-wide head
    const size_t sl = slot[b], r0 = rows.first(b);
    const int T = rows.count(b), head = e >> 4, n = min(n_acc[sl], HS - 3), at = base[sl] + pend[sl];           // heads: 0-15 q, 16-31 k, 32-79 v
    const size_t wr = via.at(via.wr, b, sl);
    const bf* hr = hist + via.at(via.rd, b, sl) * HS * C + c;
    bf* hp = hist + wr * HS * C + c;
    uint4 x[3 + MAXT], cu[4];
    for (int j = 0; j < 3; j++) x[j] = *reinterpret_cast<const uint4*>(hr + size_t(n + j) * C);
    for (int t = 0; t < T; t++) x[3 + t] = *reinterpret_cast<const uint4*>(inp + (r0 + t) * stride + c);
    for (int i = 0; i < 4; i++) cu[i] = reinterpret_cast<const uint4*>(cw + size_t(c) * 4)[i];
    for (int j = 0; j < 3 + T; j++) *reinterpret_cast<uint4*>(hp + size_t(j) * C) = x[j];
    const bf* cb = reinterpret_cast<const bf*>(cu);
    for (int t = 0; t < T; t++) {
        const size_t j = wr * R + (at + t) % R;
        float y[8], s = 0.f;
        for (int i = 0; i < 8; i++) {
            float a = 0.f;
            for (int m = 0; m < 4; m++) a += f(cb[i * 4 + m]) * f(reinterpret_cast<const bf*>(&x[t + m])[i]);
            y[i] = rb(silu(a));
            s += y[i] * y[i];
        }
        if (head < 32) {
            for (int k = 8; k; k >>= 1) s += __shfl_xor_sync(~0u, s, k);
            s = rsqrtf(s + 1e-6f) * (head < 16 ? 0.08838834764831845f : 1.f);   // q carries the 1/sqrt(128) scale
            const float4 lo = make_float4(y[0] * s, y[1] * s, y[2] * s, y[3] * s);
            const float4 hi = make_float4(y[4] * s, y[5] * s, y[6] * s, y[7] * s);
            float4* o = reinterpret_cast<float4*>((head < 16 ? qn : kn) + (r0 + t) * 2048 + (c & 2047));
            o[0] = lo; o[1] = hi;
            if (head >= 16) {
                o = reinterpret_cast<float4*>(jk + j * 2048 + (c & 2047));
                o[0] = lo; o[1] = hi;
            }
        } else {
            store8(v + (r0 + t) * GV * GD + c - 4096, y);
        }
        if (e < GV) {                                                           // gates: [slot, R, 48, 2] = decay, beta
            float* g = gate + (j * GV + e) * 2;
            g[0] = expf(-expf(alog[e]) * log1pf(expf(f(ba[(r0 + t) * 96 + 48 + e]) + f(dtb[e]))));
            g[1] = sigm(f(ba[(r0 + t) * 96 + e]));
        }
    }
}

// ---- Batched decode, one token per row. Row b uses sequence slot[b]. The recurrent state is written back only every J
// steps: each step reads it, replays the pending journal entries in registers and adds its own token. Same arithmetic as
// writing every step, half the state traffic. cnt[slot] in 0..2J: entries sit at cnt % 2J in a double region, so the J
// pending ones are never overwritten in the step that commits them.
__device__ __forceinline__ void journal(int c, int J, int& first, int& n, int& at) {
    n = c % J ? c % J : (c ? J : 0);
    first = c % J ? c / J * J : (c ? c - J : 0);
    at = c % (2 * J);
}

__global__ void gdn_conv1(const bf* inp, int stride, const bf* ba, const bf* cw, const float* alog, const bf* dtb,
                          const int* slot, const int* cnt, int J, bf* hist, float* qn, float* jk, float* jg, bf* v) {
    constexpr int C = 10240;
    const int b = blockIdx.y, e = blockIdx.x * 256 + threadIdx.x, c = e * 8, head = e >> 4;
    const size_t sl = slot[b];
    int first, n, at;
    journal(cnt[sl], J, first, n, at);
    bf* hp = hist + sl * 3 * C + c;
    uint4 x[4], cu[4];
    for (int j = 0; j < 3; j++) x[j] = *reinterpret_cast<const uint4*>(hp + j * C);
    x[3] = *reinterpret_cast<const uint4*>(inp + size_t(b) * stride + c);
    for (int i = 0; i < 4; i++) cu[i] = reinterpret_cast<const uint4*>(cw + size_t(c) * 4)[i];
    for (int j = 0; j < 3; j++) *reinterpret_cast<uint4*>(hp + j * C) = x[j + 1];
    const bf* cb = reinterpret_cast<const bf*>(cu);
    float y[8], s = 0.f;
    for (int i = 0; i < 8; i++) {
        float a = 0.f;
        for (int j = 0; j < 4; j++) a += f(cb[i * 4 + j]) * f(reinterpret_cast<const bf*>(&x[j])[i]);
        y[i] = rb(silu(a));
        s += y[i] * y[i];
    }
    if (head < 32) {
        for (int k = 8; k; k >>= 1) s += __shfl_xor_sync(~0u, s, k);
        s = rsqrtf(s + 1e-6f) * (head < 16 ? 0.08838834764831845f : 1.f);
        float4* o = reinterpret_cast<float4*>((head < 16 ? qn + size_t(b) * 2048 : jk + (sl * 2 * J + at) * 2048) + (c & 2047));
        o[0] = make_float4(y[0] * s, y[1] * s, y[2] * s, y[3] * s);
        o[1] = make_float4(y[4] * s, y[5] * s, y[6] * s, y[7] * s);
    } else {
        store8(v + size_t(b) * GV * GD + c - 4096, y);
    }
    if (e < GV) {
        float* g = jg + ((sl * 2 * J + at) * GV + e) * 2;
        g[0] = expf(-expf(alog[e]) * log1pf(expf(f(ba[size_t(b) * 96 + 48 + e]) + f(dtb[e]))));
        g[1] = sigm(f(ba[size_t(b) * 96 + e]));
    }
}

// State rows for the two kernels below: a CTA of 256 threads owns 32 rows of one head; 8 threads share a row and each
// holds 16 of its 128 values. Few registers per state byte and only 3 shuffles per sum, so several CTAs fit on an SM.
struct Row16 {
    float s[16];
    __device__ __forceinline__ void load(const float* p) {
        for (int i = 0; i < 4; i++) {
            const float4 u = reinterpret_cast<const float4*>(p)[i];
            s[4 * i] = u.x; s[4 * i + 1] = u.y; s[4 * i + 2] = u.z; s[4 * i + 3] = u.w;
        }
    }
    __device__ __forceinline__ void store(float* p) const {
        for (int i = 0; i < 4; i++)
            reinterpret_cast<float4*>(p)[i] = make_float4(s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]);
    }
    // Vectors in shared memory are interleaved (see stage): k points at element (thread & 7) and steps by 8, so a warp's
    // reads hit 8 neighbouring banks. Contiguous 16-value pieces would put all 8 threads on 2 banks.
    __device__ __forceinline__ void update(float g, float d, const float* k) {
        for (int i = 0; i < 16; i++) s[i] = fmaf(d, k[8 * i], s[i] * g);
    }
    __device__ __forceinline__ float dot(const float* k) const {                // summed over the row's 8 threads
        float a[4];
        for (int j = 0; j < 4; j++) a[j] = s[j] * k[8 * j];
        for (int i = 4; i < 16; i++) a[i & 3] = fmaf(s[i], k[8 * i], a[i & 3]);
        float r = (a[0] + a[1]) + (a[2] + a[3]);
        for (int j = 4; j; j >>= 1) r += __shfl_xor_sync(~0u, r, j);
        return r;
    }
};

__device__ __forceinline__ void stage(float* sh, const float* src, int l) {     // 4 values per thread, interleaved
    const float4 u = reinterpret_cast<const float4*>(src)[l];
    const int hi = l >> 2, lo = (l & 3) * 4;
    sh[lo * 8 + hi] = u.x; sh[(lo + 1) * 8 + hi] = u.y; sh[(lo + 2) * 8 + hi] = u.z; sh[(lo + 3) * 8 + hi] = u.w;
}

__global__ void gdn_rule1(float* S, const int* slot, const int* cnt, int J, const float* qn, const float* jk,
                          const float* jg, const bf* v, float* jd, bf* out) {
    constexpr int MAXJ = 8;
    __shared__ float kp[MAXJ + 1][GD], q[GD];
    const int b = blockIdx.y, hd = blockIdx.x >> 2, tid = threadIdx.x, l = tid & 31, w = tid >> 5;
    const int row = (blockIdx.x & 3) * 32 + (tid >> 3), o16 = (tid & 7) * 16;
    const size_t sl = slot[b], kh = size_t(hd / 3) * GD, j0 = sl * 2 * J;
    int first, n, at;
    journal(cnt[sl], J, first, n, at);
    float* sp = S + ((sl * GV + hd) * GD + row) * GD + o16;
    Row16 s;
    s.load(sp);                                                                 // issued before everything else
    float g[MAXJ + 1], d[MAXJ];
    for (int t = 0; t < n; t++) {
        g[t] = jg[((j0 + first + t) * GV + hd) * 2];
        d[t] = jd[((j0 + first + t) * GV + hd) * GD + row];
    }
    g[n] = jg[((j0 + at) * GV + hd) * 2];
    const float beta = jg[((j0 + at) * GV + hd) * 2 + 1], val = f(v[(size_t(b) * GV + hd) * GD + row]);
    for (int t = w; t <= n; t += 8)                                             // warps share the key copies
        stage(kp[t], jk + (j0 + (t < n ? first + t : at)) * 2048 + kh, l);
    if (w == 7) stage(q, qn + size_t(b) * 2048 + kh, l);
    __syncthreads();
    for (int t = 0; t < n; t++) s.update(g[t], d[t], kp[t] + (tid & 7));
    if (n == J) s.store(sp);
    const float* k = kp[n] + (tid & 7);
    const float dn = beta * (val - g[n] * s.dot(k));
    s.update(g[n], dn, k);
    const float o = s.dot(q + (tid & 7));
    if ((tid & 7) == 0) {
        out[(size_t(b) * GV + hd) * GD + row] = __float2bfloat16(o);
        jd[((j0 + at) * GV + hd) * GD + row] = dn;
    }
}

// ---- Prefill: several prompts packed into M rows, every token committed. Row r is token row_rel[r] of this pass's chunk
// for slot row_slot[r]; chunk q covers rows start[q] .. start[q] + len[q] - 1. The caller updates hist afterwards.
// fresh[q] starts from a zero state without reading it.
__global__ void gdn_conv_pre(const bf* inp, int stride, const bf* ba, const bf* cw, const float* alog, const bf* dtb,
                             const int* row_rel, const int* row_slot, const bf* hist, int hist_rows, float* qn, float* kn,
                             float* gate, bf* v) {
    constexpr int C = 10240;
    const int t = blockIdx.y, rel = row_rel[t];
    const bf* hs = hist + size_t(row_slot[t]) * hist_rows * C;
    const int e = blockIdx.x * 256 + threadIdx.x, c = e * 8, head = e >> 4;
    uint4 x[4], cu[4];
    for (int j = 0; j < 4; j++) {
        const int p = rel - 3 + j;
        x[j] = *reinterpret_cast<const uint4*>(p < 0 ? hs + (p + 3) * C + c : inp + size_t(t - 3 + j) * stride + c);
        cu[j] = reinterpret_cast<const uint4*>(cw + size_t(c) * 4)[j];
    }
    const bf* cb = reinterpret_cast<const bf*>(cu);
    float y[8], s = 0.f;
    for (int i = 0; i < 8; i++) {
        float a = 0.f;
        for (int j = 0; j < 4; j++) a += f(cb[i * 4 + j]) * f(reinterpret_cast<const bf*>(&x[j])[i]);
        y[i] = rb(silu(a));
        s += y[i] * y[i];
    }
    if (head < 32) {
        for (int k = 8; k; k >>= 1) s += __shfl_xor_sync(~0u, s, k);
        s = rsqrtf(s + 1e-6f) * (head < 16 ? 0.08838834764831845f : 1.f);
        float4* o = reinterpret_cast<float4*>((head < 16 ? qn : kn) + size_t(t) * 2048 + (c & 2047));
        o[0] = make_float4(y[0] * s, y[1] * s, y[2] * s, y[3] * s);
        o[1] = make_float4(y[4] * s, y[5] * s, y[6] * s, y[7] * s);
    } else {
        store8(v + size_t(t) * GV * GD + c - 4096, y);
    }
    if (e < GV) {
        float* g = gate + (size_t(t) * GV + e) * 2;
        g[0] = expf(-expf(alog[e]) * log1pf(expf(f(ba[size_t(t) * 96 + 48 + e]) + f(dtb[e]))));
        g[1] = sigm(f(ba[size_t(t) * 96 + e]));
    }
}

// The recurrent state, rows of 128: fp32, or (scale given) 16-bit integers with one fp32 scale per row, which halves the
// traffic. Decay only shrinks the scale, so what is stored stays exact until a row outgrows its range; new values are rounded
// up or down at random with the right mean. Plain 16-bit floats fail here because a slow decay rounds away to nothing.
struct State {
    void* data;
    float* scale;
    // a warp holds R rows from `row` (the first n, if fewer exist), a thread 4 columns
    template <int R = 4>
    __device__ __forceinline__ void load(float4* s, size_t row, int n = R) const {
        const int l = threadIdx.x & 31;
        for (int i = 0; i < R; i++) {
            if (i >= n) continue;
            if (!scale) { s[i] = static_cast<const float4*>(data)[(row + i) * 32 + l]; continue; }
            const short4 u = static_cast<const short4*>(data)[(row + i) * 32 + l];
            const float c = scale[row + i];
            s[i] = make_float4(u.x * c, u.y * c, u.z * c, u.w * c);
        }
    }
    static __device__ __forceinline__ short q(float x, float inv) {
        uint32_t h = (__float_as_uint(x) ^ 0x5bd1e995u) * 0x9E3779B1u;
        h = (h ^ (h >> 15)) * 0x85EBCA6Bu;
        h ^= h >> 13;
        return short(fminf(fmaxf(floorf(x * inv + float(h >> 8) * 0x1p-24f), -32767.f), 32767.f));
    }
    // decay: what the rows at `from` were multiplied by since they were loaded (0: nothing to keep)
    template <int R = 4>
    __device__ __forceinline__ void store(const float4* s, size_t from, size_t row, float decay, int n = R) const {
        const int l = threadIdx.x & 31;
        for (int i = 0; i < R; i++) {
            if (i >= n) continue;
            if (!scale) { static_cast<float4*>(data)[(row + i) * 32 + l] = s[i]; continue; }
            float m = fmaxf(fmaxf(fabsf(s[i].x), fabsf(s[i].y)), fmaxf(fabsf(s[i].z), fabsf(s[i].w)));
            for (int k = 16; k; k >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, k));
            float c = decay > 0.f ? scale[from + i] * decay : 0.f;
            if (!(m <= 32000.f * c && m >= 4096.f * c)) c = m * (1.f / 16384.f);
            const float inv = c > 0.f ? 1.f / c : 0.f;
            static_cast<short4*>(data)[(row + i) * 32 + l] = make_short4(q(s[i].x, inv), q(s[i].y, inv), q(s[i].z, inv), q(s[i].w, inv));
            if (l == 0) scale[row + i] = c;
        }
    }
};

// The prefill recurrence in blocks of C tokens. With S the state at the block start, P_t the product of decays up to t and
// c_j the (decayed) innovations inside the block,
//     a_t = P_t (S k_t) + sum_{j<t} c_j (k_j . k_t),   o_t = P_t (S q_t) + sum_{j<=t} c_j (k_j . q_t),
// so S is touched once per block: S k and S q for all C tokens, a scalar solve per row, one update. The key products are
// shared by the 12 CTAs that use a key head and come from gdn_gram.
constexpr int BLK = 16;

// gram [blocks, 16 heads, N, N, 2]: (k_j . k_t, k_j . q_t) at [t][j]. Block i covers rows blk_row[i] .. + blk_len[i] - 1, or
// i * T .. i * T + T - 1 when blk_row is null.
template <int N>
__global__ void gdn_gram(const int* blk_row, const int* blk_len, int T, const float* qn, const float* kn, float* gram) {
    __shared__ float4 k[N][32], q[N][32];
    const int i = blockIdx.y, hd = blockIdx.x, l = threadIdx.x & 31, w = threadIdx.x >> 5, n = blk_row ? blk_len[i] : T;
    const size_t r = blk_row ? blk_row[i] : size_t(i) * T;
    for (int t = w; t < n; t += 8) {
        k[t][l ^ (t & 7)] = reinterpret_cast<const float4*>(kn + (r + t) * 2048 + hd * GD)[l];      // rows apart in the banks: 16 are read at once
        q[t][l] = reinterpret_cast<const float4*>(qn + (r + t) * 2048 + hd * GD)[l];
    }
    __syncthreads();
    float* g = gram + (size_t(i) * 16 + hd) * N * N * 2;
    for (int e = threadIdx.x; e < n * N; e += 256) {
        const int t = e / N, j = e % N;
        if (j > t) continue;
        float a = 0.f, b = 0.f;
        for (int m = 0; m < 32; m++) {
            const float4 u = k[j][m ^ (j & 7)], x = k[t][m ^ (t & 7)], y = q[t][m];
            a += u.x * x.x + u.y * x.y + u.z * x.z + u.w * x.w;
            b += u.x * y.x + u.y * y.y + u.z * y.z + u.w * y.w;
        }
        reinterpret_cast<float2*>(g)[e] = make_float2(a, b);
    }
}

// p[t] (t < N) partial sums in each of 32 threads -> the full sum for token lane / (32 / N). About one shuffle per sum.
template <int N>
__device__ __forceinline__ float sum_tokens(float* p) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int h = N / 2; h; h >>= 1) {
        const int bit = h * (32 / N);
        const bool up = lane & bit;
#pragma unroll
        for (int i = 0; i < h; i++) {
            const float mine = up ? p[i + h] : p[i], other = up ? p[i] : p[i + h];
            p[i] = mine + __shfl_xor_sync(~0u, other, bit);
        }
    }
#pragma unroll
    for (int bit = 16 / N; bit; bit >>= 1) p[0] += __shfl_xor_sync(~0u, p[0], bit);
    return p[0];
}

// The solve inside a block does not involve S: with Y_t = v_t - P_t (S k_t), both the innovations and the outputs are linear in Y,
//     c = C Y (decayed to the block's end),   o_t = P_t (S q_t) + (O Y)_t,
// with 16 x 16 lower-triangular C and O per value head. They are found here for all blocks at once, one column per thread.
// solve [blocks, 48 heads, 33, 16]: C, O, then P.
__global__ void gdn_solve(const int* blk_row, const int* blk_len, const float* gram, const float* gate, float* solve) {
    const int i = blockIdx.y, hd = blockIdx.x * 2 + (threadIdx.x >> 4), col = threadIdx.x & 15, n = blk_len[i];
    const size_t r = blk_row[i];
    const float2* gm = reinterpret_cast<const float2*>(gram) + (size_t(i) * 16 + hd / 3) * BLK * BLK;
    const float2* gs = reinterpret_cast<const float2*>(gate);
    float* to = solve + (size_t(i) * GV + hd) * 33 * 16;
    float c[BLK], P = 1.f;
#pragma unroll
    for (int t = 0; t < BLK; t++) {
        c[t] = 0.f;
        float o = 0.f;
        if (t < n) {
            const float2 z = gs[(r + t) * GV + hd];
            float a = 0.f;
            P *= z.x;
#pragma unroll
            for (int j = 0; j < t; j++) {
                const float2 m = gm[t * BLK + j];
                c[j] *= z.x;
                a = fmaf(c[j], m.x, a);
                o = fmaf(c[j], m.y, o);
            }
            c[t] = z.y * ((t == col ? 1.f : 0.f) - a);
            o = fmaf(c[t], gm[t * BLK + t].y, o);
        }
        to[(16 + t) * 16 + col] = o;
        if (t == col) to[32 * 16 + col] = P;
    }
#pragma unroll
    for (int t = 0; t < BLK; t++) to[t * 16 + col] = c[t];
}

// What is left to do in order is matrix products, on the tensor cores as TF32: inputs keep 11 bits of mantissa (v and the output
// have 8), S accumulates in fp32. A warp holds 16 rows x 128 columns as 16 MMA accumulators [row g, g + 8][column 2t, 2t + 1], with
// g = lane / 4, t = lane % 4. Three warps hold a CTA's 48 rows, so 128 CTAs per prompt (one per SM); the other five load the next
// block while this one is computed.
__device__ __forceinline__ float tf32(float x) { return __uint_as_float((__float_as_uint(x) + 0x1000u) & 0xffffe000u); }
__device__ __forceinline__ void mma_tf32(float4& c, float a0, float a1, float a2, float a3, float b0, float b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
                 : "r"(__float_as_uint(a0)), "r"(__float_as_uint(a1)), "r"(__float_as_uint(a2)), "r"(__float_as_uint(a3)),
                   "r"(__float_as_uint(b0)), "r"(__float_as_uint(b1)));
}
// Prompt b runs over blocks blk0[b] .. blk0[b + 1] - 1 (rows blk_row, blk_len of them). After a block with snap[block] >= 0 the state is also
// stored to that slot: the state at the end of a prompt prefix, kept for later prompts.
__global__ void gdn_rule_pre(State S, const int* start, const int* len, const int* blk0, const int* blk_row, const int* blk_len, const int* snap,
                             const int* slot, const int* fresh, const float* qn, const float* kn, const float* solve, const bf* v, bf* out) {
    constexpr int ROWS = 48, HOLD = 3, VAL = 2 * BLK, MAT = VAL + 3, DEC = MAT + 8, LOADS = DEC + 1, TURNS = (LOADS + 7 - HOLD) / (8 - HOLD);
    // k and q as MMA fragments, so that a load touches every bank once (rows 512 bytes apart put 8 threads on one): [dims 8i ..][slot], the slot of
    // (token t, dims 8i + 2j, + 1) being (t % 8 * 4 + j) ^ i % 8, its words [t / 8 + 2 * (dim % 2)].
    __shared__ __align__(16) float4 ks2[2][16][32], qs2[2][16][32];
    __shared__ float Y[BLK][ROWS + 8];                                          // padded: rows of 48 would share banks too
    __shared__ __align__(16) float mat2[2][2][2][BLK][BLK], dec2[2][2][BLK];    // [buffer][head][C, O], [buffer][head]
    __shared__ __align__(16) bf val2[2][BLK][ROWS];
    const int b = blockIdx.y, T = len[b], key = blockIdx.x / 8, row0 = key * 3 * GD + blockIdx.x % 8 * ROWS, head0 = row0 / GD;
    const int l = threadIdx.x & 31, w = threadIdx.x >> 5, g = l >> 2, t2 = (l & 3) * 2, k4 = l & 3;
    const size_t kh = size_t(key) * GD, r0 = start[b], home = size_t(slot[b]) * GV * GD + row0 + w * 16;
    const bool holds = w < HOLD;
    const int hd = (row0 + w * 16) / GD - head0;                                // a warp's 16 rows belong to one head
    float4 s[16] = {}, x[TURNS];
    if (holds && !fresh[b]) {
        const size_t at[2] = {(home + g) * GD + t2, (home + g + 8) * GD + t2};
        const float c0 = S.scale ? S.scale[home + g] : 1.f, c1 = S.scale ? S.scale[home + g + 8] : 1.f;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            if (S.scale) {
                const short2 u = *reinterpret_cast<const short2*>(static_cast<const short*>(S.data) + at[0] + i * 8);
                const short2 y = *reinterpret_cast<const short2*>(static_cast<const short*>(S.data) + at[1] + i * 8);
                s[i] = make_float4(u.x * c0, u.y * c0, y.x * c1, y.y * c1);
            } else {
                const float2 u = *reinterpret_cast<const float2*>(static_cast<const float*>(S.data) + at[0] + i * 8);
                const float2 y = *reinterpret_cast<const float2*>(static_cast<const float*>(S.data) + at[1] + i * 8);
                s[i] = make_float4(u.x, u.y, y.x, y.y);
            }
        }
    }
    // Items of 32 lanes x 16 bytes: k rows, q rows, values, C and O of two heads, their P. `issue` starts all of a warp's loads, `land`
    // stores them: a load-store loop would wait for memory once per turn.
    const int b0 = blk0[b], b1 = blk0[b + 1];
    const auto issue = [&](int bi, int me, int warps) {
        const int t0 = blk_row[bi] - int(r0), n = blk_len[bi];
        const size_t r = r0 + t0, at = (size_t(bi) * GV + head0) * 33 * 16;
#pragma unroll
        for (int j = 0; j < TURNS; j++) {
            const int i = me + j * warps, t = i % BLK, e = (i - VAL) * 32 + l, f = (i - MAT) * 32 + l;
            const float4* p = nullptr;
            x[j] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (i < VAL) {
                if (t < n) p = reinterpret_cast<const float4*>((i < BLK ? kn : qn) + (r + t) * 2048 + kh) + l;
            } else if (i < MAT) {
                if (e / 6 < n) p = reinterpret_cast<const float4*>(v + (r + e / 6) * GV * GD + row0 + e % 6 * 8);
            } else if (i < DEC) {
                if (head0 + f / 128 < GV) p = reinterpret_cast<const float4*>(solve + at + f / 128 * 33 * 16) + f % 128;
            } else if (i == DEC && l < 8 && head0 + l / 4 < GV) {
                p = reinterpret_cast<const float4*>(solve + at + (l / 4 * 33 + 32) * 16) + l % 4;
            }
            if (p) x[j] = *p;
        }
    };
    const auto land = [&](int u, int me, int warps) {
#pragma unroll
        for (int j = 0; j < TURNS; j++) {
            const int i = me + j * warps, t = i % BLK, e = (i - VAL) * 32 + l, f = (i - MAT) * 32 + l;
            const float4 y = make_float4(tf32(x[j].x), tf32(x[j].y), tf32(x[j].z), tf32(x[j].w));
            if (i < VAL) {
                float4* to = (i < BLK ? ks2 : qs2)[u][l / 2];
                const int at = t % 8 * 4 + l % 2 * 2, flip = l / 2 & 7;
                float *a = reinterpret_cast<float*>(&to[at ^ flip]) + t / 8, *c = reinterpret_cast<float*>(&to[(at + 1) ^ flip]) + t / 8;
                a[0] = y.x; a[2] = y.y; c[0] = y.z; c[2] = y.w;
            }
            else if (i < MAT) *reinterpret_cast<float4*>(val2[u][e / 6] + e % 6 * 8) = x[j];
            else if (i < DEC) reinterpret_cast<float4*>(mat2[u])[f] = y;
            else if (i == DEC && l < 8) reinterpret_cast<float4*>(dec2[u])[l] = x[j];
        }
    };
    // rows g and g + 8 of each of the warp's 16, written as State::store does. `same`: go on from the stored 16-bit values, so that a later
    // prompt starting from this snapshot continues exactly as this one does.
    const auto put = [&](size_t base, bool same) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const size_t row = base + g + h * 8;
            float inv = 0.f, kept = 0.f;
            if (S.scale) {
                float m = 0.f;
#pragma unroll
                for (int i = 0; i < 16; i++) m = fmaxf(m, fmaxf(fabsf(h ? s[i].z : s[i].x), fabsf(h ? s[i].w : s[i].y)));
                m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
                m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
                const float c = m * (1.f / 16384.f);
                inv = c > 0.f ? 1.f / c : 0.f;
                kept = c;
                if (t2 == 0) S.scale[row] = c;
            }
#pragma unroll
            for (int i = 0; i < 16; i++) {
                const float y0 = h ? s[i].z : s[i].x, y1 = h ? s[i].w : s[i].y;
                const size_t at = row * GD + i * 8 + t2;
                if (!S.scale) {
                    *reinterpret_cast<float2*>(static_cast<float*>(S.data) + at) = make_float2(y0, y1);
                    continue;
                }
                const short2 z = make_short2(State::q(y0, inv), State::q(y1, inv));
                *reinterpret_cast<short2*>(static_cast<short*>(S.data) + at) = z;
                if (same) {
                    if (h) { s[i].z = z.x * kept; s[i].w = z.y * kept; } else { s[i].x = z.x * kept; s[i].y = z.y * kept; }
                }
            }
        }
    };
    if (b0 < b1) {
        issue(b0, w, 8);
        land(0, w, 8);
    }
    __syncthreads();
    for (int bi = b0; bi < b1; bi++) {
        const int t0 = blk_row[bi] - int(r0), n = blk_len[bi], u = (bi - b0) & 1;
        const bool more = bi + 1 < b1;
        float4 o[2];                                                            // [token g, g + 8][row], rows 0-7 and 8-15 of the warp
        if (holds) {
            const float p0 = dec2[u][hd][g], p1 = dec2[u][hd][g + 8];
#pragma unroll
            for (int side = 0; side < 2; side++) {                              // K S^T, then Q S^T
                const auto& y = side ? qs2[u] : ks2[u];
                float4 c[2] = {};
#pragma unroll
                for (int i = 0; i < 16; i++) {
                    const float4 a = y[i][l ^ (i & 7)];
                    mma_tf32(c[0], a.x, a.y, a.z, a.w, tf32(s[i].x), tf32(s[i].y));
                    mma_tf32(c[1], a.x, a.y, a.z, a.w, tf32(s[i].z), tf32(s[i].w));
                }
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int e = w * 16 + h * 8 + t2;
                    if (side) {
                        o[h] = make_float4(c[h].x * p0, c[h].y * p0, c[h].z * p1, c[h].w * p1);
                    } else {
                        const auto& val = val2[u];
                        Y[g][e] = tf32(f(val[g][e]) - c[h].x * p0); Y[g][e + 1] = tf32(f(val[g][e + 1]) - c[h].y * p0);
                        Y[g + 8][e] = tf32(f(val[g + 8][e]) - c[h].z * p1); Y[g + 8][e + 1] = tf32(f(val[g + 8][e + 1]) - c[h].w * p1);
                    }
                }
            }
        } else if (more) {
            issue(bi + 1, w - HOLD, 8 - HOLD);
        }
        __syncthreads();
        if (holds) {
            float4 c[2] = {};
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int j = 0; j < BLK; j += 8) {
                    const float b0 = Y[j + k4][w * 16 + h * 8 + g], b1 = Y[j + k4 + 4][w * 16 + h * 8 + g];
                    const auto &C = mat2[u][hd][0], &O = mat2[u][hd][1];
                    mma_tf32(c[h], C[g][j + k4], C[g + 8][j + k4], C[g][j + k4 + 4], C[g + 8][j + k4 + 4], b0, b1);
                    mma_tf32(o[h], O[g][j + k4], O[g + 8][j + k4], O[g][j + k4 + 4], O[g + 8][j + k4 + 4], b0, b1);
                }
            __syncwarp();                                                       // the warp has read its Y: the innovations replace it
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int e = w * 16 + h * 8 + t2;
                Y[g][e] = tf32(c[h].x); Y[g][e + 1] = tf32(c[h].y); Y[g + 8][e] = tf32(c[h].z); Y[g + 8][e + 1] = tf32(c[h].w);
                bf* to = out + (r0 + t0 + g) * GV * GD + row0 + e;
                if (g < n) { to[0] = __float2bfloat16(o[h].x); to[1] = __float2bfloat16(o[h].y); }
                to += 8 * GV * GD;
                if (g + 8 < n) { to[0] = __float2bfloat16(o[h].z); to[1] = __float2bfloat16(o[h].w); }
            }
            __syncwarp();
        } else if (more) {
            land(u ^ 1, w - HOLD, 8 - HOLD);
        }
        if (holds) {                                                            // S = P S + c K
            const float P = dec2[u][hd][n - 1];
#pragma unroll
            for (int i = 0; i < 16; i++) { s[i].x *= P; s[i].y *= P; s[i].z *= P; s[i].w *= P; }
            const int e = w * 16 + g;
            float a[2][4];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                a[h][0] = Y[h * 8 + k4][e]; a[h][1] = Y[h * 8 + k4][e + 8]; a[h][2] = Y[h * 8 + k4 + 4][e]; a[h][3] = Y[h * 8 + k4 + 4][e + 8];
            }
#pragma unroll
            for (int i = 0; i < 16; i++) {                                      // dim 8i + g of tokens k4, k4 + 8 and k4 + 4, k4 + 12
                const int at = k4 * 4 + g / 2, flip = i & 7;
                const float2 x = reinterpret_cast<const float2*>(&ks2[u][i][at ^ flip])[g & 1], y = reinterpret_cast<const float2*>(&ks2[u][i][(at + 16) ^ flip])[g & 1];
                mma_tf32(s[i], a[0][0], a[0][1], a[0][2], a[0][3], x.x, y.x);
                mma_tf32(s[i], a[1][0], a[1][1], a[1][2], a[1][3], x.y, y.y);
            }
            __syncwarp();                                                       // Y is written again in the next turn
            if (snap && snap[bi] >= 0) put(size_t(snap[bi]) * GV * GD + row0 + w * 16, true);
        }
        __syncthreads();                                                        // the next block has landed
    }
    if (holds) put(home, false);
}

// The verify recurrence for T <= N tokens per sequence (see the note above gdn_conv), blocked like gdn_rule_pre: replay the
// pending tokens as one update, then S k and S q for this step's tokens and a scalar solve per row. The new tokens never
// touch S, only the journal. kn/qn are this step's scratch rows; jk/jg/jd the ring journal.
//
// Most of a block's life is waiting for memory, so what matters is how many fit on an SM at once: registers are capped to
// fit 4 (8-token version), which is why little is kept per thread across the waits.
template <int N>
__global__ void __launch_bounds__(256, N == 8 ? 4 : 2) gdn_rule(State S, const int* slot, const int* base, const int* pend, Layout rows, Route via, int R, int lim, const float* qn,
                         const float* kn, const float* gram, const float* jk, const bf* v, const float* jg, float* jd, bf* out) {
    constexpr int MAXP = 16;                                                    // bounds pend (Ring), also after a longer step than N
    __shared__ float4 ks[N][32], qs[N][32], kp[MAXP][32];
    __shared__ float2 gm[N][N];
    __shared__ float A[N][32], B[N][32], dp[MAXP][32], gp[MAXP], gs[N][2], val[N][32];
    const int b = blockIdx.y, hd = blockIdx.x >> 2, part = (blockIdx.x & 3) * 32;
    const int l = threadIdx.x & 31, w = threadIdx.x >> 5;                        // a warp owns 4 rows, a thread 4 columns
    const size_t sl = slot[b], r0 = rows.first(b), kh = size_t(hd / 3) * GD;
    const int T = rows.count(b), n = pend[sl], at = base[sl];
    const size_t rd = via.at(via.rd, b, sl), wr = via.at(via.wr, b, sl);
    const auto ring = [&](size_t s, int t) { return s * R + (at + t) % R; };
    const auto state = [&](size_t s) { return (s * GV + hd) * GD + part + w * 4; };
    const size_t from = state(via.at(via.s_rd, b, sl));
    float4 s[4];
    S.load(s, from);
    {                                                                           // issue every load, then store: one wait instead of many
        float4 x[MAXP / 8], y[N / 8], z[N / 8];
        float dx[MAXP / 8], gx[MAXP / 8], vx[N / 8], bx[N / 8];
        float2 m = {};
#pragma unroll
        for (int i = 0; i < MAXP / 8; i++) {
            const int t = w + i * 8;
            x[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            dx[i] = gx[i] = 0.f;
            if (t >= n) continue;
            const size_t j = ring(rd, t);
            x[i] = reinterpret_cast<const float4*>(jk + j * 2048 + kh)[l];
            dx[i] = jd[(j * GV + hd) * GD + part + l];
            if (l == 0) gx[i] = jg[(j * GV + hd) * 2];
        }
#pragma unroll
        for (int i = 0; i < N / 8; i++) {
            const int t = w + i * 8;
            y[i] = z[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            vx[i] = bx[i] = 0.f;
            if (t >= T) continue;
            y[i] = reinterpret_cast<const float4*>(kn + (r0 + t) * 2048 + kh)[l];
            z[i] = reinterpret_cast<const float4*>(qn + (r0 + t) * 2048 + kh)[l];
            vx[i] = f(v[((r0 + t) * GV + hd) * GD + part + l]);
            if (l < 2) bx[i] = jg[(ring(wr, n + t) * GV + hd) * 2 + l];
        }
        if (threadIdx.x < N * N) m = reinterpret_cast<const float2*>(gram)[(size_t(b) * 16 + hd / 3) * N * N + threadIdx.x];
#pragma unroll
        for (int i = 0; i < MAXP / 8; i++) {
            const int t = w + i * 8;
            if (t >= n) continue;
            kp[t][l] = x[i];
            dp[t][l] = dx[i];
            if (l == 0) gp[t] = gx[i];
        }
#pragma unroll
        for (int i = 0; i < N / 8; i++) {
            const int t = w + i * 8;
            ks[t][l] = y[i];
            qs[t][l] = z[i];
            val[t][l] = vx[i];
            if (l < 2) gs[t][l] = bx[i];
        }
        if (threadIdx.x < N * N) gm[0][threadIdx.x] = m;
    }
    __syncthreads();
    float P = 1.f;                                                              // s = P s + sum_t (d_t, decayed) k_t
    for (int t = n - 1; t >= 0; t--) {
        const float4 k = kp[t][l];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float d = dp[t][w * 4 + i] * P;
            if (t == n - 1) {                                                   // s still needs the full decay: apply it now
                float all = 1.f;
                for (int u = 0; u < n; u++) all *= gp[u];
                s[i].x *= all; s[i].y *= all; s[i].z *= all; s[i].w *= all;
            }
            s[i].x = fmaf(d, k.x, s[i].x); s[i].y = fmaf(d, k.y, s[i].y);
            s[i].z = fmaf(d, k.z, s[i].z); s[i].w = fmaf(d, k.w, s[i].w);
        }
        P *= gp[t];
    }
    if (n >= lim && (!via.s_wr || via.s_wr[b] >= 0)) S.store(s, from, state(via.at(via.s_wr, b, sl)), P);
    for (int e = 0; e < 8; e++) {                                               // S k, then S q, one of my rows at a time
        const int i = e & 3;
        const auto& keys = e < 4 ? ks : qs;
        float p[N];
#pragma unroll
        for (int t = 0; t < N; t++) {
            const float4 k = keys[t][l];
            p[t] = s[i].x * k.x + s[i].y * k.y + s[i].z * k.z + s[i].w * k.w;
        }
        const float a = sum_tokens<N>(p);
        if (l % (32 / N) == 0) (e < 4 ? A : B)[l / (32 / N)][w * 4 + i] = a;
    }
    __syncthreads();
    if (w) return;
    float c[N], D = 1.f;                                                        // one thread per row solves the block
#pragma unroll
    for (int t = 0; t < N; t++) {
        c[t] = 0.f;
        if (t < T) {
            const float g = gs[t][0];
            D *= g;
            float a = D * A[t][l], o = D * B[t][l];
#pragma unroll
            for (int j = 0; j < t; j++) {
                const float2 m = gm[t][j];
                c[j] *= g;
                a = fmaf(c[j], m.x, a);
                o = fmaf(c[j], m.y, o);
            }
            c[t] = gs[t][1] * (val[t][l] - a);
            out[((r0 + t) * GV + hd) * GD + part + l] = __float2bfloat16(fmaf(c[t], gm[t][t].y, o));
            jd[(ring(wr, n + t) * GV + hd) * GD + part + l] = c[t];
        }
    }
}

// Output gate + FP8 for attention results computed elsewhere: o [M, 24, 256] BF16.
__global__ void attn_gate(const bf* o, const bf* inp, float inv, uint8_t* out) {
    const int m = blockIdx.y, e = blockIdx.x * 256 + threadIdx.x, hd = e >> 5, d = (e & 31) * 8;
    float v[8], g[8];
    load8(v, o + (size_t(m) * 24 + hd) * 256 + d);
    load8(g, inp + size_t(m) * 14336 + hd * 512 + 256 + d);
    uint2 u;
    uint8_t* p = reinterpret_cast<uint8_t*>(&u);
    for (int i = 0; i < 8; i++) p[i] = q8(rb(v[i] * rb(sigm(g[i]))), inv);
    *reinterpret_cast<uint2*>(out + (size_t(m) * 24 + hd) * 256 + d) = u;
}

// Target attention for many rows: one CTA per (row, K/V head) serves its 6 query heads from one pass over the context.
__global__ void attn_group(const bf* qi, const bf* inp, const bf* K, const bf* V, const int* row_pos, const int* row_slot,
                           Where where, float inv, uint8_t* out) {
    constexpr int HD = 256, Q = 6, LANES = 8, NQ = 24, NKV = 4;
    __shared__ float q[Q][HD], wt[Q][256], acc_s[LANES][HD], sh[Q][8];
    const int kv = blockIdx.x, m = blockIdx.y, t = threadIdx.x, d = t & 31, lane = t >> 5, n = row_pos[m] + 1;
    const auto at = [&](int p) { return where.at<Target>(row_slot[m], kv, p); };
    if (lane < Q) load8(q[lane] + d * 8, qi + (size_t(m) * NQ + kv * Q + lane) * HD + d * 8);
    __syncthreads();
    float acc[Q][8] = {}, top[Q], tot[Q] = {};
    for (int h = 0; h < Q; h++) top[h] = -1e30f;
    for (int c = 0; c < n; c += 256) {
        const bool live = c + t < n;
        float s[Q];
        for (int h = 0; h < Q; h++) s[h] = live ? 0.f : -1e30f;
        if (live) {
            const bf* kp = K + at(c + t);
            for (int j = 0; j < 32; j++) {
                float k[8];
                load8(k, kp + j * 8);
                for (int h = 0; h < Q; h++)
                    for (int i = 0; i < 8; i++) s[h] += q[h][j * 8 + i] * k[i];
            }
            for (int h = 0; h < Q; h++) s[h] *= 1.f / 16.f;
        }
        for (int h = 0; h < Q; h++) {
            float mx = s[h];
            for (int k = 16; k; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, k));
            if (d == 0) sh[h][lane] = mx;
        }
        __syncthreads();
        for (int h = 0; h < Q; h++) {
            float mx = top[h];
            for (int i = 0; i < 8; i++) mx = fmaxf(mx, sh[h][i]);
            const float keep = expf(top[h] - mx);
            top[h] = mx;
            s[h] = live ? expf(s[h] - mx) : 0.f;
            wt[h][t] = s[h];
            tot[h] *= keep;
            for (int i = 0; i < 8; i++) acc[h][i] *= keep;
        }
        __syncthreads();
        for (int h = 0; h < Q; h++) {
            float w = s[h];
            for (int k = 16; k; k >>= 1) w += __shfl_xor_sync(~0u, w, k);
            if (d == 0) sh[h][lane] = w;
        }
        __syncthreads();
        for (int h = 0; h < Q; h++)
            for (int i = 0; i < 8; i++) tot[h] += sh[h][i];
        for (int j = lane; j < 256 && c + j < n; j += LANES) {
            float v[8];
            load8(v, V + at(c + j) + d * 8);
            for (int h = 0; h < Q; h++)
                for (int i = 0; i < 8; i++) acc[h][i] += wt[h][j] * v[i];
        }
        __syncthreads();
    }
    for (int h = 0; h < Q; h++) {
        for (int i = 0; i < 8; i++) acc_s[lane][d * 8 + i] = acc[h][i];
        __syncthreads();
        if (lane == 0) {
            const int hd = kv * Q + h;
            float g[8];
            load8(g, inp + size_t(m) * 14336 + hd * 512 + HD + d * 8);
            uint2 u;
            uint8_t* p = reinterpret_cast<uint8_t*>(&u);
            for (int i = 0; i < 8; i++) {
                float o = 0.f;
                for (int k = 0; k < LANES; k++) o += acc_s[k][d * 8 + i];
                p[i] = q8(rb(rb(o / tot[h]) * rb(sigm(g[i]))), inv);
            }
            *reinterpret_cast<uint2*>(out + (size_t(m) * NQ + hd) * HD + d * 8) = u;
        }
        __syncthreads();
    }
}

// ---- Tensor-core attention for T query rows per sequence that share one context. A CTA serves one (sequence, K/V head,
// split): all T x (query heads per K/V head) queries against its slice of the context, 64 positions at a time with an
// online softmax. Slices are merged by attn_merge, which also applies the output gate and FP8. Lengths come from the GPU.
__device__ __forceinline__ void mma16(float* c, const uint32_t* a, const uint32_t* b) {       // c[16, 8] += a[16, 16] b[16, 8]
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <class G, int NT>
struct TcShared {                                                               // dynamic: above ptxas' 48 KB static limit
    // Whole MMA fragments, 16 bytes per thread, so that a warp's load touches every bank once (rows 256 or 512 bytes apart put 8 threads on
    // one bank). g = lane / 4, j = lane % 4, e = 8 dims' number; lanes are permuted by e so that stores spread out too.
    //   q: [16 rows][dims 16d ..][lane ^ d % 8]: rows g, g + 8 at dims 16d + 2j, then at 16d + 8 + 2j
    //   k: [8 positions][dims 32f ..][lane ^ f % 8]: position g at dims 32f + 8i + 2j, i = 0 .. 3
    //   v: [e][32 positions][lane ^ e % 8]: dim 8e + g of positions 2j + 8i and 2j + 8i + 1, i = 0, 2, 1, 3
    //   P: [16 rows][16 positions][lane]: rows g, g + 8 at positions 2j, then at 8 + 2j
    static constexpr bool REUSE = NT > 3;                                       // SM120 allows 99 KB: load V over K
    uint4 q[NT][G::HD / 16][32], k[8][G::HD / 32][32], v[REUSE ? 1 : G::HD / 8][2][32], P[NT][4][32];
    float red[8][NT * 16];
};
extern __shared__ __align__(16) char dyn_shared[];

// Partial results: acc [seq, kv, split, NT * 16 queries, HD] and top/sum [seq, kv, split, NT * 16, 2]. NT = query tiles of 16.
template <class G, int NT>
__global__ void attn_tc(const bf* qi, const bf* K, const bf* V, const int* row_pos, const int* row_end, const int* row_slot,
                        Layout rows, const int* ctx, Where where, int window, int splits, float* acc_out, float* ts_out) {
    constexpr int HD = G::HD, NQ = G::NQ, NKV = G::NKV, QPG = NQ / NKV, DT = HD / 64, C = 64;
    auto& sh = *reinterpret_cast<TcShared<G, NT>*>(dyn_shared);
    auto& q = sh.q;
    auto& P = sh.P;
    auto& k = sh.k;
    constexpr bool REUSE = TcShared<G, NT>::REUSE;
    auto& v = *reinterpret_cast<uint4(*)[HD / 8][2][32]>(REUSE ? (void*)sh.k : (void*)sh.v);
    auto& red = sh.red;
    const int kv = blockIdx.x, b = blockIdx.y, sp = blockIdx.z, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t2 = (lane & 3) * 2, r0 = rows.first(b), T = rows.count(b), nq = T * QPG;
    const int first = max(0, row_pos[r0] - window + 1), last = row_end ? row_end[r0] : row_pos[r0] + T;
    const int per = ((last - first + splits * C - 1) / (splits * C)) * C;       // positions per split, whole chunks
    const int lo = first + sp * per, hi = min(last, lo + per);
    const int own = ctx ? row_pos[r0] : 0;                                      // positions from here on are this path's own
    const int slot = row_slot[r0], past = ctx ? ctx[b] : slot;
    int pg[2];                                                                  // pages of the first and last position of a chunk
    const auto pages = [&](int c, int* to) {                                    // looked up a chunk ahead, so nothing waits for them
        to[0] = c < hi ? where.page(past, c) : 0;
        to[1] = c < hi ? where.page(past, min(c + C, hi) - 1) : 0;
    };
    const int mine = ctx ? where.page(slot, own) : 0;                           // a path's own rows all sit in one page of its own
    const auto at = [&](int c, int p) {
        const bool before = !ctx || p < own;
        return where.template in<G>(before ? pg[p / PAGE != c / PAGE] : mine, before ? past : slot, kv, p);
    };
    pages(lo, pg);
    {                                                                           // issue every load, then store: one wait instead of many
        constexpr int TURNS = NT * 16 * HD / 8 / 256;
        uint4 u[TURNS];
#pragma unroll
        for (int i = 0; i < TURNS; i++) {
            const int e = tid + i * 256, qn = e / (HD / 8), d = e % (HD / 8);
            u[i] = make_uint4(0u, 0u, 0u, 0u);
            if (qn < nq) u[i] = reinterpret_cast<const uint4*>(qi + (size_t(r0 + qn / QPG) * NQ + kv * QPG + qn % QPG) * HD)[d];
        }
#pragma unroll
        for (int i = 0; i < TURNS; i++) {
            const int e = tid + i * 256, qn = e / (HD / 8), d = e % (HD / 8);
            uint4* to = q[qn / 16][d / 2];
            const int l = qn % 8 * 4, flip = d / 2 & 7, word = d % 2 * 2 + qn % 16 / 8;
            reinterpret_cast<uint32_t*>(&to[l ^ flip])[word] = u[i].x;
            reinterpret_cast<uint32_t*>(&to[(l + 1) ^ flip])[word] = u[i].y;
            reinterpret_cast<uint32_t*>(&to[(l + 2) ^ flip])[word] = u[i].z;
            reinterpret_cast<uint32_t*>(&to[(l + 3) ^ flip])[word] = u[i].w;
        }
    }
    constexpr int TURNS = C * HD / 8 / 256;
    const auto load = [&](const bf* from, int c, int p, int d) {
        return c + p < hi ? reinterpret_cast<const uint4*>(from + at(c, c + p))[d] : make_uint4(0u, 0u, 0u, 0u);
    };
    const auto fetch_k = [&](int c, uint4* x) {
#pragma unroll
        for (int i = 0; i < TURNS; i++) x[i] = load(K, c, (tid + i * 256) / (HD / 8), (tid + i * 256) % (HD / 8));
    };
    const auto fetch_v = [&](int c, uint4* x) {                                 // x[2i], x[2i + 1]: the same dims of positions 2p and 2p + 1
#pragma unroll
        for (int i = 0; i < TURNS; i++) {
            const int u = tid + i / 2 * 256;
            x[i] = load(V, c, u / (HD / 8) * 2 + i % 2, u % (HD / 8));
        }
    };
    const auto store_k = [&](const uint4* x) {
#pragma unroll
        for (int i = 0; i < TURNS; i++) {
            const int p = (tid + i * 256) / (HD / 8), e = (tid + i * 256) % (HD / 8), f = e / 4, l = p % 8 * 4;
            uint4* to = k[p / 8][f];
            reinterpret_cast<uint32_t*>(&to[l ^ (f & 7)])[e % 4] = x[i].x;
            reinterpret_cast<uint32_t*>(&to[(l + 1) ^ (f & 7)])[e % 4] = x[i].y;
            reinterpret_cast<uint32_t*>(&to[(l + 2) ^ (f & 7)])[e % 4] = x[i].z;
            reinterpret_cast<uint32_t*>(&to[(l + 3) ^ (f & 7)])[e % 4] = x[i].w;
        }
    };
    const auto zip = [](const uint4* x, uint32_t* z) {                          // two positions' 8 dims, interleaved
        z[0] = __byte_perm(x[0].x, x[1].x, 0x5410); z[1] = __byte_perm(x[0].x, x[1].x, 0x7632);
        z[2] = __byte_perm(x[0].y, x[1].y, 0x5410); z[3] = __byte_perm(x[0].y, x[1].y, 0x7632);
        z[4] = __byte_perm(x[0].z, x[1].z, 0x5410); z[5] = __byte_perm(x[0].z, x[1].z, 0x7632);
        z[6] = __byte_perm(x[0].w, x[1].w, 0x5410); z[7] = __byte_perm(x[0].w, x[1].w, 0x7632);
    };
    const auto store_v = [&](const uint4* x) {
        constexpr int STEP = HD == 256 ? 2 : 1;                                 // at 256 dims a thread's units come in pairs 16 positions apart: words 2c, 2c + 1
#pragma unroll
        for (int i = 0; i < TURNS / 2; i += STEP) {
            const int u = tid + i * 256, p = u / (HD / 8), e = u % (HD / 8), c = p % 16 / 4, word = (c & 1) * 2 + c / 2;
            uint32_t a[8], b[8];
            zip(x + 2 * i, a);
            if (STEP == 2) zip(x + 2 * i + 2, b);
#pragma unroll
            for (int d = 0; d < 8; d++) {
                uint32_t* to = reinterpret_cast<uint32_t*>(&v[e][p / 16][(d * 4 + p % 4) ^ (e & 7)]) + word;
                if (STEP == 2) *reinterpret_cast<uint2*>(to) = make_uint2(a[d], b[d]);
                else *to = a[d];
            }
        }
    };
    int lim[NT][2];                                                             // first position each of my queries may not see
    float top[NT][2], tot[NT][2], acc[NT][DT][4];
    for (int i = 0; i < NT; i++)
        for (int h = 0; h < 2; h++) {
            const int row = min((i * 16 + g + 8 * h) / QPG, T - 1);
            lim[i][h] = row_end ? last : row_pos[r0] + row + 1;
            top[i][h] = -1e30f;
            tot[i][h] = 0.f;
            for (int j = 0; j < DT; j++) acc[i][j][2 * h] = acc[i][j][2 * h + 1] = 0.f;
        }
    const float scale = HD == 256 ? 1.f / 16.f : 0.08838834764831845f;
    for (int c = lo; c < hi; c += C) {
        int next[2];
        pages(c + C, next);
        {
            uint4 x[TURNS], y[TURNS];
            fetch_k(c, x);
            if (!REUSE) fetch_v(c, y);
            store_k(x);
            if (!REUSE) store_v(y);
        }
        __syncthreads();
        float s[NT][4] = {};                                                    // warp w: positions c + 8w .. c + 8w + 7
#pragma unroll
        for (int f = 0; f < HD / 32; f++) {
            const uint4 b = k[w][f][lane ^ (f & 7)];
            const uint32_t B[2][2] = {{b.x, b.y}, {b.z, b.w}};
#pragma unroll
            for (int d = 0; d < 2; d++)
#pragma unroll
                for (int i = 0; i < NT; i++) {
                    const uint4 a = q[i][2 * f + d][lane ^ ((2 * f + d) & 7)];
                    const uint32_t A[4] = {a.x, a.y, a.z, a.w};
                    mma16(s[i], A, B[d]);
                }
        }
#pragma unroll
        for (int i = 0; i < NT; i++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                for (int j = 0; j < 2; j++) {
                    const int p = c + w * 8 + t2 + j;
                    s[i][2 * h + j] = p < hi && p < lim[i][h] ? s[i][2 * h + j] * scale : -1e30f;
                }
                float m = fmaxf(s[i][2 * h], s[i][2 * h + 1]);
                m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
                m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
                if (t2 == 0) red[w][i * 16 + g + 8 * h] = m;
            }
        __syncthreads();
        if (REUSE) {
            uint4 y[TURNS];
            fetch_v(c, y);
            store_v(y);
        }
        float part[NT][2];
#pragma unroll
        for (int i = 0; i < NT; i++) {
            uint32_t half[2];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                float m = top[i][h];
                for (int x = 0; x < 8; x++) m = fmaxf(m, red[x][i * 16 + g + 8 * h]);
                const float keep = expf(top[i][h] - m);
                top[i][h] = m;
                tot[i][h] *= keep;
#pragma unroll
                for (int j = 0; j < DT; j++) { acc[i][j][2 * h] *= keep; acc[i][j][2 * h + 1] *= keep; }
                const float x = s[i][2 * h] > -1e29f ? expf(s[i][2 * h] - m) : 0.f;
                const float y = s[i][2 * h + 1] > -1e29f ? expf(s[i][2 * h + 1] - m) : 0.f;
                const bf two[2] = {__float2bfloat16(x), __float2bfloat16(y)};
                half[h] = uint32_t(__bfloat16_as_ushort(two[0])) | uint32_t(__bfloat16_as_ushort(two[1])) << 16;
                float z = x + y;
                z += __shfl_xor_sync(~0u, z, 1);
                z += __shfl_xor_sync(~0u, z, 2);
                part[i][h] = z;
            }
            reinterpret_cast<uint2*>(&P[i][w / 2][lane])[w & 1] = make_uint2(half[0], half[1]);
        }
        __syncthreads();                                                        // red was read by everyone
        if (t2 == 0)
            for (int i = 0; i < NT; i++) { red[w][i * 16 + g] = part[i][0]; red[w][i * 16 + g + 8] = part[i][1]; }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NT; i++)
            for (int x = 0; x < 8; x++) { tot[i][0] += red[x][i * 16 + g]; tot[i][1] += red[x][i * 16 + g + 8]; }
#pragma unroll
        for (int h = 0; h < 2; h++) {                                           // 32 positions; warp w: dims (w * DT + j) * 8 .. + 7
            uint32_t A[2][NT][4];
#pragma unroll
            for (int b = 0; b < 2; b++)
#pragma unroll
                for (int i = 0; i < NT; i++) {
                    const uint4 a = P[i][2 * h + b][lane];
                    A[b][i][0] = a.x; A[b][i][1] = a.y; A[b][i][2] = a.z; A[b][i][3] = a.w;
                }
#pragma unroll
            for (int j = 0; j < DT; j++) {
                const int e = w * DT + j;
                const uint4 u = v[e][h][lane ^ (e & 7)];
                const uint32_t B[2][2] = {{u.x, u.z}, {u.y, u.w}};
#pragma unroll
                for (int b = 0; b < 2; b++)
#pragma unroll
                    for (int i = 0; i < NT; i++) mma16(acc[i][j], A[b][i], B[b]);
            }
        }
        __syncthreads();
        pg[0] = next[0]; pg[1] = next[1];
    }
    const size_t o = ((size_t(b) * NKV + kv) * splits + sp) * NT * 16;
    for (int i = 0; i < NT; i++)
        for (int h = 0; h < 2; h++) {
            const size_t qn = o + i * 16 + g + 8 * h;
            for (int j = 0; j < DT; j++)
                *reinterpret_cast<float2*>(acc_out + qn * HD + (w * DT + j) * 8 + t2) =
                    make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
            if (w == 0 && t2 == 0) reinterpret_cast<float2*>(ts_out)[qn] = make_float2(top[i][h], tot[i][h]);
        }
}

template <class G>
__global__ void attn_merge(const float* acc, const float* ts, const bf* inp, Layout rows, int nq16, int splits, float inv,
                           uint8_t* out) {
    constexpr int HD = G::HD, NQ = G::NQ, NKV = G::NKV, QPG = NQ / NKV, TH = HD / 8, QS = HD * (1 + G::GATE);
    const int m = blockIdx.y, e = blockIdx.x * 256 + threadIdx.x, hd = e / TH, d = (e % TH) * 8, b = rows.sequence(m);
    if (hd >= NQ) return;
    const size_t o = (size_t(b) * NKV + hd / QPG) * splits * nq16 + rows.index(m) * QPG + hd % QPG;
    float mx = -1e30f, tot = 0.f, a[8] = {};
    constexpr int W = 8;                                                        // pieces loaded per wait
    for (int i0 = 0; i0 < splits; i0 += W) {
        float x[W];
#pragma unroll
        for (int i = 0; i < W; i++) x[i] = i0 + i < splits ? ts[(o + (i0 + i) * nq16) * 2] : -1e30f;
#pragma unroll
        for (int i = 0; i < W; i++) mx = fmaxf(mx, x[i]);
    }
    for (int i0 = 0; i0 < splits; i0 += W) {
        float2 z[W];
        float4 x[W], y[W];
#pragma unroll
        for (int i = 0; i < W; i++) {
            const size_t q = o + (i0 + i) * nq16;
            z[i] = make_float2(0.f, 0.f);
            x[i] = y[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (i0 + i < splits) {
                z[i] = reinterpret_cast<const float2*>(ts)[q];
                x[i] = *reinterpret_cast<const float4*>(acc + q * HD + d);
                y[i] = *reinterpret_cast<const float4*>(acc + q * HD + d + 4);
            }
        }
#pragma unroll
        for (int i = 0; i < W; i++) {
            if (z[i].y == 0.f) continue;
            const float f = expf(z[i].x - mx);
            tot += f * z[i].y;
            a[0] += f * x[i].x; a[1] += f * x[i].y; a[2] += f * x[i].z; a[3] += f * x[i].w;
            a[4] += f * y[i].x; a[5] += f * y[i].y; a[6] += f * y[i].z; a[7] += f * y[i].w;
        }
    }
    float g[8];
    if (G::GATE) load8(g, inp + size_t(m) * (NQ * QS + 2 * NKV * HD) + hd * QS + HD + d);
    uint2 u;
    uint8_t* p = reinterpret_cast<uint8_t*>(&u);
    for (int i = 0; i < 8; i++) {
        const float v = rb(a[i] / tot);
        p[i] = q8(G::GATE ? rb(v * rb(sigm(g[i]))) : v, inv);
    }
    *reinterpret_cast<uint2*>(out + (size_t(m) * NQ + hd) * HD + d) = u;
}
}  // namespace

extern "C" {
int q38e_gdn_conv(cudaStream_t s, int B, int T, int R, int HS, const void* inp, int stride, const void* ba, const void* cw,
                  const void* alog, const void* dtb, const void* slot, const void* n_acc, const void* base,
                  const void* pend, void* hist, void* qn, void* kn, void* jk, void* v, void* jg, const void* start,
                  const void* len, const void* rd, const void* wr) {
    const Route via = {(const int*)rd, (const int*)wr, nullptr, nullptr, nullptr};
    const Layout rows = {(const int*)start, (const int*)len, nullptr, nullptr, T};
    gdn_conv<<<dim3(40, B), 32, 0, s>>>((const bf*)inp, stride, (const bf*)ba, (const bf*)cw, (const float*)alog,
                                        (const bf*)dtb, (const int*)slot, (const int*)n_acc, (const int*)base,
                                        (const int*)pend, rows, via, R, HS, (bf*)hist, (float*)qn, (float*)kn, (float*)jk, (bf*)v,
                                        (float*)jg);
    return cudaGetLastError();
}
// gram is scratch: [B, 16, 16, 16, 2].
int q38e_gdn_rule(cudaStream_t s, int B, int T, int R, int lim, void* S, const void* slot, const void* base,
                  const void* pend, const void* qn, const void* kn, void* gram, const void* jk, const void* v,
                  const void* jg, void* jd, void* out, const void* start, const void* len, const void* rd, const void* wr,
                  const void* s_rd, const void* s_wr, void* scale) {
    const Route via = {(const int*)rd, (const int*)wr, (const int*)s_rd, (const int*)s_wr, nullptr};
    const Layout rows = {(const int*)start, (const int*)len, nullptr, nullptr, T};
#define RULE(N)                                                                                                       \
    gdn_gram<N><<<dim3(16, B), 256, 0, s>>>(rows.start, rows.len, T, (const float*)qn, (const float*)kn, (float*)gram); \
    gdn_rule<N><<<dim3(GV * 4, B), 256, 0, s>>>(State{S, (float*)scale}, (const int*)slot, (const int*)base, (const int*)pend, rows, via, R, \
                                                lim, (const float*)qn, (const float*)kn, (const float*)gram,          \
                                                (const float*)jk, (const bf*)v, (const float*)jg, (float*)jd, (bf*)out);
    if (T <= 8) { RULE(8) } else { RULE(16) }
    return cudaGetLastError();
}
int q38e_quant_rows8(cudaStream_t s, int M, int N, int stride, const void* x, float inv, void* q) {
    quant_rows8<<<dim3((N / 16 + 255) / 256, M), 256, 0, s>>>((const bf*)x, N, stride, inv, (uint8_t*)q);
    return cudaGetLastError();
}
int q38e_add_norm_q8(cudaStream_t s, int M, const void* h, void* x, const void* w, float unit, float inv, void* q,
                     void* y) {
    add_norm_quant<false><<<M, 320, 0, s>>>((const bf*)h, (bf*)x, (const bf*)w, unit, inv, (uint8_t*)q, nullptr, (bf*)y);
    return cudaGetLastError();
}
int q38e_add_norm_q4(cudaStream_t s, int M, const void* h, void* x, const void* w, float gsf, void* q, void* sf) {
    add_norm_quant<true><<<M, 320, 0, s>>>((const bf*)h, (bf*)x, (const bf*)w, 1.f, gsf, (uint8_t*)q, (uint8_t*)sf, nullptr);
    return cudaGetLastError();
}
int q38e_glu_q4(cudaStream_t s, int M, const void* y, float gsf, void* q, void* sf) {
    glu_quant4<<<dim3((FFN / 16 + 127) / 128, M), 128, 0, s>>>((const bf*)y, gsf, (uint8_t*)q, (uint8_t*)sf);
    return cudaGetLastError();
}
int q38e_gdn_post(cudaStream_t s, int M, const void* o, const void* inp, float zs, const void* w, float inv, void* q) {
    gdn_post<<<dim3(4, M), 192, 0, s>>>((const bf*)o, (const bf*)inp, zs, (const bf*)w, inv, (uint8_t*)q);
    return cudaGetLastError();
}
}
template <class G>
static int attn(cudaStream_t s, int M, const void* inp, float ks, float vs, const void* qw, const void* kw,
                const void* pos, const void* end, const void* slot, void* qo, void* K, void* V, int L, const void* table, int window,
                float inv, void* out) {
    attn_prep<G><<<M, (G::NQ + G::NKV) * G::HD / 8, 0, s>>>((const bf*)inp, ks, vs, (const bf*)qw, (const bf*)kw,
                                                            (const int*)pos, (const int*)slot, (bf*)qo, (bf*)K, (bf*)V, Where{(const int*)table, L});
    attn_run<G><<<dim3(G::NQ, M), 256, 0, s>>>((const bf*)qo, (const bf*)inp, (const bf*)K, (const bf*)V, (const int*)pos,
                                               (const int*)end, (const int*)slot, Where{(const int*)table, L}, window, inv, (uint8_t*)out);
    return cudaGetLastError();
}
extern "C" {
int q38e_attn(cudaStream_t s, int M, const void* inp, float ks, float vs, const void* qw, const void* kw,
              const void* pos, const void* slot, void* qo, void* K, void* V, int L, const void* table, float inv, void* out) {
    return attn<Target>(s, M, inp, ks, vs, qw, kw, pos, nullptr, slot, qo, K, V, L, table, 1 << 30, inv, out);
}
int q38e_attn_draft(cudaStream_t s, int M, const void* inp, const void* qw, const void* kw, const void* pos,
                    const void* end, const void* slot, void* qo, void* K, void* V, int L, const void* table, int window, float inv,
                    void* out) {
    return attn<Draft>(s, M, inp, 1.f, 1.f, qw, kw, pos, end, slot, qo, K, V, L, table, window, inv, out);
}
int q38e_conv2(cudaStream_t s, int M, int T, const void* x, const void* coef, int side, const void* base, float inv, void* y,
               void* q) {
    conv2<<<dim3(10, M), 64, 0, s>>>((const bf*)x, (const bf*)coef, side, (const bf*)base, inv, T, (bf*)y, (uint8_t*)q);
    return cudaGetLastError();
}
int q38e_sample(cudaStream_t s, int M, int V, const void* x, const void* row_pos, const void* row_slot, const void* temp,
                const void* top_p, const void* top_k, const void* seed, int T, int S, const void* draft, const void* dq,
                const void* dcand, void* out, const void* start, const void* len, const void* seq, const void* idx) {
    const Layout rows = {(const int*)start, (const int*)len, (const int*)seq, (const int*)idx, T};
    sample<<<M, 512, 0, s>>>((const bf*)x, V, (const int*)row_pos, (const int*)row_slot, (const float*)temp,
                             (const float*)top_p, (const int*)top_k, (const int64_t*)seed, rows, S, (const int64_t*)draft,
                              (const float*)dq, (const int64_t*)dcand, (int64_t*)out);
    return cudaGetLastError();
}
int q38e_walk(cudaStream_t s, int B, int S, const void* score, const void* cand, const void* pos0, const void* slot,
              const void* temp, const void* top_p, const void* top_k, const void* seed, void* out, void* dq, void* conf) {
    walk<<<B, 16, 0, s>>>((const float*)score, (const int64_t*)cand, S, (const int*)pos0, (const int*)slot,
                          (const float*)temp, (const float*)top_p, (const int*)top_k, (const int64_t*)seed, (int64_t*)out, (float*)dq,
                          (float*)conf);
    return cudaGetLastError();
}
int q38e_top16(cudaStream_t s, int M, int V, const void* x, void* val, void* id) {
    top16<<<M, 512, 0, s>>>((const bf*)x, V, (float*)val, (int64_t*)id);
    return cudaGetLastError();
}
int q38e_paths(cudaStream_t s, int S, int K, const void* score, const void* cand, void* out) {
    paths<<<1, 128, 0, s>>>((const float*)score, (const int64_t*)cand, S, K, (int64_t*)out);
    return cudaGetLastError();
}
int q38e_glu_q8(cudaStream_t s, int M, const void* y, float inv, void* q) {
    glu_quant8<<<dim3((FFN / 16 + 127) / 128, M), 128, 0, s>>>((const bf*)y, inv, (uint8_t*)q);
    return cudaGetLastError();
}
int q38e_gdn_conv1(cudaStream_t s, int B, const void* inp, int stride, const void* ba, const void* cw, const void* alog,
                   const void* dtb, const void* slot, const void* cnt, int J, void* hist, void* qn, void* jk, void* jg,
                   void* v) {
    gdn_conv1<<<dim3(5, B), 256, 0, s>>>((const bf*)inp, stride, (const bf*)ba, (const bf*)cw, (const float*)alog,
                                         (const bf*)dtb, (const int*)slot, (const int*)cnt, J, (bf*)hist, (float*)qn,
                                         (float*)jk, (float*)jg, (bf*)v);
    return cudaGetLastError();
}
int q38e_gdn_rule1(cudaStream_t s, int B, void* S, const void* slot, const void* cnt, int J, const void* qn,
                   const void* jk, const void* jg, const void* v, void* jd, void* out) {
    gdn_rule1<<<dim3(GV * 4, B), 256, 0, s>>>((float*)S, (const int*)slot, (const int*)cnt, J, (const float*)qn,
                                               (const float*)jk, (const float*)jg, (const bf*)v, (float*)jd, (bf*)out);
    return cudaGetLastError();
}
int q38e_gdn_prefill(cudaStream_t s, int M, int Q, int NB, const void* inp, int stride, const void* ba, const void* cw,
                     const void* alog, const void* dtb, const void* row_rel, const void* row_slot, const void* start,
                     const void* len, const void* blk0, const void* blk_row, const void* blk_len, const void* slot,
                     const void* fresh, const void* hist, int hist_rows, void* S, void* qn, void* kn, void* gram, void* gate, void* v,
                     void* out, void* scale, void* solve, const void* snap) {
    gdn_conv_pre<<<dim3(5, M), 256, 0, s>>>((const bf*)inp, stride, (const bf*)ba, (const bf*)cw, (const float*)alog,
                                            (const bf*)dtb, (const int*)row_rel, (const int*)row_slot, (const bf*)hist,
                                            hist_rows, (float*)qn, (float*)kn, (float*)gate, (bf*)v);
    gdn_gram<BLK><<<dim3(16, NB), 256, 0, s>>>((const int*)blk_row, (const int*)blk_len, 0, (const float*)qn, (const float*)kn,
                                          (float*)gram);
    gdn_solve<<<dim3(GV / 2, NB), 32, 0, s>>>((const int*)blk_row, (const int*)blk_len, (const float*)gram, (const float*)gate, (float*)solve);
    gdn_rule_pre<<<dim3(128, Q), 256, 0, s>>>(State{S, (float*)scale}, (const int*)start, (const int*)len, (const int*)blk0,
                                             (const int*)blk_row, (const int*)blk_len, (const int*)snap, (const int*)slot, (const int*)fresh, (const float*)qn, (const float*)kn,
                                             (const float*)solve, (const bf*)v, (bf*)out);
    return cudaGetLastError();
}
int q38e_attn_prep(cudaStream_t s, int M, const void* inp, float ks, float vs, const void* qw, const void* kw,
                   const void* pos, const void* slot, void* qo, void* K, void* V, int L, const void* table) {
    attn_prep<Target><<<M, 28 * 32, 0, s>>>((const bf*)inp, ks, vs, (const bf*)qw, (const bf*)kw, (const int*)pos,
                                            (const int*)slot, (bf*)qo, (bf*)K, (bf*)V, Where{(const int*)table, L});
    return cudaGetLastError();
}
int q38e_attn_gate(cudaStream_t s, int M, const void* o, const void* inp, float inv, void* out) {
    attn_gate<<<dim3(3, M), 256, 0, s>>>((const bf*)o, (const bf*)inp, inv, (uint8_t*)out);
    return cudaGetLastError();
}
int q38e_attn_many(cudaStream_t s, int M, const void* inp, float ks, float vs, const void* qw, const void* kw,
                   const void* pos, const void* slot, void* qo, void* K, void* V, int L, const void* table, float inv, void* out) {
    attn_prep<Target><<<M, 28 * 32, 0, s>>>((const bf*)inp, ks, vs, (const bf*)qw, (const bf*)kw, (const int*)pos,
                                            (const int*)slot, (bf*)qo, (bf*)K, (bf*)V, Where{(const int*)table, L});
    attn_group<<<dim3(4, M), 256, 0, s>>>((const bf*)qo, (const bf*)inp, (const bf*)K, (const bf*)V, (const int*)pos,
                                          (const int*)slot, Where{(const int*)table, L}, inv, (uint8_t*)out);
    return cudaGetLastError();
}
}
// Attention for B sequences of T consecutive rows. acc/ts are scratch: [B * NKV * splits * tiles * 16, HD] and [.., 2].
template <class G>
static int attn_rows(cudaStream_t s, int B, int M, Layout rows, const int* ctx, const void* inp, float ks, float vs, const void* qw, const void* kw,
                     const void* pos, const void* end, const void* slot, void* qo, void* K, void* V, int L, const void* table, int window,
                     int splits, void* acc, void* ts, float inv, void* out) {
    const int NT = (rows.T * (G::NQ / G::NKV) + 15) / 16;
    attn_prep<G><<<M, (G::NQ + G::NKV) * G::HD / 8, 0, s>>>((const bf*)inp, ks, vs, (const bf*)qw, (const bf*)kw,
                                                            (const int*)pos, (const int*)slot, (bf*)qo, (bf*)K, (bf*)V, Where{(const int*)table, L});
#define TC(n)                                                                                                         \
    case n: {                                                                                                         \
        static const cudaError_t set = cudaFuncSetAttribute(attn_tc<G, n>, cudaFuncAttributeMaxDynamicSharedMemorySize, \
                                                            int(sizeof(TcShared<G, n>)));                             \
        if (set != cudaSuccess) return set;                                                                           \
        attn_tc<G, n><<<dim3(G::NKV, B, splits), 256, sizeof(TcShared<G, n>), s>>>((const bf*)qo, (const bf*)K, (const bf*)V, (const int*)pos, \
                                                              (const int*)end, (const int*)slot, rows, ctx, (Where{(const int*)table, L}), window, splits, \
                                                              (float*)acc, (float*)ts);                               \
        break;                                                                                                        \
    }
    switch (NT) {
        TC(1) TC(2) TC(3) TC(4) TC(5) TC(6)
        default: return -1;
    }
    attn_merge<G><<<dim3((G::NQ * G::HD / 8 + 255) / 256, M), 256, 0, s>>>((const float*)acc, (const float*)ts, (const bf*)inp,
                                                                          rows, NT * 16, splits, inv, (uint8_t*)out);
    return cudaGetLastError();
}
extern "C" {
int q38e_attn_rows(cudaStream_t s, int B, int T, const void* inp, float ks, float vs, const void* qw, const void* kw,
                   const void* pos, const void* slot, void* qo, void* K, void* V, int L, const void* table, int splits, void* acc, void* ts,
                   float inv, void* out, int M, const void* start, const void* len, const void* seq, const void* idx,
                   const void* ctx) {
    const Layout rows = {(const int*)start, (const int*)len, (const int*)seq, (const int*)idx, T};
    return attn_rows<Target>(s, B, M, rows, (const int*)ctx, inp, ks, vs, qw, kw, pos, nullptr, slot, qo, K, V, L, table, 1 << 30, splits, acc, ts, inv, out);
}
int q38e_attn_rows_draft(cudaStream_t s, int B, int T, const void* inp, const void* qw, const void* kw, const void* pos,
                         const void* end, const void* slot, void* qo, void* K, void* V, int L, const void* table, int window, int splits,
                         void* acc, void* ts, float inv, void* out) {
    return attn_rows<Draft>(s, B, B * T, Layout{nullptr, nullptr, nullptr, nullptr, T}, nullptr, inp, 1.f, 1.f, qw, kw, pos, end, slot, qo, K, V, L, table, window, splits, acc, ts, inv, out);
}
}

// ---- Attention of a prompt pass: long runs of queries, each against everything before it in its prompt, K/V straight from the pages.
// A CTA takes 128 rows of (position, query head of one K/V head) and an SM, and walks the context 32 positions at a time. Each warp owns 16 rows
// from scores to output, so warps exchange nothing. Two more warps do nothing but load. A warp has six counters for loads under way, so one that
// computes and also waits for memory finds its short waits tied to the long ones.
// K and V of a chunk lie in four pieces, K of dims 0-127, K of 128-255, V of 0-127, V of 128-255, used in that order. As soon as every warp is done
// with a piece, its loader puts the next chunk's in its place:
//   barrier p:      piece p is there                 (its loader arrives, the others wait)
//   barrier 4 + p:  every warp is done with piece p  (its loader waits)
struct DocTile { int row, first, n, slot, pos; };                               // the prompt's first row, queries [first, first + n), its slot, row's position
// Shared memory holds whole MMA fragments, 16 bytes per thread, so a warp loads 512 neighbouring bytes at once (rows 512 bytes apart put 8 threads
// on one bank, and single words cost a quarter of the pipe's width). The loaders order their stores by dims, so that these spread out as well.
//   q: [warp][dims 16f ..][lane]: rows g, g + 8 at dims 16f + 2j, then at 16f + 8 + 2j      (g = lane / 4, j = lane % 4)
//   k: [f][i][lane]: position g + 16i at dims 16f + 2j, then at 16f + 8 + 2j; then position g + 8 + 16i likewise: two whole operands
//   v: [e][lane]: dim 8e + g of positions 2j + 8i and 2j + 8i + 1, i = 0 .. 3
__device__ __forceinline__ uint4 turn(uint4 a, int r) {                         // word c of the result is word c ^ (r & 3)
    if (r & 1) a = make_uint4(a.y, a.x, a.w, a.z);
    if (r & 2) a = make_uint4(a.z, a.w, a.x, a.y);
    return a;
}
__device__ __forceinline__ float pow2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
struct DocShared { uint4 q[8][16][32], k[16][2][32], v[32][32]; };
__device__ __forceinline__ void bar_sync(int id, int threads) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(threads) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int threads) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(threads) : "memory"); }

template <class G>
__launch_bounds__(320, 1) __global__ void attn_doc(const bf* qi, const bf* K, const bf* V, const DocTile* tiles, Where where, bf* out) {
    constexpr int HD = G::HD, QPG = G::NQ / G::NKV, C = 32, DT = HD / 8, W = 8, T = 288;
    auto& sh = *reinterpret_cast<DocShared*>(dyn_shared);
    const int kv = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t2 = (lane & 3) * 2;
    const DocTile t = tiles[blockIdx.y];
    const auto query = [&](int i) { return (size_t(t.row + (t.first + i) / QPG) * G::NQ + kv * QPG + (t.first + i) % QPG) * HD; };
    const int hi = t.pos + (t.first + t.n - 1) / QPG + 1, N = (hi + C - 1) / C;
    if (w >= W) {
        const int h = w - W;                                                    // half of the dims
        for (int n = 0; n < N; n++) {
            const int page = where.page(t.slot, n * C);
            const size_t from = where.template in<G>(page, t.slot, kv, n * C);
            {
                const uint4* k = reinterpret_cast<const uint4*>(K + from);
                const int f = lane % 8, F = h * 8 + f;                          // 16 dims from 16F, of positions m + 8i for two of the m
                uint4 x[2][4][2];
#pragma unroll
                for (int u = 0; u < 2; u++) {
                    const int m = lane / 8 * 2 + (u ^ f >> 2);
#pragma unroll
                    for (int i = 0; i < 8; i++) x[u][i / 2][i % 2] = k[(m + 8 * (i / 2)) * (HD / 8) + 2 * F + i % 2];
                }
                if (n) bar_sync(4 + h, T);
#pragma unroll
                for (int u = 0; u < 2; u++) {
                    uint4* to = &sh.k[F][0][(lane / 8 * 2 + (u ^ f >> 2)) * 4];
#pragma unroll
                    for (int i = 0; i < 2; i++) {
                        const uint4 a = turn(x[u][2 * i][0], f), b = turn(x[u][2 * i][1], f), c = turn(x[u][2 * i + 1][0], f), d = turn(x[u][2 * i + 1][1], f);
                        to[32 * i + (f & 3)] = make_uint4(a.x, b.x, c.x, d.x);
                        to[32 * i + (1 ^ f & 3)] = make_uint4(a.y, b.y, c.y, d.y);
                        to[32 * i + (2 ^ f & 3)] = make_uint4(a.z, b.z, c.z, d.z);
                        to[32 * i + (3 ^ f & 3)] = make_uint4(a.w, b.w, c.w, d.w);
                    }
                }
                bar_arrive(h, T);
            }
            const uint2* v = reinterpret_cast<const uint2*>(V + from);
            const int e = h * 16 + lane / 2, half = lane % 2 * 4, sw = e >> 2 & 1;
            uint2 y[4][8];
#pragma unroll
            for (int u = 0; u < 4; u++)
#pragma unroll
                for (int i = 0; i < 8; i++) y[u][i] = v[((u ^ e & 3) * 2 + i / 2 * 8 + i % 2) * (HD / 4) + h * 32 + lane];     // 4 dims of positions 2j + 8i, + 1
            if (n) bar_sync(6 + h, T);
#pragma unroll
            for (int u = 0; u < 4; u++) {
                uint32_t z[4][4];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const uint2 a = y[u][2 * i], b = y[u][2 * i + 1];
                    const uint32_t p = __byte_perm(a.x, b.x, 0x5410), q = __byte_perm(a.x, b.x, 0x7632), c = __byte_perm(a.y, b.y, 0x5410), d = __byte_perm(a.y, b.y, 0x7632);
                    z[0][i] = sw ? q : p; z[1][i] = sw ? p : q; z[2][i] = sw ? d : c; z[3][i] = sw ? c : d;
                }
#pragma unroll
                for (int d = 0; d < 4; d++) sh.v[e][(half + (d ^ sw)) * 4 + (u ^ e & 3)] = make_uint4(z[d][0], z[d][1], z[d][2], z[d][3]);
            }
            bar_arrive(2 + h, T);
        }
        return;
    }
    {
        uint4 u[16];
#pragma unroll
        for (int i = 0; i < 16; i++) {                                          // a warp reads whole rows
            const int r = i * W + w;
            u[i] = r < t.n ? reinterpret_cast<const uint4*>(qi + query(r))[lane] : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const int r = i * W + w;
            uint32_t* to = reinterpret_cast<uint32_t*>(&sh.q[r / 16][lane / 2][r % 8 * 4]) + lane % 2 * 2 + r % 16 / 8;
            to[0] = u[i].x; to[4] = u[i].y; to[8] = u[i].z; to[12] = u[i].w;
        }
    }
    int lim[2];                                                                 // first position each of my two rows may not see
    const int first = t.pos + (t.first + min(w * 16, t.n - 1)) / QPG + 1;       // the smallest in the warp
    for (int h = 0; h < 2; h++) lim[h] = t.pos + (t.first + min(w * 16 + g + 8 * h, t.n - 1)) / QPG + 1;
    bar_sync(8, W * 32);                                                        // the queries are in place
    const auto pack = [](float a, float b) {                                    // two at once: the conversion of one goes through a slower pipe
        uint32_t x;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(x) : "f"(b), "f"(a));
        return x;
    };
    float acc[DT][4] = {}, top[2] = {-1e30f, -1e30f}, tot[2] = {};
    float s[4][4];                                                              // [8 positions each][rows g and g + 8, two columns]
    uint32_t P[2][4];
    const auto scores = [&](int h) {
#pragma unroll
        for (int j = 0; j < 4 && h == 0; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        struct { uint4 a, b, d; } x, y;                                         // the next operands are on their way while these products run
        const auto get = [&](int f) { y.a = sh.q[w][f][lane]; y.b = sh.k[f][0][lane]; y.d = sh.k[f][1][lane]; };
        get(h * DT / 4);
#pragma unroll
        for (int f = h * DT / 4; f < (h + 1) * DT / 4; f++) {
            x = y;
            if (f + 1 < (h + 1) * DT / 4) get(f + 1);
            const uint32_t A[4] = {x.a.x, x.a.y, x.a.z, x.a.w}, B[4][2] = {{x.b.x, x.b.y}, {x.b.z, x.b.w}, {x.d.x, x.d.y}, {x.d.z, x.d.w}};
#pragma unroll
            for (int j = 0; j < 4; j++) mma16(s[j], A, B[j]);
        }
    };
    const auto softmax = [&](int c) {                                           // scores and `top` stay as they come; exp(x / 16) = 2 ** (x * E)
        constexpr float E = 1.4426950408889634f / 16.f;
        if (c + C > first)                                                      // only the chunks at a warp's own rows hold positions they may not see
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int i = 0; i < 4; i++)
                    if (c + j * 8 + t2 + i % 2 >= lim[i / 2]) s[j][i] = -1e30f;
        float m[2], sum[2], keep[2];
#pragma unroll
        for (int h = 0; h < 2; h++)
            m[h] = fmaxf(top[h], fmaxf(fmaxf(fmaxf(s[0][2 * h], s[0][2 * h + 1]), fmaxf(s[1][2 * h], s[1][2 * h + 1])),
                                       fmaxf(fmaxf(s[2][2 * h], s[2][2 * h + 1]), fmaxf(s[3][2 * h], s[3][2 * h + 1]))));
#pragma unroll
        for (int x = 1; x < 4; x *= 2) {                                        // both rows' shuffles at once
            const float a = __shfl_xor_sync(~0u, m[0], x), b = __shfl_xor_sync(~0u, m[1], x);
            m[0] = fmaxf(m[0], a); m[1] = fmaxf(m[1], b);
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const float off = -m[h] * E;
            keep[h] = pow2(top[h] * E + off);
            top[h] = m[h];
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int i = 0; i < 2; i++) s[j][2 * h + i] = pow2(s[j][2 * h + i] * E + off);
            sum[h] = ((s[0][2 * h] + s[0][2 * h + 1]) + (s[1][2 * h] + s[1][2 * h + 1])) + ((s[2][2 * h] + s[2][2 * h + 1]) + (s[3][2 * h] + s[3][2 * h + 1]));
        }
#pragma unroll
        for (int x = 1; x < 4; x *= 2) {
            const float a = __shfl_xor_sync(~0u, sum[0], x), b = __shfl_xor_sync(~0u, sum[1], x);
            sum[0] += a; sum[1] += b;
        }
#pragma unroll
        for (int h = 0; h < 2; h++) tot[h] = tot[h] * keep[h] + sum[h];
        if (keep[0] != 1.f || keep[1] != 1.f)
#pragma unroll
            for (int e = 0; e < DT; e++) { acc[e][0] *= keep[0]; acc[e][1] *= keep[0]; acc[e][2] *= keep[1]; acc[e][3] *= keep[1]; }
#pragma unroll
        for (int q = 0; q < 2; q++) {
            P[q][0] = pack(s[2 * q][0], s[2 * q][1]);
            P[q][1] = pack(s[2 * q][2], s[2 * q][3]);
            P[q][2] = pack(s[2 * q + 1][0], s[2 * q + 1][1]);
            P[q][3] = pack(s[2 * q + 1][2], s[2 * q + 1][3]);
        }
    };
    const auto values = [&](int h) {
#pragma unroll
        for (int e = h * DT / 2; e < (h + 1) * DT / 2; e++) {
            const uint4 b = sh.v[e][lane];
            const uint32_t B[2][2] = {{b.x, b.y}, {b.z, b.w}};
            mma16(acc[e], P[0], B[0]);
            mma16(acc[e], P[1], B[1]);
        }
    };
    for (int n = 0; n < N; n++) {
        const bool more = n + 1 < N;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            bar_sync(h, T);
            scores(h);
            if (more) bar_arrive(4 + h, T);
        }
        softmax(n * C);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            bar_sync(2 + h, T);
            values(h);
            if (more) bar_arrive(6 + h, T);
        }
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int r = w * 16 + g + 8 * h;
        if (r >= t.n) continue;
        uint32_t* to = reinterpret_cast<uint32_t*>(out + query(r));
        const float inv = 1.f / tot[h];
#pragma unroll
        for (int e = 0; e < DT; e++) to[e * 4 + t2 / 2] = pack(acc[e][2 * h] * inv, acc[e][2 * h + 1] * inv);
    }
}
extern "C" int q38e_attn_doc(cudaStream_t s, int n, const void* tiles, const void* q, const void* K, const void* V, int L, const void* table, void* out) {
    static const cudaError_t set = cudaFuncSetAttribute(attn_doc<Target>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(DocShared)));
    if (set != cudaSuccess) return set;
    attn_doc<Target><<<dim3(Target::NKV, n), 320, sizeof(DocShared), s>>>((const bf*)q, (const bf*)K, (const bf*)V, (const DocTile*)tiles,
                                                                          Where{(const int*)table, L}, (bf*)out);
    return cudaGetLastError();
}
