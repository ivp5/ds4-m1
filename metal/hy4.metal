// hy4.metal -- Hy4-flash kernels ds4 has no equivalent for (branch hy4; ds4_hy4.h, ds4_metal_hy4.inc).
#include <metal_stdlib>
using namespace metal;

// Hy4's hyper-connection split: pre and post weights from the 2 x hc mixes, then the identity as the
// residual-mixing matrix that ds4's mHC weighted-sum and expand kernels read after them.
struct hy4_hc_split_args {
    uint  n_hc;
    float eps;
    float magnitude;
    uint  has_post;    // 0: the output head's mix carries the pre weights only
};

kernel void kernel_hy4_hc_split(
        constant hy4_hc_split_args & a [[buffer(0)]],
        device const float * mix       [[buffer(1)]],
        device const float * scale     [[buffer(2)]],
        device const float * base      [[buffer(3)]],
        device       float * out       [[buffer(4)]],
        uint tid [[thread_position_in_grid]]) {
    const uint hc = a.n_hc;
    if (tid >= hc) return;
    out[tid] = 1.0f / (1.0f + exp(-(mix[tid] * scale[0] + base[tid]))) + a.eps;
    out[hc + tid] = a.has_post ? 1.0f / (1.0f + exp(-(mix[hc + tid] * scale[1] + base[hc + tid]))) * a.magnitude + a.eps : 0.0f;
    for (uint j = 0; j < hc; j++) out[2 * hc + tid * hc + j] = tid == j ? 1.0f : 0.0f;
}

// a[i] *= sigmoid(g[i]): Hy4's elementwise attention gate.
kernel void kernel_hy4_sigmoid_mul(
        constant uint & n          [[buffer(0)]],
        device       float * a     [[buffer(1)]],
        device const float * g     [[buffer(2)]],
        uint i [[thread_position_in_grid]]) {
    if (i < n) a[i] = a[i] * (1.0f / (1.0f + exp(-g[i])));
}

// Absorbed-MLA attention of one query token with per-head sinks: every head's query (kd wide: the
// latent part and the rotary part) against n_rows shared key rows of the cache starting at row0; the
// values are the first vd columns of the same rows (the latent).  softmax(score x scale, sink) as
// hy4.c attention(): the sink joins the max and the denominator.  One threadgroup a head.
// Correctness first: scores in threadgroup memory, the max and sum by one thread.
struct hy4_mla_attn_args {
    uint  n_head;
    uint  kd;
    uint  vd;
    uint  row0;
    uint  n_rows;
    float scale;
    uint  use_rows;    // 1: the rows come from the rows buffer (an indexer selection), 0: row0 .. row0 + n_rows - 1
};

kernel void kernel_hy4_mla_sink_attn(
        constant hy4_mla_attn_args & a [[buffer(0)]],
        device const float * q         [[buffer(1)]],
        device const float * kc        [[buffer(2)]],
        device const float * sinks     [[buffer(3)]],
        device       float * out       [[buffer(4)]],
        device const int   * rows      [[buffer(5)]],
        threadgroup  float * sc        [[threadgroup(0)]],
        uint h   [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        uint nt  [[threads_per_threadgroup]]) {
    threadgroup float inv_sum;
    device const float * qh = q + (ulong)h * a.kd;
    for (uint r = tid; r < a.n_rows; r += nt) {
        device const float * kr = kc + (ulong)(a.use_rows ? (uint)rows[r] : a.row0 + r) * a.kd;
        float s = 0.0f;
        for (uint d = 0; d < a.kd; d++) s += qh[d] * kr[d];
        sc[r] = s * a.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mx = sinks[h];
        for (uint r = 0; r < a.n_rows; r++) mx = max(mx, sc[r]);
        float sum = exp(sinks[h] - mx);
        for (uint r = 0; r < a.n_rows; r++) {
            const float e = exp(sc[r] - mx);
            sc[r] = e;
            sum += e;
        }
        inv_sum = 1.0f / sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < a.vd; d += nt) {
        float acc = 0.0f;
        for (uint r = 0; r < a.n_rows; r++) acc += sc[r] * kc[(ulong)(a.use_rows ? (uint)rows[r] : a.row0 + r) * a.kd + d];
        out[(ulong)h * a.vd + d] = acc * inv_sum;
    }
}

// Hy4's n-gram (engram) mix into the HC streams, one threadgroup a stream (hy4.c engram(), after the lookups, the
// per-row norms and the kv projection with its bias): xn = rmsnorm(x_i), kn = rmsnorm(kv_i) (eps 1.19e-7, no weight);
// dot = sum(xn kn gate_i) / sqrt(n); gate = sigmoid(sign(dot) sqrt(max(|dot|, 1e-6))); x_i += vn (gate + hc_scale_i),
// where vn is the value slice already normed and scaled by pre_gamma.
struct hy4_engram_mix_args {
    uint  n_embd;
    float eps;
};

kernel void kernel_hy4_engram_mix(
        constant hy4_engram_mix_args & a [[buffer(0)]],
        device       float * x          [[buffer(1)]],   // [hc][n]
        device const float * kv         [[buffer(2)]],   // [hc + 1][n]: the keys of the hc streams, then the value
        device const float * vn         [[buffer(3)]],   // [n]
        device const float * gatew      [[buffer(4)]],   // [hc][n] engram_gate
        device const float * hcs        [[buffer(5)]],   // [hc][n] engram_hc_scale
        threadgroup float * red         [[threadgroup(0)]],
        uint i   [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        uint nt  [[threads_per_threadgroup]]) {
    const uint n = a.n_embd;
    device float * xi = x + (ulong)i * n;
    device const float * ki = kv + (ulong)i * n;
    float sx = 0.0f, sk = 0.0f;
    for (uint j = tid; j < n; j += nt) { sx += xi[j] * xi[j]; sk += ki[j] * ki[j]; }
    red[tid] = sx;
    red[nt + tid] = sk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nt / 2; s > 0; s >>= 1) {
        if (tid < s) { red[tid] += red[tid + s]; red[nt + tid] += red[nt + tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float rx = 1.0f / sqrt(red[0] / (float)n + a.eps), rk = 1.0f / sqrt(red[nt] / (float)n + a.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float d = 0.0f;
    for (uint j = tid; j < n; j += nt) d += (xi[j] * rx) * (ki[j] * rk) * gatew[(ulong)i * n + j];
    red[tid] = d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nt / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float dot = red[0] / sqrt((float)n);
    const float mag = sqrt(fabs(dot) < 1e-6f ? 1e-6f : fabs(dot));
    const float g = 1.0f / (1.0f + exp(-(dot < 0.0f ? -mag : mag)));
    for (uint j = tid; j < n; j += nt) xi[j] += vn[j] * (g + hcs[(ulong)i * n + j]);
}

// Hy4's kpool indexer, one completed group (hy4.c indexer_write): per coordinate d the softmax over the group's kp
// members of gate + ape, weighting their values; then the RMS norm with the compressor norm's weight.  The rope of the
// group's first position is applied after, by ds4's tail rope.  One threadgroup, one thread a coordinate.
struct hy4_kpool_args {
    uint  in_dim;
    uint  kp;
    uint  row0;     // the group's first row in the value / gate state
    float eps;
};

kernel void kernel_hy4_kpool(
        constant hy4_kpool_args & a [[buffer(0)]],
        device const float * vals  [[buffer(1)]],   // [rows][in_dim]
        device const float * gates [[buffer(2)]],   // [rows][in_dim]
        device const float * ape   [[buffer(3)]],   // [kp][in_dim]
        device const float * normw [[buffer(4)]],   // [in_dim]
        device       float * out   [[buffer(5)]],   // [in_dim]
        threadgroup  float * red   [[threadgroup(0)]],
        uint tid [[thread_position_in_threadgroup]],
        uint nt  [[threads_per_threadgroup]]) {
    float pooled = 0.0f;
    if (tid < a.in_dim) {
        float mx = -1e30f;
        for (uint k = 0; k < a.kp; k++) mx = max(mx, gates[(ulong)(a.row0 + k) * a.in_dim + tid] + ape[k * a.in_dim + tid]);
        float z = 0.0f, acc = 0.0f;
        for (uint k = 0; k < a.kp; k++) {
            const float e = exp(gates[(ulong)(a.row0 + k) * a.in_dim + tid] + ape[k * a.in_dim + tid] - mx);
            z += e;
            acc += e * vals[(ulong)(a.row0 + k) * a.in_dim + tid];
        }
        pooled = acc / z;
    }
    red[tid] = pooled * pooled;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nt / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = 1.0f / sqrt(red[0] / (float)a.in_dim + a.eps);
    if (tid < a.in_dim) out[tid] = pooled * inv * normw[tid];
}

// The rows a token attends on an indexed layer past idx_top groups (hy4.c indexer_select): the chosen groups' rows in
// ascending order, then the token's own group so far (rows g_cur * kp .. pos).  The chosen groups arrive in any order
// (ds4's top-k); a mark per group and a threadgroup prefix sum give the ascending list.  One threadgroup.
struct hy4_group_rows_args {
    uint g_cur;
    uint kp;
    uint pos;
    uint top;
};

kernel void kernel_hy4_group_rows(
        constant hy4_group_rows_args & a [[buffer(0)]],
        device const int * chosen [[buffer(1)]],   // [top] group ids
        device       int * rows   [[buffer(2)]],   // [top * kp + tail]
        threadgroup  uint * cnt   [[threadgroup(0)]],   // [nt + 1]
        threadgroup  uchar * mark [[threadgroup(1)]],   // [g_cur]
        uint tid [[thread_position_in_threadgroup]],
        uint nt  [[threads_per_threadgroup]]) {
    for (uint g = tid; g < a.g_cur; g += nt) mark[g] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = tid; k < a.top; k += nt) {
        const int g = chosen[k];
        if (g >= 0 && (uint)g < a.g_cur) mark[g] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint chunk = (a.g_cur + nt - 1) / nt, g0 = min(tid * chunk, a.g_cur), g1 = min(g0 + chunk, a.g_cur);
    uint c = 0;
    for (uint g = g0; g < g1; g++) c += mark[g];
    cnt[tid] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint run = 0;
        for (uint t = 0; t < nt; t++) { const uint v = cnt[t]; cnt[t] = run; run += v; }
        cnt[nt] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint o = cnt[tid] * a.kp;
    for (uint g = g0; g < g1; g++) {
        if (!mark[g]) continue;
        for (uint k = 0; k < a.kp; k++) rows[o + k] = (int)(g * a.kp + k);
        o += a.kp;
    }
    const uint base = cnt[nt] * a.kp, t0 = a.g_cur * a.kp;
    for (uint i = t0 + tid; i <= a.pos; i += nt) rows[base + (i - t0)] = (int)i;
}

// ---- Hy4 LT12 routed experts (the serving file's experts: Neon's 12-tap bit-planes under the IQ2_XXS tag; llms 12-07) ----
// A weight of a 256-block is sc x sum_{t<6} (a[2t] e(n+t) + a[2t+1] o(n+t)), positions circular in the block, e / o the even / odd
// sign planes. Its dot with x is sc x sum_m (e(m) xe[m] + o(m) xo[m]) with the PREFILTERED input xe[m] = sum_t a[2t] x[m-t],
// xo[m] = sum_t a[2t+1] x[m-t] (circular in the block): a sign-selected sum a weight instead of 12 multiply-adds.
// Per expert: 1536 rows x 48 words of (even, odd) uint32 planes, then 1536 x 6 f16 scales; an expert is 608,256 bytes.
constant float hy4_lt12_a[12] = {
    as_type<float>(0xbee2c977u), as_type<float>(0xbedcd815u), as_type<float>(0x3e860109u), as_type<float>(0xbe556a9cu),
    as_type<float>(0xbe067ca7u), as_type<float>(0xbe60f484u), as_type<float>(0x3c845617u), as_type<float>(0x3dac818cu),
    as_type<float>(0x3e819306u), as_type<float>(0x3e8a253au), as_type<float>(0x3ef665f9u), as_type<float>(0xbef533e5u) };

struct hy4_lt12_pf_args {
    uint k;        // the input width, a multiple of 256
    uint n_vec;
};

kernel void kernel_hy4_lt12_prefilter(
        constant hy4_lt12_pf_args & a [[buffer(0)]],
        device const float * x  [[buffer(1)]],   // [n_vec][k]
        device       float * xe [[buffer(2)]],   // [n_vec][k]
        device       float * xo [[buffer(3)]],   // [n_vec][k]
        uint gid [[thread_position_in_grid]]) {
    if (gid >= a.k * a.n_vec) return;
    const uint v = gid / a.k, i = gid % a.k, b0 = i & ~255u, m = i & 255u;
    device const float * xv = x + (ulong)v * a.k + b0;
    float se = 0.0f, so = 0.0f;
    for (uint t = 0; t < 6; t++) {
        const float xt = xv[(m - t) & 255u];
        se += hy4_lt12_a[2 * t] * xt;
        so += hy4_lt12_a[2 * t + 1] * xt;
    }
    xe[gid] = se;
    xo[gid] = so;
}

// one row's dot over 1536 columns by one SIMD group: lane L takes positions L + 32 i (word i, bit L)
static inline float hy4_lt12_row_dot(device const uint2 * P, device const half * S, threadgroup const float * xe, threadgroup const float * xo, uint lane, uint nw) {
    float acc = 0.0f, blk = 0.0f;
    for (uint i = 0; i < nw; i++) {
        const uint2 w = P[i];
        const uint p = i * 32u + lane;
        blk += (((w.x >> lane) & 1u) ? xe[p] : -xe[p]) + (((w.y >> lane) & 1u) ? xo[p] : -xo[p]);
        if ((i & 7u) == 7u) { acc += (float)S[i >> 3] * blk; blk = 0.0f; }
    }
    return simd_sum(acc);
}

struct hy4_lt12_gus_args {
    uint  rows;        // 1536 (the expert's mid width)
    uint  k;           // 1536 (the latent)
    uint  rows_tg;     // rows a threadgroup covers
    float lim;         // the SwiGLU clamp (0: none)
    ulong exp_bytes;   // 608,256
    ulong plane_bytes; // rows x k / 32 x 8
};

// gate and up of the selected experts with the clamped SwiGLU: grid (row tiles, n_sel); xe / xo of the shared input staged once
kernel void kernel_hy4_lt12_gus(
        constant hy4_lt12_gus_args & a [[buffer(0)]],
        device const uchar * Wg  [[buffer(1)]],
        device const uchar * Wu  [[buffer(2)]],
        device const float * xe  [[buffer(3)]],
        device const float * xo  [[buffer(4)]],
        device const int   * ids [[buffer(5)]],
        device       float * mid [[buffer(6)]],   // [n_sel][rows]
        threadgroup  float * sh  [[threadgroup(0)]],   // [2][k]
        uint2 tg   [[threadgroup_position_in_grid]],
        uint2 tid2 [[thread_position_in_threadgroup]],
        uint2 nt2  [[threads_per_threadgroup]],
        uint  lane [[thread_index_in_simdgroup]],
        uint  sg  [[simdgroup_index_in_threadgroup]],
        uint  nsg [[simdgroups_per_threadgroup]]) {
    const uint tid = tid2.x, nt = nt2.x;
    threadgroup float * se = sh, * so = sh + a.k;
    for (uint i = tid; i < a.k; i += nt) { se[i] = xe[i]; so[i] = xo[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint kslot = tg.y, e = (uint)ids[kslot], nw = a.k / 32u, nb = a.k / 256u;
    device const uchar * gb = Wg + (ulong)e * a.exp_bytes, * ub = Wu + (ulong)e * a.exp_bytes;
    const uint r0 = tg.x * a.rows_tg;
    for (uint r = r0 + sg; r < min(r0 + a.rows_tg, a.rows); r += nsg) {
        const float g = hy4_lt12_row_dot((device const uint2 *)(gb + (ulong)r * nw * 8u), (device const half *)(gb + a.plane_bytes) + (ulong)r * nb, se, so, lane, nw);
        const float u = hy4_lt12_row_dot((device const uint2 *)(ub + (ulong)r * nw * 8u), (device const half *)(ub + a.plane_bytes) + (ulong)r * nb, se, so, lane, nw);
        if (lane == 0) {
            float ga = g, ua = u;
            if (a.lim > 1e-6f) { ga = min(ga, a.lim); ua = clamp(ua, -a.lim, a.lim); }
            mid[(ulong)kslot * a.rows + r] = ga / (1.0f + exp(-ga)) * ua;
        }
    }
}

// the down projection of each selected expert from its own prefiltered mid: grid (row tiles, n_sel) -> out[n_sel][rows]
kernel void kernel_hy4_lt12_down(
        constant hy4_lt12_gus_args & a [[buffer(0)]],
        device const uchar * Wd  [[buffer(1)]],
        device const float * xe  [[buffer(2)]],   // [n_sel][k]
        device const float * xo  [[buffer(3)]],
        device const int   * ids [[buffer(4)]],
        device       float * out [[buffer(5)]],   // [n_sel][rows]
        threadgroup  float * sh  [[threadgroup(0)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint2 tid2 [[thread_position_in_threadgroup]],
        uint2 nt2  [[threads_per_threadgroup]],
        uint  lane [[thread_index_in_simdgroup]],
        uint  sg  [[simdgroup_index_in_threadgroup]],
        uint  nsg [[simdgroups_per_threadgroup]]) {
    const uint tid = tid2.x, nt = nt2.x;
    const uint kslot = tg.y, e = (uint)ids[kslot], nw = a.k / 32u, nb = a.k / 256u;
    threadgroup float * se = sh, * so = sh + a.k;
    for (uint i = tid; i < a.k; i += nt) { se[i] = xe[(ulong)kslot * a.k + i]; so[i] = xo[(ulong)kslot * a.k + i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uchar * db = Wd + (ulong)e * a.exp_bytes;
    const uint r0 = tg.x * a.rows_tg;
    for (uint r = r0 + sg; r < min(r0 + a.rows_tg, a.rows); r += nsg) {
        const float d = hy4_lt12_row_dot((device const uint2 *)(db + (ulong)r * nw * 8u), (device const half *)(db + a.plane_bytes) + (ulong)r * nb, se, so, lane, nw);
        if (lane == 0) out[(ulong)kslot * a.rows + r] = d;
    }
}

// acc[r] = sum_k w[k] out[k][r] (the router's weights, already normalized and scaled), in slot order
kernel void kernel_hy4_wsum(
        constant uint2 & a [[buffer(0)]],      // (rows, n_sel)
        device const float * out [[buffer(1)]],
        device const float * w   [[buffer(2)]],
        device       float * acc [[buffer(3)]],
        uint r [[thread_position_in_grid]]) {
    if (r >= a.x) return;
    float s = 0.0f;
    for (uint k = 0; k < a.y; k++) s += w[k] * out[(ulong)k * a.x + r];
    acc[r] = s;
}

// ---- every head's product in one dispatch (port step 4b; llms 12-07): out[h][r] = W[h][r] . x[h], W a [heads][rows][cols] matrix of
// one of four encodings, x and out strided per head. One SIMD group a row, lanes over the columns; grid (rows / 8, heads). ----
struct hy4_heads_args {
    uint  rows;
    uint  cols;
    uint  x_stride;
    uint  out_stride;
    ulong head_bytes;   // the bytes of one head's rows x cols matrix
    ulong row_bytes;
};

static inline float hy4_heads_dot_q8(device const uchar * row, device const float * x, uint cols, uint lane) {
    float acc = 0.0f;
    for (uint e = lane; e < cols; e += 32u) {
        device const uchar * blk = row + (ulong)(e >> 5) * 34u;
        acc += (float)(*(device const half *)blk) * (float)((device const char *)(blk + 2))[e & 31u] * x[e];
    }
    return simd_sum(acc);
}
static inline float hy4_heads_dot_bf16(device const uchar * row, device const float * x, uint cols, uint lane) {
    float acc = 0.0f;
    device const ushort * w = (device const ushort *)row;
    for (uint e = lane; e < cols; e += 32u) acc += as_type<float>((uint)w[e] << 16) * x[e];
    return simd_sum(acc);
}
static inline float hy4_heads_dot_f16(device const uchar * row, device const float * x, uint cols, uint lane) {
    float acc = 0.0f;
    device const half * w = (device const half *)row;
    for (uint e = lane; e < cols; e += 32u) acc += (float)w[e] * x[e];
    return simd_sum(acc);
}
static inline float hy4_heads_dot_f32(device const uchar * row, device const float * x, uint cols, uint lane) {
    float acc = 0.0f;
    device const float * w = (device const float *)row;
    for (uint e = lane; e < cols; e += 32u) acc += w[e] * x[e];
    return simd_sum(acc);
}

#define HY4_HEADS_KERNEL(NAME, DOT) \
kernel void NAME( \
        constant hy4_heads_args & a [[buffer(0)]], \
        device const uchar * W   [[buffer(1)]], \
        device const float * x   [[buffer(2)]], \
        device       float * out [[buffer(3)]], \
        uint2 tg   [[threadgroup_position_in_grid]], \
        uint  lane [[thread_index_in_simdgroup]], \
        uint  sg   [[simdgroup_index_in_threadgroup]]) { \
    const uint r = tg.x * 8u + sg, h = tg.y; \
    if (r >= a.rows) return; \
    const float d = DOT(W + (ulong)h * a.head_bytes + (ulong)r * a.row_bytes, x + (ulong)h * a.x_stride, a.cols, lane); \
    if (lane == 0) out[(ulong)h * a.out_stride + r] = d; \
}
HY4_HEADS_KERNEL(kernel_hy4_heads_q8, hy4_heads_dot_q8)
HY4_HEADS_KERNEL(kernel_hy4_heads_bf16, hy4_heads_dot_bf16)
HY4_HEADS_KERNEL(kernel_hy4_heads_f16, hy4_heads_dot_f16)
HY4_HEADS_KERNEL(kernel_hy4_heads_f32, hy4_heads_dot_f32)

// the query's rope part of every head copied into the absorbed query and rotated at pos (ds4's tail rope, mode 0, YaRN off:
// theta = pos x base^(-r / n_rot), pairs (r, r + 1)); grid (n_rot / 2, heads)
struct hy4_qrot_args {
    uint  src_stride;   // HK: a head's row in qh
    uint  src_off;      // NOPE
    uint  dst_stride;   // KD: a head's row in qabs
    uint  dst_off;      // KVL
    uint  n_rot;
    uint  pos;
    float base;
};

kernel void kernel_hy4_qrot(
        constant hy4_qrot_args & a [[buffer(0)]],
        device const float * q  [[buffer(1)]],
        device       float * qa [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, h = gid.y;
    if (2u * i >= a.n_rot) return;
    const float inv_ndims = -1.0f / (float)a.n_rot;
    const float theta = (float)a.pos * pow(a.base, inv_ndims * (float)(2u * i));
    const float c = cos(theta), s = sin(theta);
    device const float * src = q + (ulong)h * a.src_stride + a.src_off + 2u * i;
    device       float * dst = qa + (ulong)h * a.dst_stride + a.dst_off + 2u * i;
    const float x0 = src[0], x1 = src[1];
    dst[0] = x0 * c - x1 * s;
    dst[1] = x0 * s + x1 * c;
}

// ---- LT12 experts, coalesced (port step 4b; llms 12-07): half a SIMD group (16 lanes) takes a row, a lane three consecutive words of it,
// so the row's 48 plane words are read in one coalesced wave instead of 48 broadcast loads; a lane walks its words' 32 positions rotated
// by its lane (bank-conflict-free reads of the staged xe / xo); the 16 lanes reduce by shuffles. ----
static inline float hy4_lt12_row_dot16(device const uint2 * P, device const half * S, threadgroup const float * xe, threadgroup const float * xo, uint l16) {
    float acc = 0.0f;
    for (uint j = 0; j < 3; j++) {
        const uint w = l16 * 3u + j;
        const uint2 bits = P[w];
        float s = 0.0f;
        for (uint b0 = 0; b0 < 32; b0++) {
            const uint b = (b0 + l16) & 31u;
            const uint p = w * 32u + b;
            s += (((bits.x >> b) & 1u) ? xe[p] : -xe[p]) + (((bits.y >> b) & 1u) ? xo[p] : -xo[p]);
        }
        acc += (float)S[w >> 3] * s;
    }
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    return acc;
}

// gate / up with the clamped SwiGLU: a SIMD group takes two rows at a time (one a half), 8 groups a threadgroup; grid (rows / rows_tg, n_sel)
kernel void kernel_hy4_lt12_gus2(
        constant hy4_lt12_gus_args & a [[buffer(0)]],
        device const uchar * Wg  [[buffer(1)]],
        device const uchar * Wu  [[buffer(2)]],
        device const float * xe  [[buffer(3)]],
        device const float * xo  [[buffer(4)]],
        device const int   * ids [[buffer(5)]],
        device       float * mid [[buffer(6)]],
        threadgroup  float * sh  [[threadgroup(0)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint2 tid2 [[thread_position_in_threadgroup]],
        uint2 nt2  [[threads_per_threadgroup]],
        uint  lane [[thread_index_in_simdgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]],
        uint  nsg  [[simdgroups_per_threadgroup]]) {
    const uint tid = tid2.x, nt = nt2.x;
    threadgroup float * se = sh, * so = sh + a.k;
    for (uint i = tid; i < a.k; i += nt) { se[i] = xe[i]; so[i] = xo[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint kslot = tg.y, e = (uint)ids[kslot], nw = a.k / 32u, nb = a.k / 256u, half_ = lane >> 4, l16 = lane & 15u;
    device const uchar * gb = Wg + (ulong)e * a.exp_bytes, * ub = Wu + (ulong)e * a.exp_bytes;
    const uint r0 = tg.x * a.rows_tg;
    for (uint r = r0 + sg * 2u + half_; r < min(r0 + a.rows_tg, a.rows); r += nsg * 2u) {
        const float g = hy4_lt12_row_dot16((device const uint2 *)(gb + (ulong)r * nw * 8u), (device const half *)(gb + a.plane_bytes) + (ulong)r * nb, se, so, l16);
        const float u = hy4_lt12_row_dot16((device const uint2 *)(ub + (ulong)r * nw * 8u), (device const half *)(ub + a.plane_bytes) + (ulong)r * nb, se, so, l16);
        if (l16 == 0) {
            float ga = g, ua = u;
            if (a.lim > 1e-6f) { ga = min(ga, a.lim); ua = clamp(ua, -a.lim, a.lim); }
            mid[(ulong)kslot * a.rows + r] = ga / (1.0f + exp(-ga)) * ua;
        }
    }
}

kernel void kernel_hy4_lt12_down2(
        constant hy4_lt12_gus_args & a [[buffer(0)]],
        device const uchar * Wd  [[buffer(1)]],
        device const float * xe  [[buffer(2)]],
        device const float * xo  [[buffer(3)]],
        device const int   * ids [[buffer(4)]],
        device       float * out [[buffer(5)]],
        threadgroup  float * sh  [[threadgroup(0)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint2 tid2 [[thread_position_in_threadgroup]],
        uint2 nt2  [[threads_per_threadgroup]],
        uint  lane [[thread_index_in_simdgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]],
        uint  nsg  [[simdgroups_per_threadgroup]]) {
    const uint tid = tid2.x, nt = nt2.x;
    const uint kslot = tg.y, e = (uint)ids[kslot], nw = a.k / 32u, nb = a.k / 256u, half_ = lane >> 4, l16 = lane & 15u;
    threadgroup float * se = sh, * so = sh + a.k;
    for (uint i = tid; i < a.k; i += nt) { se[i] = xe[(ulong)kslot * a.k + i]; so[i] = xo[(ulong)kslot * a.k + i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uchar * db = Wd + (ulong)e * a.exp_bytes;
    const uint r0 = tg.x * a.rows_tg;
    for (uint r = r0 + sg * 2u + half_; r < min(r0 + a.rows_tg, a.rows); r += nsg * 2u) {
        const float d = hy4_lt12_row_dot16((device const uint2 *)(db + (ulong)r * nw * 8u), (device const half *)(db + a.plane_bytes) + (ulong)r * nb, se, so, l16);
        if (l16 == 0) out[(ulong)kslot * a.rows + r] = d;
    }
}

// ---- a one-row Q8_0 matvec for the decode pass (port step 4b; llms 12-07): a SIMD group takes 4 rows, a lane the blocks lane, lane + 32, ...
// of the input (a block: f16 scale, 32 int8); each lane's 32 inputs of a block are loaded once and serve the 4 rows; 8 groups a threadgroup.
struct hy4_q8mv_args {
    uint in_dim;
    uint out_dim;
};

kernel void kernel_hy4_q8_mv(
        constant hy4_q8mv_args & a [[buffer(0)]],
        device const uchar * W   [[buffer(1)]],
        device const float * x   [[buffer(2)]],
        device       float * out [[buffer(3)]],
        uint  tg   [[threadgroup_position_in_grid]],
        uint  lane [[thread_index_in_simdgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint nb = a.in_dim / 32u, r0 = (tg * 8u + sg) * 4u;
    if (r0 >= a.out_dim) return;
    const ulong row_bytes = (ulong)nb * 34u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = lane; b < nb; b += 32u) {
        device const float4 * xv = (device const float4 *)(x + (ulong)b * 32u);
        float4 xs[8];
        for (uint i = 0; i < 8; i++) xs[i] = xv[i];
        for (uint r = 0; r < 4; r++) {
            if (r0 + r >= a.out_dim) break;
            device const uchar * blk = W + (ulong)(r0 + r) * row_bytes + (ulong)b * 34u;
            const float d = (float)(*(device const half *)blk);
            device const char * q = (device const char *)(blk + 2);
            float s = 0.0f;
            for (uint i = 0; i < 8; i++) {
                const float4 qv = float4((float)q[4 * i], (float)q[4 * i + 1], (float)q[4 * i + 2], (float)q[4 * i + 3]);
                s += dot(qv, xs[i]);
            }
            acc[r] += d * s;
        }
    }
    for (uint r = 0; r < 4; r++) {
        const float v = simd_sum(acc[r]);
        if (lane == 0 && r0 + r < a.out_dim) out[r0 + r] = v;
    }
}

// ---- the hyper-connection pre-mix in ONE dispatch (port step 4b; llms 12-07): flat = rmsnorm(x) over all streams, mix = fn . flat
// (m = 2 hc outputs, hc for the head), the split (pre / post weights, comb = I), cur = sum_i pre_i x_i, nrm = rmsnorm(cur) x w. It replaces
// five dispatches (rms_norm_plain, matmul_f32, hc_split, hc_weighted_sum, rms_norm_weight). One threadgroup of up to 1,024 threads.
struct hy4_hc_pre_args {
    uint  n_embd;
    uint  n_hc;
    float rms_eps;
    float hc_eps;
    float magnitude;
    uint  has_post;
};

kernel void kernel_hy4_hc_pre(
        constant hy4_hc_pre_args & a [[buffer(0)]],
        device const float * x     [[buffer(1)]],   // [hc][n]
        device const float * fn    [[buffer(2)]],   // [m][hc n]
        device const float * scale [[buffer(3)]],   // [2] (or [1] for the head)
        device const float * base  [[buffer(4)]],   // [m]
        device const float * normw [[buffer(5)]],   // [n]
        device       float * split [[buffer(6)]],   // [2 hc + hc hc]
        device       float * nrm   [[buffer(7)]],   // [n]
        threadgroup  float * red   [[threadgroup(0)]],   // [32 x 9 + 16]
        threadgroup  float * curs  [[threadgroup(1)]],   // [n]
        uint tid  [[thread_position_in_threadgroup]],
        uint nt   [[threads_per_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]],
        uint nsg  [[simdgroups_per_threadgroup]]) {
    const uint n = a.n_embd, hc = a.n_hc, N = hc * n, m = a.has_post ? 2u * hc : hc;
    threadgroup float * mixv = red + 32u * 9u;   // [8]: the mix, then [8 + i] the pre weights
    // 1. the flat norm's scale
    float ss = 0.0f;
    for (uint i = tid; i < N; i += nt) { const float v = x[i]; ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float t = 0.0f; for (uint s = 0; s < nsg; s++) t += red[s]; red[32u * 9u - 1u] = 1.0f / sqrt(t / (float)N + a.rms_eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = red[32u * 9u - 1u];
    // 2. the mix: m dot products over the flat streams
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = tid; i < N; i += nt) {
        const float f = x[i] * inv;
        for (uint j = 0; j < m; j++) acc[j] += fn[(ulong)j * N + i] * f;
    }
    for (uint j = 0; j < m; j++) {
        const float s = simd_sum(acc[j]);
        if (lane == 0) red[sg * 8u + j] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < m) { float t = 0.0f; for (uint s = 0; s < nsg; s++) t += red[s * 8u + tid]; mixv[tid] = t; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 3. the split: pre, post, comb = I
    if (tid < hc) {
        const float pre = 1.0f / (1.0f + exp(-(mixv[tid] * scale[0] + base[tid]))) + a.hc_eps;
        split[tid] = pre;
        split[hc + tid] = a.has_post ? 1.0f / (1.0f + exp(-(mixv[hc + tid] * scale[1] + base[hc + tid]))) * a.magnitude + a.hc_eps : 0.0f;
        for (uint j = 0; j < hc; j++) split[2u * hc + tid * hc + j] = tid == j ? 1.0f : 0.0f;
        mixv[8u + tid] = pre;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 4. cur = sum_i pre_i x_i, and its norm
    float ss2 = 0.0f;
    for (uint d = tid; d < n; d += nt) {
        float c = 0.0f;
        for (uint i = 0; i < hc; i++) c += mixv[8u + i] * x[(ulong)i * n + d];
        curs[d] = c;
        ss2 += c * c;
    }
    ss2 = simd_sum(ss2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) red[sg] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float t = 0.0f; for (uint s = 0; s < nsg; s++) t += red[s]; red[32u * 9u - 2u] = 1.0f / sqrt(t / (float)n + a.rms_eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv2 = red[32u * 9u - 2u];
    for (uint d = tid; d < n; d += nt) nrm[d] = curs[d] * inv2 * normw[d];
}

// ==== THE MULTI-ROW PASS (port step 4c; llms 12-07): n consecutive rows (positions p0 .. p0 + n - 1) in one buffer, causal ====

// the split of every row: grid (hc, rows); mix [rows][m], out [rows][2 hc + hc hc]
struct hy4_hc_split_rows_args {
    uint  n_hc;
    float eps;
    float magnitude;
    uint  has_post;
    uint  mix_stride;
};
kernel void kernel_hy4_hc_split_rows(
        constant hy4_hc_split_rows_args & a [[buffer(0)]],
        device const float * mix   [[buffer(1)]],
        device const float * scale [[buffer(2)]],
        device const float * base  [[buffer(3)]],
        device       float * out   [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint hc = a.n_hc, i = gid.x, r = gid.y;
    if (i >= hc) return;
    device const float * mx = mix + (ulong)r * a.mix_stride;
    device float * o = out + (ulong)r * (2u * hc + hc * hc);
    o[i] = 1.0f / (1.0f + exp(-(mx[i] * scale[0] + base[i]))) + a.eps;
    o[hc + i] = a.has_post ? 1.0f / (1.0f + exp(-(mx[hc + i] * scale[1] + base[hc + i]))) * a.magnitude + a.eps : 0.0f;
    for (uint j = 0; j < hc; j++) o[2u * hc + i * hc + j] = i == j ? 1.0f : 0.0f;
}

// cur[r][d] = sum_i pre[r][i] x[r][i][d]: grid (n, rows)
struct hy4_hc_rows_args {
    uint n_embd;
    uint n_hc;
};
kernel void kernel_hy4_hc_wsum_rows(
        constant hy4_hc_rows_args & a [[buffer(0)]],
        device const float * x     [[buffer(1)]],   // [rows][hc][n]
        device const float * split [[buffer(2)]],   // [rows][2 hc + hc hc]
        device       float * cur   [[buffer(3)]],   // [rows][n]
        uint2 gid [[thread_position_in_grid]]) {
    const uint n = a.n_embd, hc = a.n_hc, d = gid.x, r = gid.y;
    if (d >= n) return;
    device const float * s = split + (ulong)r * (2u * hc + hc * hc);
    device const float * xr = x + (ulong)r * hc * n;
    float c = 0.0f;
    for (uint i = 0; i < hc; i++) c += s[i] * xr[(ulong)i * n + d];
    cur[(ulong)r * n + d] = c;
}

// x_new[r][i][d] = post[r][i] blk[r][d] + sum_j comb[r][i][j] x[r][j][d] (Hy4: comb = I): grid (n, hc, rows)
kernel void kernel_hy4_hc_expand_rows(
        constant hy4_hc_rows_args & a [[buffer(0)]],
        device const float * blk   [[buffer(1)]],   // [rows][n]
        device const float * x     [[buffer(2)]],   // [rows][hc][n]
        device const float * split [[buffer(3)]],
        device       float * xo    [[buffer(4)]],   // [rows][hc][n]
        uint3 gid [[thread_position_in_grid]]) {
    const uint n = a.n_embd, hc = a.n_hc, d = gid.x, i = gid.y, r = gid.z;
    if (d >= n || i >= hc) return;
    device const float * s = split + (ulong)r * (2u * hc + hc * hc);
    device const float * xr = x + (ulong)r * hc * n;
    float v = s[hc + i] * blk[(ulong)r * n + d];
    for (uint j = 0; j < hc; j++) v += s[2u * hc + i * hc + j] * xr[(ulong)j * n + d];
    xo[((ulong)r * hc + i) * n + d] = v;
}

// every head's product for every row: grid (rows_out / 8, heads, n); x / out advance by their row strides
struct hy4_heads_rows_args {
    uint  rows;
    uint  cols;
    uint  x_stride;
    uint  out_stride;
    ulong head_bytes;
    ulong row_bytes;
    uint  x_row_stride;
    uint  out_row_stride;
    uint  n_rows;      // kernel_hy4_heads_rows_q8m: the query rows done by every SIMD group (1-8); the other kernels ignore it
    uint  pad_;
};
#define HY4_HEADS_ROWS_KERNEL(NAME, DOT) \
kernel void NAME( \
        constant hy4_heads_rows_args & a [[buffer(0)]], \
        device const uchar * W   [[buffer(1)]], \
        device const float * x   [[buffer(2)]], \
        device       float * out [[buffer(3)]], \
        uint3 tg   [[threadgroup_position_in_grid]], \
        uint  lane [[thread_index_in_simdgroup]], \
        uint  sg   [[simdgroup_index_in_threadgroup]]) { \
    const uint r = tg.x * 8u + sg, h = tg.y, t = tg.z; \
    if (r >= a.rows) return; \
    const float d = DOT(W + (ulong)h * a.head_bytes + (ulong)r * a.row_bytes, x + (ulong)t * a.x_row_stride + (ulong)h * a.x_stride, a.cols, lane); \
    if (lane == 0) out[(ulong)t * a.out_row_stride + (ulong)h * a.out_stride + r] = d; \
}
HY4_HEADS_ROWS_KERNEL(kernel_hy4_heads_rows_q8, hy4_heads_dot_q8)
HY4_HEADS_ROWS_KERNEL(kernel_hy4_heads_rows_bf16, hy4_heads_dot_bf16)
HY4_HEADS_ROWS_KERNEL(kernel_hy4_heads_rows_f16, hy4_heads_dot_f16)
HY4_HEADS_ROWS_KERNEL(kernel_hy4_heads_rows_f32, hy4_heads_dot_f32)

// kernel_hy4_heads_rows_q8b_<NB> (llms 12-08, HY4_HEADS_B): every head's Q8_0 product for NB = 1-8 query rows in ONE pass over the weights -- the
// one-row kernel's structure (a SIMD group an output row, lanes strided over the columns, simd_sum) with the row count a compile-time constant, so
// a weight is decoded once and applied to every row from registers. Each row's accumulator sees the same sequence as hy4_heads_dot_q8's
// (w = scale x code, acc += w * x), so the rows do not depend on NB. Grid (rows / 8, heads, 1), 256 threads.
template <uint NB>
kernel void kernel_hy4_heads_rows_q8b(
        constant hy4_heads_rows_args & a [[buffer(0)]],
        device const uchar * W   [[buffer(1)]],
        device const float * x   [[buffer(2)]],
        device       float * out [[buffer(3)]],
        uint3 tg   [[threadgroup_position_in_grid]],
        uint  lane [[thread_index_in_simdgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint r = tg.x * 8u + sg, h = tg.y;
    if (r >= a.rows) return;
    device const uchar * row = W + (ulong)h * a.head_bytes + (ulong)r * a.row_bytes;
    device const float * xh = x + (ulong)h * a.x_stride;
    float acc[NB];
    for (uint t = 0; t < NB; t++) acc[t] = 0.0f;
    for (uint e = lane; e < a.cols; e += 32u) {
        device const uchar * blk = row + (ulong)(e >> 5) * 34u;
        const float w = (float)(*(device const half *)blk) * (float)((device const char *)(blk + 2))[e & 31u];
        for (uint t = 0; t < NB; t++) acc[t] += w * xh[(ulong)t * a.x_row_stride + e];
    }
    for (uint t = 0; t < NB; t++) {
        const float s = simd_sum(acc[t]);
        if (lane == 0) out[(ulong)t * a.out_row_stride + (ulong)h * a.out_stride + r] = s;
    }
}
typedef decltype(kernel_hy4_heads_rows_q8b<1>) hy4_heads_rows_q8b_t;
template [[host_name("kernel_hy4_heads_rows_q8b_1")]] kernel hy4_heads_rows_q8b_t kernel_hy4_heads_rows_q8b<1>;
template [[host_name("kernel_hy4_heads_rows_q8b_2")]] kernel hy4_heads_rows_q8b_t kernel_hy4_heads_rows_q8b<2>;
template [[host_name("kernel_hy4_heads_rows_q8b_3")]] kernel hy4_heads_rows_q8b_t kernel_hy4_heads_rows_q8b<3>;
template [[host_name("kernel_hy4_heads_rows_q8b_4")]] kernel hy4_heads_rows_q8b_t kernel_hy4_heads_rows_q8b<4>;
template [[host_name("kernel_hy4_heads_rows_q8b_5")]] kernel hy4_heads_rows_q8b_t kernel_hy4_heads_rows_q8b<5>;
template [[host_name("kernel_hy4_heads_rows_q8b_6")]] kernel hy4_heads_rows_q8b_t kernel_hy4_heads_rows_q8b<6>;
template [[host_name("kernel_hy4_heads_rows_q8b_7")]] kernel hy4_heads_rows_q8b_t kernel_hy4_heads_rows_q8b<7>;
template [[host_name("kernel_hy4_heads_rows_q8b_8")]] kernel hy4_heads_rows_q8b_t kernel_hy4_heads_rows_q8b<8>;

// the query rope part of every head of every row, row t at pos0 + t: grid (n_rot / 2, heads, rows)
struct hy4_qrot_rows_args {
    uint  src_stride;
    uint  src_off;
    uint  dst_stride;
    uint  dst_off;
    uint  n_rot;
    uint  pos0;
    float base;
    uint  src_row_stride;
    uint  dst_row_stride;
};
kernel void kernel_hy4_qrot_rows(
        constant hy4_qrot_rows_args & a [[buffer(0)]],
        device const float * q  [[buffer(1)]],
        device       float * qa [[buffer(2)]],
        uint3 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, h = gid.y, t = gid.z;
    if (2u * i >= a.n_rot) return;
    const float inv_ndims = -1.0f / (float)a.n_rot;
    const float theta = (float)(a.pos0 + t) * pow(a.base, inv_ndims * (float)(2u * i));
    const float c = cos(theta), s = sin(theta);
    device const float * src = q + (ulong)t * a.src_row_stride + (ulong)h * a.src_stride + a.src_off + 2u * i;
    device       float * dst = qa + (ulong)t * a.dst_row_stride + (ulong)h * a.dst_stride + a.dst_off + 2u * i;
    const float x0 = src[0], x1 = src[1];
    dst[0] = x0 * c - x1 * s;
    dst[1] = x0 * s + x1 * c;
}

// the attention core of n query rows, row t at pos0 + t, causal: rows first_t .. pos0 + t of the cache, first_t = 0, or the
// window's start (pos0 + t + 1 - window, at least 0) when window > 0, or the row list rows[t][0 .. n_rows_t) when use_rows
// (n_rows_t in rows_n[t]); one threadgroup a (head, row)
struct hy4_mla_rows_args {
    uint  n_head;
    uint  kd;
    uint  vd;
    uint  pos0;
    uint  window;
    float scale;
    uint  use_rows;
    uint  rows_stride;
    uint  q_row_stride;
    uint  out_row_stride;
};
kernel void kernel_hy4_mla_sink_attn_rows(
        constant hy4_mla_rows_args & a [[buffer(0)]],
        device const float * q      [[buffer(1)]],
        device const float * kc     [[buffer(2)]],
        device const float * sinks  [[buffer(3)]],
        device       float * out    [[buffer(4)]],
        device const int   * rows   [[buffer(5)]],
        device const int   * rows_n [[buffer(6)]],
        threadgroup  float * sc     [[threadgroup(0)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint2 tid2 [[thread_position_in_threadgroup]],
        uint2 nt2  [[threads_per_threadgroup]]) {
    const uint tid = tid2.x, nt = nt2.x;
    const uint h = tg.x, t = tg.y, last = a.pos0 + t;
    uint first = 0, nr;
    if (a.use_rows) nr = (uint)rows_n[t];
    else {
        if (a.window > 0 && last + 1 > a.window) first = last + 1 - a.window;
        nr = last - first + 1;
    }
    device const int * rl = rows + (ulong)t * a.rows_stride;
    threadgroup float inv_sum;
    device const float * qh = q + (ulong)t * a.q_row_stride + (ulong)h * a.kd;
    for (uint r = tid; r < nr; r += nt) {
        device const float * kr = kc + (ulong)(a.use_rows ? (uint)rl[r] : first + r) * a.kd;
        float s = 0.0f;
        for (uint d = 0; d < a.kd; d++) s += qh[d] * kr[d];
        sc[r] = s * a.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mx = sinks[h];
        for (uint r = 0; r < nr; r++) mx = max(mx, sc[r]);
        float sum = exp(sinks[h] - mx);
        for (uint r = 0; r < nr; r++) { const float e = exp(sc[r] - mx); sc[r] = e; sum += e; }
        inv_sum = 1.0f / sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < a.vd; d += nt) {
        float acc = 0.0f;
        for (uint r = 0; r < nr; r++) acc += sc[r] * kc[(ulong)(a.use_rows ? (uint)rl[r] : first + r) * a.kd + d];
        out[(ulong)t * a.out_row_stride + (ulong)h * a.vd + d] = acc * inv_sum;
    }
}

// LT12 gate / up for n rows: slot k's input is row k / n_used (xe / xo hold one prefiltered row each); otherwise kernel_hy4_lt12_gus2
kernel void kernel_hy4_lt12_gus2_rows(
        constant hy4_lt12_gus_args & a [[buffer(0)]],
        device const uchar * Wg  [[buffer(1)]],
        device const uchar * Wu  [[buffer(2)]],
        device const float * xe  [[buffer(3)]],
        device const float * xo  [[buffer(4)]],
        device const int   * ids [[buffer(5)]],
        device       float * mid [[buffer(6)]],
        constant uint & n_used   [[buffer(7)]],
        threadgroup  float * sh  [[threadgroup(0)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint2 tid2 [[thread_position_in_threadgroup]],
        uint2 nt2  [[threads_per_threadgroup]],
        uint  lane [[thread_index_in_simdgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]],
        uint  nsg  [[simdgroups_per_threadgroup]]) {
    const uint tid = tid2.x, nt = nt2.x;
    const uint kslot = tg.y, row = kslot / n_used;
    threadgroup float * se = sh, * so = sh + a.k;
    for (uint i = tid; i < a.k; i += nt) { se[i] = xe[(ulong)row * a.k + i]; so[i] = xo[(ulong)row * a.k + i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = (uint)ids[kslot], nw = a.k / 32u, nb = a.k / 256u, half_ = lane >> 4, l16 = lane & 15u;
    device const uchar * gb = Wg + (ulong)e * a.exp_bytes, * ub = Wu + (ulong)e * a.exp_bytes;
    const uint r0 = tg.x * a.rows_tg;
    for (uint r = r0 + sg * 2u + half_; r < min(r0 + a.rows_tg, a.rows); r += nsg * 2u) {
        const float g = hy4_lt12_row_dot16((device const uint2 *)(gb + (ulong)r * nw * 8u), (device const half *)(gb + a.plane_bytes) + (ulong)r * nb, se, so, l16);
        const float u = hy4_lt12_row_dot16((device const uint2 *)(ub + (ulong)r * nw * 8u), (device const half *)(ub + a.plane_bytes) + (ulong)r * nb, se, so, l16);
        if (l16 == 0) {
            float ga = g, ua = u;
            if (a.lim > 1e-6f) { ga = min(ga, a.lim); ua = clamp(ua, -a.lim, a.lim); }
            mid[(ulong)kslot * a.rows + r] = ga / (1.0f + exp(-ga)) * ua;
        }
    }
}

// acc[t][r] = sum_k w[t][k] out[t n_used + k][r]: grid (rows, n)
kernel void kernel_hy4_wsum_rows(
        constant uint2 & a [[buffer(0)]],      // (rows, n_used)
        device const float * out [[buffer(1)]],
        device const float * w   [[buffer(2)]],
        device       float * acc [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint r = gid.x, t = gid.y;
    if (r >= a.x) return;
    float s = 0.0f;
    for (uint k = 0; k < a.y; k++) s += w[t * a.y + k] * out[((ulong)t * a.y + k) * a.x + r];
    acc[(ulong)t * a.x + r] = s;
}

// ---- LT12 experts, third form (port step 4b; llms 12-07): a lane is a bit position inside a plane word, so a word's staged xe / xo
// values sit one per lane (conflict-free) and serve every row the SIMD group carries; a group carries R rows at once -- 8 independent
// plane-word loads an iteration (broadcast across the lanes) instead of one serial chain; block sums times the f16 scale per block,
// one simd_sum a row at the end. ----
#define HY4_LT12_R 4
kernel void kernel_hy4_lt12_gus3(
        constant hy4_lt12_gus_args & a [[buffer(0)]],
        device const uchar * Wg  [[buffer(1)]],
        device const uchar * Wu  [[buffer(2)]],
        device const float * xe  [[buffer(3)]],
        device const float * xo  [[buffer(4)]],
        device const int   * ids [[buffer(5)]],
        device       float * mid [[buffer(6)]],
        constant uint & n_used   [[buffer(7)]],
        threadgroup  float * sh  [[threadgroup(0)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint2 tid2 [[thread_position_in_threadgroup]],
        uint2 nt2  [[threads_per_threadgroup]],
        uint  lane [[thread_index_in_simdgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]],
        uint  nsg  [[simdgroups_per_threadgroup]]) {
    const uint tid = tid2.x, nt = nt2.x;
    const uint kslot = tg.y, row_in = n_used ? kslot / n_used : 0u;
    threadgroup float * se = sh, * so = sh + a.k;
    for (uint i = tid; i < a.k; i += nt) { se[i] = xe[(ulong)row_in * a.k + i]; so[i] = xo[(ulong)row_in * a.k + i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = (uint)ids[kslot], nw = a.k / 32u, nb = a.k / 256u;
    device const uchar * gb = Wg + (ulong)e * a.exp_bytes, * ub = Wu + (ulong)e * a.exp_bytes;
    for (uint r0 = tg.x * a.rows_tg + sg * HY4_LT12_R; r0 < min((tg.x + 1u) * a.rows_tg, a.rows); r0 += nsg * HY4_LT12_R) {
        device const uint2 * pg[HY4_LT12_R], * pu[HY4_LT12_R];
        device const half * sgp[HY4_LT12_R], * sup[HY4_LT12_R];
        float ag[HY4_LT12_R], au[HY4_LT12_R], bg[HY4_LT12_R], bu[HY4_LT12_R];
        for (uint j = 0; j < HY4_LT12_R; j++) {
            const uint r = min(r0 + j, a.rows - 1u);
            pg[j] = (device const uint2 *)(gb + (ulong)r * nw * 8u);
            pu[j] = (device const uint2 *)(ub + (ulong)r * nw * 8u);
            sgp[j] = (device const half *)(gb + a.plane_bytes) + (ulong)r * nb;
            sup[j] = (device const half *)(ub + a.plane_bytes) + (ulong)r * nb;
            ag[j] = au[j] = bg[j] = bu[j] = 0.0f;
        }
        for (uint w = 0; w < nw; w++) {
            const float ve = se[w * 32u + lane], vo = so[w * 32u + lane];
            for (uint j = 0; j < HY4_LT12_R; j++) {
                const uint2 g2 = pg[j][w], u2 = pu[j][w];
                bg[j] += (((g2.x >> lane) & 1u) ? ve : -ve) + (((g2.y >> lane) & 1u) ? vo : -vo);
                bu[j] += (((u2.x >> lane) & 1u) ? ve : -ve) + (((u2.y >> lane) & 1u) ? vo : -vo);
            }
            if ((w & 7u) == 7u) {
                for (uint j = 0; j < HY4_LT12_R; j++) {
                    ag[j] += (float)sgp[j][w >> 3] * bg[j];
                    au[j] += (float)sup[j][w >> 3] * bu[j];
                    bg[j] = bu[j] = 0.0f;
                }
            }
        }
        for (uint j = 0; j < HY4_LT12_R; j++) {
            float g = simd_sum(ag[j]), u = simd_sum(au[j]);
            if (lane == 0 && r0 + j < min((tg.x + 1u) * a.rows_tg, a.rows)) {
                if (a.lim > 1e-6f) { g = min(g, a.lim); u = clamp(u, -a.lim, a.lim); }
                mid[(ulong)kslot * a.rows + r0 + j] = g / (1.0f + exp(-g)) * u;
            }
        }
    }
}

#define HY4_LT12_RD 8
kernel void kernel_hy4_lt12_down3(
        constant hy4_lt12_gus_args & a [[buffer(0)]],
        device const uchar * Wd  [[buffer(1)]],
        device const float * xe  [[buffer(2)]],
        device const float * xo  [[buffer(3)]],
        device const int   * ids [[buffer(4)]],
        device       float * out [[buffer(5)]],
        threadgroup  float * sh  [[threadgroup(0)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint2 tid2 [[thread_position_in_threadgroup]],
        uint2 nt2  [[threads_per_threadgroup]],
        uint  lane [[thread_index_in_simdgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]],
        uint  nsg  [[simdgroups_per_threadgroup]]) {
    const uint tid = tid2.x, nt = nt2.x;
    const uint kslot = tg.y, e = (uint)ids[kslot], nw = a.k / 32u, nb = a.k / 256u;
    threadgroup float * se = sh, * so = sh + a.k;
    for (uint i = tid; i < a.k; i += nt) { se[i] = xe[(ulong)kslot * a.k + i]; so[i] = xo[(ulong)kslot * a.k + i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uchar * db = Wd + (ulong)e * a.exp_bytes;
    for (uint r0 = tg.x * a.rows_tg + sg * HY4_LT12_RD; r0 < min((tg.x + 1u) * a.rows_tg, a.rows); r0 += nsg * HY4_LT12_RD) {
        device const uint2 * pd[HY4_LT12_RD];
        device const half * sd[HY4_LT12_RD];
        float ad[HY4_LT12_RD], bd[HY4_LT12_RD];
        for (uint j = 0; j < HY4_LT12_RD; j++) {
            const uint r = min(r0 + j, a.rows - 1u);
            pd[j] = (device const uint2 *)(db + (ulong)r * nw * 8u);
            sd[j] = (device const half *)(db + a.plane_bytes) + (ulong)r * nb;
            ad[j] = bd[j] = 0.0f;
        }
        for (uint w = 0; w < nw; w++) {
            const float ve = se[w * 32u + lane], vo = so[w * 32u + lane];
            for (uint j = 0; j < HY4_LT12_RD; j++) {
                const uint2 d2 = pd[j][w];
                bd[j] += (((d2.x >> lane) & 1u) ? ve : -ve) + (((d2.y >> lane) & 1u) ? vo : -vo);
            }
            if ((w & 7u) == 7u) {
                for (uint j = 0; j < HY4_LT12_RD; j++) { ad[j] += (float)sd[j][w >> 3] * bd[j]; bd[j] = 0.0f; }
            }
        }
        for (uint j = 0; j < HY4_LT12_RD; j++) {
            const float d = simd_sum(ad[j]);
            if (lane == 0 && r0 + j < min((tg.x + 1u) * a.rows_tg, a.rows)) out[(ulong)kslot * a.rows + r0 + j] = d;
        }
    }
}

// Flash decode for Hy4's absorbed MLA with the per-head sink (replaces kernel_hy4_mla_sink_attn{,_rows} when HY4_FD, the
// default): one shared key row of kd = 576 floats (the 512 latent, then the 64 roped) a cache row, the values the latent.
// kernel_hy4_fd_part: grid (n_head / 8, n_blocks, n_query); a threadgroup is 8 SIMD groups, one head each, sharing the key
// rows of one block of one query row staged 8 at a time; online softmax; partial (o[vd], M, S) per (query, block, head).
// kernel_hy4_fd_reduce: grid (n_head, n_query); the sink joins the max and the denominator, as in hy4.c attention().
// The rows of query row t: rows[t][0 .. rows_n[t]) (rows_n_fixed when nonzero) when use_rows, else first .. pos0 + t with
// first = 0, or the window's start (pos0 + t + 1 - window, at least 0) when window > 0 -- kernel_hy4_mla_sink_attn_rows's rule.
struct hy4_fd_args {
    uint  n_head;
    uint  kd;
    uint  vd;
    uint  pos0;
    uint  window;
    uint  use_rows;
    uint  rows_stride;
    uint  rows_n_fixed;
    uint  q_row_stride;
    uint  out_row_stride;
    uint  block_rows;
    uint  n_blocks;
    float scale;
};

static inline void hy4_fd_range(constant hy4_fd_args & a, device const int * rows_n, uint t, thread uint & first, thread uint & nr) {
    const uint last = a.pos0 + t;
    first = 0;
    if (a.use_rows) nr = a.rows_n_fixed ? a.rows_n_fixed : (uint)rows_n[t];
    else {
        if (a.window > 0 && last + 1 > a.window) first = last + 1 - a.window;
        nr = last - first + 1;
    }
}

kernel void kernel_hy4_fd_part(
        constant hy4_fd_args & a [[buffer(0)]],
        device const float * q      [[buffer(1)]],
        device const float * kc     [[buffer(2)]],
        device const int   * rows   [[buffer(3)]],
        device const int   * rows_n [[buffer(4)]],
        device       float * po     [[buffer(5)]],
        device       float * pms    [[buffer(6)]],
        threadgroup  float4 * stage [[threadgroup(0)]],
        uint3  tg    [[threadgroup_position_in_grid]],
        ushort tid_u [[thread_index_in_threadgroup]],
        ushort lane_u [[thread_index_in_simdgroup]],
        ushort sg_u  [[simdgroup_index_in_threadgroup]]) {
    constexpr uint SR = 8u;
    const uint tid = (uint)tid_u, lane = (uint)lane_u;
    const uint head = tg.x * 8u + (uint)sg_u, block = tg.y, t = tg.z;
    const bool vh = head < a.n_head;
    uint first, nr;
    hy4_fd_range(a, rows_n, t, first, nr);
    const uint kv4 = a.kd >> 2, lat4 = a.vd >> 2, rope4 = kv4 - lat4;
    /* the block's rows from THIS query row's own range only (batch-shape-exact: a verify row rounds as a one-row decode does);
     * a.block_rows > 0 forces a constant */
    const uint br = a.block_rows ? a.block_rows : max(16u, (((nr + 31u) / 32u) + 7u) & ~7u);
    const uint b0 = block * br, b1 = min(nr, b0 + br);
    device const int * rl = rows + (ulong)t * a.rows_stride;
    device const float4 * q4 = (device const float4 *)(q + (ulong)t * a.q_row_stride + (ulong)(vh ? head : 0u) * a.kd);
    const float4 q0 = q4[lane], q1 = q4[lane + 32u], q2 = q4[lane + 64u], q3 = q4[lane + 96u];
    const float4 qr = lane < rope4 ? q4[lat4 + lane] : float4(0.0f);
    float M = -FLT_MAX / 2.0f, S = 0.0f;
    float4 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint base = b0; base < b1; base += SR) {
        const uint n_st = min(SR, b1 - base);
        for (uint off = tid; off < n_st * kv4; off += 256u) {
            const uint rr = off / kv4, vv = off - rr * kv4;
            const uint row = a.use_rows ? (uint)rl[base + rr] : first + base + rr;
            stage[off] = ((device const float4 *)(kc + (ulong)row * a.kd))[vv];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rr = 0; rr < n_st; rr++) {
            threadgroup const float4 * kr = stage + rr * kv4;
            const float4 k0 = kr[lane], k1 = kr[lane + 32u], k2 = kr[lane + 64u], k3 = kr[lane + 96u];
            float part = dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3);
            if (lane < rope4) part += dot(qr, kr[lat4 + lane]);
            const float s = simd_sum(part) * a.scale;
            const float nm = max(M, s), os = exp(M - nm), rs = exp(s - nm);
            o0 = o0 * os + k0 * rs;
            o1 = o1 * os + k1 * rs;
            o2 = o2 * os + k2 * rs;
            o3 = o3 * os + k3 * rs;
            S = S * os + rs;
            M = nm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (vh) {
        const ulong slot = ((ulong)t * a.n_blocks + block) * a.n_head + head;
        device float4 * out4 = (device float4 *)(po + slot * a.vd);
        out4[lane] = o0;
        out4[lane + 32u] = o1;
        out4[lane + 64u] = o2;
        out4[lane + 96u] = o3;
        if (lane == 0u) { pms[slot * 2u] = M; pms[slot * 2u + 1u] = S; }
    }
}

kernel void kernel_hy4_fd_reduce(
        constant hy4_fd_args & a [[buffer(0)]],
        device const float * po    [[buffer(1)]],
        device const float * pms   [[buffer(2)]],
        device const float * sinks [[buffer(3)]],
        device       float * out   [[buffer(4)]],
        threadgroup  float * wsc   [[threadgroup(0)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]],
        uint2 nt2 [[threads_per_threadgroup]]) {
    const uint h = tg.x, t = tg.y, nt = nt2.x;
    const ulong base = (ulong)t * a.n_blocks * a.n_head;
    float M = sinks[h];
    for (uint b = 0; b < a.n_blocks; b++) M = max(M, pms[(base + (ulong)b * a.n_head + h) * 2u]);
    float den = exp(sinks[h] - M);
    for (uint b = 0; b < a.n_blocks; b++) {
        const ulong s = (base + (ulong)b * a.n_head + h) * 2u;
        den += pms[s + 1u] * exp(pms[s] - M);
    }
    const float inv = 1.0f / den;
    for (uint b = tid; b < a.n_blocks; b += nt) wsc[b] = exp(pms[(base + (ulong)b * a.n_head + h) * 2u] - M) * inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < a.vd; d += nt) {
        float acc = 0.0f;
        for (uint b = 0; b < a.n_blocks; b++) acc += po[(base + (ulong)b * a.n_head + h) * a.vd + d] * wsc[b];
        out[(ulong)t * a.out_row_stride + (ulong)h * a.vd + d] = acc;
    }
}

// ---- Neon's production cold LT12 decode path, ported verbatim (llms 12-07; HY4_LT12_FORM=4): her library's v836 prefilter
// (kernel_lt10_prefilter_tmac_bcf_f16) and v890 'V903B winner' fused gate-up-SwiGLU and down kernels
// (kernel_lt10_tmac_gus_id_4r_pf_bcf_f32 / kernel_lt10_tmac_id_4r_pf_bcf_f32, NEON_LT10_4R 17 in the serving default), copied from
// engine/hy4v/v922h/src_embedded/part_02.metal lines 1476-1522 and 1988-2200.  The method is T-MAC (Four Russians): the prefilter
// builds, per input vector, 16-entry FP16 tables of the signed sums of every 4 prefiltered inputs (scaled 2^-4), and a matvec
// row makes 8 table lookups a 32-bit word of each sign plane.  Only the names, the struct names and alpha's address space
// (constant, bound by setBytes) differ from hers. ----
struct hy4n_prep_args {
    uint  D;
    uint  ne11;
    uint  t0;
    uint  ntok;
    uint  nb11_f32;
    uint  nb12_f32;
    int   nxp;
    float gain;
    uint  src1_is_f16;
};

struct hy4n_id_args {
    uint M;
    uint D;
    uint ne11;
    uint ne20;
    uint t0;
    uint ntok;
    uint nb21_i32;
    uint nb1_f32;
    uint nb2_f32;
    int  nxp;
    int  nsg;
    uint exp_stride_u2;
};

struct hy4n_gus_args {
    uint  M;
    uint  D;
    uint  ne11;
    uint  ne20;
    uint  t0;
    uint  ntok;
    uint  nb21_i32;
    uint  nb1_f32;
    uint  nb2_f32;
    int   nxp;
    int   nsg;
    uint  exp_stride_u2;
    int   has_limit;
    float limit;
};

kernel void kernel_hy4n_tmac_prefilter(
        constant hy4n_prep_args & a     [[buffer(0)]],
        device const float    * src1  [[buffer(1)]],
        constant float        * alpha [[buffer(2)]],
        device       half     * L_ev  [[buffer(3)]],
        device       half     * L_od  [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint k   = tgpig.x; // 0..47
    const uint vec = tgpig.y;
    const uint i11 = vec % a.ne11;
    const uint i12 = a.t0 + (vec / a.ne11);

    const uint blk = k >> 3;
    const uint t_loc = ((k & 7u) << 5) + tiisg;
    const ulong base_off = (ulong)i11 * a.nb11_f32 + (ulong)i12 * a.nb12_f32 + blk * 256u;
    device const float * xb_f32 = src1 + base_off;
    device const half  * xb_f16 = ((device const half *)src1) + base_off;

    float ye = 0.0f, yo = 0.0f;
    for (int e = 0; e < 6; ++e) {
        const uint idx_x = (t_loc - (uint)e) & 255u;
        const float xv = (a.src1_is_f16 != 0u) ? (float)xb_f16[idx_x] : xb_f32[idx_x];
        ye = fma(alpha[2 * e + 0], xv, ye);
        yo = fma(alpha[2 * e + 1], xv, yo);
    }
    const float gsc = a.gain * 0.0625f;
    ye *= gsc;
    yo *= gsc;

    const uint g = tiisg >> 2;
    const uint b = tiisg & 3u;
    const uint bl = g << 2;
    const float ye0 = simd_shuffle(ye, bl + 0u), ye1 = simd_shuffle(ye, bl + 1u);
    const float ye2 = simd_shuffle(ye, bl + 2u), ye3 = simd_shuffle(ye, bl + 3u);
    const float yo0 = simd_shuffle(yo, bl + 0u), yo1 = simd_shuffle(yo, bl + 1u);
    const float yo2 = simd_shuffle(yo, bl + 2u), yo3 = simd_shuffle(yo, bl + 3u);

    const uint c  = k >> 4;
    const uint kc = k & 15u;
    const ulong out_off = ((ulong)vec * 3u + c) * 2048u + kc * 128u + g * 16u + (b << 2);
    const float be = ((b & 1u) ? ye2 : -ye2) + ((b & 2u) ? ye3 : -ye3);
    const float bo = ((b & 1u) ? yo2 : -yo2) + ((b & 2u) ? yo3 : -yo3);
    *(device half4 *)(L_ev + out_off) = half4(half(be - ye0 - ye1), half(be + ye0 - ye1), half(be - ye0 + ye1), half(be + ye0 + ye1));
    *(device half4 *)(L_od + out_off) = half4(half(bo - yo0 - yo1), half(bo + yo0 - yo1), half(bo - yo0 + yo1), half(bo + yo0 + yo1));
}

kernel void kernel_hy4n_tmac_down(
        constant hy4n_id_args & a      [[buffer(0)]],
        device const uint2   * P_bits [[buffer(1)]],
        device const half    * scales [[buffer(2)]],
        device const half    * L_ev   [[buffer(3)]],
        device const half    * L_od   [[buffer(4)]],
        device const int32_t * ids    [[buffer(5)]],
        device       float   * dst    [[buffer(6)]],
        device const float   * weights [[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint half_ = tiisg >> 4;
    const uint lane  = tiisg & 15u;
    const uint row0  = (tgpig.x * (uint)a.nsg + sgitg) * 8u + half_ * 4u;
    // A zero output slot stride denotes a direct token reduction.
    const bool fuse = a.nb2_f32 == 0;
    const uint iid1_loc = fuse ? tgpig.z : tgpig.z / a.ne20;
    const uint iid1 = a.t0 + iid1_loc;
    const uint start = fuse ? 0u : tgpig.z % a.ne20;
    threadgroup half sh_le[16 * 130];
    threadgroup half sh_lo[16 * 130];
    float total[4] = {};
    for (uint idx=start; idx < (fuse ? a.ne20 : start+1u); ++idx) {
    const int32_t i02 = ids[(ulong)iid1 * a.nb21_i32 + idx];
    if (i02 < 0) continue;
    const uint nw   = a.D >> 5;
    const uint nblk = a.D >> 8;
    const uint vec  = (idx % a.ne11) + iid1_loc * a.ne11;
    const uint tid  = (uint)sgitg * 32u + (uint)tiisg;
    const uint n_valid = (row0 < a.M) ? min(4u, a.M - row0) : 0u;

    device const uint2 * bm0 = P_bits + (a.exp_stride_u2 ? ((ulong)i02 * a.exp_stride_u2 + (ulong)min(row0, a.M - 1u) * nw) : (((ulong)i02 * a.M + min(row0, a.M - 1u)) * nw));
    device const half  * sm0 = scales + (a.exp_stride_u2 ? ((ulong)i02 * (a.exp_stride_u2 * 4u) + (ulong)min(row0, a.M - 1u) * nblk) : (((ulong)i02 * a.M + min(row0, a.M - 1u)) * nblk));

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint lk = tid >> 4;
    const uint lo = (tid & 15u) * 8u;
    const uint lbase = lane * 130u;

    for (uint c = 0u; c < 3u; ++c) {
        const uint k  = c * 16u + lane;
        const uint sb = k >> 3;
        uint2 pr[4];
        float sr[4];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < n_valid) {
                pr[r] = bm0[r * nw + k];
                sr[r] = (float)sm0[r * nblk + sb] * 16.0f;
            } else {
                pr[r] = uint2(0u, 0u);
                sr[r] = 0.0f;
            }
        }
        const ulong cbase = ((ulong)vec * 3u + c) * 2048u;
        const uint4 ve = ((device const uint4 *)(L_ev + cbase))[tid];
        const uint4 vo = ((device const uint4 *)(L_od + cbase))[tid];
        threadgroup uint * de = (threadgroup uint *)(sh_le + lk * 130u + lo);
        threadgroup uint * do_ = (threadgroup uint *)(sh_lo + lk * 130u + lo);
        de[0] = ve.x; de[1] = ve.y; de[2] = ve.z; de[3] = ve.w;
        do_[0] = vo.x; do_[1] = vo.y; do_[2] = vo.z; do_[3] = vo.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < n_valid) {
                const uint px = pr[r].x, py = pr[r].y;
                half se = sh_le[lbase +   0u + ( px        & 15u)] + sh_le[lbase +  16u + ((px >>  4) & 15u)]
                        + sh_le[lbase +  32u + ((px >>  8) & 15u)] + sh_le[lbase +  48u + ((px >> 12) & 15u)]
                        + sh_le[lbase +  64u + ((px >> 16) & 15u)] + sh_le[lbase +  80u + ((px >> 20) & 15u)]
                        + sh_le[lbase +  96u + ((px >> 24) & 15u)] + sh_le[lbase + 112u + ( px >> 28        )];
                half so = sh_lo[lbase +   0u + ( py        & 15u)] + sh_lo[lbase +  16u + ((py >>  4) & 15u)]
                        + sh_lo[lbase +  32u + ((py >>  8) & 15u)] + sh_lo[lbase +  48u + ((py >> 12) & 15u)]
                        + sh_lo[lbase +  64u + ((py >> 16) & 15u)] + sh_lo[lbase +  80u + ((py >> 20) & 15u)]
                        + sh_lo[lbase +  96u + ((py >> 24) & 15u)] + sh_lo[lbase + 112u + ( py >> 28        )];
                acc[r] = fma(sr[r], (float)(se + so), acc[r]);
            }
        }
        if (c < 2u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        if (r < n_valid) {
            float v = acc[r];
            v += simd_shuffle_xor(v, 8); v += simd_shuffle_xor(v, 4);
            v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 1);
            if (lane == 0) {
                if (fuse) total[r] += weights[(ulong)iid1*a.nb21_i32+idx] * v;
                else total[r] = v;
            }
        }
    }
    if (fuse && idx+1u < a.ne20) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const ulong off = fuse ? (ulong)iid1*a.M : (ulong)iid1*a.nb2_f32+(ulong)start*a.nb1_f32;
    if (lane == 0) for (uint r=0; r<4 && row0+r<a.M; ++r) dst[off+row0+r]=total[r];
}

kernel void kernel_hy4n_tmac_gus(
        constant hy4n_gus_args & a      [[buffer(0)]],
        device const uint2     * P_gate [[buffer(1)]],
        device const half      * S_gate [[buffer(2)]],
        device const uint2     * P_up   [[buffer(3)]],
        device const half      * S_up   [[buffer(4)]],
        device const half      * L_ev   [[buffer(5)]],
        device const half      * L_od   [[buffer(6)]],
        device const int32_t   * ids    [[buffer(7)]],
        device       float     * dst    [[buffer(8)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint half_ = tiisg >> 4;
    const uint lane  = tiisg & 15u;
    const uint row0  = (tgpig.x * (uint)a.nsg + sgitg) * 8u + half_ * 4u;
    const uint iid1_loc = tgpig.z / a.ne20;
    const uint idx      = tgpig.z % a.ne20;
    const uint iid1     = a.t0 + iid1_loc;
    const int32_t i02   = ids[(ulong)iid1 * a.nb21_i32 + idx];
    device float * dst_row = dst + (ulong)iid1 * a.nb2_f32 + (ulong)idx * a.nb1_f32;
    if (i02 < 0) {
        if (row0 < a.M && lane == 0) {
            for (uint r = 0u; r < 4u; ++r) if (row0 + r < a.M) dst_row[row0 + r] = 0.0f;
        }
        return;
    }
    const uint nw   = a.D >> 5;
    const uint nblk = a.D >> 8;
    const uint vec  = (idx % a.ne11) + iid1_loc * a.ne11;
    const uint tid  = (uint)sgitg * 32u + (uint)tiisg;
    const uint n_valid = (row0 < a.M) ? min(4u, a.M - row0) : 0u;

    const ulong exp_u2 = a.exp_stride_u2 ? ((ulong)i02 * a.exp_stride_u2 + (ulong)min(row0, a.M - 1u) * nw) : (((ulong)i02 * a.M + min(row0, a.M - 1u)) * nw);
    const ulong exp_sc = a.exp_stride_u2 ? ((ulong)i02 * (a.exp_stride_u2 * 4u) + (ulong)min(row0, a.M - 1u) * nblk) : (((ulong)i02 * a.M + min(row0, a.M - 1u)) * nblk);
    device const uint2 * gbm = P_gate + exp_u2;
    device const half  * gsm = S_gate + exp_sc;
    device const uint2 * ubm = P_up   + exp_u2;
    device const half  * usm = S_up   + exp_sc;

    threadgroup half sh_le[16 * 130];
    threadgroup half sh_lo[16 * 130];
    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint lk = tid >> 4;
    const uint lo = (tid & 15u) * 8u;
    const uint lbase = lane * 130u;

    for (uint c = 0u; c < 3u; ++c) {
        const uint k  = c * 16u + lane;
        const uint sb = k >> 3;
        uint2 pg[4], pu[4];
        float sg[4], su[4];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < n_valid) {
                pg[r] = gbm[r * nw + k]; sg[r] = (float)gsm[r * nblk + sb] * 16.0f;
                pu[r] = ubm[r * nw + k]; su[r] = (float)usm[r * nblk + sb] * 16.0f;
            } else {
                pg[r] = uint2(0u, 0u); sg[r] = 0.0f;
                pu[r] = uint2(0u, 0u); su[r] = 0.0f;
            }
        }
        const ulong cbase = ((ulong)vec * 3u + c) * 2048u;
        const uint4 ve = ((device const uint4 *)(L_ev + cbase))[tid];
        const uint4 vo = ((device const uint4 *)(L_od + cbase))[tid];
        threadgroup uint * de = (threadgroup uint *)(sh_le + lk * 130u + lo);
        threadgroup uint * do_ = (threadgroup uint *)(sh_lo + lk * 130u + lo);
        de[0] = ve.x; de[1] = ve.y; de[2] = ve.z; de[3] = ve.w;
        do_[0] = vo.x; do_[1] = vo.y; do_[2] = vo.z; do_[3] = vo.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < n_valid) {
                {
                    const uint px = pg[r].x, py = pg[r].y;
                    half se = sh_le[lbase +   0u + ( px        & 15u)] + sh_le[lbase +  16u + ((px >>  4) & 15u)]
                            + sh_le[lbase +  32u + ((px >>  8) & 15u)] + sh_le[lbase +  48u + ((px >> 12) & 15u)]
                            + sh_le[lbase +  64u + ((px >> 16) & 15u)] + sh_le[lbase +  80u + ((px >> 20) & 15u)]
                            + sh_le[lbase +  96u + ((px >> 24) & 15u)] + sh_le[lbase + 112u + ( px >> 28        )];
                    half so = sh_lo[lbase +   0u + ( py        & 15u)] + sh_lo[lbase +  16u + ((py >>  4) & 15u)]
                            + sh_lo[lbase +  32u + ((py >>  8) & 15u)] + sh_lo[lbase +  48u + ((py >> 12) & 15u)]
                            + sh_lo[lbase +  64u + ((py >> 16) & 15u)] + sh_lo[lbase +  80u + ((py >> 20) & 15u)]
                            + sh_lo[lbase +  96u + ((py >> 24) & 15u)] + sh_lo[lbase + 112u + ( py >> 28        )];
                    acc_g[r] = fma(sg[r], (float)(se + so), acc_g[r]);
                }
                {
                    const uint px = pu[r].x, py = pu[r].y;
                    half se = sh_le[lbase +   0u + ( px        & 15u)] + sh_le[lbase +  16u + ((px >>  4) & 15u)]
                            + sh_le[lbase +  32u + ((px >>  8) & 15u)] + sh_le[lbase +  48u + ((px >> 12) & 15u)]
                            + sh_le[lbase +  64u + ((px >> 16) & 15u)] + sh_le[lbase +  80u + ((px >> 20) & 15u)]
                            + sh_le[lbase +  96u + ((px >> 24) & 15u)] + sh_le[lbase + 112u + ( px >> 28        )];
                    half so = sh_lo[lbase +   0u + ( py        & 15u)] + sh_lo[lbase +  16u + ((py >>  4) & 15u)]
                            + sh_lo[lbase +  32u + ((py >>  8) & 15u)] + sh_lo[lbase +  48u + ((py >> 12) & 15u)]
                            + sh_lo[lbase +  64u + ((py >> 16) & 15u)] + sh_lo[lbase +  80u + ((py >> 20) & 15u)]
                            + sh_lo[lbase +  96u + ((py >> 24) & 15u)] + sh_lo[lbase + 112u + ( py >> 28        )];
                    acc_u[r] = fma(su[r], (float)(se + so), acc_u[r]);
                }
            }
        }
        if (c < 2u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        if (r < n_valid) {
            float vg = acc_g[r], vu = acc_u[r];
            vg += simd_shuffle_xor(vg, 8); vg += simd_shuffle_xor(vg, 4);
            vg += simd_shuffle_xor(vg, 2); vg += simd_shuffle_xor(vg, 1);
            vu += simd_shuffle_xor(vu, 8); vu += simd_shuffle_xor(vu, 4);
            vu += simd_shuffle_xor(vu, 2); vu += simd_shuffle_xor(vu, 1);
            if (lane == 0) {
                const float gc = a.has_limit ? min(vg, a.limit) : vg;
                const float uc = a.has_limit ? clamp(vu, -a.limit, a.limit) : vu;
                dst_row[row0 + r] = (gc / (1.0f + exp(-gc))) * uc;
            }
        }
    }
}

// ---- dense Q8_0 for 1-8 rows, every weight block read and dequantized ONCE a pass (llms 12-08; HY4_Q8_ROWS): y[t][r] =
// sum_j W[r][j] x[t][j].  4 SIMD groups a threadgroup, 2 output rows a SIMD group, the lanes over the 34-byte blocks of the row; per
// block the two rows' 32 weights are dequantized into registers and dotted with each of the NB input rows.  A row t's sum takes the
// same lane order and the same final simd_sum whatever NB is, so the product is batch-shape-exact (a verify row rounds as the one-row
// pass does).  The blocks are read as ushorts (34-byte blocks are 2-byte aligned). ----
struct hy4_q8r_args {
    uint  k;
    uint  m;
    ulong row_bytes;
    uint  x_stride;
    uint  y_stride;
};

template <int NB>
kernel void kernel_hy4_q8_rows(
        constant hy4_q8r_args & a [[buffer(0)]],
        device const uchar * W [[buffer(1)]],
        device const float * x [[buffer(2)]],
        device       float * y [[buffer(3)]],
        uint3  tg   [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    const uint r0 = (tg.x * 4u + (uint)sg) * 2u;
    if (r0 >= a.m) return;
    const bool v1 = r0 + 1u < a.m;
    const uint nb = a.k >> 5;
    float acc0[NB], acc1[NB];
    for (int t = 0; t < NB; t++) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    device const uchar * w0 = W + (ulong)r0 * a.row_bytes;
    device const uchar * w1 = W + (ulong)(v1 ? r0 + 1u : r0) * a.row_bytes;
    for (uint b = (uint)lane; b < nb; b += 32u) {
        device const ushort * p0 = (device const ushort *)(w0 + (ulong)b * 34u);
        device const ushort * p1 = (device const ushort *)(w1 + (ulong)b * 34u);
        const float d0 = (float)as_type<half>(p0[0]), d1 = (float)as_type<half>(p1[0]);
        float4 a0[8], a1[8];
        for (uint j = 0; j < 8u; j++) {
            const ushort u0 = p0[1u + 2u * j], u1 = p0[2u + 2u * j];
            const ushort s0 = p1[1u + 2u * j], s1 = p1[2u + 2u * j];
            a0[j] = float4((float)(char)(u0 & 0xffu), (float)(char)(u0 >> 8), (float)(char)(u1 & 0xffu), (float)(char)(u1 >> 8)) * d0;
            a1[j] = float4((float)(char)(s0 & 0xffu), (float)(char)(s0 >> 8), (float)(char)(s1 & 0xffu), (float)(char)(s1 >> 8)) * d1;
        }
        for (int t = 0; t < NB; t++) {
            device const float4 * xb = (device const float4 *)(x + (ulong)t * a.x_stride + (ulong)b * 32u);
            float s0 = 0.0f, s1 = 0.0f;
            for (uint j = 0; j < 8u; j++) {
                const float4 xv = xb[j];
                s0 += dot(a0[j], xv);
                s1 += dot(a1[j], xv);
            }
            acc0[t] += s0;
            acc1[t] += s1;
        }
    }
    for (int t = 0; t < NB; t++) {
        const float s0 = simd_sum(acc0[t]), s1 = simd_sum(acc1[t]);
        if (lane == 0) {
            y[(ulong)t * a.y_stride + r0] = s0;
            if (v1) y[(ulong)t * a.y_stride + r0 + 1u] = s1;
        }
    }
}
typedef decltype(kernel_hy4_q8_rows<1>) hy4_q8_rows_t;
template [[host_name("kernel_hy4_q8_rows_1")]] kernel hy4_q8_rows_t kernel_hy4_q8_rows<1>;
template [[host_name("kernel_hy4_q8_rows_2")]] kernel hy4_q8_rows_t kernel_hy4_q8_rows<2>;
template [[host_name("kernel_hy4_q8_rows_3")]] kernel hy4_q8_rows_t kernel_hy4_q8_rows<3>;
template [[host_name("kernel_hy4_q8_rows_4")]] kernel hy4_q8_rows_t kernel_hy4_q8_rows<4>;
template [[host_name("kernel_hy4_q8_rows_5")]] kernel hy4_q8_rows_t kernel_hy4_q8_rows<5>;
template [[host_name("kernel_hy4_q8_rows_6")]] kernel hy4_q8_rows_t kernel_hy4_q8_rows<6>;
template [[host_name("kernel_hy4_q8_rows_7")]] kernel hy4_q8_rows_t kernel_hy4_q8_rows<7>;
template [[host_name("kernel_hy4_q8_rows_8")]] kernel hy4_q8_rows_t kernel_hy4_q8_rows<8>;

// ---- multi-row forms that read every weight once a pass and keep a row's arithmetic the one-row kernel's (llms 12-08) ----
// kernel_hy4_heads_rows_q8m: every head's Q8_0 product for 1-8 query rows: grid (rows / 8, heads), one SIMD group an output row; the
// weight scale x code is formed once a lane and multiplied into each row's sum in the order hy4_heads_dot_q8 uses, so a row's result
// is bit-equal to kernel_hy4_heads_rows_q8's.
kernel void kernel_hy4_heads_rows_q8m(
        constant hy4_heads_rows_args & a [[buffer(0)]],
        device const uchar * W   [[buffer(1)]],
        device const float * x   [[buffer(2)]],
        device       float * out [[buffer(3)]],
        uint3 tg   [[threadgroup_position_in_grid]],
        uint  lane [[thread_index_in_simdgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint r = tg.x * 8u + sg, h = tg.y, n = a.n_rows;
    if (r >= a.rows) return;
    device const uchar * row = W + (ulong)h * a.head_bytes + (ulong)r * a.row_bytes;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint e = lane; e < a.cols; e += 32u) {
        device const uchar * blk = row + (ulong)(e >> 5) * 34u;
        const float w = (float)(*(device const half *)blk) * (float)((device const char *)(blk + 2))[e & 31u];
        for (uint t = 0; t < 8u; t++) if (t < n) acc[t] += w * x[(ulong)t * a.x_row_stride + (ulong)h * a.x_stride + e];
    }
    for (uint t = 0; t < 8u; t++) {
        if (t >= n) break;
        const float s = simd_sum(acc[t]);
        if (lane == 0) out[(ulong)t * a.out_row_stride + (ulong)h * a.out_stride + r] = s;
    }
}

// kernel_hy4_f32_rows: y[t][r] = sum_j W[r][j] x[t][j] for an F32 W of m rows x k, 1-8 input rows: one threadgroup (8 SIMD groups) an
// output row, the 256 threads strided over k, every row's sum accumulated beside the others, then a fixed-order reduction (the stream
// mixes, 8 outputs of 12,288, and the router, 512 of 3,072).  A row's arithmetic does not depend on n.
struct hy4_f32r_args {
    uint k;
    uint m;
    uint n;
    uint x_stride;
    uint y_stride;
};
kernel void kernel_hy4_f32_rows(
        constant hy4_f32r_args & a [[buffer(0)]],
        device const float * W   [[buffer(1)]],
        device const float * x   [[buffer(2)]],
        device       float * y   [[buffer(3)]],
        uint   r    [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[64];
    const uint n = a.n;
    device const float * w = W + (ulong)r * a.k;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint e = (uint)tid; e < a.k; e += 256u) {
        const float wv = w[e];
        for (uint t = 0; t < 8u; t++) if (t < n) acc[t] += wv * x[(ulong)t * a.x_stride + e];
    }
    for (uint t = 0; t < 8u; t++) {
        if (t >= n) break;
        const float s = simd_sum(acc[t]);
        if (lane == 0) red[(uint)sg * 8u + t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((uint)tid < n) {
        float s = 0.0f;
        for (uint g = 0; g < 8u; g++) s += red[g * 8u + (uint)tid];
        y[(ulong)tid * a.y_stride + r] = s;
    }
}

// kernel_hy4_f32_splitk_part_<NB> + kernel_hy4_f32_splitk_reduce (llms 12-08, HY4_F32_SPLITK): F32 products with few outputs and long inputs (the stream
// mixes, 8 outputs of 12,288) over many threadgroups -- the ext kernel gives such a product ONE threadgroup (~100 us of serial loads). Part: grid
// (KC, m), 32 threads; threadgroup (c, r) sums W[r][c*ks .. c*ks+ks) x[t][...] for every row t (a compile-time NB) into part[t][r][c]. Reduce: one
// thread an output, the KC partials summed in order. A row's arithmetic does not depend on NB or on the other rows.
struct hy4_f32sk_args {
    uint k;
    uint m;
    uint kc;
    uint ks;
    uint x_stride;
    uint y_stride;
    uint n;
};
template <uint NB>
kernel void kernel_hy4_f32_splitk_part(
        constant hy4_f32sk_args & a [[buffer(0)]],
        device const float * W    [[buffer(1)]],
        device const float * x    [[buffer(2)]],
        device       float * part [[buffer(3)]],
        uint3 tg   [[threadgroup_position_in_grid]],
        uint  lane [[thread_index_in_simdgroup]]) {
    const uint c = tg.x, r = tg.y;
    x += (ulong)tg.z * NB * a.x_stride;          /* HY4_F32SK_BATCH (llms 12-08): grid z = the 8-row group; z = 0 is the old path */
    part += (ulong)tg.z * NB * a.m * a.kc;
    const uint k0 = c * a.ks, k1 = min(a.k, k0 + a.ks);
    device const float * wr = W + (ulong)r * a.k;
    float acc[NB];
    for (uint t = 0; t < NB; t++) acc[t] = 0.0f;
    for (uint e = k0 + lane; e < k1; e += 32u) {
        const float w = wr[e];
        for (uint t = 0; t < NB; t++) acc[t] += w * x[(ulong)t * a.x_stride + e];
    }
    for (uint t = 0; t < NB; t++) {
        const float s = simd_sum(acc[t]);
        if (lane == 0) part[((ulong)t * a.m + r) * a.kc + c] = s;
    }
}
typedef decltype(kernel_hy4_f32_splitk_part<1>) hy4_f32sk_part_t;
template [[host_name("kernel_hy4_f32_splitk_part_1")]] kernel hy4_f32sk_part_t kernel_hy4_f32_splitk_part<1>;
template [[host_name("kernel_hy4_f32_splitk_part_2")]] kernel hy4_f32sk_part_t kernel_hy4_f32_splitk_part<2>;
template [[host_name("kernel_hy4_f32_splitk_part_3")]] kernel hy4_f32sk_part_t kernel_hy4_f32_splitk_part<3>;
template [[host_name("kernel_hy4_f32_splitk_part_4")]] kernel hy4_f32sk_part_t kernel_hy4_f32_splitk_part<4>;
template [[host_name("kernel_hy4_f32_splitk_part_5")]] kernel hy4_f32sk_part_t kernel_hy4_f32_splitk_part<5>;
template [[host_name("kernel_hy4_f32_splitk_part_6")]] kernel hy4_f32sk_part_t kernel_hy4_f32_splitk_part<6>;
template [[host_name("kernel_hy4_f32_splitk_part_7")]] kernel hy4_f32sk_part_t kernel_hy4_f32_splitk_part<7>;
template [[host_name("kernel_hy4_f32_splitk_part_8")]] kernel hy4_f32sk_part_t kernel_hy4_f32_splitk_part<8>;
kernel void kernel_hy4_f32_splitk_reduce(
        constant hy4_f32sk_args & a [[buffer(0)]],
        device const float * part [[buffer(1)]],
        device       float * y    [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n * a.m) return;
    const uint t = gid / a.m, r = gid % a.m;
    device const float * p = part + ((ulong)t * a.m + r) * a.kc;
    float s = 0.0f;
    for (uint c = 0; c < a.kc; c++) s += p[c];
    y[(ulong)t * a.y_stride + r] = s;
}

// kernel_hy4_q8_mma8 (llms 12-08, HY4_Q8_MMA): Y [n][m] = W [m][k] (Q8_0) x X [n][k] for n <= 8 on simdgroup matrices -- 8 SIMD groups a threadgroup,
// 8 output rows each (64 a threadgroup); per Q8_0 block (32 inputs) the threadgroup stages the x tile [32][8] (columns past n are zero) and each SIMD
// group its 8 rows' weights dequantized EXACTLY into float (scale x code), then four 8x8x8 multiply-accumulates. A column's result depends only on its
// own x column, so every row count 1-8 computes a row alike (one arithmetic for the exact loop). Threadgroup memory: 256 + 8 x 256 floats.
struct hy4_q8mma_args {
    uint  k;
    uint  m;
    uint  n;
    uint  x_stride;
    uint  y_stride;
    uint  pad_;
    ulong row_bytes;
};
kernel void kernel_hy4_q8_mma8(
        constant hy4_q8mma_args & a [[buffer(0)]],
        device const uchar * W  [[buffer(1)]],
        device const float * X  [[buffer(2)]],
        device       float * Y  [[buffer(3)]],
        threadgroup float  * sh [[threadgroup(0)]],
        uint   tgx  [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float * sx = sh;
    threadgroup float * sw = sh + 256 + (uint)sg * 256u;
    const uint r0 = (tgx * 8u + sg) * 8u;
    const uint rr = lane >> 2, kq = (uint)(lane & 3u) * 8u, r = r0 + rr;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
    const uint nb = a.k / 32u;
    device const uchar * wrow = W + (ulong)(r < a.m ? r : 0u) * a.row_bytes;
    for (uint b = 0; b < nb; b++) {
        {
            const uint kk = tid >> 3, t = tid & 7u;
            sx[tid] = t < a.n ? X[(ulong)t * a.x_stride + b * 32u + kk] : 0.0f;
        }
        {
            device const uchar * blk = wrow + (ulong)b * 34u;
            const float d = r < a.m ? (float)(*(device const half *)blk) : 0.0f;
            device const char * q = (device const char *)(blk + 2) + kq;
            for (uint j = 0; j < 8u; j++) sw[rr * 32u + kq + j] = d * (float)q[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0; s < 4u; s++) {
            simdgroup_float8x8 A, B;
            simdgroup_load(A, sw + s * 8u, 32);
            simdgroup_load(B, sx + s * 64u, 8);
            simdgroup_multiply_accumulate(acc, A, B, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, sw, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64u; i += 32u) {
        const uint ro = i >> 3, t = i & 7u;
        if (t < a.n && r0 + ro < a.m) Y[(ulong)t * a.y_stride + r0 + ro] = sw[i];
    }
}

// kernel_hy4_hcpre_part_<NB> + kernel_hy4_hcpre_reduce (llms 12-08, HY4_HC_FUSE2): a sublayer's hyper-connection pre step in two dispatches instead of six
// (flat norm, mix part, mix reduce, split, weighted sum, layer norm). The flat RMS norm has no weight, so mix(x / r) = mix(x) / r: the part kernel (grid
// KC x (m + 1), 32 threads) sums W[r] . x over a K chunk for r < m and x . x for r = m; the reduce (one threadgroup of 256 a row) sums the chunks in order,
// scales the m mixes by 1 / sqrt(mean + eps), takes the split (sigmoids; comb = I), the weighted stream sum, and the layer's RMS norm with its weight.
// A row's arithmetic does not depend on the rows beside it.
struct hy4_hcpre_args {
    uint  k;
    uint  m;
    uint  kc;
    uint  ks;
    uint  n_embd;
    uint  n_hc;
    uint  has_post;
    uint  n;
    float eps_flat;
    float eps_hc;
    float magnitude;
    float eps_norm;
};
template <uint NB>
kernel void kernel_hy4_hcpre_part(
        constant hy4_hcpre_args & a [[buffer(0)]],
        device const float * W    [[buffer(1)]],
        device const float * x    [[buffer(2)]],
        device       float * part [[buffer(3)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint  lane [[thread_index_in_simdgroup]]) {
    const uint c = tg.x, r = tg.y;
    const uint k0 = c * a.ks, k1 = min(a.k, k0 + a.ks);
    float acc[NB];
    for (uint t = 0; t < NB; t++) acc[t] = 0.0f;
    if (r < a.m) {
        device const float * wr = W + (ulong)r * a.k;
        for (uint e = k0 + lane; e < k1; e += 32u) {
            const float w = wr[e];
            for (uint t = 0; t < NB; t++) acc[t] += w * x[(ulong)t * a.k + e];
        }
    } else {
        for (uint e = k0 + lane; e < k1; e += 32u)
            for (uint t = 0; t < NB; t++) { const float v = x[(ulong)t * a.k + e]; acc[t] += v * v; }
    }
    for (uint t = 0; t < NB; t++) {
        const float s = simd_sum(acc[t]);
        if (lane == 0) part[((ulong)t * (a.m + 1u) + r) * a.kc + c] = s;
    }
}
typedef decltype(kernel_hy4_hcpre_part<1>) hy4_hcpre_part_t;
template [[host_name("kernel_hy4_hcpre_part_1")]] kernel hy4_hcpre_part_t kernel_hy4_hcpre_part<1>;
template [[host_name("kernel_hy4_hcpre_part_2")]] kernel hy4_hcpre_part_t kernel_hy4_hcpre_part<2>;
template [[host_name("kernel_hy4_hcpre_part_3")]] kernel hy4_hcpre_part_t kernel_hy4_hcpre_part<3>;
template [[host_name("kernel_hy4_hcpre_part_4")]] kernel hy4_hcpre_part_t kernel_hy4_hcpre_part<4>;
template [[host_name("kernel_hy4_hcpre_part_5")]] kernel hy4_hcpre_part_t kernel_hy4_hcpre_part<5>;
template [[host_name("kernel_hy4_hcpre_part_6")]] kernel hy4_hcpre_part_t kernel_hy4_hcpre_part<6>;
template [[host_name("kernel_hy4_hcpre_part_7")]] kernel hy4_hcpre_part_t kernel_hy4_hcpre_part<7>;
template [[host_name("kernel_hy4_hcpre_part_8")]] kernel hy4_hcpre_part_t kernel_hy4_hcpre_part<8>;
kernel void kernel_hy4_hcpre_reduce(
        constant hy4_hcpre_args & a [[buffer(0)]],
        device const float * part  [[buffer(1)]],
        device const float * x     [[buffer(2)]],
        device const float * scale [[buffer(3)]],
        device const float * base  [[buffer(4)]],
        device const float * gamma [[buffer(5)]],
        device       float * split [[buffer(6)]],
        device       float * nrm   [[buffer(7)]],
        uint   t    [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[17];
    threadgroup float sp[8];
    threadgroup float red[8];
    const uint hc = a.n_hc, E = a.n_embd, ns = 2u * hc + hc * hc;
    device const float * pr = part + (ulong)t * (a.m + 1u) * a.kc;
    if (tid <= a.m) {
        float s = 0.0f;
        for (uint c = 0; c < a.kc; c++) s += pr[tid * a.kc + c];
        sums[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < hc) {
        const float fl = 1.0f / sqrt(sums[a.m] / (float)a.k + a.eps_flat);
        sp[tid] = 1.0f / (1.0f + exp(-((sums[tid] * fl) * scale[0] + base[tid]))) + a.eps_hc;
        sp[hc + tid] = a.has_post ? 1.0f / (1.0f + exp(-((sums[hc + tid] * fl) * scale[1] + base[hc + tid]))) * a.magnitude + a.eps_hc : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < ns) {
        float v;
        if (tid < 2u * hc) v = sp[tid];
        else { const uint q = tid - 2u * hc; v = (q / hc == q % hc) ? 1.0f : 0.0f; }
        split[(ulong)t * ns + tid] = v;
    }
    device const float * xr = x + (ulong)t * hc * E;
    float ss = 0.0f;
    for (uint d = tid; d < E; d += 256u) {
        float c = 0.0f;
        for (uint i = 0; i < hc; i++) c += sp[i] * xr[(ulong)i * E + d];
        ss += c * c;
    }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < 8u; i++) tot += red[i];
    const float sc = 1.0f / sqrt(tot / (float)E + a.eps_norm);
    for (uint d = tid; d < E; d += 256u) {
        float c = 0.0f;
        for (uint i = 0; i < hc; i++) c += sp[i] * xr[(ulong)i * E + d];
        nrm[(ulong)t * E + d] = c * sc * gamma[d];
    }
}

// kernel_hy4_hcpre_wsum (llms 12-10, HY4_GLUE_FUSE bit 1): the hyper-connection pre step's reduce, split and weighted stream sum in ONE dispatch at the
// weighted sum's own width (grid E x rows, 256-thread groups). Each threadgroup sums its row's K-chunk partials (kernel_hy4_hcpre_part: the m mixes and the x.x
// row) in kernel_hy4_hcpre_reduce's order into threadgroup memory, takes the sigmoids, and every thread writes its element of cur; the first threadgroup of a row
// writes the split row. HY4_HC_FUSE2 lost by running the weighted sum on one threadgroup a row (hy4_dsfuse_job: 51.0 -> 51.9 ms; the DeepSeek lane's hcq3 the
// same way): this keeps the 3,072-wide grid and leaves the layer norm on its own dispatch. The weighted sum is kernel_hy4_hc_wsum_rows's arithmetic.
kernel void kernel_hy4_hcpre_wsum(
        constant hy4_hcpre_args & a [[buffer(0)]],
        device const float * part  [[buffer(1)]],
        device const float * x     [[buffer(2)]],
        device const float * scale [[buffer(3)]],
        device const float * base  [[buffer(4)]],
        device       float * split [[buffer(5)]],
        device       float * cur   [[buffer(6)]],
        uint2  gid [[thread_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[17];
    threadgroup float sp[8];
    const uint hc = a.n_hc, E = a.n_embd, ns = 2u * hc + hc * hc, t = gid.y, d = gid.x;
    device const float * pr = part + (ulong)t * (a.m + 1u) * a.kc;
    if (tid <= a.m) {
        float s = 0.0f;
        for (uint c = 0; c < a.kc; c++) s += pr[tid * a.kc + c];
        sums[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < hc) {
        const float fl = 1.0f / sqrt(sums[a.m] / (float)a.k + a.eps_flat);
        sp[tid] = 1.0f / (1.0f + exp(-((sums[tid] * fl) * scale[0] + base[tid]))) + a.eps_hc;
        sp[hc + tid] = a.has_post ? 1.0f / (1.0f + exp(-((sums[hc + tid] * fl) * scale[1] + base[hc + tid]))) * a.magnitude + a.eps_hc : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < ns) {
        float v;
        if (d < 2u * hc) v = sp[d];
        else { const uint q = d - 2u * hc; v = (q / hc == q % hc) ? 1.0f : 0.0f; }
        split[(ulong)t * ns + d] = v;
    }
    if (d < E) {
        device const float * xr = x + (ulong)t * hc * E;
        float c = 0.0f;
        for (uint i = 0; i < hc; i++) c += sp[i] * xr[(ulong)i * E + d];
        cur[(ulong)t * E + d] = c;
    }
}

// kernel_hy4_hc_prenorm (llms 12-10, HY4_GLUE_FUSE bit 4): the hyper-connection pre step's reduce, split, weighted stream sum AND the layer's RMS norm in one
// dispatch at the norm's own width -- one threadgroup a row of ds4_gpu_rms_norm_threads(E) threads (768 at E 3,072), float4 lanes, kernel_rms_norm_fuse_impl's
// reduction order. HY4_HC_FUSE2's one-threadgroup reduce lost with 256 threads, scalar loads and two full sweeps of 12,288 stream values a thread-row; here each
// thread holds one float4 of the row (the second sweep re-reads four cached float4s). With kernel_hy4_hcpre_part the pre step is two dispatches (default six).
kernel void kernel_hy4_hc_prenorm(
        constant hy4_hcpre_args & a [[buffer(0)]],
        device const float  * part  [[buffer(1)]],
        device const float4 * x     [[buffer(2)]],
        device const float  * scale [[buffer(3)]],
        device const float  * base  [[buffer(4)]],
        device const float4 * gamma [[buffer(5)]],
        device       float  * split [[buffer(6)]],
        device       float4 * nrm   [[buffer(7)]],
        uint   t     [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort ntg   [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float sums[17];
    threadgroup float sp[8];
    threadgroup float shmem[32];
    const uint hc = a.n_hc, E4 = a.n_embd / 4u, ns = 2u * hc + hc * hc;
    if (sgitg == 0) shmem[tiisg] = 0.0f;
    device const float * pr = part + (ulong)t * (a.m + 1u) * a.kc;
    if (tid <= a.m) {
        float s = 0.0f;
        for (uint c = 0; c < a.kc; c++) s += pr[tid * a.kc + c];
        sums[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < hc) {
        const float fl = 1.0f / sqrt(sums[a.m] / (float)a.k + a.eps_flat);
        sp[tid] = 1.0f / (1.0f + exp(-((sums[tid] * fl) * scale[0] + base[tid]))) + a.eps_hc;
        sp[hc + tid] = a.has_post ? 1.0f / (1.0f + exp(-((sums[hc + tid] * fl) * scale[1] + base[hc + tid]))) * a.magnitude + a.eps_hc : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < ns) {
        float v;
        if (tid < 2u * hc) v = sp[tid];
        else { const uint q = tid - 2u * hc; v = (q / hc == q % hc) ? 1.0f : 0.0f; }
        split[(ulong)t * ns + tid] = v;
    }
    device const float4 * xr = x + (ulong)t * hc * E4;
    float sumf = 0.0f;
    for (uint d = tid; d < E4; d += ntg) {
        float4 c = 0.0f;
        for (uint i = 0; i < hc; i++) c += sp[i] * xr[(ulong)i * E4 + d];
        sumf += dot(c, c);
    }
    sumf = simd_sum(sumf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) shmem[sgitg] = sumf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = simd_sum(shmem[tiisg]);
    const float sc = 1.0f / sqrt(sumf / (float)a.n_embd + a.eps_norm);
    for (uint d = tid; d < E4; d += ntg) {
        float4 c = 0.0f;
        for (uint i = 0; i < hc; i++) c += sp[i] * xr[(ulong)i * E4 + d];
        nrm[(ulong)t * E4 + d] = (c * sc) * gamma[d];
    }
}

// kernel_hy4_norm_expand (llms 12-10, HY4_GLUE_FUSE bit 8): a sublayer's post norm and the stream expand in one dispatch -- v = a (+ b), its RMS norm with the
// weight, then x_new[i] = post[i] * norm(v) + x_old[i] for the hc streams (Hy4: comb = I), at the norm's own width and reduction order: it replaces the post-attn
// norm + kernel_hy4_hc_expand_rows, and the FFN's (routed + shared) add + post-ffn norm + expand.
struct hy4_normexp_args { uint n_embd; uint n_hc; uint has_add; float eps; };
kernel void kernel_hy4_norm_expand(
        constant hy4_normexp_args & a [[buffer(0)]],
        device const float4 * va    [[buffer(1)]],
        device const float4 * vb    [[buffer(2)]],
        device const float4 * gamma [[buffer(3)]],
        device const float  * split [[buffer(4)]],
        device const float4 * xo    [[buffer(5)]],
        device       float4 * xn    [[buffer(6)]],
        uint   t     [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort ntg   [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float shmem[32];
    const uint hc = a.n_hc, E4 = a.n_embd / 4u, ns = 2u * hc + hc * hc;
    if (sgitg == 0) shmem[tiisg] = 0.0f;
    device const float4 * ar = va + (ulong)t * E4;
    device const float4 * br = vb + (ulong)t * E4;
    float sumf = 0.0f;
    for (uint d = tid; d < E4; d += ntg) {
        const float4 v = a.has_add ? ar[d] + br[d] : ar[d];
        sumf += dot(v, v);
    }
    sumf = simd_sum(sumf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) shmem[sgitg] = sumf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = simd_sum(shmem[tiisg]);
    const float sc = 1.0f / sqrt(sumf / (float)a.n_embd + a.eps);
    device const float * s = split + (ulong)t * ns;
    for (uint d = tid; d < E4; d += ntg) {
        const float4 v = a.has_add ? ar[d] + br[d] : ar[d];
        const float4 y = (v * sc) * gamma[d];
        for (uint i = 0; i < hc; i++) xn[((ulong)t * hc + i) * E4 + d] = s[hc + i] * y + xo[((ulong)t * hc + i) * E4 + d];
    }
}

// kernel_hy4_router_select_cut (llms 12-10, HY4_GLUE_FUSE bit 16): kernel_glm_router_select_one (dsv4_misc.metal: the bitonic select of the top n_expert_used by
// sigmoid + bias, the weights normalized over them) with kernel_hy4_router_trunc's cut in its last step -- the first k of the selected, each kept when its weight
// passes thr (thr <= 0 keeps all), the rest id -1 and weight 0. One dispatch for two; each thread cuts the entry it wrote itself, so the arithmetic is the two kernels'.
struct hy4_router_select_cut_args { uint n_expert; uint n_expert_used; float expert_weight_scale; uint k; float thr; uint pad0; uint pad1; uint pad2; };
kernel void kernel_hy4_router_select_cut(
        constant hy4_router_select_cut_args & args [[buffer(0)]],
        device const float *logits   [[buffer(1)]],
        device const float *bias     [[buffer(2)]],
        device int32_t     *selected [[buffer(3)]],
        device float       *weights  [[buffer(4)]],
        device float       *probs    [[buffer(5)]],
        device int32_t     *selk     [[buffer(6)]],
        device float       *wk       [[buffer(7)]],
        threadgroup float  *scratch  [[threadgroup(0)]],
        uint token [[threadgroup_position_in_grid]],
        uint tid   [[thread_position_in_threadgroup]]) {
    const uint sort_width = args.n_expert > 256u ? 512u : 256u;
    threadgroup float *sel_scores = scratch;
    threadgroup int32_t *idx = (threadgroup int32_t *)(scratch + sort_width);
    device const float *token_logits = logits + (uint64_t)token * args.n_expert;
    device int32_t *token_selected = selected + (uint64_t)token * args.n_expert_used;
    device float *token_weights = weights + (uint64_t)token * args.n_expert_used;
    device float *token_probs = probs + (uint64_t)token * args.n_expert;
    const uint n_expert = min(args.n_expert, 512u);
    const bool active = tid < n_expert;
    const float p = active ? ds4_glm_router_sigmoid(token_logits[tid]) : 0.0f;
    if (active) token_probs[tid] = p;
    sel_scores[tid] = active ? p + bias[tid] : -INFINITY;
    idx[tid] = (int32_t)tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 2; k <= sort_width; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            const uint other = tid ^ j;
            if (other > tid) {
                const int32_t a = idx[tid];
                const int32_t b = idx[other];
                const bool descending = (tid & k) == 0;
                const bool swap = descending ? ds4_glm_router_better(sel_scores, b, a) : ds4_glm_router_better(sel_scores, a, b);
                if (swap) { idx[tid] = b; idx[other] = a; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint k_used = min(args.n_expert_used, n_expert);
    if (tid < k_used) token_selected[tid] = idx[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < k_used) {
        float sum = 0.0f;
        for (uint i = 0; i < k_used; i++) sum += token_probs[(uint)token_selected[i]];
        sum = max(sum, 6.103515625e-5f);
        const float w = token_probs[(uint)token_selected[tid]] / sum * args.expert_weight_scale;
        token_weights[tid] = w;
        if (tid < args.k) {
            const bool keep = !(args.thr > 0.0f) || w > args.thr;
            selk[(ulong)token * args.k + tid] = keep ? token_selected[tid] : -1;
            wk[(ulong)token * args.k + tid] = keep ? w : 0.0f;
        }
    }
}

// kernel_hy4_krow_rows (llms 12-08): the cache rows of a chunk assembled in one dispatch -- krow[t][d] = kvn[t][d] for d < kvl (the normed latent),
// kvc[t][d] for kvl <= d < kd (the rope part); it replaces 2 n blit copies a layer (hy4_dspftl_job: ~90 copies a prefill row). Grid (kd, n).
struct hy4_krow_args { uint kvl; uint kd; };
kernel void kernel_hy4_krow_rows(
        constant hy4_krow_args & a [[buffer(0)]],
        device const float * kvn  [[buffer(1)]],
        device const float * kvc  [[buffer(2)]],
        device       float * krow [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, t = gid.y;
    if (d >= a.kd) return;
    krow[(ulong)t * a.kd + d] = d < a.kvl ? kvn[(ulong)t * a.kvl + d] : kvc[(ulong)t * a.kd + d];
}

// kernel_hy4_lora_up (llms 12-08, HY4V_LORA): y[t][o] += scale * sum_r B[o][r] t[t][r] -- the act adapter's second product (rank r, 8), one thread an output;
// a row's arithmetic does not depend on the other rows
struct hy4_lora_up_args {
    uint r;
    uint m;
    uint n;
    float scale;
};
kernel void kernel_hy4_lora_up(
        constant hy4_lora_up_args & a [[buffer(0)]],
        device const float * B [[buffer(1)]],
        device const float * t [[buffer(2)]],
        device float * y [[buffer(3)]],
        uint2 g [[thread_position_in_grid]]) {
    if (g.x >= a.m || g.y >= a.n) return;
    float s = 0.0f;
    for (uint r = 0; r < a.r; r++) s += B[(ulong)g.x * a.r + r] * t[(ulong)g.y * a.r + r];
    y[(ulong)g.y * a.m + g.x] += a.scale * s;
}

// kernel_hy4_router_trunc (llms 12-08, HY4_NEXP_TRUNC / NEON_*_EXP_THR_L): THE SERVING DEFAULT's EXPERT CUT -- from a full 16-way selection normalized over 16
// (sel16 / w16, rows of n_used), the first k slots kept with their full-count weights (no renormalization), and a kept slot whose weight is not above thr
// (tau x the weight scale) given id -1 and weight 0 (the expert kernels write zeros for id < 0); grid (k, n) -- work/20261207_libllama's reconstruction
struct hy4_rtrunc_args {
    uint n_used;
    uint k;
    float thr;
};
kernel void kernel_hy4_router_trunc(
        constant hy4_rtrunc_args & a [[buffer(0)]],
        device const int32_t * sel16 [[buffer(1)]],
        device const float * w16 [[buffer(2)]],
        device int32_t * selk [[buffer(3)]],
        device float * wk [[buffer(4)]],
        uint2 g [[thread_position_in_grid]]) {
    if (g.x >= a.k) return;
    const ulong i16 = (ulong)g.y * a.n_used + g.x, ik = (ulong)g.y * a.k + g.x;
    const float w = w16[i16];
    const bool keep = !(a.thr > 0.0f) || w > a.thr;
    selk[ik] = keep ? sel16[i16] : -1;
    wk[ik] = keep ? w : 0.0f;
}

// kernel_hy4_q8u8_mm_{f32,f16} (llms 12-08, HY4_Q8U8_LIST): Neon's q8u8_dec_impl (the serving shim's 5-8-row Q8U8 path, hy4_q8u8_turbo_shim_super_v7_kpool_rpsmall.mm
// lines 154-249) for ds4 at EVERY row count -- one simdgroup a K slice of a 32-output tile, each lane loading its own weights from the U8 layout (tmp/20261207_atom/
// make_parity_u8.py) straight into simdgroup-matrix elements, the batch in tiles of 8 rows (grid z), the NSG partials summed in a fixed order. A row's arithmetic depends
// only on the matrix's shape (NSG), never on the row count or on the other rows: decode, verify and prefill compute a row alike. f32: weights int8 x fp16 scale and the
// activations in float, float matrices (no rounding beyond the MMA's own sums); f16: Neon's half matrices (activations rounded to half).
inline short hy4u_fm(ushort l) { return ((l / 4) & 4) + ((l / 2) % 4); }
inline short hy4u_fn(ushort l) { return ((l / 4) & 2) * 2 + (l % 2) * 2; }
struct hy4_u8_args {
    int M;
    int K;
    int B;
    int nb11_elems;
    int ne0;
    int nsg;
    int gz;
    int x_head;
    int dst_head;
    int pad_;
    ulong w_head_bytes;
};
template <typename T, typename M8>
inline void hy4_q8u8_mm_impl(constant hy4_u8_args & a, device const char * W_q8_raw, device const char * W_sc_raw, device const float * src1, device float * dst,
                             threadgroup float * red, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = (short)a.nsg, fm = hy4u_fm(tiisg);
    /* grid z: head x row tile (heads = 1 for a 2-D matrix: gz = the row tiles); a head's U8 block, input and output are offset by its index */
    /* HY4_U8_ROWFAST (llms 12-08, apply_u8order.py): a.pad_ != 0 means the grid is (row tiles, out tiles, heads) -- same tile, same arithmetic */
    const bool rf = a.pad_ != 0;
    const uint gx = rf ? tgpig.y : tgpig.x, gzz = rf ? tgpig.z * (uint)a.gz + tgpig.x : tgpig.z;
    const int hd = (int)gzz / a.gz, tile = (int)gzz - hd * a.gz;
    W_q8_raw += (ulong)hd * a.w_head_bytes; W_sc_raw += (ulong)hd * a.w_head_bytes;
    src1 += (ulong)hd * (ulong)a.x_head; dst += (ulong)hd * (ulong)a.dst_head;
    const int i01 = (int)gx * 32, i11 = tile * 8, nb32 = a.K >> 5;
    const int b_per_sg = (nb32 + NSG - 1) / NSG;
    const int ib_lo = (int)sgitg * b_per_sg, ib_hi = min(nb32, ib_lo + b_per_sg);
    device const uint4 * q8_base = (device const uint4 *)W_q8_raw + (ulong)gx * (ulong)nb32 * 64ul + (ulong)tiisg;
    device const half4 * s_base  = (device const half4 *)W_sc_raw + (ulong)gx * (ulong)nb32 * 8ul + (ulong)fm;
    const ulong stride = (ulong)a.nb11_elems;
    const short fn = hy4u_fn(tiisg);
    const ulong row0 = (ulong)min(i11 + (int)fn + 0, a.B - 1) * stride + (ulong)(2 * fm);
    const ulong row1 = (ulong)min(i11 + (int)fn + 1, a.B - 1) * stride + (ulong)(2 * fm);
    simdgroup_float8x8 acc[4];
    for (int t = 0; t < 4; ++t) acc[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (int ib = ib_lo; ib < ib_hi; ++ib) {
        const uint4 q01 = q8_base[(ulong)ib * 64ul +  0ul];
        const uint4 q23 = q8_base[(ulong)ib * 64ul + 32ul];
        const half4 sc4 = s_base[(ulong)ib * 8ul];
        const uint2 qc[4] = { uint2(q01.x, q01.y), uint2(q01.z, q01.w), uint2(q23.x, q23.y), uint2(q23.z, q23.w) };
        const half sc[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
        const ulong yo = (ulong)ib * 32ul;
        const float2 f00 = *(device const float2 *)(src1 + row0 + yo +  0);
        const float2 f10 = *(device const float2 *)(src1 + row0 + yo + 16);
        const float2 f01 = *(device const float2 *)(src1 + row1 + yo +  0);
        const float2 f11 = *(device const float2 *)(src1 + row1 + yo + 16);
        const vec<T, 2> b00 = vec<T, 2>(f00), b10 = vec<T, 2>(f10), b01 = vec<T, 2>(f01), b11 = vec<T, 2>(f11);
        for (int t = 0; t < 4; ++t) {
            const T dc = T(sc[t]);
            const vec<T, 4> h_lo = vec<T, 4>(as_type<char4>(qc[t].x)) * dc;
            const vec<T, 4> h_hi = vec<T, 4>(as_type<char4>(qc[t].y)) * dc;
            M8 ma0, ma1, ma2, ma3, mb;
            ma0.thread_elements()[0] = h_lo.x; ma0.thread_elements()[1] = h_lo.y;
            ma1.thread_elements()[0] = h_lo.z; ma1.thread_elements()[1] = h_lo.w;
            ma2.thread_elements()[0] = h_hi.x; ma2.thread_elements()[1] = h_hi.y;
            ma3.thread_elements()[0] = h_hi.z; ma3.thread_elements()[1] = h_hi.w;
            mb.thread_elements()[0] = b00.x; mb.thread_elements()[1] = b01.x; simdgroup_multiply_accumulate(acc[t], ma0, mb, acc[t]);
            mb.thread_elements()[0] = b00.y; mb.thread_elements()[1] = b01.y; simdgroup_multiply_accumulate(acc[t], ma1, mb, acc[t]);
            mb.thread_elements()[0] = b10.x; mb.thread_elements()[1] = b11.x; simdgroup_multiply_accumulate(acc[t], ma2, mb, acc[t]);
            mb.thread_elements()[0] = b10.y; mb.thread_elements()[1] = b11.y; simdgroup_multiply_accumulate(acc[t], ma3, mb, acc[t]);
        }
    }
    for (int t = 0; t < 4; ++t) {
        red[(sgitg * 4 + t) * 64 + 2 * tiisg + 0] = acc[t].thread_elements()[0];
        red[(sgitg * 4 + t) * 64 + 2 * tiisg + 1] = acc[t].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short idx = sgitg * 32 + tiisg; idx < 256; idx += NSG * 32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) sum += red[sg * 256 + idx];
        const short t = idx >> 6, l = (idx & 63) >> 1, e = idx & 1;
        const int r0 = i01 + 8 * t + hy4u_fm(l), r1 = i11 + hy4u_fn(l) + e;
        if (r0 < a.M && r1 < a.B) dst[(ulong)r1 * (ulong)a.ne0 + (ulong)r0] = sum;
    }
}
kernel void kernel_hy4_q8u8_mm_f32(constant hy4_u8_args & a [[buffer(0)]], device const char * W_q [[buffer(1)]], device const char * W_s [[buffer(2)]],
                                   device const float * src1 [[buffer(3)]], device float * dst [[buffer(4)]], threadgroup float * red [[threadgroup(0)]],
                                   uint3 g [[threadgroup_position_in_grid]], ushort l [[thread_index_in_simdgroup]], ushort s [[simdgroup_index_in_threadgroup]]) {
    hy4_q8u8_mm_impl<float, simdgroup_float8x8>(a, W_q, W_s, src1, dst, red, g, l, s);
}
kernel void kernel_hy4_q8u8_mm_f16(constant hy4_u8_args & a [[buffer(0)]], device const char * W_q [[buffer(1)]], device const char * W_s [[buffer(2)]],
                                   device const float * src1 [[buffer(3)]], device float * dst [[buffer(4)]], threadgroup float * red [[threadgroup(0)]],
                                   uint3 g [[threadgroup_position_in_grid]], ushort l [[thread_index_in_simdgroup]], ushort s [[simdgroup_index_in_threadgroup]]) {
    hy4_q8u8_mm_impl<half, simdgroup_half8x8>(a, W_q, W_s, src1, dst, red, g, l, s);
}

// kernel_hy4_group_rows_n (llms 12-08, HY4_IDX_BATCH): kernel_hy4_group_rows for n rows -- a threadgroup a row (grid x): row t at position p0 + t with its own
// g_cur = pos / kp, its chosen groups at chosen + t * chosen_stride and its list at rows + t * rows_stride; a row's steps are the one-row kernel's
struct hy4_group_rows_n_args {
    uint kp;
    uint p0;
    uint top;
    uint chosen_stride;
    uint rows_stride;
};
kernel void kernel_hy4_group_rows_n(
        constant hy4_group_rows_n_args & a [[buffer(0)]],
        device const int * chosen [[buffer(1)]],
        device       int * rows   [[buffer(2)]],
        threadgroup  uint * cnt   [[threadgroup(0)]],
        threadgroup  uchar * mark [[threadgroup(1)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        uint nt  [[threads_per_threadgroup]]) {
    const uint pos = a.p0 + tg, g_cur = pos / a.kp;
    chosen += (ulong)tg * a.chosen_stride;
    rows += (ulong)tg * a.rows_stride;
    for (uint g = tid; g < g_cur; g += nt) mark[g] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = tid; k < a.top; k += nt) {
        const int g = chosen[k];
        if (g >= 0 && (uint)g < g_cur) mark[g] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint chunk = (g_cur + nt - 1) / nt, g0 = min(tid * chunk, g_cur), g1 = min(g0 + chunk, g_cur);
    uint c = 0;
    for (uint g = g0; g < g1; g++) c += mark[g];
    cnt[tid] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint run = 0;
        for (uint t = 0; t < nt; t++) { const uint v = cnt[t]; cnt[t] = run; run += v; }
        cnt[nt] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint o = cnt[tid] * a.kp;
    for (uint g = g0; g < g1; g++) {
        if (!mark[g]) continue;
        for (uint k = 0; k < a.kp; k++) rows[o + k] = (int)(g * a.kp + k);
        o += a.kp;
    }
    const uint base = cnt[nt] * a.kp, t0 = g_cur * a.kp;
    for (uint i = t0 + tid; i <= pos; i += nt) rows[base + (i - t0)] = (int)i;
}

// HY4_FA_PREFILL's mask (llms 12-08): a pass's n rows (positions p0 + t) over its keys (cells k0 + j). kernel_hy4_fa_mask_fill writes the window / causal rule,
// or -inf everywhere when the rows carry selected lists (use_rows); kernel_hy4_fa_mask_rows (a threadgroup a row) then opens each row's listed cells.
struct hy4_fa_mask_args {
    uint n_keys;
    uint k0;
    uint p0;
    uint window;
    uint use_rows;
    uint rows_stride;
    uint n_rows;
    uint rpp;   // llms 12-08 HY4_FA_HR: rows a position (heads as rows: n_head); 0 = 1
};
kernel void kernel_hy4_fa_mask_fill(
        constant hy4_fa_mask_args & a [[buffer(0)]],
        device half * mask [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, t = gid.y;
    if (j >= a.n_keys || t >= a.n_rows) return;
    const uint c = a.k0 + j, pos = a.p0 + t / max(a.rpp, 1u);
    const bool ok = !a.use_rows && c <= pos && (a.window == 0u || c + a.window > pos);
    mask[(ulong)t * a.n_keys + j] = ok ? half(0.0h) : half(-INFINITY);
}
kernel void kernel_hy4_fa_mask_rows(
        constant hy4_fa_mask_args & a [[buffer(0)]],
        device half * mask [[buffer(1)]],
        device const int * rows [[buffer(2)]],
        device const int * rows_n [[buffer(3)]],
        uint tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint nt [[threads_per_threadgroup]]) {
    const uint t = tg;
    if (t >= a.n_rows) return;
    const uint tl = t / max(a.rpp, 1u);
    const uint cnt = (uint)rows_n[tl];
    device const int * rl = rows + (ulong)tl * a.rows_stride;
    for (uint i = tid; i < cnt; i += nt) {
        const int c = rl[i];
        if (c >= (int)a.k0 && (uint)(c - (int)a.k0) < a.n_keys) mask[(ulong)t * a.n_keys + (uint)(c - (int)a.k0)] = half(0.0h);
    }
}

// ---- llms 12-08 HY4_GRPEXP (work/20261207_ds4hy4/apply_grpexp.py): the vendor shim's grouped prefill expert kernels (models/neonfw/v1281a/
// hy4_q8u8_turbo_shim_super_v7_kpool_rpsmall.mm: k_my_gus_w32 and k_my_dn_cw, NEON_PFX bits 1 and 2 of the serving default) copied verbatim but for their
// names, their argument structs' names and alpha's address space (constant: the host passes the 12 taps by setBytes). Each expert's weights are dequantized
// into half tiles once a tile of up to 32 of its (row, slot) pairs and multiplied by simdgroup MMA with half accumulators -- the vendor's precision class.
struct hy4g_mm_args { uint M, K, ne11, ne20, ne21, nb11_elem, nb12_elem, nb1_f32, nb2_f32, exp_stride_u2; float gain; uint src1_is_f16; };
struct hy4g_gus_args { uint M, K, ne11, ne20, ne21, nb11_f32, nb12_f32, nb1_elem, nb2_elem, exp_stride_u2; float gain; uint dst_is_f16; int has_limit; float limit; };

kernel void kernel_hy4g_gus(
        constant hy4g_gus_args & a         [[buffer(0)]],
        device const uint2     * P_gate    [[buffer(1)]],
        device const half      * S_gate    [[buffer(2)]],
        device const uint2     * P_up      [[buffer(3)]],
        device const half      * S_up      [[buffer(4)]],
        constant float         * alpha     [[buffer(5)]],
        device const float     * src1      [[buffer(6)]],
        device       float     * dst       [[buffer(7)]],
        device const uint      * tile_meta [[buffer(8)]],
        device const uint      * slot_lst  [[buffer(9)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint ti = tgpig.y;
    if (ti >= tile_meta[0]) return;

    const uint eid   = tile_meta[1u + 3u * ti + 0u];
    const uint s_off = tile_meta[1u + 3u * ti + 1u];
    const uint m_cnt = tile_meta[1u + 3u * ti + 2u]; // 1..32
    const uint row0  = tgpig.x * 64u;
    if (row0 >= a.M) return;

    const uint tid = (uint)sgitg * 32u + (uint)tiisg; // 0..255
    device half * dst_f16 = (device half *)dst;

    if (eid >= 512u) {
        for (uint idx = tid; idx < 64u * m_cnt; idx += 256u) {
            const uint lr = idx / m_cnt;
            const uint ln = idx % m_cnt;
            const uint gr = row0 + lr;
            if (gr < a.M) {
                const uint s = slot_lst[s_off + ln];
                const ulong o = (ulong)(s / a.ne20) * a.nb2_elem + (ulong)(s % a.ne20) * a.nb1_elem + gr;
                if (a.dst_is_f16 != 0u) dst_f16[o] = half(0.0h);
                else                    dst[o]     = 0.0f;
            }
        }
        return;
    }

    const uint nw = a.K >> 5;
    const uint nb = a.K >> 8;

    threadgroup half sa_g[64 * 32]; // 4,096 B
    threadgroup half sa_u[64 * 32]; // 4,096 B
    threadgroup half sb[32 * 32];   // 2,048 B
    threadgroup half te[64];        // 128 B
    threadgroup half to[64];        // 128 B
    threadgroup uint sl_tok[32];    // 128 B
    threadgroup uint sl_idx[32];    // 128 B

    if (tid < 64u) {
        float se = 0.0f, so = 0.0f;
        for (uint j = 0u; j < 6u; ++j) {
            se += alpha[2u * j + 0u] * (((tid >> j) & 1u) ? 1.0f : -1.0f);
            so += alpha[2u * j + 1u] * (((tid >> j) & 1u) ? 1.0f : -1.0f);
        }
        te[tid] = half(se);
        to[tid] = half(so);
    } else if (tid < 96u) {
        const uint r = tid - 64u;
        if (r < m_cnt) {
            const uint s = slot_lst[s_off + r];
            sl_tok[r] = s / a.ne20;
            sl_idx[r] = s % a.ne20;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong p_exp_off  = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2) : ((ulong)eid * a.M * nw);
    const ulong sc_exp_off = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2 * 4ul) : ((ulong)eid * a.M * nb);
    device const uint2 * Pg_e  = P_gate + p_exp_off;
    device const half  * Sg_e  = S_gate + sc_exp_off;
    device const uint2 * Pu_e  = P_up   + p_exp_off;
    device const half  * Su_e  = S_up   + sc_exp_off;

    const uint sg_m = (uint)(sgitg & 3);  // 0..3 -> 16 rows each
    const uint sg_n = (uint)(sgitg >> 2); // 0..1 -> 16 cols each
    const bool sg_active = (sg_n == 0u) || (m_cnt > 16u);
    const bool has_ni1   = (m_cnt > (sg_n * 16u + 8u));

    // ONLY 4 + 4 = 8 half8x8 accumulators per SG -> ZERO register spill!
    simdgroup_half8x8 mg[4];
    simdgroup_half8x8 mu[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        mg[i] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
        mu[i] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    }

    const uint w_row = tid >> 2;  // 0..63
    const uint w_q   = tid & 3u;  // 0..3 -> 8 cols
    const uint g_row = row0 + w_row;
    const bool row_ok = (g_row < a.M);
    const half gain_h = half(a.gain);

    // 256 threads load sb[32*32] = 1024 halves -> 4 elems/thread (coalesced float4!)
    const uint b_n = tid >> 3;    // 0..31 token
    const uint b_q = tid & 7u;    // 0..7 -> 4 K-cols
    const bool tok_ok = (b_n < m_cnt);
    device const float * x_ptr = tok_ok
        ? (src1 + (ulong)sl_tok[b_n] * a.nb12_f32 + (ulong)(sl_idx[b_n] % a.ne11) * a.nb11_f32)
        : src1;

    for (uint w = 0u; w < nw; ++w) {
        const uint blk   = w >> 3;
        const uint w_loc = w & 7u;
        const uint w_nxt = (blk << 3) | ((w_loc + 1u) & 7u);

        // 1. Load sb[32*32] + dequant BOTH gate->sa_g AND up->sa_u before ONE barrier!
        const uint k0 = (w << 5) + b_q * 4u;
        if (tok_ok) {
            const half4 h0 = half4(*(device const float4 *)(x_ptr + k0));
            sb[(b_q * 4u + 0u) * 32u + b_n] = h0[0];
            sb[(b_q * 4u + 1u) * 32u + b_n] = h0[1];
            sb[(b_q * 4u + 2u) * 32u + b_n] = h0[2];
            sb[(b_q * 4u + 3u) * 32u + b_n] = h0[3];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) sb[(b_q * 4u + i) * 32u + b_n] = half(0.0h);
        }

        const uint c0 = w_q * 8u;
        threadgroup half * dst_g = sa_g + w_row * 32u + c0;
        threadgroup half * dst_u = sa_u + w_row * 32u + c0;
        if (row_ok) {
            const uint row_w0 = g_row * nw + w;
            const uint row_w1 = g_row * nw + w_nxt;
            const uint sc_idx = g_row * nb + blk;
            {
                const uint2 cur = Pg_e[row_w0];
                uint pe32, po32;
                if (w_q < 3u) { pe32 = cur.x >> c0; po32 = cur.y >> c0; }
                else { const uint2 nxt = Pg_e[row_w1]; pe32 = (cur.x >> 24) | ((nxt.x & 0x1Fu) << 8); po32 = (cur.y >> 24) | ((nxt.y & 0x1Fu) << 8); }
                const half sc = Sg_e[sc_idx] * gain_h;
                half wv[8];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) wv[i] = sc * (te[(pe32 >> i) & 0x3Fu] + to[(po32 >> i) & 0x3Fu]);
                ((threadgroup half4 *)dst_g)[0] = half4(wv[0], wv[1], wv[2], wv[3]);
                ((threadgroup half4 *)dst_g)[1] = half4(wv[4], wv[5], wv[6], wv[7]);
            }
            {
                const uint2 cur = Pu_e[row_w0];
                uint pe32, po32;
                if (w_q < 3u) { pe32 = cur.x >> c0; po32 = cur.y >> c0; }
                else { const uint2 nxt = Pu_e[row_w1]; pe32 = (cur.x >> 24) | ((nxt.x & 0x1Fu) << 8); po32 = (cur.y >> 24) | ((nxt.y & 0x1Fu) << 8); }
                const half sc = Su_e[sc_idx] * gain_h;
                half wv[8];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) wv[i] = sc * (te[(pe32 >> i) & 0x3Fu] + to[(po32 >> i) & 0x3Fu]);
                ((threadgroup half4 *)dst_u)[0] = half4(wv[0], wv[1], wv[2], wv[3]);
                ((threadgroup half4 *)dst_u)[1] = half4(wv[4], wv[5], wv[6], wv[7]);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) { dst_g[i] = half(0.0h); dst_u[i] = half(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Single-pass MMA: load mb ONCE per ks and reuse for BOTH gate & up!
        if (sg_active) {
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 mb0, mb1;
                simdgroup_load(mb0, sb + ks * 32u + (sg_n * 16u + 0u), 32u);
                if (has_ni1) simdgroup_load(mb1, sb + ks * 32u + (sg_n * 16u + 8u), 32u);

                simdgroup_half8x8 mag0, mag1;
                simdgroup_load(mag0, sa_g + (sg_m * 16u + 0u) * 32u + ks, 32u);
                simdgroup_load(mag1, sa_g + (sg_m * 16u + 8u) * 32u + ks, 32u);
                simdgroup_multiply_accumulate(mg[0], mag0, mb0, mg[0]);
                simdgroup_multiply_accumulate(mg[2], mag1, mb0, mg[2]);
                if (has_ni1) {
                    simdgroup_multiply_accumulate(mg[1], mag0, mb1, mg[1]);
                    simdgroup_multiply_accumulate(mg[3], mag1, mb1, mg[3]);
                }

                simdgroup_half8x8 mau0, mau1;
                simdgroup_load(mau0, sa_u + (sg_m * 16u + 0u) * 32u + ks, 32u);
                simdgroup_load(mau1, sa_u + (sg_m * 16u + 8u) * 32u + ks, 32u);
                simdgroup_multiply_accumulate(mu[0], mau0, mb0, mu[0]);
                simdgroup_multiply_accumulate(mu[2], mau1, mb0, mu[2]);
                if (has_ni1) {
                    simdgroup_multiply_accumulate(mu[1], mau0, mb1, mu[1]);
                    simdgroup_multiply_accumulate(mu[3], mau1, mb1, mu[3]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. 1-PASS parallel epilogue: ALL 8 SGs store simultaneously into sa_g[64*32] & sa_u[64*32]!
    if (sg_active) {
        simdgroup_store(mg[0], sa_g + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 0u), 32u);
        simdgroup_store(mg[2], sa_g + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 0u), 32u);
        simdgroup_store(mu[0], sa_u + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 0u), 32u);
        simdgroup_store(mu[2], sa_u + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 0u), 32u);
        if (has_ni1) {
            simdgroup_store(mg[1], sa_g + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 8u), 32u);
            simdgroup_store(mg[3], sa_g + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 8u), 32u);
            simdgroup_store(mu[1], sa_u + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 8u), 32u);
            simdgroup_store(mu[3], sa_u + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 8u), 32u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 64u * m_cnt; idx += 256u) {
        const uint lr = idx / m_cnt;
        const uint ln = idx % m_cnt;
        const uint gr = row0 + lr;
        if (gr < a.M) {
            const float g = (float)sa_g[lr * 32u + ln];
            const float u = (float)sa_u[lr * 32u + ln];
            const float gc = a.has_limit ? min(g, a.limit) : g;
            const float uc = a.has_limit ? clamp(u, -a.limit, a.limit) : u;
            const float y = (gc / (1.0f + exp(-gc))) * uc;
            const ulong o = (ulong)sl_tok[ln] * a.nb2_elem + (ulong)sl_idx[ln] * a.nb1_elem + gr;
            if (a.dst_is_f16 != 0u) dst_f16[o] = half(y);
            else                    dst[o]     = y;
        }
    }
}

kernel void kernel_hy4g_dn(
        constant hy4g_mm_args & a         [[buffer(0)]],
        device const uint2    * P_bits    [[buffer(1)]],
        device const half     * sc_buf    [[buffer(2)]],
        constant float         * alpha     [[buffer(3)]],
        device const float    * src1      [[buffer(4)]],
        device       float    * dst       [[buffer(5)]],
        device const uint     * tile_meta [[buffer(6)]],
        device const uint     * slot_lst  [[buffer(7)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint ti = tgpig.y;
    if (ti >= tile_meta[0]) return;

    const uint eid   = tile_meta[1u + 3u * ti + 0u];
    const uint s_off = tile_meta[1u + 3u * ti + 1u];
    const uint m_cnt = tile_meta[1u + 3u * ti + 2u]; // 1..32
    const uint row0  = tgpig.x * 64u;
    if (row0 >= a.M) return;

    const uint tid = (uint)sgitg * 32u + (uint)tiisg; // 0..127

    // Astra #1 fix: explicitly zero-fill invalid / negative expert slots (bucket eid >= 512)!
    if (eid >= 512u) {
        for (uint idx = tid; idx < 64u * m_cnt; idx += 128u) {
            const uint lr = idx / m_cnt;
            const uint ln = idx % m_cnt;
            const uint gr = row0 + lr;
            if (gr < a.M) {
                const uint s = slot_lst[s_off + ln];
                dst[(ulong)(s / a.ne20) * a.nb2_f32 + (ulong)(s % a.ne20) * a.nb1_f32 + gr] = 0.0f;
            }
        }
        return;
    }

    const uint nw = a.K >> 5; // 48
    const uint nb = a.K >> 8; // 6

    threadgroup half sa[64 * 32]; // 4,096 B: [m_loc][k_loc]
    threadgroup half sb[32 * 32]; // 2,048 B: [k_loc][n_loc] (HALF of M64!)
    threadgroup half te[64];      // 128 B
    threadgroup half to[64];      // 128 B
    threadgroup uint sl_tok[32];  // 128 B
    threadgroup uint sl_idx[32];  // 128 B

    if (tid < 64u) {
        float se = 0.0f, so = 0.0f;
        for (uint j = 0u; j < 6u; ++j) {
            se += alpha[2u * j + 0u] * (((tid >> j) & 1u) ? 1.0f : -1.0f);
            so += alpha[2u * j + 1u] * (((tid >> j) & 1u) ? 1.0f : -1.0f);
        }
        te[tid] = half(se);
        to[tid] = half(so);
    } else if (tid < 96u) {
        const uint r = tid - 64u;
        if (r < m_cnt) {
            const uint s = slot_lst[s_off + r];
            sl_tok[r] = s / a.ne20;
            sl_idx[r] = s % a.ne20;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong p_exp_off  = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2) : ((ulong)eid * a.M * nw);
    const ulong sc_exp_off = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2 * 4ul) : ((ulong)eid * a.M * nb);
    device const uint2 * P_e  = P_bits + p_exp_off;
    device const half  * sc_e = sc_buf + sc_exp_off;

    // ALL 4 SGs are 100% active: sg_m = sgitg (0..3 -> 16 rows each x 32 cols)!
    const uint sg_m = (uint)sgitg;
    simdgroup_half8x8 mc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));

    // 128 threads -> 64 rows x 2 halves of 16 weights (2x fewer P_e/sc_e loads than M64!)
    const uint w_row = tid >> 1;       // 0..63
    const uint w_q   = tid & 1u;       // 0..1 -> 16 cols [16*w_q .. +15]
    const uint g_row = row0 + w_row;
    const bool row_ok = (g_row < a.M);
    const half gain_h = half(a.gain);

    // 128 threads -> 32 tokens x 4 chunks of 8 K-cols (100% coalesced, ZERO idle threads!)
    const uint b_n = tid >> 2;         // 0..31
    const uint b_q = tid & 3u;         // 0..3 -> 8 K-cols
    const bool tok_ok = (b_n < m_cnt);
    const ulong x_elem_off = tok_ok
        ? ((ulong)sl_tok[b_n] * a.nb12_elem + (ulong)(sl_idx[b_n] % a.ne11) * a.nb11_elem)
        : 0ul;
    device const float * x_ptr_f32 = src1 + x_elem_off;
    device const half  * x_ptr_f16 = ((device const half *)src1) + x_elem_off;

    // llms k_my_dn32_cw: the K loop by tile token count, constant MMA widths of 1 / 2 / 3 / 4 blocks of 8 columns
    if (m_cnt <= 8u) {
    for (uint w = 0u; w < nw; ++w) {
        const uint blk   = w >> 3;
        const uint w_loc = w & 7u;
        const uint w_nxt = (blk << 3) | ((w_loc + 1u) & 7u);

        if (row_ok) {
            // llms k_my_dn32_w32: this thread's 16 columns from ONE 32-bit window (bits c0 .. c0 + 20 of the 64-bit word), indices as 32-bit
            const uint2 cur = P_e[g_row * nw + w];
            uint pe32, po32;
            if (w_q == 0u) { pe32 = cur.x; po32 = cur.y; }
            else { const uint2 nxt = P_e[g_row * nw + w_nxt]; pe32 = (cur.x >> 16) | ((nxt.x & 0x1Fu) << 16); po32 = (cur.y >> 16) | ((nxt.y & 0x1Fu) << 16); }
            const half sc = sc_e[g_row * nb + blk] * gain_h;
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                dst_a[i] = sc * (te[(pe32 >> i) & 0x3Fu] + to[(po32 >> i) & 0x3Fu]);
            }
        } else {
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) dst_a[i] = half(0.0h);
        }

        const uint k0 = (w << 5) + b_q * 8u;
        if (tok_ok) {
            half4 h0, h1;
            if (a.src1_is_f16 != 0u) {
                h0 = *(device const half4 *)(x_ptr_f16 + k0);
                h1 = *(device const half4 *)(x_ptr_f16 + k0 + 4u);
            } else {
                h0 = half4(*(device const float4 *)(x_ptr_f32 + k0));
                h1 = half4(*(device const float4 *)(x_ptr_f32 + k0 + 4u));
            }
            sb[(b_q * 8u + 0u) * 32u + b_n] = h0[0];
            sb[(b_q * 8u + 1u) * 32u + b_n] = h0[1];
            sb[(b_q * 8u + 2u) * 32u + b_n] = h0[2];
            sb[(b_q * 8u + 3u) * 32u + b_n] = h0[3];
            sb[(b_q * 8u + 4u) * 32u + b_n] = h1[0];
            sb[(b_q * 8u + 5u) * 32u + b_n] = h1[1];
            sb[(b_q * 8u + 6u) * 32u + b_n] = h1[2];
            sb[(b_q * 8u + 7u) * 32u + b_n] = h1[3];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sb[(b_q * 8u + i) * 32u + b_n] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tensor-Core MMA: A[16x32] * B[32x32] -> C[16x32]
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, sa + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sa + (sg_m * 16u + 8u) * 32u + ks, 32u);
            #pragma unroll
            for (uint ni = 0u; ni < 1u; ++ni) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sb + ks * 32u + ni * 8u, 32u);
                simdgroup_multiply_accumulate(mc[0u * 4u + ni], ma0, mb, mc[0u * 4u + ni]);
                simdgroup_multiply_accumulate(mc[1u * 4u + ni], ma1, mb, mc[1u * 4u + ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    } else if (m_cnt <= 16u) {
    for (uint w = 0u; w < nw; ++w) {
        const uint blk   = w >> 3;
        const uint w_loc = w & 7u;
        const uint w_nxt = (blk << 3) | ((w_loc + 1u) & 7u);

        if (row_ok) {
            // llms k_my_dn32_w32: this thread's 16 columns from ONE 32-bit window (bits c0 .. c0 + 20 of the 64-bit word), indices as 32-bit
            const uint2 cur = P_e[g_row * nw + w];
            uint pe32, po32;
            if (w_q == 0u) { pe32 = cur.x; po32 = cur.y; }
            else { const uint2 nxt = P_e[g_row * nw + w_nxt]; pe32 = (cur.x >> 16) | ((nxt.x & 0x1Fu) << 16); po32 = (cur.y >> 16) | ((nxt.y & 0x1Fu) << 16); }
            const half sc = sc_e[g_row * nb + blk] * gain_h;
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                dst_a[i] = sc * (te[(pe32 >> i) & 0x3Fu] + to[(po32 >> i) & 0x3Fu]);
            }
        } else {
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) dst_a[i] = half(0.0h);
        }

        const uint k0 = (w << 5) + b_q * 8u;
        if (tok_ok) {
            half4 h0, h1;
            if (a.src1_is_f16 != 0u) {
                h0 = *(device const half4 *)(x_ptr_f16 + k0);
                h1 = *(device const half4 *)(x_ptr_f16 + k0 + 4u);
            } else {
                h0 = half4(*(device const float4 *)(x_ptr_f32 + k0));
                h1 = half4(*(device const float4 *)(x_ptr_f32 + k0 + 4u));
            }
            sb[(b_q * 8u + 0u) * 32u + b_n] = h0[0];
            sb[(b_q * 8u + 1u) * 32u + b_n] = h0[1];
            sb[(b_q * 8u + 2u) * 32u + b_n] = h0[2];
            sb[(b_q * 8u + 3u) * 32u + b_n] = h0[3];
            sb[(b_q * 8u + 4u) * 32u + b_n] = h1[0];
            sb[(b_q * 8u + 5u) * 32u + b_n] = h1[1];
            sb[(b_q * 8u + 6u) * 32u + b_n] = h1[2];
            sb[(b_q * 8u + 7u) * 32u + b_n] = h1[3];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sb[(b_q * 8u + i) * 32u + b_n] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tensor-Core MMA: A[16x32] * B[32x32] -> C[16x32]
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, sa + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sa + (sg_m * 16u + 8u) * 32u + ks, 32u);
            #pragma unroll
            for (uint ni = 0u; ni < 2u; ++ni) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sb + ks * 32u + ni * 8u, 32u);
                simdgroup_multiply_accumulate(mc[0u * 4u + ni], ma0, mb, mc[0u * 4u + ni]);
                simdgroup_multiply_accumulate(mc[1u * 4u + ni], ma1, mb, mc[1u * 4u + ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    } else if (m_cnt <= 24u) {
    for (uint w = 0u; w < nw; ++w) {
        const uint blk   = w >> 3;
        const uint w_loc = w & 7u;
        const uint w_nxt = (blk << 3) | ((w_loc + 1u) & 7u);

        if (row_ok) {
            // llms k_my_dn32_w32: this thread's 16 columns from ONE 32-bit window (bits c0 .. c0 + 20 of the 64-bit word), indices as 32-bit
            const uint2 cur = P_e[g_row * nw + w];
            uint pe32, po32;
            if (w_q == 0u) { pe32 = cur.x; po32 = cur.y; }
            else { const uint2 nxt = P_e[g_row * nw + w_nxt]; pe32 = (cur.x >> 16) | ((nxt.x & 0x1Fu) << 16); po32 = (cur.y >> 16) | ((nxt.y & 0x1Fu) << 16); }
            const half sc = sc_e[g_row * nb + blk] * gain_h;
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                dst_a[i] = sc * (te[(pe32 >> i) & 0x3Fu] + to[(po32 >> i) & 0x3Fu]);
            }
        } else {
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) dst_a[i] = half(0.0h);
        }

        const uint k0 = (w << 5) + b_q * 8u;
        if (tok_ok) {
            half4 h0, h1;
            if (a.src1_is_f16 != 0u) {
                h0 = *(device const half4 *)(x_ptr_f16 + k0);
                h1 = *(device const half4 *)(x_ptr_f16 + k0 + 4u);
            } else {
                h0 = half4(*(device const float4 *)(x_ptr_f32 + k0));
                h1 = half4(*(device const float4 *)(x_ptr_f32 + k0 + 4u));
            }
            sb[(b_q * 8u + 0u) * 32u + b_n] = h0[0];
            sb[(b_q * 8u + 1u) * 32u + b_n] = h0[1];
            sb[(b_q * 8u + 2u) * 32u + b_n] = h0[2];
            sb[(b_q * 8u + 3u) * 32u + b_n] = h0[3];
            sb[(b_q * 8u + 4u) * 32u + b_n] = h1[0];
            sb[(b_q * 8u + 5u) * 32u + b_n] = h1[1];
            sb[(b_q * 8u + 6u) * 32u + b_n] = h1[2];
            sb[(b_q * 8u + 7u) * 32u + b_n] = h1[3];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sb[(b_q * 8u + i) * 32u + b_n] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tensor-Core MMA: A[16x32] * B[32x32] -> C[16x32]
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, sa + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sa + (sg_m * 16u + 8u) * 32u + ks, 32u);
            #pragma unroll
            for (uint ni = 0u; ni < 3u; ++ni) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sb + ks * 32u + ni * 8u, 32u);
                simdgroup_multiply_accumulate(mc[0u * 4u + ni], ma0, mb, mc[0u * 4u + ni]);
                simdgroup_multiply_accumulate(mc[1u * 4u + ni], ma1, mb, mc[1u * 4u + ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    } else {
    for (uint w = 0u; w < nw; ++w) {
        const uint blk   = w >> 3;
        const uint w_loc = w & 7u;
        const uint w_nxt = (blk << 3) | ((w_loc + 1u) & 7u);

        if (row_ok) {
            // llms k_my_dn32_w32: this thread's 16 columns from ONE 32-bit window (bits c0 .. c0 + 20 of the 64-bit word), indices as 32-bit
            const uint2 cur = P_e[g_row * nw + w];
            uint pe32, po32;
            if (w_q == 0u) { pe32 = cur.x; po32 = cur.y; }
            else { const uint2 nxt = P_e[g_row * nw + w_nxt]; pe32 = (cur.x >> 16) | ((nxt.x & 0x1Fu) << 16); po32 = (cur.y >> 16) | ((nxt.y & 0x1Fu) << 16); }
            const half sc = sc_e[g_row * nb + blk] * gain_h;
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                dst_a[i] = sc * (te[(pe32 >> i) & 0x3Fu] + to[(po32 >> i) & 0x3Fu]);
            }
        } else {
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) dst_a[i] = half(0.0h);
        }

        const uint k0 = (w << 5) + b_q * 8u;
        if (tok_ok) {
            half4 h0, h1;
            if (a.src1_is_f16 != 0u) {
                h0 = *(device const half4 *)(x_ptr_f16 + k0);
                h1 = *(device const half4 *)(x_ptr_f16 + k0 + 4u);
            } else {
                h0 = half4(*(device const float4 *)(x_ptr_f32 + k0));
                h1 = half4(*(device const float4 *)(x_ptr_f32 + k0 + 4u));
            }
            sb[(b_q * 8u + 0u) * 32u + b_n] = h0[0];
            sb[(b_q * 8u + 1u) * 32u + b_n] = h0[1];
            sb[(b_q * 8u + 2u) * 32u + b_n] = h0[2];
            sb[(b_q * 8u + 3u) * 32u + b_n] = h0[3];
            sb[(b_q * 8u + 4u) * 32u + b_n] = h1[0];
            sb[(b_q * 8u + 5u) * 32u + b_n] = h1[1];
            sb[(b_q * 8u + 6u) * 32u + b_n] = h1[2];
            sb[(b_q * 8u + 7u) * 32u + b_n] = h1[3];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sb[(b_q * 8u + i) * 32u + b_n] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tensor-Core MMA: A[16x32] * B[32x32] -> C[16x32]
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, sa + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sa + (sg_m * 16u + 8u) * 32u + ks, 32u);
            #pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sb + ks * 32u + ni * 8u, 32u);
                simdgroup_multiply_accumulate(mc[0u * 4u + ni], ma0, mb, mc[0u * 4u + ni]);
                simdgroup_multiply_accumulate(mc[1u * 4u + ni], ma1, mb, mc[1u * 4u + ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    }

    // Single-pass epilogue directly through sa[64*32]!
    #pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
        simdgroup_store(mc[0u * 4u + ni], sa + (sg_m * 16u + 0u) * 32u + ni * 8u, 32u);
        simdgroup_store(mc[1u * 4u + ni], sa + (sg_m * 16u + 8u) * 32u + ni * 8u, 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 64u * m_cnt; idx += 128u) {
        const uint lr = idx / m_cnt;
        const uint ln = idx % m_cnt;
        const uint gr = row0 + lr;
        if (gr < a.M) {
            dst[(ulong)sl_tok[ln] * a.nb2_f32 + (ulong)sl_idx[ln] * a.nb1_f32 + gr] = (float)sa[lr * 32u + ln];
        }
    }
}

// kernel_hy4g_tiles (llms 12-08, HY4_GRPEXP): a layer pass's (row, slot) pairs grouped by expert, in row order -- one thread a bucket (512 experts; bucket 512
// holds the dropped pairs, id < 0, which the gus / dn kernels zero-fill): pass 1 counts each bucket's pairs, thread 0 prefixes the counts and the tile counts,
// pass 2 writes each bucket's pairs in z order (z = row x n_used + slot) and its tiles of up to 32 pairs (bucket, offset into slots, count); tiles[0] = the
// number of tiles. The ids are staged through threadgroup memory 2,048 at a time; no atomics, so every pair's tile is the same on every run.
kernel void kernel_hy4g_tiles(constant uint4 & a [[buffer(0)]], device const int32_t * ids [[buffer(1)]], device uint * slots [[buffer(2)]],
                              device uint * tiles [[buffer(3)]], uint tid [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup uint cnt[513];
    threadgroup uint off[513];
    threadgroup uint toff[513];
    threadgroup ushort blk[2048];
    const uint n_sel = a.x, n_used = a.y, nb21 = a.z;
    uint c = 0u;
    for (uint z0 = 0u; z0 < n_sel; z0 += 2048u) {
        const uint nz = min(2048u, n_sel - z0);
        for (uint i = tid; i < nz; i += nt) {
            const uint z = z0 + i;
            const int e = ids[(ulong)(z / n_used) * nb21 + (z % n_used)];
            blk[i] = (ushort)((e < 0 || e >= 512) ? 512 : e);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 513u) for (uint i = 0u; i < nz; ++i) c += (blk[i] == tid) ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 513u) cnt[tid] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint s = 0u, ts = 0u;
        for (uint e = 0u; e < 513u; ++e) { off[e] = s; toff[e] = ts; s += cnt[e]; ts += (cnt[e] + 31u) / 32u; }
        tiles[0] = ts;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint w = tid < 513u ? off[tid] : 0u;
    for (uint z0 = 0u; z0 < n_sel; z0 += 2048u) {
        const uint nz = min(2048u, n_sel - z0);
        for (uint i = tid; i < nz; i += nt) {
            const uint z = z0 + i;
            const int e = ids[(ulong)(z / n_used) * nb21 + (z % n_used)];
            blk[i] = (ushort)((e < 0 || e >= 512) ? 512 : e);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 513u && cnt[tid] > 0u) for (uint i = 0u; i < nz; ++i) if (blk[i] == tid) slots[w++] = z0 + i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 513u && cnt[tid] > 0u) {
        const uint ntl = (cnt[tid] + 31u) / 32u;
        for (uint t = 0u; t < ntl; ++t) {
            const uint ti = toff[tid] + t;
            tiles[1u + 3u * ti + 0u] = tid;
            tiles[1u + 3u * ti + 1u] = off[tid] + 32u * t;
            tiles[1u + 3u * ti + 2u] = min(32u, cnt[tid] - 32u * t);
        }
    }
}

// ---- llms 12-08 HY4_GRPEXP_F32 (work/20261207_ds4hy4/apply_grpexpf.py): kernel_hy4g_gus / kernel_hy4g_dn with FLOAT accumulators -- the same dequantized
// half tiles and half activations, simdgroup_float8x8 accumulators (mixed-precision MMA, as ggml's kernel_mul_mm) staged through float threadgroup arrays
// (og / ou / oc); every other line is the vendor kernel's. hy4_dsgrp_job: the half-accumulator form agreed with the T-MAC path on 0.872 of 3,386 rows.

kernel void kernel_hy4g_gus_f(
        constant hy4g_gus_args & a         [[buffer(0)]],
        device const uint2     * P_gate    [[buffer(1)]],
        device const half      * S_gate    [[buffer(2)]],
        device const uint2     * P_up      [[buffer(3)]],
        device const half      * S_up      [[buffer(4)]],
        constant float         * alpha     [[buffer(5)]],
        device const float     * src1      [[buffer(6)]],
        device       float     * dst       [[buffer(7)]],
        device const uint      * tile_meta [[buffer(8)]],
        device const uint      * slot_lst  [[buffer(9)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint ti = tgpig.y;
    if (ti >= tile_meta[0]) return;

    const uint eid   = tile_meta[1u + 3u * ti + 0u];
    const uint s_off = tile_meta[1u + 3u * ti + 1u];
    const uint m_cnt = tile_meta[1u + 3u * ti + 2u]; // 1..32
    const uint row0  = tgpig.x * 64u;
    if (row0 >= a.M) return;

    const uint tid = (uint)sgitg * 32u + (uint)tiisg; // 0..255
    device half * dst_f16 = (device half *)dst;

    if (eid >= 512u) {
        for (uint idx = tid; idx < 64u * m_cnt; idx += 256u) {
            const uint lr = idx / m_cnt;
            const uint ln = idx % m_cnt;
            const uint gr = row0 + lr;
            if (gr < a.M) {
                const uint s = slot_lst[s_off + ln];
                const ulong o = (ulong)(s / a.ne20) * a.nb2_elem + (ulong)(s % a.ne20) * a.nb1_elem + gr;
                if (a.dst_is_f16 != 0u) dst_f16[o] = half(0.0h);
                else                    dst[o]     = 0.0f;
            }
        }
        return;
    }

    const uint nw = a.K >> 5;
    const uint nb = a.K >> 8;

    threadgroup half sa_g[64 * 32]; // 4,096 B
    threadgroup half sa_u[64 * 32]; // 4,096 B
    threadgroup half sb[32 * 32];   // 2,048 B
    threadgroup float og[64 * 32]; // llms 12-08 HY4_GRPEXP_F32: the float accumulators staged
    threadgroup float ou[64 * 32];
    threadgroup half te[64];        // 128 B
    threadgroup half to[64];        // 128 B
    threadgroup uint sl_tok[32];    // 128 B
    threadgroup uint sl_idx[32];    // 128 B

    if (tid < 64u) {
        float se = 0.0f, so = 0.0f;
        for (uint j = 0u; j < 6u; ++j) {
            se += alpha[2u * j + 0u] * (((tid >> j) & 1u) ? 1.0f : -1.0f);
            so += alpha[2u * j + 1u] * (((tid >> j) & 1u) ? 1.0f : -1.0f);
        }
        te[tid] = half(se);
        to[tid] = half(so);
    } else if (tid < 96u) {
        const uint r = tid - 64u;
        if (r < m_cnt) {
            const uint s = slot_lst[s_off + r];
            sl_tok[r] = s / a.ne20;
            sl_idx[r] = s % a.ne20;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong p_exp_off  = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2) : ((ulong)eid * a.M * nw);
    const ulong sc_exp_off = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2 * 4ul) : ((ulong)eid * a.M * nb);
    device const uint2 * Pg_e  = P_gate + p_exp_off;
    device const half  * Sg_e  = S_gate + sc_exp_off;
    device const uint2 * Pu_e  = P_up   + p_exp_off;
    device const half  * Su_e  = S_up   + sc_exp_off;

    const uint sg_m = (uint)(sgitg & 3);  // 0..3 -> 16 rows each
    const uint sg_n = (uint)(sgitg >> 2); // 0..1 -> 16 cols each
    const bool sg_active = (sg_n == 0u) || (m_cnt > 16u);
    const bool has_ni1   = (m_cnt > (sg_n * 16u + 8u));

    // ONLY 4 + 4 = 8 half8x8 accumulators per SG -> ZERO register spill!
    simdgroup_float8x8 mg[4];
    simdgroup_float8x8 mu[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        mg[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        mu[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint w_row = tid >> 2;  // 0..63
    const uint w_q   = tid & 3u;  // 0..3 -> 8 cols
    const uint g_row = row0 + w_row;
    const bool row_ok = (g_row < a.M);
    const half gain_h = half(a.gain);

    // 256 threads load sb[32*32] = 1024 halves -> 4 elems/thread (coalesced float4!)
    const uint b_n = tid >> 3;    // 0..31 token
    const uint b_q = tid & 7u;    // 0..7 -> 4 K-cols
    const bool tok_ok = (b_n < m_cnt);
    device const float * x_ptr = tok_ok
        ? (src1 + (ulong)sl_tok[b_n] * a.nb12_f32 + (ulong)(sl_idx[b_n] % a.ne11) * a.nb11_f32)
        : src1;

    for (uint w = 0u; w < nw; ++w) {
        const uint blk   = w >> 3;
        const uint w_loc = w & 7u;
        const uint w_nxt = (blk << 3) | ((w_loc + 1u) & 7u);

        // 1. Load sb[32*32] + dequant BOTH gate->sa_g AND up->sa_u before ONE barrier!
        const uint k0 = (w << 5) + b_q * 4u;
        if (tok_ok) {
            const half4 h0 = half4(*(device const float4 *)(x_ptr + k0));
            sb[(b_q * 4u + 0u) * 32u + b_n] = h0[0];
            sb[(b_q * 4u + 1u) * 32u + b_n] = h0[1];
            sb[(b_q * 4u + 2u) * 32u + b_n] = h0[2];
            sb[(b_q * 4u + 3u) * 32u + b_n] = h0[3];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) sb[(b_q * 4u + i) * 32u + b_n] = half(0.0h);
        }

        const uint c0 = w_q * 8u;
        threadgroup half * dst_g = sa_g + w_row * 32u + c0;
        threadgroup half * dst_u = sa_u + w_row * 32u + c0;
        if (row_ok) {
            const uint row_w0 = g_row * nw + w;
            const uint row_w1 = g_row * nw + w_nxt;
            const uint sc_idx = g_row * nb + blk;
            {
                const uint2 cur = Pg_e[row_w0];
                uint pe32, po32;
                if (w_q < 3u) { pe32 = cur.x >> c0; po32 = cur.y >> c0; }
                else { const uint2 nxt = Pg_e[row_w1]; pe32 = (cur.x >> 24) | ((nxt.x & 0x1Fu) << 8); po32 = (cur.y >> 24) | ((nxt.y & 0x1Fu) << 8); }
                const half sc = Sg_e[sc_idx] * gain_h;
                half wv[8];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) wv[i] = sc * (te[(pe32 >> i) & 0x3Fu] + to[(po32 >> i) & 0x3Fu]);
                ((threadgroup half4 *)dst_g)[0] = half4(wv[0], wv[1], wv[2], wv[3]);
                ((threadgroup half4 *)dst_g)[1] = half4(wv[4], wv[5], wv[6], wv[7]);
            }
            {
                const uint2 cur = Pu_e[row_w0];
                uint pe32, po32;
                if (w_q < 3u) { pe32 = cur.x >> c0; po32 = cur.y >> c0; }
                else { const uint2 nxt = Pu_e[row_w1]; pe32 = (cur.x >> 24) | ((nxt.x & 0x1Fu) << 8); po32 = (cur.y >> 24) | ((nxt.y & 0x1Fu) << 8); }
                const half sc = Su_e[sc_idx] * gain_h;
                half wv[8];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) wv[i] = sc * (te[(pe32 >> i) & 0x3Fu] + to[(po32 >> i) & 0x3Fu]);
                ((threadgroup half4 *)dst_u)[0] = half4(wv[0], wv[1], wv[2], wv[3]);
                ((threadgroup half4 *)dst_u)[1] = half4(wv[4], wv[5], wv[6], wv[7]);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) { dst_g[i] = half(0.0h); dst_u[i] = half(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Single-pass MMA: load mb ONCE per ks and reuse for BOTH gate & up!
        if (sg_active) {
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 mb0, mb1;
                simdgroup_load(mb0, sb + ks * 32u + (sg_n * 16u + 0u), 32u);
                if (has_ni1) simdgroup_load(mb1, sb + ks * 32u + (sg_n * 16u + 8u), 32u);

                simdgroup_half8x8 mag0, mag1;
                simdgroup_load(mag0, sa_g + (sg_m * 16u + 0u) * 32u + ks, 32u);
                simdgroup_load(mag1, sa_g + (sg_m * 16u + 8u) * 32u + ks, 32u);
                simdgroup_multiply_accumulate(mg[0], mag0, mb0, mg[0]);
                simdgroup_multiply_accumulate(mg[2], mag1, mb0, mg[2]);
                if (has_ni1) {
                    simdgroup_multiply_accumulate(mg[1], mag0, mb1, mg[1]);
                    simdgroup_multiply_accumulate(mg[3], mag1, mb1, mg[3]);
                }

                simdgroup_half8x8 mau0, mau1;
                simdgroup_load(mau0, sa_u + (sg_m * 16u + 0u) * 32u + ks, 32u);
                simdgroup_load(mau1, sa_u + (sg_m * 16u + 8u) * 32u + ks, 32u);
                simdgroup_multiply_accumulate(mu[0], mau0, mb0, mu[0]);
                simdgroup_multiply_accumulate(mu[2], mau1, mb0, mu[2]);
                if (has_ni1) {
                    simdgroup_multiply_accumulate(mu[1], mau0, mb1, mu[1]);
                    simdgroup_multiply_accumulate(mu[3], mau1, mb1, mu[3]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. 1-PASS parallel epilogue: ALL 8 SGs store simultaneously into sa_g[64*32] & sa_u[64*32]!
    if (sg_active) {
        simdgroup_store(mg[0], og + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 0u), 32u);
        simdgroup_store(mg[2], og + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 0u), 32u);
        simdgroup_store(mu[0], ou + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 0u), 32u);
        simdgroup_store(mu[2], ou + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 0u), 32u);
        if (has_ni1) {
            simdgroup_store(mg[1], og + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 8u), 32u);
            simdgroup_store(mg[3], og + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 8u), 32u);
            simdgroup_store(mu[1], ou + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 8u), 32u);
            simdgroup_store(mu[3], ou + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 8u), 32u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 64u * m_cnt; idx += 256u) {
        const uint lr = idx / m_cnt;
        const uint ln = idx % m_cnt;
        const uint gr = row0 + lr;
        if (gr < a.M) {
            const float g = og[lr * 32u + ln];
            const float u = ou[lr * 32u + ln];
            const float gc = a.has_limit ? min(g, a.limit) : g;
            const float uc = a.has_limit ? clamp(u, -a.limit, a.limit) : u;
            const float y = (gc / (1.0f + exp(-gc))) * uc;
            const ulong o = (ulong)sl_tok[ln] * a.nb2_elem + (ulong)sl_idx[ln] * a.nb1_elem + gr;
            if (a.dst_is_f16 != 0u) dst_f16[o] = half(y);
            else                    dst[o]     = y;
        }
    }
}

kernel void kernel_hy4g_dn_f(
        constant hy4g_mm_args & a         [[buffer(0)]],
        device const uint2    * P_bits    [[buffer(1)]],
        device const half     * sc_buf    [[buffer(2)]],
        constant float         * alpha     [[buffer(3)]],
        device const float    * src1      [[buffer(4)]],
        device       float    * dst       [[buffer(5)]],
        device const uint     * tile_meta [[buffer(6)]],
        device const uint     * slot_lst  [[buffer(7)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint ti = tgpig.y;
    if (ti >= tile_meta[0]) return;

    const uint eid   = tile_meta[1u + 3u * ti + 0u];
    const uint s_off = tile_meta[1u + 3u * ti + 1u];
    const uint m_cnt = tile_meta[1u + 3u * ti + 2u]; // 1..32
    const uint row0  = tgpig.x * 64u;
    if (row0 >= a.M) return;

    const uint tid = (uint)sgitg * 32u + (uint)tiisg; // 0..127

    // Astra #1 fix: explicitly zero-fill invalid / negative expert slots (bucket eid >= 512)!
    if (eid >= 512u) {
        for (uint idx = tid; idx < 64u * m_cnt; idx += 128u) {
            const uint lr = idx / m_cnt;
            const uint ln = idx % m_cnt;
            const uint gr = row0 + lr;
            if (gr < a.M) {
                const uint s = slot_lst[s_off + ln];
                dst[(ulong)(s / a.ne20) * a.nb2_f32 + (ulong)(s % a.ne20) * a.nb1_f32 + gr] = 0.0f;
            }
        }
        return;
    }

    const uint nw = a.K >> 5; // 48
    const uint nb = a.K >> 8; // 6

    threadgroup half sa[64 * 32]; // 4,096 B: [m_loc][k_loc]
    threadgroup half sb[32 * 32]; // 2,048 B: [k_loc][n_loc] (HALF of M64!)
    threadgroup float oc[64 * 32]; // llms 12-08 HY4_GRPEXP_F32: the float accumulators staged
    threadgroup half te[64];      // 128 B
    threadgroup half to[64];      // 128 B
    threadgroup uint sl_tok[32];  // 128 B
    threadgroup uint sl_idx[32];  // 128 B

    if (tid < 64u) {
        float se = 0.0f, so = 0.0f;
        for (uint j = 0u; j < 6u; ++j) {
            se += alpha[2u * j + 0u] * (((tid >> j) & 1u) ? 1.0f : -1.0f);
            so += alpha[2u * j + 1u] * (((tid >> j) & 1u) ? 1.0f : -1.0f);
        }
        te[tid] = half(se);
        to[tid] = half(so);
    } else if (tid < 96u) {
        const uint r = tid - 64u;
        if (r < m_cnt) {
            const uint s = slot_lst[s_off + r];
            sl_tok[r] = s / a.ne20;
            sl_idx[r] = s % a.ne20;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong p_exp_off  = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2) : ((ulong)eid * a.M * nw);
    const ulong sc_exp_off = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2 * 4ul) : ((ulong)eid * a.M * nb);
    device const uint2 * P_e  = P_bits + p_exp_off;
    device const half  * sc_e = sc_buf + sc_exp_off;

    // ALL 4 SGs are 100% active: sg_m = sgitg (0..3 -> 16 rows each x 32 cols)!
    const uint sg_m = (uint)sgitg;
    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 128 threads -> 64 rows x 2 halves of 16 weights (2x fewer P_e/sc_e loads than M64!)
    const uint w_row = tid >> 1;       // 0..63
    const uint w_q   = tid & 1u;       // 0..1 -> 16 cols [16*w_q .. +15]
    const uint g_row = row0 + w_row;
    const bool row_ok = (g_row < a.M);
    const half gain_h = half(a.gain);

    // 128 threads -> 32 tokens x 4 chunks of 8 K-cols (100% coalesced, ZERO idle threads!)
    const uint b_n = tid >> 2;         // 0..31
    const uint b_q = tid & 3u;         // 0..3 -> 8 K-cols
    const bool tok_ok = (b_n < m_cnt);
    const ulong x_elem_off = tok_ok
        ? ((ulong)sl_tok[b_n] * a.nb12_elem + (ulong)(sl_idx[b_n] % a.ne11) * a.nb11_elem)
        : 0ul;
    device const float * x_ptr_f32 = src1 + x_elem_off;
    device const half  * x_ptr_f16 = ((device const half *)src1) + x_elem_off;

    // llms k_my_dn32_cw: the K loop by tile token count, constant MMA widths of 1 / 2 / 3 / 4 blocks of 8 columns
    if (m_cnt <= 8u) {
    for (uint w = 0u; w < nw; ++w) {
        const uint blk   = w >> 3;
        const uint w_loc = w & 7u;
        const uint w_nxt = (blk << 3) | ((w_loc + 1u) & 7u);

        if (row_ok) {
            // llms k_my_dn32_w32: this thread's 16 columns from ONE 32-bit window (bits c0 .. c0 + 20 of the 64-bit word), indices as 32-bit
            const uint2 cur = P_e[g_row * nw + w];
            uint pe32, po32;
            if (w_q == 0u) { pe32 = cur.x; po32 = cur.y; }
            else { const uint2 nxt = P_e[g_row * nw + w_nxt]; pe32 = (cur.x >> 16) | ((nxt.x & 0x1Fu) << 16); po32 = (cur.y >> 16) | ((nxt.y & 0x1Fu) << 16); }
            const half sc = sc_e[g_row * nb + blk] * gain_h;
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                dst_a[i] = sc * (te[(pe32 >> i) & 0x3Fu] + to[(po32 >> i) & 0x3Fu]);
            }
        } else {
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) dst_a[i] = half(0.0h);
        }

        const uint k0 = (w << 5) + b_q * 8u;
        if (tok_ok) {
            half4 h0, h1;
            if (a.src1_is_f16 != 0u) {
                h0 = *(device const half4 *)(x_ptr_f16 + k0);
                h1 = *(device const half4 *)(x_ptr_f16 + k0 + 4u);
            } else {
                h0 = half4(*(device const float4 *)(x_ptr_f32 + k0));
                h1 = half4(*(device const float4 *)(x_ptr_f32 + k0 + 4u));
            }
            sb[(b_q * 8u + 0u) * 32u + b_n] = h0[0];
            sb[(b_q * 8u + 1u) * 32u + b_n] = h0[1];
            sb[(b_q * 8u + 2u) * 32u + b_n] = h0[2];
            sb[(b_q * 8u + 3u) * 32u + b_n] = h0[3];
            sb[(b_q * 8u + 4u) * 32u + b_n] = h1[0];
            sb[(b_q * 8u + 5u) * 32u + b_n] = h1[1];
            sb[(b_q * 8u + 6u) * 32u + b_n] = h1[2];
            sb[(b_q * 8u + 7u) * 32u + b_n] = h1[3];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sb[(b_q * 8u + i) * 32u + b_n] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tensor-Core MMA: A[16x32] * B[32x32] -> C[16x32]
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, sa + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sa + (sg_m * 16u + 8u) * 32u + ks, 32u);
            #pragma unroll
            for (uint ni = 0u; ni < 1u; ++ni) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sb + ks * 32u + ni * 8u, 32u);
                simdgroup_multiply_accumulate(mc[0u * 4u + ni], ma0, mb, mc[0u * 4u + ni]);
                simdgroup_multiply_accumulate(mc[1u * 4u + ni], ma1, mb, mc[1u * 4u + ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    } else if (m_cnt <= 16u) {
    for (uint w = 0u; w < nw; ++w) {
        const uint blk   = w >> 3;
        const uint w_loc = w & 7u;
        const uint w_nxt = (blk << 3) | ((w_loc + 1u) & 7u);

        if (row_ok) {
            // llms k_my_dn32_w32: this thread's 16 columns from ONE 32-bit window (bits c0 .. c0 + 20 of the 64-bit word), indices as 32-bit
            const uint2 cur = P_e[g_row * nw + w];
            uint pe32, po32;
            if (w_q == 0u) { pe32 = cur.x; po32 = cur.y; }
            else { const uint2 nxt = P_e[g_row * nw + w_nxt]; pe32 = (cur.x >> 16) | ((nxt.x & 0x1Fu) << 16); po32 = (cur.y >> 16) | ((nxt.y & 0x1Fu) << 16); }
            const half sc = sc_e[g_row * nb + blk] * gain_h;
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                dst_a[i] = sc * (te[(pe32 >> i) & 0x3Fu] + to[(po32 >> i) & 0x3Fu]);
            }
        } else {
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) dst_a[i] = half(0.0h);
        }

        const uint k0 = (w << 5) + b_q * 8u;
        if (tok_ok) {
            half4 h0, h1;
            if (a.src1_is_f16 != 0u) {
                h0 = *(device const half4 *)(x_ptr_f16 + k0);
                h1 = *(device const half4 *)(x_ptr_f16 + k0 + 4u);
            } else {
                h0 = half4(*(device const float4 *)(x_ptr_f32 + k0));
                h1 = half4(*(device const float4 *)(x_ptr_f32 + k0 + 4u));
            }
            sb[(b_q * 8u + 0u) * 32u + b_n] = h0[0];
            sb[(b_q * 8u + 1u) * 32u + b_n] = h0[1];
            sb[(b_q * 8u + 2u) * 32u + b_n] = h0[2];
            sb[(b_q * 8u + 3u) * 32u + b_n] = h0[3];
            sb[(b_q * 8u + 4u) * 32u + b_n] = h1[0];
            sb[(b_q * 8u + 5u) * 32u + b_n] = h1[1];
            sb[(b_q * 8u + 6u) * 32u + b_n] = h1[2];
            sb[(b_q * 8u + 7u) * 32u + b_n] = h1[3];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sb[(b_q * 8u + i) * 32u + b_n] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tensor-Core MMA: A[16x32] * B[32x32] -> C[16x32]
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, sa + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sa + (sg_m * 16u + 8u) * 32u + ks, 32u);
            #pragma unroll
            for (uint ni = 0u; ni < 2u; ++ni) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sb + ks * 32u + ni * 8u, 32u);
                simdgroup_multiply_accumulate(mc[0u * 4u + ni], ma0, mb, mc[0u * 4u + ni]);
                simdgroup_multiply_accumulate(mc[1u * 4u + ni], ma1, mb, mc[1u * 4u + ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    } else if (m_cnt <= 24u) {
    for (uint w = 0u; w < nw; ++w) {
        const uint blk   = w >> 3;
        const uint w_loc = w & 7u;
        const uint w_nxt = (blk << 3) | ((w_loc + 1u) & 7u);

        if (row_ok) {
            // llms k_my_dn32_w32: this thread's 16 columns from ONE 32-bit window (bits c0 .. c0 + 20 of the 64-bit word), indices as 32-bit
            const uint2 cur = P_e[g_row * nw + w];
            uint pe32, po32;
            if (w_q == 0u) { pe32 = cur.x; po32 = cur.y; }
            else { const uint2 nxt = P_e[g_row * nw + w_nxt]; pe32 = (cur.x >> 16) | ((nxt.x & 0x1Fu) << 16); po32 = (cur.y >> 16) | ((nxt.y & 0x1Fu) << 16); }
            const half sc = sc_e[g_row * nb + blk] * gain_h;
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                dst_a[i] = sc * (te[(pe32 >> i) & 0x3Fu] + to[(po32 >> i) & 0x3Fu]);
            }
        } else {
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) dst_a[i] = half(0.0h);
        }

        const uint k0 = (w << 5) + b_q * 8u;
        if (tok_ok) {
            half4 h0, h1;
            if (a.src1_is_f16 != 0u) {
                h0 = *(device const half4 *)(x_ptr_f16 + k0);
                h1 = *(device const half4 *)(x_ptr_f16 + k0 + 4u);
            } else {
                h0 = half4(*(device const float4 *)(x_ptr_f32 + k0));
                h1 = half4(*(device const float4 *)(x_ptr_f32 + k0 + 4u));
            }
            sb[(b_q * 8u + 0u) * 32u + b_n] = h0[0];
            sb[(b_q * 8u + 1u) * 32u + b_n] = h0[1];
            sb[(b_q * 8u + 2u) * 32u + b_n] = h0[2];
            sb[(b_q * 8u + 3u) * 32u + b_n] = h0[3];
            sb[(b_q * 8u + 4u) * 32u + b_n] = h1[0];
            sb[(b_q * 8u + 5u) * 32u + b_n] = h1[1];
            sb[(b_q * 8u + 6u) * 32u + b_n] = h1[2];
            sb[(b_q * 8u + 7u) * 32u + b_n] = h1[3];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sb[(b_q * 8u + i) * 32u + b_n] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tensor-Core MMA: A[16x32] * B[32x32] -> C[16x32]
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, sa + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sa + (sg_m * 16u + 8u) * 32u + ks, 32u);
            #pragma unroll
            for (uint ni = 0u; ni < 3u; ++ni) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sb + ks * 32u + ni * 8u, 32u);
                simdgroup_multiply_accumulate(mc[0u * 4u + ni], ma0, mb, mc[0u * 4u + ni]);
                simdgroup_multiply_accumulate(mc[1u * 4u + ni], ma1, mb, mc[1u * 4u + ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    } else {
    for (uint w = 0u; w < nw; ++w) {
        const uint blk   = w >> 3;
        const uint w_loc = w & 7u;
        const uint w_nxt = (blk << 3) | ((w_loc + 1u) & 7u);

        if (row_ok) {
            // llms k_my_dn32_w32: this thread's 16 columns from ONE 32-bit window (bits c0 .. c0 + 20 of the 64-bit word), indices as 32-bit
            const uint2 cur = P_e[g_row * nw + w];
            uint pe32, po32;
            if (w_q == 0u) { pe32 = cur.x; po32 = cur.y; }
            else { const uint2 nxt = P_e[g_row * nw + w_nxt]; pe32 = (cur.x >> 16) | ((nxt.x & 0x1Fu) << 16); po32 = (cur.y >> 16) | ((nxt.y & 0x1Fu) << 16); }
            const half sc = sc_e[g_row * nb + blk] * gain_h;
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                dst_a[i] = sc * (te[(pe32 >> i) & 0x3Fu] + to[(po32 >> i) & 0x3Fu]);
            }
        } else {
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) dst_a[i] = half(0.0h);
        }

        const uint k0 = (w << 5) + b_q * 8u;
        if (tok_ok) {
            half4 h0, h1;
            if (a.src1_is_f16 != 0u) {
                h0 = *(device const half4 *)(x_ptr_f16 + k0);
                h1 = *(device const half4 *)(x_ptr_f16 + k0 + 4u);
            } else {
                h0 = half4(*(device const float4 *)(x_ptr_f32 + k0));
                h1 = half4(*(device const float4 *)(x_ptr_f32 + k0 + 4u));
            }
            sb[(b_q * 8u + 0u) * 32u + b_n] = h0[0];
            sb[(b_q * 8u + 1u) * 32u + b_n] = h0[1];
            sb[(b_q * 8u + 2u) * 32u + b_n] = h0[2];
            sb[(b_q * 8u + 3u) * 32u + b_n] = h0[3];
            sb[(b_q * 8u + 4u) * 32u + b_n] = h1[0];
            sb[(b_q * 8u + 5u) * 32u + b_n] = h1[1];
            sb[(b_q * 8u + 6u) * 32u + b_n] = h1[2];
            sb[(b_q * 8u + 7u) * 32u + b_n] = h1[3];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sb[(b_q * 8u + i) * 32u + b_n] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tensor-Core MMA: A[16x32] * B[32x32] -> C[16x32]
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, sa + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sa + (sg_m * 16u + 8u) * 32u + ks, 32u);
            #pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sb + ks * 32u + ni * 8u, 32u);
                simdgroup_multiply_accumulate(mc[0u * 4u + ni], ma0, mb, mc[0u * 4u + ni]);
                simdgroup_multiply_accumulate(mc[1u * 4u + ni], ma1, mb, mc[1u * 4u + ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    }

    // Single-pass epilogue directly through sa[64*32]!
    #pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
        simdgroup_store(mc[0u * 4u + ni], oc + (sg_m * 16u + 0u) * 32u + ni * 8u, 32u);
        simdgroup_store(mc[1u * 4u + ni], oc + (sg_m * 16u + 8u) * 32u + ni * 8u, 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 64u * m_cnt; idx += 128u) {
        const uint lr = idx / m_cnt;
        const uint ln = idx % m_cnt;
        const uint gr = row0 + lr;
        if (gr < a.M) {
            dst[(ulong)sl_tok[ln] * a.nb2_f32 + (ulong)sl_idx[ln] * a.nb1_f32 + gr] = oc[lr * 32u + ln];
        }
    }
}

// ---- llms 12-08 HY4_SPHR_PF (work/20261207_ds4hy4/apply_sphrpf.py): kernel_hy4_sphr -- the indexed layers' prefill attention over each row's OWN list
// instead of F16 FlashAttention over every key with a mask. Adapted from the vendor lane's kernel_flash_attn_ext_sphr_dk576_dv512 (my port of 11-22,
// work/20261207_libllama/src/ggml/src/ggml-metal/kernels/fa_aux.metal): one threadgroup = one query row x 8 heads, 4 simdgroups; the row's cells come from
// the batched indexer's list (ascending, causal, s->irows) and count (s->irows_n) in blocks of 16; ds4's F32 cache rows are converted to half when staged;
// no mask (the list is causal); Hy4's sinks join the denominator at the end. Q.K in half with float sums, P in float, V in half with float accumulation --
// the F16 attention's class.
#define HSP_DK  576
#define HSP_DV  512
#define HSP_H   8
#define HSP_NB  16
#define HSP_NSG 4
#define HSP_DKS (HSP_DK/HSP_NSG)
#define HSP_DVS (HSP_DV/HSP_NSG)
struct hy4_sphr_args { uint q_row_stride; uint out_row_stride; uint rows_stride; float scale; };
kernel void kernel_hy4_sphr(
        constant hy4_sphr_args & a [[buffer(0)]],
        device const float * q      [[buffer(1)]],
        device const float * kc     [[buffer(2)]],
        device const int   * rows   [[buffer(3)]],
        device const int   * rows_n [[buffer(4)]],
        device const float * sinks  [[buffer(5)]],
        device       float * dst    [[buffer(6)]],
        threadgroup  char  * shmem  [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int t   = tgpig[0];
    const int ih0 = tgpig[1]*HSP_H;
    threadgroup half  * sk = (threadgroup half  *) shmem;                                  // HSP_NB x HSP_DK; first the Q tile
    threadgroup float * ss = (threadgroup float *) (shmem + HSP_NB*HSP_DK*sizeof(half));   // HSP_NSG x HSP_H x HSP_NB partial S
    threadgroup float * sp = ss + HSP_NSG*HSP_H*HSP_NB;                                    // HSP_H x HSP_NB probabilities
    threadgroup float * sd = sp + HSP_H*HSP_NB;                                            // 8 x 8 diagonal: the rows' rescale
    threadgroup float * sm = sd + 64;                                                      // HSP_H running maxima
    threadgroup float * sl = sm + HSP_H;                                                   // HSP_H running sums
    device const float * qr = q + (ulong)t * a.q_row_stride;
    for (int u = tiitg; u < HSP_H*(HSP_DK/4); u += HSP_NSG*32) {
        const int h  = u/(HSP_DK/4);
        const int c4 = u%(HSP_DK/4);
        ((threadgroup half4 *) sk)[h*(HSP_DK/4) + c4] = (half4) ((device const float4 *) (qr + (ulong)(ih0 + h) * HSP_DK))[c4];
    }
    if (tiitg < 64) sd[tiitg] = 0.0f;
    if (tiitg < HSP_H) { sm[tiitg] = -INFINITY; sl[tiitg] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 mq[HSP_DKS/8];
    for (short j = 0; j < HSP_DKS/8; ++j) simdgroup_load(mq[j], sk + sgitg*HSP_DKS + 8*j, HSP_DK);
    simdgroup_float8x8 mo[HSP_DVS/8];
    for (short i = 0; i < HSP_DVS/8; ++i) mo[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    device const int * pidx = rows + (ulong)t * a.rows_stride;
    const int cnt = rows_n[t];
    // every simdgroup holds its Q tiles before the K blocks overwrite the staging area
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ic = 0; ic < cnt; ic += HSP_NB) {
        // stage the block's cache rows (16 x 576), F32 -> half, 8 values a step; rows past the count are zero
        for (int u = tiitg; u < HSP_NB*(HSP_DK/8); u += HSP_NSG*32) {
            const int r  = u/(HSP_DK/8);
            const int c8 = u%(HSP_DK/8);
            half4 h0 = half4(0.0h), h1 = half4(0.0h);
            if (ic + r < cnt) {
                device const float4 * src = (device const float4 *) (kc + (ulong)pidx[ic + r] * HSP_DK) + c8*2;
                h0 = (half4) src[0];
                h1 = (half4) src[1];
            }
            ((threadgroup half4 *) sk)[(r*(HSP_DK/8) + c8)*2 + 0] = h0;
            ((threadgroup half4 *) sk)[(r*(HSP_DK/8) + c8)*2 + 1] = h1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // this simdgroup's partial S over its 144 dk columns, for the block's two 8-row key tiles
        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (short j = 0; j < HSP_DKS/8; ++j) {
            simdgroup_half8x8 mk0;
            simdgroup_half8x8 mk1;
            simdgroup_load(mk0, sk + 0*8*HSP_DK + sgitg*HSP_DKS + 8*j, HSP_DK, 0, true);
            simdgroup_load(mk1, sk + 1*8*HSP_DK + sgitg*HSP_DKS + 8*j, HSP_DK, 0, true);
            simdgroup_multiply_accumulate(ms0, mq[j], mk0, ms0);
            simdgroup_multiply_accumulate(ms1, mq[j], mk1, ms1);
        }
        simdgroup_store(ms0, ss + sgitg*HSP_H*HSP_NB + 0, HSP_NB);
        simdgroup_store(ms1, ss + sgitg*HSP_H*HSP_NB + 8, HSP_NB);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // online softmax: thread -> head row r = tiitg / 16, column c = tiitg % 16 (128 threads = 8 rows x 16 columns)
        {
            const int r = tiitg/HSP_NB;
            const int c = tiitg%HSP_NB;
            float s = -INFINITY;
            if (ic + c < cnt) {
                s = ss[0*HSP_H*HSP_NB + r*HSP_NB + c] + ss[1*HSP_H*HSP_NB + r*HSP_NB + c] +
                    ss[2*HSP_H*HSP_NB + r*HSP_NB + c] + ss[3*HSP_H*HSP_NB + r*HSP_NB + c];
                s = s*a.scale;
            }
            float mx = s;
            mx = max(mx, simd_shuffle_xor(mx, 8));
            mx = max(mx, simd_shuffle_xor(mx, 4));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 1));
            const float m_old = sm[r];
            const float m_new = max(m_old, mx);
            const float p = (s == -INFINITY) ? 0.0f : exp(s - m_new);
            float ps = p;
            ps += simd_shuffle_xor(ps, 8);
            ps += simd_shuffle_xor(ps, 4);
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);
            sp[r*HSP_NB + c] = p;
            // every thread has read sm[r] before its row's first thread writes it
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (c == 0) {
                const float alpha = (m_new == -INFINITY) ? 1.0f : exp(m_old - m_new);
                sm[r] = m_new;
                sl[r] = sl[r]*alpha + ps;
                sd[r*8 + r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // O = diag(alpha) O + P V over this simdgroup's 128 dv columns (V: the cache rows' first 512 values)
        {
            simdgroup_float8x8 md;
            simdgroup_load(md, sd, 8);
            simdgroup_float8x8 mp0;
            simdgroup_float8x8 mp1;
            simdgroup_load(mp0, sp + 0, HSP_NB);
            simdgroup_load(mp1, sp + 8, HSP_NB);
            for (short i = 0; i < HSP_DVS/8; ++i) {
                simdgroup_float8x8 tm;
                simdgroup_multiply(tm, md, mo[i]);
                simdgroup_half8x8 mv0;
                simdgroup_half8x8 mv1;
                simdgroup_load(mv0, sk + 0*8*HSP_DK + sgitg*HSP_DVS + 8*i, HSP_DK);
                simdgroup_load(mv1, sk + 1*8*HSP_DK + sgitg*HSP_DVS + 8*i, HSP_DK);
                simdgroup_multiply_accumulate(tm, mp0, mv0, tm);
                simdgroup_multiply_accumulate(mo[i], mp1, mv1, tm);
            }
        }
        // the next block rewrites sk, sp and sd
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // the sinks: one logit a head joins the denominator
    if (tiitg < HSP_H) {
        const float s     = sinks[ih0 + tiitg];
        const float m_old = sm[tiitg];
        const float m_new = max(m_old, s);
        const float alpha = exp(m_old - m_new);
        sl[tiitg] = sl[tiitg]*alpha + exp(s - m_new);
        sm[tiitg] = m_new;
        sd[tiitg*8 + tiitg] = alpha;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        simdgroup_float8x8 md;
        simdgroup_load(md, sd, 8);
        for (short i = 0; i < HSP_DVS/8; ++i) {
            simdgroup_float8x8 tm;
            simdgroup_multiply(tm, md, mo[i]);
            mo[i] = tm;
        }
    }
    // normalize and store: the O tiles go through threadgroup memory (8 x 512 floats fit in the K staging area)
    threadgroup float * so = (threadgroup float *) shmem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short i = 0; i < HSP_DVS/8; ++i) simdgroup_store(mo[i], so + sgitg*HSP_DVS + 8*i, HSP_DV);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float * orow = dst + (ulong)t * a.out_row_stride;
    for (int u = tiitg; u < HSP_H*(HSP_DV/4); u += HSP_NSG*32) {
        const int h  = u/(HSP_DV/4);
        const int c4 = u%(HSP_DV/4);
        const float l   = sl[h];
        const float inv = l == 0.0f ? 0.0f : 1.0f/l;
        ((device float4 *) (orow + (ulong)(ih0 + h) * HSP_DV))[c4] = ((threadgroup float4 *) so)[h*(HSP_DV/4) + c4]*inv;
    }
}

// ---- llms 12-08 HY4_SPHR_UNROLL (apply_sphr_unroll.py): kernel_hy4_sphr with its simdgroup-matrix loops fully unrolled (bitwise its plain form)
kernel void kernel_hy4_sphr_u(
        constant hy4_sphr_args & a [[buffer(0)]],
        device const float * q      [[buffer(1)]],
        device const float * kc     [[buffer(2)]],
        device const int   * rows   [[buffer(3)]],
        device const int   * rows_n [[buffer(4)]],
        device const float * sinks  [[buffer(5)]],
        device       float * dst    [[buffer(6)]],
        threadgroup  char  * shmem  [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int t   = tgpig[0];
    const int ih0 = tgpig[1]*HSP_H;
    threadgroup half  * sk = (threadgroup half  *) shmem;                                  // HSP_NB x HSP_DK; first the Q tile
    threadgroup float * ss = (threadgroup float *) (shmem + HSP_NB*HSP_DK*sizeof(half));   // HSP_NSG x HSP_H x HSP_NB partial S
    threadgroup float * sp = ss + HSP_NSG*HSP_H*HSP_NB;                                    // HSP_H x HSP_NB probabilities
    threadgroup float * sd = sp + HSP_H*HSP_NB;                                            // 8 x 8 diagonal: the rows' rescale
    threadgroup float * sm = sd + 64;                                                      // HSP_H running maxima
    threadgroup float * sl = sm + HSP_H;                                                   // HSP_H running sums
    device const float * qr = q + (ulong)t * a.q_row_stride;
    for (int u = tiitg; u < HSP_H*(HSP_DK/4); u += HSP_NSG*32) {
        const int h  = u/(HSP_DK/4);
        const int c4 = u%(HSP_DK/4);
        ((threadgroup half4 *) sk)[h*(HSP_DK/4) + c4] = (half4) ((device const float4 *) (qr + (ulong)(ih0 + h) * HSP_DK))[c4];
    }
    if (tiitg < 64) sd[tiitg] = 0.0f;
    if (tiitg < HSP_H) { sm[tiitg] = -INFINITY; sl[tiitg] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 mq[HSP_DKS/8];
    FOR_UNROLL (short j = 0; j < HSP_DKS/8; ++j) simdgroup_load(mq[j], sk + sgitg*HSP_DKS + 8*j, HSP_DK);
    simdgroup_float8x8 mo[HSP_DVS/8];
    FOR_UNROLL (short i = 0; i < HSP_DVS/8; ++i) mo[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    device const int * pidx = rows + (ulong)t * a.rows_stride;
    const int cnt = rows_n[t];
    // every simdgroup holds its Q tiles before the K blocks overwrite the staging area
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ic = 0; ic < cnt; ic += HSP_NB) {
        // stage the block's cache rows (16 x 576), F32 -> half, 8 values a step; rows past the count are zero
        for (int u = tiitg; u < HSP_NB*(HSP_DK/8); u += HSP_NSG*32) {
            const int r  = u/(HSP_DK/8);
            const int c8 = u%(HSP_DK/8);
            half4 h0 = half4(0.0h), h1 = half4(0.0h);
            if (ic + r < cnt) {
                device const float4 * src = (device const float4 *) (kc + (ulong)pidx[ic + r] * HSP_DK) + c8*2;
                h0 = (half4) src[0];
                h1 = (half4) src[1];
            }
            ((threadgroup half4 *) sk)[(r*(HSP_DK/8) + c8)*2 + 0] = h0;
            ((threadgroup half4 *) sk)[(r*(HSP_DK/8) + c8)*2 + 1] = h1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // this simdgroup's partial S over its 144 dk columns, for the block's two 8-row key tiles
        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        FOR_UNROLL (short j = 0; j < HSP_DKS/8; ++j) {
            simdgroup_half8x8 mk0;
            simdgroup_half8x8 mk1;
            simdgroup_load(mk0, sk + 0*8*HSP_DK + sgitg*HSP_DKS + 8*j, HSP_DK, 0, true);
            simdgroup_load(mk1, sk + 1*8*HSP_DK + sgitg*HSP_DKS + 8*j, HSP_DK, 0, true);
            simdgroup_multiply_accumulate(ms0, mq[j], mk0, ms0);
            simdgroup_multiply_accumulate(ms1, mq[j], mk1, ms1);
        }
        simdgroup_store(ms0, ss + sgitg*HSP_H*HSP_NB + 0, HSP_NB);
        simdgroup_store(ms1, ss + sgitg*HSP_H*HSP_NB + 8, HSP_NB);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // online softmax: thread -> head row r = tiitg / 16, column c = tiitg % 16 (128 threads = 8 rows x 16 columns)
        {
            const int r = tiitg/HSP_NB;
            const int c = tiitg%HSP_NB;
            float s = -INFINITY;
            if (ic + c < cnt) {
                s = ss[0*HSP_H*HSP_NB + r*HSP_NB + c] + ss[1*HSP_H*HSP_NB + r*HSP_NB + c] +
                    ss[2*HSP_H*HSP_NB + r*HSP_NB + c] + ss[3*HSP_H*HSP_NB + r*HSP_NB + c];
                s = s*a.scale;
            }
            float mx = s;
            mx = max(mx, simd_shuffle_xor(mx, 8));
            mx = max(mx, simd_shuffle_xor(mx, 4));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 1));
            const float m_old = sm[r];
            const float m_new = max(m_old, mx);
            const float p = (s == -INFINITY) ? 0.0f : exp(s - m_new);
            float ps = p;
            ps += simd_shuffle_xor(ps, 8);
            ps += simd_shuffle_xor(ps, 4);
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);
            sp[r*HSP_NB + c] = p;
            // every thread has read sm[r] before its row's first thread writes it
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (c == 0) {
                const float alpha = (m_new == -INFINITY) ? 1.0f : exp(m_old - m_new);
                sm[r] = m_new;
                sl[r] = sl[r]*alpha + ps;
                sd[r*8 + r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // O = diag(alpha) O + P V over this simdgroup's 128 dv columns (V: the cache rows' first 512 values)
        {
            simdgroup_float8x8 md;
            simdgroup_load(md, sd, 8);
            simdgroup_float8x8 mp0;
            simdgroup_float8x8 mp1;
            simdgroup_load(mp0, sp + 0, HSP_NB);
            simdgroup_load(mp1, sp + 8, HSP_NB);
            FOR_UNROLL (short i = 0; i < HSP_DVS/8; ++i) {
                simdgroup_float8x8 tm;
                simdgroup_multiply(tm, md, mo[i]);
                simdgroup_half8x8 mv0;
                simdgroup_half8x8 mv1;
                simdgroup_load(mv0, sk + 0*8*HSP_DK + sgitg*HSP_DVS + 8*i, HSP_DK);
                simdgroup_load(mv1, sk + 1*8*HSP_DK + sgitg*HSP_DVS + 8*i, HSP_DK);
                simdgroup_multiply_accumulate(tm, mp0, mv0, tm);
                simdgroup_multiply_accumulate(mo[i], mp1, mv1, tm);
            }
        }
        // the next block rewrites sk, sp and sd
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // the sinks: one logit a head joins the denominator
    if (tiitg < HSP_H) {
        const float s     = sinks[ih0 + tiitg];
        const float m_old = sm[tiitg];
        const float m_new = max(m_old, s);
        const float alpha = exp(m_old - m_new);
        sl[tiitg] = sl[tiitg]*alpha + exp(s - m_new);
        sm[tiitg] = m_new;
        sd[tiitg*8 + tiitg] = alpha;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        simdgroup_float8x8 md;
        simdgroup_load(md, sd, 8);
        FOR_UNROLL (short i = 0; i < HSP_DVS/8; ++i) {
            simdgroup_float8x8 tm;
            simdgroup_multiply(tm, md, mo[i]);
            mo[i] = tm;
        }
    }
    // normalize and store: the O tiles go through threadgroup memory (8 x 512 floats fit in the K staging area)
    threadgroup float * so = (threadgroup float *) shmem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (short i = 0; i < HSP_DVS/8; ++i) simdgroup_store(mo[i], so + sgitg*HSP_DVS + 8*i, HSP_DV);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float * orow = dst + (ulong)t * a.out_row_stride;
    for (int u = tiitg; u < HSP_H*(HSP_DV/4); u += HSP_NSG*32) {
        const int h  = u/(HSP_DV/4);
        const int c4 = u%(HSP_DV/4);
        const float l   = sl[h];
        const float inv = l == 0.0f ? 0.0f : 1.0f/l;
        ((device float4 *) (orow + (ulong)(ih0 + h) * HSP_DV))[c4] = ((threadgroup float4 *) so)[h*(HSP_DV/4) + c4]*inv;
    }
}

// ---- llms 12-08 HY4_SPHR_H16 (apply_sphrh16.py): kernel_hy4_sphr over F16 cache rows (converted once a call; bitwise the same halves)
kernel void kernel_hy4_sphr_h(
        constant hy4_sphr_args & a [[buffer(0)]],
        device const float * q      [[buffer(1)]],
        device const half  * kc     [[buffer(2)]],
        device const int   * rows   [[buffer(3)]],
        device const int   * rows_n [[buffer(4)]],
        device const float * sinks  [[buffer(5)]],
        device       float * dst    [[buffer(6)]],
        threadgroup  char  * shmem  [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int t   = tgpig[0];
    const int ih0 = tgpig[1]*HSP_H;
    threadgroup half  * sk = (threadgroup half  *) shmem;                                  // HSP_NB x HSP_DK; first the Q tile
    threadgroup float * ss = (threadgroup float *) (shmem + HSP_NB*HSP_DK*sizeof(half));   // HSP_NSG x HSP_H x HSP_NB partial S
    threadgroup float * sp = ss + HSP_NSG*HSP_H*HSP_NB;                                    // HSP_H x HSP_NB probabilities
    threadgroup float * sd = sp + HSP_H*HSP_NB;                                            // 8 x 8 diagonal: the rows' rescale
    threadgroup float * sm = sd + 64;                                                      // HSP_H running maxima
    threadgroup float * sl = sm + HSP_H;                                                   // HSP_H running sums
    device const float * qr = q + (ulong)t * a.q_row_stride;
    for (int u = tiitg; u < HSP_H*(HSP_DK/4); u += HSP_NSG*32) {
        const int h  = u/(HSP_DK/4);
        const int c4 = u%(HSP_DK/4);
        ((threadgroup half4 *) sk)[h*(HSP_DK/4) + c4] = (half4) ((device const float4 *) (qr + (ulong)(ih0 + h) * HSP_DK))[c4];
    }
    if (tiitg < 64) sd[tiitg] = 0.0f;
    if (tiitg < HSP_H) { sm[tiitg] = -INFINITY; sl[tiitg] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 mq[HSP_DKS/8];
    for (short j = 0; j < HSP_DKS/8; ++j) simdgroup_load(mq[j], sk + sgitg*HSP_DKS + 8*j, HSP_DK);
    simdgroup_float8x8 mo[HSP_DVS/8];
    for (short i = 0; i < HSP_DVS/8; ++i) mo[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    device const int * pidx = rows + (ulong)t * a.rows_stride;
    const int cnt = rows_n[t];
    // every simdgroup holds its Q tiles before the K blocks overwrite the staging area
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ic = 0; ic < cnt; ic += HSP_NB) {
        // stage the block's cache rows (16 x 576), F32 -> half, 8 values a step; rows past the count are zero
        for (int u = tiitg; u < HSP_NB*(HSP_DK/8); u += HSP_NSG*32) {
            const int r  = u/(HSP_DK/8);
            const int c8 = u%(HSP_DK/8);
            half4 h0 = half4(0.0h), h1 = half4(0.0h);
            if (ic + r < cnt) {
                device const half4 * src = (device const half4 *) (kc + (ulong)pidx[ic + r] * HSP_DK) + c8*2;
                h0 = src[0];
                h1 = src[1];
            }
            ((threadgroup half4 *) sk)[(r*(HSP_DK/8) + c8)*2 + 0] = h0;
            ((threadgroup half4 *) sk)[(r*(HSP_DK/8) + c8)*2 + 1] = h1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // this simdgroup's partial S over its 144 dk columns, for the block's two 8-row key tiles
        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (short j = 0; j < HSP_DKS/8; ++j) {
            simdgroup_half8x8 mk0;
            simdgroup_half8x8 mk1;
            simdgroup_load(mk0, sk + 0*8*HSP_DK + sgitg*HSP_DKS + 8*j, HSP_DK, 0, true);
            simdgroup_load(mk1, sk + 1*8*HSP_DK + sgitg*HSP_DKS + 8*j, HSP_DK, 0, true);
            simdgroup_multiply_accumulate(ms0, mq[j], mk0, ms0);
            simdgroup_multiply_accumulate(ms1, mq[j], mk1, ms1);
        }
        simdgroup_store(ms0, ss + sgitg*HSP_H*HSP_NB + 0, HSP_NB);
        simdgroup_store(ms1, ss + sgitg*HSP_H*HSP_NB + 8, HSP_NB);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // online softmax: thread -> head row r = tiitg / 16, column c = tiitg % 16 (128 threads = 8 rows x 16 columns)
        {
            const int r = tiitg/HSP_NB;
            const int c = tiitg%HSP_NB;
            float s = -INFINITY;
            if (ic + c < cnt) {
                s = ss[0*HSP_H*HSP_NB + r*HSP_NB + c] + ss[1*HSP_H*HSP_NB + r*HSP_NB + c] +
                    ss[2*HSP_H*HSP_NB + r*HSP_NB + c] + ss[3*HSP_H*HSP_NB + r*HSP_NB + c];
                s = s*a.scale;
            }
            float mx = s;
            mx = max(mx, simd_shuffle_xor(mx, 8));
            mx = max(mx, simd_shuffle_xor(mx, 4));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 1));
            const float m_old = sm[r];
            const float m_new = max(m_old, mx);
            const float p = (s == -INFINITY) ? 0.0f : exp(s - m_new);
            float ps = p;
            ps += simd_shuffle_xor(ps, 8);
            ps += simd_shuffle_xor(ps, 4);
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);
            sp[r*HSP_NB + c] = p;
            // every thread has read sm[r] before its row's first thread writes it
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (c == 0) {
                const float alpha = (m_new == -INFINITY) ? 1.0f : exp(m_old - m_new);
                sm[r] = m_new;
                sl[r] = sl[r]*alpha + ps;
                sd[r*8 + r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // O = diag(alpha) O + P V over this simdgroup's 128 dv columns (V: the cache rows' first 512 values)
        {
            simdgroup_float8x8 md;
            simdgroup_load(md, sd, 8);
            simdgroup_float8x8 mp0;
            simdgroup_float8x8 mp1;
            simdgroup_load(mp0, sp + 0, HSP_NB);
            simdgroup_load(mp1, sp + 8, HSP_NB);
            for (short i = 0; i < HSP_DVS/8; ++i) {
                simdgroup_float8x8 tm;
                simdgroup_multiply(tm, md, mo[i]);
                simdgroup_half8x8 mv0;
                simdgroup_half8x8 mv1;
                simdgroup_load(mv0, sk + 0*8*HSP_DK + sgitg*HSP_DVS + 8*i, HSP_DK);
                simdgroup_load(mv1, sk + 1*8*HSP_DK + sgitg*HSP_DVS + 8*i, HSP_DK);
                simdgroup_multiply_accumulate(tm, mp0, mv0, tm);
                simdgroup_multiply_accumulate(mo[i], mp1, mv1, tm);
            }
        }
        // the next block rewrites sk, sp and sd
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // the sinks: one logit a head joins the denominator
    if (tiitg < HSP_H) {
        const float s     = sinks[ih0 + tiitg];
        const float m_old = sm[tiitg];
        const float m_new = max(m_old, s);
        const float alpha = exp(m_old - m_new);
        sl[tiitg] = sl[tiitg]*alpha + exp(s - m_new);
        sm[tiitg] = m_new;
        sd[tiitg*8 + tiitg] = alpha;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        simdgroup_float8x8 md;
        simdgroup_load(md, sd, 8);
        for (short i = 0; i < HSP_DVS/8; ++i) {
            simdgroup_float8x8 tm;
            simdgroup_multiply(tm, md, mo[i]);
            mo[i] = tm;
        }
    }
    // normalize and store: the O tiles go through threadgroup memory (8 x 512 floats fit in the K staging area)
    threadgroup float * so = (threadgroup float *) shmem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short i = 0; i < HSP_DVS/8; ++i) simdgroup_store(mo[i], so + sgitg*HSP_DVS + 8*i, HSP_DV);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float * orow = dst + (ulong)t * a.out_row_stride;
    for (int u = tiitg; u < HSP_H*(HSP_DV/4); u += HSP_NSG*32) {
        const int h  = u/(HSP_DV/4);
        const int c4 = u%(HSP_DV/4);
        const float l   = sl[h];
        const float inv = l == 0.0f ? 0.0f : 1.0f/l;
        ((device float4 *) (orow + (ulong)(ih0 + h) * HSP_DV))[c4] = ((threadgroup float4 *) so)[h*(HSP_DV/4) + c4]*inv;
    }
}

// ---- llms 12-08 HY4_FD_MMA (work/20261207_ds4hy4/apply_fdmma.py): kernel_hy4_fd_part_mma -- the split decode attention's PART kernel on simdgroup matrices:
// one threadgroup = one query row x 8 heads x one block of the row's own cells (kernel_hy4_fd_part's grid and block rule, so a row computes alike at every
// verify width), 4 simdgroups; the block's cells staged 16 at a time as half; S = Q K^T over 576 dims split in 4 slices (half operands, float sums), an online
// softmax per head, O += P V over 512 dims (float accumulators); the block's max, sum and unnormalized O written in kernel_hy4_fd_part's layout, so
// kernel_hy4_fd_reduce (the sinks, the normalization) runs unchanged. The F16 attention's class.
#define FDM_DK  576
#define FDM_DV  512
#define FDM_H   8
#define FDM_NB  16
#define FDM_NSG 4
#define FDM_DKS (FDM_DK/FDM_NSG)
#define FDM_DVS (FDM_DV/FDM_NSG)
kernel void kernel_hy4_fd_part_mma(
        constant hy4_fd_args & a [[buffer(0)]],
        device const float * q      [[buffer(1)]],
        device const float * kc     [[buffer(2)]],
        device const int   * rows   [[buffer(3)]],
        device const int   * rows_n [[buffer(4)]],
        device       float * po     [[buffer(5)]],
        device       float * pms    [[buffer(6)]],
        threadgroup  char  * shmem  [[threadgroup(0)]],
        uint3  tg    [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint ih0 = tg.x * FDM_H, block = tg.y, t = tg.z;
    uint first, nr;
    hy4_fd_range(a, rows_n, t, first, nr);
    const uint br = a.block_rows ? a.block_rows : max(16u, (((nr + 31u) / 32u) + 7u) & ~7u);
    const uint b0 = block * br, b1 = min(nr, b0 + br);
    threadgroup half  * sk = (threadgroup half  *) shmem;
    threadgroup float * ss = (threadgroup float *) (shmem + FDM_NB*FDM_DK*sizeof(half));
    threadgroup float * sp = ss + FDM_NSG*FDM_H*FDM_NB;
    threadgroup float * sd = sp + FDM_H*FDM_NB;
    threadgroup float * sm = sd + 64;
    threadgroup float * sl = sm + FDM_H;
    device const float * qr = q + (ulong)t * a.q_row_stride;
    for (uint u = tiitg; u < FDM_H*(FDM_DK/4); u += FDM_NSG*32) {
        const uint h = u/(FDM_DK/4), c4 = u%(FDM_DK/4);
        const uint hh = min(ih0 + h, a.n_head - 1u);
        ((threadgroup half4 *) sk)[h*(FDM_DK/4) + c4] = (half4) ((device const float4 *) (qr + (ulong)hh * FDM_DK))[c4];
    }
    if (tiitg < 64) sd[tiitg] = 0.0f;
    if (tiitg < FDM_H) { sm[tiitg] = -INFINITY; sl[tiitg] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 mq[FDM_DKS/8];
    for (short j = 0; j < FDM_DKS/8; ++j) simdgroup_load(mq[j], sk + sgitg*FDM_DKS + 8*j, FDM_DK);
    simdgroup_float8x8 mo[FDM_DVS/8];
    for (short i = 0; i < FDM_DVS/8; ++i) mo[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    device const int * rl = rows + (ulong)t * a.rows_stride;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ic = b0; ic < b1; ic += FDM_NB) {
        for (uint u = tiitg; u < FDM_NB*(FDM_DK/8); u += FDM_NSG*32) {
            const uint r = u/(FDM_DK/8), c8 = u%(FDM_DK/8);
            half4 h0 = half4(0.0h), h1 = half4(0.0h);
            if (ic + r < b1) {
                const uint cell = a.use_rows ? (uint)rl[ic + r] : first + ic + r;
                device const float4 * src = (device const float4 *) (kc + (ulong)cell * FDM_DK) + c8*2;
                h0 = (half4) src[0];
                h1 = (half4) src[1];
            }
            ((threadgroup half4 *) sk)[(r*(FDM_DK/8) + c8)*2 + 0] = h0;
            ((threadgroup half4 *) sk)[(r*(FDM_DK/8) + c8)*2 + 1] = h1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (short j = 0; j < FDM_DKS/8; ++j) {
            simdgroup_half8x8 mk0;
            simdgroup_half8x8 mk1;
            simdgroup_load(mk0, sk + 0*8*FDM_DK + sgitg*FDM_DKS + 8*j, FDM_DK, 0, true);
            simdgroup_load(mk1, sk + 1*8*FDM_DK + sgitg*FDM_DKS + 8*j, FDM_DK, 0, true);
            simdgroup_multiply_accumulate(ms0, mq[j], mk0, ms0);
            simdgroup_multiply_accumulate(ms1, mq[j], mk1, ms1);
        }
        simdgroup_store(ms0, ss + sgitg*FDM_H*FDM_NB + 0, FDM_NB);
        simdgroup_store(ms1, ss + sgitg*FDM_H*FDM_NB + 8, FDM_NB);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const int r = tiitg/FDM_NB;
            const int c = tiitg%FDM_NB;
            float s = -INFINITY;
            if (ic + (uint)c < b1) {
                s = ss[0*FDM_H*FDM_NB + r*FDM_NB + c] + ss[1*FDM_H*FDM_NB + r*FDM_NB + c] +
                    ss[2*FDM_H*FDM_NB + r*FDM_NB + c] + ss[3*FDM_H*FDM_NB + r*FDM_NB + c];
                s = s*a.scale;
            }
            float mx = s;
            mx = max(mx, simd_shuffle_xor(mx, 8));
            mx = max(mx, simd_shuffle_xor(mx, 4));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 1));
            const float m_old = sm[r];
            const float m_new = max(m_old, mx);
            const float p = (s == -INFINITY) ? 0.0f : exp(s - m_new);
            float ps = p;
            ps += simd_shuffle_xor(ps, 8);
            ps += simd_shuffle_xor(ps, 4);
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);
            sp[r*FDM_NB + c] = p;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (c == 0) {
                const float alpha = (m_new == -INFINITY) ? 1.0f : exp(m_old - m_new);
                sm[r] = m_new;
                sl[r] = sl[r]*alpha + ps;
                sd[r*8 + r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            simdgroup_float8x8 md;
            simdgroup_load(md, sd, 8);
            simdgroup_float8x8 mp0;
            simdgroup_float8x8 mp1;
            simdgroup_load(mp0, sp + 0, FDM_NB);
            simdgroup_load(mp1, sp + 8, FDM_NB);
            for (short i = 0; i < FDM_DVS/8; ++i) {
                simdgroup_float8x8 tm;
                simdgroup_multiply(tm, md, mo[i]);
                simdgroup_half8x8 mv0;
                simdgroup_half8x8 mv1;
                simdgroup_load(mv0, sk + 0*8*FDM_DK + sgitg*FDM_DVS + 8*i, FDM_DK);
                simdgroup_load(mv1, sk + 1*8*FDM_DK + sgitg*FDM_DVS + 8*i, FDM_DK);
                simdgroup_multiply_accumulate(tm, mp0, mv0, tm);
                simdgroup_multiply_accumulate(mo[i], mp1, mv1, tm);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // the block's unnormalized O, max and sum in kernel_hy4_fd_part's layout (an empty block: max -FLT_MAX/2, sum 0, O 0, as the scalar kernel leaves it)
    threadgroup float * so = (threadgroup float *) shmem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short i = 0; i < FDM_DVS/8; ++i) simdgroup_store(mo[i], so + sgitg*FDM_DVS + 8*i, FDM_DV);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = tiitg; u < FDM_H*(FDM_DV/4); u += FDM_NSG*32) {
        const uint h = u/(FDM_DV/4), c4 = u%(FDM_DV/4);
        const uint head = ih0 + h;
        if (head >= a.n_head) continue;
        const ulong slot = ((ulong)t * a.n_blocks + block) * a.n_head + head;
        ((device float4 *) (po + slot * a.vd))[c4] = ((threadgroup float4 *) so)[h*(FDM_DV/4) + c4];
        if (c4 == 0) { pms[slot * 2u] = max(sm[h], -FLT_MAX / 2.0f); pms[slot * 2u + 1u] = sl[h]; }
    }
}

// ---- llms 12-08 HY4_U8_UNROLL (work/20261207_ds4hy4/apply_u8unroll.py): kernel_hy4_q8u8_mm_{f32,f16}_u{2,4} -- hy4_q8u8_mm_impl with U K-blocks' loads (weights,
// scales, activations) issued before their products, so U blocks are in flight a simdgroup; every accumulator takes the same products in the same order, so a
// row's output is bitwise the plain kernel's. For the decode's small matrices (hy4_dsvtl7_job's verify: kv_a at 18 tiles ~45 GB/s, the 1,536-wide ~128 GB/s).
#define HY4U_BLOCK(Q01, Q23, SC4, F00, F10, F01, F11) do { \
        const uint2 qc_[4] = { uint2((Q01).x, (Q01).y), uint2((Q01).z, (Q01).w), uint2((Q23).x, (Q23).y), uint2((Q23).z, (Q23).w) }; \
        const half sc_[4] = { (SC4).x, (SC4).y, (SC4).z, (SC4).w }; \
        const vec<T, 2> b00 = vec<T, 2>(F00), b10 = vec<T, 2>(F10), b01 = vec<T, 2>(F01), b11 = vec<T, 2>(F11); \
        for (int t = 0; t < 4; ++t) { \
            const T dc = T(sc_[t]); \
            const vec<T, 4> h_lo = vec<T, 4>(as_type<char4>(qc_[t].x)) * dc; \
            const vec<T, 4> h_hi = vec<T, 4>(as_type<char4>(qc_[t].y)) * dc; \
            M8 ma0, ma1, ma2, ma3, mb; \
            ma0.thread_elements()[0] = h_lo.x; ma0.thread_elements()[1] = h_lo.y; \
            ma1.thread_elements()[0] = h_lo.z; ma1.thread_elements()[1] = h_lo.w; \
            ma2.thread_elements()[0] = h_hi.x; ma2.thread_elements()[1] = h_hi.y; \
            ma3.thread_elements()[0] = h_hi.z; ma3.thread_elements()[1] = h_hi.w; \
            mb.thread_elements()[0] = b00.x; mb.thread_elements()[1] = b01.x; simdgroup_multiply_accumulate(acc[t], ma0, mb, acc[t]); \
            mb.thread_elements()[0] = b00.y; mb.thread_elements()[1] = b01.y; simdgroup_multiply_accumulate(acc[t], ma1, mb, acc[t]); \
            mb.thread_elements()[0] = b10.x; mb.thread_elements()[1] = b11.x; simdgroup_multiply_accumulate(acc[t], ma2, mb, acc[t]); \
            mb.thread_elements()[0] = b10.y; mb.thread_elements()[1] = b11.y; simdgroup_multiply_accumulate(acc[t], ma3, mb, acc[t]); \
        } \
    } while (0)
template <typename T, typename M8, int U>
inline void hy4_q8u8_mm_impl_u(constant hy4_u8_args & a, device const char * W_q8_raw, device const char * W_sc_raw, device const float * src1, device float * dst,
                               threadgroup float * red, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = (short)a.nsg, fm = hy4u_fm(tiisg);
    const bool rf = a.pad_ != 0;
    const uint gx = rf ? tgpig.y : tgpig.x, gzz = rf ? tgpig.z * (uint)a.gz + tgpig.x : tgpig.z;
    const int hd = (int)gzz / a.gz, tile = (int)gzz - hd * a.gz;
    W_q8_raw += (ulong)hd * a.w_head_bytes; W_sc_raw += (ulong)hd * a.w_head_bytes;
    src1 += (ulong)hd * (ulong)a.x_head; dst += (ulong)hd * (ulong)a.dst_head;
    const int i01 = (int)gx * 32, i11 = tile * 8, nb32 = a.K >> 5;
    const int b_per_sg = (nb32 + NSG - 1) / NSG;
    const int ib_lo = (int)sgitg * b_per_sg, ib_hi = min(nb32, ib_lo + b_per_sg);
    device const uint4 * q8_base = (device const uint4 *)W_q8_raw + (ulong)gx * (ulong)nb32 * 64ul + (ulong)tiisg;
    device const half4 * s_base  = (device const half4 *)W_sc_raw + (ulong)gx * (ulong)nb32 * 8ul + (ulong)fm;
    const ulong stride = (ulong)a.nb11_elems;
    const short fn = hy4u_fn(tiisg);
    const ulong row0 = (ulong)min(i11 + (int)fn + 0, a.B - 1) * stride + (ulong)(2 * fm);
    const ulong row1 = (ulong)min(i11 + (int)fn + 1, a.B - 1) * stride + (ulong)(2 * fm);
    simdgroup_float8x8 acc[4];
    for (int t = 0; t < 4; ++t) acc[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    int ib = ib_lo;
    for (; ib + U <= ib_hi; ib += U) {
        uint4 q01[U], q23[U];
        half4 sc4[U];
        float2 f00[U], f10[U], f01[U], f11[U];
        for (int u = 0; u < U; ++u) {
            const ulong ibu = (ulong)(ib + u), yo = ibu * 32ul;
            q01[u] = q8_base[ibu * 64ul + 0ul];
            q23[u] = q8_base[ibu * 64ul + 32ul];
            sc4[u] = s_base[ibu * 8ul];
            f00[u] = *(device const float2 *)(src1 + row0 + yo + 0);
            f10[u] = *(device const float2 *)(src1 + row0 + yo + 16);
            f01[u] = *(device const float2 *)(src1 + row1 + yo + 0);
            f11[u] = *(device const float2 *)(src1 + row1 + yo + 16);
        }
        for (int u = 0; u < U; ++u) HY4U_BLOCK(q01[u], q23[u], sc4[u], f00[u], f10[u], f01[u], f11[u]);
    }
    for (; ib < ib_hi; ++ib) {
        const ulong yo = (ulong)ib * 32ul;
        const uint4 q01s = q8_base[(ulong)ib * 64ul + 0ul];
        const uint4 q23s = q8_base[(ulong)ib * 64ul + 32ul];
        const half4 sc4s = s_base[(ulong)ib * 8ul];
        const float2 f00s = *(device const float2 *)(src1 + row0 + yo + 0);
        const float2 f10s = *(device const float2 *)(src1 + row0 + yo + 16);
        const float2 f01s = *(device const float2 *)(src1 + row1 + yo + 0);
        const float2 f11s = *(device const float2 *)(src1 + row1 + yo + 16);
        HY4U_BLOCK(q01s, q23s, sc4s, f00s, f10s, f01s, f11s);
    }
    for (int t = 0; t < 4; ++t) {
        red[(sgitg * 4 + t) * 64 + 2 * tiisg + 0] = acc[t].thread_elements()[0];
        red[(sgitg * 4 + t) * 64 + 2 * tiisg + 1] = acc[t].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short idx = sgitg * 32 + tiisg; idx < 256; idx += NSG * 32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) sum += red[sg * 256 + idx];
        const short t = idx >> 6, l = (idx & 63) >> 1, e = idx & 1;
        const int r0 = i01 + 8 * t + hy4u_fm(l), r1 = i11 + hy4u_fn(l) + e;
        if (r0 < a.M && r1 < a.B) dst[(ulong)r1 * (ulong)a.ne0 + (ulong)r0] = sum;
    }
}
#define HY4U_KERNEL(NAME, T, M8, U) \
kernel void NAME(constant hy4_u8_args & a [[buffer(0)]], device const char * W_q [[buffer(1)]], device const char * W_s [[buffer(2)]], \
                 device const float * src1 [[buffer(3)]], device float * dst [[buffer(4)]], threadgroup float * red [[threadgroup(0)]], \
                 uint3 g [[threadgroup_position_in_grid]], ushort l [[thread_index_in_simdgroup]], ushort s [[simdgroup_index_in_threadgroup]]) { \
    hy4_q8u8_mm_impl_u<T, M8, U>(a, W_q, W_s, src1, dst, red, g, l, s); \
}
HY4U_KERNEL(kernel_hy4_q8u8_mm_f32_u2, float, simdgroup_float8x8, 2)
HY4U_KERNEL(kernel_hy4_q8u8_mm_f32_u4, float, simdgroup_float8x8, 4)
HY4U_KERNEL(kernel_hy4_q8u8_mm_f16_u2, half, simdgroup_half8x8, 2)
HY4U_KERNEL(kernel_hy4_q8u8_mm_f16_u4, half, simdgroup_half8x8, 4)

// ---- llms 12-11 HY4_Q4U4_LIST (work/20261211_q4u4/make_q4kx4.py writes the file): kernel_hy4_q4u4_mm_{f32,f16} -- hy4_q8u8_mm_impl_u at two K blocks in flight with
// the codes at 4 bits. THE LAYOUT (in the tensor's own Q8_0 slot): the U8 layout's code bytes packed two a byte in the same order (byte j = code 2j + 8 in its low
// nibble, code 2j + 1 + 8 in its high one; codes -8..7), M K / 2 bytes, then the fp16 scales in the U8 layout's own order, M K / 16 bytes. A lane loads one uint2
// a 16-column half of a K block where the U8 kernel loads one uint4: a pass reads half the code bytes. Same lanes, same accumulators, same reduction.
#define HY4U4_BLOCK(Q0, Q1, SC4, F00, F10, F01, F11) do { \
        const uint qc_[4] = { (Q0).x, (Q0).y, (Q1).x, (Q1).y }; \
        const half sc_[4] = { (SC4).x, (SC4).y, (SC4).z, (SC4).w }; \
        const vec<T, 2> b00 = vec<T, 2>(F00), b10 = vec<T, 2>(F10), b01 = vec<T, 2>(F01), b11 = vec<T, 2>(F11); \
        for (int t = 0; t < 4; ++t) { \
            const T dc = T(sc_[t]); \
            const uint4 uu_ = uint4(qc_[t]); \
            const vec<T, 4> h_lo = vec<T, 4>(int4((uu_ >> uint4(0u, 4u, 8u, 12u)) & 15u) - 8) * dc; \
            const vec<T, 4> h_hi = vec<T, 4>(int4((uu_ >> uint4(16u, 20u, 24u, 28u)) & 15u) - 8) * dc; \
            M8 ma0, ma1, ma2, ma3, mb; \
            ma0.thread_elements()[0] = h_lo.x; ma0.thread_elements()[1] = h_lo.y; \
            ma1.thread_elements()[0] = h_lo.z; ma1.thread_elements()[1] = h_lo.w; \
            ma2.thread_elements()[0] = h_hi.x; ma2.thread_elements()[1] = h_hi.y; \
            ma3.thread_elements()[0] = h_hi.z; ma3.thread_elements()[1] = h_hi.w; \
            mb.thread_elements()[0] = b00.x; mb.thread_elements()[1] = b01.x; simdgroup_multiply_accumulate(acc[t], ma0, mb, acc[t]); \
            mb.thread_elements()[0] = b00.y; mb.thread_elements()[1] = b01.y; simdgroup_multiply_accumulate(acc[t], ma1, mb, acc[t]); \
            mb.thread_elements()[0] = b10.x; mb.thread_elements()[1] = b11.x; simdgroup_multiply_accumulate(acc[t], ma2, mb, acc[t]); \
            mb.thread_elements()[0] = b10.y; mb.thread_elements()[1] = b11.y; simdgroup_multiply_accumulate(acc[t], ma3, mb, acc[t]); \
        } \
    } while (0)
template <typename T, typename M8>
inline void hy4_q4u4_mm_impl(constant hy4_u8_args & a, device const char * W_q4_raw, device const char * W_sc_raw, device const float * src1, device float * dst,
                             threadgroup float * red, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = (short)a.nsg, fm = hy4u_fm(tiisg);
    const uint gx = tgpig.y;
    const int tile = (int)tgpig.x;
    const int i01 = (int)gx * 32, i11 = tile * 8, nb32 = a.K >> 5;
    const int b_per_sg = (nb32 + NSG - 1) / NSG;
    const int ib_lo = (int)sgitg * b_per_sg, ib_hi = min(nb32, ib_lo + b_per_sg);
    device const uint2 * q4_base = (device const uint2 *)W_q4_raw + (ulong)gx * (ulong)nb32 * 64ul + (ulong)tiisg;
    device const half4 * s_base  = (device const half4 *)W_sc_raw + (ulong)gx * (ulong)nb32 * 8ul + (ulong)fm;
    const ulong stride = (ulong)a.nb11_elems;
    const short fn = hy4u_fn(tiisg);
    const ulong row0 = (ulong)min(i11 + (int)fn + 0, a.B - 1) * stride + (ulong)(2 * fm);
    const ulong row1 = (ulong)min(i11 + (int)fn + 1, a.B - 1) * stride + (ulong)(2 * fm);
    simdgroup_float8x8 acc[4];
    for (int t = 0; t < 4; ++t) acc[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    int ib = ib_lo;
    for (; ib + 2 <= ib_hi; ib += 2) {
        uint2 q0[2], q1[2];
        half4 sc4[2];
        float2 f00[2], f10[2], f01[2], f11[2];
        for (int u = 0; u < 2; ++u) {
            const ulong ibu = (ulong)(ib + u), yo = ibu * 32ul;
            q0[u] = q4_base[ibu * 64ul + 0ul];
            q1[u] = q4_base[ibu * 64ul + 32ul];
            sc4[u] = s_base[ibu * 8ul];
            f00[u] = *(device const float2 *)(src1 + row0 + yo + 0);
            f10[u] = *(device const float2 *)(src1 + row0 + yo + 16);
            f01[u] = *(device const float2 *)(src1 + row1 + yo + 0);
            f11[u] = *(device const float2 *)(src1 + row1 + yo + 16);
        }
        for (int u = 0; u < 2; ++u) HY4U4_BLOCK(q0[u], q1[u], sc4[u], f00[u], f10[u], f01[u], f11[u]);
    }
    for (; ib < ib_hi; ++ib) {
        const ulong yo = (ulong)ib * 32ul;
        const uint2 q0s = q4_base[(ulong)ib * 64ul + 0ul];
        const uint2 q1s = q4_base[(ulong)ib * 64ul + 32ul];
        const half4 sc4s = s_base[(ulong)ib * 8ul];
        const float2 f00s = *(device const float2 *)(src1 + row0 + yo + 0);
        const float2 f10s = *(device const float2 *)(src1 + row0 + yo + 16);
        const float2 f01s = *(device const float2 *)(src1 + row1 + yo + 0);
        const float2 f11s = *(device const float2 *)(src1 + row1 + yo + 16);
        HY4U4_BLOCK(q0s, q1s, sc4s, f00s, f10s, f01s, f11s);
    }
    for (int t = 0; t < 4; ++t) {
        red[(sgitg * 4 + t) * 64 + 2 * tiisg + 0] = acc[t].thread_elements()[0];
        red[(sgitg * 4 + t) * 64 + 2 * tiisg + 1] = acc[t].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short idx = sgitg * 32 + tiisg; idx < 256; idx += NSG * 32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) sum += red[sg * 256 + idx];
        const short t = idx >> 6, l = (idx & 63) >> 1, e = idx & 1;
        const int r0 = i01 + 8 * t + hy4u_fm(l), r1 = i11 + hy4u_fn(l) + e;
        if (r0 < a.M && r1 < a.B) dst[(ulong)r1 * (ulong)a.ne0 + (ulong)r0] = sum;
    }
}
#define HY4U4_KERNEL(NAME, T, M8) \
kernel void NAME(constant hy4_u8_args & a [[buffer(0)]], device const char * W_q [[buffer(1)]], device const char * W_s [[buffer(2)]], \
                 device const float * src1 [[buffer(3)]], device float * dst [[buffer(4)]], threadgroup float * red [[threadgroup(0)]], \
                 uint3 g [[threadgroup_position_in_grid]], ushort l [[thread_index_in_simdgroup]], ushort s [[simdgroup_index_in_threadgroup]]) { \
    hy4_q4u4_mm_impl<T, M8>(a, W_q, W_s, src1, dst, red, g, l, s); \
}
HY4U4_KERNEL(kernel_hy4_q4u4_mm_f32, float, simdgroup_float8x8)
HY4U4_KERNEL(kernel_hy4_q4u4_mm_f16, half, simdgroup_half8x8)

// ---- llms 12-08 HY4_U8_STAGED (work/20261207_ds4hy4/apply_u8staged.py): kernel_hy4_q8u8_mm_staged -- kernel_mul_mm's float-tile form (64 weight rows x 32 batch
// rows a threadgroup, K steps of 32, A and B in threadgroup memory) with the A tile read from Neon's U8 layout: thread t loads uint4 (t & 63) of 32-row tile
// (t >> 6) of the block and writes its 16 dequantized weights where kernel_mul_mm's q8_0 loader writes them (see apply_u8staged.py for the map).
struct hy4_u8s_args { int K; int M; int N; int nb32; int x_row; int out_row; int bc_out; int pad_; };
kernel void kernel_hy4_q8u8_mm_staged(constant hy4_u8s_args & a [[buffer(0)]], device const char * W_q [[buffer(1)]], device const char * W_s [[buffer(2)]],
                                      device const float * src1 [[buffer(3)]], device float * dst [[buffer(4)]], threadgroup char * shmem [[threadgroup(0)]],
                                      uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]],
                                      ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float * sa = (threadgroup float *)(shmem);
    threadgroup float * sb = (threadgroup float *)(shmem + 64u * 32u * sizeof(float));
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK  = 32;
    constexpr int NL1 = NK / 8;
    const int r0 = (int)tgpig.y * NR0;
    const int r1 = (int)tgpig.x * NR1;
    const short nr0 = (a.M - r0 < NR0) ? (short)(a.M - r0) : (short)NR0;
    const short nr1 = (a.N - r1 < NR1) ? (short)(a.N - r1) : (short)NR1;
    const short lr1 = ((short)tiitg / NL1) < nr1 ? ((short)tiitg / NL1) : nr1 - 1;
    const short iy = 8 * (tiitg % NL1);
    device const float * y = src1 + (ulong)(r1 + lr1) * (ulong)a.x_row + (ulong)iy;
    const short at = (short)(tiitg >> 6), u = (short)(tiitg & 63), h = u >> 5, l = u & 31;
    const short fm = hy4u_fm((ushort)l), fn = hy4u_fn((ushort)l);
    const int gx = (r0 >> 5) + at;
    device const uint4 * q8_base = (device const uint4 *)W_q + (ulong)gx * (ulong)a.nb32 * 64ul + (ulong)u;
    device const half4 * s_base  = (device const half4 *)W_s + (ulong)gx * (ulong)a.nb32 * 8ul + (ulong)fm;
    simdgroup_float8x8 ma[4];
    simdgroup_float8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    /* the thread's 16 threadgroup offsets, fixed for every K step (byte bb of component c lands at row 32 at + 8 t + fm, column 16 (s >> 1) + 2 (fn + e) + (s & 1),
     * t = 2 h + (c >> 1), s = 2 (c & 1) + (bb >> 1), e = bb & 1) */
    ushort off[16];
    for (short c = 0; c < 4; c++) {
        const short t = 2 * h + (c >> 1), lohi = c & 1;
        for (short bb = 0; bb < 4; bb++) {
            const short s = 2 * lohi + (bb >> 1), e = bb & 1;
            const short Rr = 32 * at + 8 * t + fm;
            const short Kk = 16 * (s >> 1) + 2 * (fn + e) + (s & 1);
            off[4 * c + bb] = (ushort)(64 * (8 * (Kk >> 3) + (Rr >> 3)) + 8 * (Kk & 7) + (Rr & 7));
        }
    }
    int ib = 0;
    for (int loop_k = 0; loop_k < a.K; loop_k += NK, ib++) {
        const uint4 q = q8_base[(ulong)ib * 64ul];
        const half4 sc4 = s_base[(ulong)ib * 8ul];
        const float d0 = (float)sc4[2 * h], d1 = (float)sc4[2 * h + 1];
        const float4 v0 = float4(as_type<char4>(q.x)) * d0, v1 = float4(as_type<char4>(q.y)) * d0;
        const float4 v2 = float4(as_type<char4>(q.z)) * d1, v3 = float4(as_type<char4>(q.w)) * d1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sa[off[0]] = v0.x; sa[off[1]] = v0.y; sa[off[2]] = v0.z; sa[off[3]] = v0.w;
        sa[off[4]] = v1.x; sa[off[5]] = v1.y; sa[off[6]] = v1.z; sa[off[7]] = v1.w;
        sa[off[8]] = v2.x; sa[off[9]] = v2.y; sa[off[10]] = v2.z; sa[off[11]] = v2.w;
        sa[off[12]] = v3.x; sa[off[13]] = v3.y; sa[off[14]] = v3.z; sa[off[15]] = v3.w;
        {
            const short sx = (tiitg % NL1);
            const short sy = (tiitg / NL1) / 8;
            const short ly = (tiitg / NL1) % 8;
            const short ib2 = 4 * sx + sy;
            *(threadgroup float2x4 *)(sb + 64 * ib2 + 8 * ly) = (float2x4)(*((device float2x4 *) y));
        }
        y += NK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float * lsma = (sa + 4 * 64 * (sgitg % 2));
        threadgroup const float * lsmb = (sb + 2 * 64 * (sgitg / 2));
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }
    if (!a.bc_out || (r0 + NR0 <= a.M && r1 + NR1 <= a.N)) {
        device float * C = dst + (r0 + 32 * (sgitg & 1)) + (ulong)(r1 + 16 * (sgitg >> 1)) * (ulong)a.out_row;
        for (short i = 0; i < 8; i++) simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)a.out_row * (i / 4), (ulong)a.out_row, 0, false);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
        for (short i = 0; i < 8; i++) simdgroup_store(mc[i], temp_str + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += NR1) {
                device float * D = dst + r0 + (ulong)(r1 + j) * (ulong)a.out_row;
                threadgroup float * Cs = temp_str + (j * NR0);
                for (int i = 0; i < nr0; i++) D[i] = Cs[i];
            }
        }
    }
}

// ---- llms 12-08 HY4_GRPEXP_PAIR (apply_grppair.py): the shim's half2 pair-table forms of kernel_hy4g_gus / kernel_hy4g_dn (bit-identical)
kernel void kernel_hy4g_gus_p(
        constant hy4g_gus_args & a         [[buffer(0)]],
        device const uint2     * P_gate    [[buffer(1)]],
        device const half      * S_gate    [[buffer(2)]],
        device const uint2     * P_up      [[buffer(3)]],
        device const half      * S_up      [[buffer(4)]],
        constant float     * alpha     [[buffer(5)]],
        device const float     * src1      [[buffer(6)]],
        device       float     * dst       [[buffer(7)]],
        device const uint      * tile_meta [[buffer(8)]],
        device const uint      * slot_lst  [[buffer(9)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint ti = tgpig.y;
    if (ti >= tile_meta[0]) return;

    const uint eid   = tile_meta[1u + 3u * ti + 0u];
    const uint s_off = tile_meta[1u + 3u * ti + 1u];
    const uint m_cnt = tile_meta[1u + 3u * ti + 2u]; // 1..32
    const uint row0  = tgpig.x * 64u;
    if (row0 >= a.M) return;

    const uint tid = (uint)sgitg * 32u + (uint)tiisg; // 0..255
    device half * dst_f16 = (device half *)dst;

    if (eid >= 512u) {
        for (uint idx = tid; idx < 64u * m_cnt; idx += 256u) {
            const uint lr = idx / m_cnt;
            const uint ln = idx % m_cnt;
            const uint gr = row0 + lr;
            if (gr < a.M) {
                const uint s = slot_lst[s_off + ln];
                const ulong o = (ulong)(s / a.ne20) * a.nb2_elem + (ulong)(s % a.ne20) * a.nb1_elem + gr;
                if (a.dst_is_f16 != 0u) dst_f16[o] = half(0.0h);
                else                    dst[o]     = 0.0f;
            }
        }
        return;
    }

    const uint nw = a.K >> 5;
    const uint nb = a.K >> 8;

    threadgroup half sa_g[64 * 32]; // 4,096 B
    threadgroup half sa_u[64 * 32]; // 4,096 B
    threadgroup half sb[32 * 32];   // 2,048 B
    threadgroup half2 tpe[128];     // 512 B: (te[k & 63], te[k >> 1]) -- two consecutive weights' even-plane values from one 7-bit window
    threadgroup half2 tpo[128];     // 512 B
    threadgroup uint sl_tok[32];    // 128 B
    threadgroup uint sl_idx[32];    // 128 B

    if (tid < 128u) {
        const uint k0w = tid & 63u, k1w = tid >> 1;
        float se0 = 0.0f, so0 = 0.0f, se1 = 0.0f, so1 = 0.0f;
        for (uint j = 0u; j < 6u; ++j) {
            se0 += alpha[2u * j + 0u] * (((k0w >> j) & 1u) ? 1.0f : -1.0f);
            so0 += alpha[2u * j + 1u] * (((k0w >> j) & 1u) ? 1.0f : -1.0f);
            se1 += alpha[2u * j + 0u] * (((k1w >> j) & 1u) ? 1.0f : -1.0f);
            so1 += alpha[2u * j + 1u] * (((k1w >> j) & 1u) ? 1.0f : -1.0f);
        }
        tpe[tid] = half2(half(se0), half(se1));
        tpo[tid] = half2(half(so0), half(so1));
    } else if (tid < 160u) {
        const uint r = tid - 128u;
        if (r < m_cnt) {
            const uint s = slot_lst[s_off + r];
            sl_tok[r] = s / a.ne20;
            sl_idx[r] = s % a.ne20;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong p_exp_off  = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2) : ((ulong)eid * a.M * nw);
    const ulong sc_exp_off = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2 * 4ul) : ((ulong)eid * a.M * nb);
    device const uint2 * Pg_e  = P_gate + p_exp_off;
    device const half  * Sg_e  = S_gate + sc_exp_off;
    device const uint2 * Pu_e  = P_up   + p_exp_off;
    device const half  * Su_e  = S_up   + sc_exp_off;

    const uint sg_m = (uint)(sgitg & 3);  // 0..3 -> 16 rows each
    const uint sg_n = (uint)(sgitg >> 2); // 0..1 -> 16 cols each
    const bool sg_active = (sg_n == 0u) || (m_cnt > 16u);
    const bool has_ni1   = (m_cnt > (sg_n * 16u + 8u));

    // ONLY 4 + 4 = 8 half8x8 accumulators per SG -> ZERO register spill!
    simdgroup_half8x8 mg[4];
    simdgroup_half8x8 mu[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        mg[i] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
        mu[i] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    }

    const uint w_row = tid >> 2;  // 0..63
    const uint w_q   = tid & 3u;  // 0..3 -> 8 cols
    const uint g_row = row0 + w_row;
    const bool row_ok = (g_row < a.M);
    const half gain_h = half(a.gain);

    // 256 threads load sb[32*32] = 1024 halves -> 4 elems/thread (coalesced float4!)
    const uint b_n = tid >> 3;    // 0..31 token
    const uint b_q = tid & 7u;    // 0..7 -> 4 K-cols
    const bool tok_ok = (b_n < m_cnt);
    device const float * x_ptr = tok_ok
        ? (src1 + (ulong)sl_tok[b_n] * a.nb12_f32 + (ulong)(sl_idx[b_n] % a.ne11) * a.nb11_f32)
        : src1;

    for (uint w = 0u; w < nw; ++w) {
        const uint blk   = w >> 3;
        const uint w_loc = w & 7u;
        const uint w_nxt = (blk << 3) | ((w_loc + 1u) & 7u);

        // 1. Load sb[32*32] + dequant BOTH gate->sa_g AND up->sa_u before ONE barrier!
        const uint k0 = (w << 5) + b_q * 4u;
        if (tok_ok) {
            const half4 h0 = half4(*(device const float4 *)(x_ptr + k0));
            sb[(b_q * 4u + 0u) * 32u + b_n] = h0[0];
            sb[(b_q * 4u + 1u) * 32u + b_n] = h0[1];
            sb[(b_q * 4u + 2u) * 32u + b_n] = h0[2];
            sb[(b_q * 4u + 3u) * 32u + b_n] = h0[3];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) sb[(b_q * 4u + i) * 32u + b_n] = half(0.0h);
        }

        const uint c0 = w_q * 8u;
        threadgroup half * dst_g = sa_g + w_row * 32u + c0;
        threadgroup half * dst_u = sa_u + w_row * 32u + c0;
        if (row_ok) {
            const uint row_w0 = g_row * nw + w;
            const uint row_w1 = g_row * nw + w_nxt;
            const uint sc_idx = g_row * nb + blk;
            {
                const uint2 cur = Pg_e[row_w0];
                uint pe32, po32;
                if (w_q < 3u) { pe32 = cur.x >> c0; po32 = cur.y >> c0; }
                else { const uint2 nxt = Pg_e[row_w1]; pe32 = (cur.x >> 24) | ((nxt.x & 0x1Fu) << 8); po32 = (cur.y >> 24) | ((nxt.y & 0x1Fu) << 8); }
                const half sc = Sg_e[sc_idx] * gain_h;
                const half2 sc2 = half2(sc);
                half2 wp[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) wp[i] = sc2 * (tpe[(pe32 >> (2u * i)) & 0x7Fu] + tpo[(po32 >> (2u * i)) & 0x7Fu]);
                half wv[8] = {wp[0].x, wp[0].y, wp[1].x, wp[1].y, wp[2].x, wp[2].y, wp[3].x, wp[3].y};
                ((threadgroup half4 *)dst_g)[0] = half4(wv[0], wv[1], wv[2], wv[3]);
                ((threadgroup half4 *)dst_g)[1] = half4(wv[4], wv[5], wv[6], wv[7]);
            }
            {
                const uint2 cur = Pu_e[row_w0];
                uint pe32, po32;
                if (w_q < 3u) { pe32 = cur.x >> c0; po32 = cur.y >> c0; }
                else { const uint2 nxt = Pu_e[row_w1]; pe32 = (cur.x >> 24) | ((nxt.x & 0x1Fu) << 8); po32 = (cur.y >> 24) | ((nxt.y & 0x1Fu) << 8); }
                const half sc = Su_e[sc_idx] * gain_h;
                const half2 sc2 = half2(sc);
                half2 wp[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) wp[i] = sc2 * (tpe[(pe32 >> (2u * i)) & 0x7Fu] + tpo[(po32 >> (2u * i)) & 0x7Fu]);
                half wv[8] = {wp[0].x, wp[0].y, wp[1].x, wp[1].y, wp[2].x, wp[2].y, wp[3].x, wp[3].y};
                ((threadgroup half4 *)dst_u)[0] = half4(wv[0], wv[1], wv[2], wv[3]);
                ((threadgroup half4 *)dst_u)[1] = half4(wv[4], wv[5], wv[6], wv[7]);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) { dst_g[i] = half(0.0h); dst_u[i] = half(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Single-pass MMA: load mb ONCE per ks and reuse for BOTH gate & up!
        if (sg_active) {
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 mb0, mb1;
                simdgroup_load(mb0, sb + ks * 32u + (sg_n * 16u + 0u), 32u);
                if (has_ni1) simdgroup_load(mb1, sb + ks * 32u + (sg_n * 16u + 8u), 32u);

                simdgroup_half8x8 mag0, mag1;
                simdgroup_load(mag0, sa_g + (sg_m * 16u + 0u) * 32u + ks, 32u);
                simdgroup_load(mag1, sa_g + (sg_m * 16u + 8u) * 32u + ks, 32u);
                simdgroup_multiply_accumulate(mg[0], mag0, mb0, mg[0]);
                simdgroup_multiply_accumulate(mg[2], mag1, mb0, mg[2]);
                if (has_ni1) {
                    simdgroup_multiply_accumulate(mg[1], mag0, mb1, mg[1]);
                    simdgroup_multiply_accumulate(mg[3], mag1, mb1, mg[3]);
                }

                simdgroup_half8x8 mau0, mau1;
                simdgroup_load(mau0, sa_u + (sg_m * 16u + 0u) * 32u + ks, 32u);
                simdgroup_load(mau1, sa_u + (sg_m * 16u + 8u) * 32u + ks, 32u);
                simdgroup_multiply_accumulate(mu[0], mau0, mb0, mu[0]);
                simdgroup_multiply_accumulate(mu[2], mau1, mb0, mu[2]);
                if (has_ni1) {
                    simdgroup_multiply_accumulate(mu[1], mau0, mb1, mu[1]);
                    simdgroup_multiply_accumulate(mu[3], mau1, mb1, mu[3]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. 1-PASS parallel epilogue: ALL 8 SGs store simultaneously into sa_g[64*32] & sa_u[64*32]!
    if (sg_active) {
        simdgroup_store(mg[0], sa_g + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 0u), 32u);
        simdgroup_store(mg[2], sa_g + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 0u), 32u);
        simdgroup_store(mu[0], sa_u + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 0u), 32u);
        simdgroup_store(mu[2], sa_u + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 0u), 32u);
        if (has_ni1) {
            simdgroup_store(mg[1], sa_g + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 8u), 32u);
            simdgroup_store(mg[3], sa_g + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 8u), 32u);
            simdgroup_store(mu[1], sa_u + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 8u), 32u);
            simdgroup_store(mu[3], sa_u + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 8u), 32u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 64u * m_cnt; idx += 256u) {
        const uint lr = idx / m_cnt;
        const uint ln = idx % m_cnt;
        const uint gr = row0 + lr;
        if (gr < a.M) {
            const float g = (float)sa_g[lr * 32u + ln];
            const float u = (float)sa_u[lr * 32u + ln];
            const float gc = a.has_limit ? min(g, a.limit) : g;
            const float uc = a.has_limit ? clamp(u, -a.limit, a.limit) : u;
            const float y = (gc / (1.0f + exp(-gc))) * uc;
            const ulong o = (ulong)sl_tok[ln] * a.nb2_elem + (ulong)sl_idx[ln] * a.nb1_elem + gr;
            if (a.dst_is_f16 != 0u) dst_f16[o] = half(y);
            else                    dst[o]     = y;
        }
    }
}

kernel void kernel_hy4g_dn_p(
        constant hy4g_mm_args & a         [[buffer(0)]],
        device const uint2    * P_bits    [[buffer(1)]],
        device const half     * sc_buf    [[buffer(2)]],
        constant float    * alpha     [[buffer(3)]],
        device const float    * src1      [[buffer(4)]],
        device       float    * dst       [[buffer(5)]],
        device const uint     * tile_meta [[buffer(6)]],
        device const uint     * slot_lst  [[buffer(7)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint ti = tgpig.y;
    if (ti >= tile_meta[0]) return;

    const uint eid   = tile_meta[1u + 3u * ti + 0u];
    const uint s_off = tile_meta[1u + 3u * ti + 1u];
    const uint m_cnt = tile_meta[1u + 3u * ti + 2u]; // 1..32
    const uint row0  = tgpig.x * 64u;
    if (row0 >= a.M) return;

    const uint tid = (uint)sgitg * 32u + (uint)tiisg; // 0..127

    // Astra #1 fix: explicitly zero-fill invalid / negative expert slots (bucket eid >= 512)!
    if (eid >= 512u) {
        for (uint idx = tid; idx < 64u * m_cnt; idx += 128u) {
            const uint lr = idx / m_cnt;
            const uint ln = idx % m_cnt;
            const uint gr = row0 + lr;
            if (gr < a.M) {
                const uint s = slot_lst[s_off + ln];
                dst[(ulong)(s / a.ne20) * a.nb2_f32 + (ulong)(s % a.ne20) * a.nb1_f32 + gr] = 0.0f;
            }
        }
        return;
    }

    const uint nw = a.K >> 5; // 48
    const uint nb = a.K >> 8; // 6

    threadgroup half sa[64 * 32]; // 4,096 B: [m_loc][k_loc]
    threadgroup half sb[32 * 32]; // 2,048 B: [k_loc][n_loc] (HALF of M64!)
    threadgroup half2 tpe[128];   // 512 B: (te[k & 63], te[k >> 1])
    threadgroup half2 tpo[128];   // 512 B
    threadgroup uint sl_tok[32];  // 128 B
    threadgroup uint sl_idx[32];  // 128 B

    if (tid < 128u) {
        const uint k0w = tid & 63u, k1w = tid >> 1;
        float se0 = 0.0f, so0 = 0.0f, se1 = 0.0f, so1 = 0.0f;
        for (uint j = 0u; j < 6u; ++j) {
            se0 += alpha[2u * j + 0u] * (((k0w >> j) & 1u) ? 1.0f : -1.0f);
            so0 += alpha[2u * j + 1u] * (((k0w >> j) & 1u) ? 1.0f : -1.0f);
            se1 += alpha[2u * j + 0u] * (((k1w >> j) & 1u) ? 1.0f : -1.0f);
            so1 += alpha[2u * j + 1u] * (((k1w >> j) & 1u) ? 1.0f : -1.0f);
        }
        tpe[tid] = half2(half(se0), half(se1));
        tpo[tid] = half2(half(so0), half(so1));
    }
    if (tid < 32u) {
        const uint r = tid;
        if (r < m_cnt) {
            const uint s = slot_lst[s_off + r];
            sl_tok[r] = s / a.ne20;
            sl_idx[r] = s % a.ne20;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong p_exp_off  = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2) : ((ulong)eid * a.M * nw);
    const ulong sc_exp_off = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2 * 4ul) : ((ulong)eid * a.M * nb);
    device const uint2 * P_e  = P_bits + p_exp_off;
    device const half  * sc_e = sc_buf + sc_exp_off;

    // ALL 4 SGs are 100% active: sg_m = sgitg (0..3 -> 16 rows each x 32 cols)!
    const uint sg_m = (uint)sgitg;
    simdgroup_half8x8 mc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));

    // 128 threads -> 64 rows x 2 halves of 16 weights (2x fewer P_e/sc_e loads than M64!)
    const uint w_row = tid >> 1;       // 0..63
    const uint w_q   = tid & 1u;       // 0..1 -> 16 cols [16*w_q .. +15]
    const uint g_row = row0 + w_row;
    const bool row_ok = (g_row < a.M);
    const half gain_h = half(a.gain);

    // 128 threads -> 32 tokens x 4 chunks of 8 K-cols (100% coalesced, ZERO idle threads!)
    const uint b_n = tid >> 2;         // 0..31
    const uint b_q = tid & 3u;         // 0..3 -> 8 K-cols
    const bool tok_ok = (b_n < m_cnt);
    const ulong x_elem_off = tok_ok
        ? ((ulong)sl_tok[b_n] * a.nb12_elem + (ulong)(sl_idx[b_n] % a.ne11) * a.nb11_elem)
        : 0ul;
    device const float * x_ptr_f32 = src1 + x_elem_off;
    device const half  * x_ptr_f16 = ((device const half *)src1) + x_elem_off;

    // llms k_my_dn32_cw: the K loop by tile token count, constant MMA widths of 1 / 2 / 3 / 4 blocks of 8 columns
    if (m_cnt <= 8u) {
    for (uint w = 0u; w < nw; ++w) {
        const uint blk   = w >> 3;
        const uint w_loc = w & 7u;
        const uint w_nxt = (blk << 3) | ((w_loc + 1u) & 7u);

        if (row_ok) {
            // llms k_my_dn32_w32: this thread's 16 columns from ONE 32-bit window (bits c0 .. c0 + 20 of the 64-bit word), indices as 32-bit
            const uint2 cur = P_e[g_row * nw + w];
            uint pe32, po32;
            if (w_q == 0u) { pe32 = cur.x; po32 = cur.y; }
            else { const uint2 nxt = P_e[g_row * nw + w_nxt]; pe32 = (cur.x >> 16) | ((nxt.x & 0x1Fu) << 16); po32 = (cur.y >> 16) | ((nxt.y & 0x1Fu) << 16); }
            const half sc = sc_e[g_row * nb + blk] * gain_h;
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            const half2 sc2 = half2(sc);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                ((threadgroup half2 *)dst_a)[i] = sc2 * (tpe[(pe32 >> (2u * i)) & 0x7Fu] + tpo[(po32 >> (2u * i)) & 0x7Fu]);
            }
        } else {
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) dst_a[i] = half(0.0h);
        }

        const uint k0 = (w << 5) + b_q * 8u;
        if (tok_ok) {
            half4 h0, h1;
            if (a.src1_is_f16 != 0u) {
                h0 = *(device const half4 *)(x_ptr_f16 + k0);
                h1 = *(device const half4 *)(x_ptr_f16 + k0 + 4u);
            } else {
                h0 = half4(*(device const float4 *)(x_ptr_f32 + k0));
                h1 = half4(*(device const float4 *)(x_ptr_f32 + k0 + 4u));
            }
            sb[(b_q * 8u + 0u) * 32u + b_n] = h0[0];
            sb[(b_q * 8u + 1u) * 32u + b_n] = h0[1];
            sb[(b_q * 8u + 2u) * 32u + b_n] = h0[2];
            sb[(b_q * 8u + 3u) * 32u + b_n] = h0[3];
            sb[(b_q * 8u + 4u) * 32u + b_n] = h1[0];
            sb[(b_q * 8u + 5u) * 32u + b_n] = h1[1];
            sb[(b_q * 8u + 6u) * 32u + b_n] = h1[2];
            sb[(b_q * 8u + 7u) * 32u + b_n] = h1[3];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sb[(b_q * 8u + i) * 32u + b_n] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tensor-Core MMA: A[16x32] * B[32x32] -> C[16x32]
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, sa + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sa + (sg_m * 16u + 8u) * 32u + ks, 32u);
            #pragma unroll
            for (uint ni = 0u; ni < 1u; ++ni) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sb + ks * 32u + ni * 8u, 32u);
                simdgroup_multiply_accumulate(mc[0u * 4u + ni], ma0, mb, mc[0u * 4u + ni]);
                simdgroup_multiply_accumulate(mc[1u * 4u + ni], ma1, mb, mc[1u * 4u + ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    } else if (m_cnt <= 16u) {
    for (uint w = 0u; w < nw; ++w) {
        const uint blk   = w >> 3;
        const uint w_loc = w & 7u;
        const uint w_nxt = (blk << 3) | ((w_loc + 1u) & 7u);

        if (row_ok) {
            // llms k_my_dn32_w32: this thread's 16 columns from ONE 32-bit window (bits c0 .. c0 + 20 of the 64-bit word), indices as 32-bit
            const uint2 cur = P_e[g_row * nw + w];
            uint pe32, po32;
            if (w_q == 0u) { pe32 = cur.x; po32 = cur.y; }
            else { const uint2 nxt = P_e[g_row * nw + w_nxt]; pe32 = (cur.x >> 16) | ((nxt.x & 0x1Fu) << 16); po32 = (cur.y >> 16) | ((nxt.y & 0x1Fu) << 16); }
            const half sc = sc_e[g_row * nb + blk] * gain_h;
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            const half2 sc2 = half2(sc);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                ((threadgroup half2 *)dst_a)[i] = sc2 * (tpe[(pe32 >> (2u * i)) & 0x7Fu] + tpo[(po32 >> (2u * i)) & 0x7Fu]);
            }
        } else {
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) dst_a[i] = half(0.0h);
        }

        const uint k0 = (w << 5) + b_q * 8u;
        if (tok_ok) {
            half4 h0, h1;
            if (a.src1_is_f16 != 0u) {
                h0 = *(device const half4 *)(x_ptr_f16 + k0);
                h1 = *(device const half4 *)(x_ptr_f16 + k0 + 4u);
            } else {
                h0 = half4(*(device const float4 *)(x_ptr_f32 + k0));
                h1 = half4(*(device const float4 *)(x_ptr_f32 + k0 + 4u));
            }
            sb[(b_q * 8u + 0u) * 32u + b_n] = h0[0];
            sb[(b_q * 8u + 1u) * 32u + b_n] = h0[1];
            sb[(b_q * 8u + 2u) * 32u + b_n] = h0[2];
            sb[(b_q * 8u + 3u) * 32u + b_n] = h0[3];
            sb[(b_q * 8u + 4u) * 32u + b_n] = h1[0];
            sb[(b_q * 8u + 5u) * 32u + b_n] = h1[1];
            sb[(b_q * 8u + 6u) * 32u + b_n] = h1[2];
            sb[(b_q * 8u + 7u) * 32u + b_n] = h1[3];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sb[(b_q * 8u + i) * 32u + b_n] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tensor-Core MMA: A[16x32] * B[32x32] -> C[16x32]
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, sa + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sa + (sg_m * 16u + 8u) * 32u + ks, 32u);
            #pragma unroll
            for (uint ni = 0u; ni < 2u; ++ni) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sb + ks * 32u + ni * 8u, 32u);
                simdgroup_multiply_accumulate(mc[0u * 4u + ni], ma0, mb, mc[0u * 4u + ni]);
                simdgroup_multiply_accumulate(mc[1u * 4u + ni], ma1, mb, mc[1u * 4u + ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    } else if (m_cnt <= 24u) {
    for (uint w = 0u; w < nw; ++w) {
        const uint blk   = w >> 3;
        const uint w_loc = w & 7u;
        const uint w_nxt = (blk << 3) | ((w_loc + 1u) & 7u);

        if (row_ok) {
            // llms k_my_dn32_w32: this thread's 16 columns from ONE 32-bit window (bits c0 .. c0 + 20 of the 64-bit word), indices as 32-bit
            const uint2 cur = P_e[g_row * nw + w];
            uint pe32, po32;
            if (w_q == 0u) { pe32 = cur.x; po32 = cur.y; }
            else { const uint2 nxt = P_e[g_row * nw + w_nxt]; pe32 = (cur.x >> 16) | ((nxt.x & 0x1Fu) << 16); po32 = (cur.y >> 16) | ((nxt.y & 0x1Fu) << 16); }
            const half sc = sc_e[g_row * nb + blk] * gain_h;
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            const half2 sc2 = half2(sc);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                ((threadgroup half2 *)dst_a)[i] = sc2 * (tpe[(pe32 >> (2u * i)) & 0x7Fu] + tpo[(po32 >> (2u * i)) & 0x7Fu]);
            }
        } else {
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) dst_a[i] = half(0.0h);
        }

        const uint k0 = (w << 5) + b_q * 8u;
        if (tok_ok) {
            half4 h0, h1;
            if (a.src1_is_f16 != 0u) {
                h0 = *(device const half4 *)(x_ptr_f16 + k0);
                h1 = *(device const half4 *)(x_ptr_f16 + k0 + 4u);
            } else {
                h0 = half4(*(device const float4 *)(x_ptr_f32 + k0));
                h1 = half4(*(device const float4 *)(x_ptr_f32 + k0 + 4u));
            }
            sb[(b_q * 8u + 0u) * 32u + b_n] = h0[0];
            sb[(b_q * 8u + 1u) * 32u + b_n] = h0[1];
            sb[(b_q * 8u + 2u) * 32u + b_n] = h0[2];
            sb[(b_q * 8u + 3u) * 32u + b_n] = h0[3];
            sb[(b_q * 8u + 4u) * 32u + b_n] = h1[0];
            sb[(b_q * 8u + 5u) * 32u + b_n] = h1[1];
            sb[(b_q * 8u + 6u) * 32u + b_n] = h1[2];
            sb[(b_q * 8u + 7u) * 32u + b_n] = h1[3];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sb[(b_q * 8u + i) * 32u + b_n] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tensor-Core MMA: A[16x32] * B[32x32] -> C[16x32]
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, sa + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sa + (sg_m * 16u + 8u) * 32u + ks, 32u);
            #pragma unroll
            for (uint ni = 0u; ni < 3u; ++ni) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sb + ks * 32u + ni * 8u, 32u);
                simdgroup_multiply_accumulate(mc[0u * 4u + ni], ma0, mb, mc[0u * 4u + ni]);
                simdgroup_multiply_accumulate(mc[1u * 4u + ni], ma1, mb, mc[1u * 4u + ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    } else {
    for (uint w = 0u; w < nw; ++w) {
        const uint blk   = w >> 3;
        const uint w_loc = w & 7u;
        const uint w_nxt = (blk << 3) | ((w_loc + 1u) & 7u);

        if (row_ok) {
            // llms k_my_dn32_w32: this thread's 16 columns from ONE 32-bit window (bits c0 .. c0 + 20 of the 64-bit word), indices as 32-bit
            const uint2 cur = P_e[g_row * nw + w];
            uint pe32, po32;
            if (w_q == 0u) { pe32 = cur.x; po32 = cur.y; }
            else { const uint2 nxt = P_e[g_row * nw + w_nxt]; pe32 = (cur.x >> 16) | ((nxt.x & 0x1Fu) << 16); po32 = (cur.y >> 16) | ((nxt.y & 0x1Fu) << 16); }
            const half sc = sc_e[g_row * nb + blk] * gain_h;
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            const half2 sc2 = half2(sc);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                ((threadgroup half2 *)dst_a)[i] = sc2 * (tpe[(pe32 >> (2u * i)) & 0x7Fu] + tpo[(po32 >> (2u * i)) & 0x7Fu]);
            }
        } else {
            threadgroup half * dst_a = sa + w_row * 32u + w_q * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) dst_a[i] = half(0.0h);
        }

        const uint k0 = (w << 5) + b_q * 8u;
        if (tok_ok) {
            half4 h0, h1;
            if (a.src1_is_f16 != 0u) {
                h0 = *(device const half4 *)(x_ptr_f16 + k0);
                h1 = *(device const half4 *)(x_ptr_f16 + k0 + 4u);
            } else {
                h0 = half4(*(device const float4 *)(x_ptr_f32 + k0));
                h1 = half4(*(device const float4 *)(x_ptr_f32 + k0 + 4u));
            }
            sb[(b_q * 8u + 0u) * 32u + b_n] = h0[0];
            sb[(b_q * 8u + 1u) * 32u + b_n] = h0[1];
            sb[(b_q * 8u + 2u) * 32u + b_n] = h0[2];
            sb[(b_q * 8u + 3u) * 32u + b_n] = h0[3];
            sb[(b_q * 8u + 4u) * 32u + b_n] = h1[0];
            sb[(b_q * 8u + 5u) * 32u + b_n] = h1[1];
            sb[(b_q * 8u + 6u) * 32u + b_n] = h1[2];
            sb[(b_q * 8u + 7u) * 32u + b_n] = h1[3];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sb[(b_q * 8u + i) * 32u + b_n] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tensor-Core MMA: A[16x32] * B[32x32] -> C[16x32]
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, sa + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sa + (sg_m * 16u + 8u) * 32u + ks, 32u);
            #pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sb + ks * 32u + ni * 8u, 32u);
                simdgroup_multiply_accumulate(mc[0u * 4u + ni], ma0, mb, mc[0u * 4u + ni]);
                simdgroup_multiply_accumulate(mc[1u * 4u + ni], ma1, mb, mc[1u * 4u + ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    }

    // Single-pass epilogue directly through sa[64*32]!
    #pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
        simdgroup_store(mc[0u * 4u + ni], sa + (sg_m * 16u + 0u) * 32u + ni * 8u, 32u);
        simdgroup_store(mc[1u * 4u + ni], sa + (sg_m * 16u + 8u) * 32u + ni * 8u, 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 64u * m_cnt; idx += 128u) {
        const uint lr = idx / m_cnt;
        const uint ln = idx % m_cnt;
        const uint gr = row0 + lr;
        if (gr < a.M) {
            dst[(ulong)sl_tok[ln] * a.nb2_f32 + (ulong)sl_idx[ln] * a.nb1_f32 + gr] = (float)sa[lr * 32u + ln];
        }
    }
}

// ---- llms 12-08 HY4_GRPEXP_TPAR (apply_grppair.py): kernel_hy4g_tiles in three passes over 17 threadgroups of 32 buckets (bucket 512: the dropped pairs) --
// count, prefix on one thread, fill in z order -- the same slots and tiles as the one-threadgroup builder (no atomics). cnt: counts [0, 513), slot offsets
// [513, 1026), tile offsets [1026, 1539).
kernel void kernel_hy4g_tcount(constant uint4 & a [[buffer(0)]], device const int32_t * ids [[buffer(1)]], device uint * cnt [[buffer(2)]],
                               uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup ushort blk[2048];
    const uint n_sel = a.x, n_used = a.y, nb21 = a.z, b = tg * 32u + tid;
    uint c = 0u;
    for (uint z0 = 0u; z0 < n_sel; z0 += 2048u) {
        const uint nz = min(2048u, n_sel - z0);
        for (uint i = tid; i < nz; i += nt) {
            const uint z = z0 + i;
            const int e = ids[(ulong)(z / n_used) * nb21 + (z % n_used)];
            blk[i] = (ushort)((e < 0 || e >= 512) ? 512 : e);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b < 513u) for (uint i = 0u; i < nz; ++i) c += (blk[i] == b) ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (b < 513u) cnt[b] = c;
}
kernel void kernel_hy4g_tscan(device uint * cnt [[buffer(0)]], device uint * tiles [[buffer(1)]], uint tid [[thread_position_in_threadgroup]]) {
    if (tid != 0u) return;
    uint s = 0u, ts = 0u;
    for (uint e = 0u; e < 513u; ++e) { cnt[513u + e] = s; cnt[1026u + e] = ts; s += cnt[e]; ts += (cnt[e] + 31u) / 32u; }
    tiles[0] = ts;
}
kernel void kernel_hy4g_tfill(constant uint4 & a [[buffer(0)]], device const int32_t * ids [[buffer(1)]], device uint * slots [[buffer(2)]],
                              device uint * tiles [[buffer(3)]], device const uint * cnt [[buffer(4)]],
                              uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup ushort blk[2048];
    const uint n_sel = a.x, n_used = a.y, nb21 = a.z, b = tg * 32u + tid;
    const uint cb = b < 513u ? cnt[b] : 0u;
    uint w = b < 513u ? cnt[513u + b] : 0u;
    for (uint z0 = 0u; z0 < n_sel; z0 += 2048u) {
        const uint nz = min(2048u, n_sel - z0);
        for (uint i = tid; i < nz; i += nt) {
            const uint z = z0 + i;
            const int e = ids[(ulong)(z / n_used) * nb21 + (z % n_used)];
            blk[i] = (ushort)((e < 0 || e >= 512) ? 512 : e);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cb > 0u) for (uint i = 0u; i < nz; ++i) if (blk[i] == b) slots[w++] = z0 + i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (cb > 0u) {
        const uint ntl = (cb + 31u) / 32u, to = cnt[1026u + b], so = cnt[513u + b];
        for (uint t = 0u; t < ntl; ++t) {
            const uint ti = to + t;
            tiles[1u + 3u * ti + 0u] = b;
            tiles[1u + 3u * ti + 1u] = so + 32u * t;
            tiles[1u + 3u * ti + 2u] = min(32u, cb - 32u * t);
        }
    }
}

// ---- llms 12-08 HY4_WIN_DECOMP (apply_windecomp.py): the window layers' keys and values per head in half, from the products over the window's cells --
// key [c][h] = (no-position part kn[c][h][0, nope), the cell's shared position part kc[c][kvl, kvl + hk - nope)), value [c][h] = vf[c][h]; rows from n_keys on zero
struct hy4_kvd_args { uint n_keys; uint n_keys_pad; uint n_head; uint nope; uint hk; uint hv; uint kd; uint kvl; };
kernel void kernel_hy4_kv_decomp(constant hy4_kvd_args & a [[buffer(0)]], device const float * kn [[buffer(1)]], device const float * vf [[buffer(2)]],
                                 device const float * kc [[buffer(3)]], device half * kh [[buffer(4)]], device half * vh [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint c = tg.x, h = tg.y;
    if (c >= a.n_keys_pad || h >= a.n_head) return;
    const bool live = c < a.n_keys;
    for (uint d = tid; d < a.hk; d += 256u) {
        float v = 0.0f;
        if (live) v = d < a.nope ? kn[(ulong)c * a.n_head * a.nope + (ulong)h * a.nope + d] : kc[(ulong)c * a.kd + a.kvl + (d - a.nope)];
        kh[((ulong)c * a.n_head + h) * a.hk + d] = half(v);
    }
    for (uint d = tid; d < a.hv; d += 256u) {
        const float v = live ? vf[((ulong)c * a.n_head + h) * a.hv + d] : 0.0f;
        vh[((ulong)c * a.n_head + h) * a.hv + d] = half(v);
    }
}

// ---- llms 12-08 HY4_U8_PF64 (apply_u8pf64.py): kernel_hy4_q8u8_pf64 -- Neon's q6u6_pf64 tiling with the U8 decode's operands (see the patch's docstring)
struct hy4_u8p_args { int K; int M; int N; int nb32; int x_row; int out_row; int pad0; int pad1; };
kernel void kernel_hy4_q8u8_pf64(constant hy4_u8p_args & a [[buffer(0)]], device const char * W_q [[buffer(1)]], device const char * W_s [[buffer(2)]],
                                 device const float * src1 [[buffer(3)]], device float * dst [[buffer(4)]], threadgroup half * Xs [[threadgroup(0)]],
                                 uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                                 ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BUF = 64 * 36;
    const short fm = hy4u_fm(tiisg), fn = hy4u_fn(tiisg);
    const ushort tid = sgitg * 32 + tiisg;
    const int sg_m = (int)(sgitg >> 1), t_half = (int)(sgitg & 1);
    const int m_tile = (int)tgpig.x * 2 + sg_m;
    const bool m_ok = m_tile * 32 < a.M;
    const int b_base = (int)tgpig.z * 64, nb32 = a.nb32;
    device const uint4 * q8_base = (device const uint4 *)W_q + (ulong)m_tile * (ulong)nb32 * 64ul + 32ul * (ulong)t_half + (ulong)tiisg;
    device const half2 * s_base = (device const half2 *)((device const half4 *)W_s + (ulong)m_tile * (ulong)nb32 * 8ul + (ulong)fm) + t_half;
    const int tok_lo = (int)(tid >> 3), k4 = (int)(tid & 7) << 2;
    ulong x_row[4];
    _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) x_row[j] = (ulong)min(b_base + tok_lo + j * 16, a.N - 1) * (ulong)a.x_row + (ulong)k4;
    simdgroup_float8x8 acc[8][2];
    _Pragma("clang loop unroll(full)") for (int rt = 0; rt < 8; ++rt) _Pragma("clang loop unroll(full)") for (int t = 0; t < 2; ++t) acc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (int ib = 0; ib < nb32; ++ib) {
        const ulong yo = (ulong)ib * 32ul;
        threadgroup half * Xc = Xs + (ib & 1) * BUF;
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) *(threadgroup half4 *)(Xc + (tok_lo + j * 16) * 36 + k4) = half4(*(device const float4 *)(src1 + x_row[j] + yo));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m_ok) {
            const uint4 q = q8_base[(ulong)ib * 64ul];
            const half2 sc2 = s_base[(ulong)ib * 16ul];
            const uint2 qc[2] = { uint2(q.x, q.y), uint2(q.z, q.w) };
            _Pragma("clang loop unroll(full)") for (int t = 0; t < 2; ++t) {
                const half dc = sc2[t];
                const half4 h_lo = half4(as_type<char4>(qc[t].x)) * dc, h_hi = half4(as_type<char4>(qc[t].y)) * dc;
                simdgroup_half8x8 ma0, ma1, ma2, ma3, mb;
                ma0.thread_elements()[0] = h_lo.x; ma0.thread_elements()[1] = h_lo.y;
                ma1.thread_elements()[0] = h_lo.z; ma1.thread_elements()[1] = h_lo.w;
                ma2.thread_elements()[0] = h_hi.x; ma2.thread_elements()[1] = h_hi.y;
                ma3.thread_elements()[0] = h_hi.z; ma3.thread_elements()[1] = h_hi.w;
                _Pragma("clang loop unroll(full)") for (int rt = 0; rt < 8; ++rt) {
                    const int r0 = 8 * rt + (int)fn, r1 = r0 + 1;
                    const half2 b00 = *(threadgroup const half2 *)(Xc + r0 * 36 + 2 * fm + 0);
                    const half2 b10 = *(threadgroup const half2 *)(Xc + r0 * 36 + 2 * fm + 16);
                    const half2 b01 = *(threadgroup const half2 *)(Xc + r1 * 36 + 2 * fm + 0);
                    const half2 b11 = *(threadgroup const half2 *)(Xc + r1 * 36 + 2 * fm + 16);
                    mb.thread_elements()[0] = b00.x; mb.thread_elements()[1] = b01.x; simdgroup_multiply_accumulate(acc[rt][t], ma0, mb, acc[rt][t]);
                    mb.thread_elements()[0] = b00.y; mb.thread_elements()[1] = b01.y; simdgroup_multiply_accumulate(acc[rt][t], ma1, mb, acc[rt][t]);
                    mb.thread_elements()[0] = b10.x; mb.thread_elements()[1] = b11.x; simdgroup_multiply_accumulate(acc[rt][t], ma2, mb, acc[rt][t]);
                    mb.thread_elements()[0] = b10.y; mb.thread_elements()[1] = b11.y; simdgroup_multiply_accumulate(acc[rt][t], ma3, mb, acc[rt][t]);
                }
            }
        }
    }
    if (!m_ok) return;
    const int i01 = m_tile * 32 + t_half * 16;
    _Pragma("clang loop unroll(full)") for (int rt = 0; rt < 8; ++rt) {
        const int r1_0 = b_base + 8 * rt + (int)fn, r1_1 = r1_0 + 1;
        _Pragma("clang loop unroll(full)") for (int t = 0; t < 2; ++t) {
            const int r0 = i01 + 8 * t + (int)fm;
            if (r0 < a.M) {
                if (r1_0 < a.N) dst[(ulong)r1_0 * (ulong)a.out_row + (ulong)r0] = acc[rt][t].thread_elements()[0];
                if (r1_1 < a.N) dst[(ulong)r1_1 * (ulong)a.out_row + (ulong)r0] = acc[rt][t].thread_elements()[1];
            }
        }
    }
}


// ---- llms 12-11 HY4_Q4U4_LIST: kernel_hy4_q4u4_pf64 -- kernel_hy4_q8u8_pf64 (the 64 x 64 prefill tiles) reading the 4-bit codes: a lane loads one uint2 a 16-column
// half of a K block where the U8 tile loads one uint4; scales, staging, accumulators and stores are the U8 tile's.
kernel void kernel_hy4_q4u4_pf64(constant hy4_u8p_args & a [[buffer(0)]], device const char * W_q [[buffer(1)]], device const char * W_s [[buffer(2)]],
                                 device const float * src1 [[buffer(3)]], device float * dst [[buffer(4)]], threadgroup half * Xs [[threadgroup(0)]],
                                 uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                                 ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BUF = 64 * 36;
    const short fm = hy4u_fm(tiisg), fn = hy4u_fn(tiisg);
    const ushort tid = sgitg * 32 + tiisg;
    const int sg_m = (int)(sgitg >> 1), t_half = (int)(sgitg & 1);
    const int m_tile = (int)tgpig.x * 2 + sg_m;
    const bool m_ok = m_tile * 32 < a.M;
    const int b_base = (int)tgpig.z * 64, nb32 = a.nb32;
    device const uint2 * q4_base = (device const uint2 *)W_q + (ulong)m_tile * (ulong)nb32 * 64ul + 32ul * (ulong)t_half + (ulong)tiisg;
    device const half2 * s_base = (device const half2 *)((device const half4 *)W_s + (ulong)m_tile * (ulong)nb32 * 8ul + (ulong)fm) + t_half;
    const int tok_lo = (int)(tid >> 3), k4 = (int)(tid & 7) << 2;
    ulong x_row[4];
    _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) x_row[j] = (ulong)min(b_base + tok_lo + j * 16, a.N - 1) * (ulong)a.x_row + (ulong)k4;
    simdgroup_float8x8 acc[8][2];
    _Pragma("clang loop unroll(full)") for (int rt = 0; rt < 8; ++rt) _Pragma("clang loop unroll(full)") for (int t = 0; t < 2; ++t) acc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (int ib = 0; ib < nb32; ++ib) {
        const ulong yo = (ulong)ib * 32ul;
        threadgroup half * Xc = Xs + (ib & 1) * BUF;
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) *(threadgroup half4 *)(Xc + (tok_lo + j * 16) * 36 + k4) = half4(*(device const float4 *)(src1 + x_row[j] + yo));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m_ok) {
            const uint2 q = q4_base[(ulong)ib * 64ul];
            const half2 sc2 = s_base[(ulong)ib * 16ul];
            const uint qc[2] = { q.x, q.y };
            _Pragma("clang loop unroll(full)") for (int t = 0; t < 2; ++t) {
                const half dc = sc2[t];
                const uint4 uu_ = uint4(qc[t]);
                const half4 h_lo = half4(int4((uu_ >> uint4(0u, 4u, 8u, 12u)) & 15u) - 8) * dc, h_hi = half4(int4((uu_ >> uint4(16u, 20u, 24u, 28u)) & 15u) - 8) * dc;
                simdgroup_half8x8 ma0, ma1, ma2, ma3, mb;
                ma0.thread_elements()[0] = h_lo.x; ma0.thread_elements()[1] = h_lo.y;
                ma1.thread_elements()[0] = h_lo.z; ma1.thread_elements()[1] = h_lo.w;
                ma2.thread_elements()[0] = h_hi.x; ma2.thread_elements()[1] = h_hi.y;
                ma3.thread_elements()[0] = h_hi.z; ma3.thread_elements()[1] = h_hi.w;
                _Pragma("clang loop unroll(full)") for (int rt = 0; rt < 8; ++rt) {
                    const int r0 = 8 * rt + (int)fn, r1 = r0 + 1;
                    const half2 b00 = *(threadgroup const half2 *)(Xc + r0 * 36 + 2 * fm + 0);
                    const half2 b10 = *(threadgroup const half2 *)(Xc + r0 * 36 + 2 * fm + 16);
                    const half2 b01 = *(threadgroup const half2 *)(Xc + r1 * 36 + 2 * fm + 0);
                    const half2 b11 = *(threadgroup const half2 *)(Xc + r1 * 36 + 2 * fm + 16);
                    mb.thread_elements()[0] = b00.x; mb.thread_elements()[1] = b01.x; simdgroup_multiply_accumulate(acc[rt][t], ma0, mb, acc[rt][t]);
                    mb.thread_elements()[0] = b00.y; mb.thread_elements()[1] = b01.y; simdgroup_multiply_accumulate(acc[rt][t], ma1, mb, acc[rt][t]);
                    mb.thread_elements()[0] = b10.x; mb.thread_elements()[1] = b11.x; simdgroup_multiply_accumulate(acc[rt][t], ma2, mb, acc[rt][t]);
                    mb.thread_elements()[0] = b10.y; mb.thread_elements()[1] = b11.y; simdgroup_multiply_accumulate(acc[rt][t], ma3, mb, acc[rt][t]);
                }
            }
        }
    }
    if (!m_ok) return;
    const int i01 = m_tile * 32 + t_half * 16;
    _Pragma("clang loop unroll(full)") for (int rt = 0; rt < 8; ++rt) {
        const int r1_0 = b_base + 8 * rt + (int)fn, r1_1 = r1_0 + 1;
        _Pragma("clang loop unroll(full)") for (int t = 0; t < 2; ++t) {
            const int r0 = i01 + 8 * t + (int)fm;
            if (r0 < a.M) {
                if (r1_0 < a.N) dst[(ulong)r1_0 * (ulong)a.out_row + (ulong)r0] = acc[rt][t].thread_elements()[0];
                if (r1_1 < a.N) dst[(ulong)r1_1 * (ulong)a.out_row + (ulong)r0] = acc[rt][t].thread_elements()[1];
            }
        }
    }
}


// ---- llms 12-08 HY4_NGRAM_ROWS / HY4_KPOOL_ROWS (apply_ngrows.py): the per-row kernels once over a pass's rows; each threadgroup runs the per-row body
struct hy4_bcast_rows_args { uint width; uint total; };
// llms 12-10 HY4_LOOP_FILE: rows times a per-column vector (the second pass's gates)
kernel void kernel_hy4_mul_bcast_rows(constant hy4_bcast_rows_args & a [[buffer(0)]], device const float * x [[buffer(1)]],
                                      device const float * b [[buffer(2)]], device float * out [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.total) return;
    out[i] = x[i] * b[i % a.width];
}
kernel void kernel_hy4_add_bcast_rows(constant hy4_bcast_rows_args & a [[buffer(0)]], device const float * x [[buffer(1)]],
                                      device const float * b [[buffer(2)]], device float * out [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.total) return;
    out[i] = x[i] + b[i % a.width];
}

struct hy4_engram_mix_rows_args { uint n_embd; float eps; uint n_hc; uint pad; };
kernel void kernel_hy4_engram_mix_rows(
        constant hy4_engram_mix_rows_args & a [[buffer(0)]],
        device       float * x          [[buffer(1)]],   // [rows][hc][n]
        device const float * kv         [[buffer(2)]],   // [rows][hc + 1][n]
        device const float * vnr        [[buffer(3)]],   // [rows][n]
        device const float * gatew      [[buffer(4)]],   // [hc][n]
        device const float * hcs        [[buffer(5)]],   // [hc][n]
        threadgroup float * red         [[threadgroup(0)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint2 tpos [[thread_position_in_threadgroup]],
        uint2 ntg  [[threads_per_threadgroup]]) {
    const uint n = a.n_embd, i = tg.x, t = tg.y, tid = tpos.x, nt = ntg.x;
    device float * xi = x + ((ulong)t * a.n_hc + i) * n;
    device const float * ki = kv + ((ulong)t * (a.n_hc + 1u) + i) * n;
    device const float * vn = vnr + (ulong)t * n;
    float sx = 0.0f, sk = 0.0f;
    for (uint j = tid; j < n; j += nt) { sx += xi[j] * xi[j]; sk += ki[j] * ki[j]; }
    red[tid] = sx;
    red[nt + tid] = sk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nt / 2; s > 0; s >>= 1) {
        if (tid < s) { red[tid] += red[tid + s]; red[nt + tid] += red[nt + tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float rx = 1.0f / sqrt(red[0] / (float)n + a.eps), rk = 1.0f / sqrt(red[nt] / (float)n + a.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float d = 0.0f;
    for (uint j = tid; j < n; j += nt) d += (xi[j] * rx) * (ki[j] * rk) * gatew[(ulong)i * n + j];
    red[tid] = d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nt / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float dot = red[0] / sqrt((float)n);
    const float mag = sqrt(fabs(dot) < 1e-6f ? 1e-6f : fabs(dot));
    const float g = 1.0f / (1.0f + exp(-(dot < 0.0f ? -mag : mag)));
    for (uint j = tid; j < n; j += nt) xi[j] += vn[j] * (g + hcs[(ulong)i * n + j]);
}

kernel void kernel_hy4_kpool_rows(
        constant hy4_kpool_args & a [[buffer(0)]],   // row0: the first group's first row
        device const float * vals  [[buffer(1)]],
        device const float * gates [[buffer(2)]],
        device const float * ape   [[buffer(3)]],
        device const float * normw [[buffer(4)]],
        device       float * outr  [[buffer(5)]],   // [groups][in_dim]
        threadgroup  float * red   [[threadgroup(0)]],
        uint gi  [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]],
        uint nt  [[threads_per_threadgroup]]) {
    const uint row0 = a.row0 + gi * a.kp;
    device float * out = outr + (ulong)gi * a.in_dim;
    float pooled = 0.0f;
    if (tid < a.in_dim) {
        float mx = -1e30f;
        for (uint k = 0; k < a.kp; k++) mx = max(mx, gates[(ulong)(row0 + k) * a.in_dim + tid] + ape[k * a.in_dim + tid]);
        float z = 0.0f, acc = 0.0f;
        for (uint k = 0; k < a.kp; k++) {
            const float e = exp(gates[(ulong)(row0 + k) * a.in_dim + tid] + ape[k * a.in_dim + tid] - mx);
            z += e;
            acc += e * vals[(ulong)(row0 + k) * a.in_dim + tid];
        }
        pooled = acc / z;
    }
    red[tid] = pooled * pooled;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nt / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = 1.0f / sqrt(red[0] / (float)a.in_dim + a.eps);
    if (tid < a.in_dim) out[tid] = pooled * inv * normw[tid];
}


// work/20261207_ds4hy4/apply_q6u6_kernels.metal (12-08): the serving shim's Q6U6 kernels for apply_q6u6.py -- Neon's QXUArgs, Q6Tile32 and q6u6_pf64_impl,
// my exact my_q6_pairs / my_q6p_impl and my paired-decode MMA kernel my_q6dec_pair_impl (the default's NEON_MYQ6 bit 4), copied by tmp/20261207_dirs/q6_extract.py
// from models/neonfw/v1281a/hy4_q8u8_turbo_shim_super_v7_kpool.mm with ds4 names (QXUArgs -> hy4_qxu_args, lane_fm / lane_fn -> hy4u_fm / hy4u_fn,
// Q6Tile32 -> hy4_q6tile32, the functions prefixed hy4q6_); the bodies are unchanged.
struct hy4_qxu_args {
    int32_t  M, K, B, nb11_elems, ne0, nsg, ksplit, has_add;
    int32_t  gz_b, r2;
    uint64_t head_stride_b;
    uint64_t nb12_elems;
    uint64_t dst_stride2;
    float    qhl_margin;
    float    qhl_emax;
    int32_t  qhl_mode;
    int32_t  qhl_pad;
};

struct hy4_q6tile32 {
    uint4 lo[32];   // 512 B
    uint2 hi[32];   // 256 B
    half4 sc[8];    //  64 B -> 832 B exact (16B-aligned, 6.50 bpw in-place inside Q6_K!)
};

template <bool SRC1_F16, bool SINGLE_STREAM = false>
inline void hy4q6_pf64_impl(
        constant hy4_qxu_args & a, device const char * W_q6_raw, device const char * W_sc_raw,
        device const char * src1_raw, device float * dst_f32, device const float * aux_f32,
        threadgroup half * Xs, uint3 tgpig, ushort tiisg, ushort sgitg) {
    constexpr int BUF_STRIDE = 64 * 36;
    const short fm = hy4u_fm(tiisg), fn = hy4u_fn(tiisg);
    const ushort tid = sgitg * 32 + tiisg;
    const int sg_m = (int)(sgitg >> 1), t_half = (int)(sgitg & 1);
    const int m_tile = (int)tgpig.x * 2 + sg_m, i01 = m_tile * 32 + t_half * 16;
    const bool m_ok = (i01 < a.M);
    const int i12 = (int)tgpig.z / a.gz_b, bt = (int)tgpig.z - i12 * a.gz_b;
    const int b_base = bt * 64, i11 = b_base, i02 = i12 / a.r2, nb32 = a.K >> 5;
    const ulong h_off = (ulong)i02 * a.head_stride_b;
    const ulong lo_bytes = ((ulong)a.M * (ulong)a.K) >> 1;
    device const hy4_q6tile32 * t_base = (device const hy4_q6tile32 *)(W_q6_raw + h_off) + (ulong)m_tile * (ulong)nb32;
    device const uint4 * lo_base = (device const uint4 *)(W_q6_raw + h_off) + (ulong)m_tile * (ulong)nb32 * 32ul + (ulong)tiisg;
    device const uint2 * hi_base = (device const uint2 *)(W_q6_raw + h_off + lo_bytes) + (ulong)m_tile * (ulong)nb32 * 32ul + (ulong)tiisg;
    device const half4 * s_base  = (device const half4 *)(W_sc_raw + h_off) + (ulong)m_tile * (ulong)nb32 * 8ul + (ulong)fm;
    device const float * s1_f32 = (device const float *)src1_raw + (ulong)i12 * a.nb12_elems;
    device const half  * s1_f16 = (device const half  *)src1_raw + (ulong)i12 * a.nb12_elems;
    device       float * dst_h  = dst_f32 + (ulong)i12 * a.dst_stride2;
    device const float * aux_h  = aux_f32 + (ulong)i12 * a.dst_stride2;
    const ulong stride = (ulong)a.nb11_elems;
    const int tok_lo = (int)(tid >> 3), k4 = (int)(tid & 7) << 2;
    ulong x_row[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) x_row[j] = (ulong)min(b_base + tok_lo + j * 16, a.B - 1) * stride + (ulong)k4;

    simdgroup_float8x8 acc[8][2];
    #pragma unroll
    for (int rt = 0; rt < 8; ++rt)
        #pragma unroll
        for (int t = 0; t < 2; ++t) acc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int ib = 0; ib < nb32; ++ib) {
        const ulong yo = (ulong)ib * 32ul;
        threadgroup half * Xs_cur = Xs + (ib & 1) * BUF_STRIDE;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            half4 xv = SRC1_F16 ? *(device const half4 *)(s1_f16 + x_row[j] + yo) : half4(*(device const float4 *)(s1_f32 + x_row[j] + yo));
            *(threadgroup half4 *)(Xs_cur + (tok_lo + j * 16) * 36 + k4) = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m_ok) {
            const uint2 lo2 = SINGLE_STREAM ? ((device const uint2 *)(&t_base[ib].lo[tiisg]))[t_half] : ((device const uint2 *)(lo_base + (ulong)ib * 32ul))[t_half];
            const uint  hi1 = SINGLE_STREAM ? ((device const uint  *)(&t_base[ib].hi[tiisg]))[t_half] : ((device const uint  *)(hi_base + (ulong)ib * 32ul))[t_half];
            const half2 sc2 = SINGLE_STREAM ? ((device const half2 *)(&t_base[ib].sc[fm]))[t_half]    : ((device const half2 *)(s_base  + (ulong)ib * 8ul))[t_half];
            const uint  ql[2] = { lo2.x, lo2.y };
            const uint  qh[2] = { hi1 & 0xFFFFu, hi1 >> 16 };
            const half  sc[2] = { sc2.x, sc2.y };
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint wl = ql[t], wh = qh[t];
                const half dc = sc[t];
                const ushort4 u_lo = ushort4(
                    (ushort)(0x6400u | ((wl >>  0) & 0xFu) | (((wh >>  0) & 3u) << 4)),
                    (ushort)(0x6400u | ((wl >>  4) & 0xFu) | (((wh >>  2) & 3u) << 4)),
                    (ushort)(0x6400u | ((wl >>  8) & 0xFu) | (((wh >>  4) & 3u) << 4)),
                    (ushort)(0x6400u | ((wl >> 12) & 0xFu) | (((wh >>  6) & 3u) << 4)));
                const ushort4 u_hi = ushort4(
                    (ushort)(0x6400u | ((wl >> 16) & 0xFu) | (((wh >>  8) & 3u) << 4)),
                    (ushort)(0x6400u | ((wl >> 20) & 0xFu) | (((wh >> 10) & 3u) << 4)),
                    (ushort)(0x6400u | ((wl >> 24) & 0xFu) | (((wh >> 12) & 3u) << 4)),
                    (ushort)(0x6400u | ((wl >> 28) & 0xFu) | (((wh >> 14) & 3u) << 4)));
                const half4 h_lo = (as_type<half4>(u_lo) - (half)1056.0h) * dc;
                const half4 h_hi = (as_type<half4>(u_hi) - (half)1056.0h) * dc;
                simdgroup_half8x8 ma0, ma1, ma2, ma3, mb;
                ma0.thread_elements()[0] = h_lo.x; ma0.thread_elements()[1] = h_lo.y;
                ma1.thread_elements()[0] = h_lo.z; ma1.thread_elements()[1] = h_lo.w;
                ma2.thread_elements()[0] = h_hi.x; ma2.thread_elements()[1] = h_hi.y;
                ma3.thread_elements()[0] = h_hi.z; ma3.thread_elements()[1] = h_hi.w;
                #pragma unroll
                for (int rt = 0; rt < 8; ++rt) {
                    const int r0 = 8 * rt + (int)fn + 0, r1 = 8 * rt + (int)fn + 1;
                    const half2 b00 = *(threadgroup const half2 *)(Xs_cur + r0 * 36 + 2 * fm +  0);
                    const half2 b10 = *(threadgroup const half2 *)(Xs_cur + r0 * 36 + 2 * fm + 16);
                    const half2 b01 = *(threadgroup const half2 *)(Xs_cur + r1 * 36 + 2 * fm +  0);
                    const half2 b11 = *(threadgroup const half2 *)(Xs_cur + r1 * 36 + 2 * fm + 16);
                    mb.thread_elements()[0] = b00.x; mb.thread_elements()[1] = b01.x; simdgroup_multiply_accumulate(acc[rt][t], ma0, mb, acc[rt][t]);
                    mb.thread_elements()[0] = b00.y; mb.thread_elements()[1] = b01.y; simdgroup_multiply_accumulate(acc[rt][t], ma1, mb, acc[rt][t]);
                    mb.thread_elements()[0] = b10.x; mb.thread_elements()[1] = b11.x; simdgroup_multiply_accumulate(acc[rt][t], ma2, mb, acc[rt][t]);
                    mb.thread_elements()[0] = b10.y; mb.thread_elements()[1] = b11.y; simdgroup_multiply_accumulate(acc[rt][t], ma3, mb, acc[rt][t]);
                }
            }
        }
    }
    if (!m_ok) return;
    #pragma unroll
    for (int rt = 0; rt < 8; ++rt) {
        const int r1_0 = i11 + 8 * rt + (int)fn + 0, r1_1 = i11 + 8 * rt + (int)fn + 1;
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int r0 = i01 + 8 * t + (int)fm;
            if (r0 < a.M) {
                if (r1_0 < a.B) { const ulong o0 = (ulong)r1_0 * (ulong)a.ne0 + (ulong)r0; const float v0 = acc[rt][t].thread_elements()[0]; dst_h[o0] = a.has_add ? (v0 + aux_h[o0]) : v0; }
                if (r1_1 < a.B) { const ulong o1 = (ulong)r1_1 * (ulong)a.ne0 + (ulong)r0; const float v1 = acc[rt][t].thread_elements()[1]; dst_h[o1] = a.has_add ? (v1 + aux_h[o1]) : v1; }
            }
        }
    }
}

inline void hy4q6_pairs(uint wl, uint qh16, thread float4 & clo, thread float4 & chi) {
    const uint wh2 = (qh16 & 0xFFu) | ((qh16 & 0xFF00u) << 8);
    const half2 p0 = as_type<half2>(( wl        & 0x000F000Fu) | ((wh2 << 4) & 0x00300030u) | 0x64006400u) - half2(1056.0h);
    const half2 p1 = as_type<half2>(((wl >>  4) & 0x000F000Fu) | ((wh2 << 2) & 0x00300030u) | 0x64006400u) - half2(1056.0h);
    const half2 p2 = as_type<half2>(((wl >>  8) & 0x000F000Fu) | ( wh2       & 0x00300030u) | 0x64006400u) - half2(1056.0h);
    const half2 p3 = as_type<half2>(((wl >> 12) & 0x000F000Fu) | ((wh2 >> 2) & 0x00300030u) | 0x64006400u) - half2(1056.0h);
    clo = float4(p0.x, p1.x, p2.x, p3.x);
    chi = float4(p0.y, p1.y, p2.y, p3.y);
}

template <int NB>
inline void hy4q6_p_impl(
        constant hy4_qxu_args & a, device const char * W_q6_raw, device const char * W_sc_raw,
        device const char * src1_raw, device float * dst_f32, device const float * aux_f32,
        threadgroup float * red, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = (short)a.nsg, fm = hy4u_fm(tiisg), fn = hy4u_fn(tiisg);
    const int i01 = (int)tgpig.x * 32, nb32 = a.K >> 5;
    const int b_per_sg = (nb32 + NSG - 1) / NSG;
    const int ib_lo = (int)sgitg * b_per_sg, ib_hi = min(nb32, ib_lo + b_per_sg);
    const ulong lo_bytes = ((ulong)a.M * (ulong)a.K) >> 1;
    device const uint4 * lo_base = (device const uint4 *)(W_q6_raw) + (ulong)tgpig.x * (ulong)nb32 * 32ul + (ulong)tiisg;
    device const uint2 * hi_base = (device const uint2 *)(W_q6_raw + lo_bytes) + (ulong)tgpig.x * (ulong)nb32 * 32ul + (ulong)tiisg;
    device const half4 * s_base  = (device const half4 *)(W_sc_raw) + (ulong)tgpig.x * (ulong)nb32 * 8ul  + (ulong)fm;
    device const float * s1_f32  = (device const float *)src1_raw;
    const ulong stride = (ulong)a.nb11_elems;
    float4 acc[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = float4(0.0f);
    for (int ib = ib_lo; ib < ib_hi; ++ib) {
        const uint4 lo0123 = lo_base[(ulong)ib * 32ul];
        const uint2 hi0123 = hi_base[(ulong)ib * 32ul];
        const float4 sc4   = float4(s_base[(ulong)ib * 8ul]);
        const ulong yo     = (ulong)ib * 32ul + (ulong)(2 * fn);
        const uint ql[4] = { lo0123.x, lo0123.y, lo0123.z, lo0123.w };
        const uint qh[4] = { hi0123.x & 0xFFFFu, hi0123.x >> 16, hi0123.y & 0xFFFFu, hi0123.y >> 16 };
        const float sc[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
        if (NB == 1) {
            const float4 x0_raw = *(device const float4 *)(s1_f32 + yo);
            const float4 x1_raw = *(device const float4 *)(s1_f32 + yo + 16ul);
            const float4 x0 = float4(x0_raw.x, x0_raw.z, x0_raw.y, x0_raw.w);
            const float4 x1 = float4(x1_raw.x, x1_raw.z, x1_raw.y, x1_raw.w);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float4 c_lo, c_hi; hy4q6_pairs(ql[t], qh[t], c_lo, c_hi);
                acc[0][t] += (dot(c_lo, x0) + dot(c_hi, x1)) * sc[t];
            }
        } else {
            half4 cl[4], ch[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) { float4 c_lo, c_hi; hy4q6_pairs(ql[t], qh[t], c_lo, c_hi); cl[t] = half4(c_lo); ch[t] = half4(c_hi); }
            #pragma unroll
            for (int b = 0; b < NB; ++b) {
                const ulong xo = (ulong)b * stride + yo;
                const float4 x0_raw = *(device const float4 *)(s1_f32 + xo);
                const float4 x1_raw = *(device const float4 *)(s1_f32 + xo + 16ul);
                const float4 x0 = float4(x0_raw.x, x0_raw.z, x0_raw.y, x0_raw.w);
                const float4 x1 = float4(x1_raw.x, x1_raw.z, x1_raw.y, x1_raw.w);
                #pragma unroll
                for (int t = 0; t < 4; ++t) acc[b][t] += (dot(float4(cl[t]), x0) + dot(float4(ch[t]), x1)) * sc[t];
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        acc[b] += simd_shuffle_xor(acc[b], 1);
        acc[b] += simd_shuffle_xor(acc[b], 8);
        if (fn == 0) {
            red[(b * NSG + sgitg) * 32 +  0 + fm] = acc[b].x;
            red[(b * NSG + sgitg) * 32 +  8 + fm] = acc[b].y;
            red[(b * NSG + sgitg) * 32 + 16 + fm] = acc[b].z;
            red[(b * NSG + sgitg) * 32 + 24 + fm] = acc[b].w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int bw = (int)sgitg; bw < NB; bw += NSG) {
        const int r0 = i01 + (int)tiisg;
        if (r0 < a.M) {
            float sum = 0.0f;
            for (short sg = 0; sg < NSG; ++sg) sum += red[(bw * NSG + sg) * 32 + tiisg];
            const ulong oi = (ulong)bw * (ulong)a.ne0 + (ulong)r0;
            dst_f32[oi] = a.has_add ? (sum + aux_f32[oi]) : sum;
        }
    }
}

template <int RT, bool SRC1_F16, bool SINGLE_STREAM = false>
inline void hy4q6_dec_impl(
        constant hy4_qxu_args & a, device const char * W_q6_raw, device const char * W_sc_raw,
        device const char * src1_raw, device float * dst_f32, device const float * aux_f32,
        threadgroup float * red, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = (short)a.nsg, fm = hy4u_fm(tiisg), fn = hy4u_fn(tiisg);
    const int i01 = (int)tgpig.x * 32, k_id = (int)tgpig.y;
    const int i12 = (int)tgpig.z / a.gz_b, bt = (int)tgpig.z - i12 * a.gz_b;
    const int i11 = bt * (8 * RT), i02 = i12 / a.r2, nb32 = a.K >> 5, ks = a.ksplit;
    const int nb_per_ks = (nb32 + ks - 1) / ks;
    const int ks_lo = k_id * nb_per_ks, ks_hi = min(nb32, ks_lo + nb_per_ks);
    const int b_per_sg = (ks_hi - ks_lo + NSG - 1) / NSG;
    const int ib_lo = ks_lo + (int)sgitg * b_per_sg, ib_hi = min(ks_hi, ib_lo + b_per_sg);
    const ulong h_off = (ulong)i02 * a.head_stride_b;
    const ulong lo_bytes = ((ulong)a.M * (ulong)a.K) >> 1;
    device const hy4_q6tile32 * t_base = (device const hy4_q6tile32 *)(W_q6_raw + h_off) + (ulong)tgpig.x * (ulong)nb32;
    device const uint4 * lo_base = (device const uint4 *)(W_q6_raw + h_off) + (ulong)tgpig.x * (ulong)nb32 * 32ul + (ulong)tiisg;
    device const uint2 * hi_base = (device const uint2 *)(W_q6_raw + h_off + lo_bytes) + (ulong)tgpig.x * (ulong)nb32 * 32ul + (ulong)tiisg;
    device const half4 * s_base  = (device const half4 *)(W_sc_raw + h_off) + (ulong)tgpig.x * (ulong)nb32 * 8ul + (ulong)fm;
    device const float * s1_f32 = (device const float *)src1_raw + (ulong)i12 * a.nb12_elems;
    device const half  * s1_f16 = (device const half  *)src1_raw + (ulong)i12 * a.nb12_elems;
    device       float * dst_h  = dst_f32 + (ulong)i12 * a.dst_stride2;
    device const float * aux_h  = aux_f32 + (ulong)i12 * a.dst_stride2;
    const ulong stride = (ulong)a.nb11_elems;

    ulong row0[RT], row1[RT];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        row0[rt] = (ulong)min(i11 + 8 * rt + (int)fn + 0, a.B - 1) * stride + (ulong)(2 * fm);
        row1[rt] = (ulong)min(i11 + 8 * rt + (int)fn + 1, a.B - 1) * stride + (ulong)(2 * fm);
    }
    simdgroup_float8x8 acc[RT][4];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt)
        #pragma unroll
        for (int t = 0; t < 4; ++t) acc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int ib = ib_lo; ib < ib_hi; ++ib) {
        const uint4 lo0123 = SINGLE_STREAM ? t_base[ib].lo[tiisg] : lo_base[(ulong)ib * 32ul];
        const uint2 hi0123 = SINGLE_STREAM ? t_base[ib].hi[tiisg] : hi_base[(ulong)ib * 32ul];
        const half4 sc4    = SINGLE_STREAM ? t_base[ib].sc[fm]    : s_base[(ulong)ib * 8ul];
        const uint  ql[4]  = { lo0123.x, lo0123.y, lo0123.z, lo0123.w };
        const uint  qh[4]  = { hi0123.x & 0xFFFFu, hi0123.x >> 16, hi0123.y & 0xFFFFu, hi0123.y >> 16 };
        const half  sc[4]  = { sc4.x, sc4.y, sc4.z, sc4.w };
        const ulong yo = (ulong)ib * 32ul;
        half2 b00[RT], b10[RT], b01[RT], b11[RT];
        #pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            if (SRC1_F16) {
                b00[rt] = *(device const half2 *)(s1_f16 + row0[rt] + yo +  0);
                b10[rt] = *(device const half2 *)(s1_f16 + row0[rt] + yo + 16);
                b01[rt] = *(device const half2 *)(s1_f16 + row1[rt] + yo +  0);
                b11[rt] = *(device const half2 *)(s1_f16 + row1[rt] + yo + 16);
            } else {
                b00[rt] = half2(*(device const float2 *)(s1_f32 + row0[rt] + yo +  0));
                b10[rt] = half2(*(device const float2 *)(s1_f32 + row0[rt] + yo + 16));
                b01[rt] = half2(*(device const float2 *)(s1_f32 + row1[rt] + yo +  0));
                b11[rt] = half2(*(device const float2 *)(s1_f32 + row1[rt] + yo + 16));
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint wl = ql[t], wh = qh[t];
            const half dc = sc[t];
            const uint wh2 = (wh & 0xFFu) | ((wh & 0xFF00u) << 8);   // llms 12-03 paired decode: the same half bit patterns as u_lo / u_hi, two codes a 32-bit word
            const half2 p0 = as_type<half2>(( wl        & 0x000F000Fu) | ((wh2 << 4) & 0x00300030u) | 0x64006400u);
            const half2 p1 = as_type<half2>(((wl >>  4) & 0x000F000Fu) | ((wh2 << 2) & 0x00300030u) | 0x64006400u);
            const half2 p2 = as_type<half2>(((wl >>  8) & 0x000F000Fu) | ( wh2       & 0x00300030u) | 0x64006400u);
            const half2 p3 = as_type<half2>(((wl >> 12) & 0x000F000Fu) | ((wh2 >> 2) & 0x00300030u) | 0x64006400u);
            const half4 h_lo = (half4(p0.x, p1.x, p2.x, p3.x) - (half)1056.0h) * dc;
            const half4 h_hi = (half4(p0.y, p1.y, p2.y, p3.y) - (half)1056.0h) * dc;
            simdgroup_half8x8 ma0, ma1, ma2, ma3, mb;
            ma0.thread_elements()[0] = h_lo.x; ma0.thread_elements()[1] = h_lo.y;
            ma1.thread_elements()[0] = h_lo.z; ma1.thread_elements()[1] = h_lo.w;
            ma2.thread_elements()[0] = h_hi.x; ma2.thread_elements()[1] = h_hi.y;
            ma3.thread_elements()[0] = h_hi.z; ma3.thread_elements()[1] = h_hi.w;
            #pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                mb.thread_elements()[0] = b00[rt].x; mb.thread_elements()[1] = b01[rt].x; simdgroup_multiply_accumulate(acc[rt][t], ma0, mb, acc[rt][t]);
                mb.thread_elements()[0] = b00[rt].y; mb.thread_elements()[1] = b01[rt].y; simdgroup_multiply_accumulate(acc[rt][t], ma1, mb, acc[rt][t]);
                mb.thread_elements()[0] = b10[rt].x; mb.thread_elements()[1] = b11[rt].x; simdgroup_multiply_accumulate(acc[rt][t], ma2, mb, acc[rt][t]);
                mb.thread_elements()[0] = b10[rt].y; mb.thread_elements()[1] = b11[rt].y; simdgroup_multiply_accumulate(acc[rt][t], ma3, mb, acc[rt][t]);
            }
        }
    }
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            red[(sgitg * 4 + t) * 64 + 2 * tiisg + 0] = acc[rt][t].thread_elements()[0];
            red[(sgitg * 4 + t) * 64 + 2 * tiisg + 1] = acc[rt][t].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short idx = sgitg * 32 + tiisg; idx < 256; idx += NSG * 32) {
            float sum = 0.0f;
            for (short sg = 0; sg < NSG; ++sg) sum += red[sg * 256 + idx];
            const short t = idx >> 6, l = (idx & 63) >> 1, e = idx & 1;
            const int r0 = i01 + 8 * t + hy4u_fm(l), r1 = i11 + 8 * rt + hy4u_fn(l) + e;
            if (r0 < a.M && r1 < a.B) {
                if (ks == 1) { const ulong oi = (ulong)r1 * (ulong)a.ne0 + (ulong)r0; dst_h[oi] = a.has_add ? (sum + aux_h[oi]) : sum; }
                else dst_f32[(ulong)k_id * (ulong)(a.B * a.M) + (ulong)r1 * (ulong)a.M + (ulong)r0] = sum;
            }
        }
        if (rt + 1 < RT) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- llms 12-08 HY4_Q6U6_FILES (apply_q6u6.py): the entry points -- 1-4 rows on my exact kernel, 5+ rows on the 8-padded MMA kernel in 8-row tiles
// (grid z), and the 64 x 64 half-operand tiles
#define HY4Q6P(NAME, NB) \
kernel void NAME(constant hy4_qxu_args & a [[buffer(0)]], device const char * W_q [[buffer(1)]], device const char * W_s [[buffer(2)]], \
                 device const char * src1 [[buffer(3)]], device float * dst [[buffer(4)]], threadgroup float * red [[threadgroup(0)]], \
                 uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    const ulong t0 = (ulong)tgpig.z * (ulong)NB; \
    hy4q6_p_impl<NB>(a, W_q, W_s, src1 + t0 * (ulong)a.nb11_elems * 4ul, dst + t0 * (ulong)a.ne0, dst, red, uint3(tgpig.x, tgpig.y, 0u), tiisg, sgitg); \
}
HY4Q6P(kernel_hy4_q6p_1, 1)
HY4Q6P(kernel_hy4_q6p_2, 2)
HY4Q6P(kernel_hy4_q6p_3, 3)
HY4Q6P(kernel_hy4_q6p_4, 4)
kernel void kernel_hy4_q6rt1(constant hy4_qxu_args & a [[buffer(0)]], device const char * W_q [[buffer(1)]], device const char * W_s [[buffer(2)]],
                             device const char * src1 [[buffer(3)]], device float * dst [[buffer(4)]], threadgroup float * red [[threadgroup(0)]],
                             uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    hy4q6_dec_impl<1, false, false>(a, W_q, W_s, src1, dst, dst, red, tgpig, tiisg, sgitg);
}
kernel void kernel_hy4_q6_pf64(constant hy4_qxu_args & a [[buffer(0)]], device const char * W_q [[buffer(1)]], device const char * W_s [[buffer(2)]],
                               device const char * src1 [[buffer(3)]], device float * dst [[buffer(4)]], threadgroup half * Xs [[threadgroup(0)]],
                               uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    hy4q6_pf64_impl<false, false>(a, W_q, W_s, src1, dst, dst, Xs, tgpig, tiisg, sgitg);
}



// ---- llms 12-08 HY4_U8_PF64H (apply_u8pf64h.py): kernel_hy4_q8u8_pf64h -- kernel_hy4_q8u8_pf64 with a head dimension: grid z = head x 64-row tile; each head's
// weights head_bytes on (codes then scales), its input x_head floats on (0: one input for every head), its output out_head floats on
struct hy4_u8ph_args { int K; int M; int N; int nb32; int x_row; int out_row; int gz; int pad; ulong head_bytes; ulong x_head; ulong out_head; };
kernel void kernel_hy4_q8u8_pf64h(constant hy4_u8ph_args & a [[buffer(0)]], device const char * W_q0 [[buffer(1)]], device const char * W_s0 [[buffer(2)]],
                                  device const float * src10 [[buffer(3)]], device float * dst0 [[buffer(4)]], threadgroup half * Xs [[threadgroup(0)]],
                                  uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                                  ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint hh = tgpig.z / (uint)a.gz, bt = tgpig.z - hh * (uint)a.gz;
    device const char * W_q = W_q0 + (ulong)hh * a.head_bytes;
    device const char * W_s = W_s0 + (ulong)hh * a.head_bytes;
    device const float * src1 = src10 + (ulong)hh * a.x_head;
    device float * dst = dst0 + (ulong)hh * a.out_head;
    constexpr int BUF = 64 * 36;
    const short fm = hy4u_fm(tiisg), fn = hy4u_fn(tiisg);
    const ushort tid = sgitg * 32 + tiisg;
    const int sg_m = (int)(sgitg >> 1), t_half = (int)(sgitg & 1);
    const int m_tile = (int)tgpig.x * 2 + sg_m;
    const bool m_ok = m_tile * 32 < a.M;
    const int b_base = (int)bt * 64, nb32 = a.nb32;
    device const uint4 * q8_base = (device const uint4 *)W_q + (ulong)m_tile * (ulong)nb32 * 64ul + 32ul * (ulong)t_half + (ulong)tiisg;
    device const half2 * s_base = (device const half2 *)((device const half4 *)W_s + (ulong)m_tile * (ulong)nb32 * 8ul + (ulong)fm) + t_half;
    const int tok_lo = (int)(tid >> 3), k4 = (int)(tid & 7) << 2;
    ulong x_row[4];
    _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) x_row[j] = (ulong)min(b_base + tok_lo + j * 16, a.N - 1) * (ulong)a.x_row + (ulong)k4;
    simdgroup_float8x8 acc[8][2];
    _Pragma("clang loop unroll(full)") for (int rt = 0; rt < 8; ++rt) _Pragma("clang loop unroll(full)") for (int t = 0; t < 2; ++t) acc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (int ib = 0; ib < nb32; ++ib) {
        const ulong yo = (ulong)ib * 32ul;
        threadgroup half * Xc = Xs + (ib & 1) * BUF;
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) *(threadgroup half4 *)(Xc + (tok_lo + j * 16) * 36 + k4) = half4(*(device const float4 *)(src1 + x_row[j] + yo));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m_ok) {
            const uint4 q = q8_base[(ulong)ib * 64ul];
            const half2 sc2 = s_base[(ulong)ib * 16ul];
            const uint2 qc[2] = { uint2(q.x, q.y), uint2(q.z, q.w) };
            _Pragma("clang loop unroll(full)") for (int t = 0; t < 2; ++t) {
                const half dc = sc2[t];
                const half4 h_lo = half4(as_type<char4>(qc[t].x)) * dc, h_hi = half4(as_type<char4>(qc[t].y)) * dc;
                simdgroup_half8x8 ma0, ma1, ma2, ma3, mb;
                ma0.thread_elements()[0] = h_lo.x; ma0.thread_elements()[1] = h_lo.y;
                ma1.thread_elements()[0] = h_lo.z; ma1.thread_elements()[1] = h_lo.w;
                ma2.thread_elements()[0] = h_hi.x; ma2.thread_elements()[1] = h_hi.y;
                ma3.thread_elements()[0] = h_hi.z; ma3.thread_elements()[1] = h_hi.w;
                _Pragma("clang loop unroll(full)") for (int rt = 0; rt < 8; ++rt) {
                    const int r0 = 8 * rt + (int)fn, r1 = r0 + 1;
                    const half2 b00 = *(threadgroup const half2 *)(Xc + r0 * 36 + 2 * fm + 0);
                    const half2 b10 = *(threadgroup const half2 *)(Xc + r0 * 36 + 2 * fm + 16);
                    const half2 b01 = *(threadgroup const half2 *)(Xc + r1 * 36 + 2 * fm + 0);
                    const half2 b11 = *(threadgroup const half2 *)(Xc + r1 * 36 + 2 * fm + 16);
                    mb.thread_elements()[0] = b00.x; mb.thread_elements()[1] = b01.x; simdgroup_multiply_accumulate(acc[rt][t], ma0, mb, acc[rt][t]);
                    mb.thread_elements()[0] = b00.y; mb.thread_elements()[1] = b01.y; simdgroup_multiply_accumulate(acc[rt][t], ma1, mb, acc[rt][t]);
                    mb.thread_elements()[0] = b10.x; mb.thread_elements()[1] = b11.x; simdgroup_multiply_accumulate(acc[rt][t], ma2, mb, acc[rt][t]);
                    mb.thread_elements()[0] = b10.y; mb.thread_elements()[1] = b11.y; simdgroup_multiply_accumulate(acc[rt][t], ma3, mb, acc[rt][t]);
                }
            }
        }
    }
    if (!m_ok) return;
    const int i01 = m_tile * 32 + t_half * 16;
    _Pragma("clang loop unroll(full)") for (int rt = 0; rt < 8; ++rt) {
        const int r1_0 = b_base + 8 * rt + (int)fn, r1_1 = r1_0 + 1;
        _Pragma("clang loop unroll(full)") for (int t = 0; t < 2; ++t) {
            const int r0 = i01 + 8 * t + (int)fm;
            if (r0 < a.M) {
                if (r1_0 < a.N) dst[(ulong)r1_0 * (ulong)a.out_row + (ulong)r0] = acc[rt][t].thread_elements()[0];
                if (r1_1 < a.N) dst[(ulong)r1_1 * (ulong)a.out_row + (ulong)r0] = acc[rt][t].thread_elements()[1];
            }
        }
    }
}


// ---- llms 12-08 HY4_DRAFT_PIPE (apply_draftpipe.py): a draft step's pick on the GPU -- the lowest index of the maximum (hy4s_argmax's rule), mapped
// through the shortlist's ids when there is one, written as the next step's token (ids[0]) and into pick[slot] for the CPU's check
struct hy4_argmax_args { uint n; uint use_map; uint slot; uint pad; };
kernel void kernel_hy4_argmax_map(constant hy4_argmax_args & a [[buffer(0)]], device const float * v [[buffer(1)]], device const int * map [[buffer(2)]],
                                  device int * ids [[buffer(3)]], device int * pick [[buffer(4)]],
                                  uint tid [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float sv[1024];
    threadgroup uint si[1024];
    float bv = 0.0f;
    uint bi = 0xFFFFFFFFu;
    for (uint i = tid; i < a.n; i += nt) {
        const float x = v[i];
        if (bi == 0xFFFFFFFFu || x > bv) { bv = x; bi = i; }
    }
    sv[tid] = bv; si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nt / 2; s > 0; s >>= 1) {
        if (tid < s) {
            const float ov = sv[tid + s];
            const uint oi = si[tid + s];
            if (oi != 0xFFFFFFFFu && (si[tid] == 0xFFFFFFFFu || ov > sv[tid] || (ov == sv[tid] && oi < si[tid]))) { sv[tid] = ov; si[tid] = oi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        const uint b = si[0];
        ids[0] = a.use_map ? map[b] : (int)b;
        pick[a.slot] = (int)b;
    }
}

// ---- llms 12-08 HY4_SPHR16 (apply_sphr16.py): the serving default's kernel_neon_fa_sphr_h16_dk576_dv512 (Neon) on ds4's F16 rows and causal lists
struct hy4_sphr16_args { uint q_row_stride; uint out_row_stride; uint rows_stride; float scale; };
kernel void kernel_hy4_sphr16(
        constant hy4_sphr16_args & a [[buffer(0)]],
        device const float * q      [[buffer(1)]],
        device const half  * kc     [[buffer(2)]],
        device const int   * rows   [[buffer(3)]],
        device const int   * rows_n [[buffer(4)]],
        device const float * sinks  [[buffer(5)]],
        device       float * dst    [[buffer(6)]],
        threadgroup  char  * shmem  [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int t   = tgpig[0];
    const int ih0 = tgpig[1] * 16;
    const ushort grp = sgitg >> 2;
    const ushort sg  = sgitg & 3;
    threadgroup half  * sk     = (threadgroup half  *)(shmem + 0);
    threadgroup float * ss     = (threadgroup float *)(shmem + 18432);
    threadgroup half  * sp     = (threadgroup half  *)(shmem + 22528);
    threadgroup float * sd     = (threadgroup float *)(shmem + 23040);
    threadgroup float * sm     = (threadgroup float *)(shmem + 23552);
    threadgroup float * sl     = (threadgroup float *)(shmem + 23616);
    threadgroup uint  * salpha = (threadgroup uint  *)(shmem + 23680);
    device const float * qr = q + (ulong)t * a.q_row_stride;
    for (int u = tiitg; u < 16 * (576 / 4); u += 256) {
        const int h  = u / (576 / 4);
        const int c4 = u % (576 / 4);
        ((threadgroup half4 *) sk)[h * (576 / 4) + c4] = (half4) ((device const float4 *)(qr + (ulong)(ih0 + h) * 576))[c4];
    }
    if (tiitg < 128) sd[tiitg] = 0.0f;
    if (tiitg < 16) { sm[tiitg] = -INFINITY; sl[tiitg] = 0.0f; salpha[tiitg] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 mq[144 / 8];
    FOR_UNROLL (short j = 0; j < 144 / 8; ++j) simdgroup_load(mq[j], sk + (int) grp * 8 * 576 + (int) sg * 144 + 8 * j, 576);
    simdgroup_float8x8 mo[128 / 8];
    FOR_UNROLL (short i = 0; i < 128 / 8; ++i) mo[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    device const int * pidx = rows + (ulong)t * a.rows_stride;
    const int cnt = rows_n[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ic = 0; ic < cnt; ic += 16) {
        for (int u = tiitg; u < 16 * (576 / 8); u += 256) {
            const int r   = u / (576 / 8);
            const int c8  = u % (576 / 8);
            const int i11 = (ic + r < cnt) ? pidx[ic + r] : -1;
            ((threadgroup uint4 *) sk)[r * (576 / 8) + c8] = (i11 >= 0) ? ((device const uint4 *)(kc + (ulong) i11 * 576))[c8] : uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        FOR_UNROLL (short j = 0; j < 144 / 8; ++j) {
            simdgroup_half8x8 mk0, mk1;
            simdgroup_load(mk0, sk + 0 * 8 * 576 + (int) sg * 144 + 8 * j, 576, 0, true);
            simdgroup_load(mk1, sk + 1 * 8 * 576 + (int) sg * 144 + 8 * j, 576, 0, true);
            simdgroup_multiply_accumulate(ms0, mq[j], mk0, ms0);
            simdgroup_multiply_accumulate(ms1, mq[j], mk1, ms1);
        }
        simdgroup_store(ms0, ss + (int)(grp * 4 + sg) * 128 + 0, 16);
        simdgroup_store(ms1, ss + (int)(grp * 4 + sg) * 128 + 8, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const int r  = tiitg >> 4;
            const int c  = tiitg & 15;
            const int g  = r >> 3;
            const int rl = r & 7;
            float s = -INFINITY;
            if (ic + c < cnt) {
                const int b = (g * 4) * 128 + rl * 16 + c;
                s = (ss[b + 0 * 128] + ss[b + 1 * 128] + ss[b + 2 * 128] + ss[b + 3 * 128]) * a.scale;
            }
            float mx = s;
            mx = max(mx, simd_shuffle_xor(mx, 8));
            mx = max(mx, simd_shuffle_xor(mx, 4));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            mx = max(mx, simd_shuffle_xor(mx, 1));
            const float m_old = sm[r];
            const float m_new = max(m_old, mx);
            const float p = (m_new == -INFINITY || s == -INFINITY) ? 0.0f : exp(s - m_new);
            float ps = p;
            ps += simd_shuffle_xor(ps, 8);
            ps += simd_shuffle_xor(ps, 4);
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);
            sp[r * 16 + c] = (half) p;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (c == 0) {
                const float alpha = (m_new == -INFINITY) ? 1.0f : exp(m_old - m_new);
                sm[r] = m_new;
                sl[r] = sl[r] * alpha + ps;
                sd[g * 64 + rl * 8 + rl] = alpha;
                salpha[r] = (alpha != 1.0f) ? 1u : 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const int rb = (int) grp * 8;
            const uint need_scale = salpha[rb + 0] | salpha[rb + 1] | salpha[rb + 2] | salpha[rb + 3] | salpha[rb + 4] | salpha[rb + 5] | salpha[rb + 6] | salpha[rb + 7];
            if (need_scale != 0u) {
                const ushort lane_fm = ((tiisg >> 2) & 4) + ((tiisg >> 1) & 3);
                const float alpha_l = sd[(int) grp * 64 + (int) lane_fm * 8 + (int) lane_fm];
                FOR_UNROLL (short i = 0; i < 128 / 8; ++i) { mo[i].thread_elements()[0] *= alpha_l; mo[i].thread_elements()[1] *= alpha_l; }
            }
            simdgroup_half8x8 mp0, mp1;
            simdgroup_load(mp0, sp + (int) grp * 128 + 0, 16);
            simdgroup_load(mp1, sp + (int) grp * 128 + 8, 16);
            FOR_UNROLL (short i = 0; i < 128 / 8; ++i) {
                simdgroup_half8x8 mv0, mv1;
                simdgroup_load(mv0, sk + 0 * 8 * 576 + (int) sg * 128 + 8 * i, 576);
                simdgroup_load(mv1, sk + 1 * 8 * 576 + (int) sg * 128 + 8 * i, 576);
                simdgroup_multiply_accumulate(mo[i], mp0, mv0, mo[i]);
                simdgroup_multiply_accumulate(mo[i], mp1, mv1, mo[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tiitg < 16) {
        const int g  = tiitg >> 3;
        const int rl = tiitg & 7;
        const float s     = sinks[ih0 + tiitg];
        const float m_old = sm[tiitg];
        const float m_new = max(m_old, s);
        const float alpha = exp(m_old - m_new);
        sl[tiitg] = sl[tiitg] * alpha + exp(s - m_new);
        sm[tiitg] = m_new;
        sd[g * 64 + rl * 8 + rl] = alpha;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const ushort lane_fm = ((tiisg >> 2) & 4) + ((tiisg >> 1) & 3);
        const float alpha_l = sd[(int) grp * 64 + (int) lane_fm * 8 + (int) lane_fm];
        FOR_UNROLL (short i = 0; i < 128 / 8; ++i) { mo[i].thread_elements()[0] *= alpha_l; mo[i].thread_elements()[1] *= alpha_l; }
    }
    threadgroup float * so = (threadgroup float *) shmem;
    for (ushort g = 0; g < 2; ++g) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (grp == g) {
            FOR_UNROLL (short i = 0; i < 128 / 8; ++i) simdgroup_store(mo[i], so + (int) sg * 128 + 8 * i, 512);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int u = tiitg; u < 8 * (512 / 4); u += 256) {
            const int h  = u / (512 / 4);
            const int c4 = u % (512 / 4);
            const float l   = sl[(int) g * 8 + h];
            const float inv = (l == 0.0f) ? 0.0f : (1.0f / l);
            ((device float4 *)(dst + (ulong)t * a.out_row_stride + (ulong)(ih0 + (int) g * 8 + h) * 512))[c4] = ((threadgroup float4 *) so)[h * (512 / 4) + c4] * inv;
        }
    }
}

// ---- llms 12-08 HY4_GRPEXP_FEW (apply_grpfew.py): the serving default's few-row prefill expert path (the shim's k_hy4m_filter_tiles_v60,
// k_my_fewgus_p8, k_my_fewdn_p8, verbatim with ds4's names)
struct hy4g_filter_args { uint layer_idx, has_hot, few_max, k_ok; };
kernel void kernel_hy4g_filter(
        constant hy4g_filter_args & a       [[buffer(0)]],
        device const int16_t    * slot_map[[buffer(1)]],
        device const uint       * tm_in   [[buffer(2)]],
        device       uint       * tm_big  [[buffer(3)]],
        device       uint       * tm_few  [[buffer(4)]],
        device       uint       * tm_hot  [[buffer(5)]],
        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint n_big, n_few, n_hot;
    if (tid == 0) {
        atomic_store_explicit(&n_big, 0u, memory_order_relaxed);
        atomic_store_explicit(&n_few, 0u, memory_order_relaxed);
        atomic_store_explicit(&n_hot, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ng = min(tm_in[0], 5450u);
    for (uint g = tid; g < ng; g += 256u) {
        const uint eid   = tm_in[1u + 3u * g + 0u];
        const uint s_off = tm_in[1u + 3u * g + 1u];
        const uint m_cnt = tm_in[1u + 3u * g + 2u];
        const bool is_hot = (a.has_hot != 0u && eid < 512u && slot_map[a.layer_idx * 512u + eid] >= 0);
        if (is_hot) {
            const uint p = atomic_fetch_add_explicit(&n_hot, 1u, memory_order_relaxed);
            tm_hot[1u + 3u * p + 0u] = eid; tm_hot[1u + 3u * p + 1u] = s_off; tm_hot[1u + 3u * p + 2u] = m_cnt;
        } else if (a.few_max > 0u && a.k_ok != 0u && eid < 512u && m_cnt >= 1u && m_cnt <= a.few_max && (g == 0u || tm_in[1u + 3u * (g - 1u)] != eid)) {
            const uint p = atomic_fetch_add_explicit(&n_few, 1u, memory_order_relaxed);
            tm_few[1u + 3u * p + 0u] = eid; tm_few[1u + 3u * p + 1u] = s_off; tm_few[1u + 3u * p + 2u] = m_cnt;
        } else {
            const uint p = atomic_fetch_add_explicit(&n_big, 1u, memory_order_relaxed);
            tm_big[1u + 3u * p + 0u] = eid; tm_big[1u + 3u * p + 1u] = s_off; tm_big[1u + 3u * p + 2u] = m_cnt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        tm_big[0] = atomic_load_explicit(&n_big, memory_order_relaxed);
        tm_few[0] = atomic_load_explicit(&n_few, memory_order_relaxed);
        tm_hot[0] = atomic_load_explicit(&n_hot, memory_order_relaxed);
    }
}

kernel void kernel_hy4g_fewgus(
        constant hy4g_gus_args & a         [[buffer(0)]],
        device const uint2     * P_gate    [[buffer(1)]],
        device const half      * S_gate    [[buffer(2)]],
        device const uint2     * P_up      [[buffer(3)]],
        device const half      * S_up      [[buffer(4)]],
        constant float     * alpha     [[buffer(5)]],
        device const float     * src1      [[buffer(6)]],
        device       float     * dst       [[buffer(7)]],
        device const uint      * tm_few    [[buffer(8)]],
        device const uint      * slot_lst  [[buffer(9)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint ti = tgpig.y;
    if (ti >= tm_few[0]) return;

    const uint eid   = tm_few[1u + 3u * ti + 0u];
    const uint s_off = tm_few[1u + 3u * ti + 1u];
    const uint m_cnt = tm_few[1u + 3u * ti + 2u];
    const uint row0  = tgpig.x * 32u;
    if (row0 >= a.M) return;

    const uint tid = (uint)sgitg * 32u + (uint)tiisg; // 0..255
    threadgroup half X_sh[4 * 1536]; // 12,288 B
    threadgroup half2 tpe[128];   // llms pair table: (te[k & 63], te[k >> 1])
    threadgroup half2 tpo[128];
    threadgroup uint sl_tok[8];
    threadgroup uint sl_idx[8];

    if (tid < 128u) {
        const uint k0w = tid & 63u, k1w = tid >> 1;
        float se0 = 0.0f, so0 = 0.0f, se1 = 0.0f, so1 = 0.0f;
        for (uint j = 0u; j < 6u; ++j) {
            se0 += alpha[2u * j + 0u] * (((k0w >> j) & 1u) ? 1.0f : -1.0f);
            so0 += alpha[2u * j + 1u] * (((k0w >> j) & 1u) ? 1.0f : -1.0f);
            se1 += alpha[2u * j + 0u] * (((k1w >> j) & 1u) ? 1.0f : -1.0f);
            so1 += alpha[2u * j + 1u] * (((k1w >> j) & 1u) ? 1.0f : -1.0f);
        }
        tpe[tid] = half2(half(se0), half(se1));
        tpo[tid] = half2(half(so0), half(so1));
    }

    const uint nw = a.K >> 5;
    const uint nb = a.K >> 8;
    const ulong p_exp_off  = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2) : ((ulong)eid * a.M * nw);
    const ulong sc_exp_off = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2 * 4ul) : ((ulong)eid * a.M * nb);
    device const uint2 * Pg_e = P_gate + p_exp_off;
    device const half  * Sg_e = S_gate + sc_exp_off;
    device const uint2 * Pu_e = P_up   + p_exp_off;
    device const half  * Su_e = S_up   + sc_exp_off;
    device half * dst_f16 = (device half *)dst;

    const uint local_r = (uint)sgitg * 4u + (uint)(tiisg >> 3); // 0..31
    const uint g_row   = row0 + local_r;
    const uint w_lane  = (uint)(tiisg & 7u); // 0..7
    const ushort nxt_l = (ushort)((tiisg & 24u) | ((w_lane + 1u) & 7u));
    const bool row_ok  = (g_row < a.M);
    const half gain_h  = half(a.gain);

    if (m_cnt > 4u) {   // llms p8: tiles of 5-8 rows decode each weight ONCE for all rows (her r0 loop decodes it once a chunk of 4); X in two K stages of 768
        if (tid < m_cnt) {
            const uint s = slot_lst[s_off + tid];
            sl_tok[tid] = s / a.ne20;
            sl_idx[tid] = s % a.ne20;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float g[8], u[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) { g[r] = 0.0f; u[r] = 0.0f; }
        for (uint blk0 = 0u; blk0 < nb; blk0 += 3u) {
            const uint c_nb = min(3u, nb - blk0);
            const uint k_base = blk0 * 256u;
            const uint c_k4 = c_nb * 64u;
            for (uint r = 0u; r < m_cnt; ++r) {
                const ulong x_off = (ulong)sl_tok[r] * a.nb12_f32 + (ulong)(sl_idx[r] % a.ne11) * a.nb11_f32 + k_base;
                for (uint k4 = tid; k4 < c_k4; k4 += 256u) {
                    const uint k = k4 * 4u;
                    *(threadgroup half4 *)(X_sh + r * 768u + k) = half4(*(device const float4 *)(src1 + x_off + k));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint lb = 0u; lb < c_nb; ++lb) {
                const uint blk = blk0 + lb;
                const ulong rw = (ulong)g_row * nw + blk * 8u + w_lane;
                const ulong rs = (ulong)g_row * nb + blk;
                const uint2 cg = row_ok ? Pg_e[rw] : uint2(0u);
                const uint ngx = simd_shuffle(cg.x, nxt_l), ngy = simd_shuffle(cg.y, nxt_l);
                const ulong peg = (ulong)cg.x | ((ulong)(ngx & 0x1Fu) << 32);
                const ulong pog = (ulong)cg.y | ((ulong)(ngy & 0x1Fu) << 32);
                const float scg = row_ok ? (float)(Sg_e[rs] * gain_h) : 0.0f;

                const uint2 cu = row_ok ? Pu_e[rw] : uint2(0u);
                const uint nux = simd_shuffle(cu.x, nxt_l), nuy = simd_shuffle(cu.y, nxt_l);
                const ulong peu = (ulong)cu.x | ((ulong)(nux & 0x1Fu) << 32);
                const ulong pou = (ulong)cu.y | ((ulong)(nuy & 0x1Fu) << 32);
                const float scu = row_ok ? (float)(Su_e[rs] * gain_h) : 0.0f;

                const uint xb = lb * 256u + w_lane * 32u;
                float sg[8], su[8];
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) { sg[r] = 0.0f; su[r] = 0.0f; }
                #pragma unroll
                for (uint c = 0u; c < 32u; c += 2u) {
                    const half2 hp0 = tpe[(uint)((peg >> c) & 0x7Fu)] + tpo[(uint)((pog >> c) & 0x7Fu)];
                    const half2 hp1 = tpe[(uint)((peu >> c) & 0x7Fu)] + tpo[(uint)((pou >> c) & 0x7Fu)];
                    {
                        const float wg = (float)(hp0.x), wu = (float)(hp1.x);
                        #pragma unroll
                        for (uint r = 0u; r < 8u; ++r) { const float xv = (float)X_sh[r * 768u + xb + c]; sg[r] += wg * xv; su[r] += wu * xv; }
                    }
                    {
                        const float wg = (float)(hp0.y), wu = (float)(hp1.y);
                        #pragma unroll
                        for (uint r = 0u; r < 8u; ++r) { const float xv = (float)X_sh[r * 768u + xb + c + 1u]; sg[r] += wg * xv; su[r] += wu * xv; }
                    }
                }
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) { g[r] += scg * sg[r]; u[r] += scu * su[r]; }
            }
            if (blk0 + 3u < nb) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            g[r] += simd_shuffle_xor(g[r], 1); g[r] += simd_shuffle_xor(g[r], 2); g[r] += simd_shuffle_xor(g[r], 4);
            u[r] += simd_shuffle_xor(u[r], 1); u[r] += simd_shuffle_xor(u[r], 2); u[r] += simd_shuffle_xor(u[r], 4);
        }
        if (w_lane == 0u && row_ok) {
            const thread float * gv = g; const thread float * uv = u;
            for (uint r = 0u; r < m_cnt; ++r) {
                const float gc = a.has_limit ? min(gv[r], a.limit) : gv[r];
                const float uc = a.has_limit ? clamp(uv[r], -a.limit, a.limit) : uv[r];
                const float y  = (gc / (1.0f + exp(-gc))) * uc;
                const ulong o  = (ulong)sl_tok[r] * a.nb2_elem + (ulong)sl_idx[r] * a.nb1_elem + g_row;
                if (a.dst_is_f16 != 0u) dst_f16[o] = half(y);
                else                    dst[o]     = y;
            }
        }
        return;
    }

    for (uint r0 = 0u; r0 < m_cnt; r0 += 4u) {
        const uint cur_m = min(4u, m_cnt - r0);
        if (tid < cur_m) {
            const uint s = slot_lst[s_off + r0 + tid];
            sl_tok[tid] = s / a.ne20;
            sl_idx[tid] = s % a.ne20;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        for (uint blk0 = 0u; blk0 < nb; blk0 += 6u) {
            const uint c_nb = min(6u, nb - blk0);
            const uint k_base = blk0 * 256u;
            const uint c_k4 = c_nb * 64u;
            for (uint r = 0u; r < cur_m; ++r) {
                const ulong x_off = (ulong)sl_tok[r] * a.nb12_f32 + (ulong)(sl_idx[r] % a.ne11) * a.nb11_f32 + k_base;
                for (uint k4 = tid; k4 < c_k4; k4 += 256u) {
                    const uint k = k4 * 4u;
                    *(threadgroup half4 *)(X_sh + r * 1536u + k) = half4(*(device const float4 *)(src1 + x_off + k));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint lb = 0u; lb < c_nb; ++lb) {
                const uint blk = blk0 + lb;
                const ulong rw = (ulong)g_row * nw + blk * 8u + w_lane;
                const ulong rs = (ulong)g_row * nb + blk;
                const uint2 cg = row_ok ? Pg_e[rw] : uint2(0u);
                const uint ngx = simd_shuffle(cg.x, nxt_l), ngy = simd_shuffle(cg.y, nxt_l);
                const ulong peg = (ulong)cg.x | ((ulong)(ngx & 0x1Fu) << 32);
                const ulong pog = (ulong)cg.y | ((ulong)(ngy & 0x1Fu) << 32);
                const float scg = row_ok ? (float)(Sg_e[rs] * gain_h) : 0.0f;

                const uint2 cu = row_ok ? Pu_e[rw] : uint2(0u);
                const uint nux = simd_shuffle(cu.x, nxt_l), nuy = simd_shuffle(cu.y, nxt_l);
                const ulong peu = (ulong)cu.x | ((ulong)(nux & 0x1Fu) << 32);
                const ulong pou = (ulong)cu.y | ((ulong)(nuy & 0x1Fu) << 32);
                const float scu = row_ok ? (float)(Su_e[rs] * gain_h) : 0.0f;

                const uint xb = lb * 256u + w_lane * 32u;
                float sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f;
                float su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f;
                if (cur_m == 1u) {
                    const threadgroup half * x0 = X_sh + xb;
                    #pragma unroll
                    for (uint c = 0u; c < 32u; c += 2u) {
                        const half2 hp0 = tpe[(uint)((peg >> c) & 0x7Fu)] + tpo[(uint)((pog >> c) & 0x7Fu)];
                        const half2 hp1 = tpe[(uint)((peu >> c) & 0x7Fu)] + tpo[(uint)((pou >> c) & 0x7Fu)];
                        {
                        const float xv = (float)x0[c];
                        sg0 += (float)(hp0.x) * xv;
                        su0 += (float)(hp1.x) * xv;
                    }
                        {
                        const float xv = (float)x0[c + 1u];
                        sg0 += (float)(hp0.y) * xv;
                        su0 += (float)(hp1.y) * xv;
                    }
                    }
                    g0 += scg * sg0; u0 += scu * su0;
                } else if (cur_m == 2u) {
                    const threadgroup half * x0 = X_sh + xb;
                    const threadgroup half * x1 = X_sh + 1536u + xb;
                    #pragma unroll
                    for (uint c = 0u; c < 32u; c += 2u) {
                        const half2 hp0 = tpe[(uint)((peg >> c) & 0x7Fu)] + tpo[(uint)((pog >> c) & 0x7Fu)];
                        const half2 hp1 = tpe[(uint)((peu >> c) & 0x7Fu)] + tpo[(uint)((pou >> c) & 0x7Fu)];
                        {
                        const float wg = (float)(hp0.x);
                        const float wu = (float)(hp1.x);
                        const float xv0 = (float)x0[c], xv1 = (float)x1[c];
                        sg0 += wg * xv0; sg1 += wg * xv1;
                        su0 += wu * xv0; su1 += wu * xv1;
                    }
                        {
                        const float wg = (float)(hp0.y);
                        const float wu = (float)(hp1.y);
                        const float xv0 = (float)x0[c + 1u], xv1 = (float)x1[c + 1u];
                        sg0 += wg * xv0; sg1 += wg * xv1;
                        su0 += wu * xv0; su1 += wu * xv1;
                    }
                    }
                    g0 += scg * sg0; g1 += scg * sg1; u0 += scu * su0; u1 += scu * su1;
                } else if (cur_m == 3u) {
                    const threadgroup half * x0 = X_sh + xb;
                    const threadgroup half * x1 = X_sh + 1536u + xb;
                    const threadgroup half * x2 = X_sh + 3072u + xb;
                    #pragma unroll
                    for (uint c = 0u; c < 32u; c += 2u) {
                        const half2 hp0 = tpe[(uint)((peg >> c) & 0x7Fu)] + tpo[(uint)((pog >> c) & 0x7Fu)];
                        const half2 hp1 = tpe[(uint)((peu >> c) & 0x7Fu)] + tpo[(uint)((pou >> c) & 0x7Fu)];
                        {
                        const float wg = (float)(hp0.x);
                        const float wu = (float)(hp1.x);
                        const float xv0 = (float)x0[c], xv1 = (float)x1[c], xv2 = (float)x2[c];
                        sg0 += wg * xv0; sg1 += wg * xv1; sg2 += wg * xv2;
                        su0 += wu * xv0; su1 += wu * xv1; su2 += wu * xv2;
                    }
                        {
                        const float wg = (float)(hp0.y);
                        const float wu = (float)(hp1.y);
                        const float xv0 = (float)x0[c + 1u], xv1 = (float)x1[c + 1u], xv2 = (float)x2[c + 1u];
                        sg0 += wg * xv0; sg1 += wg * xv1; sg2 += wg * xv2;
                        su0 += wu * xv0; su1 += wu * xv1; su2 += wu * xv2;
                    }
                    }
                    g0 += scg * sg0; g1 += scg * sg1; g2 += scg * sg2;
                    u0 += scu * su0; u1 += scu * su1; u2 += scu * su2;
                } else {
                    const threadgroup half * x0 = X_sh + xb;
                    const threadgroup half * x1 = X_sh + 1536u + xb;
                    const threadgroup half * x2 = X_sh + 3072u + xb;
                    const threadgroup half * x3 = X_sh + 4608u + xb;
                    #pragma unroll
                    for (uint c = 0u; c < 32u; c += 2u) {
                        const half2 hp0 = tpe[(uint)((peg >> c) & 0x7Fu)] + tpo[(uint)((pog >> c) & 0x7Fu)];
                        const half2 hp1 = tpe[(uint)((peu >> c) & 0x7Fu)] + tpo[(uint)((pou >> c) & 0x7Fu)];
                        {
                        const float wg = (float)(hp0.x);
                        const float wu = (float)(hp1.x);
                        const float xv0 = (float)x0[c], xv1 = (float)x1[c], xv2 = (float)x2[c], xv3 = (float)x3[c];
                        sg0 += wg * xv0; sg1 += wg * xv1; sg2 += wg * xv2; sg3 += wg * xv3;
                        su0 += wu * xv0; su1 += wu * xv1; su2 += wu * xv2; su3 += wu * xv3;
                    }
                        {
                        const float wg = (float)(hp0.y);
                        const float wu = (float)(hp1.y);
                        const float xv0 = (float)x0[c + 1u], xv1 = (float)x1[c + 1u], xv2 = (float)x2[c + 1u], xv3 = (float)x3[c + 1u];
                        sg0 += wg * xv0; sg1 += wg * xv1; sg2 += wg * xv2; sg3 += wg * xv3;
                        su0 += wu * xv0; su1 += wu * xv1; su2 += wu * xv2; su3 += wu * xv3;
                    }
                    }
                    g0 += scg * sg0; g1 += scg * sg1; g2 += scg * sg2; g3 += scg * sg3;
                    u0 += scu * su0; u1 += scu * su1; u2 += scu * su2; u3 += scu * su3;
                }
            }
            if (blk0 + 6u < nb) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        g0 += simd_shuffle_xor(g0, 1); g0 += simd_shuffle_xor(g0, 2); g0 += simd_shuffle_xor(g0, 4);
        u0 += simd_shuffle_xor(u0, 1); u0 += simd_shuffle_xor(u0, 2); u0 += simd_shuffle_xor(u0, 4);
        if (cur_m > 1u) {
            g1 += simd_shuffle_xor(g1, 1); g1 += simd_shuffle_xor(g1, 2); g1 += simd_shuffle_xor(g1, 4);
            u1 += simd_shuffle_xor(u1, 1); u1 += simd_shuffle_xor(u1, 2); u1 += simd_shuffle_xor(u1, 4);
        }
        if (cur_m > 2u) {
            g2 += simd_shuffle_xor(g2, 1); g2 += simd_shuffle_xor(g2, 2); g2 += simd_shuffle_xor(g2, 4);
            u2 += simd_shuffle_xor(u2, 1); u2 += simd_shuffle_xor(u2, 2); u2 += simd_shuffle_xor(u2, 4);
        }
        if (cur_m > 3u) {
            g3 += simd_shuffle_xor(g3, 1); g3 += simd_shuffle_xor(g3, 2); g3 += simd_shuffle_xor(g3, 4);
            u3 += simd_shuffle_xor(u3, 1); u3 += simd_shuffle_xor(u3, 2); u3 += simd_shuffle_xor(u3, 4);
        }
        if (w_lane == 0u && row_ok) {
            const float gv[4] = {g0, g1, g2, g3};
            const float uv[4] = {u0, u1, u2, u3};
            for (uint r = 0u; r < cur_m; ++r) {
                const float gc = a.has_limit ? min(gv[r], a.limit) : gv[r];
                const float uc = a.has_limit ? clamp(uv[r], -a.limit, a.limit) : uv[r];
                const float y  = (gc / (1.0f + exp(-gc))) * uc;
                const ulong o  = (ulong)sl_tok[r] * a.nb2_elem + (ulong)sl_idx[r] * a.nb1_elem + g_row;
                if (a.dst_is_f16 != 0u) dst_f16[o] = half(y);
                else                    dst[o]     = y;
            }
        }
        if (r0 + 4u < m_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kernel_hy4g_fewdn(
        constant hy4g_mm_args & a         [[buffer(0)]],
        device const uint2    * P_bits    [[buffer(1)]],
        device const half     * sc_buf    [[buffer(2)]],
        constant float    * alpha     [[buffer(3)]],
        device const float    * src1      [[buffer(4)]],
        device       float    * dst       [[buffer(5)]],
        device const uint     * tm_few    [[buffer(6)]],
        device const uint     * slot_lst  [[buffer(7)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint ti = tgpig.y;
    if (ti >= tm_few[0]) return;

    const uint eid   = tm_few[1u + 3u * ti + 0u];
    const uint s_off = tm_few[1u + 3u * ti + 1u];
    const uint m_cnt = tm_few[1u + 3u * ti + 2u];
    const uint row0  = tgpig.x * 32u;
    if (row0 >= a.M) return;

    const uint tid = (uint)sgitg * 32u + (uint)tiisg; // 0..255
    threadgroup half X_sh[4 * 1536]; // 12,288 B
    threadgroup half2 tpe[128];   // llms pair table: (te[k & 63], te[k >> 1])
    threadgroup half2 tpo[128];
    threadgroup uint sl_tok[8];
    threadgroup uint sl_idx[8];

    if (tid < 128u) {
        const uint k0w = tid & 63u, k1w = tid >> 1;
        float se0 = 0.0f, so0 = 0.0f, se1 = 0.0f, so1 = 0.0f;
        for (uint j = 0u; j < 6u; ++j) {
            se0 += alpha[2u * j + 0u] * (((k0w >> j) & 1u) ? 1.0f : -1.0f);
            so0 += alpha[2u * j + 1u] * (((k0w >> j) & 1u) ? 1.0f : -1.0f);
            se1 += alpha[2u * j + 0u] * (((k1w >> j) & 1u) ? 1.0f : -1.0f);
            so1 += alpha[2u * j + 1u] * (((k1w >> j) & 1u) ? 1.0f : -1.0f);
        }
        tpe[tid] = half2(half(se0), half(se1));
        tpo[tid] = half2(half(so0), half(so1));
    }

    const uint nw = a.K >> 5;
    const uint nb = a.K >> 8;
    const ulong p_exp_off  = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2) : ((ulong)eid * a.M * nw);
    const ulong sc_exp_off = (a.exp_stride_u2 > 0u) ? ((ulong)eid * a.exp_stride_u2 * 4ul) : ((ulong)eid * a.M * nb);
    device const uint2 * P_e  = P_bits + p_exp_off;
    device const half  * sc_e = sc_buf + sc_exp_off;

    const uint local_r = (uint)sgitg * 4u + (uint)(tiisg >> 3); // 0..31
    const uint g_row   = row0 + local_r;
    const uint w_lane  = (uint)(tiisg & 7u); // 0..7
    const ushort nxt_l = (ushort)((tiisg & 24u) | ((w_lane + 1u) & 7u));
    const bool row_ok  = (g_row < a.M);
    const half gain_h  = half(a.gain);
    const device half * src1_f16 = (const device half *)src1;

    if (m_cnt > 4u) {   // llms p8: tiles of 5-8 rows decode each weight ONCE for all rows; X in two K stages of 768
        if (tid < m_cnt) {
            const uint s = slot_lst[s_off + tid];
            sl_tok[tid] = s / a.ne20;
            sl_idx[tid] = s % a.ne20;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float acc[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) acc[r] = 0.0f;
        for (uint blk0 = 0u; blk0 < nb; blk0 += 3u) {
            const uint c_nb = min(3u, nb - blk0);
            const uint k_base = blk0 * 256u;
            const uint c_k4 = c_nb * 64u;
            for (uint r = 0u; r < m_cnt; ++r) {
                const ulong x_off = (ulong)sl_tok[r] * a.nb12_elem + (ulong)(sl_idx[r] % a.ne11) * a.nb11_elem + k_base;
                for (uint k4 = tid; k4 < c_k4; k4 += 256u) {
                    const uint k = k4 * 4u;
                    const half4 hv = (a.src1_is_f16 != 0u)
                        ? *(device const half4 *)(src1_f16 + x_off + k)
                        : half4(*(device const float4 *)(src1 + x_off + k));
                    *(threadgroup half4 *)(X_sh + r * 768u + k) = hv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint lb = 0u; lb < c_nb; ++lb) {
                const uint blk = blk0 + lb;
                const uint2 cur = row_ok ? P_e[(ulong)g_row * nw + blk * 8u + w_lane] : uint2(0u);
                const uint nx = simd_shuffle(cur.x, nxt_l);
                const uint ny = simd_shuffle(cur.y, nxt_l);
                const ulong pe64 = (ulong)cur.x | ((ulong)(nx & 0x1Fu) << 32);
                const ulong po64 = (ulong)cur.y | ((ulong)(ny & 0x1Fu) << 32);
                const float sc = row_ok ? (float)(sc_e[(ulong)g_row * nb + blk] * gain_h) : 0.0f;
                const uint xb = lb * 256u + w_lane * 32u;
                float sv[8];
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) sv[r] = 0.0f;
                #pragma unroll
                for (uint c = 0u; c < 32u; c += 2u) {
                    const half2 hp0 = tpe[(uint)((pe64 >> c) & 0x7Fu)] + tpo[(uint)((po64 >> c) & 0x7Fu)];
                    {
                        const float wv = (float)(hp0.x);
                        #pragma unroll
                        for (uint r = 0u; r < 8u; ++r) sv[r] += wv * (float)X_sh[r * 768u + xb + c];
                    }
                    {
                        const float wv = (float)(hp0.y);
                        #pragma unroll
                        for (uint r = 0u; r < 8u; ++r) sv[r] += wv * (float)X_sh[r * 768u + xb + c + 1u];
                    }
                }
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) acc[r] += sc * sv[r];
            }
            if (blk0 + 3u < nb) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) { acc[r] += simd_shuffle_xor(acc[r], 1); acc[r] += simd_shuffle_xor(acc[r], 2); acc[r] += simd_shuffle_xor(acc[r], 4); }
        if (w_lane == 0u && row_ok) {
            for (uint r = 0u; r < m_cnt; ++r) dst[(ulong)sl_tok[r] * a.nb2_f32 + (ulong)sl_idx[r] * a.nb1_f32 + g_row] = acc[r];
        }
        return;
    }

    for (uint r0 = 0u; r0 < m_cnt; r0 += 4u) {
        const uint cur_m = min(4u, m_cnt - r0);
        if (tid < cur_m) {
            const uint s = slot_lst[s_off + r0 + tid];
            sl_tok[tid] = s / a.ne20;
            sl_idx[tid] = s % a.ne20;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint blk0 = 0u; blk0 < nb; blk0 += 6u) {
            const uint c_nb = min(6u, nb - blk0);
            const uint k_base = blk0 * 256u;
            const uint c_k4 = c_nb * 64u; // 384 for 6 blocks
            for (uint r = 0u; r < cur_m; ++r) {
                const ulong x_off = (ulong)sl_tok[r] * a.nb12_elem + (ulong)(sl_idx[r] % a.ne11) * a.nb11_elem + k_base;
                for (uint k4 = tid; k4 < c_k4; k4 += 256u) {
                    const uint k = k4 * 4u;
                    const half4 hv = (a.src1_is_f16 != 0u)
                        ? *(device const half4 *)(src1_f16 + x_off + k)
                        : half4(*(device const float4 *)(src1 + x_off + k));
                    *(threadgroup half4 *)(X_sh + r * 1536u + k) = hv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint lb = 0u; lb < c_nb; ++lb) {
                const uint blk = blk0 + lb;
                const uint2 cur = row_ok ? P_e[(ulong)g_row * nw + blk * 8u + w_lane] : uint2(0u);
                const uint nx = simd_shuffle(cur.x, nxt_l);
                const uint ny = simd_shuffle(cur.y, nxt_l);
                const ulong pe64 = (ulong)cur.x | ((ulong)(nx & 0x1Fu) << 32);
                const ulong po64 = (ulong)cur.y | ((ulong)(ny & 0x1Fu) << 32);
                const float sc = row_ok ? (float)(sc_e[(ulong)g_row * nb + blk] * gain_h) : 0.0f;
                const uint xb = lb * 256u + w_lane * 32u;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                if (cur_m == 1u) {
                    const threadgroup half * x0 = X_sh + xb;
                    #pragma unroll
                    for (uint c = 0u; c < 32u; c += 2u) {
                        const half2 hp0 = tpe[(uint)((pe64 >> c) & 0x7Fu)] + tpo[(uint)((po64 >> c) & 0x7Fu)];
                        {
                        const float wv = (float)(hp0.x);
                        s0 += wv * (float)x0[c];
                    }
                        {
                        const float wv = (float)(hp0.y);
                        s0 += wv * (float)x0[c + 1u];
                    }
                    }
                    a0 += sc * s0;
                } else if (cur_m == 2u) {
                    const threadgroup half * x0 = X_sh + xb;
                    const threadgroup half * x1 = X_sh + 1536u + xb;
                    #pragma unroll
                    for (uint c = 0u; c < 32u; c += 2u) {
                        const half2 hp0 = tpe[(uint)((pe64 >> c) & 0x7Fu)] + tpo[(uint)((po64 >> c) & 0x7Fu)];
                        {
                        const float wv = (float)(hp0.x);
                        s0 += wv * (float)x0[c]; s1 += wv * (float)x1[c];
                    }
                        {
                        const float wv = (float)(hp0.y);
                        s0 += wv * (float)x0[c + 1u]; s1 += wv * (float)x1[c + 1u];
                    }
                    }
                    a0 += sc * s0; a1 += sc * s1;
                } else if (cur_m == 3u) {
                    const threadgroup half * x0 = X_sh + xb;
                    const threadgroup half * x1 = X_sh + 1536u + xb;
                    const threadgroup half * x2 = X_sh + 3072u + xb;
                    #pragma unroll
                    for (uint c = 0u; c < 32u; c += 2u) {
                        const half2 hp0 = tpe[(uint)((pe64 >> c) & 0x7Fu)] + tpo[(uint)((po64 >> c) & 0x7Fu)];
                        {
                        const float wv = (float)(hp0.x);
                        s0 += wv * (float)x0[c]; s1 += wv * (float)x1[c]; s2 += wv * (float)x2[c];
                    }
                        {
                        const float wv = (float)(hp0.y);
                        s0 += wv * (float)x0[c + 1u]; s1 += wv * (float)x1[c + 1u]; s2 += wv * (float)x2[c + 1u];
                    }
                    }
                    a0 += sc * s0; a1 += sc * s1; a2 += sc * s2;
                } else {
                    const threadgroup half * x0 = X_sh + xb;
                    const threadgroup half * x1 = X_sh + 1536u + xb;
                    const threadgroup half * x2 = X_sh + 3072u + xb;
                    const threadgroup half * x3 = X_sh + 4608u + xb;
                    #pragma unroll
                    for (uint c = 0u; c < 32u; c += 2u) {
                        const half2 hp0 = tpe[(uint)((pe64 >> c) & 0x7Fu)] + tpo[(uint)((po64 >> c) & 0x7Fu)];
                        {
                        const float wv = (float)(hp0.x);
                        s0 += wv * (float)x0[c]; s1 += wv * (float)x1[c]; s2 += wv * (float)x2[c]; s3 += wv * (float)x3[c];
                    }
                        {
                        const float wv = (float)(hp0.y);
                        s0 += wv * (float)x0[c + 1u]; s1 += wv * (float)x1[c + 1u]; s2 += wv * (float)x2[c + 1u]; s3 += wv * (float)x3[c + 1u];
                    }
                    }
                    a0 += sc * s0; a1 += sc * s1; a2 += sc * s2; a3 += sc * s3;
                }
            }
            if (blk0 + 6u < nb) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2); a0 += simd_shuffle_xor(a0, 4);
        if (cur_m > 1u) { a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2); a1 += simd_shuffle_xor(a1, 4); }
        if (cur_m > 2u) { a2 += simd_shuffle_xor(a2, 1); a2 += simd_shuffle_xor(a2, 2); a2 += simd_shuffle_xor(a2, 4); }
        if (cur_m > 3u) { a3 += simd_shuffle_xor(a3, 1); a3 += simd_shuffle_xor(a3, 2); a3 += simd_shuffle_xor(a3, 4); }
        if (w_lane == 0u && row_ok) {
            dst[(ulong)sl_tok[0] * a.nb2_f32 + (ulong)sl_idx[0] * a.nb1_f32 + g_row] = a0;
            if (cur_m > 1u) dst[(ulong)sl_tok[1] * a.nb2_f32 + (ulong)sl_idx[1] * a.nb1_f32 + g_row] = a1;
            if (cur_m > 2u) dst[(ulong)sl_tok[2] * a.nb2_f32 + (ulong)sl_idx[2] * a.nb1_f32 + g_row] = a2;
            if (cur_m > 3u) dst[(ulong)sl_tok[3] * a.nb2_f32 + (ulong)sl_idx[3] * a.nb1_f32 + g_row] = a3;
        }
        if (r0 + 4u < m_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- llms 12-08 HY4_FA2P (work/20261207_ds4hy4/apply_fa2p.py): the serving library's two-pass heads-as-rows indexed attention (engine/hy4v/v922h/src_embedded/
// part_00.metal 519-542 and 5381-5655: kernel_neon_fa_idx_2p_{qk,softmax,pv}, Neon's), adapted to ds4's row lists: a row's list is idx + row x idx_stride with
// rows_n[row] entries (no -1 padding, no mask: the list is the row's visible cells), K and V the layer's F16 key rows (V the first 512 of a key row).
typedef struct {
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;
    uint64_t nb11;
    uint64_t nb31;
    uint64_t nb33;
    int32_t  ne30;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    int32_t  k_stride;
    int32_t  idx_stride;
    int32_t  t_base;
    int32_t  t_len;
    int32_t  ne1;
    int32_t  ne2;
    float    scale;
    int32_t  has_sinks;
} hy4_fa2p_args;
// =========================================================================

// ---- 1A. Indexed Sparse (H=32, 32h x 64k, 4 SGs = 128 threads, ZERO spill!) ----

// ---- llms 12-08 HY4_FA2P_GATHER (apply_fa2pg.py): a pass row's listed cells' F32 keys as F16 rows in a compact scratch, row t's j-th cell at t * S + j
kernel void kernel_hy4_fa2pg_gather(
        constant uint4  & a,          // x = S (the compact stride), y = the lists' stride, z = kd (576), w = n
        device const float * kc,
        device const int   * rows_n,
        device const int   * idx,
        device       half  * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const uint t = tgpig.y, j = tgpig.x;
    if (t >= a.w || j >= (uint) rows_n[t]) return;
    const int cell = idx[(ulong) t * a.y + j];
    device const float4 * src = (device const float4 *) (kc + (ulong) cell * a.z);
    device half4 * d = (device half4 *) (dst + ((ulong) t * a.x + j) * a.z);
    for (uint u = tiitg; u < a.z / 4u; u += 64u) d[u] = half4(src[u]);
}

kernel void kernel_hy4_fa2p_qk(
        constant hy4_fa2p_args & args,
        device const char * q,
        device const char * k,
        device const int  * rows_n,
        device const int  * idx,
        device       half * s_slc,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int k_blk = (int) tgpig.x * 64;
    const int t_loc = (int) tgpig.y;
    const int iq3   = (int) tgpig.z;
    const int iq1   = args.t_base + t_loc;

    device const int  * pidx = idx + (int64_t) iq1 * args.idx_stride;
    const int cnt = min(rows_n[iq1], args.k_stride);
    if (k_blk >= cnt) {
        return;
    }

    constexpr int DK = 576;
    constexpr int BK = 32;
    constexpr int SA_STRIDE = 40;
    constexpr int SB_STRIDE = 40;
    threadgroup half * sa = (threadgroup half *) shmem;           // 32 x 40 = 2560 B
    threadgroup half * sb = sa + 32 * SA_STRIDE;                  // 64 x 40 = 5120 B

    // 4 SGs arranged as 1 (along 32 heads -> 4x8=32) x 4 (along 64 keys -> 2x8=16 per SG)
    const int sg_c = (int) sgitg * 16; // 0, 16, 32, 48

    simdgroup_float8x8 acc[4][2];
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    device const char * q_tok = q + (int64_t) iq1 * args.nb01 + (int64_t) iq3 * args.nb03;

    for (int dk0 = 0; dk0 < DK; dk0 += BK) {
        // Load Q[32h, 32] (float4 -> half4): 32 * 8 = 256 float4s across 128 threads (2/thread)
        for (int u = tiitg; u < 32 * 8; u += 128) {
            const int h  = u >> 3;
            const int c4 = u & 7;
            device const float4 * pq = (device const float4 *) (q_tok + (int64_t) h * args.nb02) + (dk0 >> 2);
            ((threadgroup half4 *) (sa + h * SA_STRIDE))[c4] = (half4) pq[c4];
        }
        // Load K[64k, 32] (uint4 = 8 halfs): 64 * 4 = 256 uint4s across 128 threads (2/thread)
        for (int u = tiitg; u < 64 * 4; u += 128) {
            const int r  = u >> 2;
            const int c8 = u & 3;
            const int i11 = (k_blk + r < cnt) ? pidx[k_blk + r] : -1;
            ((threadgroup uint4 *) (sb + r * SB_STRIDE))[c8] = (i11 >= 0)
                ? ((device const uint4 *) (k + (int64_t) i11 * args.nb11))[ (dk0 >> 3) + c8 ]
                : uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 ma[4], mb[2];
            FOR_UNROLL (short i = 0; i < 4; ++i) simdgroup_load(ma[i], sa + (i * 8) * SA_STRIDE + kk, SA_STRIDE);
            simdgroup_load(mb[0], sb + (sg_c + 0) * SB_STRIDE + kk, SB_STRIDE, 0, true);
            simdgroup_load(mb[1], sb + (sg_c + 8) * SB_STRIDE + kk, SB_STRIDE, 0, true);
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                simdgroup_multiply_accumulate(acc[i][0], ma[i], mb[0], acc[i][0]);
                simdgroup_multiply_accumulate(acc[i][1], ma[i], mb[1], acc[i][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device       half * s_out = s_slc + (((int64_t) iq3 * args.t_len + t_loc) * 32) * args.k_stride + k_blk;
    threadgroup float * my_stg = (threadgroup float *) shmem + (int) sgitg * 64;

    FOR_UNROLL (short i = 0; i < 4; ++i) {
        FOR_UNROLL (short j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], my_stg, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const int r0 = i * 8;
            const int c0 = sg_c + j * 8;
            for (int u = tiisg; u < 64; u += 32) {
                const int r = u >> 3;
                const int c = u & 7;
                const float val = (k_blk + c0 + c < cnt) ? (my_stg[u] * args.scale) : -65000.0f;
                s_out[(int64_t) (r0 + r) * args.k_stride + (c0 + c)] = (half) max(val, -65000.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---- 1B. Indexed Softmax (+sinks) in-place in SLC (1 SG per (t_loc, h), streaming any k_stride) ----
kernel void kernel_hy4_fa2p_softmax(
        constant hy4_fa2p_args & args,
        device const char * sinks,
        device const int  * rows_n,
        device const int  * idx,
        device       half * s_slc,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int h     = (int) tgpig.x * 4 + sgitg; // 0..31
    const int t_loc = (int) tgpig.y;
    const int iq3   = (int) tgpig.z;
    const int iq1   = args.t_base + t_loc;

    device const int  * pidx = idx + (int64_t) iq1 * args.idx_stride;
    const int cnt = min(rows_n[iq1], args.k_stride);
    device      half * row  = s_slc + (((int64_t) iq3 * args.t_len + t_loc) * 32 + h) * args.k_stride;

    float mx = -INFINITY;
    int k_end = 0;
    for (int c0 = 0; c0 < cnt; c0 += 32) {
        k_end = c0 + 32;
        const int c = c0 + tiisg;
        const float x = (c < cnt) ? (float) row[c] : -INFINITY;
        mx = max(mx, x);
    }
    mx = simd_max(mx);
    const float sink_v = args.has_sinks ? ((device const float *) sinks)[h] : -INFINITY;
    if (args.has_sinks) {
        mx = max(mx, sink_v);
    }

    float sm = 0.0f;
    for (int c0 = 0; c0 < k_end; c0 += 32) {
        const int c = c0 + tiisg;
        const float e = (c < cnt) ? exp((float) row[c] - mx) : 0.0f;
        sm += e;
    }
    sm = simd_sum(sm);
    if (args.has_sinks) {
        sm += exp(sink_v - mx);
    }
    const float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;

    for (int c0 = 0; c0 < k_end; c0 += 32) {
        const int c = c0 + tiisg;
        row[c] = (c < cnt) ? (half) (exp((float) row[c] - mx) * inv) : (half) 0.0h;
    }
}

// ---- 1C. Indexed P @ V (H=32, 32h x 64dv, 4 SGs = 128 threads, ZERO spill!) ----
kernel void kernel_hy4_fa2p_pv(
        constant hy4_fa2p_args & args,
        device const half * p_slc,
        device const char * k,
        device const int  * rows_n,
        device const int  * idx,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int d_blk = (int) tgpig.x * 64; // 0..448 (8 TGs for DV=512)
    const int t_loc = (int) tgpig.y;
    const int iq3   = (int) tgpig.z;
    const int iq1   = args.t_base + t_loc;

    constexpr int DV = 512;
    constexpr int BK = 32;
    constexpr int SA_STRIDE = 40;
    constexpr int SB_STRIDE = 72;
    threadgroup half * sa = (threadgroup half *) shmem;           // 32 x 40 = 2560 B
    threadgroup half * sb = sa + 32 * SA_STRIDE;                  // 32 x 72 = 4608 B

    const int sg_c = (int) sgitg * 16;

    simdgroup_float8x8 acc[4][2];
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    device const int  * pidx = idx + (int64_t) iq1 * args.idx_stride;
    const int cnt = min(rows_n[iq1], args.k_stride);
    device const half * p_tok = p_slc + (((int64_t) iq3 * args.t_len + t_loc) * 32) * args.k_stride;

    for (int k0 = 0; k0 < cnt; k0 += BK) {
        // Load P[32h, 32] (uint4 = 8 halfs): 32 * 4 = 128 uint4s (1/thread!)
        {
            const int h  = tiitg >> 2;
            const int c8 = tiitg & 3;
            ((threadgroup uint4 *) (sa + h * SA_STRIDE))[c8] = ((device const uint4 *) (p_tok + (int64_t) h * args.k_stride + k0))[c8];
        }
        // Load V[32k, 64dv] (uint4 = 8 halfs): 32 * 8 = 256 uint4s (2/thread!)
        for (int u = tiitg; u < 32 * 8; u += 128) {
            const int r  = u >> 3;
            const int c8 = u & 7;
            const int i11 = (k0 + r < cnt) ? pidx[k0 + r] : -1;
            ((threadgroup uint4 *) (sb + r * SB_STRIDE))[c8] = (i11 >= 0)
                ? ((device const uint4 *) (k + (int64_t) i11 * args.nb11))[ (d_blk >> 3) + c8 ]
                : uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 ma[4], mb[2];
            FOR_UNROLL (short i = 0; i < 4; ++i) simdgroup_load(ma[i], sa + (i * 8) * SA_STRIDE + kk, SA_STRIDE);
            simdgroup_load(mb[0], sb + kk * SB_STRIDE + sg_c + 0, SB_STRIDE);
            simdgroup_load(mb[1], sb + kk * SB_STRIDE + sg_c + 8, SB_STRIDE);
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                simdgroup_multiply_accumulate(acc[i][0], ma[i], mb[0], acc[i][0]);
                simdgroup_multiply_accumulate(acc[i][1], ma[i], mb[1], acc[i][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * my_stg = (threadgroup float *) shmem + (int) sgitg * 64;
    device float * dst_f = (device float *) dst;
    const int64_t base_rid = (int64_t) iq3 * args.ne2 * args.ne1 + (int64_t) iq1 * args.ne1;

    FOR_UNROLL (short i = 0; i < 4; ++i) {
        FOR_UNROLL (short j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], my_stg, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const int r0 = i * 8;
            const int c0 = sg_c + j * 8;
            for (int u = tiisg; u < 64; u += 32) {
                const int r = u >> 3;
                const int c = u & 7;
                dst_f[(base_rid + (r0 + r)) * DV + d_blk + c0 + c] = my_stg[u];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}


// ---- llms 12-09 HY4_COPY_COMPUTE (apply_cpcompute.py): a tensor copy of 16-byte units as a compute dispatch, so a copy stays inside the batch's compute
// encoder instead of a blit pass between two compute passes (a verify had ~42 key-store blits, one a layer)
kernel void kernel_hy4_copy_u4(constant uint & n4 [[buffer(0)]], device const uint4 * src [[buffer(1)]], device uint4 * dst [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid < n4) dst[gid] = src[gid];
}

// ---- llms 12-10 HY4_GPU_ARGMAX (ds4_hy4.h; off unless set; PATHWAY EVENT_LOOP item 8): each verify row's argmax -- the FIRST index at the row's max, as
// hy4s_argmax -- and the max's bits, one threadgroup a row, so the greedy serve reads back 8 bytes a row instead of the row's 120,832 logits and scans none on the CPU
struct hy4_ga_args { uint V; };
kernel void kernel_hy4_row_argmax(constant hy4_ga_args & a [[buffer(0)]], device const float * L [[buffer(1)]], device uint * out [[buffer(2)]],
                                  threadgroup float * tv [[threadgroup(0)]],
                                  uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint ntg [[threads_per_threadgroup]],
                                  uint sl [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    device const float * l = L + (ulong)row * a.V;
    threadgroup uint ti[32];
    float bv = -INFINITY; uint bi = 0xffffffffu;
    for (uint i = tid; i < a.V; i += ntg) { const float v = l[i]; if (v > bv) { bv = v; bi = i; } }
    const float m = simd_max(bv); const uint c = simd_min(bv == m ? bi : 0xffffffffu);
    if (sl == 0) { tv[sg] = m; ti[sg] = c; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float v = sl < nsg ? tv[sl] : -INFINITY; const uint ix = sl < nsg ? ti[sl] : 0xffffffffu;
        const float m2 = simd_max(v); const uint c2 = simd_min(v == m2 ? ix : 0xffffffffu);
        if (sl == 0) { out[2 * row] = c2; out[2 * row + 1] = as_type<uint>(m2); }
    }
}
