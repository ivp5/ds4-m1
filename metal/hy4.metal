// hy4.metal -- Hy4-flash kernels ds4 has no equivalent for (branch hy4; ds4_hy4.h, ds4_metal_hy4.inc).
#include <metal_stdlib>
using namespace metal;

kernel void kernel_ds4_embed_hc(constant uint *shape [[buffer(0)]],
        device const half *table [[buffer(1)]],device const uint *ids [[buffer(2)]],
        device float *out [[buffer(3)]],uint2 p [[thread_position_in_grid]]) {
    uint width=shape[0], copies=shape[2];
    if (p.x>=width) return;
    uint id=ids[p.y];
    float x=id<shape[1] ? float(table[ulong(id)*width+p.x]) : 0.0f;
    device float *dst=out+ulong(p.y)*width*copies+p.x;
    for (uint i=0;i<copies;i++) dst[ulong(i)*width]=x;
}

kernel void kernel_hy4_unpack_reads(constant uint2 *move [[buffer(0)]],
        device const uint4 *pages [[buffer(1)]],device uint4 *bank [[buffer(2)]],
        uint2 p [[thread_position_in_grid]]) {
    const uint2 m=move[p.y];
    bank[m.y+p.x]=pages[m.x+p.x];
}

struct hy4_moves {
    uint pitch4;
    ushort bias,keep;
    ushort src[512],root[256];
};

kernel void kernel_hy4_settle(constant hy4_moves &a [[buffer(0)]],
        device uint4 *bank [[buffer(1)]], uint3 p [[thread_position_in_grid]]) {
    device uint4 *col=bank+p.z*a.pitch4+p.x;
    for (uint j=a.root[p.y];j<a.keep;) {
        uint from=a.src[j];
        col[((a.bias+j)&511u)*38016u]=col[((a.bias+from)&511u)*38016u];
        j=from;
    }
}

// a[i] *= sigmoid(g[i]): Hy4's elementwise attention gate.
kernel void kernel_hy4_sigmoid_mul(
        constant uint & n          [[buffer(0)]],
        device       float * a     [[buffer(1)]],
        device const float * g     [[buffer(2)]],
        uint i [[thread_position_in_grid]]) {
    if (i < n) a[i] = a[i] * (1.0f / (1.0f + exp(-g[i])));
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

struct hy4_lt12_gus_args {
    uint  rows;        // 1536 (the expert's mid width)
    uint  k;           // 1536 (the latent)
    uint  rows_tg;     // rows a threadgroup covers
    float lim;         // the SwiGLU clamp (0: none)
    ulong exp_bytes;   // 608,256
    ulong plane_bytes; // rows x k / 32 x 8
};

// The router drops a slot by publishing -1. It owns an output row
// even if its weight is zero. Clear it before addressing either plane.
inline bool hy4_lt12_absent(constant hy4_lt12_gus_args &a, device const int *ids,
                             device float *dst, uint2 tg, uint tid) {
    if (ids[tg.y]>=0) return false;
    if (tid<a.rows_tg) dst[(ulong)tg.y*a.rows+tg.x*a.rows_tg+tid]=0;
    return true;
}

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
    if (hy4_lt12_absent(a,ids,out,tg,tid)) return;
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

// [row][pre | post]. The output head has no post mix.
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
    device float * o = out + (ulong)r * (2u * hc);
    o[i] = 1.0f / (1.0f + exp(-(mx[i] * scale[0] + base[i]))) + a.eps;
    o[hc + i] = a.has_post ? 1.0f / (1.0f + exp(-(mx[hc + i] * scale[1] + base[hc + i]))) * a.magnitude + a.eps : 0.0f;
}

// cur[r][d] = sum_i pre[r][i] x[r][i][d]: grid (n, rows)
struct hy4_hc_rows_args {
    uint n_embd;
    uint n_hc;
};
kernel void kernel_hy4_hc_wsum_rows(
        constant hy4_hc_rows_args & a [[buffer(0)]],
        device const float * x     [[buffer(1)]],   // [rows][hc][n]
        device const float * split [[buffer(2)]],   // [rows][2 hc]
        device       float * cur   [[buffer(3)]],   // [rows][n]
        uint2 gid [[thread_position_in_grid]]) {
    const uint n = a.n_embd, hc = a.n_hc, d = gid.x, r = gid.y;
    if (d >= n) return;
    device const float * s = split + (ulong)r * (2u * hc);
    device const float * xr = x + (ulong)r * hc * n;
    float c = 0.0f;
    for (uint i = 0; i < hc; i++) c += s[i] * xr[(ulong)i * n + d];
    cur[(ulong)r * n + d] = c;
}

// x_new[r][i][d] = post[r][i] blk[r][d] + x[r][i][d]: grid (n, hc, rows)
kernel void kernel_hy4_hc_expand_rows(
        constant hy4_hc_rows_args & a [[buffer(0)]],
        device const float * blk   [[buffer(1)]],   // [rows][n]
        device const float * x     [[buffer(2)]],   // [rows][hc][n]
        device const float * split [[buffer(3)]],
        device       float * xo    [[buffer(4)]],   // [rows][hc][n]
        uint3 gid [[thread_position_in_grid]]) {
    const uint n = a.n_embd, hc = a.n_hc, d = gid.x, i = gid.y, r = gid.z;
    if (d >= n || i >= hc) return;
    device const float * s = split + (ulong)r * (2u * hc);
    device const float * xr = x + (ulong)r * hc * n;
    xo[((ulong)r * hc + i) * n + d] = s[hc + i] * blk[(ulong)r * n + d] + xr[(ulong)i * n + d];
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

// Slot k reads prefiltered input k / n_used.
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
    if (hy4_lt12_absent(a,ids,mid,tg,tid)) return;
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
    const uint rank=gid.y*a.y;
    const ulong base=ulong(rank)*a.x+gid.x;
    float v=0.0f;
    if (a.y==16) {
        FOR_UNROLL (uint k=0;k<16;k++) v+=w[rank+k]*out[base+ulong(k)*a.x];
    } else {
        for (uint k=0;k<a.y;k++) v+=w[rank+k]*out[base+ulong(k)*a.x];
    }
    acc[ulong(gid.y)*a.x+gid.x]=v;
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
    const uint kslot = tg.y, row_in = kslot / n_used;
    if (hy4_lt12_absent(a,ids,mid,tg,tid)) return;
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
    if (hy4_lt12_absent(a,ids,out,tg,tid)) return;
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

// Flash decode for Hy4's absorbed MLA with a per-head sink, 512 latent and 64 rotary columns.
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
        uint tid [[thread_index_in_threadgroup]]) {
    const uint h=tg.x, t=tg.y;
    const ulong base=(ulong)t*a.n_blocks*a.n_head+h;
    if (tid<32) {
        float M=sinks[h];
        for (uint i=0;i<a.n_blocks;++i) M=max(M,pms[(base+i*a.n_head)*2]);
        float den=exp(sinks[h]-M);
        for (uint i=0;i<a.n_blocks;++i) {
            const ulong s=(base+i*a.n_head)*2;
            den+=pms[s+1]*exp(pms[s]-M);
        }
        const float inv=1.0f/den;
        for (uint i=tid;i<a.n_blocks;i+=32) wsc[i]=exp(pms[(base+i*a.n_head)*2]-M)*inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 acc=0;
    for (uint i=0;i<a.n_blocks;++i)
        acc+=((device const float4 *)po)[(base+i*a.n_head)*128+tid]*wsc[i];
    ((device float4 *)(out+(ulong)t*a.out_row_stride))[h*128+tid]=acc;
}

// Neon's v836/v890 T-MAC, specialized to the deployed 1536-square format.
// A vector has 48 table pairs. Each pair contains eight tables of 16
// signed sums, scaled down by 16 before rounding. Both passes use the
// same slab. Split down rows follow the still-live input tables.
struct hy4n_args { uint k, flags; float limit; uchar order[128]; };

// One 256-column ring per group. A lane crossing a SIMD boundary
// takes its tap from the preceding 32 columns of the same ring.
template<bool Ring>
kernel void hy4n_filter(device const float *src [[buffer(0)]],
        device half *table [[buffer(1)]], constant hy4n_args &a [[buffer(2)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint row=(a.flags&8u) ? a.order[tg.y] : tg.y;
    if (Ring) tg.x=tg.x*8+(tid>>5);
    src+=row*1536+(tg.x>>3)*256;
    const uint col=(tg.x&7)*32+lane;
    const float here=Ring ? src[col] : 0, left=Ring ? src[(col-32)&255u] : 0;
    float2 v=0;
    #pragma unroll
    for (ushort i=0;i<6;++i) {
        float f=Ring ? simd_shuffle_and_fill_up(here,left,i) : src[(col-i)&255u];
        v=fma(float2(hy4_lt12_a[2*i],hy4_lt12_a[2*i+1]),float2(f),v);
    }
    v*=0.0625f;
    const ushort base=lane&~3u;
    const float2 x=simd_shuffle(v,base), y=simd_shuffle(v,ushort(base+1));
    const float2 z=simd_shuffle(v,ushort(base+2)), w=simd_shuffle(v,ushort(base+3));
    const float2 b=((lane&1) ? z : -z)+((lane&2) ? w : -w);
    table+=((ulong)tg.y*48+tg.x)*256+lane*4;
    *(device half4 *)table=half4(b.x-x.x-y.x,b.x+x.x-y.x,b.x-x.x+y.x,b.x+x.x+y.x);
    *(device half4 *)(table+128)=half4(b.y-x.y-y.y,b.y+x.y-y.y,b.y-x.y+y.y,b.y+x.y+y.y);
}

typedef decltype(hy4n_filter<true>) hy4n_filter_t;
template [[host_name("kernel_hy4n_tmac_prefilter")]] kernel hy4n_filter_t hy4n_filter<false>;
template [[host_name("kernel_hy4n_tmac_ring")]] kernel hy4n_filter_t hy4n_filter<true>;

inline half hy4n_sum(threadgroup const half *lut, uint p) {
    return lut[p&15]+lut[16+((p>>4)&15)]+lut[32+((p>>8)&15)]+lut[48+((p>>12)&15)]
          +lut[64+((p>>16)&15)]+lut[80+((p>>20)&15)]+lut[96+((p>>24)&15)]+lut[112+(p>>28)];
}

inline void hy4n_stage(threadgroup uint *d, uint4 v) {
    d[0]=v.x; d[1]=v.y; d[2]=v.z; d[3]=v.w;
}

inline float4 hy4n_reduce(float4 x) {
    x+=simd_shuffle_xor(x,8);
    x+=simd_shuffle_xor(x,4);
    x+=simd_shuffle_xor(x,2);
    return x+simd_shuffle_xor(x,1);
}

template<bool Gate, bool Single=false>
kernel void hy4n_product(constant hy4n_args &a [[buffer(0)]],
        device const uint2 *p [[buffer(1)]], device const half *s [[buffer(2)]],
        device const uint2 *up [[buffer(3)]], device const half *us [[buffer(4)]],
        device const uint4 *tables [[buffer(5)]], device const int *ids [[buffer(6)]],
        device float4 *dst [[buffer(7)]], device const float *weights [[buffer(8)]],
        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    // 16 lanes per group, four output rows per group. One pad word
    // rotates the SRAM banks between the 16 tables.
    // The token varies first so equal-rank routes share the same cache stripe.
    const bool grid=a.flags&4u, split=a.flags&2u;
    const bool fuse=!Gate && !Single && (a.flags&1u);
    const uint group=tid>>4, lane=tid&15, row4=(grid ? tg.z : tg.x)*16+group;
    const uint slot=grid ? tg.x : tg.z;
    const uint row=split ? a.order[slot] : grid && !fuse ? slot*a.k+tg.y : slot;
    const uint start=fuse ? row*a.k : row;
    const uint end=start+(fuse ? a.k : 1);
    // VERDICT Dec 16 dnwrap. Each publish retires readers of the
    // previous page. Three publishes flip the next starting page.
    // Skipped ranks publish nothing and must leave the page alone.
    constexpr uint pages=Single ? 3 : 2, pitch=Single ? 68 : 65;
    threadgroup uint even[pages][16][pitch], odd[pages][16][pitch];
    float4 result=0;
    uint turn=0;
    for (uint i=start;i<end;++i) {
        if (ids[i]<0) continue;
        const uint vec=Gate ? (grid && !split ? tg.x : i/a.k) : split ? slot : i;
        const ulong base=ulong(ids[i])*76032;
        const ulong pi=base+row4*4*48, si=base*4+row4*4*6;
        float4 g=0, u=0;
        if (Single) {
            // Down without reduction has enough free registers for all three
            // pages. 68 words preserve uint4 alignment across successive rows.
            #pragma unroll
            for (uint c=0;c<3;++c) {
                const uint offset=(vec*48+16*c+group)*32+lane;
                *(threadgroup uint4*)(even[c][group]+lane*4)=tables[offset];
                *(threadgroup uint4*)(odd[c][group]+lane*4)=tables[offset+16];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint c=0;c<3;++c) {
            const uint page=Single ? c : (c&1)^turn;
            threadgroup const half *le=(threadgroup const half *)even[page][lane];
            threadgroup const half *lo=(threadgroup const half *)odd[page][lane];
            const uint k=16*c+lane;
            uint2 pg[4], pu[4];
            float4 sg,su;
            #pragma unroll
            for (uint r=0;r<4;++r) {
                const ulong b=pi+r*48+k, d=si+r*6+(k>>3);
                pg[r]=p[b]; sg[r]=float(s[d])*16.0f;
                if (Gate) { pu[r]=up[b]; su[r]=float(us[d])*16.0f; }
            }
            if (!Single) {
                const uint offset=(vec*48+16*c+group)*32+lane;
                hy4n_stage(even[page][group]+lane*4,tables[offset]);
                hy4n_stage(odd[page][group]+lane*4,tables[offset+16]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint r=0;r<4;++r) {
                g[r]=fma(sg[r],float(hy4n_sum(le,pg[r].x)+hy4n_sum(lo,pg[r].y)),g[r]);
                if (Gate) u[r]=fma(su[r],float(hy4n_sum(le,pu[r].x)+hy4n_sum(lo,pu[r].y)),u[r]);
            }
        }
        turn^=1;
        g=hy4n_reduce(g);
        if (Gate) {
            u=hy4n_reduce(u);
            if (a.limit>1e-6f) { g=min(g,a.limit); u=clamp(u,-a.limit,a.limit); }
            result=(g/(1.0f+exp(-g)))*u;
        } else if (fuse) result+=weights[i]*g;
        else result=g;
    }
    if (!lane) dst[row*384+row4]=result;
}
typedef decltype(hy4n_product<true>) hy4n_prod_t;
template [[host_name("kernel_hy4n_tmac_gus")]] kernel hy4n_prod_t hy4n_product<true>;
template [[host_name("kernel_hy4n_tmac_down")]] kernel hy4n_prod_t hy4n_product<false>;
template [[host_name("kernel_hy4n_tmac_once")]] kernel hy4n_prod_t hy4n_product<false,true>;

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

// Skinny F32 products and HC pre use the same 32-chunk partition.
// HC alone adds x.x as the last output. The row layout stays contiguous.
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
        uint3 tg   [[threadgroup_position_in_grid]],
        uint  lane [[thread_index_in_simdgroup]]) {
    const uint c = tg.x, r = tg.y;
    const uint k0 = c * a.ks, k1 = min(a.k, k0 + a.ks);
    x+=(ulong)tg.z*NB*a.k;
    part+=(ulong)tg.z*NB*(a.m+(a.n_hc!=0))*a.kc;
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
        if (lane == 0) part[((ulong)t * (a.m+(a.n_hc!=0)) + r) * a.kc + c] = s;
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

kernel void kernel_hy4_f32_splitk_reduce(
        constant hy4_hcpre_args & a [[buffer(0)]],
        device const float * part [[buffer(1)]],
        device       float * y    [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n * a.m) return;
    device const float *p=part+(ulong)gid*a.kc;
    float s=0;
    for (uint c=0;c<a.kc;++c) s+=p[c];
    y[gid]=s;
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

// Only the four pre and four post weights vary. Residual mixing is I.
// One SIMD group sums the 32 chunks in their original order. The lanes
// holding dot products also hold the row norm after a broadcast.
inline void hy4_hc_coeffs(constant hy4_hcpre_args &a, device const float *part,
        device const float *scale, device const float *base, device float *split,
        threadgroup float *sp, uint t, ushort tid, bool first) {
    const uint hc=a.n_hc;
    if (tid<32) {
        float s=0;
        if (tid<=a.m) {
            device const float *pr=part+((ulong)t*(a.m+1)+tid)*a.kc;
            for (uint c=0;c<a.kc;++c) s+=pr[c];
        }
        const float norm=simd_shuffle(s,ushort(a.m));
        const float post=simd_shuffle(s,ushort((hc+tid)&31));
        if (tid<hc) {
            const float fl=1.0f/sqrt(norm/(float)a.k+a.eps_flat);
            sp[tid]=1.0f/(1.0f+exp(-((s*fl)*scale[0]+base[tid])))+a.eps_hc;
            sp[hc+tid]=a.has_post ? 1.0f/(1.0f+exp(-((post*fl)*scale[1]+base[hc+tid])))*a.magnitude+a.eps_hc : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (first && tid<2*hc) split[(ulong)t*2*hc+tid]=sp[tid];
}

inline float4 hy4_hc_sum(threadgroup const float *sp, device const float4 *x, uint hc, uint stride) {
    float4 v=0;
    for (uint i=0;i<hc;++i) v+=sp[i]*x[i*stride];
    return v;
}

inline float hy4_hc_scale(threadgroup float *shmem, float sum, ushort sg, ushort lane, ushort ntg,
                           uint width, float eps) {
    const float total=simd_sum(sum);
    if (lane==0) shmem[sg]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float part=lane*32<ntg ? shmem[lane] : 0.0f;
    return 1.0f/sqrt(simd_sum(part)/float(width)+eps);
}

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
    threadgroup float sp[8], red[8];
    const uint hc=a.n_hc, E=a.n_embd;
    hy4_hc_coeffs(a,part,scale,base,split,sp,t,tid,true);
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

// Form 3 keeps the full width and leaves RMS normalization to the next dispatch.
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
    threadgroup float sp[8];
    const uint hc=a.n_hc, E=a.n_embd, t=gid.y, d=gid.x;
    hy4_hc_coeffs(a,part,scale,base,split,sp,t,tid,d==tid);
    if (d < E) {
        device const float * xr = x + (ulong)t * hc * E;
        float c = 0.0f;
        for (uint i = 0; i < hc; i++) c += sp[i] * xr[(ulong)i * E + d];
        cur[(ulong)t * E + d] = c;
    }
}

// Form 4 keeps the weighted sum in registers across the norm reduction.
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
    threadgroup float sp[8], shmem[32];
    const uint hc=a.n_hc, E4=a.n_embd/4;
    hy4_hc_coeffs(a,part,scale,base,split,sp,t,tid,true);
    x+=(ulong)t*hc*E4;
    float4 first=tid<E4 ? hy4_hc_sum(sp,x+tid,hc,E4) : float4(0);
    float ss=dot(first,first);
    for (uint d=tid+ntg;d<E4;d+=ntg) {
        const float4 c=hy4_hc_sum(sp,x+d,hc,E4);
        ss+=dot(c,c);
    }
    const float sc=hy4_hc_scale(shmem,ss,sgitg,tiisg,ntg,a.n_embd,a.eps_norm);
    for (uint d=tid;d<E4;d+=ntg) {
        float4 c=d==tid ? first : hy4_hc_sum(sp,x+d,hc,E4);
        nrm[(ulong)t*E4+d]=(c*sc)*gamma[d];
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
    const uint hc=a.n_hc, E4=a.n_embd/4;
    va+=(ulong)t*E4;
    vb+=(ulong)t*E4;
    const float4 first=tid<E4 ? (a.has_add ? va[tid]+vb[tid] : va[tid]) : float4(0);
    float ss=dot(first,first);
    for (uint d=tid+ntg;d<E4;d+=ntg) {
        const float4 v=a.has_add ? va[d]+vb[d] : va[d];
        ss+=dot(v,v);
    }
    const float sc=hy4_hc_scale(shmem,ss,sgitg,tiisg,ntg,a.n_embd,a.eps);
    split+=((ulong)t*2+1)*hc;
    for (uint d=tid;d<E4;d+=ntg) {
        const float4 v=d==tid ? first : (a.has_add ? va[d]+vb[d] : va[d]);
        const float4 y=(v*sc)*gamma[d];
        for (uint i=0;i<hc;++i) {
            ulong off=((ulong)t*hc+i)*E4+d;
            // Keep the rounded norm as the input to the same FMA as the separate expand.
            xn[off]=fma(float4(split[i]),y,xo[off]);
        }
    }
}

// Lanes own disjoint sorted-by-id subsequences. Each extraction
// removes the winner in its owner. Normalize in rank order before
// dropping any slots. There is no device-memory exchange within a row.
struct hy4_choice { uint id; float weight; };
inline hy4_choice hy4_rank(device const float *logit, device const float *bias,
                           uint row, ushort lane, float scale, uint norm) {
    logit+=512*row;
    float score[16];
    #pragma unroll
    for (uint j=0;j<16;++j) {
        const uint i=lane+32*j;
        score[j]=ds4_glm_router_sigmoid(logit[i])+bias[i];
    }
    uint id=0;
    for (uint rank=0;rank<norm;++rank) {
        float best=score[0];
        uint pos=0;
        #pragma unroll
        for (uint j=1;j<16;++j) {
            if (score[j]>best) pos=j;
            best=max(best,score[j]);
        }
        const float mx=simd_max(best);
        const uint win=simd_min(best==mx ? lane+32*pos : 512u);
        if (lane==rank) id=win;
        #pragma unroll
        for (uint j=0;j<16;++j)
            if (win==lane+32*j) score[j]=-INFINITY;
    }
    const float p=ds4_glm_router_sigmoid(logit[id]);
    float sum=0;
    if (norm==16) {
        #pragma unroll
        for (ushort i=0;i<16;++i) sum+=simd_shuffle(p,i);
    } else for (ushort i=0;i<norm;++i) sum+=simd_shuffle(p,i);
    return {id,p/max(sum,6.103515625e-5f)*scale};
}

struct hy4_router_select_cut_args { float scale, threshold; uint k, norm; };
kernel void kernel_hy4_router_select_cut(constant hy4_router_select_cut_args &a [[buffer(0)]],
        device const float *logits [[buffer(1)]], device const float *bias [[buffer(2)]],
        device int *sel [[buffer(3)]], device float *wt [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    hy4_choice v=hy4_rank(logits,bias,row,lane,a.scale,a.norm);
    if (lane<a.k) {
        bool live=!(a.threshold>0.0f) || v.weight>a.threshold;
        sel[row*a.k+lane]=live ? int(v.id) : -1;
        wt[row*a.k+lane]=live ? v.weight : 0.0f;
    }
}

struct hy4_resident_router_args {
    float scale, threshold;
    uint k, flags;
    ushort slot[512];
};
kernel void kernel_hy4_resident_router(
        constant hy4_resident_router_args &a [[buffer(0)]],
        device const float *logit [[buffer(1)]],
        device const float *bias [[buffer(2)]],
        device int *selected [[buffer(3)]],
        device float *weights [[buffer(4)]],
        device ushort *recent [[buffer(5)]],
        uint block [[threadgroup_position_in_grid]],
        ushort group [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row=block+group;
    const hy4_choice best16=hy4_rank(logit,bias,row,lane,a.scale,16);
    const uint id=best16.id;
    const float w=best16.weight;
    // On a paid route, keep real expert IDs until the shared cache has
    // resolved their addresses. Rank all 16 before applying the cut.
    const uint quota=(a.flags>>4)&3u;
    const bool present=a.slot[id]<512 && lane<16;
    bool hit=present;
    if (quota) {
        const bool miss=lane<16 && !present;
        if (a.flags&64u) {
            float best=simd_max(miss ? w : -1.0f);
            uint first=simd_min(miss && w==best ? uint(lane) : 32u);
            hit |= lane==first;
        } else {
            uint rank=simd_prefix_exclusive_sum(uint(miss));
            hit |= miss && rank<quota;
        }
    }
    const uint where=quota ? id : a.slot[id];
    uint dst=lane;
    if (a.flags & 1u) {
        // A stable partition of the original sixteen. The denominator
        // still includes nonresident experts, even when none are used.
        uint rank=simd_prefix_exclusive_sum(uint(hit));
        uint kept=simd_sum(uint(hit));
        dst=hit ? rank : kept+lane-rank;
    }
    const bool take=dst<a.k && (!(a.threshold>0.0f) || w>a.threshold);
    bool live=hit && take;
    if (a.flags & 4u) {
        // The first four ranks pay. The other slots may use an expert
        // paid by an earlier row. Never read a rejected future row.
        // Eight concurrent writes plus seven predecessors fit a 16-row
        // ring, including a new pass that overwrites rejected guesses.
        const uint pos=(a.flags>>8)+row;
        if (dst<4) recent[4*(pos&15)+dst]=live ? ushort(where) : ushort(512);
        threadgroup_barrier(mem_flags::mem_device);
        if (live && dst>=4) {
            const uint lookback=(a.flags&8u) ? (pos&7u) : min(pos,7u);
            live=false;
            for (uint j=1;j<=lookback;j++) {
                const ushort4 seed=((device const ushort4 *)recent)[(pos-j)&15];
                live |= any(seed==ushort4(ushort(where)));
            }
        }
    }
    float value=live ? w : 0.0f;
    if (a.flags & 2u) {
        float total=simd_sum(take ? w*w : 0.0f);
        float kept=simd_sum(value*value);
        value*=sqrt(total)/max(sqrt(kept),1.e-6f);
    }
    if (dst<a.k) {
        uint i=row*a.k+dst;
        selected[i]=live ? (int)where : -1;
        weights[i]=value;
    }
}

// A lane owns residues i, i+32, i+64, i+96 of the old 128-thread tree.
// Pair the same operands at strides 64..1. No cross-warp scratch or barriers.
// The original RoPE materializes the angle before its range reduction.
// Keep that rounding point even when the scale and gain are both one.
static __attribute__((noinline)) float2 hy4_key_phase(float theta) {
    return float2(cos(theta),sin(theta));
}
struct hy4_key_args { uint pos, mask; float base, eps; uint heads, pitch, pack; };
kernel void kernel_hy4_key(constant hy4_key_args &a [[buffer(0)]],
        device const float *raw [[buffer(1)]], device const float *weight [[buffer(2)]],
        device float *cache [[buffer(3)]], device half *small [[buffer(4)]],
        device const float *q [[buffer(5)]], device float *dst [[buffer(6)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint t=tg.x;
    if (tg.y) {
        // Independent of the key reduction. Reuse the angle of four adjacent
        // heads in a long prefill, keep one SIMD per head for small batches.
        const float angle=float(a.pos+t)*pow(a.base,-float(lane)*(1.0f/32));
        const float c=cos(angle), s=sin(angle);
        const uint first=t*a.heads+(tg.y-1)*a.pack;
        for (uint h=first; h<first+a.pack; ++h) {
            const uint j=(h+1)*256-64+2*lane, k=(h+1)*a.pitch-64+2*lane;
            const float u=q[j], v=q[j+1];
            dst[k]=u*c-v*s;
            dst[k+1]=u*s+v*c;
        }
        return;
    }
    const ulong off=ulong(t)*576;
    device const float *x=raw+off;
    float4 ss=0;
    for (uint i=0; i<512; i+=128) {
        const uint j=i+lane;
        const float4 v=float4(x[j],x[j+32],x[j+64],x[j+96]);
        ss=fma(v,v,ss);
    }
    float sum=fma(1.f,ss.x,ss.z)+fma(1.f,ss.y,ss.w);
    for (ushort k=16;k;k>>=1) sum+=simd_shuffle_down(sum,k);
    const float inv=rsqrt(simd_broadcast_first(sum)*(1.0f/512)+a.eps);
    for (uint i=lane;i<512;i+=32) {
        const float v=x[i]*inv*weight[i];
        if (a.mask&1) cache[off+i]=v;
        if (a.mask&2) small[off+i]=half(v);
    }
    const uint j=512+2*lane;
    const float r=-float(lane)*(1.0f/32);
#ifdef DS4_METAL_ROPE_EXP2_LOG2
    const float theta=float(a.pos+t)*exp2(r*log2(a.base));
#else
    const float theta=float(a.pos+t)*pow(a.base,r);
#endif
    const float2 cs=hy4_key_phase(theta);
    const float u=x[j], v=x[j+1], c=cs.x, s=cs.y;
    const float2 z=float2(fma(u,c,-v*s),fma(u,s,v*c));
    if (a.mask&1) { cache[off+j]=z.x; cache[off+j+1]=z.y; }
    if (a.mask&2) { small[off+j]=half(z.x); small[off+j+1]=half(z.y); }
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
kernel void kernel_hy4_deck_rms(constant ushort *slot [[buffer(0)]],
                                device int *ids [[buffer(1)]], device float *w [[buffer(2)]],
                                uint row [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    uint k=slot[512], j=row*k+i;
    int e=i<k ? ids[j] : -1;
    uint p=(uint(e)<512u) ? uint(slot[e]) : 65535u;
    float a=i<k ? w[j] : 0.0f;
    float total=simd_sum(a*a);
    float kept=simd_sum(p<512u ? a*a : 0.0f);
    if (i<k) {
        ids[j]=p<512u ? int(p) : -1;
        w[j]=p<512u ? a*(sqrt(total)/max(sqrt(kept),1.e-6f)) : 0.0f;
    }
}

// Keep the logical route for cache accounting. Only the independent
// projection consumes this copy. A miss contributes zero until filled.
kernel void kernel_hy4_hit_ids(constant ushort *slot [[buffer(0)]],
                               device const int *ids [[buffer(1)]], device int *out [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
    uint e=uint(ids[i]);
    out[i]=e<512 && slot[e]<512 ? int(slot[e]) : -1;
}

kernel void kernel_hy4_deck(constant ushort *slot [[buffer(0)]],
                            device int *ids [[buffer(1)]], device float *w [[buffer(2)]],
                            uint j [[thread_position_in_grid]]) {
    int e=ids[j];
    int p=(uint(e)<512u) ? int(slot[e]) : 65535;
    if (p==65535) { ids[j]=-1; w[j]=0; }
    else ids[j]=p;
}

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
inline void hy4_q4_write(device float *dst, ulong i, float v, int gate) {
    if (gate) v = dst[i] * (1.0f / (1.0f + exp(-v)));
    dst[i] = v;
}

template<typename T>
inline void hy4_issue(uint2 q, int t, T scale,
                      thread vec<T,4> &lo, thread vec<T,4> &hi) {
    // FP16 spacings at 64 and 1024 are 1/16 and 1 respectively.
    const uint2 v=uint2(q[t],q[t]>>8);
    const half4 e=as_type<half4>((v&0x000f000fu)|0x64006400u)-half4(1032);
    const half4 o=as_type<half4>((v&0x00f000f0u)|0x54005400u)-half4(72);
    lo=vec<T,4>(e.x,o.x,e.z,o.z)*scale;
    hi=vec<T,4>(e.y,o.y,e.w,o.w)*scale;
}
template<typename T>
inline void hy4_words(uint2 q, int t, T scale,
                      thread vec<T,4> &lo, thread vec<T,4> &hi) {
    // 0x6400 | n is exactly 1024+n, so the subtract returns n-8 in both widths.
    const uint word=q[t];
    const half2 q0=as_type<half2>((word&0x000f000fu)|0x64006400u)-half2(1032);
    const half2 q1=as_type<half2>(((word>>4)&0x000f000fu)|0x64006400u)-half2(1032);
    const half2 q2=as_type<half2>(((word>>8)&0x000f000fu)|0x64006400u)-half2(1032);
    const half2 q3=as_type<half2>(((word>>12)&0x000f000fu)|0x64006400u)-half2(1032);
    lo=vec<T,4>(q0.x,q1.x,q2.x,q3.x)*scale;
    hi=vec<T,4>(q0.y,q1.y,q2.y,q3.y)*scale;
}
template<typename T>
inline void hy4_words(uint4 q, int t, T scale,
                      thread vec<T,4> &lo, thread vec<T,4> &hi) {
    lo = vec<T,4>(as_type<char4>(q[2*t])) * scale;
    hi = vec<T,4>(as_type<char4>(q[2*t+1])) * scale;
}

inline void hy4q6_pairs(uint wl, uint qh16, thread half4 & clo, thread half4 & chi) {
    const uint wh2 = (qh16 & 0xFFu) | ((qh16 & 0xFF00u) << 8);
    const half2 p0 = as_type<half2>(( wl        & 0x000F000Fu) | ((wh2 << 4) & 0x00300030u) | 0x64006400u) - half2(1056.0h);
    const half2 p1 = as_type<half2>(((wl >>  4) & 0x000F000Fu) | ((wh2 << 2) & 0x00300030u) | 0x64006400u) - half2(1056.0h);
    const half2 p2 = as_type<half2>(((wl >>  8) & 0x000F000Fu) | ( wh2       & 0x00300030u) | 0x64006400u) - half2(1056.0h);
    const half2 p3 = as_type<half2>(((wl >> 12) & 0x000F000Fu) | ((wh2 >> 2) & 0x00300030u) | 0x64006400u) - half2(1056.0h);
    clo = half4(p0.x, p1.x, p2.x, p3.x);
    chi = half4(p0.y, p1.y, p2.y, p3.y);
}

// Q4/Q8 interleave the two planes by SIMD group. Q6 stores the
// planes together per lane with the high two bits at offset M*K/2.
struct hy4_q6 { uint2 lo; uint hi; };
// Q6 with alignment padding and Q8 occupy the same register width.
template<typename Q> struct hy4_format;
template<> struct hy4_format<uint2> { enum { bits=4 }; };
template<> struct hy4_format<hy4_q6> { enum { bits=6 }; };
template<> struct hy4_format<uint4> { enum { bits=8 }; };
template<typename Q>
inline Q hy4_read_q(device const char *p, ulong, ulong block, ushort lane, int side) {
    return ((device const Q *)p)[block*64+side*32+lane];
}
template<>
inline hy4_q6 hy4_read_q<hy4_q6>(device const char *p, ulong bytes, ulong block, ushort lane, int side) {
    const ulong i=block*64+lane*2+side;
    return hy4_q6{((device const uint2 *)p)[i], ((device const uint *)(p+bytes))[i]};
}
inline void hy4_words(hy4_q6 q, int t, half scale, thread half4 &lo, thread half4 &hi) {
    hy4q6_pairs(q.lo[t],q.hi>>(16*t),lo,hi);
    lo*=scale;
    hi*=scale;
}

// Q4 packs successive codes as low then high nibbles biased by 8.
// Q8 and Q4 use the same ordering of rows, planes and FP16 scales.
// Issue U K-blocks before consuming them. A partial group uses U=1.
template<typename T, typename M8, typename Q, int U>
inline void hy4_product(thread simdgroup_float8x8 *acc,
        device const char *codes, ulong bytes, ulong block, ushort lane,
        device const half4 *scales, device const float *src1,
        ulong row0, ulong row1, int ib) {
    Q q01[U], q23[U];
    half4 sc4[U];
    float2 f00[U], f10[U], f01[U], f11[U];
    for (int u=0; u<U; u++) {
        const ulong b=ib+u;
        q01[u]=hy4_read_q<Q>(codes,bytes,block+b,lane,0);
        q23[u]=hy4_read_q<Q>(codes,bytes,block+b,lane,1);
        sc4[u]=scales[8*b];
        device const float *x=src1+32*b;
        f00[u]=*(device const float2 *)(x+row0);
        f10[u]=*(device const float2 *)(x+row0+16);
        f01[u]=*(device const float2 *)(x+row1);
        f11[u]=*(device const float2 *)(x+row1+16);
    }
    for (int u=0; u<U; u++) {
        const vec<T,2> b00=vec<T,2>(f00[u]), b10=vec<T,2>(f10[u]);
        const vec<T,2> b01=vec<T,2>(f01[u]), b11=vec<T,2>(f11[u]);
        for (int t=0; t<4; ++t) {
            vec<T,4> h_lo, h_hi;
            if constexpr (hy4_format<Q>::bits==4 && sizeof(T)==2)
                hy4_issue(t<2 ? q01[u] : q23[u],t&1,T(sc4[u][t]),h_lo,h_hi);
            else hy4_words(t<2 ? q01[u] : q23[u],t&1,T(sc4[u][t]),h_lo,h_hi);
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
}
template<typename T, typename M8, typename Q, int U>
inline void hy4_product_mm(constant hy4_u8_args &a, device const char *codes, device const char *scales,
                           device const float *src1, device float *dst, threadgroup float *red,
                           uint3 grid, ushort tiisg, ushort sgitg) {
    constexpr bool q4=hy4_format<Q>::bits==4;
    const short NSG = short(a.nsg), fm = hy4u_fm(tiisg);
    const bool rf = q4 || a.pad_ != 0;
    const int hd = q4 ? 0 : rf ? int(grid.z) : int(grid.z)/a.gz;
    const int i11 = 8*(rf ? int(grid.x) : int(grid.z)-hd*a.gz);
    const int i01 = 32*int(rf ? grid.y : grid.x), nb32=a.K/32;
    // A contiguous draft omits middle vocabulary rows but keeps the final 1024.
    const ulong gx=(i01 + (q4 && i01+1024 >= a.ne0 ? a.M-a.ne0 : 0))/32;
    const ulong offset=ulong(hd)*a.w_head_bytes;
    const ulong bytes=ulong(a.K)*a.M/2;
    device const half4 *sc=(device const half4 *)(scales+offset)+gx*nb32*8+fm;
    src1+=ulong(hd)*a.x_head;
    dst+=ulong(hd)*a.dst_head;
    const int count=(nb32+NSG-1)/NSG;
    int ib=sgitg*count, end=min(nb32,ib+count);
    const ulong stride = (ulong)a.nb11_elems;
    const short fn = hy4u_fn(tiisg);
    const ulong row0 = (ulong)min(i11 + (int)fn + 0, a.B - 1) * stride + (ulong)(2 * fm);
    const ulong row1 = (ulong)min(i11 + (int)fn + 1, a.B - 1) * stride + (ulong)(2 * fm);
    simdgroup_float8x8 acc[4];
    for (int t = 0; t < 4; ++t) acc[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (; ib+U<=end; ib+=U) hy4_product<T,M8,Q,U>(acc,codes+offset,bytes,gx*nb32,tiisg,sc,src1,row0,row1,ib);
    if (U>1) for (; ib<end; ib++) hy4_product<T,M8,Q,1>(acc,codes+offset,bytes,gx*nb32,tiisg,sc,src1,row0,row1,ib);
    for (int t=0; t<4; ++t)
        *(threadgroup float2 *)(red+sgitg*256+t*64+2*tiisg)=
            float2(acc[t].thread_elements()[0],acc[t].thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Invert (hy4u_fm,hy4u_fn+e). One contiguous output row per simdgroup.
    for (int row=sgitg; row<min(8,a.B-i11); row+=NSG) {
        const short col=tiisg;
        const short idx=(col>>3)*64 + (col&4)*8 + (row&4)*4 + (col&3)*4 + (row&3);
        float sum=0;
        for (short sg=0; sg<NSG; ++sg) sum+=red[sg*256+idx];
        hy4_q4_write(dst,ulong(i11+row)*a.ne0+i01+col,sum,q4 && a.pad_);
    }
}
#define HY4U_KERNEL(NAME, T, M8, Q, U) \
kernel void NAME(constant hy4_u8_args & a [[buffer(0)]], device const char * W_q [[buffer(1)]], device const char * W_s [[buffer(2)]], \
                 device const float * src1 [[buffer(3)]], device float * dst [[buffer(4)]], threadgroup float * red [[threadgroup(0)]], \
                 uint3 g [[threadgroup_position_in_grid]], ushort l [[thread_index_in_simdgroup]], ushort s [[simdgroup_index_in_threadgroup]]) { \
    hy4_product_mm<T, M8, Q, U>(a, W_q, W_s, src1, dst, red, g, l, s); \
}
HY4U_KERNEL(kernel_hy4_q8u8_mm_f32, float, simdgroup_float8x8, uint4, 1)
HY4U_KERNEL(kernel_hy4_q8u8_mm_f16, half, simdgroup_half8x8, uint4, 1)
HY4U_KERNEL(kernel_hy4_q8u8_mm_f32_u2, float, simdgroup_float8x8, uint4, 2)
HY4U_KERNEL(kernel_hy4_q8u8_mm_f16_u2, half, simdgroup_half8x8, uint4, 2)
HY4U_KERNEL(kernel_hy4_q8u8_mm_f32_u4, float, simdgroup_float8x8, uint4, 4)
HY4U_KERNEL(kernel_hy4_q8u8_mm_f16_u4, half, simdgroup_half8x8, uint4, 4)
HY4U_KERNEL(kernel_hy4_q4u4_mm_f32, float, simdgroup_float8x8, uint2, 2)
HY4U_KERNEL(kernel_hy4_q4u4_mm_f16, half, simdgroup_half8x8, uint2, 1)
// Three disjoint output spans, one K reduction per tile.
kernel void kernel_hy4_q4_group(constant hy4_u8_args *args [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device const char *w0 [[buffer(2)]], device const char *w1 [[buffer(3)]], device const char *w2 [[buffer(4)]],
        device float *y0 [[buffer(5)]], device float *y1 [[buffer(6)]], device float *y2 [[buffer(7)]],
        threadgroup float *red [[threadgroup(0)]], uint3 grid [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint a=args[0].M/32, b=a+args[1].M/32;
    const uint i=grid.y<a ? 0 : grid.y<b ? 1 : 2;
    grid.y-=i==0 ? 0 : i==1 ? a : b;
    device const char *w=i==0 ? w0 : i==1 ? w1 : w2;
    device float *y=i==0 ? y0 : i==1 ? y1 : y2;
    hy4_product_mm<half,simdgroup_half8x8,uint2,1>(args[i],w,w+ulong(args[i].M)*args[i].K/2,x,y,red,grid,lane,sg);
}
HY4U_KERNEL(kernel_hy4_q6rt1, half, simdgroup_half8x8, hy4_q6, 1)
#undef HY4U_KERNEL

// One SIMD group owns 32 pooled keys and all heads of one token.
// Store only the weighted sum. Shift the final tile inward far enough
// for a full load, then give each live column exactly one writer.
struct hy4_heads_args { uint keys, first, pool; float scale; };
kernel void kernel_hy4_index_fold(constant hy4_heads_args &a [[buffer(0)]],
        device const float *q [[buffer(1)]], device const float *weights [[buffer(2)]],
        device const float *k [[buffer(3)]], device float *out [[buffer(4)]],
        threadgroup float *dots [[threadgroup(0)]],
        uint2 tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint first=tile.x*128+sg*32, tok=tile.y;
    const uint live=a.pool ? min(a.keys,(a.first+tok)/a.pool) : a.keys;
    if (first>=live) return;
    const uint base=min(first,a.keys-32u);
    k+=base*128;
    q+=tok*2048;
    dots+=sg*512;
    simdgroup_float8x8 acc[8];
    for (short j=0;j<8;++j) acc[j]=make_filled_simdgroup_matrix<float,8>(0.0f);
    for (uint d=0;d<128;d+=8) {
        simdgroup_float8x8 key[4],query;
        for (short i=0;i<4;i++) simdgroup_load(key[i],k+1024*i+d,128,0,true);
        for (short h=0;h<2;++h) {
            simdgroup_load(query,q+1024*h+d,128,0,false);
            for (short i=0;i<4;++i)
                simdgroup_multiply_accumulate(acc[4*h+i],query,key[i],acc[4*h+i]);
        }
    }
    for (short j=0;j<8;++j)
        simdgroup_store(acc[j],dots+(j/4)*256+(j%4)*8,32,0,false);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float sum=0;
    for (uint h=0;h<16;h++) sum=fma(max(dots[32*h+lane],0.0f),weights[tok*16+h]*a.scale,sum);
    if (base+lane>=first && base+lane<live) out[ulong(tok)*a.keys+base+lane]=sum;
}

// Contiguous portion of a pass straddling the first sparse position.
kernel void kernel_hy4_prefix_rows(
        constant uint2 &a [[buffer(0)]], device int *rows [[buffer(1)]],
        uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    for (uint i=tid; i<=a.x+tg; i+=256) rows[(ulong)tg*a.y+i]=int(i);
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

// Hy4's three expert matrices are 1536 square. A 256-column ring
// contains eight uint2 words and one half scale. The host binds each
// plane and its scales separately. Only the physical base varies.
struct hy4g_args { uint k; float limit; ushort slot[512]; };
struct hy4g_table { half2 even[128], odd[128]; };

inline void hy4g_init(threadgroup hy4g_table &table, uint i) {
    // Two adjacent six-bit windows share five bits. The 7-bit word
    // indexes the exact ordered pair of the old scalar table entries.
    if (i>=128) return;
    float2 e=0, o=0;
    for (uint j=0;j<6;++j) {
        float2 sign=float2((i>>j)&1u,(i>>(j+1))&1u)*2.0f-1.0f;
        e+=hy4_lt12_a[2*j]*sign;
        o+=hy4_lt12_a[2*j+1]*sign;
    }
    table.even[i]=half2(e);
    table.odd[i]=half2(o);
}

inline float hy4g_activate(float gate, float up, float limit) {
    if (limit>1e-6f) { gate=min(gate,limit); up=clamp(up,-limit,limit); }
    return gate/(1.0f+exp(-gate))*up;
}

inline void hy4g_zero(device float *dst, device const uint *slots,
                      uint count, uint first, uint width, uint tid, uint nt) {
    for (uint i=tid;i<count*width;i+=nt)
        dst[slots[i/width]*1536+first+i%width]=0.0f;
}

// Word w contributes 32 weights. Its last five lookahead bits wrap
// inside the same ring. No row borrows bits from the next row.
template<uint Span>
inline void hy4g_decode(threadgroup const hy4g_table &table, device const uint2 *plane,
                        device const half *scales, uint row, uint w, uint col, threadgroup half *out) {
    uint2 codes=plane[row*48+w]>>col;
    if (col+Span==32) codes|=plane[row*48+((w&~7u)|((w+1)&7u))]<<Span;
    half scale=scales[row*6+(w>>3)];
    #pragma unroll
    for (uint j=0;j<Span;j+=2) {
        uint2 p=(codes>>j)&127u;
        *(threadgroup half2 *)(out+j)=scale*(table.even[p.x]+table.odd[p.y]);
    }
}

// Adjacent columns are the two components owned by one MMA lane.
// One SIMD group covers all 32 tokens, so no other group consumes
// these weights. Decode them at the multiply, with wrap inside 256.
inline uint2 hy4g_align(uint2 current,uint2 next,uint shift) {
    // Only bits 0..30 enter a seven-bit table key. Keeping bit 31
    // too leaves the shift by zero defined for every lane.
    return (current>>shift)|(((next<<8)>>shift)<<24);
}

inline half2 hy4g_pair(threadgroup const hy4g_table &table, uint2 v, half scale, uint k) {
    const uint2 q=(v>>k)&127u;
    return scale*(table.even[q.x]+table.odd[q.y]);
}

// A gate stripe covers 8 outputs by 32 vectors per SIMD group.
// A partial tile keeps all eight groups busy. Down uses four groups
// of 16 by 32 when staged or the same eight stripes as gate when
// direct. Both layouts accumulate the same ordered products.
template<uint Width, typename T, bool Gate, bool Stripe, bool Direct, bool Pair, bool Packed>
inline void hy4g_dot(constant hy4g_args &a,
        device const uint2 *p, device const half *s,
        device const uint2 *up, device const half *us,
        device const float *x,
        device float *dst, device const uint *tiles,
        device const uint *slots, uint2 tg,
        ushort lane, ushort sg,
        threadgroup hy4g_table &table, threadgroup half *A, threadgroup half *U, threadgroup half *B, uint count) {
    const uint e=tiles[1+3*tg.y];
    slots+=tiles[2+3*tg.y];
    const uint tid=32*sg+lane, first=tg.x*64;
    if (e>=512) { hy4g_zero(dst,slots,count,first,64,tid,Stripe||Gate?256:128); return; }
    constexpr uint M=Stripe?1:2, N=Width?Width:Gate&&!Stripe?2:4;
    constexpr uint Span=Gate?8:16, Chunk=Span/2;
    const ulong offset=ulong(a.slot[e])*76032;
    p+=offset; s+=4*offset;
    if (Gate) { up+=offset; us+=4*offset; }

    static_assert(!Packed || (Direct && Gate && Pair), "packed gate inputs");
    static_assert(!Direct || Stripe, "one stripe per group");
    static_assert(!Pair || (Direct || !Stripe), "all tokens live in one SIMD group");
    hy4g_init(table,tid);
    const uint m=Stripe?8*sg:16*(sg&3), n=Stripe?0:16*(sg>>2);
    const uint row=tid/(32/Span), col=tid*Span%32, off=row*32+col;
    const uint bn=tid/(32/Chunk), k0=tid*Chunk%32;
    const uint shift=hy4u_fn(lane), r0=first+m+hy4u_fm(lane);
    uint xr[N][2];
    if (Direct && Gate && !Packed) {
        // Only the two rows owned by this lane. A padded column is
        // never stored. Select row zero for its speculative read.
        #pragma unroll
        for (uint j=0;j<N;++j) {
            #pragma unroll
            for (uint b=0;b<2;++b) {
                uint v=8*j+shift+b;
                uint id=v<count ? slots[v] : 0;
                xr[j][b]=(id/a.k)*1536+hy4u_fm(lane);
            }
        }
    } else if (Pair) {
        // A lane owns adjacent tokens. The even slot contains both
        // values for its K coordinate. Padded lanes can read slot 0.
        #pragma unroll
        for (uint j=0;j<N;++j) {
            uint v=8*j+shift;
            xr[j][0]=slots[v<count ? v:0]*1536+hy4u_fm(lane);
        }
    } else {
        const uint z=bn<count ? slots[bn] : 0;
        x+=1536*(Gate ? z/a.k : z);
    }
    simdgroup_matrix<T,8,8> g[M][N], u[M][Gate?N:1];
    #pragma unroll
    for (uint i=0;i<M;++i) {
        #pragma unroll
        for (uint j=0;j<N;++j) {
            g[i][j]=make_filled_simdgroup_matrix<T,8,8>(T(0));
            if (Gate) u[i][j]=make_filled_simdgroup_matrix<T,8,8>(T(0));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w=0;w<48;++w) {
        const uint word=r0*48+w, next=(word&~7u)|((word+1)&7u);
        const uint2 gc=Direct ? hy4g_align(p[word],p[next],shift) : uint2(0);
        const uint2 uc=Direct&&Gate ? hy4g_align(up[word],up[next],shift) : uint2(0);
        const half gs=Direct ? s[word>>3] : 0.0h;
        const half mu=Direct&&Gate ? us[word>>3] : 0.0h;
        if (!Direct) {
            #pragma unroll
            for (uint k=0;k<(Pair?0:Chunk);k+=4) {
                half4 v=bn<count ? half4(*(device const float4 *)(x+w*32+k0+k)) : half4(0);
                #pragma unroll
                for (uint i=0;i<4;++i) B[(k0+k+i)*32+bn]=v[i];
            }
            hy4g_decode<Span>(table,p,s,first+row,w,col,A+off);
            if (Gate) hy4g_decode<Span>(table,up,us,first+row,w,col,U+off);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (n<count) {
            #pragma unroll
            for (uint k=0;k<32;k+=8) {
                simdgroup_half8x8 ag[M], au[M];
                #pragma unroll
                for (uint i=0;i<M;++i) {
                    if (Direct) {
                        half2 gv=hy4g_pair(table,gc,gs,k);
                        ag[i].thread_elements()[0]=gv.x;
                        ag[i].thread_elements()[1]=gv.y;
                        if (Gate) {
                            half2 uv=hy4g_pair(table,uc,mu,k);
                            au[i].thread_elements()[0]=uv.x;
                            au[i].thread_elements()[1]=uv.y;
                        }
                    } else {
                        simdgroup_load(ag[i],A+(m+8*i)*32+k,32);
                        if (Gate) simdgroup_load(au[i],U+(m+8*i)*32+k,32);
                    }
                }
                #pragma unroll
                for (uint j=0;j<N;++j) if (Width || n+8*j<count) {
                    simdgroup_half8x8 b;
                    if (Direct && Gate && !Packed) {
                        b.thread_elements()[0]=half(x[xr[j][0]+w*32+k]);
                        b.thread_elements()[1]=half(x[xr[j][1]+w*32+k]);
                    } else if (Pair) {
                        half2 v=((device const half2 *)x)[xr[j][0]+w*32+k];
                        b.thread_elements()[0]=v.x; b.thread_elements()[1]=v.y;
                    } else simdgroup_load(b,B+k*32+n+8*j,32);
                    #pragma unroll
                    for (uint i=0;i<M;++i) {
                        simdgroup_multiply_accumulate(g[i][j],ag[i],b,g[i][j]);
                        if (Gate) simdgroup_multiply_accumulate(u[i][j],au[i],b,u[i][j]);
                    }
                }
            }
        }
        if (!Direct && w<47) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint j=0;j<N;++j) {
        if (Pair && Gate) {
            // Float SwiGLU rounded at the same boundary as the down
            // load. The final odd token never needs a second slot.
            const uint v=8*j+shift;
            if (v<count) {
                half2 h;
                #pragma unroll
                for (uint b=0;b<2;++b)
                    h[b]=half(hy4g_activate(float(g[0][j].thread_elements()[b]),
                                            float(u[0][j].thread_elements()[b]),a.limit));
                ((device half2 *)dst)[slots[v]*1536+r0]=h;
            }
            continue;
        }
        #pragma unroll
        for (uint b=0;b<2;++b) {
            const uint v=n+8*j+hy4u_fn(lane)+b;
            if (v<count) {
                const uint base=slots[v]*1536+first+m+hy4u_fm(lane);
                #pragma unroll
                for (uint i=0;i<M;++i) {
                    float y=float(g[i][j].thread_elements()[b]);
                    if (Gate) y=hy4g_activate(y,float(u[i][j].thread_elements()[b]),a.limit);
                    dst[base+i*8]=y;
                }
            }
        }
    }
}

template<typename T, bool Gate, bool Stripe=false, bool Direct=false, bool Pair=false, bool Fit=false, bool Join=false, bool Packed=false>
kernel void hy4g_product(constant hy4g_args &a [[buffer(0)]],
        device const uint2 *p [[buffer(1)]], device const half *s [[buffer(2)]],
        device const uint2 *up [[buffer(3)]], device const half *us [[buffer(4)]],
        device const float *x [[buffer(5)]],
        device float *dst [[buffer(6)]], device const uint *tiles [[buffer(7)]],
        device const uint *slots [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (tg.y>=tiles[0]) return;
    device const uint *h=tiles+1+3*tg.y;
    uint count=h[2];
    if (Join) {
        // VERDICT 12-16 adjdown. Both planners emit consecutive groups
        // of 32 followed by a single remainder. Gate keeps 32. Down can
        // consume a second consecutive group without crossing a half2.
        static_assert(!Join || (!Gate && Direct && Pair && Fit), "paired down");
        if (tg.y&1u) { if (h[0]==h[-3]) return; }
        else if (tg.y+1<tiles[0] && h[0]==h[3]) count+=h[5];
    }
    threadgroup hy4g_table table;
    threadgroup half A[Direct?1:64*32], U[Gate&&!Direct?64*32:1], B[Direct||Pair?1:32*32];
    // VERDICT 12-15 rect1 and rectwide. Fix the number of live octets
    // before loading any of the 48 words. The final pair stays masked.
    #define HY4_DOT(W) hy4g_dot<W,T,Gate,Stripe,Direct,Pair,Packed>(a,p,s,up,us,x,dst,tiles,slots,tg,lane,sg,table,A,U,B,count)
    if (!Fit) {
        HY4_DOT(0);
    } else {
        const uint last=(count-1)/8;
        if (last==0) { HY4_DOT(1); }
        else if (last==1) { HY4_DOT(2); }
        else if (last==2) { HY4_DOT(3); }
        else if (!Join || last==3) { HY4_DOT(4); }
        else if (Join && last==4) { HY4_DOT(5); }
        else if (Join && last==5) { HY4_DOT(6); }
        else if (Join && last==6) { HY4_DOT(7); }
        else if (Join) { HY4_DOT(8); }
    }
    #undef HY4_DOT
}
typedef decltype(hy4g_product<half,true>) hy4g_mma_t;
template [[host_name("kernel_hy4g_gus")]] kernel hy4g_mma_t hy4g_product<half,true>;
template [[host_name("kernel_hy4g_dn")]] kernel hy4g_mma_t hy4g_product<half,false>;
template [[host_name("kernel_hy4g_gus_f")]] kernel hy4g_mma_t hy4g_product<float,true>;
template [[host_name("kernel_hy4g_dn_f")]] kernel hy4g_mma_t hy4g_product<float,false>;
template [[host_name("kernel_hy4g_gus8")]] kernel hy4g_mma_t hy4g_product<half,true,true>;
template [[host_name("kernel_hy4g_reg")]] kernel hy4g_mma_t hy4g_product<half,true,true,true>;

template [[host_name("kernel_hy4g_pairg")]] kernel hy4g_mma_t hy4g_product<half,true,true,true,true>;
template [[host_name("kernel_hy4g_paird")]] kernel hy4g_mma_t hy4g_product<half,false,false,false,true>;

template [[host_name("kernel_hy4g_rectg")]] kernel hy4g_mma_t hy4g_product<half,true,true,true,true,true>;
template [[host_name("kernel_hy4g_rectd")]] kernel hy4g_mma_t hy4g_product<half,false,false,false,true,true>;

template [[host_name("kernel_hy4g_lined")]] kernel hy4g_mma_t hy4g_product<half,false,true,true,true,true>;

template [[host_name("kernel_hy4g_joined")]] kernel hy4g_mma_t hy4g_product<half,false,true,true,true,true,true>;

template [[host_name("kernel_hy4g_coupled")]] kernel hy4g_mma_t hy4g_product<half,true,true,true,true,true,false,true>;

// Prepack only even slots of wide tiles. Each owns exactly the space of
// its later float output. Disjoint phases keep every earlier result live.
// Each of the 192 SIMD groups then fetches the same pair as one half2.
kernel void kernel_hy4g_pack(constant hy4g_args &a [[buffer(0)]],
        device const float4 *x [[buffer(1)]], device half4 *buf [[buffer(2)]],
        device const uint *tiles [[buffer(3)]], device const uint *slots [[buffer(4)]],
        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]){
    const uint j=(tid>>4)*2, k=tg.x*16+(tid&15);
    device const uint *h=tiles+1+3*tg.y;
    if (tg.y>=tiles[0] || j>=h[2] || h[0]>=512) return;
    slots+=h[1];
    uint i=slots[j];
    half4 u=half4(x[(i/a.k)*384+k]);
    half4 v=j+1<h[2] ? half4(x[(slots[j+1]/a.k)*384+k]) : half4(0);
    buf[i*768+2*k]=half4(u.x,v.x,u.y,v.y);
    buf[i*768+2*k+1]=half4(u.z,v.z,u.w,v.w);
}

// A narrow tile consumes the same LUT. Eight lanes cover a ring, so
// lookahead comes directly from the next lane (including the wrap).
inline ulong2 hy4g_lookahead(device const uint2 *p, uint off, ushort next) {
    const uint2 cur=p[off];
    return ulong2(cur) | (ulong2(simd_shuffle(cur,next))<<32u);
}

template<uint R, bool Gate>
inline void hy4g_narrow(constant hy4g_args &a, device const uint2 *p, device const half *s,
        device const uint2 *up, device const half *us, device const float *x, device float *dst,
        device const uint *slots, threadgroup const hy4g_table &table, threadgroup half *stage,
        uint n, uint row, uint tid, ushort lane) {
    constexpr uint Rings=R>4 ? 3:6, K=Rings*256;
    const uint word=lane&7;
    const ushort next=(lane&24)|((lane+1)&7);
    float g[R]={},u[R]={};
    for (uint first=0;first<6;first+=Rings) {
        for (uint r=0;r<R;++r) {
            const uint z=r<n ? slots[r] : 0;
            const uint start=1536*(Gate ? z/a.k : z)+first*256;
            for (uint k=4*tid;k<K;k+=1024)
                *(threadgroup half4 *)(stage+r*K+k)=r<n ? half4(*(device const float4 *)(x+start+k)) : half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=0;i<Rings;++i) {
            const uint off=row*6+first+i;
            const ulong2 v=hy4g_lookahead(p,8*off+word,next);
            const ulong2 w=Gate ? hy4g_lookahead(up,8*off+word,next) : ulong2(0);
            float a0[R]={},a1[R]={};
            #pragma unroll
            for (uint c=0;c<32;c+=2) {
                // The last three windows cross bit 31. All shifts inside each window fit uint.
                const uint2 j=(c<26 ? uint2(v)>>c : uint2(v>>24)>>(c-24)) &127u;
                const uint2 k=(c<26 ? uint2(w)>>c : uint2(w>>24)>>(c-24)) &127u;
                const half2 gv=table.even[j.x]+table.odd[j.y];
                const half2 uv=Gate ? table.even[k.x]+table.odd[k.y] : half2(0);
                #pragma unroll
                for (uint r=0;r<R;++r) {
                    const half2 y=*(threadgroup const half2 *)(stage+r*K+i*256+word*32+c);
                    a0[r]+=float(gv.x)*float(y.x);
                    a0[r]+=float(gv.y)*float(y.y);
                    if (Gate) {
                        a1[r]+=float(uv.x)*float(y.x);
                        a1[r]+=float(uv.y)*float(y.y);
                    }
                }
            }
            #pragma unroll
            for (uint r=0;r<R;++r) {
                g[r]+=float(s[off])*a0[r];
                if (Gate) u[r]+=float(us[off])*a1[r];
            }
        }
        if (first+Rings<6) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint r=0;r<R;++r) {
        #pragma unroll
        for (ushort i=1;i<=4;i*=2) {
            g[r]+=simd_shuffle_xor(g[r],i);
            if (Gate) u[r]+=simd_shuffle_xor(u[r],i);
        }
        if (!word && r<n)
            dst[slots[r]*1536+row]=Gate ? hy4g_activate(g[r],u[r],a.limit) : g[r];
    }
}

template<bool Gate>
kernel void hy4g_few(constant hy4g_args &a [[buffer(0)]],
        device const uint2 *p [[buffer(1)]], device const half *s [[buffer(2)]],
        device const uint2 *up [[buffer(3)]], device const half *us [[buffer(4)]],
        device const float *x [[buffer(5)]],
        device float *dst [[buffer(6)]], device const uint *tiles [[buffer(7)]],
        device const uint *slots [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (tg.y>=tiles[0]) return;
    const uint e=tiles[1+3*tg.y], n=tiles[3+3*tg.y];
    slots+=tiles[2+3*tg.y];
    const uint tid=sg*32+lane, first=tg.x*32, row=first+(tid>>3);
    if (e>=512) { hy4g_zero(dst,slots,n,first,32,tid,256); return; }
    const ulong offset=ulong(a.slot[e])*76032;
    p+=offset; s+=4*offset;
    if (Gate) { up+=offset; us+=4*offset; }
    threadgroup hy4g_table table;
    threadgroup half stage[4*1536];
    hy4g_init(table,tid);
    switch (n) {
    case 1: hy4g_narrow<1,Gate>(a,p,s,up,us,x,dst,slots,table,stage,n,row,tid,lane); break;
    case 2: hy4g_narrow<2,Gate>(a,p,s,up,us,x,dst,slots,table,stage,n,row,tid,lane); break;
    case 3: hy4g_narrow<3,Gate>(a,p,s,up,us,x,dst,slots,table,stage,n,row,tid,lane); break;
    case 4: hy4g_narrow<4,Gate>(a,p,s,up,us,x,dst,slots,table,stage,n,row,tid,lane); break;
    case 5: hy4g_narrow<5,Gate>(a,p,s,up,us,x,dst,slots,table,stage,n,row,tid,lane); break;
    case 6: hy4g_narrow<6,Gate>(a,p,s,up,us,x,dst,slots,table,stage,n,row,tid,lane); break;
    case 7: hy4g_narrow<7,Gate>(a,p,s,up,us,x,dst,slots,table,stage,n,row,tid,lane); break;
    default: hy4g_narrow<8,Gate>(a,p,s,up,us,x,dst,slots,table,stage,n,row,tid,lane); break;
    }
}
typedef decltype(hy4g_few<true>) hy4g_few_t;
template [[host_name("kernel_hy4g_fewgus")]] kernel hy4g_few_t hy4g_few<true>;
template [[host_name("kernel_hy4g_fewdn")]] kernel hy4g_few_t hy4g_few<false>;

// One thread per selected pair. Four SIMD ballots per bit describe every
// bucket. Each eighth match owns its next eight slots, in input order.
// Words 0..3 are the indirect grid. The ordinary few-row list starts at 4.
kernel void kernel_hy4g_span8(constant uint4 &a [[buffer(0)]], device const int *ids [[buffer(1)]],
                             device uint *slots [[buffer(2)]], device uint *out [[buffer(3)]],
                             uint tid [[thread_position_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint bits[10][4], totals[4];
    const uint e = tid < a.x ? min(uint(ids[tid]),512u) : 1023u;
    #pragma unroll
    for (uint b=0; b<10; ++b) {
        const uint mask = simd_sum(((e >> b) & 1u) << lane);
        if (!lane) bits[b][sg] = mask;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint4 eq = uint4(~0u);
    #pragma unroll
    for (uint b=0; b<10; ++b) {
        const uint4 col = uint4(bits[b][0],bits[b][1],bits[b][2],bits[b][3]);
        eq &= ((e >> b) & 1u) ? col : ~col;
    }
    const uint low = (1u << lane) - 1u;
    uint prev = popcount(eq[sg] & low);
    for (uint i=0; i<sg; ++i) prev += popcount(eq[i]);
    const uint emit = tid < a.x && !(prev & 7u);
    uint tile = simd_prefix_exclusive_sum(emit);
    const uint count = simd_sum(emit);
    if (!lane) totals[sg] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        out[0] = 48u; // 1536 / 32
        out[1] = out[4] = totals[0]+totals[1]+totals[2]+totals[3];
        out[2] = 1u;
        out[3] = 0u;
    }
    if (!emit) return;
    for (uint i=0; i<sg; ++i) tile += totals[i];
    eq[sg] &= ~low;
    uint n = 0;
    for (uint i=sg; i<4 && n<8; ++i) {
        for (uint w=eq[i]; w && n<8; w &= w-1u)
            slots[8*tile+n++] = i*32u+ctz(w);
    }
    out[5+3*tile] = e;
    out[6+3*tile] = 8*tile;
    out[7+3*tile] = n;
}

// Group dense (token,rank) pairs in one pass through the command queue.
// Count by expert, prefix-sum once, then reuse the counts as cursors.
// Products gather and scatter by original slot. Permuting columns within
// a group never permutes a dot product or the final weighted reduction.
// Bucket 512 still owns every dropped slot, whose result must be zero.
kernel void kernel_hy4g_tiles(constant uint2 &a [[buffer(0)]],
        device const int *ids [[buffer(1)]], device uint *slots [[buffer(2)]],
        device uint *big [[buffer(3)]], device uint *few [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[513];
    threadgroup uint3 partial[17];
    if (tid<513) atomic_store_explicit(hist+tid,0u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j=tid;j<a.x;j+=544u)
        atomic_fetch_add_explicit(hist+min(uint(ids[j]),512u), 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n = tid<513 ? atomic_load_explicit(hist+tid,memory_order_relaxed) : 0u;
    const bool small = tid < 512 && n <= a.y;
    const uint nb = small ? 0u : (n+31u)/32u, nf = uint(small && n);
    uint3 start = uint3(simd_prefix_exclusive_sum(n),simd_prefix_exclusive_sum(nb),simd_prefix_exclusive_sum(nf));
    if (lane==31) partial[sg]=start+uint3(n,nb,nf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        const uint3 x=lane<17 ? partial[lane] : uint3(0);
        const uint3 before=uint3(simd_prefix_exclusive_sum(x.x),simd_prefix_exclusive_sum(x.y),simd_prefix_exclusive_sum(x.z));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane<17) partial[lane]=before;
        if (lane==17) {
            // Indirect grid (x,y,1), padding, tile count, then triples.
            big[0]=24; big[1]=big[4]=before.y; big[2]=1;
            few[0]=48; few[1]=few[4]=before.z; few[2]=1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    start+=partial[sg];
    for (uint i=0;i<n;i+=32u) {
        device uint *tile=(small ? few : big)+5+3*((small ? start.z : start.y)+(i>>5));
        tile[0]=tid; tile[1]=start.x+i; tile[2]=min(32u,n-i);
    }
    if (tid<513) atomic_store_explicit(hist+tid,start.x,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j=tid;j<a.x;j+=544u) {
        const uint e=min(uint(ids[j]),512u);
        slots[atomic_fetch_add_explicit(hist+e,1u,memory_order_relaxed)]=j;
    }
}

// Indexed prefill and split decode consume the same 16-key tiles.
// Four SIMD groups per eight heads divide K into 4*144 and V into
// 4*128. A half SIMD group owns one running softmax. Only the scale
// and P cross groups. Eight-head arithmetic uses float P, sixteen half.
template<typename T>
inline void hy4_key8(threadgroup half *dst, device const T *k, int key, uint col) {
    device const vec<T,4> *p=(device const vec<T,4> *)(k+ulong(max(key,0))*576+col);
    ((threadgroup half4 *)dst)[0]=key<0 ? half4(0) : half4(p[0]);
    ((threadgroup half4 *)dst)[1]=key<0 ? half4(0) : half4(p[1]);
}

template<uint H,typename P,bool Part,typename K>
inline void hy4_attend(device const float *q, device const K *kv,
        device const int *idx, uint first, uint start, uint end, float scale,
        device const float *sinks, device float *dst, device float *partial,
        threadgroup char *scratch, ushort tid, ushort sg, ushort lane) {
    constexpr uint nt=16*H;
    const uint group=sg>>2, j=sg&3, row=tid>>4, col=tid&15;
    const uint head=8*group+hy4u_fm(lane);
    threadgroup half *k=(threadgroup half *)scratch;
    threadgroup float *dots=(threadgroup float *)(k+16*576);
    threadgroup float *gain=dots+4*H*16, *den=gain+H;
    threadgroup P *scores=(threadgroup P *)(den+H);
    for (uint u=tid;u<H*144;u+=nt)
        ((threadgroup half4 *)k)[u]=half4(((device const float4 *)q)[u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 query[18];
    simdgroup_float8x8 out[16];
    FOR_UNROLL (ushort i=0;i<18;++i)
        simdgroup_load(query[i],k+group*8*576+j*144+8*i,576);
    FOR_UNROLL (ushort i=0;i<16;++i)
        out[i]=make_filled_simdgroup_matrix<float,8>(0.0f);
    float maximum=-INFINITY, total=0;
    for (uint b=start;b<end;b+=16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u=tid;u<16*72;u+=nt) {
            const uint s=b+u/72;
            int id=s<end ? (idx ? idx[s] : int(first+s)) : -1;
            hy4_key8(k+u*8,kv,id,(u%72)*8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 a=make_filled_simdgroup_matrix<float,8>(0.0f), c=a;
        FOR_UNROLL (ushort i=0;i<18;++i) {
            simdgroup_half8x8 ka,kc;
            simdgroup_load(ka,k+j*144+i*8,576,0,true);
            simdgroup_load(kc,k+8*576+j*144+i*8,576,0,true);
            simdgroup_multiply_accumulate(a,query[i],ka,a);
            simdgroup_multiply_accumulate(c,query[i],kc,c);
        }
        simdgroup_store(a,dots+sg*128,16);
        simdgroup_store(c,dots+sg*128+8,16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *d=dots+group*512+(tid&127);
        float s=b+col<end ? (d[0]+d[128]+d[256]+d[384])*scale : -INFINITY;
        float m=s;
        FOR_UNROLL (ushort i=8;i;i>>=1) m=max(m,simd_shuffle_xor(m,i));
        m=max(m,maximum);
        const float p=b+col<end ? exp(s-m) : 0.0f;
        scores[tid]=P(p);
        float sum=p;
        FOR_UNROLL (ushort i=8;i;i>>=1) sum+=simd_shuffle_xor(sum,i);
        if (!col) {
            const float f=exp(maximum-m);
            total=fma(total,f,sum);
            gain[row]=f;
        }
        maximum=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float f=gain[head];
        simdgroup_matrix<P,8,8> pa,pc;
        simdgroup_load(pa,scores+group*128,16);
        simdgroup_load(pc,scores+group*128+8,16);
        FOR_UNROLL (ushort i=0;i<16;++i) {
            simdgroup_half8x8 va,vc;
            simdgroup_load(va,k+j*128+8*i,576);
            simdgroup_load(vc,k+8*576+j*128+8*i,576);
            out[i].thread_elements()[0]*=f;
            out[i].thread_elements()[1]*=f;
            simdgroup_multiply_accumulate(out[i],pa,va,out[i]);
            simdgroup_multiply_accumulate(out[i],pc,vc,out[i]);
        }
    }
    if (Part) {
        if (!col) {
            partial[row*2]=max(maximum,-FLT_MAX/2);
            partial[row*2+1]=total;
        }
        FOR_UNROLL (ushort i=0;i<16;++i)
            simdgroup_store(out[i],dst+group*8*512+j*128+8*i,512);
    } else {
        // All lanes have finished reading the last tile's rescale.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!col) {
            float sink=sinks[row], m=max(maximum,sink), f=exp(maximum-m);
            gain[row]=f;
            den[row]=fma(total,f,exp(sink-m));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float f=gain[head], inv=1.0f/den[head];
        dst+=head*512+j*128+hy4u_fn(lane);
        FOR_UNROLL (ushort i=0;i<16;++i) {
            float2 v=float2(out[i].thread_elements()[0],out[i].thread_elements()[1]);
            *(device float2 *)(dst+8*i)=fma(v,float2(f),float2(0))*inv;
        }
    }
}

struct hy4_sphr_args { uint q_row_stride, out_row_stride, rows_stride; float scale; };
template<uint H,typename P,typename K>
kernel void hy4_sphr(constant hy4_sphr_args &a [[buffer(0)]],
        device const float *q [[buffer(1)]], device const char *kv [[buffer(2)]],
        device const int *idx [[buffer(3)]], device const int *cnt [[buffer(4)]],
        device const float *sinks [[buffer(5)]], device float *dst [[buffer(6)]],
        threadgroup char *sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const ulong t=tg.x, h=tg.y*H;
    hy4_attend<H,P,false>(q+t*a.q_row_stride+h*576,(device const K *)kv,
            idx+t*a.rows_stride,0,0,cnt[t],a.scale,sinks+h,dst+t*a.out_row_stride+h*512,
            nullptr,sh,tid,sg,lane);
}
typedef decltype(hy4_sphr<8,float,float>) hy4_sphr_t;
template [[host_name("kernel_hy4_sphr")]] kernel hy4_sphr_t hy4_sphr<8,float,float>;
template [[host_name("kernel_hy4_sphr_h")]] kernel hy4_sphr_t hy4_sphr<8,float,half>;
template [[host_name("kernel_hy4_sphr16")]] kernel hy4_sphr_t hy4_sphr<16,half,half>;
template [[host_name("kernel_hy4_sphr16_f32")]] kernel hy4_sphr_t hy4_sphr<16,half,float>;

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
    const uint ih0 = tg.x * 8u, block = tg.y, t = tg.z;
    uint first, nr;
    hy4_fd_range(a, rows_n, t, first, nr);
    const uint br = a.block_rows ? a.block_rows : max(16u, (((nr + 31u) / 32u) + 7u) & ~7u);
    const uint b0 = block * br, b1 = min(nr, b0 + br);
    const ulong i=((ulong)t*a.n_blocks+block)*a.n_head+ih0;
    hy4_attend<8,float,true>(q+(ulong)t*a.q_row_stride+ih0*576,kc,
            a.use_rows ? rows+(ulong)t*a.rows_stride : nullptr,first,b0,b1,a.scale,
            nullptr,po+i*512,pms+i*2,shmem,tiitg,sgitg,tiisg);
}

// Retile token rows once per prompt. The lane bits 4:2:1 matching
// hy4u_fm select one of eight rows. Bits 3 and 0 index K inside it.
// Copy codes and scales without passing through a floating point type.
kernel void kernel_hy4_gather_q4(constant uint & blocks [[buffer(0)]],
        device const uint *src [[buffer(1)]], device const ushort *scale [[buffer(2)]],
        device const uint *ids [[buffer(3)]], device uint *dst [[buffer(4)]],
        device ushort *sc [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    uint tile=i/(blocks*32u), b=(i>>5)%blocks, l=i&31u;
    uint out=tile*blocks+b, m=uint(hy4u_fm(l));
    for(uint t=0;t<4;t++) {
        uint id=ids[32*tile+8*t+m], srcblock=(id>>5)*blocks+b, r=id&7, plane=(id>>3)&3;
        uint lane=(l&9)|((r&3)<<1)|((r&4)<<2);
        uint from=srcblock*128+(plane>>1)*64+lane*2+(plane&1);
        uint to=out*128+(t>>1)*64+l*2+(t&1);
        dst[to]=src[from];
        if(!(l&9)) sc[out*32+4*m+t]=scale[srcblock*32+4*r+plane];
    }
}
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


// Direct recovery of the two window-attention tensors from the U8 files.
// The key matrix is stored as [latent,output]. Put it on the right of
// the product. The value matrix [output,latent] goes on the left. Both
// paths keep the native weight layout and finish in the FA input layout.
struct hy4_wkv_args { uint n, heads; };
template <bool Key, typename T>
inline void hy4_window_kv_block(constant hy4_wkv_args &a, device const uchar *packed,
                               device const T *cache, device half *dst,
                               threadgroup half *tile, uint3 grid, ushort lane, ushort group) {
    constexpr uint K=512, M=Key ? 192 : 256, qbytes=M*K, NB=Key ? M/32 : K/32;
    const uint first=grid.y*64, h=grid.z, tid=32*group+lane;
    const uint p32=(Key ? grid.x : grid.x-3)*2+(group>>1);
    const uint t32=(group&1)*32;
    const uint fm=hy4u_fm(lane), fn=hy4u_fn(lane);
    device const uchar *base=packed+(ulong)h*(qbytes+qbytes/16);
    device const uint4 *codes=(device const uint4 *)base;
    device const half4 *scales=(device const half4 *)(base+qbytes);
    simdgroup_float8x8 acc[4][4];
    _Pragma("clang loop unroll(full)") for (uint t=0;t<4;t++)
        _Pragma("clang loop unroll(full)") for (uint p=0;p<4;p++)
            acc[t][p]=make_filled_simdgroup_matrix<float,8>(0.0f);
    for (uint block=0; block<16; ++block) {
        threadgroup half *x=tile+(block&1)*64*36;
        _Pragma("clang loop unroll(full)") for (uint i=0;i<4;i++) {
            const uint t=(tid>>3)+16*i, j=4*(tid&7);
            const half4 v=first+t<a.n ?
                half4(*(device const vec<T,4> *)(cache+(first+t)*576+block*32+j)) : half4(0);
            // U8 packs fragment k as (k/16)*16 + (k%8)*2 + (k/8)%2.
            // V needs this permutation on its input. K undoes it on store.
            if (Key) *(threadgroup half4 *)(x+t*36+j)=v;
            else {
                const uint a0=t*36+(j&16)+((j&15)>>1);
                *(threadgroup half2 *)(x+a0)=v.xz;
                *(threadgroup half2 *)(x+a0+8)=v.yw;
            }
        }
        const uint qblock=Key ? block*NB+p32 : p32*NB+block;
        const half4 sc=scales[qblock*8+fm];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)") for (uint side=0;side<2;side++) {
            const uint4 q=codes[qblock*64+side*32+lane];
            _Pragma("clang loop unroll(full)") for (uint r=0;r<2;r++) {
                const uint line=side*2+r;
                const half4 lo=half4(as_type<char4>(q[2*r]))*sc[line];
                const half4 hi=half4(as_type<char4>(q[2*r+1]))*sc[line];
                simdgroup_half8x8 w[4];
                w[0].thread_elements()[0]=lo.x; w[0].thread_elements()[1]=lo.y;
                w[1].thread_elements()[0]=lo.z; w[1].thread_elements()[1]=lo.w;
                w[2].thread_elements()[0]=hi.x; w[2].thread_elements()[1]=hi.y;
                w[3].thread_elements()[0]=hi.z; w[3].thread_elements()[1]=hi.w;
                _Pragma("clang loop unroll(full)") for (uint t=0;t<4;t++) {
                    if (Key) {
                        simdgroup_half8x8 z;
                        simdgroup_load(z,x+(t32+t*8)*36+line*8,36);
                        _Pragma("clang loop unroll(full)") for (uint p=0;p<4;p++)
                            simdgroup_multiply_accumulate(acc[t][p],z,w[p],acc[t][p]);
                    } else {
                        _Pragma("clang loop unroll(full)") for (uint p=0;p<4;p++) {
                            simdgroup_half8x8 z;
                            simdgroup_load(z,x+(t32+t*8)*36+p*8,36,0,true);
                            simdgroup_multiply_accumulate(acc[t][line],w[p],z,acc[t][line]);
                        }
                    }
                }
            }
        }
    }
    _Pragma("clang loop unroll(full)") for (uint t=0;t<4;t++) {
        _Pragma("clang loop unroll(full)") for (uint p=0;p<4;p++) {
            const uint row=first+t32+8*t+(Key ? fm : fn);
            const uint col=p32*32+(Key ? 16*(p>>1)+2*fn+(p&1) : 8*p+fm);
            const uint at=(row*a.heads+h)*256+col, next=at+(Key ? 2 : a.heads*256);
            dst[at]=row<a.n ? half(acc[t][p].thread_elements()[0]) : half(0);
            dst[next]=(row+uint(!Key))<a.n ? half(acc[t][p].thread_elements()[1]) : half(0);
        }
    }
    if (Key && !grid.x) {
        for (uint i=tid;i<64*16;i+=128) {
            const uint row=first+i/16, j=4*(i&15);
            *(device half4 *)(dst+(row*a.heads+h)*256+192+j)=row<a.n ?
                half4(*(device const vec<T,4> *)(cache+row*576+512+j)) : half4(0);
        }
    }
}
template<typename T>
kernel void hy4_window_kv(constant hy4_wkv_args &a [[buffer(0)]],
        device const uchar *wk [[buffer(1)]], device const uchar *wv [[buffer(2)]],
        device const T *cache [[buffer(3)]], device half *kh [[buffer(4)]], device half *vh [[buffer(5)]],
        threadgroup half *tile [[threadgroup(0)]], uint3 grid [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]]) {
    if (grid.x<3) hy4_window_kv_block<true>(a,wk,cache,kh,tile,grid,lane,group);
    else hy4_window_kv_block<false>(a,wv,cache,vh,tile,grid,lane,group);
}

template [[host_name("kernel_hy4_window_kv")]] kernel decltype(hy4_window_kv<float>) hy4_window_kv<float>;
template [[host_name("kernel_hy4_window_kv16")]] kernel decltype(hy4_window_kv<half>) hy4_window_kv<half>;

// Temporary products go into the attention scratch after the router fence.
// For each request, combine only the omitted routes with matching calibration
// routes and multiply by the linear + quadratic direction kernel.
struct hy4_response_edge { uint expert; float mass; };
kernel void kernel_hy4_response_gate(constant uint &width [[buffer(0)]],
        device const float4 *input [[buffer(1)]], device const hy4_response_edge *edge [[buffer(2)]],
        device const half *route [[buffer(3)]], device float *scores [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint samples=1952;
    threadgroup float part[8];
    float n2=0;
    for (uint j=tid; j<384; j+=256) {
        const float4 x=input[row*384+j];
        n2+=dot(x,x);
    }
    const float sum=simd_sum(n2);
    if (!lane) part[group]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv=rsqrt(max(1.e-24f,simd_sum(lane<8 ? part[lane] : 0.0f)));
    for (uint j=tid; j<samples; j+=256) {
        float gate=0;
        for (uint k=0;k<width;k++) {
            const hy4_response_edge e=edge[row*width+k];
            if (e.mass>0) gate+=e.mass*float(route[e.expert*samples+j]);
        }
        const uint at=row*samples+j;
        const float c=scores[at]*inv;
        scores[at]=gate*c*(.5f+.5f*c);
    }
}

struct hy4_u8p_args { int K; int M; int N; int nb32; int x_row; int out_row; int gate; };

template<typename Q, typename A>
inline void hy4_pf64(constant A &a, device const char *W_q, device const char *W_s,
                     device const float *src1, device float *dst, threadgroup half4 *Xs,
                     uint3 tgpig, ushort tiisg, ushort sgitg, int gate) {
    const short fm = hy4u_fm(tiisg), fn = hy4u_fn(tiisg);
    const ushort tid = sgitg * 32 + tiisg;
    const int sg_m = (int)(sgitg >> 1), t_half = (int)(sgitg & 1);
    const int m_tile = (int)tgpig.x * 2 + sg_m;
    const bool m_ok = m_tile * 32 < a.M;
    const int b_base = (int)tgpig.z * 64, nb32 = a.nb32;
    const ulong base=ulong(m_tile)*nb32;
    device const half2 * s_base = (device const half2 *)((device const half4 *)W_s + (ulong)m_tile * (ulong)nb32 * 8ul + (ulong)fm) + t_half;
    const int t0=b_base+8*sgitg+fn;
    // X rows arrive as contiguous pairs in MMA order. The two 2048-half
    // banks alternate, so one barrier also protects the next reuse.
    const ulong4 xr=ulong4(min(t0,a.N-1),min(t0+1,a.N-1),min(t0+32,a.N-1),min(t0+33,a.N-1))*ulong(a.x_row)+ulong(2*fm);
    simdgroup_float8x8 acc[8][2];
    _Pragma("clang loop unroll(full)") for (int rt = 0; rt < 8; ++rt) _Pragma("clang loop unroll(full)") for (int t = 0; t < 2; ++t) acc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (int ib = 0; ib < nb32; ++ib) {
        const ulong yo = (ulong)ib * 32ul;
        threadgroup half4 *Xc=Xs+(ib&1)*512;
        _Pragma("clang loop unroll(full)") for (int r=0;r<2;r++) {
            device const float *a0=src1+xr[r*2]+yo,*a1=src1+xr[r*2+1]+yo;
            const half2 x0=half2(*(device const float2 *)a0), x1=half2(*(device const float2 *)a1);
            const half2 y0=half2(*(device const float2 *)(a0+16)), y1=half2(*(device const float2 *)(a1+16));
            Xc[tid+r*128]=half4(x0.x,x1.x,x0.y,x1.y);
            Xc[tid+r*128+256]=half4(y0.x,y1.x,y0.y,y1.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m_ok) {
            const Q q=hy4_read_q<Q>(W_q,ulong(a.K)*a.M/2,base+ib,tiisg,t_half);
            const half2 sc2 = s_base[(ulong)ib * 16ul];
            _Pragma("clang loop unroll(full)") for (int t = 0; t < 2; ++t) {
                half4 h_lo, h_hi;
                hy4_words(q, t, sc2[t], h_lo, h_hi);
                simdgroup_half8x8 ma0, ma1, ma2, ma3, mb;
                ma0.thread_elements()[0] = h_lo.x; ma0.thread_elements()[1] = h_lo.y;
                ma1.thread_elements()[0] = h_lo.z; ma1.thread_elements()[1] = h_lo.w;
                ma2.thread_elements()[0] = h_hi.x; ma2.thread_elements()[1] = h_hi.y;
                ma3.thread_elements()[0] = h_hi.z; ma3.thread_elements()[1] = h_hi.w;
                _Pragma("clang loop unroll(full)") for (int rt = 0; rt < 8; ++rt) {
                    const half4 u=Xc[rt*32+tiisg],v=Xc[256+rt*32+tiisg];
                    mb.thread_elements()[0] = u.x; mb.thread_elements()[1] = u.y; simdgroup_multiply_accumulate(acc[rt][t], ma0, mb, acc[rt][t]);
                    mb.thread_elements()[0] = u.z; mb.thread_elements()[1] = u.w; simdgroup_multiply_accumulate(acc[rt][t], ma1, mb, acc[rt][t]);
                    mb.thread_elements()[0] = v.x; mb.thread_elements()[1] = v.y; simdgroup_multiply_accumulate(acc[rt][t], ma2, mb, acc[rt][t]);
                    mb.thread_elements()[0] = v.z; mb.thread_elements()[1] = v.w; simdgroup_multiply_accumulate(acc[rt][t], ma3, mb, acc[rt][t]);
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
                if (r1_0 < a.N) hy4_q4_write(dst, (ulong)r1_0 * (ulong)a.out_row + (ulong)r0, acc[rt][t].thread_elements()[0], gate);
                if (r1_1 < a.N) hy4_q4_write(dst, (ulong)r1_1 * (ulong)a.out_row + (ulong)r0, acc[rt][t].thread_elements()[1], gate);
            }
        }
    }
}
template<typename Q>
kernel void hy4_prefill(constant hy4_u8p_args &a [[buffer(0)]],
                        device const char *codes [[buffer(1)]], device const char *scales [[buffer(2)]],
                        device const float *x [[buffer(3)]], device float *out [[buffer(4)]],
                        uint3 tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 Xs[2*512];
    hy4_pf64<Q>(a,codes,scales,x,out,Xs,tile,lane,sg,hy4_format<Q>::bits==4 ? a.gate : 0);
}
typedef decltype(hy4_prefill<uint4>) hy4_prefill_t;
template [[host_name("kernel_hy4_q8u8_pf64")]] kernel hy4_prefill_t hy4_prefill<uint4>;
template [[host_name("kernel_hy4_q4u4_pf64")]] kernel hy4_prefill_t hy4_prefill<uint2>;
template [[host_name("kernel_hy4_q6_pf64")]] kernel hy4_prefill_t hy4_prefill<hy4_q6>;

// Pack each prompt stripe once in the lane order of the MMA operand.
// One SIMD group owns 32x32. Keeping every fragment index constant avoids
// indirect thread storage. The K loop needs neither shared tiles nor barriers.
#define HY4_LANE_FOR _Pragma("clang loop unroll(full)") for
struct hy4_b_row { half4 lo,hi; };
kernel void kernel_hy4_lane_pack(constant hy4_u8p_args &a [[buffer(0)]],
        device const float *x [[buffer(1)]], device hy4_b_row *packed [[buffer(2)]],
        uint3 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint ib=group.x*4+sg;
    if (ib>=uint(a.nb32)) return;
    uint r=8*group.y+hy4u_fn(lane);
    x+=ib*32+2*hy4u_fm(lane);
    device const float *p=x+min(r,uint(a.N-1))*a.x_row, *q=x+min(r+1,uint(a.N-1))*a.x_row;
    half2 a0=half2(*(device const float2 *)p), a1=half2(*(device const float2 *)q);
    half2 b0=half2(*(device const float2 *)(p+16)), b1=half2(*(device const float2 *)(q+16));
    packed[(group.y*a.nb32+ib)*32+lane]=hy4_b_row{
            half4(a0.x,a1.x,a0.y,a1.y),half4(b0.x,b1.x,b0.y,b1.y)};
}

kernel void kernel_hy4_lane_pf(constant hy4_u8p_args &a [[buffer(0)]],
        device const char *qw [[buffer(1)]],device const char *sc [[buffer(2)]],
        device const hy4_b_row *x [[buffer(3)]],device float *y [[buffer(4)]],
        uint3 grid [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) {
    const ushort fm=hy4u_fm(lane),fn=hy4u_fn(lane);
    const uint base=grid.x*64+sg*32, start=grid.z*32, block=base/32;
    if (base>=uint(a.M)) return;
    simdgroup_float8x8 acc[4][4];
    HY4_LANE_FOR (ushort r=0;r<4;r++) HY4_LANE_FOR (ushort t=0;t<4;t++)
        acc[r][t]=make_filled_simdgroup_matrix<float,8>(0.f);
    device const half4 *scale=(device const half4 *)sc+block*a.nb32*8+fm;
    device const uint2 *codes=(device const uint2 *)qw+block*a.nb32*64+lane;
    uint last=uint(a.N-1)/8;
    _Pragma("clang loop unroll(disable)") for (int ib=0;ib<a.nb32;ib++) {
        const half4 s=scale[ib*8];
        const uint2 q0=codes[ib*64],q1=codes[ib*64+32];
        simdgroup_half8x8 m[4][4];
        HY4_LANE_FOR (ushort t=0;t<4;t++) {
            half4 v,w;
            hy4_issue(t<2?q0:q1,t&1,s[t],v,w);
            m[t][0].thread_elements()[0]=v.x; m[t][0].thread_elements()[1]=v.y;
            m[t][1].thread_elements()[0]=v.z; m[t][1].thread_elements()[1]=v.w;
            m[t][2].thread_elements()[0]=w.x; m[t][2].thread_elements()[1]=w.y;
            m[t][3].thread_elements()[0]=w.z; m[t][3].thread_elements()[1]=w.w;
        }
        HY4_LANE_FOR (ushort r=0;r<4;r++) {
            const hy4_b_row v=x[(min(start/8+r,last)*a.nb32+ib)*32+lane];
            simdgroup_half8x8 b[4];
            b[0].thread_elements()[0]=v.lo.x; b[0].thread_elements()[1]=v.lo.y;
            b[1].thread_elements()[0]=v.lo.z; b[1].thread_elements()[1]=v.lo.w;
            b[2].thread_elements()[0]=v.hi.x; b[2].thread_elements()[1]=v.hi.y;
            b[3].thread_elements()[0]=v.hi.z; b[3].thread_elements()[1]=v.hi.w;
            HY4_LANE_FOR (ushort l=0;l<4;l++) HY4_LANE_FOR (ushort t=0;t<4;t++)
                simdgroup_multiply_accumulate(acc[r][t],m[t][l],b[l],acc[r][t]);
        }
    }
    HY4_LANE_FOR (ushort r=0;r<4;r++) HY4_LANE_FOR (ushort h=0;h<2;h++) {
        uint row=start+8*r+fn+h;
        if (row>=uint(a.N)) continue;
        HY4_LANE_FOR (ushort t=0;t<4;t++)
            hy4_q4_write(y,ulong(row)*a.out_row+base+fm+8*t,acc[r][t].thread_elements()[h],a.gate);
    }
}
#undef HY4_LANE_FOR

struct hy4_u8ph_args { int K; int M; int N; int nb32; int x_row; int out_row; int gz; int pad; ulong head_bytes; ulong x_head; ulong out_head; };
kernel void kernel_hy4_q8u8_pf64h(constant hy4_u8ph_args & a [[buffer(0)]], device const char * W_q0 [[buffer(1)]], device const char * W_s0 [[buffer(2)]],
                                  device const float * src10 [[buffer(3)]], device float * dst0 [[buffer(4)]],
                                  uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                                  ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint hh = tgpig.z / (uint)a.gz, bt = tgpig.z - hh * (uint)a.gz;
    device const char * W_q = W_q0 + (ulong)hh * a.head_bytes;
    device const char * W_s = W_s0 + (ulong)hh * a.head_bytes;
    device const float * src1 = src10 + (ulong)hh * a.x_head;
    device float * dst = dst0 + (ulong)hh * a.out_head;
    tgpig.z=bt;
    threadgroup half4 Xs[2*512];
    hy4_pf64<uint4>(a,W_q,W_s,src1,dst,Xs,tgpig,tiisg,sgitg,0);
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

// Power-of-two halving in exactly the scalar tree order. After 32
// partials remain, every SIMD group can finish without a shared write.
template<typename T>
inline T hy4_halving_sum(T v, threadgroup T *red, uint tid, uint nt) {
    red[tid]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s=nt>>1;s>=32;s>>=1) {
        if (tid<s) red[tid]+=red[tid+s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    T x=red[tid&31];
    FOR_UNROLL (ushort s=16;s;s>>=1) x+=simd_shuffle_xor(x,s);
    return x;
}

// Hy4's n-gram (engram) mix into the HC streams, one threadgroup a stream (hy4.c engram(), after the lookups, the
// per-row norms and the kv projection with its bias): xn = rmsnorm(x_i), kn = rmsnorm(kv_i) (eps 1.19e-7, no weight);
// dot = sum(xn kn gate_i) / sqrt(n); gate = sigmoid(sign(dot) sqrt(max(|dot|, 1e-6))); x_i += vn (gate + hc_scale_i),
// where vn is the value slice already normed and scaled by pre_gamma.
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
    float2 ss=hy4_halving_sum(float2(sx,sk),(threadgroup float2 *)red,tid,nt);
    float rx=1.0f/sqrt(ss.x/float(n)+a.eps), rk=1.0f/sqrt(ss.y/float(n)+a.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float d = 0.0f;
    for (uint j = tid; j < n; j += nt) d += (xi[j] * rx) * (ki[j] * rk) * gatew[(ulong)i * n + j];
    const float dot=hy4_halving_sum(d,red,tid,nt)/sqrt(float(n));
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
    const float ss=hy4_halving_sum(pooled*pooled,red,tid,nt);
    const float inv=1.0f/sqrt(ss/float(a.in_dim)+a.eps);
    if (tid < a.in_dim) out[tid] = pooled * inv * normw[tid];
}


// At narrow widths use all 32 lanes on live columns. Each lane
// contracts eight code/activation pairs for four outputs. Q4/Q8 share
// MMA operand rounding. Q6 scales the completed dots as before.
template<typename Q,int NB>
kernel void hy4_narrow(constant hy4_u8_args &a [[buffer(0)]],
        device const char *codes [[buffer(1)]], device const half4 *scales [[buffer(2)]],
        device const float *x [[buffer(3)]], device float *dst [[buffer(4)]],
        threadgroup float *red [[threadgroup(0)]],
        uint3 g [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr bool q4=hy4_format<Q>::bits==4;
    const uint tile=g.x+(q4 && g.x*32+1024>=uint(a.ne0) ? uint(a.M-a.ne0)/32 : 0);
    const ulong off=ulong(g.z)*a.w_head_bytes;
    codes+=off;
    scales+=off/sizeof(half4);
    x+=ulong(g.z)*a.x_head;
    dst+=ulong(g.z)*a.dst_head;
    const short NSG=a.nsg, fm=hy4u_fm(tiisg), fn=hy4u_fn(tiisg);
    const int n=a.K/32, count=(n+NSG-1)/NSG;
    float4 acc[NB];
    for (int b=0;b<NB;b++) acc[b]=float4(0);
    for (int ib=sgitg*count; ib<min(n,(sgitg+1)*count); ++ib) {
        const ulong block=ulong(tile)*n+ib;
        constexpr bool q6=hy4_format<Q>::bits==6;
        const half4 sc=scales[8*block+fm];
        half4 lo[4],hi[4];
        for (int side=0; side<2; ++side) {
            const Q q=hy4_read_q<Q>(codes,ulong(a.K)*a.M/2,block,tiisg,side);
            for (int t=0;t<2;t++) {
                const int r=2*side+t;
                hy4_words(q,t,q6 ? 1.0h : sc[r],lo[r],hi[r]);
            }
        }
        #pragma unroll
        for (int b=0;b<NB;b++) {
            device const float4 *p=(device const float4 *)(x+ulong(b)*a.nb11_elems+ib*32+2*fn);
            const float4 x0=q6 ? p[0].xzyw : float4(half4(p[0].xzyw));
            const float4 x1=q6 ? p[4].xzyw : float4(half4(p[4].xzyw));
            #pragma unroll
            for (int t=0;t<4;t++)
                acc[b][t]+=(dot(float4(lo[t]),x0)+dot(float4(hi[t]),x1))*(q6 ? float(sc[t]) : 1.0f);
        }
    }
    for (int b=0;b<NB;b++) {
        acc[b]+=simd_shuffle_xor(acc[b],1);
        acc[b]+=simd_shuffle_xor(acc[b],8);
        if (fn==0) for (int t=0;t<4;t++) red[(b*NSG+sgitg)*32+t*8+fm]=acc[b][t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int b=sgitg;b<NB;b+=NSG) {
        float sum=0;
        for (short sg=0;sg<NSG;sg++) sum+=red[(b*NSG+sg)*32+tiisg];
        hy4_q4_write(dst,ulong(b)*a.ne0+g.x*32+tiisg,sum,q4 && a.pad_);
    }
}
typedef decltype(hy4_narrow<hy4_q6,1>) hy4_mv_t;
template [[host_name("kernel_hy4_q6p_1")]] kernel hy4_mv_t hy4_narrow<hy4_q6,1>;
template [[host_name("kernel_hy4_q6p_2")]] kernel hy4_mv_t hy4_narrow<hy4_q6,2>;
template [[host_name("kernel_hy4_q6p_3")]] kernel hy4_mv_t hy4_narrow<hy4_q6,3>;
template [[host_name("kernel_hy4_q6p_4")]] kernel hy4_mv_t hy4_narrow<hy4_q6,4>;
template [[host_name("kernel_hy4_q4p_1")]] kernel hy4_mv_t hy4_narrow<uint2,1>;
template [[host_name("kernel_hy4_q4p_2")]] kernel hy4_mv_t hy4_narrow<uint2,2>;
template [[host_name("kernel_hy4_q4p_3")]] kernel hy4_mv_t hy4_narrow<uint2,3>;
template [[host_name("kernel_hy4_q4p_4")]] kernel hy4_mv_t hy4_narrow<uint2,4>;
template [[host_name("kernel_hy4_q8p_1")]] kernel hy4_mv_t hy4_narrow<uint4,1>;
template [[host_name("kernel_hy4_q8p_2")]] kernel hy4_mv_t hy4_narrow<uint4,2>;
template [[host_name("kernel_hy4_q8p_3")]] kernel hy4_mv_t hy4_narrow<uint4,3>;
template [[host_name("kernel_hy4_q8p_4")]] kernel hy4_mv_t hy4_narrow<uint4,4>;


// Max is stable by original column, including equal signed zeroes.
// Reading the winning value once also preserves its exact representation.
inline uint hy4_winner(device const float *x, uint n, uint tid, uint nt,
                       threadgroup float *values, threadgroup uint *ids) {
    const uint lane=tid&31, sg=tid>>5;
    float best=-INFINITY;
    uint id=0xffffffffu;
    for (uint i=tid;i<n;i+=nt) {
        float v=x[i];
        if ((as_type<uint>(v)&0x7fffffffu)>0x7f800000u) continue;
        if (v>best || (v==best && id==0xffffffffu)) { best=v; id=i; }
    }
    float mx=simd_max(best);
    uint winner=simd_min(best==mx ? id : 0xffffffffu);
    if (!lane) { values[sg]=mx; ids[sg]=winner; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        float v=lane*32<nt ? values[lane] : -INFINITY;
        uint col=lane*32<nt ? ids[lane] : 0xffffffffu;
        float top=simd_max(v);
        uint i=simd_min(v==top ? col : 0xffffffffu);
        // The scalar comparison starts at column zero. A leading NaN
        // cannot be displaced. Test bits so fast math cannot erase this.
        return (as_type<uint>(x[0])&0x7fffffffu)>0x7f800000u || i>=n ? 0 : i;
    }
    return 0;
}

struct hy4_argmax_args { uint n, use_map, slot, pad; };
kernel void kernel_hy4_argmax_map(constant hy4_argmax_args &a [[buffer(0)]],
        device const float *x [[buffer(1)]], device const int *map [[buffer(2)]],
        device int *ids [[buffer(3)]], device int *pick [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float v[32];
    threadgroup uint idx[32];
    uint i=hy4_winner(x,a.n,tid,nt,v,idx);
    if (!tid) {
        ids[0]=a.use_map ? map[i] : int(i);
        pick[a.slot]=int(i);
    }
}

kernel void kernel_hy4_row_argmax(constant uint2 &a [[buffer(0)]],
        device const float *x [[buffer(1)]], device uint *out [[buffer(2)]],
        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
        uint nt [[threads_per_threadgroup]]) {
    threadgroup float v[32];
    threadgroup uint idx[32];
    x+=(ulong)row*a.x;
    uint i=hy4_winner(x,a.x,tid,nt,v,idx);
    if (!tid) {
        out+=(ulong)row*a.y;
        out[0]=i;
        if (a.y==2) out[1]=as_type<uint>(x[i]);
    }
}

// Indexed MLA. Hy4's 32 heads share the same 576 keys and the first
// 512 columns are also the values. Convert the selected rows to half
// in the consuming tile. No gathered cache or identity index buffer.
struct hy4_fa2p_args { uint ks, stride; float scale; };

// Q @ K' and P @ V each emit a 32x64 block, 16 columns per SIMD group.
// On entry A is either the query or the softmax result. B is always KV.
template<bool QK, typename T>
kernel void hy4_fa2p_product(
        constant hy4_fa2p_args &a [[buffer(0)]], device float *x [[buffer(1)]],
        device const char *cache [[buffer(2)]], device const uint *counts [[buffer(3)]],
        device const int *idx [[buffer(4)]], device half *scores [[buffer(5)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint SA=40, SB=QK ? 40 : 72;
    threadgroup half sa[32*SA], sb[(QK ? 64 : 32)*SB];
    const uint first=tg.x*64, cnt=counts[tg.y], steps=QK ? 576 : cnt;
    if (QK && first>=cnt) return;
    idx+=ulong(tg.y)*a.stride;
    scores+=ulong(tg.y)*32*a.ks;
    x+=ulong(tg.y)*32*(QK ? 576 : 512);
    device const T *kv=(device const T *)cache;
    int keys[2];
    if (QK) {
        uint k=first+(tid>>2);
        keys[0]=k<cnt ? idx[k] : -1;
        keys[1]=k+32<cnt ? idx[k+32] : -1;
    }
    simdgroup_float8x8 acc[4][2];
    FOR_UNROLL (short i=0;i<4;++i)
        FOR_UNROLL (short j=0;j<2;++j) acc[i][j]=make_filled_simdgroup_matrix<float,8>(0.0f);
    for (uint b=0;b<steps;b+=32) {
        if (QK) {
            FOR_UNROLL (short j=0;j<2;++j) {
                const uint h=(tid>>3)+16*j, c=(tid&7)*4;
                *(threadgroup half4 *)(sa+h*SA+c)=half4(*(device const float4 *)(x+h*576+b+c));
                const uint r=(tid>>2)+32*j, d=(tid&3)*8;
                hy4_key8(sb+r*SB+d,kv,keys[j],b+d);
            }
        } else {
            const uint h=tid>>2, c=(tid&3)*8;
            *(threadgroup uint4 *)(sa+h*SA+c)=*(device const uint4 *)(scores+h*a.ks+b+c);
            FOR_UNROLL (short j=0;j<2;++j) {
                const uint r=(tid>>3)+16*j, d=(tid&7)*8;
                hy4_key8(sb+r*SB+d,kv,b+r<cnt ? idx[b+r] : -1,first+d);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kk=0;kk<32;kk+=8) {
            simdgroup_half8x8 ma[4], mb[2];
            FOR_UNROLL (short i=0;i<4;++i) simdgroup_load(ma[i],sa+i*8*SA+kk,SA);
            FOR_UNROLL (short j=0;j<2;++j) {
                uint col=sg*16+j*8;
                simdgroup_load(mb[j],sb+(QK ? col*SB+kk : kk*SB+col),SB,0,QK);
            }
            FOR_UNROLL (short i=0;i<4;++i)
                FOR_UNROLL (short j=0;j<2;++j)
                    simdgroup_multiply_accumulate(acc[i][j],ma[i],mb[j],acc[i][j]);
        }
        if (b+32<steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    FOR_UNROLL (short i=0;i<4;++i) {
        FOR_UNROLL (short j=0;j<2;++j) {
            const uint col=first+sg*16+j*8;
            if (QK) {
                uint row=i*8+hy4u_fm(lane), c=col+hy4u_fn(lane);
                FOR_UNROLL (short k=0;k<2;++k) {
                    float v=acc[i][j].thread_elements()[k]*a.scale;
                    if (c+k<cnt) scores[row*a.ks+c+k]=half(max(v,-65000.0f));
                }
            } else simdgroup_store(acc[i][j],x+i*8*512+col,512);
        }
    }
}
typedef decltype(hy4_fa2p_product<true,half>) hy4_fa2p_t;
template [[host_name("kernel_hy4_fa2p_qk")]] kernel hy4_fa2p_t hy4_fa2p_product<true,half>;
template [[host_name("kernel_hy4_fa2p_pv")]] kernel hy4_fa2p_t hy4_fa2p_product<false,half>;
template [[host_name("kernel_hy4_fa2p_qk32")]] kernel hy4_fa2p_t hy4_fa2p_product<true,float>;
template [[host_name("kernel_hy4_fa2p_pv32")]] kernel hy4_fa2p_t hy4_fa2p_product<false,float>;

kernel void kernel_hy4_fa2p_softmax(constant hy4_fa2p_args &a [[buffer(0)]],
        device const float *sinks [[buffer(1)]], device const uint *counts [[buffer(2)]],
        device half *scores [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint h=tg.x*4+sg, n=counts[tg.y];
    device half *row=scores+(ulong(tg.y)*32+h)*a.ks;
    float mx=-INFINITY;
    for (uint i=lane;i<n;i+=32) mx=max(mx,float(row[i]));
    mx=max(simd_max(mx),sinks[h]);
    float sum=0;
    for (uint i=lane;i<n;i+=32) sum+=exp(float(row[i])-mx);
    sum=simd_sum(sum)+exp(sinks[h]-mx);
    const float inv=1.0f/sum;
    // Pad just the last partial MMA block. K values beyond n are never fetched.
    for (uint i=lane;i<((n+31)&~31u);i+=32)
        row[i]=i<n ? half(exp(float(row[i])-mx)*inv) : half(0);
}

// ---- llms 12-09 HY4_COPY_COMPUTE (apply_cpcompute.py): a tensor copy of 16-byte units as a compute dispatch, so a copy stays inside the batch's compute
// encoder instead of a blit pass between two compute passes (a verify had ~42 key-store blits, one a layer)
kernel void kernel_hy4_copy_u4(constant uint & n4 [[buffer(0)]], device const uint4 * src [[buffer(1)]], device uint4 * dst [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid < n4) dst[gid] = src[gid];
}

// Recurrent core 24..35. Each stream is normalized separately. The trained
// 128-wide adapter consumes [previous / rms(previous), anchor / rms(anchor)].
// All input and output rows stay on the command queue. One pair of factors
// per stream follows the joined vectors. Erasing the state retains the
// anchor-only path for the equal-work control.
kernel void kernel_hy4_recur_join(constant uint2 &cfg [[buffer(0)]],
        device const float4 *a [[buffer(1)]], device const float4 *s [[buffer(2)]],
        device float4 *pair [[buffer(3)]], device float2 *scale [[buffer(4)]],
        uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {
    threadgroup float2 totals[8];
    float2 sum = 0;
    const uint off=row*768;
    for(uint k=t;k<768;k+=256) {
        const float4 x=a[off+k], y=s[off+k];
        sum += float2(dot(x,x), dot(y,y));
    }
    sum=simd_sum(sum);
    if (lane==0) totals[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 ms=simd_sum(lane<8 ? totals[lane] : float2(0.0f))*(1.0f/3072.0f);
    const float2 r=sqrt(ms+1.e-6f);
    if(!t) scale[row]=float2(r.x,cfg.y ? 0.f : r.x*rsqrt(ms.y/(ms.y+1.e-6f)+1.e-6f));
    for(uint k=t;k<768;k+=256) {
        pair[row*1536+k]=cfg.y ? float4(0.f) : s[off+k]/r.y;
        pair[row*1536+k+768]=a[off+k]/r.x;
    }
}
kernel void kernel_hy4_recur_down(constant uint2 &cfg [[buffer(0)]],
        device const float4 *w [[buffer(1)]], device const float4 *x [[buffer(2)]],
        device float *h [[buffer(3)]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint2 tid [[threadgroup_position_in_grid]]) {
    const uint j=tid.x*4+sg, i=tid.y;
    float4 sum=0;
    for (uint k=lane;k<1536;k+=32) sum=fma(w[6144+j*1536+k],x[i*1536+k],sum);
    const float v=simd_sum(dot(sum,float4(1.f)));
    if(!lane) h[128*i+j]=v;
}
kernel void kernel_hy4_recur_up(constant uint2 &cfg [[buffer(0)]],
        device const float *w [[buffer(1)]], device const float *a [[buffer(2)]],
        device const float *pair [[buffer(3)]], device const float2 *scale [[buffer(4)]],
        device const float4 *h [[buffer(5)]], device float *x [[buffer(6)]],
        uint2 tid [[thread_position_in_grid]]) {
    const uint j=tid.x, i=tid.y, k=i*3072+j, l=(i%4)*3072+j;
    device const float4 *B=(device const float4 *)(w+24576+6144*128+j*128);
    float4 sum=0;
    for (uint q=0;q<32;q++) sum=fma(B[q],h[32*i+q],sum);
    const float prev=cfg.y ? 0.f : w[l]*(pair[i*6144+j]*scale[i].y-a[k]);
    x[k]=a[k]+prev+(scale[i].x*w[l+12288])*dot(sum,float4(1.f));
}
// W_out is common and linear. Combine normalized rows before projecting,
// leaving the actual adapted hidden state untouched for the MTP drafter.
kernel void kernel_hy4_recur_mix(constant float &weight [[buffer(0)]],
        device const float4 *base [[buffer(1)]], device const float4 *loop [[buffer(2)]],
        device const float4 *once [[buffer(3)]], device float4 *out [[buffer(4)]],
        uint idx [[thread_position_in_grid]]) {
    out[idx]=fma(weight,loop[idx]-base[idx],once[idx]);
}
