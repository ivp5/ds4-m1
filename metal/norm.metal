// Strides count float4 vectors. All weight rows are broadcast and
// every head is just another contiguous row.
struct ds4_metal_args_norm {
    uint n;
    float eps;
    ulong in_stride, out_stride;
};

// One SIMD reduction, then at most 32 group partials. A short last
// SIMD group may have fewer lanes than partials. Only in this case
// does the first group publish the final sum for its peers.
static inline float ds4_rms_sum(float s, threadgroup float *part, uint tid, uint threads) {
    s=simd_sum(s);
    if (threads<=32) return s;
    const uint sg=tid/32, lane=tid%32, groups=(threads+31)/32;
    if (!lane) part[sg]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (threads%32 && threads%32<groups) {
        if (!sg) {
            const float total=simd_sum(lane<groups ? part[lane] : 0.f);
            if (!lane) part[0]=total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return part[0];
    }
    return simd_sum(lane<groups ? part[lane] : 0.f);
}

// Keep the first vector in registers. Widths through 4096 have no spill
// to a second walk. For longer rows the residual is already available.
template<bool add=false>
static inline float ds4_rms_factor(device const float4 *x, device const float4 *b,
        device float4 *res, uint n, float eps, threadgroup float *part,
        uint tid, uint threads, thread float4 &first, bool qkv=false) {
    float s=0;
    for (uint j=tid;j<n/4;j+=threads) {
        float4 v=x[j];
        if (add) { v+=b[j]; res[j]=v; }
        if (j==tid) first=v;
        s+=dot(v,v);
    }
    const float d=ds4_rms_sum(s,part,tid,threads)/float(n)+eps;
#ifndef DS4_METAL_NORM_RSQRT_DISABLE
    if (qkv) return rsqrt(d);
#endif
    return 1.f/sqrt(d);
}

template<bool weighted, bool bf16=false>
static inline void ds4_rms_row(device const float4 *x, device const float4 *w, device float4 *y,
        uint n, float eps, threadgroup float *part, uint tid, uint threads, bool qkv=false) {
    float4 first=0;
    const float scale=ds4_rms_factor(x,nullptr,nullptr,n,eps,part,tid,threads,first,qkv);
    for (uint j=tid;j<n/4;j+=threads) {
        float4 v=(j==tid ? first : x[j])*scale;
        if (weighted) v*=w[j];
        y[j]=bf16 ? ds4_bf16_round(v) : v;
    }
}

kernel void kernel_rms_norm_f32_4(
        constant ds4_metal_args_norm &a, device const float4 *x, device float4 *y,
        threadgroup float *part [[threadgroup(0)]], uint r [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    ds4_rms_row<false>(x+r*a.in_stride,nullptr,y+r*a.out_stride,a.n,a.eps,part,tid,threads);
}

template<bool bf16>
kernel void ds4_rms_weight(constant ds4_metal_args_norm &a, device const float4 *x,
        device const float4 *w, device float4 *y, threadgroup float *part [[threadgroup(0)]],
        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
        uint threads [[threads_per_threadgroup]]) {
    ds4_rms_row<true,bf16>(x+r*a.in_stride,w,y+r*a.out_stride,a.n,a.eps,part,tid,threads);
}
typedef decltype(ds4_rms_weight<false>) ds4_rms_weight_t;
template [[host_name("kernel_rms_norm_mul_f32_4")]] kernel ds4_rms_weight_t ds4_rms_weight<false>;
template [[host_name("kernel_rms_norm_mul_f32_4_bf16")]] kernel ds4_rms_weight_t ds4_rms_weight<true>;

kernel void kernel_add_rms_norm_mul_f32_4(
        constant ds4_metal_args_norm &a, device const float4 *x, device const float4 *b,
        device const float4 *w, device float4 *res, device float4 *y,
        threadgroup float *part [[threadgroup(0)]], uint r [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    res+=r*a.out_stride;
    y+=r*a.out_stride;
    float4 first=0;
    const float scale=ds4_rms_factor<true>(x+r*a.in_stride,b+r*a.in_stride,res,a.n,a.eps,part,tid,threads,first);
    for (uint j=tid;j<a.n/4;j+=threads) y[j]=((j==tid ? first : res[j])*scale)*w[j];
}

kernel void kernel_rms_norm_scale_f32_4(
        constant ds4_metal_args_norm &a, device const float4 *x, device float *out,
        threadgroup float *part [[threadgroup(0)]], uint r [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    float4 first=0;
    const float scale=ds4_rms_factor(x+r*a.in_stride,nullptr,nullptr,a.n,a.eps,part,tid,threads,first);
    if (!tid) out[r]=scale;
}

struct ds4_metal_args_qkv_rms_norm {
    uint q_n, kv_n;
    float eps;
    uint joined, kv_only;
};

kernel void kernel_dsv4_qkv_rms_norm_f32_4(
        constant ds4_metal_args_qkv_rms_norm &a,
        device const float4 *x, device const float4 *w, device float4 *y,
        device const float4 *v, device const float4 *u, device float4 *z,
        threadgroup float *part [[threadgroup(0)]], uint2 row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]], uint2 size [[threads_per_threadgroup]]) {
    const uint threads=size.x;
    const uint n=row.y ? a.kv_n : a.q_n;
    const ulong offset=ulong(row.x)*(n/4);
    ds4_rms_row<true>((row.y ? v : x)+offset,row.y ? u : w,(row.y ? z : y)+offset*(1+a.joined),
                      n,a.eps,part,tid,threads,!a.joined);
}

// Single row, with deferred KV work using the very same finalizer.
// Prefix blocks and the rotary tail each have one owning SIMD group.
kernel void kernel_dsv4_qkv_rms_norm_kv_rope_fp8_store_f32(
        constant ds4_metal_args_qkv_rms_norm &a,
        constant ds4_metal_args_dsv4_rope_affine_pair &rope,
        constant uint &raw_row,
        device const float4 *x, device const float4 *w, device float4 *y,
        device const float4 *v, device const float4 *u, device float4 *z,
        device float *raw,
        threadgroup float *part [[threadgroup(0)]], uint2 row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]], uint2 size [[threads_per_threadgroup]]) {
    const uint threads=size.x;
    if (!a.kv_only && !row.y) {
        ds4_rms_row<true>(x,w,y,a.q_n,a.eps,part,tid,threads,true);
        return;
    }
    ds4_rms_row<true>(v,u,z,a.kv_n,a.eps,part,tid,threads,true);
    threadgroup_barrier(mem_flags::mem_device);
    const uint end=a.kv_n-rope.n_dims;
    if (tid/32>=threads/32) return;
    for (uint block=tid/32;block<=(end+63)/64;block+=threads/32)
        ds4_kv_finish_block(rope,(device float *)z,raw,raw_row,block,tid%32);
}
