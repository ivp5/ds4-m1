// Preserve lane order in the compressor and batched router. For widths
// above 32 the launch rounds up to a complete last group.
inline float ds4_row_total(float x, threadgroup float *part, uint tid, uint nt) {
    float z=simd_sum(x);
    if (nt<=32) return z;
    uint lane=tid%32;
    if (lane==0) part[tid/32]=z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(lane<nt/32 ? part[lane] : 0.0f);
}

kernel void kernel_sum_rows_f32_f32(constant uint &width, device const float *src, device float *dst,
        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
        uint nt [[threads_per_threadgroup]]) {
    threadgroup float part[32];
    src+=(ulong)row*width;
    float v=0;
    for (uint j=tid;j<width;j+=nt) v+=src[j];
    const float total=ds4_row_total(v,part,tid,nt);
    if (tid==0) dst[row]=total;
}

struct ds4_selection { uint width,k; float scale; };
kernel void kernel_dsv4_router_weights_batch(constant ds4_selection &a,
        device const float *probs, device const int *ids, device float *weights,
        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
        uint nt [[threads_per_threadgroup]]) {
    threadgroup float part[32];
    probs+=(ulong)row*a.width;
    ids+=(ulong)row*a.k;
    weights+=(ulong)row*a.k;
    const float first=tid<a.k ? probs[ids[tid]] : 0.0f;
    float v=first;
    for (uint j=tid+nt;j<a.k;j+=nt) v+=probs[ids[j]];
    const float sum=max(ds4_row_total(v,part,tid,nt),6.103515625e-5f);
    for (uint j=tid;j<a.k;j+=nt) {
        volatile float q=(j==tid ? first : probs[ids[j]])/sum;
        weights[j]=q*a.scale;
    }
}
