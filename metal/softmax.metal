// No mask, extra key, bias or stride is passed by compressor pooling.
inline float ds4_row_max(float x) { return x; }
inline float ds4_row_max(float4 x) { return max(max(x.x,x.y),max(x.z,x.w)); }
inline float ds4_row_sum(float x) { return x; }
inline float ds4_row_sum(float4 x) { return x.x+x.y+x.z+x.w; }

template<typename T>
kernel void ds4_softmax(constant uint &cols, device const T *src, device T *dst,
        uint2 row [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
        uint tid [[thread_index_in_threadgroup]], uint2 threads [[threads_per_threadgroup]]) {
    const uint nt=threads.x;
    const ulong off=((ulong)row.y*grid.x+row.x)*cols;
    src+=off;
    dst+=off;
    threadgroup float partial[16];
    T hi=T(-INFINITY);
    for (uint i=tid;i<cols;i+=nt) hi=fmax(hi,src[i]);
    float peak=simd_max(ds4_row_max(hi));
    if (nt>32) {
        uint lane=tid%32;
        if (!lane) partial[tid/32]=peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        peak=simd_max(lane<nt/32 ? partial[lane] : -INFINITY);
    }
    T total=T(0.0f);
    for (uint i=tid;i<cols;i+=nt) {
        const T v=exp(src[i]-peak);
        total+=v;
        dst[i]=v;
    }
    const float inv=1.0f/ds4_row_total(ds4_row_sum(total),partial+8,tid,nt);
    for (uint i=tid;i<cols;i+=nt) dst[i]*=inv;
}

template [[host_name("kernel_soft_max_f32")]] kernel decltype(ds4_softmax<float>) ds4_softmax<float>;
template [[host_name("kernel_soft_max_f32_4")]] kernel decltype(ds4_softmax<float4>) ds4_softmax<float4>;
