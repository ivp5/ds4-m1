// Each pass covers its exact rectangular grid. Packed vectors allow subviews.
kernel void kernel_fill_half(constant float2 &a, device half *dst, uint i [[thread_position_in_grid]]) {
    dst[i]=half(a.x);
}

kernel void kernel_fill4(constant float2 &a, device packed_float4 *dst,
        uint2 p [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {
    dst[(ulong)p.y*n.x+p.x]=float4(a.x);
}

kernel void kernel_clamp(constant float2 &a, device float *dst, device const float *src,
        uint2 p [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {
    const ulong i=(ulong)p.y*n.x+p.x;
    dst[i]=clamp(src[i],a.x,a.y);
}

kernel void kernel_silu4(constant float2 &a, device packed_float4 *dst, device const packed_float4 *src,
        uint2 p [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {
    const ulong i=(ulong)p.y*n.x+p.x;
    const float4 x=src[i];
    dst[i]=x/(1+exp(-x));
}

kernel void kernel_dsv4_softplus_sqrt_f32_4(constant float2 &a, device packed_float4 *dst,
        device const packed_float4 *src, uint2 p [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {
    const ulong i=(ulong)p.y*n.x+p.x;
    const float4 x=src[i];
    const float4 ex = exp(x);
    const float4 em = min(ex, 0.03125f);
    const float4 poly = em*(1.0f - em*(0.5f - em*(1.0f/3.0f - 0.25f*em)));
    const float4 sp = select(select(log(1.0f + ex), poly, ex < 0.03125f), x, x > 20.0f);
    dst[i]=sqrt(sp);
}
