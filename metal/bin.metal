struct ds4_metal_args_bin { uint width, rows, rhs_stride; };
struct ds4_metal_args_add3 { uint n; };
constant short FC_bin_op [[function_constant(FC_BIN)]];
constant bool FC_bin_scalar [[function_constant(FC_BIN + 3)]];

// Both vectors have contiguous rows. A zero RHS stride reuses one row or scalar.
kernel void kernel_bin_fuse_f32_f32_f32(
        constant ds4_metal_args_bin &a, device const float *x, device const float *y,
        device float *out, uint row [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    y += (ulong)row*a.rhs_stride;
    for (uint j=lane; j<a.width; j+=nt) {
        ulong i=(ulong)row*a.width+j;
        float v=y[FC_bin_scalar ? 0u : j];
        out[i]=FC_bin_op==0 ? x[i]+v : x[i]*v;
    }
}

kernel void kernel_add2_f32(
        constant ds4_metal_args_add3 &args,
        device const float *a,
        device const float *b,
        device float *out,
        uint i [[thread_position_in_grid]]) {
    if (i >= args.n) return;
    out[i] = a[i] + b[i];
}

kernel void kernel_add3_f32(
        constant ds4_metal_args_add3 &args,
        device const float *a,
        device const float *b,
        device const float *c,
        device float *out,
        uint i [[thread_position_in_grid]]) {
    if (i >= args.n) return;
    out[i] = a[i] + b[i] + c[i];
}
