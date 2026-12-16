// Broadcast one source coordinate to all streams of the same token.
kernel void kernel_repeat_f32(constant uint2 &a, device const float *rows,
        device float *out, uint2 p [[thread_position_in_grid]]) {
    const ulong base=(ulong)p.y*a.x;
    const float value=rows[base+p.x];
    for (uint c=0;c<a.y;c++) out[base*a.y+(ulong)c*a.x+p.x]=value;
}
