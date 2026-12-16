// Write every slot once. A short first group at ratio four lives in the second half.
struct ds4_prefill_state_args { uint width, ratio, phase, first, live, half_ape; };
kernel void kernel_dsv4_prefill_state(constant ds4_prefill_state_args &a,
        device const float *kv, device const float *sc, device const char *ape,
        device float *state, device float *scores, uint2 p [[thread_position_in_grid]]) {
    const ulong dst = (ulong)p.y*a.width+p.x;
    const uint j = p.y-a.first;
    float v=0.0f, s=as_type<float>(0xff800000u);
    if (j<a.live) {
        const ulong src = (ulong)j*a.width+p.x;
        const ulong k = ((a.phase+(ulong)j)%a.ratio)*a.width+p.x;
        v = kv[src];
        s = sc[src]+(a.half_ape ? float(((device const half *)ape)[k]) : ((device const float *)ape)[k]);
    }
    state[dst]=v;
    scores[dst]=s;
}
