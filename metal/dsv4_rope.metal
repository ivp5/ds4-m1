struct ds4_metal_args_dsv4_rope_affine_pair {
    uint64_t row_bytes;
    uint64_t token_bytes;
    int32_t head_dim;
    int32_t n_dims;
    int32_t n_ctx_orig;
    int32_t inverse;
    uint32_t pos0;
    uint32_t pos_step;
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
};

struct ds4_metal_args_dsv4_head_norm_rope {
    int32_t n_head;
    int32_t head_dim;
    int32_t head_dim4;
    int32_t n_dims;
    int32_t n_ctx_orig;
    int32_t pos0;
    int32_t inverse;
    float eps;
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
};

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
static void rope_yarn(
    float theta_extrap, float freq_scale, float corr_dims[2], int i0, float ext_factor, float mscale,
    thread float * cos_theta, thread float * sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * log(1.0f / freq_scale);
    }
    *cos_theta = cos(theta) * mscale;
    *sin_theta = sin(theta) * mscale;
}

// Apparently solving `n_rot = 2pi * x * base^((2 * max_pos_emb) / n_dims)` for x, we get
// `corr_fac(n_rot) = n_dims * log(max_pos_emb / (n_rot * 2pi)) / (2 * log(base))`
static float rope_yarn_corr_factor(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * log(n_ctx_orig / (n_rot * 2 * M_PI_F)) / (2 * log(base));
}

static void rope_yarn_corr_dims(
    int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow, float dims[2]
) {
    // start and end correction dims
    dims[0] = max(0.0f,         floor(rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_fast, freq_base)));
    dims[1] = min(n_dims - 1.0f, ceil(rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_slow, freq_base)));
}

// Fuses the per-head RMSNorm and partial Q RoPE while retaining the standalone
// norm reduction tree and the mode-0 RoPE lane mapping.
kernel void kernel_dsv4_head_rms_norm_rope_tail_f32(
        constant ds4_metal_args_dsv4_head_norm_rope & args,
        device char * xraw,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const uint head = tgpig.x;
    const uint tok = tgpig.y;
    device float4 * x4 = (device float4 *)xraw +
        ((uint64_t)tok * (uint64_t)args.n_head + head) *
        (uint64_t)args.head_dim4;

    float sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < args.head_dim4; i00 += ntg.x) {
        sumf += dot(x4[i00], x4[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = simd_sum(shmem_f32[tiisg]);
    const float scale = 1.0f / sqrt(sumf / args.head_dim + args.eps);
    const int n_nope = args.head_dim - args.n_dims;
    if (n_nope < 0) {
        return;
    }

    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base,
                        args.beta_fast, args.beta_slow, corr_dims);
    const float theta_base = (float)(args.pos0 + (int)tok);
    const float inv_ndims = -1.0f / args.n_dims;
    device float * xs = (device float *)x4;

    for (int i0 = tpitg.x; i0 < args.head_dim; i0 += ntg.x) {
        if (i0 < n_nope) {
            xs[i0] = xs[i0] * scale;
            continue;
        }
        const int r = i0 - n_nope;
        if ((r & 1) != 0) {
            continue;
        }
#ifdef DS4_METAL_ROPE_EXP2_LOG2
        const float theta =
            theta_base * exp2(inv_ndims * (float)r * log2(args.freq_base));
#else
        const float theta =
            theta_base * pow(args.freq_base, inv_ndims * r);
#endif
        float cos_theta;
        float sin_theta;
        rope_yarn(theta, args.freq_scale, corr_dims, r,
                  args.ext_factor, args.attn_factor,
                  &cos_theta, &sin_theta);
        if (args.inverse) {
            sin_theta = -sin_theta;
        }

        const float x0 = xs[i0] * scale;
        const float x1 = xs[i0 + 1] * scale;
        xs[i0] = x0 * cos_theta - x1 * sin_theta;
        xs[i0 + 1] = x0 * sin_theta + x1 * cos_theta;
    }
}

// Keep one trigonometric evaluation order across fused and standalone calls.
static __attribute__((noinline)) void ds4_rope_tail_pair_affine_row(
        constant ds4_metal_args_dsv4_rope_affine_pair & args,
        device const char * src_base,
        device char * dst_base,
        int n_nope,
        uint raw_pos,
        uint tid,
        uint nthreads, uint heads=1u, bool standalone=false) {
    if (args.n_dims==0) return;
    float corr_dims[2];
    rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    const float theta_base = (float)as_type<int>(raw_pos);
    const float inv_ndims = -1.f/args.n_dims;

#ifndef DS4_METAL_ROPE_EXP2_LOG2
    // Old standalone code rounded (log2(base) * (-1 / width)) before
    // multiplying by r. Fused KV rounded the exponent first. They agree
    // at width 64, but merging the orders at 62 changes long positions.
    volatile float rate=log2(args.freq_base)*inv_ndims;
#endif
    for (int r = 2*tid; r < args.n_dims; r += 2*nthreads) {
#ifdef DS4_METAL_ROPE_EXP2_LOG2
        const float theta = theta_base * exp2(inv_ndims * (float)r * log2(args.freq_base));
#else
        const float theta=theta_base*(standalone ? exp2(r*rate) : pow(args.freq_base,inv_ndims*r));
#endif
        float c, sn;
        rope_yarn(theta,args.freq_scale,corr_dims,r,args.ext_factor,args.attn_factor,&c,&sn);
        if (args.inverse) sn=-sn;
        for (uint h=0; h<heads; h++) {
            const ulong off=h*args.row_bytes;
            device const float *x=(device const float *)(src_base+off)+n_nope+r;
            device float *y=(device float *)(dst_base+off)+n_nope+r;
            const float x0=x[0], x1=x[1];
            y[0]=fma(x0,c,-x1*sn);
            y[1]=fma(x0,sn,x1*c);
        }
    }
}

// All four callers rotate adjacent pairs in place at affine positions.
// The prefix is untouched. One lane computes a coefficient pair once for
// up to four heads. The host retains individual heads on tiny batches.
kernel void kernel_dsv4_rope_tail_f32_inplace_pair_affine(
        constant ds4_metal_args_dsv4_rope_affine_pair &a,
        device char *x, constant uint &heads, uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]], uint2 nth [[threads_per_threadgroup]]) {
    x+=(ulong)tg.y*a.token_bytes+(ulong)tg.x*heads*a.row_bytes;
    ds4_rope_tail_pair_affine_row(a,x,x,a.head_dim-a.n_dims,a.pos0+tg.y*a.pos_step,tid,nth.x,heads,true);
}

// Each prefix block is disjoint from the rotary tail, even when partial.
static inline void ds4_kv_finish_block(constant ds4_metal_args_dsv4_rope_affine_pair &rope,
        device float *kv, device float *raw, uint raw_row, uint block, uint lane) {
    const uint end=rope.head_dim-rope.n_dims;
    raw+=(ulong)raw_row*rope.head_dim;
    if (block*64u<end) {
        const uint i=block*64u+lane;
        const float2 p=ds4_fp8_pair(i<end ? kv[i] : 0.f,i+32u<end ? kv[i+32u] : 0.f);
        if (i<end) { kv[i]=p.x; raw[i]=ds4_cache_raw(p.x); }
        if (i+32u<end) { kv[i+32u]=p.y; raw[i+32u]=ds4_cache_raw(p.y); }
    } else {
        ds4_rope_tail_pair_affine_row(rope,(device const char *)kv,(device char *)kv,
                                      end,rope.pos0,lane,32u);
        for (uint i=end+2u*lane; i<(uint)rope.head_dim; i+=64u) {
            raw[i]=ds4_cache_raw(kv[i]);
            raw[i+1]=ds4_cache_raw(kv[i+1]);
        }
    }
}

kernel void kernel_dsv4_kv_rope_fp8_store_f32(
        constant ds4_metal_args_dsv4_kv_fp8_store &args,
        constant ds4_metal_args_dsv4_rope_affine_pair &rope,
        device float *kv, device float *raw,
        uint block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    ds4_kv_finish_block(rope,kv,raw,args.raw_row,block,lane);
}

/* Decode-only sibling of kernel_flash_attn_ext_vec_reduce that also applies the
 * inverse RoPE tail to the row it just produced, removing a whole dispatch per
 * layer. Each threadgroup owns one head's entire 512-float row, so the RoPE is
 * an intra-threadgroup dependency: reduce, barrier, rotate. Both halves call the
 * same shared noinline helpers the standalone kernels use, so the arithmetic and
 * its codegen are identical to running the two dispatches back to back. */
kernel void kernel_flash_attn_ext_vec_reduce_rope(
        constant ds4_metal_args_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        constant ds4_metal_args_dsv4_rope_affine_pair & rope,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    ds4_flash_attn_vec_reduce_row(args, htmp, dst, nullptr, tgpig, tiisg, sgitg,
                                  (short)FC_flash_attn_ext_vec_reduce_NWG,
                                  (short)FC_flash_attn_ext_vec_reduce_DV);

    threadgroup_barrier(mem_flags::mem_device);

    const int n_nope = rope.head_dim - rope.n_dims;
    if (n_nope < 0) {
        return;
    }
    device char * row = dst + (uint64_t)tgpig * rope.row_bytes;
    ds4_rope_tail_pair_affine_row(rope,
                                  (device const char *)row,
                                  row,
                                  n_nope,
                                  rope.pos0,
                                  tiitg,
                                  (uint)(32 * FC_flash_attn_ext_vec_reduce_NWG));
}

struct ds4_metal_args_dsv4_comp_finalize {
    ds4_metal_args_dsv4_rope_affine_pair rope;
    float    rms_eps;
    uint32_t pad0;
};

// Ratio-4 emission. One group for each normalized row, ten float4
// groups for the disjoint state shifts. Never quantize a rotary suffix.
kernel void kernel_dsv4_comp_row_finalize_f32(
        constant ds4_metal_args_dsv4_comp_finalize & args [[buffer(0)]],
        device       float * attn_row     [[buffer(1)]],
        device const float * attn_norm_w  [[buffer(2)]],
        device       char  * attn_cache   [[buffer(3)]],
        device       float * index_row    [[buffer(4)]],
        device const float * index_norm_w [[buffer(5)]],
        device       float * attn_state_kv    [[buffer(6)]],
        device       float * attn_state_score [[buffer(7)]],
        device       float * index_state_kv    [[buffer(8)]],
        device       float * index_state_score [[buffer(9)]],
        threadgroup  float * shmem        [[threadgroup(0)]],
        uint  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    if (tgpig>=2u) {
        uint i=(tgpig-2u)*128u+tiitg;
        const bool idx=i>=1024u;
        i=idx ? i-1024u : i;
        const uint n=idx ? 256u : 1024u;
        device float4 *kv=(device float4 *)(idx ? index_state_kv : attn_state_kv);
        device float4 *sc=(device float4 *)(idx ? index_state_score : attn_state_score);
        kv[i]=kv[n+i];
        sc[i]=sc[n+i];
        return;
    }
    const bool idx=tgpig==1u;
    const uint width=idx ? 128u : 512u;
    const uint end=width-args.rope.n_dims;
    device float *row=idx ? index_row : attn_row;
    device const float *weight=idx ? index_norm_w : attn_norm_w;
    const bool active=!idx || sgitg==0;
    float4 x=active ? ((device float4 *)row)[tiitg] : float4(0);
    float sum=simd_sum(dot(x,x));
    if (!tiisg) shmem[sgitg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum=simd_sum(tiisg<4 ? shmem[tiisg] : 0.f);
    if (active) {
        const float scale=1.f/sqrt(sum/float(width)+args.rms_eps);
        volatile float4 normalized=x*scale;
        ((device float4 *)row)[tiitg]=normalized*((device const float4 *)weight)[tiitg];
    }
    threadgroup_barrier(mem_flags::mem_device);
    ds4_rope_tail_pair_affine_row(args.rope,(device const char *)row,(device char *)row,
                                  end,args.rope.pos0,tiitg,128u,1u,true);
    threadgroup_barrier(mem_flags::mem_device);

    if (idx) {
        if (!sgitg) {
            row+=tiisg;
            float4 v=ds4_qat128(float4(row[0],row[32],row[64],row[96]),tiisg);
            row[0]=v.x; row[32]=v.y; row[64]=v.z; row[96]=v.w;
        }
    } else {
        device half *cache=(device half *)attn_cache;
        for (uint b=sgitg*64u; b<512u; b+=256u) {
            const uint i=b+tiisg;
            const float2 v=float2(row[i],row[i+32u]);
            const float2 p=ds4_fp8_pair(i<end ? v.x : 0.f,i+32u<end ? v.y : 0.f);
            if (i<end) row[i]=p.x;
            if (i+32u<end) row[i+32u]=p.y;
            cache[i]=half(i<end ? p.x : v.x);
            cache[i+32u]=half(i+32u<end ? p.y : v.y);
        }
    }
}

// Host-visible packed FlashAttention + exact inverse-RoPE decode kernel.
kernel void kernel_dsv4_flash_attn_vec_packed32_reduce_rope_f16_dk512_dv512(
        constant ds4_metal_args_flash_attn_ext_vec & args [[buffer(0)]],
        device const char * q                         [[buffer(1)]],
        device const char * k                         [[buffer(2)]],
        device const char * v                         [[buffer(3)]],
        device const char * mask                      [[buffer(4)]],
        device const char * sinks                     [[buffer(5)]],
        device const char * pad                       [[buffer(6)]],
        device       char * dst                       [[buffer(7)]],
        constant ds4_metal_args_dsv4_rope_affine_pair & rope
                                                        [[buffer(8)]],
        threadgroup char * shmem [[threadgroup(0)]],
        uint head       [[threadgroup_position_in_grid]],
        ushort tiitg    [[thread_index_in_threadgroup]],
        ushort tiisg    [[thread_index_in_simdgroup]],
        ushort sgitg    [[simdgroup_index_in_threadgroup]]) {
    /* Uniform specialization guard; host applies the same eligibility gate. */
    if (!FC_flash_attn_ext_vec_has_mask ||
        !FC_flash_attn_ext_vec_has_sinks ||
         FC_flash_attn_ext_vec_has_bias ||
         FC_flash_attn_ext_vec_has_scap ||
         FC_flash_attn_ext_vec_nsg != 1 ||
         FC_flash_attn_ext_vec_nwg != 32 ||
         FC_flash_attn_ext_vec_ns10 != 512 ||
         FC_flash_attn_ext_vec_ns20 != 512 ||
         args.ne01 != 1 || args.ne02 != 64 || args.ne03 != 1 ||
         args.ne_12_2 != 1 || args.ne_12_3 != 1 ||
         args.ne31 != 1 || args.ne32 != 1 || args.ne33 != 1 ||
         args.ne11 <= 0 || args.ne11 > 1024 || head >= (uint)args.ne02 ||
         args.nb02 != 2048 || args.nb11 != 1024 || args.nb21 != 1024 ||
         rope.head_dim != 512 || rope.n_dims != 64 ||
         rope.row_bytes != 2048 || rope.inverse == 0) {
        return;
    }

    ds4_flash_attn_vec_packed8_reduce_f16_512(
        args, q, k, v, mask, sinks, pad, dst, shmem,
        head, tiisg, sgitg);

    /* Same producer/consumer boundary as the current reduce+RoPE kernel. */
    threadgroup_barrier(mem_flags::mem_device);

    const int n_nope = rope.head_dim - rope.n_dims;
    device char * row = dst + (uint64_t)head * rope.row_bytes;
    ds4_rope_tail_pair_affine_row(rope,
                                  (device const char *)row,
                                  row,
                                  n_nope,
                                  rope.pos0,
                                  tiitg,
                                  32u * 32u);
}
