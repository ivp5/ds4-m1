#define FC_FLASH_ATTN_EXT_PAD 100
#define FC_FLASH_ATTN_EXT_BLK 200
#define FC_FLASH_ATTN_EXT 300
#define FC_FLASH_ATTN_EXT_VEC 400
#define FC_FLASH_ATTN_EXT_VEC_REDUCE 500
#define OP_FLASH_ATTN_EXT_NQPSG 8
#define OP_FLASH_ATTN_EXT_NCPSG 64
#define OP_FLASH_ATTN_EXT_VEC_NQPSG 1
#define OP_FLASH_ATTN_EXT_VEC_NCPSG 32

#ifndef PAD2
#define PAD2(x, n) (((x) + (n) - 1) & ~((n) - 1))
#endif

template <typename type4>
void dequantize_f32_t4(device const float4 * src, short il, thread type4 & reg) {
    reg = (type4)(*src);
}

template <typename type4>
void dequantize_f16_t4(device const half4 * src, short il, thread type4 & reg) {
    reg = (type4)(*(src));
}

template <typename type4x4>
void dequantize_f32(device const float4x4 * src, short il, thread type4x4 & reg);

template <typename type4x4>
void dequantize_f16(device const half4x4 * src, short il, thread type4x4 & reg);

struct ds4_metal_args_flash_attn_ext_pad {
    int32_t  ne11;
    int32_t  ne_12_2;
    int32_t  ne_12_3;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
};

struct ds4_metal_args_flash_attn_ext_blk {
    int32_t  ne01;
    int32_t  ne30;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
};

struct ds4_metal_args_flash_attn_ext {
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;
    int32_t  ne_12_2;
    int32_t  ne_12_3;
    int32_t  ns10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ns20;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    float    scale;
    float    max_bias;
    float    m0;
    float    m1;
    int32_t  n_head_log2;
    float    logit_softcap;
    int32_t  n_sink_rows;   // Zero for normal rows, otherwise heads per token
    uint first_query, window;
};

typedef ds4_metal_args_flash_attn_ext ds4_metal_args_flash_attn_ext_vec;

// A causal row sees a half-open interval. Its two endpoints are monotone,
// also when several rows represent different heads of the same token.
// The union over eight rows is contiguous for every positive window.
static inline int2 ds4_visible_keys(constant ds4_metal_args_flash_attn_ext &a,int row) {
    const ulong end=ulong(a.first_query)+uint(row)/uint(max(1,a.n_sink_rows))+1;
    const ulong begin=a.window && end>a.window ? end-a.window : 0;
    return int2(min(begin,ulong(a.ne11)),min(end,ulong(a.ne11)));
}

struct ds4_metal_args_flash_attn_ext_vec_reduce {
    int32_t nrows;
};

constant bool FC_flash_attn_ext_pad_has_mask [[function_constant(FC_FLASH_ATTN_EXT_PAD + 0)]];
constant int32_t FC_flash_attn_ext_pad_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_PAD + 25)]];

// DS4 FlashAttention padding: pads the final partial K/V/mask cache block so the
// vector FlashAttention kernel can read full 32-row chunks.
kernel void kernel_flash_attn_ext_pad(
        constant ds4_metal_args_flash_attn_ext_pad & args,
        device const char * k,
        device const char * v,
        device const char * mask,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    const int32_t C = FC_flash_attn_ext_pad_ncpsg;

    device char * k_pad    = dst;
    device char * v_pad    = k_pad + args.nb11*C*args.ne_12_2*args.ne_12_3;
    device char * mask_pad = v_pad + args.nb21*C*args.ne_12_2*args.ne_12_3;

    const int32_t icp = args.ne11 % C;
    const int32_t ic0 = args.ne11 - icp;

    const int32_t i1 = tgpig[0];
    const int32_t i2 = tgpig[1];
    const int32_t i3 = tgpig[2];

    if (i2 < args.ne_12_2 && i3 < args.ne_12_3) {
        device const char * k_src = k + args.nb11*(ic0 + i1) + args.nb12*i2 + args.nb13*i3;
        device const char * v_src = v + args.nb21*(ic0 + i1) + args.nb22*i2 + args.nb23*i3;

        device char * k_dst = k_pad + args.nb11*i1 + args.nb11*C*i2 + args.nb11*C*args.ne_12_2*i3;
        device char * v_dst = v_pad + args.nb21*i1 + args.nb21*C*i2 + args.nb21*C*args.ne_12_2*i3;

        if (i1 >= icp) {
            for (uint64_t i = tiitg; i < args.nb11; i += ntg.x) {
                k_dst[i] = 0;
            }
            for (uint64_t i = tiitg; i < args.nb21; i += ntg.x) {
                v_dst[i] = 0;
            }
        } else {
            for (uint64_t i = tiitg; i < args.nb11; i += ntg.x) {
                k_dst[i] = k_src[i];
            }
            for (uint64_t i = tiitg; i < args.nb21; i += ntg.x) {
                v_dst[i] = v_src[i];
            }
        }
    }

    if (FC_flash_attn_ext_pad_has_mask) {
        if (i2 < args.ne32 && i3 < args.ne33) {
            for (int ib = i1; ib < args.ne31; ib += C) {
                device const half * mask_src = (device const half *)(mask      + args.nb31*ib + args.nb32*i2 + args.nb33*i3) + ic0;
                device       half * mask_dst = (device       half *)(mask_pad) + C*ib + C*args.ne31*i2 + C*args.ne31*args.ne32*i3;

                for (int i = tiitg; i < C; i += ntg.x) {
                    if (i >= icp) {
                        mask_dst[i] = -MAXHALF;
                    } else {
                        mask_dst[i] = mask_src[i];
                    }
                }
            }
        }
    }
}

constant int32_t FC_flash_attn_ext_blk_nqptg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 24)]];
constant int32_t FC_flash_attn_ext_blk_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 25)]];

// DS4 FlashAttention mask scan: marks blocks so the non-vector kernel can skip
// blocks that are entirely masked or entirely zero.
kernel void kernel_flash_attn_ext_blk(
        constant ds4_metal_args_flash_attn_ext_blk & args,
        device const char * mask,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int32_t Q = FC_flash_attn_ext_blk_nqptg;
    const int32_t C = FC_flash_attn_ext_blk_ncpsg;

    constexpr short NW  = N_SIMDWIDTH;

    const int32_t i3 = tgpig[2]/args.ne32;
    const int32_t i2 = tgpig[2]%args.ne32;
    const int32_t i1 = tgpig[1];
    const int32_t i0 = tgpig[0];

    char res = i0*C + C > args.ne30 ? 1 : 0;

    if ((C > NW || Q > 1) && res == 0) {
        half mmin =  MAXHALF;
        half mmax = -MAXHALF;
        const int32_t q0 = i1*Q;

        FOR_UNROLL (short j = 0; j < Q; ++j) {
            if (q0 + j < args.ne31) {
                device const half * mask_src =
                    (device const half *) (mask + (q0 + j)*args.nb31 + i2*args.nb32 + i3*args.nb33) +
                    i0*C + tiisg;

                FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                    mmin = min(mmin, mask_src[ii*NW]);
                    mmax = max(mmax, mask_src[ii*NW]);
                }
            }
        }

        mmin = simd_min(mmin);
        mmax = simd_max(mmax);

        if (mmax > -MAXHALF) {
            if (mmin == 0.0 && mmax == 0.0) {
                res = 2;
            } else {
                res = 1;
            }
        }
    }

    const int32_t nblk1 = ((args.ne01 + Q - 1)/Q);
    const int32_t nblk0 = ((args.ne30 + C - 1)/C);

    if (tiisg == 0) {
        dst[((i3*args.ne32 + i2)*nblk1 + i1)*nblk0 + i0] = res;
    }
}

constant bool FC_flash_attn_ext_has_mask  [[function_constant(FC_FLASH_ATTN_EXT + 0)]];
constant bool FC_flash_attn_ext_has_sinks [[function_constant(FC_FLASH_ATTN_EXT + 1)]];
constant bool FC_flash_attn_ext_has_bias  [[function_constant(FC_FLASH_ATTN_EXT + 2)]];
constant bool FC_flash_attn_ext_has_scap  [[function_constant(FC_FLASH_ATTN_EXT + 3)]];
constant bool FC_flash_attn_ext_has_kvpad [[function_constant(FC_FLASH_ATTN_EXT + 4)]];

constant bool FC_flash_attn_ext_bc_mask [[function_constant(FC_FLASH_ATTN_EXT + 10)]];

constant int32_t FC_flash_attn_ext_ns10 [[function_constant(FC_FLASH_ATTN_EXT + 20)]];
constant int32_t FC_flash_attn_ext_ns20 [[function_constant(FC_FLASH_ATTN_EXT + 21)]];
constant int32_t FC_flash_attn_ext_nsg  [[function_constant(FC_FLASH_ATTN_EXT + 22)]];

// Prefill consumes half keys and values and accumulates in float for all
// three supported geometries. A SIMD group owns 32 pairs of mask entries.
template<short DK, short DV, short NSG>
void kernel_flash_attn_ext_impl(
        constant ds4_metal_args_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device const char * blk,
        device       char * dst,
        threadgroup  half * shmem_f16,
        uint3   tgpig,
        ushort  tiisg,
        ushort  sgitg) {
    const ushort iq3 = tgpig[2];
    const ushort iq2 = tgpig[1];
    constexpr short Q=8, C=64;
    const int iq1=int(tgpig[0])*Q;

#define NS10 (FC_flash_attn_ext_ns10)
#define NS20 (FC_flash_attn_ext_ns20)

    constexpr short DK4=DK/4, DK8=DK/8, DV4=DV/4;
    constexpr short PV=DV, PV4=DV4, PV8=PV/8;
    constexpr short NW=32, NQ=Q/NSG, SH=C;
    static_assert(DK%16==0 && DV%128==0 && (NSG==4 || NSG==8),"Flash geometry");

    threadgroup half *sq=shmem_f16;
    threadgroup half4 *sq4=(threadgroup half4 *)sq;
    threadgroup float *so=(threadgroup float *)(sq+Q*DK);
    threadgroup float4 *so4=(threadgroup float4 *)so;
    threadgroup float *ss=so+Q*PV;
    threadgroup float2 *ss2=(threadgroup float2 *)ss;

    const int2 first=FC_flash_attn_ext_has_mask ? int2(0,args.ne11) : ds4_visible_keys(args,iq1);
    const int2 last=FC_flash_attn_ext_has_mask ? first : ds4_visible_keys(args,min(iq1+Q-1,args.ne01-1));
    const ulong mo=FC_flash_attn_ext_has_mask ?
        (iq2%args.ne32)*args.nb32+(iq3%args.ne33)*args.nb33 : 0;
    if (FC_flash_attn_ext_has_mask) {
        const ulong nblk1=(args.ne01+Q-1)/Q, nblk0=(args.ne11+C-1)/C;
        blk+=(((iq3%args.ne33)*args.ne32+(iq2%args.ne32))*nblk1+iq1/Q)*nblk0;
    }

    {
        q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

        const short ikv2 = iq2/(args.ne02/args.ne_12_2);
        const short ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        device const float4 *q4=(device const float4 *)(q+j*args.nb01);
        for (short i=tiisg;i<DK4;i+=NW)
            sq4[j*DK4+i]=iq1+j<args.ne01 ? half4(q4[i]) : half4(0);
        for (short i=tiisg;i<DV4;i+=NW) so4[j*DV4+i]=0;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float S[NQ] = { [0 ... NQ-1] = 0.0f };

    {
        float M[NQ] = { [0 ... NQ-1] = -FLT_MAX/2 };

        float slope = 1.0f;

        if (FC_flash_attn_ext_has_bias) {
            const short h = iq2;

            const float base = h < args.n_head_log2 ? args.m0 : args.m1;
            const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

            slope = pow(base, exph);
        }

        for (int ic0 = first.x/C; ; ++ic0) {
            int ic = ic0*C;
            if (ic >= last.y) {
                break;
            }

            const char blk_cur=FC_flash_attn_ext_has_mask ? blk[ic0] :
                                (ic>=last.x && ic+C<=first.y ? 2 : 1);
            if (!blk_cur) continue;
            const bool tail=FC_flash_attn_ext_has_kvpad && ic+C>args.ne11;
            if (tail) {
                // Match the same row stride on both sides of the tail.
                // A GLM token already stores every head contiguously.
                const bool interleaved=NS10>DK;
                const ulong planes=interleaved ? 1 : args.ne_12_2;
                const ulong plane=iq2/(args.ne02/args.ne_12_2) +
                                  (iq3/(args.ne03/args.ne_12_3))*planes;
                k=pad;
                v=k+args.nb11*C*planes*args.ne_12_3;
                mask=v+args.nb21*C*planes*args.ne_12_3;
                k+=plane*(interleaved ? args.nb12 : args.nb11*C);
                v+=plane*(interleaved ? args.nb22 : args.nb21*C);

                ic=0;
            }
            {
                device      const half * pk = (device const half *) (k + ic*args.nb11);
                threadgroup const half * pq = sq;
                threadgroup       float * ps = ss;

                pk += sgitg*(8*NS10);
                ps += sgitg*(8*1);

                static_assert((C/8) % NSG == 0, "");

                constexpr short NC = (C/8)/NSG;

                FOR_UNROLL (short cc = 0; cc < NC; ++cc) {
                    simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>((float) 0.0f);

                    {
                        simdgroup_half8x8 mk[2];
                        simdgroup_half8x8 mq[2];

                        #pragma unroll (MIN(DK8/2, 4*NSG))
                        for (short i = 0; i < DK8/2; ++i) {
                            simdgroup_load(mq[0], pq + 0*8 + 16*i, DK);
                            simdgroup_load(mq[1], pq + 1*8 + 16*i, DK);

                            simdgroup_load(mk[0], pk + 0*8 + 16*i, NS10, 0, true);
                            simdgroup_load(mk[1], pk + 1*8 + 16*i, NS10, 0, true);

                            simdgroup_multiply_accumulate(mqk, mq[0], mk[0], mqk);
                            simdgroup_multiply_accumulate(mqk, mq[1], mk[1], mqk);
                        }
                    }

                    simdgroup_store(mqk, ps, SH, 0, false);

                    pk += 8*(NSG*NS10);
                    ps += 8*(NSG);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
                const short j = jj*NSG + sgitg;

                const float m = M[jj];

                float2 s2 = ss2[j*SH/2 + tiisg]*args.scale;

                if (FC_flash_attn_ext_has_scap) {
                    s2 = args.logit_softcap*precise::tanh(s2);
                }

                if (blk_cur!=2) {
                    // Each lane consumes its own two mask values once. An odd
                    // key count can leave a row only half-aligned.
                    float2 bias=0;
                    if (FC_flash_attn_ext_has_mask) {
                        const int row=iq1+j;
                        if (FC_flash_attn_ext_bc_mask && row>=args.ne31) {
                            bias=-MAXHALF;
                        } else {
                            const ulong offset=tail ?
                                2ul*C*(row+ulong(args.ne31)*((iq2%args.ne32)+args.ne32*(iq3%args.ne33))) :
                                mo+row*args.nb31;
                            device const half *pm=(device const half *)(mask+offset)+ic+2*tiisg;
                            bias=float2(pm[0],pm[1]);
                        }
                    } else {
                        const int2 bounds=ds4_visible_keys(args,iq1+j);
                        const int col=ic0*C+2*tiisg;
                        bias=float2(col>=bounds.x && col<bounds.y ? 0.f : (-FLT_MAX/4),
                                    col+1>=bounds.x && col+1<bounds.y ? 0.f : (-FLT_MAX/4));
                    }
                    s2+=bias*slope;
                }

                M[jj] = simd_max(max(M[jj], max(s2[0], s2[1])));

                const float  ms  = exp(m  - M[jj]);
                const float2 vs2 = exp(s2 - M[jj]);

                S[jj] = S[jj]*ms + simd_sum(vs2[0] + vs2[1]);

                ss2[j*SH/2 + tiisg] = vs2;

                FOR_UNROLL (short i=0;i<DV4/NW;++i)
                    so4[j*DV4+i*NW+tiisg]*=ms;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                constexpr short NO = PV8/NSG;

                simdgroup_float8x8 lo[NO];

                {
                    auto sot = so + 8*sgitg;

                    FOR_UNROLL (short ii = 0; ii < NO; ++ii) {
                        simdgroup_load(lo[ii], sot, PV, 0, false);

                        sot += 8*NSG;
                    }
                }

                {
                    device const half * pv = (device const half *) (v + ic*args.nb21);

                    pv += 8*sgitg;

                    {
                        constexpr short NC = (C/8)/2;

                        FOR_UNROLL (short cc = 0; cc < NC; ++cc) {
                            simdgroup_float8x8 vs[2];

                            simdgroup_load(vs[0], ss + 16*cc + 0, SH, 0, false);
                            simdgroup_load(vs[1], ss + 16*cc + 8, SH, 0, false);

                            FOR_UNROLL (short ii = 0; ii < NO/2; ++ii) {
                                simdgroup_half8x8 mv[4];

                                simdgroup_load(mv[0], pv + 0*NSG + 16*ii*NSG + 0*8*NS20, NS20, 0, false);
                                simdgroup_load(mv[1], pv + 8*NSG + 16*ii*NSG + 0*8*NS20, NS20, 0, false);
                                simdgroup_load(mv[2], pv + 0*NSG + 16*ii*NSG + 1*8*NS20, NS20, 0, false);
                                simdgroup_load(mv[3], pv + 8*NSG + 16*ii*NSG + 1*8*NS20, NS20, 0, false);

                                simdgroup_multiply_accumulate(lo[2*ii + 0], vs[0], mv[0], lo[2*ii + 0]);
                                simdgroup_multiply_accumulate(lo[2*ii + 1], vs[0], mv[1], lo[2*ii + 1]);
                                simdgroup_multiply_accumulate(lo[2*ii + 0], vs[1], mv[2], lo[2*ii + 0]);
                                simdgroup_multiply_accumulate(lo[2*ii + 1], vs[1], mv[3], lo[2*ii + 1]);
                            }

                            pv  += 2*8*NS20;
                        }
                    }
                }

                {
                    auto sot = so + 8*sgitg;

                    FOR_UNROLL (short ii = 0; ii < NO; ++ii) {
                        simdgroup_store(lo[ii], sot, PV, 0, false);

                        sot += 8*NSG;
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (FC_flash_attn_ext_has_sinks) {
            FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
                const short j = jj*NSG + sgitg;

                const float m = M[jj];
                const float s = tiisg == 0 ? ((device const float *) sinks)[args.n_sink_rows > 0 ? (iq1 + j) % args.n_sink_rows : iq2] : -FLT_MAX/2;

                M[jj] = simd_max(max(M[jj], s));

                const float ms = exp(m - M[jj]);
                const float vs = exp(s - M[jj]);

                S[jj] = S[jj]*ms + simd_sum(vs);

                for (short i = tiisg; i < DV4; i += NW) {
                    so4[j*PV4 + i] *= ms;
                }
            }
        }
    }

    for (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;
        if (iq1 + j >= args.ne01) {
            break;
        }

        device float4 * dst4 = (device float4 *) dst + ((uint64_t)iq3*args.ne2*args.ne1 + iq2 + (uint64_t)(iq1 + j)*args.ne1)*DV4;

        const float scale = S[jj] == 0.0 ? 0.0f : 1.0f/S[jj];

        FOR_UNROLL (short ii=0;ii<DV4/NW;++ii) {
            const short i=ii*NW+tiisg;
            dst4[i]=so4[j*DV4+i]*scale;
        }
    }

#undef NS10
#undef NS20
}

template<short DK, short DV>
kernel void kernel_flash_attn_ext(
        constant ds4_metal_args_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device const char * blk,
        device       char * dst,
        threadgroup  half * shmem_f16 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
#define FWD_ARGS args, q, k, v, mask, sinks, pad, blk, dst, shmem_f16, tgpig, tiisg, sgitg
    switch (FC_flash_attn_ext_nsg) {
        case 4: kernel_flash_attn_ext_impl<DK,DV,4>(FWD_ARGS); break;
        case 8: kernel_flash_attn_ext_impl<DK,DV,8>(FWD_ARGS); break;
    }
#undef FWD_ARGS
}

typedef decltype(kernel_flash_attn_ext<512,512>) ds4_prefill_fa_t;
template [[host_name("kernel_flash_attn_ext_f16_dk512_dv512")]]
kernel ds4_prefill_fa_t kernel_flash_attn_ext<512,512>;
template [[host_name("kernel_flash_attn_ext_f16_dk256_dv256")]]
kernel ds4_prefill_fa_t kernel_flash_attn_ext<256,256>;
template [[host_name("kernel_flash_attn_ext_f16_dk576_dv512")]]
kernel ds4_prefill_fa_t kernel_flash_attn_ext<576,512>;

constant bool FC_flash_attn_ext_vec_has_mask  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 0)]];
constant bool FC_flash_attn_ext_vec_has_sinks [[function_constant(FC_FLASH_ATTN_EXT_VEC + 1)]];
constant bool FC_flash_attn_ext_vec_has_bias  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 2)]];
constant bool FC_flash_attn_ext_vec_has_scap  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 3)]];
constant bool FC_flash_attn_ext_vec_has_kvpad [[function_constant(FC_FLASH_ATTN_EXT_VEC + 4)]];
constant bool FC_flash_attn_ext_vec_shared_kvpad [[function_constant(FC_FLASH_ATTN_EXT_VEC + 5)]];
constant int32_t FC_flash_attn_ext_vec_ns10 [[function_constant(FC_FLASH_ATTN_EXT_VEC + 20)]];
constant int32_t FC_flash_attn_ext_vec_ns20 [[function_constant(FC_FLASH_ATTN_EXT_VEC + 21)]];
constant int32_t FC_flash_attn_ext_vec_nsg  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 22)]];
constant int32_t FC_flash_attn_ext_vec_nwg  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 23)]];

// Decode. For 512-wide K/V one SIMD group processes one key at a time.
// Hy4 splits the group into two 16-lane dots per key pair. Keep the dots
// and normalized weights in registers. Only the final merge crosses SIMD
// groups. Every workgroup owns one query and one split of its context.
template<short DK, short NE>
kernel void kernel_flash_attn_ext_vec(
        constant ds4_metal_args_flash_attn_ext_vec &a,
        device const char *q, device const char *k, device const char *v,
        device const char *mask, device const char *sinks, device const char *pad,
        device char *dst, threadgroup float *share [[threadgroup(0)]],
        uint3 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int C=32, NL=C/NE, DV=512, DV4=DV/4, N=DV4/NL;
    static_assert((DK==512 && NE==1) || (DK==576 && NE==2),"unsupported attention geometry");
    const int NWG=FC_flash_attn_ext_vec_nwg, NSG=FC_flash_attn_ext_vec_nsg;
    const int sk=FC_flash_attn_ext_vec_ns10/4, sv=FC_flash_attn_ext_vec_ns20/4;
    const int row=tg.x, head=tg.y, batch=tg.z/NWG, split=tg.z%NWG;
    const int x=lane%NL, y=lane/NL;
    const int kh=head/(a.ne02/a.ne_12_2), kb=batch/(a.ne03/a.ne_12_3);
    device const float4 *query=(device const float4 *)(q+row*a.nb01+head*a.nb02+batch*a.nb03);
    k+=kh*a.nb12+kb*a.nb13;
    v+=kh*a.nb22+kb*a.nb23;
    device const half *pm=FC_flash_attn_ext_vec_has_mask ?
        (device const half *)(mask+row*a.nb31+(head%a.ne32)*a.nb32+(batch%a.ne33)*a.nb33) : nullptr;
    float slope=1.f;
    if (FC_flash_attn_ext_vec_has_bias) {
        const bool low=head<a.n_head_log2;
        slope=pow(low?a.m0:a.m1,low?head+1:2*(head-a.n_head_log2)+1);
    }

    half4 q4[DK/4/NL];
    FOR_UNROLL (short i=0;i<DK/4/NL;++i) q4[i]=half4(query[i*NL+x]);
    float4 acc[N];
    FOR_UNROLL (short i=0;i<N;++i) acc[i]=0.f;
    float S=0.f, M=-FLT_MAX/2;
    const int2 range=FC_flash_attn_ext_vec_has_mask ? int2(0,a.ne11) : ds4_visible_keys(a,row);
    // Round up to the first intersecting block in this split, preserving
    // the reduction tree indexed by the original absolute block number.
    const int stride=NWG*NSG, residue=split*NSG+sg;
    const int first=residue+max(0,(range.x/C-residue+stride-1)/stride)*stride;
    for (int b=C*first;b<range.y;b+=C*stride) {
        int ic=b;
        if (FC_flash_attn_ext_vec_has_kvpad && b+C>a.ne11) {
            const ulong planes=C*ulong(a.ne_12_2)*a.ne_12_3;
            const ulong start=C*ulong(kh+kb*a.ne_12_2);
            k=pad+start*a.nb11;
            v=FC_flash_attn_ext_vec_shared_kvpad ? k : pad+planes*a.nb11+start*a.nb21;
            if (FC_flash_attn_ext_vec_has_mask) pm=(device const half *)(pad+planes*(a.nb11+a.nb21))+
                C*(row+ulong(a.ne31)*(head%a.ne32+a.ne32*(batch%a.ne33)));
            ic=0;
        }
        const float bias=FC_flash_attn_ext_vec_has_mask ? float(pm[ic+lane]) :
                         (b+lane>=range.x && b+lane<range.y ? 0.f : (-FLT_MAX/4));
        if (simd_max(bias)<=-MAXHALF) continue;

        device const half4 *keys=(device const half4 *)(k+ic*a.nb11)+y*sk+x;
        float dot_lane=0;
        FOR_UNROLL (short j=0;j<C/NE;++j) {
            float s=0;
            FOR_UNROLL (short i=0;i<DK/4/NL;++i)
                s+=dot(float4(keys[j*NE*sk+i*NL]),float4(q4[i]));
            if (NE==1) s=simd_sum(s);
            else {
                s+=simd_shuffle_down(s,8);
                s+=simd_shuffle_down(s,4);
                s+=simd_shuffle_down(s,2);
                s+=simd_shuffle_down(s,1);
                s=simd_shuffle(s,NL*y);
            }
            if (x==j) dot_lane=s;
        }
        // Transpose from (half group, pair) into key order for the same
        // simd_sum tree as the original materialized score plane.
        if (NE==2) dot_lane=simd_shuffle(dot_lane,(lane&1)*NL+lane/2);
        float score;
        if (!FC_flash_attn_ext_vec_has_scap && !FC_flash_attn_ext_vec_has_bias)
            score=fma(dot_lane,a.scale,bias);
        else {
            score=dot_lane*a.scale;
            if (FC_flash_attn_ext_vec_has_scap) score=a.logit_softcap*precise::tanh(score);
            score+=bias*slope;
        }
        const float old=M;
        M=simd_max(max(M,score));
        const float ms=exp(old-M), vs=exp(score-M);
        S=S*ms+simd_sum(vs);
        device const half4 *vals=(device const half4 *)(v+ic*a.nb21)+y*sv+x;
        float4 lo[N];
        FOR_UNROLL (short i=0;i<N;++i) lo[i]=0.f;
        FOR_UNROLL (short j=0;j<C/NE;++j) {
            float weight=simd_shuffle(vs,j*NE+y);
            FOR_UNROLL (short i=0;i<N;++i)
                lo[i]+=float4(vals[j*NE*sv+i*NL])*weight;
        }
        FOR_UNROLL (short i=0;i<N;++i) {
            if (NE==2) lo[i]+=simd_shuffle_down(lo[i],16);
            // The old tile stores the rescaled value before the update.
            volatile float4 scaled=acc[i]*ms;
            acc[i]=scaled+lo[i];
        }
    }
    if (FC_flash_attn_ext_vec_has_sinks && !sg && !split) {
        const float old=M, z=lane ? -FLT_MAX/2 : ((device const float *)sinks)[head];
        M=simd_max(max(M,z));
        const float ms=exp(old-M);
        S=S*ms+simd_sum(exp(z-M));
        FOR_UNROLL (short i=0;i<N;++i) acc[i]*=ms;
    }

    // No temporary data when a split has a single SIMD group.
    const ulong rid=(ulong(batch)*a.ne2+row)*a.ne1+head;
    device float4 *out=(device float4 *)dst+rid*DV4*NWG+split;
    if (NSG==1) {
        const float inv=NWG==1 ? (S==0.f ? 0.f : 1.f/S) : 1.f;
        if (!y) {
            FOR_UNROLL (short i=0;i<N;++i) out[NWG*(x+i*NL)]=acc[i]*inv;
        }
    } else {
        threadgroup float4 *values=(threadgroup float4 *)share+sg*DV4;
        threadgroup float2 *stats=(threadgroup float2 *)(share+DV*NSG)+sg;
        if (!y) {
            FOR_UNROLL (short i=0;i<N;++i) values[x+i*NL]=acc[i];
        }
        if (!lane) stats[0]=float2(S,M);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short r=NSG/2;r;r>>=1) {
            if (sg<r) {
                const float2 p=stats[0], t=stats[r];
                M=max(p.y,t.y);
                const float l=exp(p.y-M), h=exp(t.y-M);
                S=p.x*l+t.x*h;
                if (!lane) stats[0]=float2(S,M);
                FOR_UNROLL (short i=0;i<DV4;i+=C)
                    values[i+lane]=values[i+lane]*l+values[i+lane+r*DV4]*h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg) return;
        const float inv=NWG==1 ? (S==0.f ? 0.f : 1.f/S) : 1.f;
        FOR_UNROLL (short i=0;i<DV4;i+=C) out[NWG*(i+lane)]=values[i+lane]*inv;
    }
    if (NWG>1 && !lane) {
        const ulong nr=ulong(a.ne3)*a.ne2*a.ne1;
        device float2 *totals=(device float2 *)((device float *)dst+nr*DV*NWG);
        totals[rid*NWG+split]=float2(S,M);
    }
}

typedef decltype(kernel_flash_attn_ext_vec<512,1>) flash_attn_ext_vec_t;
template [[host_name("kernel_flash_attn_ext_vec_f16_dk512_dv512")]]
kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<512,1>;
template [[host_name("kernel_flash_attn_ext_vec_f16_dk576_dv512")]]
kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<576,2>;

constant int32_t FC_flash_attn_ext_vec_reduce_DV  [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 0)]];
constant int32_t FC_flash_attn_ext_vec_reduce_NWG [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 1)]];

static inline float ds4_bf16_round(float v);

// Reduces split-K decode FlashAttention partials. It combines each workgroup's
// output vector and softmax (sum,max) pair into the final attention result.
/* Shared and deliberately noinline so the split-K reduction is compiled once and
 * every caller gets identical codegen. The RoPE-fused sibling in dsv4_rope.metal
 * calls this same body, which is what keeps the fusion bit-exact.
 * HEADS (V4.1 decode) writes the low projection's input instead: each head bf16-rounded and its rotary tail
 * inverse-roped from the step's table, as the rope low kernel does it (ds4_bf16_round is idempotent). */
template <bool HEADS = false>
static __attribute__((noinline)) void ds4_flash_attn_vec_reduce_row(
        constant ds4_metal_args_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        device const float2 * rope_tab,
        uint   tgpig,
        ushort tiisg,
        ushort sgitg,
        short  NWG_,
        short  DV_) {
    const uint64_t rid = tgpig;

    const short iwg = tiisg;

    device const float  * ss    = (device const float  *) htmp + (uint64_t)args.nrows*DV_*NWG_;

    float S = ss[rid*(2*NWG_) + 2*iwg + 0];
    float M = ss[rid*(2*NWG_) + 2*iwg + 1];

    const float m  = simd_max(M);
    const float ms = exp(M - m);

    S = simd_sum(S*ms);
    S = S == 0.0f ? 0.0f : 1.0f/S;

    const short DV4 = DV_/4;

    device const float4 * htmp4 = (device const float4 *) htmp + rid*DV4*NWG_;
    device       float4 * dst4  = (device       float4 *) dst  + rid*DV4;

    for (short i = sgitg; i < DV4; i += NWG_) {
        const float4 v = simd_sum(htmp4[i*NWG_ + iwg]*ms);

        if (iwg == 0) {
            if (!HEADS) {
                dst4[i] = v*S;
            } else {
                const float4 t = v*S;
                float4 r = float4(ds4_bf16_round(t.x), ds4_bf16_round(t.y), ds4_bf16_round(t.z), ds4_bf16_round(t.w));
                if (i >= DV4 - 16) {
                    const short p0 = 2*(i - (DV4 - 16));
                    const float2 c0 = rope_tab[p0];
                    const float2 c1 = rope_tab[p0 + 1];
                    const float s0 = -c0.y, s1 = -c1.y;
                    const float re0 = r.x, im0 = r.y, re1 = r.z, im1 = r.w;
                    r.x = ds4_bf16_round(fma(re0, c0.x, -(im0 * s0)));
                    r.y = ds4_bf16_round(fma(im0, c0.x, re0 * s0));
                    r.z = ds4_bf16_round(fma(re1, c1.x, -(im1 * s1)));
                    r.w = ds4_bf16_round(fma(im1, c1.x, re1 * s1));
                }
                dst4[i] = r;
            }
        }
    }
}

kernel void kernel_flash_attn_ext_vec_reduce(
        constant ds4_metal_args_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    ds4_flash_attn_vec_reduce_row(args, htmp, dst, nullptr, tgpig, tiisg, sgitg,
                                  (short)FC_flash_attn_ext_vec_reduce_NWG,
                                  (short)FC_flash_attn_ext_vec_reduce_DV);
}

// M5 decode specialization: time-slice all 32 split-K workgroups through eight
// physical simdgroups, then reduce through the same 32-lane topology without a
// device partial buffer. The host gate fixes the exact F16 512-wide geometry.
static inline void ds4_flash_attn_vec_packed8_reduce_f16_512(
        constant ds4_metal_args_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device       char * dst,
        threadgroup  char * shmem,
        uint head,
        ushort tiisg,
        ushort sgitg) {
    constexpr short NW = 32;
    constexpr short C = 32;
    constexpr short NSG = 8;
    constexpr short NWG = 32;
    constexpr short DK4 = 128;
    constexpr short DV4 = 128;

    // Q, 32 x 32 weights, (sum,max), sink scales and a padded 32x33 tile.
    threadgroup half4 *q_shared=(threadgroup half4 *)shmem;
    threadgroup volatile float *weights=(threadgroup volatile float *)(q_shared+DK4);
    threadgroup volatile float *stats = weights + NWG * C;
    threadgroup volatile float *sink_scale = stats + 2 * NWG;
    threadgroup volatile float4 *partial_plane =
        (threadgroup volatile float4 *)(sink_scale + NWG);

    const short lane = (short)tiisg;
    device const float4 *q4 =
        (device const float4 *)(q + (uint64_t)head * args.nb02);
    if (sgitg == 0) {
        for (short i = lane; i < DK4; i += NW) {
            q_shared[i] = (half4)q4[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Eight physical simdgroups time-slice the exact 32 legacy split-K
     * workgroups. The official <=1024-key gate gives each virtual split at
     * most one 32-row block, so its value partial can be formed later from
     * these materialized weights without changing online-softmax order. */
    for (short iwg = (short)sgitg; iwg < NWG; iwg += NSG) {
        float S = 0.0f;
        float M = -FLT_MAX / 2;
        float out_scale = 1.0f;
        const int ic_original = (int)iwg * C;

        weights[(uint)iwg * C + (uint)lane] = 0.0f;
        if (ic_original < args.ne11) {
            device const char *k_block = k;
            device const char *v_block = v;
            device const half *pm = (device const half *)mask;
            int ic = ic_original;

            if (FC_flash_attn_ext_vec_has_kvpad && ic + C > args.ne11) {
                k_block = pad;
                const uint64_t k_pad_bytes =
                    args.nb11 * (uint64_t)C *
                    (uint64_t)args.ne_12_2 * (uint64_t)args.ne_12_3;
                const uint64_t v_pad_bytes =
                    args.nb21 * (uint64_t)C *
                    (uint64_t)args.ne_12_2 * (uint64_t)args.ne_12_3;
                if (FC_flash_attn_ext_vec_shared_kvpad) {
                    v_block = k_block;
                    pm = (device const half *)(k_block +
                                                k_pad_bytes + v_pad_bytes);
                } else {
                    v_block = k_block + k_pad_bytes;
                    pm = (device const half *)(v_block + v_pad_bytes);
                }
                ic = 0;
            }

            const float bias=pm[ic+lane];
            if (simd_max(bias)>-MAXHALF) {
                device const half4 *pk4 =
                    (device const half4 *)(k_block +
                                           (uint64_t)ic * args.nb11);
                threadgroup const half4 *pq4 = q_shared;
                pk4 += lane;
                pq4 += lane;

                float lane_mqk = 0.0f;
                FOR_UNROLL (short cc = 0; cc < C; ++cc) {
                    float mqk = 0.0f;
                    FOR_UNROLL (short ii = 0; ii < DK4 / NW; ++ii) {
                        mqk += dot((float4)pk4[cc * DK4 + ii * NW],
                                   (float4)pq4[ii * NW]);
                    }
                    mqk = simd_sum(mqk);
                    if (lane == cc) {
                        lane_mqk = mqk;
                    }
                }

                const float score=fma(lane_mqk,args.scale,bias);
                const float old_m=M;
                M = simd_max(max(M, score));
                const float ms = exp(old_m - M);
                const float vs = exp(score - M);
                S = S * ms + simd_sum(vs);
                weights[(uint)iwg*C+lane]=vs;
            }

        }
        if (FC_flash_attn_ext_vec_has_sinks && iwg == 0) {
            const float old_m = M;
            const float sink = lane == 0
                ? ((device const float *)sinks)[head]
                : -FLT_MAX / 2;
            M = simd_max(max(M, sink));
            const float ms = exp(old_m - M);
            const float vs = exp(sink - M);
            S = S * ms + simd_sum(vs);
            out_scale = ms;
        }

        if (lane == 0) {
            stats[2 * (uint)iwg + 0] = S;
            stats[2 * (uint)iwg + 1] = M;
            sink_scale[(uint)iwg] = out_scale;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Recreate the legacy 32-lane reducer exactly: lane is the virtual split
     * index, including neutral idle splits in their original tree positions. */
    const short split = lane;
    float reduce_S = stats[2 * (uint)split + 0];
    float reduce_M = stats[2 * (uint)split + 1];
    const float reduce_max = simd_max(reduce_M);
    const float reduce_ms = exp(reduce_M - reduce_max);
    reduce_S = simd_sum(reduce_S * reduce_ms);
    const float reduce_inv =
        reduce_S == 0.0f ? 0.0f : 1.0f / reduce_S;

    device float4 *dst4 =
        (device float4 *)(dst +
                          (uint64_t)head * 512u * sizeof(float));

    /* Form one 32-float4 output quadrant at a time. During production each
     * physical simdgroup time-slices four virtual splits while SIMD lanes are
     * contiguous output columns, exactly matching the legacy V loads and
     * cc-major accumulation. A padded 33-column plane avoids a 32-way TG-bank
     * conflict when the reducer transposes lanes back to virtual splits. */
    for (short quadrant = 0; quadrant < 4; ++quadrant) {
        for (short iwg = (short)sgitg; iwg < NWG; iwg += NSG) {
            float4 lo = float4(0.0f);
            const int ic_original = (int)iwg * C;
            if (ic_original < args.ne11) {
                device const char *v_block = v;
                int ic = ic_original;
                if (FC_flash_attn_ext_vec_has_kvpad && ic + C > args.ne11) {
                    device const char *k_block = pad;
                    const uint64_t k_pad_bytes =
                        args.nb11 * (uint64_t)C *
                        (uint64_t)args.ne_12_2 * (uint64_t)args.ne_12_3;
                    if (FC_flash_attn_ext_vec_shared_kvpad) {
                        v_block = k_block;
                    } else {
                        v_block = k_block + k_pad_bytes;
                    }
                    ic = 0;
                }

                device const half4 *pv4 =
                    (device const half4 *)(v_block +
                                           (uint64_t)ic * args.nb21);
                threadgroup volatile float *split_weights =
                    weights + (uint)iwg * C;
                const short oc = quadrant * NW + lane;
                FOR_UNROLL (short cc = 0; cc < C; ++cc) {
                    lo += float4(pv4[cc * DV4 + oc]) *
                          float4(split_weights[cc]);
                }

                float4 acc = float4(0.0f);
                acc += lo;
                if (iwg == 0) {
                    acc *= sink_scale[0];
                }
                lo = acc;
            }
            partial_plane[(uint)iwg * 33u + (uint)lane] = lo;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* lane is now the legacy split index and each physical simdgroup
         * reduces four output columns through the identical simd_sum tree. */
        for (short out_lane = (short)sgitg; out_lane < NW; out_lane += NSG) {
            const float4 materialized =
                (float4)partial_plane[(uint)lane * 33u + (uint)out_lane];
            const float4 reduced = simd_sum(materialized * reduce_ms);
            if (lane == 0) {
                dst4[quadrant * NW + out_lane] = reduced * reduce_inv;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
