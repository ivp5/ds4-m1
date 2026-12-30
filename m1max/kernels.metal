
#include <metal_stdlib>

using namespace metal;
enum ds4_sort_order {
    DS4_SORT_ORDER_ASC,
    DS4_SORT_ORDER_DESC,
};
struct block_q8_0 {
    half d;
    int8_t qs[32];
};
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
struct ds4_metal_args_flash_attn_ext {
    int32_t ne01;
    int32_t ne02;
    int32_t ne03;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne11;
    int32_t ne_12_2;
    int32_t ne_12_3;
    int32_t ns10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t ns20;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    int32_t ne31;
    int32_t ne32;
    int32_t ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
    int32_t ne1;
    int32_t ne2;
    int32_t ne3;
    float scale;
    float max_bias;
    float m0;
    float m1;
    int32_t n_head_log2;
    float logit_softcap;
};
struct ds4_metal_args_flash_attn_ext_vec {
    int32_t ne01;
    int32_t ne02;
    int32_t ne03;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne11;
    int32_t ne_12_2;
    int32_t ne_12_3;
    int32_t ns10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t ns20;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    int32_t ne31;
    int32_t ne32;
    int32_t ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
    int32_t ne1;
    int32_t ne2;
    int32_t ne3;
    float scale;
    float max_bias;
    float m0;
    float m1;
    int32_t n_head_log2;
    float logit_softcap;
};
constant bool FC_flash_attn_ext_has_mask [[function_constant(300 + 0)]];
constant bool FC_flash_attn_ext_has_sinks [[function_constant(300 + 1)]];
constant bool FC_flash_attn_ext_has_bias [[function_constant(300 + 2)]];
constant bool FC_flash_attn_ext_has_scap [[function_constant(300 + 3)]];
constant bool FC_flash_attn_ext_has_kvpad [[function_constant(300 + 4)]];
constant bool FC_flash_attn_ext_bc_mask [[function_constant(300 + 10)]];
constant int32_t FC_flash_attn_ext_ns10 [[function_constant(300 + 20)]];
constant int32_t FC_flash_attn_ext_ns20 [[function_constant(300 + 21)]];
constant int32_t FC_flash_attn_ext_nsg [[function_constant(300 + 22)]];
template<
    typename q_t,
    typename q4_t,
    typename q8x8_t,
    typename k_t,
    typename k4x4_t,
    typename k8x8_t,
    typename v_t,
    typename v4x4_t,
    typename v8x8_t,
    typename qk_t,
    typename qk8x8_t,
    typename s_t,
    typename s2_t,
    typename s8x8_t,
    typename o_t,
    typename o4_t,
    typename o8x8_t,
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread k4x4_t &),
    typename vd4x4_t,
    short nl_v,
    void (*deq_v)(device const vd4x4_t *, short, thread v4x4_t &),
    short DK,
    short DV,
    short Q,
    short C,
    short NSG>
void kernel_flash_attn_ext_impl(
        constant ds4_metal_args_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device const char * blk,
        device char * dst,
        threadgroup half * shmem_f16,
        uint3 tgpig,
        ushort tiisg,
        ushort sgitg) {
    const ushort iq3 = tgpig[2];
    const ushort iq2 = tgpig[1];
    const ushort iq1 = tgpig[0]*Q;
    constexpr short KV = 8;
    constexpr short DK4 = DK/4;
    constexpr short DK8 = DK/8;
    constexpr short DK16 = DK/16;
    constexpr short DV4 = DV/4;
    constexpr short DV16 = DV/16;
    constexpr short PV = (((DV) + (64) - 1) & ~((64) - 1));
    constexpr short PV4 = PV/4;
    constexpr short PV8 = PV/8;
    constexpr short NW = 32;
    constexpr short NQ = Q/NSG;
    constexpr short SH = 2*C;
    constexpr short TS = 2*SH;
    constexpr short T = DK + 2*PV;
    threadgroup q_t * sq = (threadgroup q_t *) (shmem_f16 + 0*T);
    threadgroup q4_t * sq4 = (threadgroup q4_t *) (shmem_f16 + 0*T);
    threadgroup o_t * so = (threadgroup o_t *) (shmem_f16 + 0*T + Q*DK);
    threadgroup o4_t * so4 = (threadgroup o4_t *) (shmem_f16 + 0*T + Q*DK);
    threadgroup s_t * ss = (threadgroup s_t *) (shmem_f16 + Q*T);
    threadgroup s2_t * ss2 = (threadgroup s2_t *) (shmem_f16 + Q*T);
    threadgroup k_t * sk = (threadgroup k_t *) (shmem_f16 + sgitg*(4*16*KV) + Q*T + Q*TS);
    threadgroup k4x4_t * sk4x4 = (threadgroup k4x4_t *) (shmem_f16 + sgitg*(4*16*KV) + Q*T + Q*TS);
    threadgroup v_t * sv = (threadgroup v_t *) (shmem_f16 + sgitg*(4*16*KV) + Q*T + Q*TS);
    threadgroup v4x4_t * sv4x4 = (threadgroup v4x4_t *) (shmem_f16 + sgitg*(4*16*KV) + Q*T + Q*TS);
    threadgroup half2 * sm2 = (threadgroup half2 *) (shmem_f16 + Q*T + 2*C);
    device const half2 * pm2[NQ];
#pragma clang loop unroll(full)
    for (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;
        pm2[jj] = (device const half2 *) ((device const char *) mask + (iq1 + j)*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);
    }
    {
        const int32_t nblk1 = ((args.ne01 + Q - 1)/Q);
        const int32_t nblk0 = ((args.ne11 + C - 1)/C);
        blk += (((iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*nblk1 + iq1/Q)*nblk0;
    }
    {
        q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;
        const short ikv2 = iq2/(args.ne02/args.ne_12_2);
        const short ikv3 = iq3/(args.ne03/args.ne_12_3);
        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }
#pragma clang loop unroll(full)
    for (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;
        device const float4 * q4 = (device const float4 *) ((device const char *) q + j*args.nb01);
        for (short i = tiisg; i < DK4; i += NW) {
            if (iq1 + j < args.ne01) {
                sq4[j*DK4 + i] = (q4_t) q4[i];
            } else {
                sq4[j*DK4 + i] = 0;
            }
        }
    }
#pragma clang loop unroll(full)
    for (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;
        for (short i = tiisg; i < DV4; i += NW) {
            so4[j*PV4 + i] = 0;
        }
        for (short i = tiisg; i < SH; i += NW) {
            ss[j*SH + i] = 0.0f;
        }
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
        for (int ic0 = 0; ; ++ic0) {
            int ic = ic0*C;
            if (ic >= args.ne11) {
                break;
            }
            if (FC_flash_attn_ext_has_kvpad && ic + C > args.ne11) {
                k = pad;
                v = k + args.nb11*C*args.ne_12_2*args.ne_12_3;
                mask = v + args.nb21*C*args.ne_12_2*args.ne_12_3;
                const short ikv2 = iq2/(args.ne02/args.ne_12_2);
                const short ikv3 = iq3/(args.ne03/args.ne_12_3);
                k += (ikv2 + ikv3*args.ne_12_2)*args.nb11*C;
                v += (ikv2 + ikv3*args.ne_12_2)*args.nb21*C;
                if (!FC_flash_attn_ext_has_mask) {
                    threadgroup half * sm = (threadgroup half *) (sm2);
#pragma clang loop unroll(full)
                    for (short jj = 0; jj < NQ; ++jj) {
                        const short j = jj*NSG + sgitg;
                        for (short i = tiisg; i < C; i += NW) {
                            if (ic + i >= args.ne11) {
                                sm[2*j*SH + i] = -MAXHALF;
                            }
                        }
                    }
                } else {
#pragma clang loop unroll(full)
                    for (short jj = 0; jj < NQ; ++jj) {
                        const short j = jj*NSG + sgitg;
                        pm2[jj] = (device const half2 *) ((device const half *) mask +
                                (iq1 + j)*C +
                                (iq2%args.ne32)*(C*args.ne31) +
                                (iq3%args.ne33)*(C*args.ne31*args.ne32));
                    }
                }
                ic = 0;
            }
            char blk_cur = 1;
            if (FC_flash_attn_ext_has_mask) {
                blk_cur = blk[ic0];
                if (blk_cur == 0) {
#pragma clang loop unroll(full)
                    for (short jj = 0; jj < NQ; ++jj) {
                        pm2[jj] += NW;
                    }
                    continue;
                }
                if (blk_cur == 1) {
#pragma clang loop unroll(full)
                    for (short jj = 0; jj < NQ; ++jj) {
                        const short j = jj*NSG + sgitg;
                        if (FC_flash_attn_ext_bc_mask) {
                            sm2[j*SH + tiisg] = (iq1 + j) < args.ne31 ? pm2[jj][tiisg] : half2(-MAXHALF, -MAXHALF);
                        } else {
                            sm2[j*SH + tiisg] = pm2[jj][tiisg];
                        }
                        pm2[jj] += NW;
                    }
                } else if (blk_cur == 2) {
#pragma clang loop unroll(full)
                    for (short jj = 0; jj < NQ; ++jj) {
                        pm2[jj] += NW;
                    }
                }
            }
            if (is_same<kd4x4_t, k4x4_t>::value) {
                device const k_t * pk = (device const k_t *) (k + ic*args.nb11);
                threadgroup const q_t * pq = sq;
                threadgroup s_t * ps = ss;
                pk += sgitg*(8*(FC_flash_attn_ext_ns10));
                ps += sgitg*(8*1);
                static_assert((C/8) % NSG == 0, "");
                constexpr short NC = (C/8)/NSG;
#pragma clang loop unroll(full)
                for (short cc = 0; cc < NC; ++cc) {
                    qk8x8_t mqk = make_filled_simdgroup_matrix<qk_t, 8>((qk_t) 0.0f);
                    if (DK % 16 != 0) {
                        k8x8_t mk;
                        q8x8_t mq;
#pragma clang loop unroll(full)
                        for (short i = 0; i < DK8; ++i) {
                            simdgroup_barrier(mem_flags::mem_none);
                            simdgroup_load(mk, pk + 8*i, (FC_flash_attn_ext_ns10), 0, true);
                            simdgroup_load(mq, pq + 8*i, DK);
                            simdgroup_barrier(mem_flags::mem_none);
                            simdgroup_multiply_accumulate(mqk, mq, mk, mqk);
                        }
                    } else {
                        k8x8_t mk[2];
                        q8x8_t mq[2];

#pragma unroll (((DK8/2) < (4*NSG) ? (DK8/2) : (4*NSG)))

                        for (short i = 0; i < DK8/2; ++i) {
                            simdgroup_barrier(mem_flags::mem_none);
                            simdgroup_load(mq[0], pq + 0*8 + 16*i, DK);
                            simdgroup_load(mq[1], pq + 1*8 + 16*i, DK);
                            simdgroup_load(mk[0], pk + 0*8 + 16*i, (FC_flash_attn_ext_ns10), 0, true);
                            simdgroup_load(mk[1], pk + 1*8 + 16*i, (FC_flash_attn_ext_ns10), 0, true);
                            simdgroup_barrier(mem_flags::mem_none);
                            simdgroup_multiply_accumulate(mqk, mq[0], mk[0], mqk);
                            simdgroup_multiply_accumulate(mqk, mq[1], mk[1], mqk);
                        }
                    }
                    simdgroup_store(mqk, ps, SH, 0, false);
                    pk += 8*(NSG*(FC_flash_attn_ext_ns10));
                    ps += 8*(NSG);
                }
            } else {
                for (short ccc = 0; ccc < (C/8)/NSG; ++ccc) {
                    const short cc = ccc*NSG + sgitg;
                    const short tx = tiisg%4;
                    const short ty = tiisg/4;
                    qk8x8_t mqk = make_filled_simdgroup_matrix<qk_t, 8>((qk_t) 0.0f);
                    for (short ii = 0; ii < DK16; ii += 4) {
                        device const kd4x4_t * pk4x4 = (device const kd4x4_t *) (k + ((ic + 8*cc + ty)*args.nb11));
                        if (DK16%4 == 0) {
                            {
                                k4x4_t tmp;
                                deq_k(pk4x4 + (ii + tx)/nl_k, (ii + tx)%nl_k, tmp);
                                sk4x4[4*ty + tx] = tmp;
                            }
                            simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                            for (short k = 0; k < 4; ++k) {
                                k8x8_t mk;
                                q8x8_t mq;
                                simdgroup_load(mk, sk + 16*k + 0*8, 4*16, 0, true);
                                simdgroup_load(mq, sq + (2*(ii + k) + 0)*8, DK);
                                simdgroup_multiply_accumulate(mqk, mq, mk, mqk);
                                simdgroup_load(mk, sk + 16*k + 1*8, 4*16, 0, true);
                                simdgroup_load(mq, sq + (2*(ii + k) + 1)*8, DK);
                                simdgroup_multiply_accumulate(mqk, mq, mk, mqk);
                            }
                        } else {
                            if (ii + tx < DK16) {
                                k4x4_t tmp;
                                deq_k(pk4x4 + (ii + tx)/nl_k, (ii + tx)%nl_k, tmp);
                                sk4x4[4*ty + tx] = tmp;
                            }
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                            for (short k = 0; k < 4 && ii + k < DK16; ++k) {
                                k8x8_t mk;
                                q8x8_t mq;
                                simdgroup_load(mk, sk + 16*k + 0*8, 4*16, 0, true);
                                simdgroup_load(mq, sq + (2*(ii + k) + 0)*8, DK);
                                simdgroup_multiply_accumulate(mqk, mq, mk, mqk);
                                simdgroup_load(mk, sk + 16*k + 1*8, 4*16, 0, true);
                                simdgroup_load(mq, sq + (2*(ii + k) + 1)*8, DK);
                                simdgroup_multiply_accumulate(mqk, mq, mk, mqk);
                            }
                        }
                    }
                    simdgroup_store(mqk, ss + 8*cc, SH, 0, false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (short jj = 0; jj < NQ; ++jj) {
                const short j = jj*NSG + sgitg;
                const float m = M[jj];
                float2 s2 = ss2[j*SH/2 + tiisg]*args.scale;
                if (FC_flash_attn_ext_has_scap) {
                    s2 = args.logit_softcap*precise::tanh(s2);
                }
                if (blk_cur != 2) {
                    if (FC_flash_attn_ext_has_bias) {
                        s2 += s2_t(sm2[j*SH + tiisg])*slope;
                    } else {
                        s2 += s2_t(sm2[j*SH + tiisg]);
                    }
                }
                M[jj] = simd_max(max(M[jj], max(s2[0], s2[1])));
                const float ms = exp(m - M[jj]);
                const float2 vs2 = exp(s2 - M[jj]);
                S[jj] = S[jj]*ms + simd_sum(vs2[0] + vs2[1]);
                ss2[j*SH/2 + tiisg] = vs2;
                if (DV4 % NW == 0) {
#pragma clang loop unroll(full)
                    for (short ii = 0; ii < DV4/NW; ++ii) {
                        const short i = ii*NW + tiisg;
                        so4[j*PV4 + i] *= ms;
                    }
                } else {
                    for (short i = tiisg; i < DV4; i += NW) {
                        so4[j*PV4 + i] *= ms;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                if (is_same<vd4x4_t, v4x4_t>::value) {
                    static_assert(PV8 % NSG == 0, "");
                    constexpr short NO = PV8/NSG;
                    o8x8_t lo[NO];
                    {
                        auto sot = so + 8*sgitg;
#pragma clang loop unroll(full)
                        for (short ii = 0; ii < NO; ++ii) {
                            simdgroup_load(lo[ii], sot, PV, 0, false);
                            sot += 8*NSG;
                        }
                    }
                    {
                        device const v_t * pv = (device const v_t *) (v + ic*args.nb21);
                        pv += 8*sgitg;
                        if (DV <= 64) {
#pragma clang loop unroll(full)
                            for (short cc = 0; cc < C/8; ++cc) {
                                s8x8_t vs;
                                simdgroup_load(vs, ss + 8*cc, SH, 0, false);
#pragma clang loop unroll(full)
                                for (short ii = 0; ii < NO/2; ++ii) {
                                    v8x8_t mv[2];
                                    simdgroup_load(mv[0], pv + 0*NSG + 16*ii*NSG, (FC_flash_attn_ext_ns20), 0, false);
                                    simdgroup_load(mv[1], pv + 8*NSG + 16*ii*NSG, (FC_flash_attn_ext_ns20), 0, false);
                                    simdgroup_multiply_accumulate(lo[2*ii + 0], vs, mv[0], lo[2*ii + 0]);
                                    simdgroup_multiply_accumulate(lo[2*ii + 1], vs, mv[1], lo[2*ii + 1]);
                                }
                                pv += 8*(FC_flash_attn_ext_ns20);
                            }
                        } else {
                            constexpr short NC = (C/8)/2;
#pragma clang loop unroll(full)
                            for (short cc = 0; cc < NC; ++cc) {
                                s8x8_t vs[2];
                                simdgroup_load(vs[0], ss + 16*cc + 0, SH, 0, false);
                                simdgroup_load(vs[1], ss + 16*cc + 8, SH, 0, false);
#pragma clang loop unroll(full)
                                for (short ii = 0; ii < NO/2; ++ii) {
                                    v8x8_t mv[4];
                                    simdgroup_load(mv[0], pv + 0*NSG + 16*ii*NSG + 0*8*(FC_flash_attn_ext_ns20), (FC_flash_attn_ext_ns20), 0, false);
                                    simdgroup_load(mv[1], pv + 8*NSG + 16*ii*NSG + 0*8*(FC_flash_attn_ext_ns20), (FC_flash_attn_ext_ns20), 0, false);
                                    simdgroup_load(mv[2], pv + 0*NSG + 16*ii*NSG + 1*8*(FC_flash_attn_ext_ns20), (FC_flash_attn_ext_ns20), 0, false);
                                    simdgroup_load(mv[3], pv + 8*NSG + 16*ii*NSG + 1*8*(FC_flash_attn_ext_ns20), (FC_flash_attn_ext_ns20), 0, false);
                                    simdgroup_multiply_accumulate(lo[2*ii + 0], vs[0], mv[0], lo[2*ii + 0]);
                                    simdgroup_multiply_accumulate(lo[2*ii + 1], vs[0], mv[1], lo[2*ii + 1]);
                                    simdgroup_multiply_accumulate(lo[2*ii + 0], vs[1], mv[2], lo[2*ii + 0]);
                                    simdgroup_multiply_accumulate(lo[2*ii + 1], vs[1], mv[3], lo[2*ii + 1]);
                                }
                                pv += 2*8*(FC_flash_attn_ext_ns20);
                            }
                        }
                    }
                    {
                        auto sot = so + 8*sgitg;
#pragma clang loop unroll(full)
                        for (short ii = 0; ii < NO; ++ii) {
                            simdgroup_store(lo[ii], sot, PV, 0, false);
                            sot += 8*NSG;
                        }
                    }
                } else {
                    const short tx = tiisg%4;
                    const short ty = tiisg/4;
                    for (short cc = 0; cc < C/8; ++cc) {
                        s8x8_t vs;
                        simdgroup_load(vs, ss + 8*cc, SH, 0, false);
                        for (short ii = 4*sgitg; ii < DV16; ii += 4*NSG) {
                            device const vd4x4_t * pv4x4 = (device const vd4x4_t *) (v + ((ic + 8*cc + ty)*args.nb21));
                            if (DV16%4 == 0) {
                                {
                                    v4x4_t tmp;
                                    deq_v(pv4x4 + (ii + tx)/nl_v, (ii + tx)%nl_v, tmp);
                                    sv4x4[4*ty + tx] = tmp;
                                }
                                simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                                for (short k = 0; k < 4; ++k) {
                                    v8x8_t mv[2];
                                    o8x8_t lo[2];
                                    simdgroup_load(mv[0], sv + 16*k + 0*8, 4*16, 0, false);
                                    simdgroup_load(mv[1], sv + 16*k + 1*8, 4*16, 0, false);
                                    simdgroup_load(lo[0], so + 8*(2*(ii + k) + 0), PV, 0, false);
                                    simdgroup_load(lo[1], so + 8*(2*(ii + k) + 1), PV, 0, false);
                                    simdgroup_multiply_accumulate(lo[0], vs, mv[0], lo[0]);
                                    simdgroup_multiply_accumulate(lo[1], vs, mv[1], lo[1]);
                                    simdgroup_store(lo[0], so + 8*(2*(ii + k) + 0), PV, 0, false);
                                    simdgroup_store(lo[1], so + 8*(2*(ii + k) + 1), PV, 0, false);
                                }
                            } else {
                                if (ii + tx < DV16) {
                                    v4x4_t tmp;
                                    deq_v(pv4x4 + (ii + tx)/nl_v, (ii + tx)%nl_v, tmp);
                                    sv4x4[4*ty + tx] = tmp;
                                }
                                simdgroup_barrier(mem_flags::mem_threadgroup);
                                for (short k = 0; k < 4 && ii + k < DV16; ++k) {
                                    v8x8_t mv[2];
                                    o8x8_t lo[2];
                                    simdgroup_load(mv[0], sv + 16*k + 0*8, 4*16, 0, false);
                                    simdgroup_load(mv[1], sv + 16*k + 1*8, 4*16, 0, false);
                                    simdgroup_load(lo[0], so + 8*(2*(ii + k) + 0), PV, 0, false);
                                    simdgroup_load(lo[1], so + 8*(2*(ii + k) + 1), PV, 0, false);
                                    simdgroup_multiply_accumulate(lo[0], vs, mv[0], lo[0]);
                                    simdgroup_multiply_accumulate(lo[1], vs, mv[1], lo[1]);
                                    simdgroup_store(lo[0], so + 8*(2*(ii + k) + 0), PV, 0, false);
                                    simdgroup_store(lo[1], so + 8*(2*(ii + k) + 1), PV, 0, false);
                                }
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (FC_flash_attn_ext_has_sinks) {
#pragma clang loop unroll(full)
            for (short jj = 0; jj < NQ; ++jj) {
                const short j = jj*NSG + sgitg;
                const float m = M[jj];
                const float s = tiisg == 0 ? ((device const float *) sinks)[iq2] : -FLT_MAX/2;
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
        if (DV4 % NW == 0) {
#pragma clang loop unroll(full)
            for (short ii = 0; ii < DV4/NW; ++ii) {
                const short i = ii*NW + tiisg;
                dst4[i] = (float4) so4[j*PV4 + i]*scale;
            }
        } else {
            for (short i = tiisg; i < DV4; i += NW) {
                dst4[i] = (float4) so4[j*PV4 + i]*scale;
            }
        }
    }
}
template<
    typename q_t,
    typename q4_t,
    typename q8x8_t,
    typename k_t,
    typename k4x4_t,
    typename k8x8_t,
    typename v_t,
    typename v4x4_t,
    typename v8x8_t,
    typename qk_t,
    typename qk8x8_t,
    typename s_t,
    typename s2_t,
    typename s8x8_t,
    typename o_t,
    typename o4_t,
    typename o8x8_t,
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread k4x4_t &),
    typename vd4x4_t,
    short nl_v,
    void (*deq_v)(device const vd4x4_t *, short, thread v4x4_t &),
    short DK,
    short DV,
    short Q = 8,
    short C = 64>
kernel void kernel_flash_attn_ext(
        constant ds4_metal_args_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device const char * blk,
        device char * dst,
        threadgroup half * shmem_f16 [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    switch (FC_flash_attn_ext_nsg) {
        case 4: kernel_flash_attn_ext_impl<q_t, q4_t, q8x8_t, k_t, k4x4_t, k8x8_t, v_t, v4x4_t, v8x8_t, qk_t, qk8x8_t, s_t, s2_t, s8x8_t, o_t, o4_t, o8x8_t, kd4x4_t, nl_k, deq_k, vd4x4_t, nl_v, deq_v, DK, DV, Q, C, 4>(args, q, k, v, mask, sinks, pad, blk, dst, shmem_f16, tgpig, tiisg, sgitg); break;
        case 8: kernel_flash_attn_ext_impl<q_t, q4_t, q8x8_t, k_t, k4x4_t, k8x8_t, v_t, v4x4_t, v8x8_t, qk_t, qk8x8_t, s_t, s2_t, s8x8_t, o_t, o4_t, o8x8_t, kd4x4_t, nl_k, deq_k, vd4x4_t, nl_v, deq_v, DK, DV, Q, C, 8>(args, q, k, v, mask, sinks, pad, blk, dst, shmem_f16, tgpig, tiisg, sgitg); break;
    }
}
typedef decltype(kernel_flash_attn_ext<half, half4, simdgroup_half8x8, half, half4x4, simdgroup_half8x8, half, half4x4, simdgroup_half8x8, float, simdgroup_float8x8, float, float2, simdgroup_float8x8, float, float4, simdgroup_float8x8, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 512, 512>) flash_attn_ext_dk512_t;
typedef decltype(kernel_flash_attn_ext<half, half4, simdgroup_half8x8, half, half4x4, simdgroup_half8x8, half, half4x4, simdgroup_half8x8, float, simdgroup_float8x8, float, float2, simdgroup_float8x8, float, float4, simdgroup_float8x8, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 256, 256>) flash_attn_ext_dk256_t;
constant bool FC_flash_attn_ext_vec_has_mask [[function_constant(400 + 0)]];
constant bool FC_flash_attn_ext_vec_has_sinks [[function_constant(400 + 1)]];
constant bool FC_flash_attn_ext_vec_has_bias [[function_constant(400 + 2)]];
constant bool FC_flash_attn_ext_vec_has_scap [[function_constant(400 + 3)]];
constant bool FC_flash_attn_ext_vec_has_kvpad [[function_constant(400 + 4)]];
constant bool FC_flash_attn_ext_vec_shared_kvpad [[function_constant(400 + 5)]];
constant int32_t FC_flash_attn_ext_vec_ns10 [[function_constant(400 + 20)]];
constant int32_t FC_flash_attn_ext_vec_ns20 [[function_constant(400 + 21)]];
constant int32_t FC_flash_attn_ext_vec_nsg [[function_constant(400 + 22)]];
constant int32_t FC_flash_attn_ext_vec_nwg [[function_constant(400 + 23)]];
template<
    typename q4_t,
    typename k4_t,
    typename v4_t,
    typename qk_t,
    typename s_t,
    typename s4_t,
    typename o4_t,
    typename kd4_t,
    short nl_k,
    void (*deq_k_t4)(device const kd4_t *, short, thread k4_t &),
    typename vd4_t,
    short nl_v,
    void (*deq_v_t4)(device const vd4_t *, short, thread v4_t &),
    short DK,
    short DV,
    short NE = 4,
    short Q = 1,
    short C = 32>
kernel void kernel_flash_attn_ext_vec(
        constant ds4_metal_args_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device char * dst,
        threadgroup half * shmem_f16 [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    static_assert(DK % 32 == 0, "DK must be divisible by 32");
    static_assert(DV % 32 == 0, "DV must be divisible by 32");
    const short iwg = tgpig[2]%(FC_flash_attn_ext_vec_nwg);
    const ushort iq3 = tgpig[2]/(FC_flash_attn_ext_vec_nwg);
    const ushort iq2 = tgpig[1];
    const ushort iq1 = tgpig[0];
    constexpr short DK4 = DK/4;
    constexpr short DV4 = DV/4;
    constexpr short PK = (((DK) + (128) - 1) & ~((128) - 1));
    constexpr short PK4 = PK/4;
    constexpr short PV = (((DV) + (128) - 1) & ~((128) - 1));
    constexpr short PV4 = PV/4;
    constexpr short NW = 32;
    constexpr short NL = NW/NE;
    constexpr short SH = 4*C;
    static_assert(DK4 % NL == 0, "DK4 must be divisible by NL");
    static_assert(DV4 % NL == 0, "DV4 must be divisible by NL");
    threadgroup q4_t * sq4 = (threadgroup q4_t *) (shmem_f16 + 0*PK);
    threadgroup s_t * ss = (threadgroup s_t *) (shmem_f16 + sgitg*SH + (FC_flash_attn_ext_vec_nsg)*PK);
    threadgroup s4_t * ss4 = (threadgroup s4_t *) (shmem_f16 + sgitg*SH + (FC_flash_attn_ext_vec_nsg)*PK);
    threadgroup half * sm = (threadgroup half *) (shmem_f16 + sgitg*SH + 2*C + (FC_flash_attn_ext_vec_nsg)*PK);
    threadgroup o4_t * so4 = (threadgroup o4_t *) (shmem_f16 + 2*sgitg*PV + (FC_flash_attn_ext_vec_nsg)*PK + (FC_flash_attn_ext_vec_nsg)*SH);
    so4 += tiisg;
    {
        q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;
        const short ikv2 = iq2/(args.ne02/args.ne_12_2);
        const short ikv3 = iq3/(args.ne03/args.ne_12_3);
        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }
    device const float4 * q4 = (device const float4 *) ((device const char *) q);
    if (iq1 < args.ne01) {
        for (short i = tiisg; i < PK4; i += NW) {
            if (i < DK4) {
                sq4[i] = (q4_t) q4[i];
            } else {
                sq4[i] = (q4_t) 0.0f;
            }
        }
    }
    for (short i = 0; i < DV4/NL; ++i) {
        so4[i*NL] = (o4_t) 0.0f;
    }
    for (short i = tiisg; i < SH/4; i += NW) {
        ss4[i] = (s4_t) 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float S = 0.0f;
        float M = -FLT_MAX/2;
        const short tx = tiisg%NL;
        const short ty = tiisg/NL;
        device const half * pm = (device const half *) (mask + iq1*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);
        float slope = 1.0f;
        if (FC_flash_attn_ext_vec_has_bias) {
            const short h = iq2;
            const float base = h < args.n_head_log2 ? args.m0 : args.m1;
            const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;
            slope = pow(base, exph);
        }
        for (int ic0 = iwg*(FC_flash_attn_ext_vec_nsg) + sgitg; ; ic0 += (FC_flash_attn_ext_vec_nwg)*(FC_flash_attn_ext_vec_nsg)) {
            int ic = ic0*C;
            if (ic >= args.ne11) {
                break;
            }
            if (FC_flash_attn_ext_vec_has_kvpad && ic + C > args.ne11) {
                k = pad;
                if (FC_flash_attn_ext_vec_shared_kvpad) {
                    v = k;
                    mask = k + args.nb11*C*args.ne_12_2*args.ne_12_3 +
                        args.nb21*C*args.ne_12_2*args.ne_12_3;
                } else {
                    v = k + args.nb11*C*args.ne_12_2*args.ne_12_3;
                    mask = v + args.nb21*C*args.ne_12_2*args.ne_12_3;
                }
                const short ikv2 = iq2/(args.ne02/args.ne_12_2);
                const short ikv3 = iq3/(args.ne03/args.ne_12_3);
                k += (ikv2 + ikv3*args.ne_12_2)*args.nb11*C;
                v += (ikv2 + ikv3*args.ne_12_2)*args.nb21*C;
                if (!FC_flash_attn_ext_vec_has_mask) {
                    if (ic + tiisg >= args.ne11) {
                        sm[tiisg] = -MAXHALF;
                    }
                } else {
                    pm = (device const half *) (mask) +
                        iq1*C +
                        (iq2%args.ne32)*(C*args.ne31) +
                        (iq3%args.ne33)*(C*args.ne31*args.ne32);
                }
                ic = 0;
            }
            if (FC_flash_attn_ext_vec_has_mask) {
                sm[tiisg] = pm[ic + tiisg];
            }
            if (simd_max(sm[tiisg]) <= -MAXHALF) {
                continue;
            }
            {
                device const k4_t * pk4 = (device const k4_t *) (k + ic*args.nb11);
                threadgroup const q4_t * pq4 = sq4;
                pk4 += ty*(FC_flash_attn_ext_vec_ns10)/4 + tx;
                pq4 += tx;
                qk_t mqk[C/NE] = { [ 0 ... C/NE - 1] = 0.0f };
#pragma clang loop unroll(full)
                for (short cc = 0; cc < C/NE; ++cc) {
                    if (is_same<kd4_t, k4_t>::value) {
#pragma clang loop unroll(full)
                        for (short ii = 0; ii < DK4/NL; ++ii) {
                            mqk[cc] += dot((float4) pk4[cc*NE*(FC_flash_attn_ext_vec_ns10)/4 + ii*NL], (float4) pq4[ii*NL]);
                        }
                    } else {
                        device const kd4_t * pk = (device const kd4_t *) (k + ((ic + NE*cc + ty)*args.nb11));
                        k4_t mk;
#pragma clang loop unroll(full)
                        for (short ii = 0; ii < DK4/NL; ++ii) {
                            const short i = ii*NL + tx;
                            deq_k_t4(pk + i/nl_k, i%nl_k, mk);
                            mqk[cc] += dot((float4) mk, (float4) sq4[i]);
                        }
                    }
                    if (NE == 1) {
                        mqk[cc] = simd_sum(mqk[cc]);
                    } else {
                        if (NE <= 1) {
                            mqk[cc] += simd_shuffle_down(mqk[cc], 16);
                        }
                        if (NE <= 2) {
                            mqk[cc] += simd_shuffle_down(mqk[cc], 8);
                        }
                        if (NE <= 4) {
                            mqk[cc] += simd_shuffle_down(mqk[cc], 4);
                        }
                        if (NE <= 8) {
                            mqk[cc] += simd_shuffle_down(mqk[cc], 2);
                        }
                        if (NE <= 16) {
                            mqk[cc] += simd_shuffle_down(mqk[cc], 1);
                        }
                        mqk[cc] = simd_shuffle(mqk[cc], NL*ty);
                    }
                }
                if (FC_flash_attn_ext_vec_has_mask &&
                   !FC_flash_attn_ext_vec_has_scap &&
                   !FC_flash_attn_ext_vec_has_bias) {
                    ss[NE*tx + ty] = fma(mqk[tx], args.scale, (qk_t) sm[NE*tx + ty]);
                } else {
                    mqk[tx] *= args.scale;
                    if (FC_flash_attn_ext_vec_has_scap) {
                        mqk[tx] = args.logit_softcap*precise::tanh(mqk[tx]);
                    }
                    if (FC_flash_attn_ext_vec_has_bias) {
                        mqk[tx] += (qk_t) sm[NE*tx + ty]*slope;
                    } else {
                        mqk[tx] += (qk_t) sm[NE*tx + ty];
                    }
                    ss[NE*tx + ty] = mqk[tx];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            {
                const float m = M;
                const float s = ss[tiisg];
                M = simd_max(max(M, s));
                const float ms = exp(m - M);
                const float vs = exp(s - M);
                S = S*ms + simd_sum(vs);
                ss[tiisg] = vs;
                if ((DV4/NL % NW == 0) || ty == 0) {
#pragma clang loop unroll(full)
                    for (short ii = 0; ii < DV4/NL; ++ii) {
                        so4[ii*NL] *= ms;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            {
                o4_t lo[DV4/NL];
#pragma clang loop unroll(full)
                for (short ii = 0; ii < DV4/NL; ++ii) {
                    lo[ii] = 0.0f;
                }
                if (is_same<vd4_t, v4_t>::value) {
                    device const v4_t * pv4 = (device const v4_t *) (v + ic*args.nb21);
                    pv4 += ty*(FC_flash_attn_ext_vec_ns20)/4 + tx;
                    const auto sst = ss + ty;
#pragma clang loop unroll(full)
                    for (short cc = 0; cc < C/NE; ++cc) {
#pragma clang loop unroll(full)
                        for (short ii = 0; ii < DV4/NL; ++ii) {
                            lo[ii] += o4_t(float4(pv4[cc*NE*(FC_flash_attn_ext_vec_ns20)/4 + ii*NL])*float4(sst[cc*NE]));
                        }
                    }
                } else {
#pragma clang loop unroll(full)
                    for (short cc = 0; cc < C/NE; ++cc) {
                        device const vd4_t * pv4 = (device const vd4_t *) (v + ((ic + NE*cc + ty)*args.nb21));
#pragma clang loop unroll(full)
                        for (short ii = 0; ii < DV4/NL; ++ii) {
                            const short i = ii*NL + tx;
                            v4_t mv;
                            deq_v_t4(pv4 + i/nl_v, i%nl_v, mv);
                            lo[ii] += o4_t(float4(mv)*float4(ss[NE*cc + ty]));
                        }
                    }
                }
#pragma clang loop unroll(full)
                for (short ii = 0; ii < DV4/NL; ++ii) {
                    if (NE > 1) {
                        lo[ii][0] += simd_shuffle_down(lo[ii][0], 16);
                        lo[ii][1] += simd_shuffle_down(lo[ii][1], 16);
                        lo[ii][2] += simd_shuffle_down(lo[ii][2], 16);
                        lo[ii][3] += simd_shuffle_down(lo[ii][3], 16);
                    }
                    if (NE > 2) {
                        lo[ii][0] += simd_shuffle_down(lo[ii][0], 8);
                        lo[ii][1] += simd_shuffle_down(lo[ii][1], 8);
                        lo[ii][2] += simd_shuffle_down(lo[ii][2], 8);
                        lo[ii][3] += simd_shuffle_down(lo[ii][3], 8);
                    }
                    if (NE > 4) {
                        lo[ii][0] += simd_shuffle_down(lo[ii][0], 4);
                        lo[ii][1] += simd_shuffle_down(lo[ii][1], 4);
                        lo[ii][2] += simd_shuffle_down(lo[ii][2], 4);
                        lo[ii][3] += simd_shuffle_down(lo[ii][3], 4);
                    }
                    if (NE > 8) {
                        lo[ii][0] += simd_shuffle_down(lo[ii][0], 2);
                        lo[ii][1] += simd_shuffle_down(lo[ii][1], 2);
                        lo[ii][2] += simd_shuffle_down(lo[ii][2], 2);
                        lo[ii][3] += simd_shuffle_down(lo[ii][3], 2);
                    }
                    if (NE > 16) {
                        lo[ii][0] += simd_shuffle_down(lo[ii][0], 1);
                        lo[ii][1] += simd_shuffle_down(lo[ii][1], 1);
                        lo[ii][2] += simd_shuffle_down(lo[ii][2], 1);
                        lo[ii][3] += simd_shuffle_down(lo[ii][3], 1);
                    }
                }
                if ((DV4/NL % NW == 0) || ty == 0) {
#pragma clang loop unroll(full)
                    for (short ii = 0; ii < DV4/NL; ++ii) {
                        so4[ii*NL] += lo[ii];
                    }
                }
            }
        }
        if (FC_flash_attn_ext_vec_has_sinks && sgitg == 0 && iwg == 0) {
            const float m = M;
            const float s = tiisg == 0 ? ((device const float *) sinks)[iq2] : -FLT_MAX/2;
            M = simd_max(max(M, s));
            const float ms = exp(m - M);
            const float vs = exp(s - M);
            S = S*ms + simd_sum(vs);
            if ((DV4/NL % NW == 0) || ty == 0) {
#pragma clang loop unroll(full)
                for (short ii = 0; ii < DV4/NL; ++ii) {
                    so4[ii*NL] *= ms;
                }
            }
        }
        if (tiisg == 0) {
            ss[0] = (s_t) S;
            ss[1] = (s_t) M;
        }
    }
    so4 -= tiisg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short r = (FC_flash_attn_ext_vec_nsg)/2; r > 0; r >>= 1) {
        if (sgitg < r) {
            const float S0 = ss[ 0];
            const float S1 = ss[r*(SH/2) + 0];
            const float M0 = ss[ 1];
            const float M1 = ss[r*(SH/2) + 1];
            const float M = max(M0, M1);
            const float ms0 = exp(M0 - M);
            const float ms1 = exp(M1 - M);
            const float S = S0*ms0 + S1*ms1;
            if (tiisg == 0) {
                ss[0] = S;
                ss[1] = M;
            }
            for (short i = tiisg; i < DV4; i += NW) {
                so4[i] = so4[i]*ms0 + so4[i + r*PV4]*ms1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sgitg == 0) {
        const int64_t nrows = args.ne3*args.ne2*args.ne1;
        const int64_t rid = iq3*args.ne2*args.ne1 + iq2 + iq1*args.ne1;
        device float4 * dst4 = (device float4 *) dst;
        device float * dst1 = (device float *) dst + nrows*DV*(FC_flash_attn_ext_vec_nwg);
        const float S = (FC_flash_attn_ext_vec_nwg) == 1 ? (ss[0] == 0.0f ? 0.0f : 1.0f/ss[0]) : 1.0f;
        for (short i = tiisg; i < DV4; i += NW) {
            dst4[rid*DV4*(FC_flash_attn_ext_vec_nwg) + (FC_flash_attn_ext_vec_nwg)*i + iwg] = (float4) so4[i]*S;
        }
        if ((FC_flash_attn_ext_vec_nwg) > 1) {
            if (tiisg == 0) {
                dst1[rid*(2*(FC_flash_attn_ext_vec_nwg)) + 2*iwg + 0] = ss[0];
                dst1[rid*(2*(FC_flash_attn_ext_vec_nwg)) + 2*iwg + 1] = ss[1];
            }
        }
    }
}
typedef decltype(kernel_flash_attn_ext_vec<half4, half4, half4, float, float, float4, float4, half4, 1, dequantize_f16_t4, half4, 1, dequantize_f16_t4, 128, 128, 4>) flash_attn_ext_vec_t;
static inline half llms_q4s_dec(uchar k) { return as_type<half>((ushort)(((ushort)(k & 0x80u) << 8) | ((ushort)(k & 0x7Fu) << 7))) * 4.0h; }
struct llms_q4s { device const uchar * p; half operator[](int i) const { return llms_q4s_dec(p[i]); } };
constant short FC_mul_mv_nsg [[function_constant(600 + 0)]];
constant short FC_mul_mv_nxpsg [[function_constant(600 + 1)]];
struct ds4_metal_args_mul_mv {
    int ne00;
    int ne01;
    int ne02;
    ulong nb00;
    ulong nb01;
    ulong nb02;
    ulong nb03;
    int ne10;
    int ne11;
    int ne12;
    ulong nb10;
    ulong nb11;
    ulong nb12;
    ulong nb13;
    int ne0;
    int ne1;
    int nr0;
    short r2;
    short r3;
};
struct ds4_metal_args_mul_mm {
    int32_t ne00;
    int32_t ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t ne0;
    int32_t ne1;
    int16_t r2;
    int16_t r3;
};
struct ds4_metal_args_mul_mv_ext {
    int32_t ne00;
    int32_t ne01;
    int32_t ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne10;
    int32_t ne11;
    int32_t ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t ne0;
    int32_t ne1;
    int16_t r2;
    int16_t r3;
};
template<short NR0>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    constexpr short NW = 32;
    threadgroup float * shmem_f32[NR0];
    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;
        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }
        sumf[row] = simd_sum(sumf[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            dst_f32[r0 + row] = tot;
        }
    }
}
template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * shmem,
        uint3 tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = 32;
    constexpr short NQ = 8;
    const int nb = args.ne00/32;
    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;
    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;
    device const float * y = (device const float *) (src1 + offset1);
    device const block_q8_0 * ax[NR0];
#pragma clang loop unroll(full)
    for (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }
    float sumf[NR0] = { 0.f };
    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);
    const int ib0 = sgitg*NQ + ix;
    float yl[NQ];
    device const float * yb = y + ib0*32 + il*NQ;
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }
        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;
            float sumq = 0.f;
#pragma clang loop unroll(full)
            for (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }
            sumf[row] += sumq*ax[row][ib].d;
        }
        yb += NSG*NQ*32;
    }
    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;
    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}
template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * shmem,
        uint3 tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = 32;
    constexpr short NB = 32;
    constexpr short NF = 8;
    const int nb = args.ne00/NB;
    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;
    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;
    device const T1 * y = (device const T1 *) (src1 + offset1);
    device const T0 * ax[NR0];
#pragma clang loop unroll(full)
    for (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
        ax[row] = (device const T0 *) ((device char *) src0 + offset0);
    }
    float sumf[NR0] = { 0.f };
    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib0 = sgitg*NF + ix;
    T1 yl[NF];
    device const T1 * yb = y + (ib0*NB + il*NF);
    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF; ++i) {
            yl[i] = yb[i];
        }
        for (short row = 0; row < NR0; row++) {
            device const T0 * xb = ax[row] + (ib*NB + il*NF);
            float sumq = 0.f;
#pragma clang loop unroll(full)
            for (short i = 0; i < NF; ++i) {
                sumq += xb[i] * yl[i];
            }
            sumf[row] += sumq;
        }
        yb += NSG*NF*NW;
    }
    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }
    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;
    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}
template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * shmem,
        uint3 tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 2: kernel_mul_mv_t_t_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_t_t_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}
template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_disp<T0, T1, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}
typedef decltype(kernel_mul_mv_t_t<half, half>) mul_mv_t_t;
template<typename T0, typename T04, typename T1, typename T14, short NR0, typename args_t>
void kernel_mul_mv_t_t_4_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * shmem,
        uint3 tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = 32;
    constexpr short NB = 32;
    constexpr short NF = 16;
    constexpr short NF4 = NF/4;
    const int nb = args.ne00/NB;
    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;
    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;
    device const T1 * y = (device const T1 *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);
    device const T0 * ax [NR0];
    device const T04 * ax4[NR0];
#pragma clang loop unroll(full)
    for (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
        ax [row] = (device const T0 *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }
    float sumf[NR0] = { 0.f };
    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib0 = sgitg*NF + ix;
    T14 yl4[NF4];
    device const T14 * yb4 = y4 + (ib0*NB + il*NF)/4;
    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }
        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;
            float sumq = 0.f;
#pragma clang loop unroll(full)
            for (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }
            sumf[row] += sumq;
        }
        yb4 += NSG*NF*NW/4;
    }
    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }
    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;
    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}
template<typename T0, typename T04, typename T1, typename T14, typename args_t>
void kernel_mul_mv_t_t_4_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * shmem,
        uint3 tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 1: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}
template<typename T0, typename T04, typename T1, typename T14>
kernel void kernel_mul_mv_t_t_4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T04, T1, T14, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}
typedef decltype(kernel_mul_mv_t_t_4<half, half4, half, half4>) mul_mv_t_t_4;
template [[host_name("kernel_mul_mv_f32_f32_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float, float4, float, float4>;
template [[host_name("kernel_mul_mv_f16_f32_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half, half4, float, float4>;
template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_short_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        uint3 tgpig,
        ushort tiisg) {
    const int r0 = tgpig.x*32 + tiisg;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    if (r0 >= args.ne01) {
        return;
    }
    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;
    const uint64_t offset0 = r0*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    device const T0 * x = (device const T0 *) (src0 + offset0);
    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1;
    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;
    device const T1 * y = (device const T1 *) (src1 + offset1);
    float res = 0.0f;
    for (int i = 0; i < args.ne00; ++i) {
        res += (float) x[i] * (float) y[i];
    }
    dst_f32[(uint64_t)r1*args.ne0 + r0] = res;
}
template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_short(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    kernel_mul_mv_t_t_short_impl<T0, T1, constant ds4_metal_args_mul_mv &>(
        args,
        src0,
        src1,
        dst,
        tgpig,
        tiisg);
}
typedef decltype(kernel_mul_mv_t_t_short<half, half>) mul_mv_t_t_short_t;
template <typename type4x4>
void dequantize_f32(device const float4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}
template <typename type4x4>
void dequantize_f16(device const half4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}
template <typename type4>
void dequantize_q8_0_t4(device const block_q8_0 *xb, short il, thread type4 & reg) {
    device const int8_t * qs = ((device const int8_t *)xb->qs);
    const float d = xb->d;
    for (int i = 0; i < 4; i++) {
        reg[i] = (qs[4*(il%4) + i + 16*(il/4)] * d);
    }
}
template<short r1ptg, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_mul_mv_ext_q4_f32_impl(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;
    const short chpt = 4;
    const short nypsg = (32/nxpsg);
    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;
    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;
    const int i12 = i1m%args.ne12;
    const int i13 = i1m/args.ne12;
    const uint64_t offset0 = i01*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12 )*args.nb12 + (i13 )*args.nb13;
    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;
    device const float4 * y4[r1ptg];
    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }
    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };
    short cch = tx%chpb;
    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[chpt];

#pragma unroll(chpt)

        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4(xq, cch, lx[ch]);
            cch += nxpsg;
            if (cch >= chpb) {
                xq += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)

        for (short ch = 0; ch < chpt; ++ch) {

#pragma unroll(r1ptg)

            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] += dot(lx[ch], y4[ir1][ch*nxpsg]);
            }
        }

#pragma unroll(r1ptg)

        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 1);
        }
    }
    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;
            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}
template<short r1ptg, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_mul_mv_ext_q4_f32_disp(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4_f32_impl<r1ptg, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}
typedef decltype(kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0, 32, dequantize_q8_0_t4>) mul_mv_ext_q4_f32_t;
template<short r1ptg>
void kernel_mul_mv_ext_q8_0_pair_swiglu_f32_impl(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device char * dst_gate,
        device char * dst_up,
        device char * dst_mid,
        constant float &clamp_value,
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;
    const short chpt = 4;
    const short chpb = 8;
    const short nypsg = (32/nxpsg);
    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;
    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;
    const int i12 = i1m%args.ne12;
    const int i13 = i1m/args.ne12;
    const uint64_t offset0 = i01*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12 )*args.nb12 + (i13 )*args.nb13;
    device const block_q8_0 * xq_gate =
        (i01 < args.ne01) ? (device const block_q8_0 *)(src0_gate + offset0) + tx/chpb
                          : (device const block_q8_0 *)src0_gate;
    device const block_q8_0 * xq_up =
        (i01 < args.ne01) ? (device const block_q8_0 *)(src0_up + offset0) + tx/chpb
                          : (device const block_q8_0 *)src0_up;
    device const float4 * y4[r1ptg];
    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11)
            ? (device const float4 *)(src1 + offset1 + ir1*args.nb11) + tx
            : (device const float4 *)src1;
    }
    float sum_gate[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };
    float sum_up[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };
    short cch = tx%chpb;
    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lg[chpt];
        float4 lu[chpt];

#pragma unroll(chpt)

        for (short ch = 0; ch < chpt; ++ch) {
            dequantize_q8_0_t4(xq_gate, cch, lg[ch]);
            dequantize_q8_0_t4(xq_up, cch, lu[ch]);
            cch += nxpsg;
            if (cch >= chpb) {
                xq_gate += cch/chpb;
                xq_up += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)

        for (short ch = 0; ch < chpt; ++ch) {

#pragma unroll(r1ptg)

            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                const float4 y = y4[ir1][ch*nxpsg];
                sum_gate[ir1] += dot(lg[ch], y);
                sum_up[ir1] += dot(lu[ch], y);
            }
        }

#pragma unroll(r1ptg)

        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1], 16);
            sum_up[ir1] += simd_shuffle_down(sum_up[ir1], 16);
        }
        if (nxpsg >= 16) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1], 8);
            sum_up[ir1] += simd_shuffle_down(sum_up[ir1], 8);
        }
        if (nxpsg >= 8) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1], 4);
            sum_up[ir1] += simd_shuffle_down(sum_up[ir1], 4);
        }
        if (nxpsg >= 4) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1], 2);
            sum_up[ir1] += simd_shuffle_down(sum_up[ir1], 2);
        }
        if (nxpsg >= 2) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1], 1);
            sum_up[ir1] += simd_shuffle_down(sum_up[ir1], 1);
        }
    }
    if (tx == 0 && i01 < args.ne01) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            const uint64_t dst_base =
                (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;
            device float * gate_f32 = (device float *)dst_gate + dst_base;
            device float * up_f32 = (device float *)dst_up + dst_base;
            device float * mid_f32 = (device float *)dst_mid + dst_base;
            const float gate = sum_gate[ir1];
            const float up = sum_up[ir1];
            gate_f32[i01] = gate;
            up_f32[i01] = up;
            float g = gate;
            float u = up;
            if (clamp_value > 1.0e-6f) {
                g = min(g, clamp_value);
                u = clamp(u, -clamp_value, clamp_value);
            }
            const float silu = g / (1.0f + exp(-g));
            mid_f32[i01] = silu * u;
        }
    }
}
template<short r1ptg>
kernel void kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device char * dst_gate,
        device char * dst_up,
        device char * dst_mid,
        constant float &clamp_value,
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q8_0_pair_swiglu_f32_impl<r1ptg>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid, clamp_value,
            tgpig, tiisg, sgitg);
}
typedef decltype(kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<2>) mul_mv_ext_q8_0_pair_swiglu_f32_t;
constant bool FC_mul_mm_bc_inp [[function_constant(700 + 0)]];
constant bool FC_mul_mm_bc_out [[function_constant(700 + 1)]];
template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm(
        constant ds4_metal_args_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + 64u*32u*sizeof(S0));
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;
    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1;
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1;
    const short il0 = (tiitg % NL0);
    short il = il0;
    const int i12 = im%args.ne12;
    const int i13 = im/args.ne12;
    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const short offset1 = il0/nl;
    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;
    const short iy = 8*(tiitg % NL1);
    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);
    S0_8x8 ma[4];
    S1_8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;
                const short ib = 8*sx + sy;
                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;
                const short ib = 8*sx + sy;
                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }
        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;
                const short lx = i;
                const short ly = (tiitg/NL1)%8;
                const short ib = 4*sx + sy;
                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;
            const short ly = (tiitg/NL1)%8;
            const short ib = 4*sx + sy;
            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }
        il = (il + 2 < nl) ? il + 2 : il % 2;
        x = (il < 2) ? x + (2 + nl - 1)/nl : x;
        y += NK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));
#pragma clang loop unroll(full)
        for (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }
            lsma += 8*64;
            lsmb += 4*64;
        }
    }
    if (!FC_mul_mm_bc_out || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        device float * C = (device float *) dst +
            (r0 + 32*(sgitg & 1)) + (r1 + 16*(sgitg >> 1)) * args.ne0 + im*args.ne1*args.ne0;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*args.ne0*(i/4), args.ne0, 0, false);
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += NR1) {
                device float * D = (device float *) dst + r0 + (r1 + j)*args.ne0 + im*args.ne1*args.ne0;
                device float4 * D4 = (device float4 *) D;
                threadgroup float * C = temp_str + (j*NR0);
                threadgroup float4 * C4 = (threadgroup float4 *) C;
                int i = 0;
                for (; i < nr0/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }
                i *= 4;
                for (; i < nr0; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}
typedef decltype(kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_t;
template<typename T0, typename T04, short NR0, short NTOK>
void kernel_llms_mul_mv_t4_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * shmem,
        uint3 tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = 32;
    constexpr short NB = 32;
    constexpr short NF = 16;
    constexpr short NF4 = NF/4;
    const int nb = args.ne00/NB;
    const int r0 = tgpig.x*NR0;
    const int t0 = tgpig.y*NTOK;
    const int im = tgpig.z;
    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;
    device const T0 * ax [NR0];
    device const T04 * ax4[NR0];
#pragma clang loop unroll(full)
    for (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
        ax [row] = (device const T0 *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }
    float sumf[NTOK][NR0];
#pragma clang loop unroll(full)
    for (short t = 0; t < NTOK; ++t)
#pragma clang loop unroll(full)
                                            for (short row = 0; row < NR0; ++row) sumf[t][row] = 0.f;
    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib0 = sgitg*NF + ix;
    device const float * y [NTOK];
    device const float4 * yb4[NTOK];
#pragma clang loop unroll(full)
    for (short t = 0; t < NTOK; ++t) {
        const uint64_t offset1 = (uint64_t)(t0 + t)*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;
        y[t] = (device const float *) (src1 + offset1);
        yb4[t] = (device const float4 *) (src1 + offset1) + (ib0*NB + il*NF)/4;
    }
    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        float4 yl4[NTOK][NF4];
#pragma clang loop unroll(full)
        for (short t = 0; t < NTOK; ++t)
#pragma clang loop unroll(full)
                                                for (short i = 0; i < NF4; ++i) yl4[t][i] = yb4[t][i];
        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;
            T04 w[NF4];
#pragma clang loop unroll(full)
            for (short i = 0; i < NF4; ++i) w[i] = xb4[i];
#pragma clang loop unroll(full)
            for (short t = 0; t < NTOK; ++t) {
                float sumq = 0.f;
#pragma clang loop unroll(full)
                for (short i = 0; i < NF4; ++i) {
                    sumq += dot(float4(w[i]), float4(yl4[t][i]));
                }
                sumf[t][row] += sumq;
            }
        }
#pragma clang loop unroll(full)
        for (short t = 0; t < NTOK; ++t) yb4[t] += NSG*NF*NW/4;
    }
    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
#pragma clang loop unroll(full)
            for (short t = 0; t < NTOK; ++t) sumf[t][row] += ax[row][i] * y[t][i];
        }
    }
#pragma clang loop unroll(full)
    for (short t = 0; t < NTOK; ++t) {
        device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)(t0 + t)*args.ne0;
        helper_mv_reduce_and_write<NR0>(dst_f32, sumf[t], r0, args.ne01, tiisg, sgitg, shmem + (uint)t*NR0*NW*sizeof(float));
    }
}
template<typename T0, typename T04>
kernel void kernel_llms_mul_mv_t4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    switch (args.nr0) {
        case 1: kernel_llms_mul_mv_t4_impl<T0, T04, 1, 4>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_llms_mul_mv_t4_impl<T0, T04, 2, 4>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_llms_mul_mv_t4_impl<T0, T04, 4, 4>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}
typedef decltype(kernel_llms_mul_mv_t4<half, half4>) llms_mul_mv_t4;
template<short r1ptg, short RPT, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_llms_mul_mv_ext_rpt_impl(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;
    const short chpt = 4;
    const short nypsg = (32/nxpsg);
    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;
    const int i01_0 = (tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty)*RPT;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;
    const int i12 = i1m%args.ne12;
    const int i13 = i1m/args.ne12;
    const uint64_t offset1 = i11*args.nb11 + (i12 )*args.nb12 + (i13 )*args.nb13;
    device const q_t * xq[RPT];
    for (short r = 0; r < RPT; ++r) {
        const int i01 = i01_0 + r;
        const uint64_t offset0 = i01*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
        xq[r] = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;
    }
    device const float4 * y4[r1ptg];
    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }
    float sumf[RPT][r1ptg];
    for (short r = 0; r < RPT; ++r) for (short ir1 = 0; ir1 < r1ptg; ++ir1) sumf[r][ir1] = 0.0f;
    short cch = tx%chpb;
    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[RPT][chpt];
        short c = cch;
        for (short r = 0; r < RPT; ++r) {
            c = cch;
            for (short ch = 0; ch < chpt; ++ch) {
                deq_t4(xq[r], c, lx[r][ch]);
                c += nxpsg;
                if (c >= chpb) { xq[r] += c/chpb; c %= chpb; }
            }
        }
        cch = c;
        for (short ch = 0; ch < chpt; ++ch) {
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                const float4 yv = y4[ir1][ch*nxpsg];
                for (short r = 0; r < RPT; ++r) sumf[r][ir1] += dot(lx[r][ch], yv);
            }
        }
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) y4[ir1] += chpt*nxpsg;
    }
    for (short r = 0; r < RPT; ++r) {
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            if (nxpsg >= 32) sumf[r][ir1] += simd_shuffle_down(sumf[r][ir1], 16);
            if (nxpsg >= 16) sumf[r][ir1] += simd_shuffle_down(sumf[r][ir1], 8);
            if (nxpsg >= 8) sumf[r][ir1] += simd_shuffle_down(sumf[r][ir1], 4);
            if (nxpsg >= 4) sumf[r][ir1] += simd_shuffle_down(sumf[r][ir1], 2);
            if (nxpsg >= 2) sumf[r][ir1] += simd_shuffle_down(sumf[r][ir1], 1);
        }
    }
    if (tx == 0) {
        for (short r = 0; r < RPT; ++r) {
            const int i01 = i01_0 + r;
            for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
                device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;
                if (i01 < args.ne01) dst_f32[i01] = sumf[r][ir1];
            }
        }
    }
}
template<short r1ptg, short RPT, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_llms_mul_mv_ext_rpt_disp(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_llms_mul_mv_ext_rpt_impl<r1ptg, RPT, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}
typedef decltype(kernel_llms_mul_mv_ext_rpt_disp<4, 2, block_q8_0, 32, dequantize_q8_0_t4>) llms_mul_mv_ext_rpt_t;
template<short NR0, short NTOK>
void kernel_llms_mul_mv_q8_mt_impl(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * shmem,
        uint3 tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = 32;
    constexpr short NQ = 8;
    const int nb = args.ne00/32;
    const int r0 = tgpig.x*NR0;
    const int t0 = tgpig.y*NTOK;
    device const block_q8_0 * ax[NR0];
#pragma clang loop unroll(full)
    for (short row = 0; row < NR0; ++row) {
        const int rr = (r0 + row < args.ne01) ? (r0 + row) : (args.ne01 - 1);
        ax[row] = (device const block_q8_0 *)(src0 + (uint64_t)rr*args.nb01);
    }
    float sumf[NTOK][NR0];
#pragma clang loop unroll(full)
    for (short t = 0; t < NTOK; ++t) {
#pragma clang loop unroll(full)
                                              for (short row = 0; row < NR0; ++row) sumf[t][row] = 0.f; }
    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);
    const int ib0 = sgitg*NQ + ix;
    device const float * yb[NTOK];
#pragma clang loop unroll(full)
    for (short t = 0; t < NTOK; ++t) {
        const int tt = (t0 + t < args.ne11) ? (t0 + t) : (args.ne11 - 1);
        yb[t] = (device const float *)(src1 + (uint64_t)tt*args.nb11) + ib0*32 + il*NQ;
    }
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        float yl[NTOK][NQ];
#pragma clang loop unroll(full)
        for (short t = 0; t < NTOK; ++t) {
#pragma clang loop unroll(full)
                                                  for (short i = 0; i < NQ; ++i) yl[t][i] = yb[t][i]; }
#pragma clang loop unroll(full)
        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;
            const float d = ax[row][ib].d;
            float w[NQ];
#pragma clang loop unroll(full)
            for (short i = 0; i < NQ; ++i) w[i] = qs[i];
#pragma clang loop unroll(full)
            for (short t = 0; t < NTOK; ++t) {
                float sumq = 0.f;
#pragma clang loop unroll(full)
                for (short i = 0; i < NQ; ++i) sumq += w[i] * yl[t][i];
                sumf[t][row] += sumq*d;
            }
        }
#pragma clang loop unroll(full)
        for (short t = 0; t < NTOK; ++t) yb[t] += NSG*NQ*32;
    }
#pragma clang loop unroll(full)
    for (short t = 0; t < NTOK; ++t) {
        if (t0 + t < args.ne11) {
            device float * dst_f32 = (device float *) dst + (uint64_t)(t0 + t)*args.ne0;
            helper_mv_reduce_and_write<NR0>(dst_f32, sumf[t], r0, args.ne01, tiisg, sgitg, shmem + (uint)t*NR0*NW*sizeof(float));
        }
    }
}
template<short NR0, short NTOK>
kernel void kernel_llms_mul_mv_q8_mt(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_llms_mul_mv_q8_mt_impl<NR0, NTOK>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}
typedef decltype(kernel_llms_mul_mv_q8_mt<4, 4>) llms_mul_mv_q8_mt_t;
struct llms_sgmh_args { int K; int rows; int n_tok; int n_groups; ulong row_bytes; ulong group_bytes; ulong x_tok_stride; ulong x_group_stride; ulong dst_tok_stride; ulong dst_group_stride; };
kernel void kernel_llms_router_bf16_tile32(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4, R = 4, T = 4;
    const int K = args.ne00, r0 = tgpig.x * 32, t0 = tgpig.y * 32;
    const ulong ws = args.nb01 / 2, xs = args.nb11 / 4;
    device const bfloat * W = (device const bfloat *)src0 + (uint64_t)r0 * ws;
    device const float * X = (device const float *)src1 + (uint64_t)t0 * xs;
    simdgroup_float8x8 C[R * T];
#pragma clang loop unroll(full)
    for (short i = 0; i < R * T; i++) C[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (int k = sgitg * 8; k < K; k += NSG * 8) {
        simdgroup_bfloat8x8 A[R]; simdgroup_float8x8 B[T];
#pragma clang loop unroll(full)
        for (short r = 0; r < R; r++) simdgroup_load(A[r], W + (uint64_t)(r * 8) * ws + k, ws);
#pragma clang loop unroll(full)
        for (short t = 0; t < T; t++) simdgroup_load(B[t], X + (uint64_t)(t * 8) * xs + k, xs, ulong2(0, 0), true);
#pragma clang loop unroll(full)
        for (short r = 0; r < R; r++)
#pragma clang loop unroll(full)
                                             for (short t = 0; t < T; t++) simdgroup_multiply_accumulate(C[r * T + t], A[r], B[t], C[r * T + t]);
    }
    threadgroup float * Cs = (threadgroup float *)shmem;
#pragma clang loop unroll(full)
    for (short r = 0; r < R; r++)
#pragma clang loop unroll(full)
                                         for (short t = 0; t < T; t++) simdgroup_store(C[r * T + t], Cs + sgitg * 1024 + r * 256 + t * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short e = sgitg * 32 + tiisg; e < 1024; e += NSG * 32) {
        const float acc = Cs[e] + Cs[1024 + e] + Cs[2048 + e] + Cs[3072 + e];
        ((device float *)dst)[(uint64_t)(t0 + e % 32) * args.ne0 + r0 + e / 32] = acc;
    }
}
template<short NSG, short NRT>
void kernel_llms_mul_mv_f16_sgmt32a_impl(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst,
                                       threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    constexpr short NR = NRT * 8;
    constexpr short LPR = 32 / NR;
    constexpr short WPL = NR;
    constexpr uint a_bytes = NR * 32 * 2, b_bytes = 32 * 32 * 2, per_sg = a_bytes + b_bytes;
    const int nb = args.K / 32;
    const int r0 = tgpig.x * NR;
    threadgroup char * As = shmem + sgitg * per_sg;
    threadgroup half * Bs = (threadgroup half *)(As + a_bytes);
    threadgroup float * Cs = (threadgroup float *)shmem;
    simdgroup_float8x8 C0[NRT], C1[NRT], C2[NRT], C3[NRT];
#pragma clang loop unroll(full)
    for (short t = 0; t < NRT; t++) { C0[t] = make_filled_simdgroup_matrix<float, 8>(0.f); C1[t] = make_filled_simdgroup_matrix<float, 8>(0.f);
                                             C2[t] = make_filled_simdgroup_matrix<float, 8>(0.f); C3[t] = make_filled_simdgroup_matrix<float, 8>(0.f); }
    const short lr = tiisg / LPR, lq = tiisg % LPR;
    const int rr = (r0 + lr < args.rows) ? (r0 + lr) : (args.rows - 1);
    device const char * xrow = src0 + (uint64_t)rr * args.row_bytes;
    const short bt = tiisg / 4, bq = tiisg % 4;
    device const float4 * yt0 = (device const float4 *)(src1 + (uint64_t)bt * args.x_tok_stride) + bq * 2;
    device const float4 * yt1 = (device const float4 *)(src1 + (uint64_t)(bt + 8) * args.x_tok_stride) + bq * 2;
    device const float4 * yt2 = (device const float4 *)(src1 + (uint64_t)(bt + 16) * args.x_tok_stride) + bq * 2;
    device const float4 * yt3 = (device const float4 *)(src1 + (uint64_t)(bt + 24) * args.x_tok_stride) + bq * 2;
    threadgroup half4 * a4 = (threadgroup half4 *)(As + ((uint)lr * 32u + (uint)lq * WPL) * 2u);
    threadgroup half * bs = Bs + (bq * 8) * 32 + bt;
    for (int ib = sgitg; ib < nb; ib += NSG) {
        device const half4 * w4 = (device const half4 *)(xrow + (uint64_t)ib * 64u + (uint64_t)lq * WPL * 2u);
#pragma clang loop unroll(full)
        for (short j = 0; j < WPL / 4; j++) a4[j] = w4[j];
        const half4 x0 = half4(clamp(yt0[ib * 8], -65504.0f, 65504.0f)), x1 = half4(clamp(yt0[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 y0 = half4(clamp(yt1[ib * 8], -65504.0f, 65504.0f)), y1 = half4(clamp(yt1[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 z0 = half4(clamp(yt2[ib * 8], -65504.0f, 65504.0f)), z1 = half4(clamp(yt2[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 w0 = half4(clamp(yt3[ib * 8], -65504.0f, 65504.0f)), w1 = half4(clamp(yt3[ib * 8 + 1], -65504.0f, 65504.0f));
        bs[0] = x0.x; bs[32] = x0.y; bs[64] = x0.z; bs[96] = x0.w; bs[128] = x1.x; bs[160] = x1.y; bs[192] = x1.z; bs[224] = x1.w;
        bs[8] = y0.x; bs[40] = y0.y; bs[72] = y0.z; bs[104] = y0.w; bs[136] = y1.x; bs[168] = y1.y; bs[200] = y1.z; bs[232] = y1.w;
        bs[16] = z0.x; bs[48] = z0.y; bs[80] = z0.z; bs[112] = z0.w; bs[144] = z1.x; bs[176] = z1.y; bs[208] = z1.z; bs[240] = z1.w;
        bs[24] = w0.x; bs[56] = w0.y; bs[88] = w0.z; bs[120] = w0.w; bs[152] = w1.x; bs[184] = w1.y; bs[216] = w1.z; bs[248] = w1.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (short kt = 0; kt < 4; kt++) {
            simdgroup_half8x8 B0, B1, B2, B3;
            simdgroup_load(B0, Bs + kt * 256, 32);
            simdgroup_load(B1, Bs + kt * 256 + 8, 32);
            simdgroup_load(B2, Bs + kt * 256 + 16, 32);
            simdgroup_load(B3, Bs + kt * 256 + 24, 32);
#pragma clang loop unroll(full)
            for (short t = 0; t < NRT; t++) {
                simdgroup_half8x8 A; simdgroup_load(A, (threadgroup half *)As + t * 8 * 32 + kt * 8, 32);
                simdgroup_multiply_accumulate(C0[t], A, B0, C0[t]);
                simdgroup_multiply_accumulate(C1[t], A, B1, C1[t]);
                simdgroup_multiply_accumulate(C2[t], A, B2, C2[t]);
                simdgroup_multiply_accumulate(C3[t], A, B3, C3[t]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (short t = 0; t < NRT; t++) {
        simdgroup_store(C0[t], Cs + sgitg * (NR * 32) + t * 256, 32);
        simdgroup_store(C1[t], Cs + sgitg * (NR * 32) + t * 256 + 8, 32);
        simdgroup_store(C2[t], Cs + sgitg * (NR * 32) + t * 256 + 16, 32);
        simdgroup_store(C3[t], Cs + sgitg * (NR * 32) + t * 256 + 24, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short e = tiisg; e < NR * 32; e += 32) {
            float acc = Cs[e];
            for (short s = 1; s < NSG; s++) acc += Cs[s * (NR * 32) + e];
            const short row = e / 32, tok = e % 32;
            if (r0 + row < args.rows) ((device float *)(dst + (uint64_t)tok * args.dst_tok_stride))[r0 + row] = acc;
        }
    }
}
kernel void kernel_llms_mul_mv_f16_f32_sgmt32a_k4r2(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { kernel_llms_mul_mv_f16_sgmt32a_impl<4, 2>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
kernel void kernel_llms_mul_mv_f16_f32_sgmt32a_k4r4(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { kernel_llms_mul_mv_f16_sgmt32a_impl<4, 4>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
template<short NR0>
static inline void llms_mv_reduce_and_write_b(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    constexpr short NW = 32;
    threadgroup float * shmem_f32[NR0];
    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;
        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }
        sumf[row] = simd_sum(sumf[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            uint bits = as_type<uint>(tot);
            if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0 ? 0u : (0x7fffu + ((bits >> 16u) & 1u));
            dst_f32[r0 + row] = as_type<float>(bits & 0xffff0000u);
        }
    }
}
static inline float4 llms_d2_sigmoid(float4 z) { return 0.5f * tanh(0.5f * z) + 0.5f; }
static inline float4 llms_d2_twice_sigmoid(float4 z) { return 1.0f + tanh(0.5f * z); }
template<short NR0, short KC, bool RB>
static inline void llms_q4l_mv_kxh_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                      threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_nsg & 0xFF; const bool LEAN = (FC_mul_mv_nsg & 0x100) != 0;
    const int K = args.ne00, nb = K / 32;
    const int r0 = tgpig.x * NR0;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
#pragma clang loop unroll(full)
    for (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        device const char * rp = src0 + (ulong)r * args.nb01;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
#pragma clang loop unroll(full)
    for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                          for (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
#pragma clang loop unroll(full)
        for (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) src1 + (ulong)c * (ulong)args.ne00;
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC];
#pragma clang loop unroll(full)
                       for (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
#pragma clang loop unroll(full)
        for (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >> 4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >> 8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
#pragma clang loop unroll(full)
            for (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
    if (LEAN && NSG == 2) {
        threadgroup float * part = (threadgroup float *) shmem;
#pragma clang loop unroll(full)
        for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                              for (short row = 0; row < NR0; ++row) {
            const float v = simd_sum(sumf[c][row]);
            if (sgitg == 1 && tiisg == 0) part[c * NR0 + row] = v;
            sumf[c][row] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && tiisg == 0)
#pragma clang loop unroll(full)
                                      for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                                                            for (short row = 0; row < NR0; ++row) {
            if (r0 + row >= args.ne01) continue;
            float tot = (sumf[c][row] + part[c * NR0 + row]) + 0.0f;
            if (RB) { uint bits = as_type<uint>(tot); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0 ? 0u : (0x7fffu + ((bits >> 16u) & 1u)); tot = as_type<float>(bits & 0xffff0000u); }
            ((device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u))[r0 + row] = tot;
        }
        return;
    }
#pragma clang loop unroll(full)
    for (short c = 0; c < KC; ++c) {
        if (c) threadgroup_barrier(mem_flags::mem_threadgroup);
        device float * dc = (device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u);
        if (RB) llms_mv_reduce_and_write_b<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
        else helper_mv_reduce_and_write<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
    }
}
[[host_name("kernel_llms_q4l_mv_k" "2" "_r" "4" "_bxh")]] kernel void kernel_llms_q4l_mv_k2_r4_bxh(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_kxh_impl<4, 2, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k" "3" "_r" "4" "_bxh")]] kernel void kernel_llms_q4l_mv_k3_r4_bxh(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_kxh_impl<4, 3, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k" "5" "_r" "4" "_bxh")]] kernel void kernel_llms_q4l_mv_k5_r4_bxh(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_kxh_impl<4, 5, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k" "6" "_r" "4" "_bxh")]] kernel void kernel_llms_q4l_mv_k6_r4_bxh(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_kxh_impl<4, 6, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k" "4" "_r" "4" "_bxh")]] kernel void kernel_llms_q4l_mv_k4_r4_bxh(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_kxh_impl<4, 4, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
kernel void kernel_llms_f32_to_f16_rows(device const float4 * src [[buffer(0)]], device half4 * dst [[buffer(1)]], constant uint * cv [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint n4 = cv[0], rs4 = cv[1], rows = cv[2];
    if (gid >= n4 * rows) return;
    const uint r = gid / n4, i = gid - r * n4;
    dst[r * n4 + i] = half4(clamp(src[r * rs4 + i], -65504.0f, 65504.0f));
}
template<typename W4, short NR0, short KC>
static inline void llms_f16_mv_k_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                      threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int K = args.ne00, nb = K / 32;
    const int r0 = tgpig.x * NR0;
    device const W4 * wr[NR0];
#pragma clang loop unroll(full)
    for (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        wr[row] = (device const W4 *) (src0 + (ulong)r * args.nb01);
    }
    float sumf[KC][NR0];
#pragma clang loop unroll(full)
    for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                          for (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
#pragma clang loop unroll(full)
        for (short c = 0; c < KC; ++c) {
            device const float * y = (device const float *) (src1 + (ulong)c * args.nb11);
            ya[c] = *((device const float4 *) (y + ib * 32 + il * 8));
            yb[c] = *((device const float4 *) (y + ib * 32 + il * 8 + 4));
        }
#pragma clang loop unroll(full)
        for (short row = 0; row < NR0; ++row) {
            const float4 wa = float4(wr[row][ib * 8 + il * 2]), wb = float4(wr[row][ib * 8 + il * 2 + 1]);
#pragma clang loop unroll(full)
            for (short c = 0; c < KC; ++c) sumf[c][row] += dot(wa, ya[c]) + dot(wb, yb[c]);
        }
    }
#pragma clang loop unroll(full)
    for (short c = 0; c < KC; ++c) {
        if (c) threadgroup_barrier(mem_flags::mem_threadgroup);
        device float * dc = (device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u);
        helper_mv_reduce_and_write<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
    }
}
[[host_name("kernel_llms_" "f16" "_mv_k" "2" "_r" "4")]] kernel void kernel_llms_f16_mv_k2_r4(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_f16_mv_k_impl<half4, 4, 2>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_" "f16" "_mv_k" "3" "_r" "2")]] kernel void kernel_llms_f16_mv_k3_r2(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_f16_mv_k_impl<half4, 2, 3>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_" "f16" "_mv_k" "4" "_r" "2")]] kernel void kernel_llms_f16_mv_k4_r2(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_f16_mv_k_impl<half4, 2, 4>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
template<short NR0, short KC>
static inline void llms_mx8_mv_k_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                      threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int K = args.ne00, nb = K / 32;
    const int r0 = tgpig.x * NR0;
    device const char4 * wq[NR0]; device const char * we[NR0];
#pragma clang loop unroll(full)
    for (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        device const char * rp = src0 + (ulong)r * args.nb01;
        wq[row] = (device const char4 *) rp; we[row] = rp + K;
    }
    float sumf[KC][NR0];
#pragma clang loop unroll(full)
    for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                          for (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
#pragma clang loop unroll(full)
        for (short c = 0; c < KC; ++c) {
            device const float * y = (device const float *) (src1 + (ulong)c * args.nb11);
            ya[c] = *((device const float4 *) (y + ib * 32 + il * 8));
            yb[c] = *((device const float4 *) (y + ib * 32 + il * 8 + 4));
        }
#pragma clang loop unroll(full)
        for (short row = 0; row < NR0; ++row) {
            const float s = as_type<float>((uint)((int)we[row][ib] + 127) << 23);
            const float4 wa = float4(wq[row][ib * 8 + il * 2]) * s, wb = float4(wq[row][ib * 8 + il * 2 + 1]) * s;
#pragma clang loop unroll(full)
            for (short c = 0; c < KC; ++c) sumf[c][row] += dot(wa, ya[c]) + dot(wb, yb[c]);
        }
    }
#pragma clang loop unroll(full)
    for (short c = 0; c < KC; ++c) {
        if (c) threadgroup_barrier(mem_flags::mem_threadgroup);
        device float * dc = (device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u);
        helper_mv_reduce_and_write<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
    }
}
[[host_name("kernel_llms_mx8_mv_k" "2" "_r" "4")]] kernel void kernel_llms_mx8_mv_k2_r4(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_mx8_mv_k_impl<4, 2>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_mx8_mv_k" "3" "_r" "2")]] kernel void kernel_llms_mx8_mv_k3_r2(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_mx8_mv_k_impl<2, 3>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_mx8_mv_k" "4" "_r" "2")]] kernel void kernel_llms_mx8_mv_k4_r2(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_mx8_mv_k_impl<2, 4>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_mx8_mv_k" "5" "_r" "2")]] kernel void kernel_llms_mx8_mv_k5_r2(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_mx8_mv_k_impl<2, 5>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_mx8_mv_k" "6" "_r" "2")]] kernel void kernel_llms_mx8_mv_k6_r2(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_mx8_mv_k_impl<2, 6>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_" "f16" "_mv_k" "5" "_r" "2")]] kernel void kernel_llms_f16_mv_k5_r2(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_f16_mv_k_impl<half4, 2, 5>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_" "f16" "_mv_k" "6" "_r" "2")]] kernel void kernel_llms_f16_mv_k6_r2(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_f16_mv_k_impl<half4, 2, 6>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
struct llms_q4g_args { int K; int R; int C; int rb; };
struct llms_q4g_ks_args { int K; int R; int C; int rb; int S; };
template<int NT>
static inline void llms_q4g64_ksa_impl(constant llms_q4g_ks_args & a, device const char * src0, device const float * x, device float * dst, device coherent(device) float * part, device atomic_uint * cnt, threadgroup float * sh, uint2 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    for (int b = b0; b < b1; b++) {
        { const uint w = wq[b * 4 + wl]; const float sc = (float)ws[b];
          threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((w >> (8 * j)) & 15u) - 8.f) * sc; o[2 * j + 1] = ((float)(int)((w >> (8 * j + 4)) & 15u) - 8.f) * sc; } }
        for (int i = tid; i < 32 * NT * 8; i += 256) { const int c = i >> 5, k = i & 31; Xs[c * 32 + k] = c < C ? x[(ulong)c * K + b * 32 + k] : 0.f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < NT; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 32 + kk * 8, 32, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[((ulong)s * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint * last = (threadgroup uint *)(sh + 64 * 64);
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(cnt + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[((ulong)q * C + c) * a.R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * a.R + r0 + r] = v;
        }
    }
}
struct llms_q4gs_ks_args { int K; int R; int C; int rb; int S; int xs; int xg; int ds; ulong wg; };
template<int NT>
static inline void llms_q4gs_ksa_impl(constant llms_q4gs_ks_args & a, device const char * src0, device const float * x0, device float * dst0,
        device coherent(device) float * part, device atomic_uint * cnt, threadgroup float * sh, uint3 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y, g = (int)tg.z; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    device const char * src = src0 + (ulong)g * a.wg; device const float * x = x0 + (ulong)g * (ulong)a.xg; device float * dst = dst0 + (ulong)g * (ulong)a.R;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    for (int b = b0; b < b1; b++) {
        { const uint w = wq[b * 4 + wl]; const float sc = (float)ws[b];
          threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((w >> (8 * j)) & 15u) - 8.f) * sc; o[2 * j + 1] = ((float)(int)((w >> (8 * j + 4)) & 15u) - 8.f) * sc; } }
        for (int i = tid; i < 32 * NT * 8; i += 256) { const int c = i >> 5, k = i & 31; Xs[c * 32 + k] = c < C ? x[(ulong)c * (ulong)a.xs + b * 32 + k] : 0.f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < NT; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 32 + kk * 8, 32, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (S == 1) {
        for (int i = tid; i < NT * 8 * 64; i += 256) {
            const int c = i >> 6, r = i & 63;
            if (c < C && r0 + r < a.R) { float v = sh[c * 64 + r];
                if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
                dst[(ulong)c * (ulong)a.ds + r0 + r] = v; }
        }
        return;
    }
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[(((ulong)g * S + s) * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint * last = (threadgroup uint *)(sh + 64 * 64);
    const uint ntiles = ((uint)a.R + 63u) / 64u;
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(cnt + (ulong)g * ntiles + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + (ulong)g * ntiles + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[(((ulong)g * S + q) * C + c) * a.R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * (ulong)a.ds + r0 + r] = v;
        }
    }
}
template<int NT>
static inline void llms_q4g64_ksapf_impl(constant llms_q4g_ks_args & a, device const char * src0, device const float * x, device float * dst, device coherent(device) float * part, device atomic_uint * cnt, threadgroup float * sh, uint2 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn = 0u; float scn = 0.f; float xn[NT];
    if (b0 < b1) { wn = wq[b0 * 4 + wl]; scn = (float)ws[b0]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * K + b0 * 32 + k] : 0.f; } }
    for (int b = b0; b < b1; b++) {
        { threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((wn >> (8 * j)) & 15u) - 8.f) * scn; o[2 * j + 1] = ((float)(int)((wn >> (8 * j + 4)) & 15u) - 8.f) * scn; } }
        for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; Xs[c * 32 + k] = xn[j]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn = wq[(b + 1) * 4 + wl]; scn = (float)ws[b + 1]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * K + (b + 1) * 32 + k] : 0.f; } }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < NT; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 32 + kk * 8, 32, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[((ulong)s * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint * last = (threadgroup uint *)(sh + 64 * 64);
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(cnt + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[((ulong)q * C + c) * a.R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * a.R + r0 + r] = v;
        }
    }
}
template<int NT>
static inline void llms_q4g64_ksahpf_impl(constant llms_q4g_ks_args & a, device const char * src0, device const float * x, device float * dst, device coherent(device) float * part, device atomic_uint * cnt, threadgroup float * sh, uint2 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn = 0u; float scn = 0.f; float xn[NT];
    if (b0 < b1) { wn = wq[b0 * 4 + wl]; scn = (float)ws[b0]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * K + b0 * 32 + k] : 0.f; } }
    for (int b = b0; b < b1; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl * 8;
          { const half2 s2 = half2((half)scn, (half)scn), bias = half2(1032.0h, 1032.0h);
            const half2 v0 = (as_type<half2>((wn & 0x000F000Fu) | 0x64006400u) - bias) * s2, v1 = (as_type<half2>(((wn >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            const half2 v2 = (as_type<half2>(((wn >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2, v3 = (as_type<half2>(((wn >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y); } }
        for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; Xs[c * 40 + k] = (half)xn[j]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn = wq[(b + 1) * 4 + wl]; scn = (float)ws[b + 1]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * K + (b + 1) * 32 + k] : 0.f; } }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 40 + kk * 8, 40);
            for (int t = 0; t < NT; t++) { simdgroup_half8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 40 + kk * 8, 40, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[((ulong)s * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint * last = (threadgroup uint *)(sh + 64 * 64);
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(cnt + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[((ulong)q * C + c) * a.R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * a.R + r0 + r] = v;
        }
    }
}
template<int NT>
static inline void llms_q4gs_ksapf_impl(constant llms_q4gs_ks_args & a, device const char * src0, device const float * x0, device float * dst0,
        device coherent(device) float * part, device atomic_uint * cnt, threadgroup float * sh, uint3 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y, g = (int)tg.z; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    device const char * src = src0 + (ulong)g * a.wg; device const float * x = x0 + (ulong)g * (ulong)a.xg; device float * dst = dst0 + (ulong)g * (ulong)a.R;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn = 0u; float scn = 0.f; float xn[NT];
    if (b0 < b1) { wn = wq[b0 * 4 + wl]; scn = (float)ws[b0]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * (ulong)a.xs + b0 * 32 + k] : 0.f; } }
    for (int b = b0; b < b1; b++) {
        { threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((wn >> (8 * j)) & 15u) - 8.f) * scn; o[2 * j + 1] = ((float)(int)((wn >> (8 * j + 4)) & 15u) - 8.f) * scn; } }
        for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; Xs[c * 32 + k] = xn[j]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn = wq[(b + 1) * 4 + wl]; scn = (float)ws[b + 1]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * (ulong)a.xs + (b + 1) * 32 + k] : 0.f; } }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < NT; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 32 + kk * 8, 32, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (S == 1) {
        for (int i = tid; i < NT * 8 * 64; i += 256) {
            const int c = i >> 6, r = i & 63;
            if (c < C && r0 + r < a.R) { float v = sh[c * 64 + r];
                if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
                dst[(ulong)c * (ulong)a.ds + r0 + r] = v; }
        }
        return;
    }
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[(((ulong)g * S + s) * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint * last = (threadgroup uint *)(sh + 64 * 64);
    const uint ntiles = ((uint)a.R + 63u) / 64u;
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(cnt + (ulong)g * ntiles + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + (ulong)g * ntiles + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[(((ulong)g * S + q) * C + c) * a.R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * (ulong)a.ds + r0 + r] = v;
        }
    }
}
template<int NT>
static inline void llms_q4gs_ksahpf_impl(constant llms_q4gs_ks_args & a, device const char * src0, device const float * x0, device float * dst0,
        device coherent(device) float * part, device atomic_uint * cnt, threadgroup float * sh, uint3 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y, g = (int)tg.z; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    device const char * src = src0 + (ulong)g * a.wg; device const float * x = x0 + (ulong)g * (ulong)a.xg; device float * dst = dst0 + (ulong)g * (ulong)a.R;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn = 0u; float scn = 0.f; float xn[NT];
    if (b0 < b1) { wn = wq[b0 * 4 + wl]; scn = (float)ws[b0]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * (ulong)a.xs + b0 * 32 + k] : 0.f; } }
    for (int b = b0; b < b1; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl * 8;
          { const half2 s2 = half2((half)scn, (half)scn), bias = half2(1032.0h, 1032.0h);
            const half2 v0 = (as_type<half2>((wn & 0x000F000Fu) | 0x64006400u) - bias) * s2, v1 = (as_type<half2>(((wn >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            const half2 v2 = (as_type<half2>(((wn >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2, v3 = (as_type<half2>(((wn >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y); } }
        for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; Xs[c * 40 + k] = (half)xn[j]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn = wq[(b + 1) * 4 + wl]; scn = (float)ws[b + 1]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * (ulong)a.xs + (b + 1) * 32 + k] : 0.f; } }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 40 + kk * 8, 40);
            for (int t = 0; t < NT; t++) { simdgroup_half8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 40 + kk * 8, 40, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (S == 1) {
        for (int i = tid; i < NT * 8 * 64; i += 256) {
            const int c = i >> 6, r = i & 63;
            if (c < C && r0 + r < a.R) { float v = sh[c * 64 + r];
                if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
                dst[(ulong)c * (ulong)a.ds + r0 + r] = v; }
        }
        return;
    }
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[(((ulong)g * S + s) * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint * last = (threadgroup uint *)(sh + 64 * 64);
    const uint ntiles = ((uint)a.R + 63u) / 64u;
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(cnt + (ulong)g * ntiles + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + (ulong)g * ntiles + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[(((ulong)g * S + q) * C + c) * a.R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * (ulong)a.ds + r0 + r] = v;
        }
    }
}
struct llms_k2s_args { uint ga, gb, sk, rows; int iters; float eps; };
static inline void llms_k2s_split_row(device const float * mix, device const float * scale, device const float * base, device float * out, int iters, float epsv) {
    const float pre_scale = scale[0], post_scale = scale[1], comb_scale = scale[2];
    const float4 pre_z = *((device const float4 *) mix) * pre_scale + *((device const float4 *) base);
    *((device float4 *) out) = llms_d2_sigmoid(pre_z) + epsv;
    const float4 post_z = *((device const float4 *) (mix + 4)) * post_scale + *((device const float4 *) (base + 4));
    *((device float4 *) (out + 4)) = llms_d2_twice_sigmoid(post_z);
    float4 r0 = *((device const float4 *) (mix + 8)) * comb_scale + *((device const float4 *) (base + 8));
    float4 r1 = *((device const float4 *) (mix + 12)) * comb_scale + *((device const float4 *) (base + 12));
    float4 r2 = *((device const float4 *) (mix + 16)) * comb_scale + *((device const float4 *) (base + 16));
    float4 r3 = *((device const float4 *) (mix + 20)) * comb_scale + *((device const float4 *) (base + 20));
    const float m0 = max(max(r0.x, r0.y), max(r0.z, r0.w));
    const float m1 = max(max(r1.x, r1.y), max(r1.z, r1.w));
    const float m2 = max(max(r2.x, r2.y), max(r2.z, r2.w));
    const float m3 = max(max(r3.x, r3.y), max(r3.z, r3.w));
    r0 = exp(r0 - m0);
    r1 = exp(r1 - m1);
    r2 = exp(r2 - m2);
    r3 = exp(r3 - m3);
    r0 = r0 * (1.0f / (r0.x + r0.y + r0.z + r0.w)) + epsv;
    r1 = r1 * (1.0f / (r1.x + r1.y + r1.z + r1.w)) + epsv;
    r2 = r2 * (1.0f / (r2.x + r2.y + r2.z + r2.w)) + epsv;
    r3 = r3 * (1.0f / (r3.x + r3.y + r3.z + r3.w)) + epsv;
    float4 col_inv = 1.0f / (r0 + r1 + r2 + r3 + epsv);
    r0 *= col_inv;
    r1 *= col_inv;
    r2 *= col_inv;
    r3 *= col_inv;
    for (int iter = 1; iter < iters; ++iter) {
        r0 *= 1.0f / (r0.x + r0.y + r0.z + r0.w + epsv);
        r1 *= 1.0f / (r1.x + r1.y + r1.z + r1.w + epsv);
        r2 *= 1.0f / (r2.x + r2.y + r2.z + r2.w + epsv);
        r3 *= 1.0f / (r3.x + r3.y + r3.z + r3.w + epsv);
        col_inv = 1.0f / (r0 + r1 + r2 + r3 + epsv);
        r0 *= col_inv;
        r1 *= col_inv;
        r2 *= col_inv;
        r3 *= col_inv;
    }
    *((device float4 *) (out + 8)) = r0;
    *((device float4 *) (out + 12)) = r1;
    *((device float4 *) (out + 16)) = r2;
    *((device float4 *) (out + 20)) = r3;
}
[[host_name("kernel_llms_q4l_mv_k2_r4_" "bxh" "_d2s")]] kernel void kernel_llms_q4l_mv_k2_r4_bxh_d2s(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], constant llms_k2s_args & p [[buffer(7)]], device const float * mix [[buffer(8)]], device const float * scale [[buffer(9)]], device const float * base [[buffer(10)]], device float * split [[buffer(11)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { if (tgpig.x < p.ga) { llms_q4l_mv_kxh_impl<4, 2, true>(aa, wa, src1, da, shmem, tgpig, tiisg, sgitg); return; } if (tgpig.x < p.ga + p.gb) { llms_q4l_mv_kxh_impl<4, 2, true>(ab, wb, src1, db, shmem, uint3(tgpig.x - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); return; } if (!p.sk || sgitg != 0 || tiisg >= p.rows) return; llms_k2s_split_row(mix + 24u * tiisg, scale, base, split + 24u * tiisg, p.iters, p.eps); }
[[host_name("kernel_llms_q4l_mv_k" "2" "_r" "8" "_fxh")]] kernel void kernel_llms_q4l_mv_k2_r8_fxh(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_kxh_impl<8, 2, false>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k" "3" "_r" "8" "_fxh")]] kernel void kernel_llms_q4l_mv_k3_r8_fxh(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_kxh_impl<8, 3, false>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k" "4" "_r" "4" "_fxh")]] kernel void kernel_llms_q4l_mv_k4_r4_fxh(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_kxh_impl<4, 4, false>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k" "5" "_r" "4" "_fxh")]] kernel void kernel_llms_q4l_mv_k5_r4_fxh(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_kxh_impl<4, 5, false>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k" "6" "_r" "4" "_fxh")]] kernel void kernel_llms_q4l_mv_k6_r4_fxh(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_kxh_impl<4, 6, false>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
struct llms_k2m_args { uint ga, gb, nm, rows; int iters; float eps; int n; float rms_eps; int ntg; };
static inline void llms_k2m_mix_tg(constant llms_k2m_args & p, device const float * hin, device const half * fn, device float * mixo, device atomic_uint * scr,
        device const float * scale, device const float * base, device float * split, threadgroup float * shm, uint t, ushort tiisg, ushort sgitg) {
    const uint row = t / 96u, jq = t % 96u, j = jq / 4u, q = jq % 4u;
    const int n = p.n; const int vs = 2 * (int)q + (int)sgitg;
    device const float4 * x4 = (device const float4 *) (hin + (ulong)row * (ulong)n);
    device atomic_uint * sr_row = scr + 256u * row;
    threadgroup uint * flag = (threadgroup uint *) shm;
    const float sc = mixo[24ul * row];
    const short ix = tiisg/2, il = tiisg%2;
    const int nb = n/32;
    device const half4 * w4 = (device const half4 *) (fn + (ulong)j * (ulong)n);
    float sr = 0.0f;
    for (int ib = vs*16 + ix; ib < nb; ib += 8*16) {
        const int b4 = (ib*32 + il*16)/4;
        float4 yl4[4];
        for (short i = 0; i < 4; ++i) yl4[i] = as_type<float4>(as_type<uint4>(x4[b4 + i]*sc));
        float sumq = 0.f;
#pragma clang loop unroll(full)
        for (short i = 0; i < 4; ++i) sumq += dot(float4(w4[b4 + i]), float4(yl4[i]));
        sr += sumq;
    }
    sr = simd_sum(sr);
    if (tiisg == 0) atomic_store_explicit(&sr_row[8u * j + (uint)vs], as_type<uint>(sr), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); const uint old = atomic_fetch_add_explicit(&sr_row[216u + j], 1u, memory_order_relaxed); flag[0] = old == 3u ? 1u : 0u; if (old == 3u) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (flag[0] == 0u || sgitg != 0) return;
    const float v = tiisg < 8 ? as_type<float>(atomic_load_explicit(&sr_row[8u * j + tiisg], memory_order_relaxed)) : 0.0f;
    const float tot = simd_sum(v);
    if (tiisg != 0) return;
    atomic_store_explicit(&sr_row[216u + j], 0u, memory_order_relaxed);
    atomic_store_explicit(&sr_row[192u + j], as_type<uint>(tot), memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint oldr = atomic_fetch_add_explicit(&sr_row[255u], 1u, memory_order_relaxed);
    if (oldr != 23u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_store_explicit(&sr_row[255u], 0u, memory_order_relaxed);
    device float * mrow = mixo + 24ul * row;
    for (int k = 0; k < 24; ++k) mrow[k] = as_type<float>(atomic_load_explicit(&sr_row[192u + (uint)k], memory_order_relaxed));
    llms_k2s_split_row(mrow, scale, base, split + 24ul * row, p.iters, p.eps);
}
[[host_name("kernel_llms_q4l_mv_k3_d2s_a" "8" "b" "4")]] kernel void kernel_llms_q4l_mv_k3_d2s_a8b4(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], constant llms_k2s_args & p [[buffer(7)]], device const float * mix [[buffer(8)]], device const float * scale [[buffer(9)]], device const float * base [[buffer(10)]], device float * split [[buffer(11)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { if (tgpig.x < p.ga) { llms_q4l_mv_kxh_impl<8, 3, true>(aa, wa, src1, da, shmem, tgpig, tiisg, sgitg); return; } if (tgpig.x < p.ga + p.gb) { llms_q4l_mv_kxh_impl<4, 3, true>(ab, wb, src1, db, shmem, uint3(tgpig.x - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); return; } if (!p.sk || sgitg != 0 || tiisg >= p.rows) return; llms_k2s_split_row(mix + 24u * tiisg, scale, base, split + 24u * tiisg, p.iters, p.eps); }
[[host_name("kernel_llms_q4l_mv_k4_d2s_a" "4" "b" "4")]] kernel void kernel_llms_q4l_mv_k4_d2s_a4b4(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], constant llms_k2s_args & p [[buffer(7)]], device const float * mix [[buffer(8)]], device const float * scale [[buffer(9)]], device const float * base [[buffer(10)]], device float * split [[buffer(11)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { if (tgpig.x < p.ga) { llms_q4l_mv_kxh_impl<4, 4, true>(aa, wa, src1, da, shmem, tgpig, tiisg, sgitg); return; } if (tgpig.x < p.ga + p.gb) { llms_q4l_mv_kxh_impl<4, 4, true>(ab, wb, src1, db, shmem, uint3(tgpig.x - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); return; } if (!p.sk || sgitg != 0 || tiisg >= p.rows) return; llms_k2s_split_row(mix + 24u * tiisg, scale, base, split + 24u * tiisg, p.iters, p.eps); }
[[host_name("kernel_llms_q4l_mv_k3_d2m_a" "8" "b" "4")]] kernel void kernel_llms_q4l_mv_k3_d2m_a8b4(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], constant llms_k2m_args & p [[buffer(7)]], device const float * hin [[buffer(8)]], device const half * fn [[buffer(9)]], device float * mixo [[buffer(10)]], device atomic_uint * scr [[buffer(11)]], device const float * scale [[buffer(12)]], device const float * base [[buffer(13)]], device float * split [[buffer(14)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { if (tgpig.x < p.nm) { llms_k2m_mix_tg(p, hin, fn, mixo, scr, scale, base, split, (threadgroup float *) shmem, tgpig.x, tiisg, sgitg); return; } const uint t = tgpig.x - p.nm; if (t < p.ga) { llms_q4l_mv_kxh_impl<8, 3, true>(aa, wa, src1, da, shmem, uint3(t, tgpig.y, tgpig.z), tiisg, sgitg); return; } llms_q4l_mv_kxh_impl<4, 3, true>(ab, wb, src1, db, shmem, uint3(t - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k3_d2m_a" "8" "b" "8")]] kernel void kernel_llms_q4l_mv_k3_d2m_a8b8(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], constant llms_k2m_args & p [[buffer(7)]], device const float * hin [[buffer(8)]], device const half * fn [[buffer(9)]], device float * mixo [[buffer(10)]], device atomic_uint * scr [[buffer(11)]], device const float * scale [[buffer(12)]], device const float * base [[buffer(13)]], device float * split [[buffer(14)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { if (tgpig.x < p.nm) { llms_k2m_mix_tg(p, hin, fn, mixo, scr, scale, base, split, (threadgroup float *) shmem, tgpig.x, tiisg, sgitg); return; } const uint t = tgpig.x - p.nm; if (t < p.ga) { llms_q4l_mv_kxh_impl<8, 3, true>(aa, wa, src1, da, shmem, uint3(t, tgpig.y, tgpig.z), tiisg, sgitg); return; } llms_q4l_mv_kxh_impl<8, 3, true>(ab, wb, src1, db, shmem, uint3(t - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k2_d2m_a" "8" "b" "8")]] kernel void kernel_llms_q4l_mv_k2_d2m_a8b8(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], constant llms_k2m_args & p [[buffer(7)]], device const float * hin [[buffer(8)]], device const half * fn [[buffer(9)]], device float * mixo [[buffer(10)]], device atomic_uint * scr [[buffer(11)]], device const float * scale [[buffer(12)]], device const float * base [[buffer(13)]], device float * split [[buffer(14)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { if (tgpig.x < p.nm) { llms_k2m_mix_tg(p, hin, fn, mixo, scr, scale, base, split, (threadgroup float *) shmem, tgpig.x, tiisg, sgitg); return; } const uint t = tgpig.x - p.nm; if (t < p.ga) { llms_q4l_mv_kxh_impl<8, 2, true>(aa, wa, src1, da, shmem, uint3(t, tgpig.y, tgpig.z), tiisg, sgitg); return; } llms_q4l_mv_kxh_impl<8, 2, true>(ab, wb, src1, db, shmem, uint3(t - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k4_d2m_a" "4" "b" "4")]] kernel void kernel_llms_q4l_mv_k4_d2m_a4b4(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], constant llms_k2m_args & p [[buffer(7)]], device const float * hin [[buffer(8)]], device const half * fn [[buffer(9)]], device float * mixo [[buffer(10)]], device atomic_uint * scr [[buffer(11)]], device const float * scale [[buffer(12)]], device const float * base [[buffer(13)]], device float * split [[buffer(14)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { if (tgpig.x < p.nm) { llms_k2m_mix_tg(p, hin, fn, mixo, scr, scale, base, split, (threadgroup float *) shmem, tgpig.x, tiisg, sgitg); return; } const uint t = tgpig.x - p.nm; if (t < p.ga) { llms_q4l_mv_kxh_impl<4, 4, true>(aa, wa, src1, da, shmem, uint3(t, tgpig.y, tgpig.z), tiisg, sgitg); return; } llms_q4l_mv_kxh_impl<4, 4, true>(ab, wb, src1, db, shmem, uint3(t - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); }
kernel void kernel_m1_fixed_qb(constant ds4_metal_args_mul_mv& args [[buffer(0)]],device const char* src0 [[buffer(1)]],device const char* src1 [[buffer(2)]],device float* dst [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],ushort tiisg [[thread_index_in_simdgroup]],ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0=4, KC=4, NSG=1;
    constexpr bool RB=true;
    const int K = 1280, nb = K / 32;
    const int r0 = (tgpig.x * 8 + sgitg) * NR0;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
#pragma clang loop unroll(full)
    for (short row = 0; row < NR0; ++row) {
        const int r = r0 + row;
        device const char * rp = src0 + uint(r) * 680u;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
#pragma clang loop unroll(full)
    for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                          for (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
#pragma clang loop unroll(disable)
                                          for (int ib = ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
#pragma clang loop unroll(full)
        for (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) src1 + (ulong)c * (ulong)1280;
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC];
#pragma clang loop unroll(full)
                       for (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
#pragma clang loop unroll(full)
        for (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >> 4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >> 8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
#pragma clang loop unroll(full)
            for (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
    if (NSG == 1 && RB) {
#pragma clang loop unroll(full)
        for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                              for (short row = 0; row < NR0; ++row) {
            const float tot = simd_sum(sumf[c][row]) + 0.0f;
            if (tiisg == 0 && r0 + row < 32768) {
                uint bits=as_type<uint>(tot);
                if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0 ? 0u : (0x7fffu + ((bits >> 16u) & 1u));
                dst[uint(c)*32768u+r0+row]=as_type<float>(bits & 0xffff0000u);
            }
        }
    }
}
kernel void kernel_m1_fixed_qb5(constant ds4_metal_args_mul_mv& args [[buffer(0)]],device const char* src0 [[buffer(1)]],device const char* src1 [[buffer(2)]],device float* dst [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],ushort tiisg [[thread_index_in_simdgroup]],ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0=4, KC=5, NSG=1;
    constexpr bool RB=true;
    const int K = 1280, nb = K / 32;
    const int r0 = (tgpig.x * 8 + sgitg) * NR0;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
#pragma clang loop unroll(full)
    for (short row = 0; row < NR0; ++row) {
        const int r = r0 + row;
        device const char * rp = src0 + uint(r) * 680u;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
#pragma clang loop unroll(full)
    for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                          for (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
#pragma clang loop unroll(disable)
                                          for (int ib = ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
#pragma clang loop unroll(full)
        for (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) src1 + (ulong)c * (ulong)1280;
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC];
#pragma clang loop unroll(full)
                       for (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
#pragma clang loop unroll(full)
        for (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >> 4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >> 8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
#pragma clang loop unroll(full)
            for (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
    if (NSG == 1 && RB) {
#pragma clang loop unroll(full)
        for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                              for (short row = 0; row < NR0; ++row) {
            const float tot = simd_sum(sumf[c][row]) + 0.0f;
            if (tiisg == 0 && r0 + row < 32768) {
                uint bits=as_type<uint>(tot);
                if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0 ? 0u : (0x7fffu + ((bits >> 16u) & 1u));
                dst[uint(c)*32768u+r0+row]=as_type<float>(bits & 0xffff0000u);
            }
        }
    }
}
kernel void kernel_m1_fixed_qb6(constant ds4_metal_args_mul_mv& args [[buffer(0)]],device const char* src0 [[buffer(1)]],device const char* src1 [[buffer(2)]],device float* dst [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],ushort tiisg [[thread_index_in_simdgroup]],ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0=4, KC=6, NSG=1;
    constexpr bool RB=true;
    const int K = 1280, nb = K / 32;
    const int r0 = (tgpig.x * 8 + sgitg) * NR0;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
#pragma clang loop unroll(full)
    for (short row = 0; row < NR0; ++row) {
        const int r = r0 + row;
        device const char * rp = src0 + uint(r) * 680u;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
#pragma clang loop unroll(full)
    for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                          for (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
#pragma clang loop unroll(disable)
                                          for (int ib = ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
#pragma clang loop unroll(full)
        for (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) src1 + (ulong)c * (ulong)1280;
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC];
#pragma clang loop unroll(full)
                       for (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
#pragma clang loop unroll(full)
        for (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >> 4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >> 8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
#pragma clang loop unroll(full)
            for (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
    if (NSG == 1 && RB) {
#pragma clang loop unroll(full)
        for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                              for (short row = 0; row < NR0; ++row) {
            const float tot = simd_sum(sumf[c][row]) + 0.0f;
            if (tiisg == 0 && r0 + row < 32768) {
                uint bits=as_type<uint>(tot);
                if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0 ? 0u : (0x7fffu + ((bits >> 16u) & 1u));
                dst[uint(c)*32768u+r0+row]=as_type<float>(bits & 0xffff0000u);
            }
        }
    }
}
template<short NR0, short KC, bool RB>
static inline void llms_q4l_mv_kxh1_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                      threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_nsg & 0xFF; const bool LEAN = (FC_mul_mv_nsg & 0x100) != 0;
    const int K = args.ne00, nb = K / 32;
    const int r0 = tgpig.x * NR0;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
#pragma clang loop unroll(full)
    for (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        device const char * rp = src0 + (ulong)r * args.nb01;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
#pragma clang loop unroll(full)
    for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                          for (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
#pragma clang loop unroll(full)
        for (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) src1 + (ulong)c * (ulong)args.ne00;
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC];
#pragma clang loop unroll(full)
                       for (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
#pragma clang loop unroll(full)
        for (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >> 4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >> 8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
#pragma clang loop unroll(full)
            for (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
    if (NSG == 1 && RB) {
#pragma clang loop unroll(full)
        for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                              for (short row = 0; row < NR0; ++row) {
            const float tot = simd_sum(sumf[c][row]) + 0.0f;
            if (tiisg == 0 && r0 + row < args.ne01) {
                uint bits = as_type<uint>(tot);
                if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0 ? 0u : (0x7fffu + ((bits >> 16u) & 1u));
                ((device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u))[r0 + row] = as_type<float>(bits & 0xffff0000u);
            }
        }
        return;
    }
    if (LEAN && NSG == 2) {
        threadgroup float * part = (threadgroup float *) shmem;
#pragma clang loop unroll(full)
        for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                              for (short row = 0; row < NR0; ++row) {
            const float v = simd_sum(sumf[c][row]);
            if (sgitg == 1 && tiisg == 0) part[c * NR0 + row] = v;
            sumf[c][row] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && tiisg == 0)
#pragma clang loop unroll(full)
                                      for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                                                            for (short row = 0; row < NR0; ++row) {
            if (r0 + row >= args.ne01) continue;
            float tot = (sumf[c][row] + part[c * NR0 + row]) + 0.0f;
            if (RB) { uint bits = as_type<uint>(tot); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0 ? 0u : (0x7fffu + ((bits >> 16u) & 1u)); tot = as_type<float>(bits & 0xffff0000u); }
            ((device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u))[r0 + row] = tot;
        }
        return;
    }
#pragma clang loop unroll(full)
    for (short c = 0; c < KC; ++c) {
        if (c) threadgroup_barrier(mem_flags::mem_threadgroup);
        device float * dc = (device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u);
        if (RB) llms_mv_reduce_and_write_b<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
        else helper_mv_reduce_and_write<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
    }
}
[[host_name("kernel_llms_q4l_mv_k" "3" "_r" "4" "_bxh_n1x")]] kernel void kernel_llms_q4l_mv_k3_r4_bxh_n1x(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_kxh1_impl<4, 3, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }

kernel void packed_columns(device const float *x [[buffer(2)]], device half *xt [[buffer(7)]],
                          constant uint2 &kn [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half tmp[32*72];
    const uint r=64*tg.y, k=32*tg.x;
    for (uint j=0;j<8;j++) {
        const uint b=(tid>>5)+8*j, f=tid&31;
        tmp[f*72+b]=r+b<kn.y ? half(x[(r+b)*kn.x+k+f]) : 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint f=tid>>3, b=(tid&7)*8;
    *(device half4*)(xt+((tg.y*kn.x+k+f)*64+b))=*(threadgroup half4*)(tmp+f*72+b);
    *(device half4*)(xt+((tg.y*kn.x+k+f)*64+b+4))=*(threadgroup half4*)(tmp+f*72+b+4);
}
inline float rounded_bf(float x) {
    uint u=as_type<uint>(x);
    if ((u&0x7f800000u)!=0x7f800000u) u+=0x7fffu+((u>>16u)&1u);
    return as_type<float>(u&0xffff0000u);
}
kernel void fold_columns(constant llms_q4g_ks_args &a [[buffer(0)]], device const float4 *part [[buffer(4)]],
                         device float4 *dst [[buffer(3)]], uint2 row [[thread_position_in_grid]]) {
    const uint size=16u*a.R;
    const uint column=row.y*size+row.x;
    if (column>=uint(a.C*a.R)/4u) return;
    part+=row.y*a.S*size+row.x;
    float4 v=part[0];
    for (int s=1;s<a.S;s++)v+=part[s*size];
    for (int k=0;k<4;k++)v[k]=rounded_bf(v[k]);
    dst[column]=v;
}
kernel void split_columns(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]],
        device float * part [[buffer(3)]], device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]], uint3 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    xt+=(ulong)tg.z*a.K*64; part+=(ulong)tg.z*a.S*64*a.R;
    const int K = a.K, R = a.R, C = 64, S = a.S, s = (int)tg.y, r0 = (int)tg.x * 64, nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 1, wl0 = (tid & 1) * 2;
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    const int rq = sg >> 1, tq = sg & 1;
    const int xr = tid >> 2, xc = (tid & 3) * 16;
    const half2 bias = half2(1032.0h, 1032.0h);
    uint wn0 = 0u, wn1 = 0u; half scn = 0.0h;
    if (b0 < b1) { wn0 = wq[b0 * 4 + wl0]; wn1 = wq[b0 * 4 + wl0 + 1]; scn = ws[b0]; }
    for (int b = b0; b < b1; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
          const half2 u0 = (as_type<half2>((wn1 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u1 = (as_type<half2>(((wn1 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u2 = (as_type<half2>(((wn1 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u3 = (as_type<half2>(((wn1 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o + 8) = half4(u0.x, u1.x, u2.x, u3.x); *(threadgroup half4 *)(o + 12) = half4(u0.y, u1.y, u2.y, u3.y); }
        { device const half * src = xt + (ulong)(b * 32 + xr) * 64 + xc; threadgroup half * dstp = Xs + xr * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dstp + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn0 = wq[(b + 1) * 4 + wl0]; wn1 = wq[(b + 1) * 4 + wl0 + 1]; scn = ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(int i=0;i<4;i++)for(int j=0;j<4;j++) {
        simdgroup_store(acc[i][j],part+(s*64+tq*32+j*8)*R+r0+rq*32+i*8,R,ulong2(0,0),true);
    }
}
kernel void whole_columns(constant llms_q4g_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device float * dst [[buffer(3)]],
        device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]], uint3 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    xt+=(ulong)tg.z*a.K*64; dst+=(ulong)tg.z*64*a.R;
    const int K = a.K, R = a.R, C = 64, rb = a.rb, r0 = (int)tg.x * 64, nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 1, wl0 = (tid & 1) * 2;
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn0 = wq[wl0], wn1 = wq[wl0 + 1]; half scn = ws[0]; const half2 bias = half2(1032.0h, 1032.0h);
    const int rq = sg >> 1, tq = sg & 1;
    const int xr = tid >> 2, xc = (tid & 3) * 16;
    for (int b = 0; b < nb; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
          const half2 u0 = (as_type<half2>((wn1 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u1 = (as_type<half2>(((wn1 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u2 = (as_type<half2>(((wn1 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u3 = (as_type<half2>(((wn1 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o + 8) = half4(u0.x, u1.x, u2.x, u3.x); *(threadgroup half4 *)(o + 12) = half4(u0.y, u1.y, u2.y, u3.y); }
        { device const half * src = xt + (ulong)(b * 32 + xr) * 64 + xc; threadgroup half * dst = Xs + xr * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dst + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < nb) { wn0 = wq[(b + 1) * 4 + wl0]; wn1 = wq[(b + 1) * 4 + wl0 + 1]; scn = ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(int i=0;i<4;i++)for(int j=0;j<4;j++) {
        simdgroup_float8x8 v;
        v.thread_elements()[0]=rounded_bf(acc[i][j].thread_elements()[0]);
        v.thread_elements()[1]=rounded_bf(acc[i][j].thread_elements()[1]);
        simdgroup_store(v,dst+(tq*32+j*8)*R+r0+rq*32+i*8,R,ulong2(0,0),true);
    }
}

template<int W, bool Direct, bool Divide>
kernel void live_columns(constant llms_q4g_ks_args &a [[buffer(0)]],
        device const uchar *src [[buffer(1)]], device float *dst [[buffer(3)]],
        device const half *xt [[buffer(7)]], threadgroup half *ws [[threadgroup(0)]],
        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int span=W==128?2:1, ncol=W/span, J=ncol/16, lanes=2*span, loads=4/lanes;
    const int R=a.R, K=a.K, nb=K/32, S=Divide?a.S:1;
    const int lo=(nb*int(tg.y))/S, hi=(nb*(int(tg.y)+1))/S;
    const int r0=tg.x*64, wr=tid/lanes, wc=(tid%lanes)*loads;
    device const uchar *line=src+(ulong)(r0+wr)*(K/2+nb);
    device const uint *codes=(device const uint *)line+wc;
    const int panel=sg/4, rq=(sg>>1)&1, tq=sg&1;
    xt+=(ulong)tg.z*span*K*64;
    threadgroup half *xs=ws+64*40;
    simdgroup_float8x8 c[4][J];
    for(int i=0;i<4;i++)for(int j=0;j<J;j++) c[i][j]=simdgroup_float8x8(0.f);
    uint next[loads]; half scale=0;
    if(lo<hi){
        for(int u=0;u<loads;u++)next[u]=codes[4*lo+u];
        scale=llms_q4s_dec(line[K/2+lo]);
    }
    for(int k=lo;k<hi;k++){
        for(int u=0;u<loads;u++){
            threadgroup half *p=ws+wr*40+(wc+u)*8;
            half2 v[4];
            for(int j=0;j<4;j++)v[j]=(as_type<half2>(((next[u]>>(4*j))&0x000f000fu)|0x64006400u)-half2(1032.h))*scale;
            *(threadgroup half4*)p=half4(v[0].x,v[1].x,v[2].x,v[3].x);
            *(threadgroup half4*)(p+4)=half4(v[0].y,v[1].y,v[2].y,v[3].y);
        }
        if(!Direct){
            const int xr=(tid%128)/4,xc=(tid%4)*(ncol/4);
            device const half *x=xt+((ulong)panel*K+32*k+xr)*64+xc;
            threadgroup half *t=xs+(panel*32+xr)*ncol+xc;
            for(int i=0;i<ncol/4;i+=4)*(threadgroup half4*)(t+i)=*(device const half4*)(x+i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(k+1<hi){
            for(int u=0;u<loads;u++)next[u]=codes[4*(k+1)+u];
            scale=llms_q4s_dec(line[K/2+k+1]);
        }
        for(int kk=0;kk<32;kk+=8){
            simdgroup_half8x8 A[4],B[J];
            for(int i=0;i<4;i++)simdgroup_load(A[i],ws+(32*rq+8*i)*40+kk,40);
            for(int j=0;j<J;j++){
                const int y=8*(tq*J+j);
                if(Direct)simdgroup_load(B[j],xt+((ulong)panel*K+k*32+kk)*64+y,64);
                else simdgroup_load(B[j],xs+(panel*32+kk)*ncol+y,ncol);
            }
            for(int i=0;i<4;i++)for(int j=0;j<J;j++)simdgroup_multiply_accumulate(c[i][j],A[i],B[j],c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    dst+=((ulong)(tg.z*span+panel)*S+tg.y)*64*R;
    for(int i=0;i<4;i++)for(int j=0;j<J;j++){
        simdgroup_float8x8 v=c[i][j];
        if(!Divide){
            v.thread_elements()[0]=rounded_bf(v.thread_elements()[0]);
            v.thread_elements()[1]=rounded_bf(v.thread_elements()[1]);
        }
        simdgroup_store(v,dst+8*(tq*J+j)*R+r0+rq*32+i*8,R,ulong2(0,0),true);
    }
}
typedef decltype(live_columns<16,false,false>) live_columns_fn;
template [[host_name("thin_16_0_0")]] kernel live_columns_fn live_columns<16,false,false>;
template [[host_name("thin_16_0_1")]] kernel live_columns_fn live_columns<16,false,true>;
template [[host_name("thin_32_0_0")]] kernel live_columns_fn live_columns<32,false,false>;
template [[host_name("thin_32_0_1")]] kernel live_columns_fn live_columns<32,false,true>;

template<short NR0, short KC, short S>
static inline void llms_q4l_mv_rsg_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                        uint3 tgpig, ushort tiisg, ushort sgitg) {
    const int K = args.ne00, N = args.ne01, nb = K / 32;
    const int r0 = ((int)tgpig.x * S + (int)sgitg) * NR0;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
#pragma clang loop unroll(full)
    for (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, N - 1);
        device const char * rp = src0 + (ulong)r * args.nb01;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
#pragma clang loop unroll(full)
    for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                          for (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = ix; ib < nb; ib += 8) {
        float4 ya[KC], yb[KC];
#pragma clang loop unroll(full)
        for (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) src1 + (ulong)c * (ulong)K;
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC];
#pragma clang loop unroll(full)
                       for (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
#pragma clang loop unroll(full)
        for (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >> 4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >> 8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
#pragma clang loop unroll(full)
            for (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
#pragma clang loop unroll(full)
    for (short c = 0; c < KC; ++c)
#pragma clang loop unroll(full)
                                          for (short row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[c][row]) + 0.0f;
        if (tiisg == 0 && r0 + row < N) {
            uint bits = as_type<uint>(tot);
            if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0 ? 0u : (0x7fffu + ((bits >> 16u) & 1u));
            ((device float *) (dst + (ulong)c * (ulong)N * 4u))[r0 + row] = as_type<float>(bits & 0xffff0000u);
        }
    }
}
[[host_name("kernel_llms_q4l_mv_k" "3" "_r4_bxh_rsg" "4")]] kernel void kernel_llms_q4l_mv_k3_r4_bxh_rsg4(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_rsg_impl<4, 3, 4>(args, src0, src1, dst, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k" "4" "_r4_bxh_rsg" "4")]] kernel void kernel_llms_q4l_mv_k4_r4_bxh_rsg4(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_rsg_impl<4, 4, 4>(args, src0, src1, dst, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k" "5" "_r4_bxh_rsg" "4")]] kernel void kernel_llms_q4l_mv_k5_r4_bxh_rsg4(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_rsg_impl<4, 5, 4>(args, src0, src1, dst, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k" "6" "_r4_bxh_rsg" "4")]] kernel void kernel_llms_q4l_mv_k6_r4_bxh_rsg4(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_rsg_impl<4, 6, 4>(args, src0, src1, dst, tgpig, tiisg, sgitg); }
static inline void llms_k2m_mix_tg4(constant llms_k2m_args & p, device const float * hin, device const half * fn, device float * mixo, device atomic_uint * scr,
        device const float * scale, device const float * base, device float * split, threadgroup float * shm, uint t, ushort tiisg, ushort sgitg) {
    const uint row = t / 48u, jq = t % 48u, j = jq / 2u, q = jq % 2u;
    const int n = p.n; const int vs = 4 * (int)q + (int)sgitg;
    device const float4 * x4 = (device const float4 *) (hin + (ulong)row * (ulong)n);
    device atomic_uint * sr_row = scr + 256u * row;
    threadgroup uint * flag = (threadgroup uint *) shm;
    const float sc = mixo[24ul * row];
    const short ix = tiisg/2, il = tiisg%2;
    const int nb = n/32;
    device const half4 * w4 = (device const half4 *) (fn + (ulong)j * (ulong)n);
    float sr = 0.0f;
    for (int ib = vs*16 + ix; ib < nb; ib += 8*16) {
        const int b4 = (ib*32 + il*16)/4;
        float4 yl4[4];
        for (short i = 0; i < 4; ++i) yl4[i] = as_type<float4>(as_type<uint4>(x4[b4 + i]*sc));
        float sumq = 0.f;
#pragma clang loop unroll(full)
        for (short i = 0; i < 4; ++i) sumq += dot(float4(w4[b4 + i]), float4(yl4[i]));
        sr += sumq;
    }
    sr = simd_sum(sr);
    if (tiisg == 0) atomic_store_explicit(&sr_row[8u * j + (uint)vs], as_type<uint>(sr), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); const uint old = atomic_fetch_add_explicit(&sr_row[216u + j], 1u, memory_order_relaxed); flag[0] = old == 1u ? 1u : 0u; if (old == 1u) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (flag[0] == 0u || sgitg != 0) return;
    const float v = tiisg < 8 ? as_type<float>(atomic_load_explicit(&sr_row[8u * j + tiisg], memory_order_relaxed)) : 0.0f;
    const float tot = simd_sum(v);
    if (tiisg != 0) return;
    atomic_store_explicit(&sr_row[216u + j], 0u, memory_order_relaxed);
    atomic_store_explicit(&sr_row[192u + j], as_type<uint>(tot), memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint oldr = atomic_fetch_add_explicit(&sr_row[255u], 1u, memory_order_relaxed);
    if (oldr != 23u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_store_explicit(&sr_row[255u], 0u, memory_order_relaxed);
    device float * mrow = mixo + 24ul * row;
    for (int k = 0; k < 24; ++k) mrow[k] = as_type<float>(atomic_load_explicit(&sr_row[192u + (uint)k], memory_order_relaxed));
    llms_k2s_split_row(mrow, scale, base, split + 24ul * row, p.iters, p.eps);
}
[[host_name("kernel_llms_q4l_mv_k" "5" "_d2m_rsg4")]] kernel void kernel_llms_q4l_mv_k5_d2m_rsg4(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], constant llms_k2m_args & p [[buffer(7)]], device const float * hin [[buffer(8)]], device const half * fn [[buffer(9)]], device float * mixo [[buffer(10)]], device atomic_uint * scr [[buffer(11)]], device const float * scale [[buffer(12)]], device const float * base [[buffer(13)]], device float * split [[buffer(14)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { if (tgpig.x < p.nm) { llms_k2m_mix_tg4(p, hin, fn, mixo, scr, scale, base, split, (threadgroup float *) shmem, tgpig.x, tiisg, sgitg); return; } const uint t = tgpig.x - p.nm; if (t < p.ga) { llms_q4l_mv_rsg_impl<4, 5, 4>(aa, wa, src1, da, uint3(t, tgpig.y, tgpig.z), tiisg, sgitg); return; } llms_q4l_mv_rsg_impl<4, 5, 4>(ab, wb, src1, db, uint3(t - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k" "6" "_d2m_rsg4")]] kernel void kernel_llms_q4l_mv_k6_d2m_rsg4(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], constant llms_k2m_args & p [[buffer(7)]], device const float * hin [[buffer(8)]], device const half * fn [[buffer(9)]], device float * mixo [[buffer(10)]], device atomic_uint * scr [[buffer(11)]], device const float * scale [[buffer(12)]], device const float * base [[buffer(13)]], device float * split [[buffer(14)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { if (tgpig.x < p.nm) { llms_k2m_mix_tg4(p, hin, fn, mixo, scr, scale, base, split, (threadgroup float *) shmem, tgpig.x, tiisg, sgitg); return; } const uint t = tgpig.x - p.nm; if (t < p.ga) { llms_q4l_mv_rsg_impl<4, 6, 4>(aa, wa, src1, da, uint3(t, tgpig.y, tgpig.z), tiisg, sgitg); return; } llms_q4l_mv_rsg_impl<4, 6, 4>(ab, wb, src1, db, uint3(t - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k" "2" "_r8_bxh_rsg" "4")]] kernel void kernel_llms_q4l_mv_k2_r8_bxh_rsg4(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_rsg_impl<8, 2, 4>(args, src0, src1, dst, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_k" "2" "_r8_bxh_rsg" "8")]] kernel void kernel_llms_q4l_mv_k2_r8_bxh_rsg8(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { llms_q4l_mv_rsg_impl<8, 2, 8>(args, src0, src1, dst, tgpig, tiisg, sgitg); }
template<short KC, short NR0, short S, bool A>
static inline void ds4_short_rows(device const char * w,device const half * x,device float * y,device half * dsth,
        threadgroup float * part, uint3 tg,ushort lane,ushort sg) {
    constexpr uint K=A?4096u:8192u;
    constexpr uint stride=A?2176u:4352u;
    constexpr uint count=A?8192u:5120u;
    const uint group=A?sg/2:sg;
    const uint row0=(tg.x*(A?S/2:S)+group)*NR0+(A?tg.z*1024u:0u);
    device const char *w0=w+row0*stride;
    const short ix=lane/4, il=lane%4;
    float sumf[KC][NR0];
#pragma clang loop unroll(full)
    for (short c=0;c<KC;++c)
#pragma clang loop unroll(full)
                                   for (short row=0;row<NR0;++row) sumf[c][row]=0.f;
#pragma clang loop unroll(disable)
    for (uint ib=(A?(sg&1)*8:0)+ix;ib<K/32;ib+=A?16:8) {
        float4 ya[KC],yb[KC];
#pragma clang loop unroll(full)
        for (short c=0;c<KC;++c) {
            uint idx=ib*32+il*8+(A?c*32768u+tg.z*4096u:c*8192u);
            device const half4 *q=(device const half4 *)(x+idx);
            ya[c]=float4(q[0]);yb[c]=float4(q[1]);
        }
        float nxs[KC];
#pragma clang loop unroll(full)
                       for (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
#pragma clang loop unroll(full)
        for (short row = 0; row < NR0; ++row) {
            device const char *wrow=w0+row*stride;
            const uint w=*((device const uint*)(wrow+ib*16+il*4));
            const float sc=(float)llms_q4s_dec(*((device const uchar*)(wrow+K/2+ib)));
            const half2 h0 = as_type<half2>(( w & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >> 4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >> 8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
#pragma clang loop unroll(full)
            for (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
#pragma clang loop unroll(full)
    for (short c=0;c<KC;++c)
#pragma clang loop unroll(full)
                                   for (short row=0;row<NR0;++row) {
        float sum=simd_sum(sumf[c][row]);
        if (!lane) {
            if (A) part[sg*KC*NR0+c*NR0+row]=sum;
            else y[c*count+row0+row]=sum+0.f;
        }
    }
    if (A) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sg&1)||lane>=KC*NR0) return;
        const uint i=sg*KC*NR0+lane;
        uint bits=as_type<uint>((part[i]+part[i+KC*NR0])+0.f);
        if ((bits & 0x7f800000u)!=0x7f800000u) bits+=0 ? 0u : (0x7fffu+((bits>>16)&1u));
        float v=as_type<float>(bits&0xffff0000u);
        const uint j=(lane/NR0)*count+row0+lane%NR0;
        if (KC!=2) y[j]=v;
        dsth[j]=half(clamp(v,-65504.f,65504.f));
    }
}
kernel void kernel_duplex_a(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]], device half *h [[buffer(4)]], threadgroup float *tmp [[threadgroup(0)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<4,8,8,true>(w,x,y,h,tmp,tg,lane,sg);
}
kernel void kernel_duplex_b(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<4,8,4,false>(w,x,y,(device half *)y,nullptr,tg,lane,sg);
}
kernel void kernel_duplex3_a(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]], device half *h [[buffer(4)]], threadgroup float *tmp [[threadgroup(0)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<3,8,4,true>(w,x,y,h,tmp,tg,lane,sg);
}
kernel void kernel_duplex3_b(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<3,8,4,false>(w,x,y,(device half *)y,nullptr,tg,lane,sg);
}
kernel void kernel_duplex5_a(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]], device half *h [[buffer(4)]], threadgroup float *tmp [[threadgroup(0)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<5,4,8,true>(w,x,y,h,tmp,tg,lane,sg);
}
kernel void kernel_duplex5_b(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<5,4,4,false>(w,x,y,(device half *)y,nullptr,tg,lane,sg);
}
kernel void kernel_duplex6_a(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]], device half *h [[buffer(4)]], threadgroup float *tmp [[threadgroup(0)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<6,4,8,true>(w,x,y,h,tmp,tg,lane,sg);
}
kernel void kernel_duplex6_b(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<6,4,4,false>(w,x,y,(device half *)y,nullptr,tg,lane,sg);
}
kernel void kernel_duplex2_a(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]], device half *h [[buffer(4)]], threadgroup float *tmp [[threadgroup(0)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<2,8,8,true>(w,x,y,h,tmp,tg,lane,sg);
}
kernel void kernel_duplex2_b(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<2,8,4,false>(w,x,y,(device half *)y,nullptr,tg,lane,sg);
}
kernel void llms_mix24(device const half *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *part [[buffer(2)]], constant uint4 &a [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint K=20480u, from=tg.x*1280u;
    uint row[4]; float s[4]; simdgroup_float8x8 C[3][4];

#pragma clang loop unroll(full)

    for (short t=0;t<4;t++) { row[t]=min((tg.y*4u+t)*8u,a.x-8u); s[t]=0.f; }

#pragma clang loop unroll(full)

    for (short i=0;i<12;i++) C[i/4][i%4]=make_filled_simdgroup_matrix<float,8>(0.f);
    for (uint k=from+sg*8u;k<from+1280u;k+=32u) {
        simdgroup_half8x8 A[3]; simdgroup_float8x8 B[4];

#pragma clang loop unroll(full)

        for (short r=0;r<3;r++) simdgroup_load(A[r],w+(ulong)(r*8)*K+k,K);

#pragma clang loop unroll(full)

        for (short t=0;t<4;t++) {
            simdgroup_load(B[t],x+(ulong)row[t]*K+k,K,ulong2(0,0),true);
            const float2 v=((device const float2 *)(x+(ulong)(row[t]+(lane>>2))*K+k))[lane&3]; s[t]+=dot(v,v);
        }

#pragma clang loop unroll(full)

        for (short i=0;i<12;i++) simdgroup_multiply_accumulate(C[i/4][i%4],A[i/4],B[i%4],C[i/4][i%4]);
    }
    device float *o=part+((tg.x*4u+sg)*a.y+tg.y)*1024u;

#pragma clang loop unroll(full)

    for (short i=0;i<12;i++) simdgroup_store(C[i/4][i%4],o+(i%4)*256+(i/4)*8,32,ulong2(0,0),true);

#pragma clang loop unroll(full)

    for (short t=0;t<4;t++) { const float v=quad_sum(s[t]); if ((lane&3)==0) o[(t*8+(lane>>2))*32+24]=v; }
}
kernel void llms_mix24_sum(device const float *part [[buffer(0)]], device float *out [[buffer(1)]], constant uint4 &a [[buffer(3)]],
        uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint r=tg*8u+sg; if (r>=a.x) return;
    const uint b=(r>>3)*8u, q=b+(r-min(b,a.x-8u));
    device const float *p=part+(q>>5)*1024u+(q&31u)*32u+lane; float v=0.f;
    if (lane<25) for (uint s=0;s<a.w;s++) v+=p[s*a.y*1024u];
    const float n=1.f/sqrt(simd_broadcast(v,24)/20480.f+as_type<float>(a.z));
    if (lane<24) out[r*24u+lane]=v*n;
}
kernel void llms_minus_inf_tails(device float *s [[buffer(0)]], constant uint *own [[buffer(1)]], constant uint2 &a [[buffer(2)]], uint2 t [[thread_position_in_grid]]) {
    const uint k=a.y+t.x; if (k>=own[t.y] && k<a.x) s[(ulong)t.y*a.x+k]=-INFINITY;
}
kernel void kernel_llms_duo933_x(device const float * x [[buffer(2)]], device half * xt [[buffer(7)]], constant uint4 & kc [[buffer(8)]],
                               uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half t[32 * 72];
    const uint K = kc.x, C = kc.y, stride = kc.z, g = tg.z;
    x += (ulong)g * kc.w + (ulong)tg.y * 64 * stride; xt += (ulong)tg.y * 32768 * 64; xt += (ulong)g * K * 64u;
    const uint k0 = tg.x * 32u;
    for (uint j = 0; j < 8u; j++) { const uint i = tid + 256u * j, c = i >> 5, k = i & 31u;
        t[k * 72u + c] = (c < C && k0 + k < K) ? (half)x[(ulong)c * stride + k0 + k] : (half)0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k = tid >> 3, c8 = (tid & 7u) * 8u;
    if (k0 + k < K) {
        half4 a = half4(t[k * 72u + c8], t[k * 72u + c8 + 1], t[k * 72u + c8 + 2], t[k * 72u + c8 + 3]);
        half4 b = half4(t[k * 72u + c8 + 4], t[k * 72u + c8 + 5], t[k * 72u + c8 + 6], t[k * 72u + c8 + 7]);
        device half4 * o = (device half4 *)(xt + (ulong)(k0 + k) * 64u + c8); o[0] = a; o[1] = b;
    }
}
kernel void kernel_llms_duo933_a2(device const char * src0 [[buffer(1)]],
         device const half * xt [[buffer(2)]], device half * dst [[buffer(3)]],
         threadgroup float *sh [[threadgroup(0)]], constant int &words [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
         ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int K=4096, R=1024;
    const int g=tg.z, panel=tg.y*2, first=0, end=128, r0=tg.x*64;
    src0+=g*2228224u;
    xt+=(panel*32768+g*K)*64;
    dst+=(panel*8192+g*R)*64;
    constexpr ulong rowb=K/2+K/32;
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl0 = (tid & 3);
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn0 = wq[first*4+wl0]; half scn = ws[first]; const half2 bias = half2(1032.0h, 1032.0h);
    const int rq = (sg >> 1)&1, tq = sg & 1, tile=sg>>2;
    const int xr = (tid&127) >> 2, xc = (tid & 3) * 16;
    for (int b = first; b < end; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
        }
        if (tile * 64 < words) { device const half * src = xt + (ulong)(tile*32768 + b * 32 + xr) * 64 + xc; threadgroup half * dst = Xs + (tile*32+xr) * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dst + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < end) { wn0 = wq[(b + 1) * 4 + wl0]; scn = ws[b + 1]; }
        if (tile * 64 < words) for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (tile*32+kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tile * 64 < words) for(int i=0;i<4;i++) for(int j=0;j<4;j++){
        simdgroup_half8x8 y;
        for(int k=0;k<2;k++){
            uint z=as_type<uint>(acc[i][j].thread_elements()[k]);
            if((z&0x7f800000u)!=0x7f800000u)z+=0x7fffu+((z>>16)&1u);
            y.thread_elements()[k]=half(as_type<float>(z&0xffff0000u));
        }
        simdgroup_store(y,dst+((tile*8192+r0+rq*32+i*8)*64+tq*32+j*8),64);
    }
}
kernel void kernel_llms_duo933_s2(device const char * src0 [[buffer(1)]],
         device const half * xt [[buffer(2)]], device float * dst [[buffer(3)]],
         threadgroup float *sh [[threadgroup(0)]], constant int &words [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
         ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int K=8192, R=5120;
    const int panel=tg.y*2, r0=tg.x*64;
    xt+=panel*K*64;
    const int first=int(tg.z)*64, end=first+64;
    dst+=(tg.z*128+panel*64)*R;
    constexpr ulong rowb=K/2+K/32;
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl0 = (tid & 3);
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn0 = wq[first*4+wl0]; half scn = ws[first]; const half2 bias = half2(1032.0h, 1032.0h);
    const int rq = (sg >> 1)&1, tq = sg & 1, tile=sg>>2;
    const int xr = (tid&127) >> 2, xc = (tid & 3) * 16;
    for (int b = first; b < end; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
        }
        if (tile * 64 < words) { device const half * src = xt + (ulong)(tile*K + b * 32 + xr) * 64 + xc; threadgroup half * dst = Xs + (tile*32+xr) * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dst + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < end) { wn0 = wq[(b + 1) * 4 + wl0]; scn = ws[b + 1]; }
        if (tile * 64 < words) for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (tile*32+kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tile * 64 < words) for(int i=0;i<4;i++)for(int j=0;j<4;j++)
        simdgroup_store(acc[i][j],dst+(tile*64+tq*32+j*8)*R+r0+rq*32+i*8,R,ulong2(0,0),true);
}
kernel void kernel_llms_duo933_end(device const float4 *p [[buffer(2)]],device float4 *out [[buffer(3)]],
        uint id [[thread_position_in_grid]]) {
    constexpr uint step=5120*128/4;
    float4 total=float4(0.f);
    for(uint j=0;j<4;j++)total+=p[id+j*step];
    out[id]=total;
}
static inline float glm53_bf16_to_f32(ushort value) {
    return as_type<float>((uint)value << 16);
}
struct glm53_bf16_block16 {
    ushort v[16];
};
template <typename type4x4>
void glm53_dequantize_bf16(
        device const glm53_bf16_block16 *src,
        short il,
        thread type4x4 &reg) {
    (void)il;
    float4x4 values;
    for (short i = 0; i < 16; i++) {
        values[i / 4][i % 4] = glm53_bf16_to_f32(src->v[i]);
    }
    reg = (type4x4)values;
}
typedef decltype(kernel_mul_mm<
        half, half4x4, simdgroup_half8x8,
        half, half2x4, simdgroup_half8x8,
        glm53_bf16_block16, 1, glm53_dequantize_bf16,
        float, float4x4, float, float2x4>) glm53_mul_mm_bf16_t;
static constant float ds4_metal_mxfp4_values[16] = {
     0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
static inline float ds4_metal_e8m0_to_f32(uchar e) {
    const uint bits = e == 0 ? 0x00400000u : (uint)e << 23;
    return as_type<float>(bits);
}
static constant ushort ds4_metal_mxfp4_half_lut[256][16] = {
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0001u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8001u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0001u, 0x0001u, 0x0002u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8001u, 0x8001u, 0x8002u },
    { 0x0000u, 0x0000u, 0x0000u, 0x0001u, 0x0001u, 0x0002u, 0x0002u, 0x0003u, 0x8000u, 0x8000u, 0x8000u, 0x8001u, 0x8001u, 0x8002u, 0x8002u, 0x8003u },
    { 0x0000u, 0x0000u, 0x0001u, 0x0002u, 0x0002u, 0x0003u, 0x0004u, 0x0006u, 0x8000u, 0x8000u, 0x8001u, 0x8002u, 0x8002u, 0x8003u, 0x8004u, 0x8006u },
    { 0x0000u, 0x0001u, 0x0002u, 0x0003u, 0x0004u, 0x0006u, 0x0008u, 0x000cu, 0x8000u, 0x8001u, 0x8002u, 0x8003u, 0x8004u, 0x8006u, 0x8008u, 0x800cu },
    { 0x0000u, 0x0002u, 0x0004u, 0x0006u, 0x0008u, 0x000cu, 0x0010u, 0x0018u, 0x8000u, 0x8002u, 0x8004u, 0x8006u, 0x8008u, 0x800cu, 0x8010u, 0x8018u },
    { 0x0000u, 0x0004u, 0x0008u, 0x000cu, 0x0010u, 0x0018u, 0x0020u, 0x0030u, 0x8000u, 0x8004u, 0x8008u, 0x800cu, 0x8010u, 0x8018u, 0x8020u, 0x8030u },
    { 0x0000u, 0x0008u, 0x0010u, 0x0018u, 0x0020u, 0x0030u, 0x0040u, 0x0060u, 0x8000u, 0x8008u, 0x8010u, 0x8018u, 0x8020u, 0x8030u, 0x8040u, 0x8060u },
    { 0x0000u, 0x0010u, 0x0020u, 0x0030u, 0x0040u, 0x0060u, 0x0080u, 0x00c0u, 0x8000u, 0x8010u, 0x8020u, 0x8030u, 0x8040u, 0x8060u, 0x8080u, 0x80c0u },
    { 0x0000u, 0x0020u, 0x0040u, 0x0060u, 0x0080u, 0x00c0u, 0x0100u, 0x0180u, 0x8000u, 0x8020u, 0x8040u, 0x8060u, 0x8080u, 0x80c0u, 0x8100u, 0x8180u },
    { 0x0000u, 0x0040u, 0x0080u, 0x00c0u, 0x0100u, 0x0180u, 0x0200u, 0x0300u, 0x8000u, 0x8040u, 0x8080u, 0x80c0u, 0x8100u, 0x8180u, 0x8200u, 0x8300u },
    { 0x0000u, 0x0080u, 0x0100u, 0x0180u, 0x0200u, 0x0300u, 0x0400u, 0x0600u, 0x8000u, 0x8080u, 0x8100u, 0x8180u, 0x8200u, 0x8300u, 0x8400u, 0x8600u },
    { 0x0000u, 0x0100u, 0x0200u, 0x0300u, 0x0400u, 0x0600u, 0x0800u, 0x0a00u, 0x8000u, 0x8100u, 0x8200u, 0x8300u, 0x8400u, 0x8600u, 0x8800u, 0x8a00u },
    { 0x0000u, 0x0200u, 0x0400u, 0x0600u, 0x0800u, 0x0a00u, 0x0c00u, 0x0e00u, 0x8000u, 0x8200u, 0x8400u, 0x8600u, 0x8800u, 0x8a00u, 0x8c00u, 0x8e00u },
    { 0x0000u, 0x0400u, 0x0800u, 0x0a00u, 0x0c00u, 0x0e00u, 0x1000u, 0x1200u, 0x8000u, 0x8400u, 0x8800u, 0x8a00u, 0x8c00u, 0x8e00u, 0x9000u, 0x9200u },
    { 0x0000u, 0x0800u, 0x0c00u, 0x0e00u, 0x1000u, 0x1200u, 0x1400u, 0x1600u, 0x8000u, 0x8800u, 0x8c00u, 0x8e00u, 0x9000u, 0x9200u, 0x9400u, 0x9600u },
    { 0x0000u, 0x0c00u, 0x1000u, 0x1200u, 0x1400u, 0x1600u, 0x1800u, 0x1a00u, 0x8000u, 0x8c00u, 0x9000u, 0x9200u, 0x9400u, 0x9600u, 0x9800u, 0x9a00u },
    { 0x0000u, 0x1000u, 0x1400u, 0x1600u, 0x1800u, 0x1a00u, 0x1c00u, 0x1e00u, 0x8000u, 0x9000u, 0x9400u, 0x9600u, 0x9800u, 0x9a00u, 0x9c00u, 0x9e00u },
    { 0x0000u, 0x1400u, 0x1800u, 0x1a00u, 0x1c00u, 0x1e00u, 0x2000u, 0x2200u, 0x8000u, 0x9400u, 0x9800u, 0x9a00u, 0x9c00u, 0x9e00u, 0xa000u, 0xa200u },
    { 0x0000u, 0x1800u, 0x1c00u, 0x1e00u, 0x2000u, 0x2200u, 0x2400u, 0x2600u, 0x8000u, 0x9800u, 0x9c00u, 0x9e00u, 0xa000u, 0xa200u, 0xa400u, 0xa600u },
    { 0x0000u, 0x1c00u, 0x2000u, 0x2200u, 0x2400u, 0x2600u, 0x2800u, 0x2a00u, 0x8000u, 0x9c00u, 0xa000u, 0xa200u, 0xa400u, 0xa600u, 0xa800u, 0xaa00u },
    { 0x0000u, 0x2000u, 0x2400u, 0x2600u, 0x2800u, 0x2a00u, 0x2c00u, 0x2e00u, 0x8000u, 0xa000u, 0xa400u, 0xa600u, 0xa800u, 0xaa00u, 0xac00u, 0xae00u },
    { 0x0000u, 0x2400u, 0x2800u, 0x2a00u, 0x2c00u, 0x2e00u, 0x3000u, 0x3200u, 0x8000u, 0xa400u, 0xa800u, 0xaa00u, 0xac00u, 0xae00u, 0xb000u, 0xb200u },
    { 0x0000u, 0x2800u, 0x2c00u, 0x2e00u, 0x3000u, 0x3200u, 0x3400u, 0x3600u, 0x8000u, 0xa800u, 0xac00u, 0xae00u, 0xb000u, 0xb200u, 0xb400u, 0xb600u },
    { 0x0000u, 0x2c00u, 0x3000u, 0x3200u, 0x3400u, 0x3600u, 0x3800u, 0x3a00u, 0x8000u, 0xac00u, 0xb000u, 0xb200u, 0xb400u, 0xb600u, 0xb800u, 0xba00u },
    { 0x0000u, 0x3000u, 0x3400u, 0x3600u, 0x3800u, 0x3a00u, 0x3c00u, 0x3e00u, 0x8000u, 0xb000u, 0xb400u, 0xb600u, 0xb800u, 0xba00u, 0xbc00u, 0xbe00u },
    { 0x0000u, 0x3400u, 0x3800u, 0x3a00u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x8000u, 0xb400u, 0xb800u, 0xba00u, 0xbc00u, 0xbe00u, 0xc000u, 0xc200u },
    { 0x0000u, 0x3800u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u, 0x8000u, 0xb800u, 0xbc00u, 0xbe00u, 0xc000u, 0xc200u, 0xc400u, 0xc600u },
    { 0x0000u, 0x3c00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u, 0x4800u, 0x4a00u, 0x8000u, 0xbc00u, 0xc000u, 0xc200u, 0xc400u, 0xc600u, 0xc800u, 0xca00u },
    { 0x0000u, 0x4000u, 0x4400u, 0x4600u, 0x4800u, 0x4a00u, 0x4c00u, 0x4e00u, 0x8000u, 0xc000u, 0xc400u, 0xc600u, 0xc800u, 0xca00u, 0xcc00u, 0xce00u },
    { 0x0000u, 0x4400u, 0x4800u, 0x4a00u, 0x4c00u, 0x4e00u, 0x5000u, 0x5200u, 0x8000u, 0xc400u, 0xc800u, 0xca00u, 0xcc00u, 0xce00u, 0xd000u, 0xd200u },
    { 0x0000u, 0x4800u, 0x4c00u, 0x4e00u, 0x5000u, 0x5200u, 0x5400u, 0x5600u, 0x8000u, 0xc800u, 0xcc00u, 0xce00u, 0xd000u, 0xd200u, 0xd400u, 0xd600u },
    { 0x0000u, 0x4c00u, 0x5000u, 0x5200u, 0x5400u, 0x5600u, 0x5800u, 0x5a00u, 0x8000u, 0xcc00u, 0xd000u, 0xd200u, 0xd400u, 0xd600u, 0xd800u, 0xda00u },
    { 0x0000u, 0x5000u, 0x5400u, 0x5600u, 0x5800u, 0x5a00u, 0x5c00u, 0x5e00u, 0x8000u, 0xd000u, 0xd400u, 0xd600u, 0xd800u, 0xda00u, 0xdc00u, 0xde00u },
    { 0x0000u, 0x5400u, 0x5800u, 0x5a00u, 0x5c00u, 0x5e00u, 0x6000u, 0x6200u, 0x8000u, 0xd400u, 0xd800u, 0xda00u, 0xdc00u, 0xde00u, 0xe000u, 0xe200u },
    { 0x0000u, 0x5800u, 0x5c00u, 0x5e00u, 0x6000u, 0x6200u, 0x6400u, 0x6600u, 0x8000u, 0xd800u, 0xdc00u, 0xde00u, 0xe000u, 0xe200u, 0xe400u, 0xe600u },
    { 0x0000u, 0x5c00u, 0x6000u, 0x6200u, 0x6400u, 0x6600u, 0x6800u, 0x6a00u, 0x8000u, 0xdc00u, 0xe000u, 0xe200u, 0xe400u, 0xe600u, 0xe800u, 0xea00u },
    { 0x0000u, 0x6000u, 0x6400u, 0x6600u, 0x6800u, 0x6a00u, 0x6c00u, 0x6e00u, 0x8000u, 0xe000u, 0xe400u, 0xe600u, 0xe800u, 0xea00u, 0xec00u, 0xee00u },
    { 0x0000u, 0x6400u, 0x6800u, 0x6a00u, 0x6c00u, 0x6e00u, 0x7000u, 0x7200u, 0x8000u, 0xe400u, 0xe800u, 0xea00u, 0xec00u, 0xee00u, 0xf000u, 0xf200u },
    { 0x0000u, 0x6800u, 0x6c00u, 0x6e00u, 0x7000u, 0x7200u, 0x7400u, 0x7600u, 0x8000u, 0xe800u, 0xec00u, 0xee00u, 0xf000u, 0xf200u, 0xf400u, 0xf600u },
    { 0x0000u, 0x6c00u, 0x7000u, 0x7200u, 0x7400u, 0x7600u, 0x7800u, 0x7a00u, 0x8000u, 0xec00u, 0xf000u, 0xf200u, 0xf400u, 0xf600u, 0xf800u, 0xfa00u },
    { 0x0000u, 0x7000u, 0x7400u, 0x7600u, 0x7800u, 0x7a00u, 0x7c00u, 0x7c00u, 0x8000u, 0xf000u, 0xf400u, 0xf600u, 0xf800u, 0xfa00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7400u, 0x7800u, 0x7a00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xf400u, 0xf800u, 0xfa00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7800u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xf800u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x0000u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x8000u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
    { 0x7e00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7c00u, 0x7e00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u, 0xfc00u },
};
static constant uchar ds4_metal_kmask_iq2xs[8] = {
    1, 2, 4, 8, 16, 32, 64, 128
};
static constant uchar ds4_metal_ksigns_iq2xs[128] = {
      0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
     48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
     80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
     96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};
static constant ulong ds4_metal_iq2xxs_grid[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};
struct block_q2_K {
    uchar scales[256/16];
    uchar qs[256/4];
    half d;
    half dmin;
};
struct block_q4_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[256/2];
};
struct block_iq2_xxs {
    half d;
    ushort qs[256/8];
};
struct block_mxfp4 {
    uchar e;
    uchar qs[32/2];
};
static inline bool ds4_tp_owns_expert(int expert, int n_total,
                                      int tp_rank, int tp_world) {
    if (tp_world <= 1) return true;
    const int first = tp_rank * (n_total / tp_world);
    const int last = tp_rank + 1 == tp_world ? n_total : first + n_total / tp_world;
    return expert >= first && expert < last;
}
struct ds4_metal_dsv4_moe_swiglu_weight_args {
    uint32_t width;
    uint32_t rows;
    uint64_t gate_row_stride;
    uint64_t up_row_stride;
    uint64_t mid_row_stride;
    uint64_t weight_stride;
    uint32_t write_clamped;
    float clamp_value;
};
template <typename type4x4>
void dequantize_q2_K(device const block_q2_K *xb, short il, thread type4x4 & reg) {
    const float d = xb->d;
    const float min = xb->dmin;
    device const uint8_t * q = (device const uint8_t *)xb->qs;
    float dl, ml;
    uint8_t sc = xb->scales[il];
    q = q + 32*(il/8) + 16*(il&1);
    il = (il/2)%4;
    half coef = il>1 ? (il>2 ? 1/64.h : 1/16.h) : (il>0 ? 1/4.h : 1.h);
    uchar mask = il>1 ? (il>2 ? 192 : 48) : (il>0 ? 12 : 3);
    dl = d * (sc & 0xF) * coef, ml = min * (sc >> 4);
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = dl * (q[i] & mask) - ml;
    }
}
static inline uchar2 get_scale_min_k4_just2(int j, int k, device const uchar * q) {
    return j < 4 ? uchar2{uchar(q[j+0+k] & 63), uchar(q[j+4+k] & 63)}
                 : uchar2{uchar((q[j+4+k] & 0xF) | ((q[j-4+k] & 0xc0) >> 2)),
                          uchar((q[j+4+k] >> 4) | ((q[j-0+k] & 0xc0) >> 2))};
}
template <typename type4x4>
void dequantize_q4_K(device const block_q4_K *xb, short il, thread type4x4 &reg) {
    device const uchar *q = xb->qs;
    short is = (il / 4) * 2;
    q = q + (il / 4) * 32 + 16 * (il & 1);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il / 2, xb->scales);
    const float d = il < 2 ?
        (float)xb->d :
        (float)xb->d * (1.0f / 16.0f);
    const float min = (float)xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];
    const ushort mask = il < 2 ? 0x0F : 0xF0;
    for (int i = 0; i < 16; ++i) {
        reg[i / 4][i % 4] = dl * (q[i] & mask) - ml;
    }
}
template <typename type4x4>
void dequantize_mxfp4(device const block_mxfp4 *xb, short il, thread type4x4 &reg) {
    const float d = ds4_metal_e8m0_to_f32(xb->e);
    const uint shift = il == 0 ? 0u : 4u;
#pragma clang loop unroll(full)
    for (short i = 0; i < 32/2; i++) {
        const uint q = ((uint)xb->qs[i] >> shift) & 0x0fu;
        reg[i/4][i%4] = d * ds4_metal_mxfp4_values[q];
    }
}
static __attribute__((noinline)) half ds4_metal_mxfp4_half_fallback_value(
        uchar e,
        uint q) {
    half result;
    result = ds4_metal_e8m0_to_f32(e) * ds4_metal_mxfp4_values[q];
    return result;
}
void dequantize_mxfp4_half_lut(
        device const block_mxfp4 *xb,
        short il,
        thread half4x4 &reg) {
    const uchar e = xb->e;
    const uint shift = il == 0 ? 0u : 4u;
    if (e == 0xffu) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 32/2; i++) {
            const uint q = ((uint)xb->qs[i] >> shift) & 0x0fu;
            reg[i/4][i%4] = ds4_metal_mxfp4_half_fallback_value(e, q);
        }
        return;
    }
#pragma clang loop unroll(full)
    for (short i = 0; i < 32/2; i++) {
        const uint q = ((uint)xb->qs[i] >> shift) & 0x0fu;
        reg[i/4][i%4] = as_type<half>(
            ds4_metal_mxfp4_half_lut[(uint)e][q]);
    }
}
template <typename type4x4>
void dequantize_iq2_xxs(device const block_iq2_xxs * xb, short il, thread type4x4 & reg) {
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    device const uint16_t * q2 = xb->qs + 4*ib32;
    const uint32_t aux32_g = q2[0] | (q2[1] << 16);
    const uint32_t aux32_s = q2[2] | (q2[3] << 16);
    thread const uint8_t * aux8 = (thread const uint8_t *)&aux32_g;
    const float dl = d * (0.5f + (aux32_s >> 28)) * 0.25f;
    constant uint8_t * grid = (constant uint8_t *)(ds4_metal_iq2xxs_grid + aux8[2*il+0]);
    uint8_t signs = ds4_metal_ksigns_iq2xs[(aux32_s >> 14*il) & 127];
    for (int i = 0; i < 8; ++i) {
        reg[i/4][i%4] = dl * grid[i] * (signs & ds4_metal_kmask_iq2xs[i] ? -1.f : 1.f);
    }
    grid = (constant uint8_t *)(ds4_metal_iq2xxs_grid + aux8[2*il+1]);
    signs = ds4_metal_ksigns_iq2xs[(aux32_s >> (14*il+7)) & 127];
    for (int i = 0; i < 8; ++i) {
        reg[2+i/4][i%4] = dl * grid[i] * (signs & ds4_metal_kmask_iq2xs[i] ? -1.f : 1.f);
    }
}
struct ds4_metal_args_mul_mv_id {
    int32_t nei0;
    int32_t nei1;
    uint64_t nbi1;
    int32_t ne00;
    int32_t ne01;
    int32_t ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    int32_t ne10;
    int32_t ne11;
    int32_t ne12;
    int32_t ne13;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    int32_t ne0;
    int32_t ne1;
    uint64_t nb1;
    int32_t nr0;
    int32_t tp_rank;
    int32_t tp_world;
    int32_t tp_addend;
    int32_t tp_expert_base;
};
struct ds4_metal_args_mul_mm_id_map0 {
    int32_t ne02;
    int32_t ne10;
    int32_t ne11;
    uint64_t nb11;
    uint64_t nb12;
    int32_t ne21;
    int32_t ne20;
    uint64_t nb21;
};
struct ds4_metal_args_mul_mm_id {
    int32_t ne00;
    int32_t ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne11;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t ne20;
    int32_t ne21;
    int32_t ne0;
    int32_t ne1;
    int16_t r2;
    int16_t r3;
    int32_t tp_rank;
    int32_t tp_world;
    int32_t tp_expert_base;
};
template<int nr0, typename args_t>
void kernel_mul_mv_q2_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * shmem,
        uint3 tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00/256;
    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int first_row = (r0 * NSG + sgitg) * nr0;
    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;
    const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12 )*args.nb12 + (i13 )*args.nb13;
    device const block_q2_K * x = (device const block_q2_K *) (src0 + offset0);
    device const float * y = (device const float *) (src1 + offset1);
    float yl[32];
    float sumf[nr0]={0.f};
    const short ix = tiisg/8;
    const short it = tiisg%8;
    const short iq = it/4;
    const short ir = it%4;
    const short is = (8*ir)/16;
    device const float * y4 = y + ix * 256 + 128 * iq + 8 * ir;
    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+32]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+64]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+96]; sumy[3] += yl[i+24];
        }
        device const uint8_t * sc = (device const uint8_t *)x[ib].scales + 8*iq + is;
        device const uint16_t * qs = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half * dh = &x[ib].d;
        for (short row = 0; row < nr0; row++) {
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            for (int i = 0; i < 8; i += 2) {
                acc1[0] += yl[i+ 0] * (qs[i/2] & 0x0003);
                acc2[0] += yl[i+ 1] * (qs[i/2] & 0x0300);
                acc1[1] += yl[i+ 8] * (qs[i/2] & 0x000c);
                acc2[1] += yl[i+ 9] * (qs[i/2] & 0x0c00);
                acc1[2] += yl[i+16] * (qs[i/2] & 0x0030);
                acc2[2] += yl[i+17] * (qs[i/2] & 0x3000);
                acc1[3] += yl[i+24] * (qs[i/2] & 0x00c0);
                acc2[3] += yl[i+25] * (qs[i/2] & 0xc000);
            }
            float dall = dh[0];
            float dmin = dh[1] * 1.f/16.f;
            sumf[row] += dall * ((acc1[0] + 1.f/256.f * acc2[0]) * (sc[0] & 0xF) * 1.f/ 1.f +
                                 (acc1[1] + 1.f/256.f * acc2[1]) * (sc[2] & 0xF) * 1.f/ 4.f +
                                 (acc1[2] + 1.f/256.f * acc2[2]) * (sc[4] & 0xF) * 1.f/16.f +
                                 (acc1[3] + 1.f/256.f * acc2[3]) * (sc[6] & 0xF) * 1.f/64.f) -
                         dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) + sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));
            qs += args.nb01/2;
            sc += args.nb01;
            dh += args.nb01/2;
        }
        y4 += 4 * 256;
    }
    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;
    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}
typedef void (kernel_mul_mv2_disp_t)(
        ds4_metal_args_mul_mv args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * shmem,
        uint3 tgpig,
        ushort tiisg,
        ushort sgitg);
template<kernel_mul_mv2_disp_t disp_fn>
void mmv_fn(
        ds4_metal_args_mul_mv args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * shmem,
        uint3 tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}
typedef decltype(mmv_fn<kernel_mul_mv_q2_K_f32_impl<4>>) mul_mv_id_disp_fn_t;
template<mul_mv_id_disp_fn_t disp_fn>
kernel void kernel_mul_mv_id(
        constant ds4_metal_args_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device char * dst,
        device const char * ids,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)tiitg;
    const int iid1 = tgpig.z/args.nei0;
    const int idx = tgpig.z%args.nei0;
    tgpig.z = 0;
    const int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];
    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;
    const int64_t i1 = idx;
    const int64_t i2 = i12;
    device char * dst_cur = dst + (i1*args.ne0 + i2*args.ne1*args.ne0)*sizeof(float);
    if (!ds4_tp_owns_expert(i02, args.ne02, args.tp_rank, args.tp_world)) {
        const short NSG = FC_mul_mv_nsg;
        const int row0 = (tgpig.x * NSG + sgitg) * args.nr0;
        device float *dst_f32 = (device float *)dst_cur;
        for (int r = 0; r < args.nr0 && row0 + r < args.ne0; r++) {
            if (tiisg == 0) dst_f32[row0 + r] = 0.0f;
        }
        return;
    }
    device const char * src0_cur =
        src0s + (int64_t)(i02 - args.tp_expert_base)*args.nb02;
    device const char * src1_cur = src1 + i11*args.nb11 + i12*args.nb12;
    ds4_metal_args_mul_mv args0 = {
                    args.ne00,
                    args.ne01,
                    1,
                    args.nb00,
                    args.nb01,
                    args.nb02,
                    args.nb02,
                    args.ne10,
                    1,
                    1,
                    args.nb10,
                    args.nb11,
                    args.nb12,
                    args.nb12,
                    args.ne0,
                    1,
                    args.nr0,
                    1,
                    1,
    };
    disp_fn(
        args0,
                   src0_cur,
                   src1_cur,
                   dst_cur,
        shmem,
        tgpig,
        tiitg,
        tiisg,
        sgitg);
}
typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_K_f32_impl<4>>>) kernel_mul_mv_id_q_t;
typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q8_0_f32_impl<2>>>) kernel_mul_mv_id_q8_0_t;
template<short ne20>
kernel void kernel_mul_mm_id_map0(
        constant ds4_metal_args_mul_mm_id_map0 & args,
        device const char * src2,
        device char * htpe,
        device char * hids,
        device char * work,
        threadgroup char * shmem [[threadgroup(0)]],
        ushort tpitg[[thread_position_in_threadgroup]],
        ushort ntg[[threads_per_threadgroup]]) {
    const short ide = tpitg;
    uint32_t n_all = 0;
    device int32_t * ids_i32 = (device int32_t *) hids + ide*args.ne21;
    for (int i21 = 0; i21 < args.ne21; i21 += ntg) {
        if (i21 + tpitg < args.ne21) {
            device const int32_t * src2_i32 = (device const int32_t *) (src2 + (i21 + tpitg)*args.nb21);
            threadgroup uint16_t * sids = (threadgroup uint16_t *) shmem + tpitg*ne20;

#pragma unroll(ne20)

            for (short i20 = 0; i20 < ne20; i20++) {
                sids[i20] = src2_i32[i20];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short t = 0; t < ntg; t++) {
            if (i21 + t >= args.ne21) {
                break;
            }
            threadgroup const uint16_t * sids = (threadgroup const uint16_t *) shmem + t*ne20;
            short sel = 0;

#pragma unroll(ne20)

            for (short i20 = 0; i20 < ne20; i20++) {
                sel += (sids[i20] == ide)*(i20 + 1);
            }
            ids_i32[n_all] = (i21 + t)*ne20 + sel - 1;
            n_all += sel > 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device uint32_t * tpe_u32 = (device uint32_t *) (htpe);
    tpe_u32[ide] = n_all;
    threadgroup uint16_t * tile_counts = (threadgroup uint16_t *) shmem;
    const uint16_t n_tiles = (uint16_t)((n_all + 31u) / 32u);
    tile_counts[ide] = n_tiles;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t tile_base = 0;
    for (ushort i = 0; i < ide; i++) {
        tile_base += tile_counts[i];
    }
    device uint32_t * work_count = (device uint32_t *) work;
    device uint2 * work_items = (device uint2 *)(work + 8);
    for (uint32_t tile = 0; tile < n_tiles; tile++) {
        work_items[tile_base + tile] = uint2((uint32_t)ide, tile * 32u);
    }
    if (ide + 1u == ntg) {
        work_count[0] = tile_base + n_tiles;
    }
}
typedef decltype(kernel_mul_mm_id_map0<1>) kernel_mul_mm_id_map0_t;
template<short ne20>
kernel void kernel_mul_mm_id_map_scatter_work(
        constant ds4_metal_args_mul_mm_id_map0 & args,
        device const char * src2,
        device char * htpe,
        device char * hids,
        device char * work,
        threadgroup char * shmem [[threadgroup(0)]],
        ushort tpitg[[thread_position_in_threadgroup]],
        ushort ntg[[threads_per_threadgroup]]) {
    threadgroup atomic_uint * counts =
        (threadgroup atomic_uint *) shmem;
    threadgroup uint16_t * tile_counts =
        (threadgroup uint16_t *)(shmem +
            (uint32_t)args.ne02*sizeof(uint32_t));
    device uint32_t * tpe_u32 = (device uint32_t *) htpe;
    device int32_t * ids_i32 = (device int32_t *) hids;
    if (tpitg < args.ne02) {
        atomic_store_explicit(counts + tpitg, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i21 = tpitg; i21 < args.ne21; i21 += ntg) {
        device const int32_t * src2_i32 =
            (device const int32_t *)(src2 + i21*args.nb21);

#pragma unroll(ne20)

        for (short i20 = 0; i20 < ne20; i20++) {
            const int32_t expert = src2_i32[i20];
            if ((uint32_t)expert >= (uint32_t)args.ne02) {
                continue;
            }
            const uint32_t row = atomic_fetch_add_explicit(
                counts + expert, 1u, memory_order_relaxed);
            if (row < (uint32_t)args.ne21) {
                ids_i32[(uint32_t)expert*args.ne21 + row] =
                    i21*ne20 + i20;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const short ide = tpitg;
    const uint32_t n_all = min(
        atomic_load_explicit(counts + ide, memory_order_relaxed),
        (uint32_t)args.ne21);
    tpe_u32[ide] = n_all;
    const uint16_t n_tiles = (uint16_t)((n_all + 31u) / 32u);
    tile_counts[ide] = n_tiles;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t tile_base = 0;
    for (ushort i = 0; i < ide; i++) {
        tile_base += tile_counts[i];
    }
    device uint32_t * work_count = (device uint32_t *) work;
    device uint2 * work_items = (device uint2 *)(work + 8);
    for (uint32_t tile = 0; tile < n_tiles; tile++) {
        work_items[tile_base + tile] =
            uint2((uint32_t)ide, tile * 32u);
    }
    if (ide + 1u == ntg) {
        work_count[0] = tile_base + n_tiles;
    }
}
typedef decltype(kernel_mul_mm_id_map_scatter_work<6>)
    kernel_mul_mm_id_map_scatter_work_t;
template<short NR1, typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4, bool CULL_TAIL_SIMDGROUPS = false, bool EXPERT_ADDRESSES = false>
kernel void kernel_mul_mm_id(
        constant ds4_metal_args_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device char * dst,
        device const char * work,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64;
    static_assert(NR1 == 32, "kernel_mul_mm_id accumulator layout supports only 32 routed rows");
    constexpr int NK = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;
    constexpr int SA_BYTES = NR0 * NR1 * (int)sizeof(S0);
    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + SA_BYTES);
    device const uint32_t * work_count = (device const uint32_t *) work;
    const uint32_t work_index = tgpig.x;
    if (work_index >= work_count[0]) {
        return;
    }
    device const uint2 * work_items = (device const uint2 *)(work + 8);
    const uint2 item = work_items[work_index];
    const int im = (int)item.x;
    const int r0 = tgpig.y*NR0;
    const int r1 = (int)item.y;
    device const uint32_t * tpe_u32 = (device const uint32_t *) (htpe);
    device const int32_t * ids_i32 = (device const int32_t *) (hids);
    const int32_t neh1 = tpe_u32[im];
    if (r1 >= neh1) {
        return;
    }
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = ( neh1 - r1 < NR1) ? ( neh1 - r1) : NR1;
    const bool mma_active =
        !CULL_TAIL_SIMDGROUPS || 16*(short)(sgitg/2) < nr1;
    if (!ds4_tp_owns_expert(im, args.ne02, args.tp_rank, args.tp_world)) {
        for (short j = sgitg; j < nr1; j += 4) {
            const int idj = ids_i32[im*args.ne21 + r1 + j];
            const short ide = idj % args.ne20;
            const short idt = idj / args.ne20;
            device float * D = (device float *) dst + r0 + ide*args.ne0 + idt*args.ne1*args.ne0;
            for (int i = tiisg; i < nr0; i += 32) {
                D[i] = 0.0f;
            }
        }
        return;
    }
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1;
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1;
    const short il0 = (tiitg % NL0);
    short il = il0;
    const int id = ids_i32[im*args.ne21 + r1 + lr1];
    const short i11 = (id % args.ne20) % args.ne11;
    const short i12 = (id / args.ne20);
    const short i13 = 0;
    const uint64_t offset0 = EXPERT_ADDRESSES ? 0 :
        (uint64_t)(im - args.tp_expert_base)*args.nb02 + i13*args.nb03;
    const short offset1 = il0/nl;
    if (EXPERT_ADDRESSES) {
        src0 = reinterpret_cast<device const char *>(
            ((device const uint64_t *)src0)[im]);
    }
    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;
    const short iy = 8*(tiitg % NL1);
    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*i11
        + args.nb10*iy);
    S0_8x8 ma[4];
    S1_8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;
                const short ib = 8*sx + sy;
                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;
                const short ib = 8*sx + sy;
                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }
        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;
                const short lx = i;
                const short ly = (tiitg/NL1)%8;
                const short ib = 4*sx + sy;
                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;
            const short ly = (tiitg/NL1)%8;
            const short ib = 4*sx + sy;
            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }
        il = (il + 2 < nl) ? il + 2 : il % 2;
        x = (il < 2) ? x + (2 + nl - 1)/nl : x;
        y += NK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));
        if (mma_active) {
#pragma clang loop unroll(full)
            for (short ik = 0; ik < NK/8; ik++) {
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (short i = 0; i < 4; i++) {
                    simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (short i = 0; i < 2; i++) {
                    simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (short i = 0; i < 8; i++){
                    simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
                }
                lsma += 8*64;
                lsmb += 4*64;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;
    if (mma_active) {
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = sgitg; j < nr1; j += 4) {
        const int idj = ids_i32[im*args.ne21 + r1 + j];
        const short ide = idj % args.ne20;
        const short idt = idj / args.ne20;
        device float * D = (device float *) dst + r0 + ide*args.ne0 + idt*args.ne1*args.ne0;
        device float4 * D4 = (device float4 *) D;
        threadgroup float * C = (threadgroup float *) shmem + j*NR0;
        threadgroup float4 * C4 = (threadgroup float4 *) C;
        int i = tiisg;
        for (; i < nr0/4; i += 32) {
            *(D4 + i) = *(C4 + i);
        }
        i = (4*(nr0/4)) + tiisg;
        for (; i < nr0; i += 32) {
            *(D + i) = *(C + i);
        }
    }
}
template<short NR1, typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm_id_addr(
        constant ds4_metal_args_mul_mm_id & args,
        device const uint64_t * src0_addrs,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64;
    static_assert(NR1 == 32, "kernel_mul_mm_id_addr accumulator layout supports only 32 routed rows");
    constexpr int NK = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;
    constexpr int SA_BYTES = NR0 * NR1 * (int)sizeof(S0);
    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + SA_BYTES);
    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;
    device const uint32_t * tpe_u32 = (device const uint32_t *) (htpe);
    device const int32_t * ids_i32 = (device const int32_t *) (hids);
    const int32_t neh1 = tpe_u32[im];
    if (r1 >= neh1) {
        return;
    }
    const uint64_t base_addr = src0_addrs[im];
    if (base_addr == 0) {
        return;
    }
    device const char * src0 = reinterpret_cast<device const char *>(base_addr);
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = ( neh1 - r1 < NR1) ? ( neh1 - r1) : NR1;
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1;
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1;
    const short il0 = (tiitg % NL0);
    short il = il0;
    const int id = ids_i32[im*args.ne21 + r1 + lr1];
    const short i11 = (id % args.ne20) % args.ne11;
    const short i12 = (id / args.ne20);
    const short i13 = 0;
    const short offset1 = il0/nl;
    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0)) + offset1;
    const short iy = 8*(tiitg % NL1);
    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*i11
        + args.nb10*iy);
    S0_8x8 ma[4];
    S1_8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;
                const short ib = 8*sx + sy;
                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;
                const short ib = 8*sx + sy;
                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }
        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;
                const short lx = i;
                const short ly = (tiitg/NL1)%8;
                const short ib = 4*sx + sy;
                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;
            const short ly = (tiitg/NL1)%8;
            const short ib = 4*sx + sy;
            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }
        il = (il + 2 < nl) ? il + 2 : il % 2;
        x = (il < 2) ? x + (2 + nl - 1)/nl : x;
        y += NK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));
#pragma clang loop unroll(full)
        for (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }
            lsma += 8*64;
            lsmb += 4*64;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;
    for (short i = 0; i < 8; i++) {
        simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short j = sgitg; j < nr1; j += 4) {
        const int idj = ids_i32[im*args.ne21 + r1 + j];
        const short ide = idj % args.ne20;
        const short idt = idj / args.ne20;
        device float * D = (device float *) dst + r0 + ide*args.ne0 + idt*args.ne1*args.ne0;
        device float4 * D4 = (device float4 *) D;
        threadgroup float * C = (threadgroup float *) shmem + j*NR0;
        threadgroup float4 * C4 = (threadgroup float4 *) C;
        int i = tiisg;
        for (; i < nr0/4; i += 32) {
            *(D4 + i) = *(C4 + i);
        }
        i = (4*(nr0/4)) + tiisg;
        for (; i < nr0; i += 32) {
            *(D + i) = *(C + i);
        }
    }
}
template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread half4x4 &), bool CULL_TAIL_SIMDGROUPS = false>
kernel void kernel_mul_mm_id_pair_swiglu_f16_impl(
        constant ds4_metal_args_mul_mm_id & args,
        constant ds4_metal_dsv4_moe_swiglu_weight_args & act,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device char * dst_mid,
        device const char * weights,
        device const char * work,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa_gate = (threadgroup half *)(shmem);
    threadgroup half *sa_up = (threadgroup half *)(shmem + 4096);
    threadgroup half *sb = (threadgroup half *)(shmem + 8192);
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;
    device const uint32_t * work_count = (device const uint32_t *) work;
    const uint32_t work_index = tgpig.x;
    if (work_index >= work_count[0]) {
        return;
    }
    device const uint2 * work_items = (device const uint2 *)(work + 8);
    const uint2 item = work_items[work_index];
    const int im = (int)item.x;
    const int r0 = tgpig.y*NR0;
    const int r1 = (int)item.y;
    device const uint32_t * tpe_u32 = (device const uint32_t *) (htpe);
    device const int32_t * ids_i32 = (device const int32_t *) (hids);
    const int32_t neh1 = tpe_u32[im];
    if (r1 >= neh1) {
        return;
    }
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = ( neh1 - r1 < NR1) ? ( neh1 - r1) : NR1;
    const bool mma_active =
        !CULL_TAIL_SIMDGROUPS || 16*(short)(sgitg/2) < nr1;
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1;
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1;
    const short il0 = (tiitg % NL0);
    short il = il0;
    const int id = ids_i32[im*args.ne21 + r1 + lr1];
    const short i11 = (id % args.ne20) % args.ne11;
    const short i12 = (id / args.ne20);
    const short i13 = 0;
    const uint64_t offset0 = im*args.nb02 + i13*args.nb03;
    const short offset1 = il0/nl;
    device const block_q * xg =
        (device const block_q *)(src0_gate + args.nb01*(r0 + lr0) + offset0) + offset1;
    device const block_q * xu =
        (device const block_q *)(src0_up + args.nb01*(r0 + lr0) + offset0) + offset1;
    const short iy = 8*(tiitg % NL1);
    device const float * y = (device const float *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*i11
        + args.nb10*iy);
    simdgroup_half8x8 ma_g[4];
    simdgroup_half8x8 ma_u[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc_gate[8];
    simdgroup_float8x8 mc_up[8];
    for (short i = 0; i < 8; i++) {
        mc_gate[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
        mc_up[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        half4x4 temp_gate;
        dequantize_func(xg, il, temp_gate);
        half4x4 temp_up;
        dequantize_func(xu, il, temp_up);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const short sx_b = (tiitg%NL1);
            const short sy_b = (tiitg/NL1)/8;
            const short ly_b = (tiitg/NL1)%8;
            const short ib_b = 4*sx_b + sy_b;
            *(threadgroup half2x4 *)(sb + 64*ib_b + 8*ly_b) =
                (half2x4)(*((device float2x4 *) y));
        }
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            const short sx = 2*il0 + i/8;
            const short sy = (tiitg/NL0)/8;
            const short lx = (tiitg/NL0)%8;
            const short ly = i%8;
            const short ib = 8*sx + sy;
            *(sa_gate + 64*ib + 8*ly + lx) = temp_gate[i/4][i%4];
            *(sa_up + 64*ib + 8*ly + lx) = temp_up[i/4][i%4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half * lsma_gate = (sa_gate + 4*64*(sgitg%2));
        threadgroup const half * lsma_up = (sa_up + 4*64*(sgitg%2));
        threadgroup const half * lsmb = (sb + 2*64*(sgitg/2));
        if (mma_active) {
#pragma clang loop unroll(full)
            for (short ik = 0; ik < NK/8; ik++) {
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (short i = 0; i < 4; i++) {
                    simdgroup_load(ma_g[i], lsma_gate + 64*i, 8, 0, false);
                    simdgroup_load(ma_u[i], lsma_up + 64*i, 8, 0, false);
                }
#pragma clang loop unroll(full)
                for (short i = 0; i < 2; i++) {
                    simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (short i = 0; i < 8; i++) {
                    simdgroup_multiply_accumulate(mc_gate[i], mb[i/4], ma_g[i%4], mc_gate[i]);
                    simdgroup_multiply_accumulate(mc_up[i], mb[i/4], ma_u[i%4], mc_up[i]);
                }
                lsma_gate += 8*64;
                lsma_up += 8*64;
                lsmb += 4*64;
            }
        }
        il = (il + 2 < nl) ? il + 2 : il % 2;
        xg = (il < 2) ? xg + (2 + nl - 1)/nl : xg;
        xu = (il < 2) ? xu + (2 + nl - 1)/nl : xu;
        y += NK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * temp_gate = (threadgroup float *) shmem;
    threadgroup float * temp_up = temp_gate + NR0*NR1;
    threadgroup float * temp_gate_str =
        temp_gate + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;
    threadgroup float * temp_up_str =
        temp_up + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;
    if (mma_active) {
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc_gate[i], temp_gate_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
            simdgroup_store(mc_up[i], temp_up_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float c = act.clamp_value;
    for (short j = sgitg; j < nr1; j += 4) {
        const int idj = ids_i32[im*args.ne21 + r1 + j];
        const short ide = idj % args.ne20;
        const short idt = idj / args.ne20;
        device half *D = (device half *)(dst_mid +
            ((uint64_t)idt*args.ne1 + (uint64_t)ide)*act.mid_row_stride) + r0;
        device const float *w = (device const float *)(weights + (uint64_t)idj*act.weight_stride);
        const float route_weight = w[0];
        threadgroup float *Cg = temp_gate + j*NR0;
        threadgroup float *Cu = temp_up + j*NR0;
        int i = tiisg;
        for (; i < nr0; i += 32) {
            float g = Cg[i];
            float u = Cu[i];
            if (c > 1.0e-6f) {
                g = min(g, c);
                u = clamp(u, -c, c);
            }
            const float silu = g / (1.0f + exp(-g));
            D[i] = (half)(silu * u * route_weight);
        }
    }
}
template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread half4x4 &)>
kernel void kernel_mul_mm_id_pair_swiglu_f16_compact_tail_impl(
        constant ds4_metal_args_mul_mm_id & args,
        constant ds4_metal_dsv4_moe_swiglu_weight_args & act,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device char * dst_mid,
        device const char * weights,
        device const char * work,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup half *sa_gate = (threadgroup half *)(shmem);
    threadgroup half *sa_up = (threadgroup half *)(shmem + 2048);
    threadgroup half *sb = (threadgroup half *)(shmem + 4096);
    constexpr int NR0 = 32;
    constexpr int NR1 = 32;
    constexpr int NK = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;
    device const uint32_t * work_count = (device const uint32_t *) work;
    const uint32_t work_index = tgpig.x;
    if (work_index >= work_count[0]) {
        return;
    }
    device const uint2 * work_items = (device const uint2 *)(work + 8);
    const uint2 item = work_items[work_index];
    const int im = (int)item.x;
    const int r0 = tgpig.y*NR0;
    const int r1 = (int)item.y;
    device const uint32_t * tpe_u32 = (device const uint32_t *) (htpe);
    device const int32_t * ids_i32 = (device const int32_t *) (hids);
    const int32_t neh1 = tpe_u32[im];
    if (r1 >= neh1) {
        return;
    }
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = ( neh1 - r1 < NR1) ? ( neh1 - r1) : NR1;
    const bool mma_active = 16*(short)sgitg < nr1;
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1;
    const short row_b0 = (short)tiitg/NL1;
    const short row_b1 = row_b0 + 16;
    const short lr1_b0 = row_b0 < nr1 ? row_b0 : nr1 - 1;
    const short lr1_b1 = row_b1 < nr1 ? row_b1 : nr1 - 1;
    const short il0 = (tiitg % NL0);
    short il = il0;
    const int id_b0 = ids_i32[im*args.ne21 + r1 + lr1_b0];
    const int id_b1 = ids_i32[im*args.ne21 + r1 + lr1_b1];
    const short i11_b0 = (id_b0 % args.ne20) % args.ne11;
    const short i12_b0 = (id_b0 / args.ne20);
    const short i11_b1 = (id_b1 % args.ne20) % args.ne11;
    const short i12_b1 = (id_b1 / args.ne20);
    const short i13 = 0;
    const uint64_t offset0 = im*args.nb02 + i13*args.nb03;
    const short offset1 = il0/nl;
    device const block_q * xg =
        (device const block_q *)(src0_gate + args.nb01*(r0 + lr0) + offset0) + offset1;
    device const block_q * xu =
        (device const block_q *)(src0_up + args.nb01*(r0 + lr0) + offset0) + offset1;
    const short iy = 8*(tiitg % NL1);
    device const float * y_b0 = (device const float *)(src1
        + args.nb13*i13
        + args.nb12*i12_b0
        + args.nb11*i11_b0
        + args.nb10*iy);
    device const float * y_b1 = (device const float *)(src1
        + args.nb13*i13
        + args.nb12*i12_b1
        + args.nb11*i11_b1
        + args.nb10*iy);
    simdgroup_half8x8 ma_g[4];
    simdgroup_half8x8 ma_u[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc_gate[8];
    simdgroup_float8x8 mc_up[8];
    for (short i = 0; i < 8; i++) {
        mc_gate[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
        mc_up[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        half4x4 temp_gate;
        dequantize_func(xg, il, temp_gate);
        half4x4 temp_up;
        dequantize_func(xu, il, temp_up);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const short sx_b = (tiitg%NL1);
            const short sy_b0 = row_b0/8;
            const short sy_b1 = row_b1/8;
            const short ly_b = row_b0%8;
            const short ib_b0 = 4*sx_b + sy_b0;
            const short ib_b1 = 4*sx_b + sy_b1;
            *(threadgroup half2x4 *)(sb + 64*ib_b0 + 8*ly_b) =
                (half2x4)(*((device float2x4 *) y_b0));
            *(threadgroup half2x4 *)(sb + 64*ib_b1 + 8*ly_b) =
                (half2x4)(*((device float2x4 *) y_b1));
        }
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            const short sx = 2*il0 + i/8;
            const short sy = (tiitg/NL0)/8;
            const short lx = (tiitg/NL0)%8;
            const short ly = i%8;
            const short ib = 4*sx + sy;
            *(sa_gate + 64*ib + 8*ly + lx) = temp_gate[i/4][i%4];
            *(sa_up + 64*ib + 8*ly + lx) = temp_up[i/4][i%4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half * lsma_gate = sa_gate;
        threadgroup const half * lsma_up = sa_up;
        threadgroup const half * lsmb = sb + 2*64*sgitg;
        if (mma_active) {
#pragma clang loop unroll(full)
            for (short ik = 0; ik < NK/8; ik++) {
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (short i = 0; i < 4; i++) {
                    simdgroup_load(ma_g[i], lsma_gate + 64*i, 8, 0, false);
                    simdgroup_load(ma_u[i], lsma_up + 64*i, 8, 0, false);
                }
#pragma clang loop unroll(full)
                for (short i = 0; i < 2; i++) {
                    simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (short i = 0; i < 8; i++) {
                    simdgroup_multiply_accumulate(mc_gate[i], mb[i/4], ma_g[i%4], mc_gate[i]);
                    simdgroup_multiply_accumulate(mc_up[i], mb[i/4], ma_u[i%4], mc_up[i]);
                }
                lsma_gate += 4*64;
                lsma_up += 4*64;
                lsmb += 4*64;
            }
        }
        il = (il + 2 < nl) ? il + 2 : il % 2;
        xg = (il < 2) ? xg + (2 + nl - 1)/nl : xg;
        xu = (il < 2) ? xu + (2 + nl - 1)/nl : xu;
        y_b0 += NK;
        y_b1 += NK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * temp_gate = (threadgroup float *) shmem;
    threadgroup float * temp_up = temp_gate + NR0*NR1;
    threadgroup float * temp_gate_str = temp_gate + 16*sgitg*NR0;
    threadgroup float * temp_up_str = temp_up + 16*sgitg*NR0;
    if (mma_active) {
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc_gate[i], temp_gate_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
            simdgroup_store(mc_up[i], temp_up_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float c = act.clamp_value;
    for (short j = sgitg; j < nr1; j += 2) {
        const int idj = ids_i32[im*args.ne21 + r1 + j];
        const short ide = idj % args.ne20;
        const short idt = idj / args.ne20;
        device half *D = (device half *)(dst_mid +
            ((uint64_t)idt*args.ne1 + (uint64_t)ide)*act.mid_row_stride) + r0;
        device const float *w = (device const float *)(weights + (uint64_t)idj*act.weight_stride);
        const float route_weight = w[0];
        threadgroup float *Cg = temp_gate + j*NR0;
        threadgroup float *Cu = temp_up + j*NR0;
        int i = tiisg;
        for (; i < nr0; i += 32) {
            float g = Cg[i];
            float u = Cu[i];
            if (c > 1.0e-6f) {
                g = min(g, c);
                u = clamp(u, -c, c);
            }
            const float silu = g / (1.0f + exp(-g));
            D[i] = (half)(silu * u * route_weight);
        }
    }
}
typedef decltype(kernel_mul_mm_id_pair_swiglu_f16_impl<block_iq2_xxs, 16, dequantize_iq2_xxs>) mul_mm_id_pair_swiglu_f16_iq2;
typedef decltype(kernel_mul_mm_id_pair_swiglu_f16_impl<block_q4_K, 16, dequantize_q4_K>) mul_mm_id_pair_swiglu_f16_q4;
typedef decltype(kernel_mul_mm_id_pair_swiglu_f16_impl<block_mxfp4, 2, dequantize_mxfp4>) mul_mm_id_pair_swiglu_f16_mxfp4;
typedef decltype(kernel_mul_mm_id_pair_swiglu_f16_impl<block_mxfp4, 2, dequantize_mxfp4, true>) mul_mm_id_pair_swiglu_f16_mxfp4_tail_cull;
typedef decltype(kernel_mul_mm_id_pair_swiglu_f16_compact_tail_impl<block_mxfp4, 2, dequantize_mxfp4>) mul_mm_id_pair_swiglu_f16_mxfp4_compact_tail;
typedef decltype(kernel_mul_mm_id<32, half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_q2_K, 16, dequantize_q2_K, float, float4x4, float, float2x4>) mul_mm_id;
typedef decltype(kernel_mul_mm_id<32, half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_q2_K, 16, dequantize_q2_K, half, half4x4, half, half2x4>) mul_mm_id_f16_rhs;
typedef decltype(kernel_mul_mm_id<32, half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_mxfp4, 2, dequantize_mxfp4, half, half4x4, half, half2x4, true>) mul_mm_id_mxfp4_f16_rhs_tail_cull;
typedef decltype(kernel_mul_mm_id<32, half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_mxfp4, 2, dequantize_mxfp4_half_lut, half, half4x4, half, half2x4>) mul_mm_id_mxfp4_f16_rhs_half_lut;
typedef decltype(kernel_mul_mm_id<32, half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_mxfp4, 2, dequantize_mxfp4_half_lut, half, half4x4, half, half2x4, true>) mul_mm_id_mxfp4_f16_rhs_half_lut_tail_cull;
typedef decltype(kernel_mul_mm_id_addr<32, half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_q2_K, 16, dequantize_q2_K, float, float4x4, float, float2x4>) mul_mm_id_addr;
typedef decltype(kernel_mul_mm_id_addr<32, half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_q2_K, 16, dequantize_q2_K, half, half4x4, half, half2x4>) mul_mm_id_addr_f16_rhs;
static inline uint4 llms_cf_en(uint4 e) { return e; }
static inline uint4 llms_cf_en(uint2 e) { return uint4(e.x, e.y, 0xFFFFFFFFu, 0xFFFFFFFFu); }
static inline uint4 llms_cf_en(uint e) { return uint4(e, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu); }
template <int K, typename ET, int NPL, bool CANARY>
static inline void llms_bs64_impl(constant ds4_metal_args_mul_mv_id & args, constant ds4_metal_dsv4_moe_swiglu_weight_args & act,
        device const uint64_t * gate_addrs, device const uint64_t * up_addrs, device char * dst_gate, device char * dst_up, device char * dst_mid,
        device const char * ids, device const char * weights, device const ET * entries, device const uint * XP, device const float2 * XS,
        threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    constexpr int V = 2 * K, NSGV = 5, RTG = 32;
    uint pn[K]; int nrow = K;
    uint4 e4 = uint4(0xFFFFFFFFu);
    if (K == 8) { device const uint * e8 = (device const uint *)entries + 8u * tgpig.z; for (int k = 0; k < K; ++k) pn[k] = e8[k]; }
    else e4 = llms_cf_en(entries[tgpig.z]);
    if (K == 8) { }
    else if (K == 4) { nrow = e4.w != 0xFFFFFFFFu ? 4 : 3; pn[0] = e4.x; pn[1 % K] = e4.y; pn[2 % K] = e4.z; pn[K - 1] = nrow == 4 ? e4.w : e4.x; }
    else if (K == 2) { nrow = e4.y != 0xFFFFFFFFu ? 2 : 1; pn[0] = e4.x; pn[K - 1] = nrow == 2 ? e4.y : e4.x; }
    else { nrow = 1; pn[0] = e4.x; }
    const bool full = nrow == K;
    int iid1[K], idx[K];
    for (int k = 0; k < K; ++k) { iid1[k] = (int)(pn[k] / (uint)args.nei0); idx[k] = (int)(pn[k] % (uint)args.nei0); }
    const int32_t i02 = ((device const int32_t *)(ids + iid1[0] * args.nbi1))[idx[0]];
    if (i02 < 0 || i02 >= args.ne02 || i02 >= 384) return;
    const uint64_t gate_addr = gate_addrs[(uint)i02], up_addr = up_addrs[(uint)i02];
    if (gate_addr == 0 || up_addr == 0) return;
    threadgroup float * part = (threadgroup float *)shmem;
    const ushort tid = sgitg * 32 + tiisg, nthr = 32 * NSGV;
    uint B[K][NPL], B1[K][NPL]; float sx[K], sm[K]; bool fir = false; uint sh = 1u;
    for (int t = 0; t < K; t++) {
        device const uint * xp = XP + ((uint64_t)iid1[t] * 160u + tid) * 16u;
        for (int p = 0; p < NPL; p++) { B[t][p] = xp[p]; B1[t][p] = xp[8 + p]; }
        const float2 s2 = XS[(uint64_t)iid1[t] * 160u + tid]; sx[t] = fabs(s2.x); sm[t] = s2.y; if (s2.x < 0.f) { fir = true; sh = 0u; }
    }
    const int r0 = tgpig.x * RTG;
    const bool wide44 = args.ne02 == 384;
    device const uchar * gb = reinterpret_cast<device const uchar *>(gate_addr) + (uint64_t)r0 * (wide44 ? 1288u : 1400u);
    device const uchar * ub = reinterpret_cast<device const uchar *>(up_addr) + (uint64_t)r0 * (wide44 ? 1288u : 1400u);
    for (int r = 0; r < RTG; r++) {
        const uint qi = uint(r) * (wide44 ? 161u : 175u) + uint(tid);
        const uint ci = uint(r) * 1400u + 1280u + (uint(tid) >> 1);
        const uint di = uint(r) * 350u + 340u + (uint(tid) >> 4);
        uint2 qg = ((device const uint2 *)gb)[qi], qu = ((device const uint2 *)ub)[qi];
        if (CANARY) { qg = qg.yx; qu = qu.yx; }
        const uint wi = uint(r) * 644u + 640u + uint(tid) / 40u, cg = wide44 ? 0u : uint(gb[ci]), cu = wide44 ? 0u : uint(ub[ci]);
        const float2 Dg = wide44 ? float2(0.f) : float2(((device const half2 *)gb)[di]), Du = wide44 ? float2(0.f) : float2(((device const half2 *)ub)[di]);
        const float gsx = wide44 ? float(((device const half *)gb)[wi]) : Dg.x * float(fir ? cg : (cg & 15u)), gsm = wide44 || fir ? -.5f * gsx : -Dg.y * float(cg >> 4), usx = wide44 ? float(((device const half *)ub)[wi]) : Du.x * float(fir ? cu : (cu & 15u)), usm = wide44 || fir ? -.5f * usx : -Du.y * float(cu >> 4);
        float v[V];
        for (int t = 0; t < K; t++) {
            int ag = -(int)((popcount(qg.y & B1[t][NPL - 1]) << sh) + popcount(qg.x & B[t][NPL - 1]));
            int au = -(int)((popcount(qu.y & B1[t][NPL - 1]) << sh) + popcount(qu.x & B[t][NPL - 1]));
            for (int p = NPL - 2; p >= 0; p--) {
                ag = 2 * ag + (int)((popcount(qg.y & B1[t][p]) << sh) + popcount(qg.x & B[t][p]));
                au = 2 * au + (int)((popcount(qu.y & B1[t][p]) << sh) + popcount(qu.x & B[t][p]));
            }
            v[t] = gsx * float(ag) * sx[t] + gsm * sm[t];
            v[K + t] = usx * float(au) * sx[t] + usm * sm[t];
        }
        ushort off = 16;
        for (int h = V / 2; h >= 1; h /= 2, off >>= 1) {
            const bool up = (tiisg & off) != 0;
            for (int i = 0; i < h; i++) { const float send = up ? v[i] : v[i + h], keep = up ? v[i + h] : v[i]; v[i] = keep + simd_shuffle_xor(send, off); }
        }
        for (; off >= 1; off >>= 1) v[0] += simd_shuffle_xor(v[0], off);
        constexpr int LV = V == 2 ? 1 : V == 4 ? 2 : V == 8 ? 3 : 4;
        if ((tiisg & ((1 << (5 - LV)) - 1)) == 0) part[(r * V + (tiisg >> (5 - LV))) * NSGV + sgitg] = v[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float c = act.clamp_value;
    for (int e = tid; e < RTG * K; e += nthr) {
        const int r = e / K, t = e % K;
        if (t == K - 1 && !full) continue;
        float g = 0.f, u = 0.f;
        for (int q = 0; q < NSGV; q++) { g += part[(r * V + t) * NSGV + q]; u += part[(r * V + K + t) * NSGV + q]; }
        const uint out_row = (uint)(r0 + r);
        ((device float *)(dst_gate + (idx[t] * args.ne0 + iid1[t] * args.ne1 * args.ne0) * sizeof(float)))[out_row] = g;
        ((device float *)(dst_up + (idx[t] * args.ne0 + iid1[t] * args.ne1 * args.ne0) * sizeof(float)))[out_row] = u;
        const uint64_t pair_row = (uint64_t)iid1[t] * (uint64_t)args.nei0 + (uint64_t)idx[t];
        device float * mid_f32 = (device float *)(dst_mid + pair_row * act.mid_row_stride);
        const float route_weight = ((device const float *)(weights + pair_row * act.weight_stride))[0];
        if (c > 1.0e-6f) { g = min(g, c); u = clamp(u, -c, c); }
        const float silu = g / (1.0f + exp(-g));
        mid_f32[out_row] = silu * u * route_weight;
    }
}
kernel void kernel_llms_bs64_k1_p5_f32(constant ds4_metal_args_mul_mv_id & args, constant ds4_metal_dsv4_moe_swiglu_weight_args & act, device const uint64_t * gate_addrs, device const uint64_t * up_addrs, device const char * src1, device char * dst_gate, device char * dst_up, device char * dst_mid, device const char * ids, device const char * weights, device const uint * entries [[buffer(10)]], device const uint * XP [[buffer(12)]], device const float2 * XS [[buffer(13)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { (void)src1; llms_bs64_impl<1, uint, 5, false>(args, act, gate_addrs, up_addrs, dst_gate, dst_up, dst_mid, ids, weights, entries, XP, XS, shmem, tgpig, tiisg, sgitg); }
static inline void llms_two_values(float u0, float u1, uint planes, bool fir, bool zero,
        device uint *o, device float2 *stats, ushort lane) {
    const float qmax = float((1u << (planes - 1u)) - 1u);
    const uint msk = (1u << planes) - 1u;
    const float hi=simd_max(max(max(u0,u1)/qmax, -min(u0,u1)/(qmax+1.f)));
    const float step=hi>0.f ? hi : 1.f;
    const int q=(int)rint(u0/step), t=(int)rint(u1/step);
    const float power=simd_sum(u0*u0+u1*u1);
    const int energy=simd_sum(q*q+t*t);
    const float sc=energy>0 ? sqrt(power/float(energy)) : 1.f;
    const int sum=simd_sum(q+t);
    const uint u=(uint)q & msk, v=(uint)t & msk;
    for (uint b=0; b<8u; b++) {
        const uint lo=b<planes ? (uint)((uint64_t)simd_ballot(((u>>b)&1u)!=0u)) : 0u;
        const uint hi1=fir && b<planes ? (uint)((uint64_t)simd_ballot(((v>>b)&1u)!=0u)) : lo;
        if (lane==0) { o[b]=lo; o[8u+b]=hi1; }
    }
    if (lane==0) *stats=float2(fir ? -sc : sc, zero ? 0.f : sc*float(sum));
}
constant float LLMS_FIR0[6] = { -0.42231510f, 0.21983117f, -0.13412148f, -0.00954437f, 0.22861125f, 0.44736665f };
constant float LLMS_FIR1[6] = { -0.41326538f, -0.19771314f, -0.20949275f, 0.07955629f, 0.25004588f, -0.42453081f };
static inline void llms_pack32(device const float *xr, uint at, uint width, uint planes,
                               bool fir, bool zero, device uint *o, device float2 *stats, ushort lane, bool signed_pair=false) {
    float u0=xr[at], u1=0.f;
    if (fir) {
        u0=0.f;
#pragma clang loop unroll(full)
        for (uint d=0; d<6u; d++) {
            const float x=at+d<width ? xr[at+d] : 0.f;
            u0+=LLMS_FIR0[d]*x; u1+=LLMS_FIR1[d]*x;
        }
    }
    if(signed_pair){
        const float2 z=float2(u0+u1,u0-u1);
        const float peak=simd_max(max(abs(z.x),abs(z.y)));
        const float high=float((1u<<planes)-1u);
        const float step=(peak>0.f?peak:1.f)/high;
        const float2 a=clamp(2.f*floor(z*(.5f/step))+1.f,-high,high);
        const float energy=simd_sum(dot(a,a));
        const float scale=sqrt(simd_sum(dot(z,z))/energy);
        const uint2 code=uint2((a+high)*.5f);
        for(uint j=0;j<planes;j++){
            const uint x=uint(ulong(simd_ballot((code.x&(1u<<j))!=0)));
            const uint y=uint(ulong(simd_ballot((code.y&(1u<<j))!=0)));
            if(!lane){o[j]=x;o[j+8]=x^y;}
        }
        if(!lane)*stats=float2(-scale,0.f);
        return;
    }
    llms_two_values(u0,u1,planes,fir,zero,o,stats,lane);
}
kernel void kernel_llms_bs64_xplanes_par(device const float * src1 [[buffer(0)]], device uint * XP [[buffer(1)]], device float2 * XS [[buffer(2)]],
                                         constant uint4 & p [[buffer(3)]], uint gid [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint sbk = (gid / 32u) % 160u, tok = gid / (32u * 160u);
    if (tok >= p.x) return;
    device const float * xr = src1 + (uint64_t)tok * p.y; const uint at = 32u * sbk + lane;
    device uint * o = XP + ((uint64_t)tok * 160u + sbk) * 16u;
    llms_pack32(xr,at,5120u,p.z,p.w>=2u,p.w==1u,o,XS+(ulong)tok*160u+sbk,lane,p.w==3u);
}
static inline void llms_mid_planes(device const char *src1, device uint *XP, device float2 *XS,
                                   constant uint4 &p, uint2 gid, ushort lane) {
    const uint tok=gid.y/6u, slot=gid.y%6u, group=gid.x/32u;
    device const float *xr=(device const float *)(src1 + (ulong)tok*p.w + (ulong)slot*p.y);
    const ulong block=(ulong)gid.y*72u+group;
    if (p.x>=384u && p.z==262u) {
        float2 u=0.f;
#pragma clang loop unroll(full)
        for (uint j=0;j<6;j++) {
            const float a=gid.x+j<2304u?xr[gid.x+j]:0.f;
            u+=float2(LLMS_FIR0[j],LLMS_FIR1[j])*a;
        }
        const float power=simd_sum(dot(u,u));
        const float step=simd_max(max(max(u.x,u.y)/7.f,-min(u.x,u.y)*.125f));
        const float2 r=u/(step>0.f?step:1.f);
        float best=-1.f, norm=1.f;
        int2 q=int2(0);
#pragma clang loop unroll(full)
        for (int a=0;a<4;a++) {
            const float gain=a==0?1.f:a==1?16.f/15.f:a==2?8.f/7.f:4.f/3.f;
            const float2 h=clamp(rint(r*gain),-8.f,7.f);
            const float side=simd_sum(dot(u,h));
            const float energy=max(1.f,simd_sum(dot(h,h)));
            const float score=side*side;
            if(score*norm>best*energy){q=int2(h);best=score;norm=energy;}
        }
        const float sc=power>0.f?sqrt(power/norm):1.f;
        const int sum=simd_sum(q.x+q.y);
        device uint *dst=XP+16u*block;
#pragma clang loop unroll(full)
        for (uint j=0;j<4;j++) {
            const uint a=uint(ulong(simd_ballot((uint(q.x)&(1u<<j))!=0)));
            const uint b=uint(ulong(simd_ballot((uint(q.y)&(1u<<j))!=0)));
            if(lane==0){
                dst[j]=a; dst[8+j]=b;
                if(j==3){dst[4]=dst[5]=a;dst[12]=dst[13]=b;dst[6]=dst[7]=dst[14]=dst[15]=0;}
            }
        }
        if(lane==0)XS[block]=float2(-sc,sc*float(sum));
        return;
    }
    llms_pack32(xr,gid.x,2304u,p.z&255u,(p.z&256u)!=0,false,XP+16u*block,XS+block,lane);
}
kernel void kernel_llms_g32d_xplanes(device const char * src1 [[buffer(0)]], device uint * XP [[buffer(1)]], device float2 * XS [[buffer(2)]],
                                     constant uint4 & p [[buffer(3)]], device const uint *active [[buffer(4)]], uint2 gid [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    llms_mid_planes(src1,XP,XS,p,uint2(gid.x,active[gid.y]),lane);
}
template <int NPL, bool CANARY>
static inline void llms_g32d_down1_impl(constant ds4_metal_args_mul_mv_id & args, device const uint64_t * addrs, device const uint * XP, device const float2 * XS,
        device float * partial, device const char * ids, threadgroup uint * sxp, threadgroup float2 * sxs, uint3 tg, ushort lane, ushort sg, ushort3 ntg) {
    const uint token = tg.y, slot = tg.z, pair = token * (uint)args.nei0 + slot;
    const uint tid = (uint)sg * 32u + (uint)lane, nthr = (uint)ntg.y * 32u;
    for (uint i = tid; i < 72u * (uint)NPL; i += nthr) { const uint g = i / (uint)NPL, b = i - g * (uint)NPL; sxp[i] = XP[((ulong)pair * 72u + g) * 16u + b]; sxp[72u * (uint)NPL + i] = XP[((ulong)pair * 72u + g) * 16u + 8u + b]; }
    for (uint i = tid; i < 72u; i += nthr) sxs[i] = XS[(ulong)pair * 72u + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int32_t expert = ((device const int32_t *)(ids + (ulong)token * args.nbi1))[slot];
    if (expert < 0 || expert >= args.ne02 || expert >= 384) return;
    const uint64_t addr = addrs[(uint)expert];
    if (addr == 0) return;
    const uint R = (uint)args.ne01;
    const uint row = (tg.x * (uint)ntg.y + (uint)sg) * 32u + (uint)lane;
    if (row >= R) return;
    device const char * base = reinterpret_cast<device const char *>(addr);
    device const uint2 * Q = (device const uint2 *)base + row;
    device const uchar * S = (device const uchar *)(base + (ulong)72u * R * 8u) + row;
    device const half2 * DD = (device const half2 *)(base + (ulong)72u * R * 9u) + row;
    const bool wide44 = args.ne02 == 384; device const half * W44 = (device const half *)(base + (ulong)72u * R * 8u) + row;
    const bool fir = sxs[0].x < 0.f; const uint sh = fir ? 0u : 1u;
    float y = 0.f;
    for (uint b9 = 0; b9 < 9u; b9++) {
        const float2 dd = wide44 ? float2(0.f) : float2(DD[b9 * R]);
        for (uint gg = 0; gg < 8u; gg++) {
            const uint g = b9 * 8u + gg;
            uint2 w = Q[g * R];
            if (CANARY) w = w.yx;
            const uint s = wide44 ? 0u : uint(S[g * R]);
            const float dsc = wide44 ? float(W44[(g / 36u) * R]) : dd.x * float(fir ? s : (s & 15u)), dmn = wide44 || fir ? .5f * dsc : dd.y * float(s >> 4);
            threadgroup const uint * x = sxp + g * (uint)NPL, * x1 = x + 72u * (uint)NPL;
            int A = -(int)((popcount(w.y & x1[NPL - 1]) << sh) + popcount(w.x & x[NPL - 1]));
            for (int p = NPL - 2; p >= 0; p--) A = 2 * A + (int)((popcount(w.y & x1[p]) << sh) + popcount(w.x & x[p]));
            const float2 s2 = sxs[g];
            y += dsc * float(A) * fabs(s2.x) - dmn * s2.y;
        }
    }
    partial[(ulong)pair * R + row] = y;
}
kernel void kernel_llms_g32d_down1_p5_f32(constant ds4_metal_args_mul_mv_id & args [[buffer(0)]], device const uint64_t * addrs [[buffer(1)]], device const uint * XP [[buffer(2)]], device const float2 * XS [[buffer(3)]], device float * partial [[buffer(4)]], device const char * ids [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort3 ntg [[threads_per_threadgroup]]) { threadgroup uint sxp[144 * 5]; threadgroup float2 sxs[72]; llms_g32d_down1_impl<5, false>(args, addrs, XP, XS, partial, ids, sxp, sxs, tg, lane, sg, ntg); }
template <int K, typename ET, int NPL, bool CANARY, bool SINGLE=false, bool JOB=false>
static inline void fir_gate739(constant ds4_metal_args_mul_mv_id & args, constant ds4_metal_dsv4_moe_swiglu_weight_args & act,
        device const uint64_t * gate_addrs, device const uint64_t * up_addrs, device char * dst_gate, device char * dst_up, device char * dst_mid,
        device const char * ids, device const char * weights, device const ET * entries, device const uint * XP, device const float2 * XS, device uint * DXP, device float2 * DXS,
        threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    constexpr int V = 2 * K, NSGV = 5, RTG = 32;
    uint pn[K]; int nrow = K;
    if (JOB) {
        device const uint *g=(device const uint *)entries+16u+10u*tgpig.z;
        nrow=int(g[1]);
        for(int k=0;k<K;k++) pn[k]=g[2+(k<nrow?k:0)];
    } else {
    uint4 e4 = uint4(0xFFFFFFFFu);
    if (K == 8) { device const uint * e8 = (device const uint *)entries + 8u * tgpig.z; for (int k = 0; k < K; ++k) pn[k] = e8[k]; }
    else e4 = llms_cf_en(entries[tgpig.z]);
    if (K == 8) { }
    else if (K == 4) { nrow = e4.w != 0xFFFFFFFFu ? 4 : 3; pn[0] = e4.x; pn[1 % K] = e4.y; pn[2 % K] = e4.z; pn[K - 1] = nrow == 4 ? e4.w : e4.x; }
    else if (K == 2) { nrow = e4.y != 0xFFFFFFFFu ? 2 : 1; pn[0] = e4.x; pn[K - 1] = nrow == 2 ? e4.y : e4.x; }
    else { nrow = 1; pn[0] = e4.x; }
    }
    const bool full = nrow == K;
    int iid1[K], idx[K];
    for (int k = 0; k < K; ++k) { iid1[k] = (int)(pn[k] / (uint)args.nei0); idx[k] = (int)(pn[k] % (uint)args.nei0); }
    const int32_t i02 = ((device const int32_t *)(ids + iid1[0] * args.nbi1))[idx[0]];
    if (i02 < 0 || i02 >= args.ne02 || i02 >= 384) return;
    const uint64_t gate_addr = gate_addrs[(uint)i02], up_addr = up_addrs[(uint)i02];
    if (gate_addr == 0 || up_addr == 0) return;
    threadgroup float * part = (threadgroup float *)shmem;
    threadgroup float * fmid = part + RTG * V * NSGV;
    const ushort tid = sgitg * 32 + tiisg, nthr = 32 * NSGV;
    uint B[K][NPL], B1[K][NPL];float sx[K];
    constexpr int shift=(JOB && NPL==4)?2:0;
    const uint order=(uint(tiisg)*K>>4)&(K-1);
#pragma clang loop unroll(full)
    for (int t=0;t<K;t++){
        const uint row=iid1[uint(t)^order]*160u+tid;
        device const uint *xp=XP+16u*row+shift;
        for(int p=0;p<NPL;p++){B[t][p]=xp[p];B1[t][p]=xp[p+8];}
        sx[t]=-XS[row].x*float(1<<shift);
    }
    const int r0 = tgpig.x * 32;
    device const uchar * gb = reinterpret_cast<device const uchar *>(gate_addr) + (uint64_t)r0 * 1288u;
    device const uchar * ub = reinterpret_cast<device const uchar *>(up_addr) + (uint64_t)r0 * 1288u;
    for (int r = 0; r < RTG; r++) {
        const uint qi = uint(r) * 161u + uint(tid), ci = uint(r) * 644u + 640u + uint(tid) / 40u;
        const uint2 qg = ((device const uint2 *)gb)[qi], qu = ((device const uint2 *)ub)[qi];
        const float gsx = float(((device const half *)gb)[ci]), usx = float(((device const half *)ub)[ci]);
        float v[V];
        for (int t = 0; t < K; t++) {
            const uint gd=qg.x^qg.y,ud=qu.x^qu.y;
            int ag=0,au=0;
#pragma clang loop unroll(full)
            for (int p=0;p<NPL;p++){
                const uint a=B[t][p],d=B1[t][p];
                ag+=int(popcount(a^qg.x^(gd&d)))<<p;
                au+=int(popcount(a^qu.x^(ud&d)))<<p;
            }
            constexpr int bias=16*((1<<NPL)-1);
            v[t]=gsx*(float(bias-ag)*sx[t]);
            v[K+t]=usx*(float(bias-au)*sx[t]);
        }
        { const bool up = (tiisg & (ushort)(16)) != 0;
#pragma clang loop unroll(full)
        for (int i = 0; i < (K); i++) { const float send = up ? v[i] : v[i + (K)], keep = up ? v[i + (K)] : v[i]; v[i] = keep + simd_shuffle_xor(send, (ushort)(16)); } }
        if (K>=2) {
#pragma clang loop unroll(full)
                    for (int i=0;i<K/2;i++) v[i]+=simd_shuffle_xor(v[i+K/2],(ushort)8); }
        if (K>=4) {
#pragma clang loop unroll(full)
                    for (int i=0;i<K/4;i++) v[i]+=simd_shuffle_xor(v[i+K/4],(ushort)4); }
        if (K>=8) {
#pragma clang loop unroll(full)
                    for (int i=0;i<K/8;i++) v[i]+=simd_shuffle_xor(v[i+K/8],(ushort)2); }
        if (K<2) v[0]+=simd_shuffle_xor(v[0],(ushort)8);
        if (K<4) v[0]+=simd_shuffle_xor(v[0],(ushort)4);
        if (K<8) v[0]+=simd_shuffle_xor(v[0],(ushort)2);
        v[0]+=simd_shuffle_xor(v[0],(ushort)1);
        constexpr int LV = V == 2 ? 1 : V == 4 ? 2 : V == 8 ? 3 : 4;
        if ((tiisg & ((1 << (5 - LV)) - 1)) == 0) {
            const int k=tiisg >> (5 - LV);
            part[(k*NSGV+sgitg)*RTG+r]=v[0];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float c = act.clamp_value;
    for(int t=sgitg;t<nrow;t+=NSGV) {
        const ulong pair=pn[t];
        float g=0.f,u=0.f;
        for(int j=0;j<NSGV;j++) {
            g+=part[(t*NSGV+j)*RTG+tiisg];
            u+=part[((K+t)*NSGV+j)*RTG+tiisg];
        }
        const float w=*(device const float*)(weights+pair*act.weight_stride);
        if(c>1.0e-6f){g=min(g,c);u=clamp(u,-c,c);}
        const float inv=1.f/(1.f+exp(-g));
        float x;
        {

#pragma clang fp reassociate(off)

            x=((g*w)*u)*inv;
        }
        device char *dest=JOB ? dst_gate : dst_mid;
        ((device float*)(dest+pair*act.mid_row_stride))[32*tgpig.x+tiisg]=x;
    }
}
kernel void kernel_fir739_k1_p4_f32_prompt6(constant ds4_metal_args_mul_mv_id & args, constant ds4_metal_dsv4_moe_swiglu_weight_args & act, device const uint64_t * gate_addrs, device const uint64_t * up_addrs, device const char * src1, device char * dst_gate, device char * dst_up, device char * dst_mid, device const char * ids, device const char * weights, device const uint * entries [[buffer(10)]], device const uint * XP [[buffer(12)]], device const float2 * XS [[buffer(13)]], device uint * DXP [[buffer(15)]], device float2 * DXS [[buffer(16)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { (void)src1; fir_gate739<1, uint, 4, false, true>(args, act, gate_addrs, up_addrs, dst_gate, dst_up, dst_mid, ids, weights, entries, XP, XS, DXP, DXS, shmem, tgpig, tiisg, sgitg); }
kernel void kernel_fir739_k2_p4_f32_prompt6(constant ds4_metal_args_mul_mv_id & args, constant ds4_metal_dsv4_moe_swiglu_weight_args & act, device const uint64_t * gate_addrs, device const uint64_t * up_addrs, device const char * src1, device char * dst_gate, device char * dst_up, device char * dst_mid, device const char * ids, device const char * weights, device const uint2 * entries [[buffer(10)]], device const uint * XP [[buffer(12)]], device const float2 * XS [[buffer(13)]], device uint * DXP [[buffer(15)]], device float2 * DXS [[buffer(16)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { (void)src1; fir_gate739<2, uint2, 4, false, true>(args, act, gate_addrs, up_addrs, dst_gate, dst_up, dst_mid, ids, weights, entries, XP, XS, DXP, DXS, shmem, tgpig, tiisg, sgitg); }
kernel void kernel_fir739_k4_p4_f32_prompt6(constant ds4_metal_args_mul_mv_id & args, constant ds4_metal_dsv4_moe_swiglu_weight_args & act, device const uint64_t * gate_addrs, device const uint64_t * up_addrs, device const char * src1, device char * dst_gate, device char * dst_up, device char * dst_mid, device const char * ids, device const char * weights, device const uint4 * entries [[buffer(10)]], device const uint * XP [[buffer(12)]], device const float2 * XS [[buffer(13)]], device uint * DXP [[buffer(15)]], device float2 * DXS [[buffer(16)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { (void)src1; fir_gate739<4, uint4, 4, false, true>(args, act, gate_addrs, up_addrs, dst_gate, dst_up, dst_mid, ids, weights, entries, XP, XS, DXP, DXS, shmem, tgpig, tiisg, sgitg); }
kernel void kernel_fir739_post(constant ds4_metal_args_mul_mv_id & args, constant ds4_metal_dsv4_moe_swiglu_weight_args & act,
        device const uint64_t * gate_addrs, device const uint64_t * up_addrs, device const char * src1, device char * dst_gate, device char * dst_up,
        device char * dst_mid, device const char * ids, device const char * weights, device const uint * entries [[buffer(10)]],
        device const uint * XP [[buffer(12)]], device const float2 * XS [[buffer(13)]], device uint * DXP [[buffer(15)]], device float2 * DXS [[buffer(16)]],
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    if (tgpig.z>=entries[9]) return;
    const uint n=entries[16+10*tgpig.z+1];
    const uint key=entries[16+10*tgpig.z+2];
    if(*(device const float*)(weights+key*act.weight_stride)<.3f) {
        if(n==1) fir_gate739<1,uint,4,false,true,true>(args, act, gate_addrs, up_addrs, dst_gate, dst_up, dst_mid, ids, weights, entries, XP, XS, DXP, DXS, shmem, tgpig, tiisg, sgitg);
        else if(n==2) fir_gate739<2,uint,4,false,true,true>(args, act, gate_addrs, up_addrs, dst_gate, dst_up, dst_mid, ids, weights, entries, XP, XS, DXP, DXS, shmem, tgpig, tiisg, sgitg);
        else fir_gate739<4,uint,4,false,true,true>(args, act, gate_addrs, up_addrs, dst_gate, dst_up, dst_mid, ids, weights, entries, XP, XS, DXP, DXS, shmem, tgpig, tiisg, sgitg);
        return;
    }
    if(n==1) fir_gate739<1,uint,6,false,true,true>(args, act, gate_addrs, up_addrs, dst_gate, dst_up, dst_mid, ids, weights, entries, XP, XS, DXP, DXS, shmem, tgpig, tiisg, sgitg);
    else if(n==2) fir_gate739<2,uint,6,false,true,true>(args, act, gate_addrs, up_addrs, dst_gate, dst_up, dst_mid, ids, weights, entries, XP, XS, DXP, DXS, shmem, tgpig, tiisg, sgitg);
    else fir_gate739<4,uint,6,false,true,true>(args, act, gate_addrs, up_addrs, dst_gate, dst_up, dst_mid, ids, weights, entries, XP, XS, DXP, DXS, shmem, tgpig, tiisg, sgitg);
}
kernel void kernel_fir725_two(constant ds4_metal_args_mul_mv_id & args, constant ds4_metal_dsv4_moe_swiglu_weight_args & act,
        device const uint64_t * gate_addrs, device const uint64_t * up_addrs, device const char * src1, device char * dst_gate, device char * dst_up,
        device char * dst_mid, device const char * ids, device const char * weights, device const uint * entries [[buffer(10)]],
        device const uint * XP [[buffer(12)]], device const float2 * XS [[buffer(13)]], device uint * DXP [[buffer(15)]], device float2 * DXS [[buffer(16)]],
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    if (tgpig.z>=entries[9]) return;
    const uint n=entries[16+10*tgpig.z+1];
    if(n>2)return;
    const uint key=entries[16+10*tgpig.z+2];
    if(*(device const float*)(weights+key*act.weight_stride)<.3f) {
        if(n==1) fir_gate739<1,uint,4,false,true,true>(args, act, gate_addrs, up_addrs, dst_gate, dst_up, dst_mid, ids, weights, entries, XP, XS, DXP, DXS, shmem, tgpig, tiisg, sgitg);
        else if(n==2) fir_gate739<2,uint,4,false,true,true>(args, act, gate_addrs, up_addrs, dst_gate, dst_up, dst_mid, ids, weights, entries, XP, XS, DXP, DXS, shmem, tgpig, tiisg, sgitg);
        return;
    }
    if(n==1) fir_gate739<1,uint,6,false,true,true>(args, act, gate_addrs, up_addrs, dst_gate, dst_up, dst_mid, ids, weights, entries, XP, XS, DXP, DXS, shmem, tgpig, tiisg, sgitg);
    else if(n==2) fir_gate739<2,uint,6,false,true,true>(args, act, gate_addrs, up_addrs, dst_gate, dst_up, dst_mid, ids, weights, entries, XP, XS, DXP, DXS, shmem, tgpig, tiisg, sgitg);
}
template<int P, int M, int S, bool F>
static inline void packet682(constant ds4_metal_args_mul_mv_id &a,
        device const ulong *ad, device const int *j, device const uint *xp,
        device const float2 *xs, device float *out, threadgroup uint *x,
        uint row, uint tid, uint nt) {
    constexpr uint W=2*P+2;
    const uint n=uint(j[1]),e=uint(j[0]),R=uint(a.ne01);
    if(e>=uint(a.ne02)||e>=384||!n||n>M||!ad[e])return;
    device const uint2 *q=(device const uint2*)ad[e]+row;
    device const half *s=(device const half*)((device const uint2*)ad[e]+72u*R)+row;
    const float left=float(s[0]), right=float(s[R]);
    float y[M]={};
    for(uint base=0;base<72;base+=S) {
        if(base)threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<n*S;i+=nt) {
            const uint k=i/S,g=base+i-k*S,b=uint(j[2+k])*72+g;
            device const uint4 *p=(device const uint4*)(xp+16u*b);
            threadgroup uint2 *v=(threadgroup uint2*)(x+i*W);
            const uint4 lo=p[0],hi=p[2];
            v[0]=lo.xy;v[1]=lo.zw;
            if(P==6)v[2]=p[1].xy;
            v[P/2]=hi.xy;v[P/2+1]=hi.zw;
            if(P==6)v[5]=p[3].xy;
            v[P]=as_type<uint2>(xs[b]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint b=0;b<S;b+=8){
            uint2 w[8];
#pragma clang loop unroll(full)
            for (uint h=0;h<8;h++)w[h]=q[(base+b+h)*R];
            for(uint k=0;k<n;k++){
                float z=0.f,l=0.f,r=0.f;
#pragma clang loop unroll(full)
                for (uint h=0;h<8;h++){
                    threadgroup const uint *v=x+(k*S+b+h)*W;
                    const uint2 u=w[h];
                    int d=-int(popcount(u.x & v[P-1]))-int(popcount(u.y & v[2*P-1]));
#pragma clang loop unroll(full)
                    for (int p=P-2;p>=0;p--)
                        d=2*d+int(popcount(u.x & v[p]))+int(popcount(u.y & v[P+p]));
                    const float2 c=as_type<float2>(uint2(v[2*P],v[2*P+1]));
                    if(F){
                        float v0=float(d)*fabs(c.x)-.5f*c.y;
                        if(base+b+h<36) l+=v0; else r+=v0;
                    } else {
                        const float gain=base+b+h<36?left:right;
                        z+=gain*float(d)*fabs(c.x)-(.5f*gain)*c.y;
                    }
                }
                y[k]+=F?(left*l+right*r):z;
            }
        }
    }
    for(uint k=0;k<n;k++)out[ulong(j[2+k])*R+row]=y[k];
}
kernel void kernel_fir739_packet(constant ds4_metal_args_mul_mv_id &a [[buffer(0)]], device const ulong *addr [[buffer(1)]], device const int *jobs [[buffer(2)]], device const uint *xp [[buffer(3)]], device const float2 *xs [[buffer(4)]], device float *out [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort3 size [[threads_per_threadgroup]]) { threadgroup uint4 tile[1008]; threadgroup uint *x=(threadgroup uint*)tile; const uint tid=sg*32u+lane,nt=32u*size.y,row=tg.x*nt+tid; device const int *j=jobs+10u*tg.y; if(row>=a.ne01)return; if(false)packet682<6,4,72,0>(a,addr,j,xp,xs,out,x,row,tid,nt); else if(1 && j[1]<=4){ if(a.nei1>=64)packet682<4,4,72,0>(a,addr,j,xp,xs,out,x,row,tid,nt); else packet682<6,4,72,0>(a,addr,j,xp,xs,out,x,row,tid,nt); } else if(a.nei1>=64)packet682<4,8,24,0>(a,addr,j,xp,xs,out,x,row,tid,nt); else packet682<6,8,24,0>(a,addr,j,xp,xs,out,x,row,tid,nt); }
inline float2 signal748(device const float *src,uint i){
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    float2 v(0.f);
#pragma clang loop unroll(full)
    for (uint j=0;j<6;j++){
        if(i+j<2304u){
            float z=src[i+j];
            v+=float2(LLMS_FIR0[j],LLMS_FIR1[j])*z;
        }
    }
    return v;
}
template<int G,bool TWO,typename V,typename H,int TEAM>
inline void down748(device const ulong *ad,device const uint *plan,device const float *src,
        device float *part,threadgroup H *table,uint2 g,uint lane,uint size,uint base){
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    constexpr uint slices=72/G, L=256/TEAM;
    device const uint *job=plan+16+10*g.y;
    const uint e=job[0], j0=job[2+base], j1=TWO?job[3+base]:j0;
    const uint rg=g.x*G;
    if(lane<G*8*TEAM){
        const uint ix=lane/TEAM, prefix=(lane%TEAM)*L;
        const uint i=(rg+ix/8)*32+(ix%4)*8;
        V x[8],sum=V(0);
        static_assert(TEAM==8,"one SIMD octet per signed table");
        const uint k0=i+(lane&7u), band=(ix/4)&1u;
        const float2 a=signal748(src+j0*2304,k0);
        V one=V(a[band]);
        if constexpr(TWO)one=V(a[band],signal748(src+j1*2304,k0)[band]);
#pragma clang loop unroll(full)
        for (uint k=0;k<8;k++){
            x[k]=simd_shuffle(one,ushort((lane&24u)+k));
            sum+=(prefix>>k)&1u?x[k]:-x[k];
            x[k]*=2.f;
        }
        threadgroup H *tab=table+ix*256+prefix;
        tab[0]=H(sum);
        uint c=0;
#pragma clang loop unroll(full)
        for (uint k=1;k<L;k++){
            const uint j=ctz(k);
            c^=1u<<j;
            sum+=((c>>j)&1)?x[j]:-x[j];
            tab[c]=H(sum);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uint2 *w=(device const uint2*)ad[e]+rg*5120;
    for(uint r=lane;r<5120u;r+=size){
        V sum=V(0.f);
#pragma clang loop unroll(full)
        for (uint i=0;i<G;i++){
            const uint2 h=w[i*5120+r];
#pragma clang loop unroll(full)
            for (uint q=0;q<2;q++){
                const uchar4 b=as_type<uchar4>(h[q]);
#pragma clang loop unroll(full)
                for (uint k=0;k<4;k++)sum+=V(table[(i*8+q*4+k)*256+b[k]]);
            }
        }
        if constexpr(TWO){
            part[(j0*slices+g.x)*5120+r]=sum.x;
            part[(j1*slices+g.x)*5120+r]=sum.y;
        }else part[(j0*slices+g.x)*5120+r]=sum;
    }
}
kernel void kernel_build749(device const char *raw [[buffer(0)]],device uint *xp [[buffer(1)]],
        device float2 *xs [[buffer(2)]],constant uint4 &p [[buffer(3)]],
        device const uint *plan [[buffer(4)]],device const ulong *ad [[buffer(17)]],
        device float *part [[buffer(18)]],threadgroup half *tile [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    if(tg.y>=plan[9])return;
    device const uint *j=plan+16+10*tg.y;
    uint n=j[1];

    for(uint base=0; base<n; base+=2) {
        if (base) threadgroup_barrier(mem_flags::mem_threadgroup);
        if(n-base==1) down748<4,false,float,half,8>(ad,plan,(device const float*)raw,part,tile,tg,tid,512,base);
        else down748<4,true,float2,half2,8>(ad,plan,(device const float*)raw,part,(threadgroup half2*)tile,tg,tid,512,base);
    }
}
template<int K>
inline void finish749(constant ds4_metal_args_mul_mv_id &a,device const ulong *ad,
        device const int *j,device const uint *xp,device const float2 *xs,
        device float *out,device const float *partial,threadgroup uint *x,
        uint row,uint tid) {
    if(!j[1])return;
    for(int k=0;k<j[1];k++){
    const uint pair=j[2+k];
    device const half *sc=(device const half*)((device const uint2*)ad[j[0]]+72u*5120u)+row;
    device const float *p=partial+pair*18*5120+row;
    float l=0.f,r=0.f;
#pragma clang loop unroll(full)
    for (uint i=0;i<18/2;i++){
        l+=p[i*5120u];r+=p[(i+18/2)*5120u];
    }
    out[pair*5120u+row]=.5f*(l*float(sc[0])+r*float(sc[5120]));
    }
}
kernel void kernel_reduce749_two(constant ds4_metal_args_mul_mv_id &a [[buffer(0)]], device const ulong *ad [[buffer(1)]],device const int *jobs [[buffer(2)]], device const uint *xp [[buffer(3)]],device const float2 *xs [[buffer(4)]], device float *out [[buffer(5)]],device const float *partial [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { threadgroup uint4 tile[252*2]; finish749<2>(a,ad,jobs+10*tg.y,xp,xs,out,partial,(threadgroup uint*)tile,256u*tg.x+tid,tid); }
kernel void kernel_reduce749_four(constant ds4_metal_args_mul_mv_id &a [[buffer(0)]], device const ulong *ad [[buffer(1)]],device const int *jobs [[buffer(2)]], device const uint *xp [[buffer(3)]],device const float2 *xs [[buffer(4)]], device float *out [[buffer(5)]],device const float *partial [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) { threadgroup uint4 tile[252*4]; finish749<4>(a,ad,jobs+10*tg.y,xp,xs,out,partial,(threadgroup uint*)tile,256u*tg.x+tid,tid); }
struct ds4_metal_args_dsv4_hc_split_sinkhorn {
    int32_t n_hc;
    int32_t sinkhorn_iters;
    int64_t n_rows;
    int64_t mix_hc;
    uint64_t nb01;
    uint64_t nb1;
    float eps;
};
struct ds4_metal_args_dsv4_hc_weighted_sum {
    int64_t n_embd;
    int64_t n_hc;
    int64_t n_tokens;
    uint64_t nb_x0;
    uint64_t nb_x1;
    uint64_t nb_x2;
    uint64_t nb_w0;
    uint64_t nb_w1;
    uint64_t nb0;
    uint64_t nb1;
};
struct ds4_metal_args_dsv4_hc_expand {
    int64_t n_embd;
    int64_t n_hc;
    int64_t n_tokens;
    uint64_t nb_block0;
    uint64_t nb_block1;
    uint64_t nb_add0;
    uint64_t nb_add1;
    uint64_t nb_res0;
    uint64_t nb_res1;
    uint64_t nb_res2;
    uint64_t nb_post0;
    uint64_t nb_post1;
    uint64_t nb_comb0;
    uint64_t nb_comb1;
    uint64_t nb_comb2;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    int32_t has_add;
};
static inline float ds4_hc_sigmoid(float z) { return 0.5f * tanh(0.5f * z) + 0.5f; }
static inline float4 ds4_hc_sigmoid(float4 z) { return 0.5f * tanh(0.5f * z) + 0.5f; }
static inline float ds4_hc_twice_sigmoid(float z) { return 1.0f + tanh(0.5f * z); }
static inline float4 ds4_hc_twice_sigmoid(float4 z) { return 1.0f + tanh(0.5f * z); }
kernel void kernel_dsv4_hc_split_sinkhorn(
        constant ds4_metal_args_dsv4_hc_split_sinkhorn & args,
        device const float * mixes,
        device const float * scale,
        device const float * base,
        device float * dst,
        uint tid [[thread_position_in_grid]]) {
    if ((int64_t) tid >= args.n_rows) {
        return;
    }
    constexpr int HC_MAX = 16;
    const int HC = args.n_hc;
    if (HC <= 0 || HC > HC_MAX) {
        return;
    }
    device const float * mix = mixes + ((int64_t) tid)*args.mix_hc;
    device float * out = dst + ((int64_t) tid)*args.mix_hc;
    const float epsv = args.eps;
    const float pre_scale = scale[0];
    const float post_scale = scale[1];
    const float comb_scale = scale[2];
    if (HC == 4) {
        const float4 pre_z =
            *((device const float4 *) mix) * pre_scale +
            *((device const float4 *) base);
        *((device float4 *) out) = ds4_hc_sigmoid(pre_z) + epsv;
        const float4 post_z =
            *((device const float4 *) (mix + 4)) * post_scale +
            *((device const float4 *) (base + 4));
        *((device float4 *) (out + 4)) = ds4_hc_twice_sigmoid(post_z);
        float4 r0 =
            *((device const float4 *) (mix + 8)) * comb_scale +
            *((device const float4 *) (base + 8));
        float4 r1 =
            *((device const float4 *) (mix + 12)) * comb_scale +
            *((device const float4 *) (base + 12));
        float4 r2 =
            *((device const float4 *) (mix + 16)) * comb_scale +
            *((device const float4 *) (base + 16));
        float4 r3 =
            *((device const float4 *) (mix + 20)) * comb_scale +
            *((device const float4 *) (base + 20));
        const float m0 = max(max(r0.x, r0.y), max(r0.z, r0.w));
        const float m1 = max(max(r1.x, r1.y), max(r1.z, r1.w));
        const float m2 = max(max(r2.x, r2.y), max(r2.z, r2.w));
        const float m3 = max(max(r3.x, r3.y), max(r3.z, r3.w));
        r0 = exp(r0 - m0);
        r1 = exp(r1 - m1);
        r2 = exp(r2 - m2);
        r3 = exp(r3 - m3);
        r0 = r0 * (1.0f / (r0.x + r0.y + r0.z + r0.w)) + epsv;
        r1 = r1 * (1.0f / (r1.x + r1.y + r1.z + r1.w)) + epsv;
        r2 = r2 * (1.0f / (r2.x + r2.y + r2.z + r2.w)) + epsv;
        r3 = r3 * (1.0f / (r3.x + r3.y + r3.z + r3.w)) + epsv;
        float4 col_inv = 1.0f / (r0 + r1 + r2 + r3 + epsv);
        r0 *= col_inv;
        r1 *= col_inv;
        r2 *= col_inv;
        r3 *= col_inv;
        for (int iter = 1; iter < args.sinkhorn_iters; ++iter) {
            r0 *= 1.0f / (r0.x + r0.y + r0.z + r0.w + epsv);
            r1 *= 1.0f / (r1.x + r1.y + r1.z + r1.w + epsv);
            r2 *= 1.0f / (r2.x + r2.y + r2.z + r2.w + epsv);
            r3 *= 1.0f / (r3.x + r3.y + r3.z + r3.w + epsv);
            col_inv = 1.0f / (r0 + r1 + r2 + r3 + epsv);
            r0 *= col_inv;
            r1 *= col_inv;
            r2 *= col_inv;
            r3 *= col_inv;
        }
        *((device float4 *) (out + 8)) = r0;
        *((device float4 *) (out + 12)) = r1;
        *((device float4 *) (out + 16)) = r2;
        *((device float4 *) (out + 20)) = r3;
        return;
    }
    for (int i = 0; i < HC; ++i) {
        const float z = mix[i] * pre_scale + base[i];
        out[i] = ds4_hc_sigmoid(z) + epsv;
    }
    for (int i = 0; i < HC; ++i) {
        const int off = HC + i;
        const float z = mix[off] * post_scale + base[off];
        out[off] = ds4_hc_twice_sigmoid(z);
    }
    float c[HC_MAX*HC_MAX];
    for (int dst_hc = 0; dst_hc < HC; ++dst_hc) {
        float row_max = -INFINITY;
        for (int src_hc = 0; src_hc < HC; ++src_hc) {
            const int idx = src_hc + dst_hc*HC;
            const int off = 2*HC + idx;
            const float v = mix[off] * comb_scale + base[off];
            c[idx] = v;
            row_max = max(row_max, v);
        }
        float row_sum = 0.0f;
        for (int src_hc = 0; src_hc < HC; ++src_hc) {
            const int idx = src_hc + dst_hc*HC;
            const float v = exp(c[idx] - row_max);
            c[idx] = v;
            row_sum += v;
        }
        const float inv_sum = 1.0f / row_sum;
        for (int src_hc = 0; src_hc < HC; ++src_hc) {
            const int idx = src_hc + dst_hc*HC;
            c[idx] = c[idx] * inv_sum + epsv;
        }
    }
    for (int src_hc = 0; src_hc < HC; ++src_hc) {
        float sum = 0.0f;
        for (int dst_hc = 0; dst_hc < HC; ++dst_hc) {
            sum += c[src_hc + dst_hc*HC];
        }
        const float inv_denom = 1.0f / (sum + epsv);
        for (int dst_hc = 0; dst_hc < HC; ++dst_hc) {
            c[src_hc + dst_hc*HC] *= inv_denom;
        }
    }
    for (int iter = 1; iter < args.sinkhorn_iters; ++iter) {
        for (int dst_hc = 0; dst_hc < HC; ++dst_hc) {
            float sum = 0.0f;
            for (int src_hc = 0; src_hc < HC; ++src_hc) {
                sum += c[src_hc + dst_hc*HC];
            }
            const float inv_denom = 1.0f / (sum + epsv);
            for (int src_hc = 0; src_hc < HC; ++src_hc) {
                c[src_hc + dst_hc*HC] *= inv_denom;
            }
        }
        for (int src_hc = 0; src_hc < HC; ++src_hc) {
            float sum = 0.0f;
            for (int dst_hc = 0; dst_hc < HC; ++dst_hc) {
                sum += c[src_hc + dst_hc*HC];
            }
            const float inv_denom = 1.0f / (sum + epsv);
            for (int dst_hc = 0; dst_hc < HC; ++dst_hc) {
                c[src_hc + dst_hc*HC] *= inv_denom;
            }
        }
    }
    for (int i = 0; i < HC*HC; ++i) {
        out[2*HC + i] = c[i];
    }
}
static inline float4 llms_bf16r4(float4 v) {
    uint4 bits = as_type<uint4>(v);
    const bool4 finite = (bits & 0x7f800000u) != 0x7f800000u;
    bits += select(uint4(0), uint4(0x7fffu) + ((bits >> 16u) & 1u), finite);
    return as_type<float4>(bits & 0xffff0000u);
}
kernel void kernel_llms_hc_weighted_sum_v4b(
        constant ds4_metal_args_dsv4_hc_weighted_sum & args,
        device const char * x,
        device const char * weights,
        device char * dst,
        uint gid [[thread_position_in_grid]]) {
    const uint ne4 = (uint)args.n_embd / 4u;
    const uint t = gid / ne4, d4 = gid - t * ne4;
    if (t >= (uint)args.n_tokens) return;
    const int nh = args.n_hc < 0 ? (int)(-args.n_hc) - 1 : (int)args.n_hc;
    device const char * xt = x + (ulong)t * args.nb_x2;
    device const char * wt = weights + (ulong)t * args.nb_w1;
    float4 acc = float4(0.0f);
    for (int h = 0; h < nh; ++h) {
        const float4 xv = ((device const float4 *)(xt + (ulong)h * args.nb_x1))[d4];
        const float wv = *((device const float *)(wt + (ulong)h * args.nb_w0));
        acc += xv * wv;
    }
    ((device float4 *)(dst + (ulong)t * args.nb1))[d4] = llms_bf16r4(acc);
}
kernel void kernel_llms_hc_expand4_v4b(
        constant ds4_metal_args_dsv4_hc_expand & args,
        device const char * block_out,
        device const char * residual,
        device const char * post,
        device const char * comb,
        device const char * block_add,
        device char * dst,
        uint gid [[thread_position_in_grid]]) {
    const uint ne4 = (uint)args.n_embd / 4u;
    const uint t = gid / ne4, d4 = gid - t * ne4;
    if (t >= (uint)args.n_tokens) return;
    float4 block_v = ((device const float4 *)(block_out + (ulong)t * args.nb_block1))[d4];
    if (args.has_add) block_v += ((device const float4 *)(block_add + (ulong)t * args.nb_add1))[d4];
    device const char * rt = residual + (ulong)t * args.nb_res2;
    const float4 r0 = ((device const float4 *)(rt + 0 * args.nb_res1))[d4];
    const float4 r1 = ((device const float4 *)(rt + 1 * args.nb_res1))[d4];
    const float4 r2 = ((device const float4 *)(rt + 2 * args.nb_res1))[d4];
    const float4 r3 = ((device const float4 *)(rt + 3 * args.nb_res1))[d4];
    device const char * pt = post + (ulong)t * args.nb_post1;
    device const char * ct = comb + (ulong)t * args.nb_comb2;
    device char * dt = dst + (ulong)t * args.nb2;
    for (int dst_hc = 0; dst_hc < 4; ++dst_hc) {
        float4 acc = block_v * *((device const float *)(pt + (ulong)dst_hc * args.nb_post0));
        device const char * cr = ct + (ulong)dst_hc * args.nb_comb0;
        acc += *((device const float *)(cr + 0 * args.nb_comb1)) * r0;
        acc += *((device const float *)(cr + 1 * args.nb_comb1)) * r1;
        acc += *((device const float *)(cr + 2 * args.nb_comb1)) * r2;
        acc += *((device const float *)(cr + 3 * args.nb_comb1)) * r3;
        ((device float4 *)(dt + (ulong)dst_hc * args.nb1))[d4] = llms_bf16r4(acc);
    }
}
struct llms_hcf_args { int32_t n_embd; int32_t n_hc; int32_t iters; float rms_eps; float hc_eps; int32_t canary; };
kernel void kernel_llms_hc_pre_fused_rows(
        constant llms_hcf_args & args [[buffer(0)]],
        device const float * x_r [[buffer(1)]],
        device const half * fn [[buffer(2)]],
        device const float * scale [[buffer(3)]],
        device const float * base [[buffer(4)]],
        device const float * pre_r [[buffer(5)]],
        device const float * nw [[buffer(6)]],
        device float * split_r [[buffer(7)]],
        device float * xo_r [[buffer(8)]],
        device float * no_r [[buffer(9)]],
        device atomic_uint * scr [[buffer(10)]],
        device float * mixo_r [[buffer(11)]],
        constant uint & pre_stride [[buffer(12)]],
        threadgroup float * shm [[threadgroup(0)]],
        uint tg_r [[threadgroup_position_in_grid]],
        ushort tid [[thread_position_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    const uint row = tg_r / 25u, tg = tg_r % 25u;
    device const float * x = x_r + (ulong)row * (ulong)(args.n_hc * args.n_embd);
    device const float * pre = pre_r + (ulong)row * (ulong)pre_stride;
    device float * split = split_r + (ulong)row * 24ul;
    device float * xo = xo_r + (ulong)row * (ulong)args.n_embd;
    device float * no = no_r + (ulong)row * (ulong)args.n_embd;
    device float * mixo = mixo_r + (ulong)row * 24ul;
    const int n = args.n_hc * args.n_embd, n4 = n / 4, ne4 = args.n_embd / 4;
    device const float4 * x4 = (device const float4 *) x;
    threadgroup float * red = shm + args.n_embd;
    threadgroup float * red2 = red + 32;
    threadgroup uint * flag = (threadgroup uint *) (red2 + 32);
    if (tg < 24u) {
        if (sgitg == 0) red[tiisg] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int v = 0; v < 1024 / (int)ntg; ++v) {
            float sumf = 0.0f;
            for (int i = tid + (int)ntg * v; i < n4; i += 1024) sumf += dot(x4[i], x4[i]);
            sumf = simd_sum(sumf);
            if (tiisg == 0) red[sgitg + (int)(ntg / 32) * v] = sumf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sumf;
        sumf = red[tiisg];
        sumf = simd_sum(sumf);
        const float mean = sumf/n;
        const float sc = 1.0f/sqrt(mean + args.rms_eps);
        if (sgitg == 0) red2[tiisg] = 0.0f;
        float sr = 0.0f;
        if (sgitg < 8) {
            const short ix = tiisg/2, il = tiisg%2;
            const int nb = n/32;
            device const half4 * w4 = (device const half4 *) (fn + (ulong)tg * (ulong)n);
            for (int ib = sgitg*16 + ix; ib < nb; ib += 8*16) {
                const int b4 = (ib*32 + il*16)/4;
                float4 yl4[4];
                for (short i = 0; i < 4; ++i) yl4[i] = as_type<float4>(as_type<uint4>(x4[b4 + i]*sc));
                float sumq = 0.f;
#pragma clang loop unroll(full)
                for (short i = 0; i < 4; ++i) sumq += dot(float4(w4[b4 + i]), float4(yl4[i]));
                sr += sumq;
            }
            sr = simd_sum(sr);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg < 8 && tiisg == 0) red2[sgitg] = sr;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            const float tot = simd_sum(red2[tiisg]);
            if (tiisg == 0) { if (args.canary >= 2) { mixo[tg] = tot; } else atomic_store_explicit(&scr[tg], as_type<uint>(tot), memory_order_relaxed); }
        }
        if (args.canary >= 2) return;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); const uint old = atomic_fetch_add_explicit(&scr[24], 1u, memory_order_relaxed); flag[0] = old == 23u ? 1u : 0u; if (old == 23u) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (flag[0] == 0u || tid != 0) return;
        atomic_store_explicit(&scr[24], 0u, memory_order_relaxed);
        float m[24];
        for (int j = 0; j < 24; ++j) { m[j] = as_type<float>(atomic_load_explicit(&scr[j], memory_order_relaxed)); mixo[j] = m[j]; }
        device const float * mix = mixo;
        const float epsv = args.hc_eps, pre_scale = scale[0], post_scale = scale[1], comb_scale = scale[2];
        const float4 pre_z = *((device const float4 *) mix) * pre_scale + *((device const float4 *) base);
        *((device float4 *) split) = ds4_hc_sigmoid(pre_z) + epsv;
        const float4 post_z = *((device const float4 *) (mix + 4)) * post_scale + *((device const float4 *) (base + 4));
        *((device float4 *) (split + 4)) = ds4_hc_twice_sigmoid(post_z);
        float4 r0 = *((device const float4 *) (mix + 8)) * comb_scale + *((device const float4 *) (base + 8));
        float4 r1 = *((device const float4 *) (mix + 12)) * comb_scale + *((device const float4 *) (base + 12));
        float4 r2 = *((device const float4 *) (mix + 16)) * comb_scale + *((device const float4 *) (base + 16));
        float4 r3 = *((device const float4 *) (mix + 20)) * comb_scale + *((device const float4 *) (base + 20));
        const float m0 = max(max(r0.x, r0.y), max(r0.z, r0.w));
        const float m1 = max(max(r1.x, r1.y), max(r1.z, r1.w));
        const float m2 = max(max(r2.x, r2.y), max(r2.z, r2.w));
        const float m3 = max(max(r3.x, r3.y), max(r3.z, r3.w));
        r0 = exp(r0 - m0); r1 = exp(r1 - m1); r2 = exp(r2 - m2); r3 = exp(r3 - m3);
        r0 = r0 * (1.0f / (r0.x + r0.y + r0.z + r0.w)) + epsv;
        r1 = r1 * (1.0f / (r1.x + r1.y + r1.z + r1.w)) + epsv;
        r2 = r2 * (1.0f / (r2.x + r2.y + r2.z + r2.w)) + epsv;
        r3 = r3 * (1.0f / (r3.x + r3.y + r3.z + r3.w)) + epsv;
        float4 col_inv = 1.0f / (r0 + r1 + r2 + r3 + epsv);
        r0 *= col_inv; r1 *= col_inv; r2 *= col_inv; r3 *= col_inv;
        for (int iter = 1; iter < args.iters; ++iter) {
            r0 *= 1.0f / (r0.x + r0.y + r0.z + r0.w + epsv);
            r1 *= 1.0f / (r1.x + r1.y + r1.z + r1.w + epsv);
            r2 *= 1.0f / (r2.x + r2.y + r2.z + r2.w + epsv);
            r3 *= 1.0f / (r3.x + r3.y + r3.z + r3.w + epsv);
            col_inv = 1.0f / (r0 + r1 + r2 + r3 + epsv);
            r0 *= col_inv; r1 *= col_inv; r2 *= col_inv; r3 *= col_inv;
        }
        *((device float4 *) (split + 8)) = r0;
        *((device float4 *) (split + 12)) = r1;
        *((device float4 *) (split + 16)) = r2;
        *((device float4 *) (split + 20)) = r3;
        return;
    }
    threadgroup float4 * row4 = (threadgroup float4 *) shm;
    for (int d4 = tid; d4 < ne4; d4 += ntg) {
        float4 acc = float4(0.0f);
        for (int h = 0; h < args.n_hc; ++h) {
            const float4 xv = x4[h * ne4 + d4];
            const float wv = pre[h];
            acc += xv * wv;
        }
        const float4 r = (args.canary & 1) ? acc : llms_bf16r4(acc);
        ((device float4 *) xo)[d4] = r; row4[d4] = r;
    }
    if (sgitg == 0) red[tiisg] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int v = 0; v < 1024 / (int)ntg; ++v) {
        float s1 = 0.0f;
        for (int i = tid + (int)ntg * v; i < ne4; i += 1024) s1 += dot(row4[i], row4[i]);
        s1 = simd_sum(s1);
        if (tiisg == 0) red[sgitg + (int)(ntg / 32) * v] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s;
    s = red[tiisg];
    s = simd_sum(s);
    const float mean = s/args.n_embd;
    const float sc = 1.0f/sqrt(mean + args.rms_eps);
    device const float4 * w4n = (device const float4 *) nw;
    for (int i = tid; i < ne4; i += ntg) ((device float4 *) no)[i] = llms_bf16r4((row4[i]*sc)*w4n[i]);
}
kernel void kernel_ds4_ring_mix(constant uint4 &p [[buffer(0)]],
        device const float4 *x [[buffer(1)]],device const float *weight [[buffer(2)]],
        device float4 *y [[buffer(3)]],uint2 gid [[thread_position_in_grid]]) {
    const uint t=gid.y/3u, layer=gid.y%3u;
    const uint row=layer*p.y+(p.x+t)%p.y;
    float4 v=float4(0.f);
    for(uint k=0;k<4;k++)v+=x[(row*4u+k)*p.z+gid.x]*weight[k];
    y[gid.y*p.z+gid.x]=llms_bf16r4(v);
}
struct ds4_metal_args_unary {
    int32_t ne00;
    int32_t ne01;
    int32_t ne02;
    int32_t ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne0;
    int32_t ne1;
    int32_t ne2;
    int32_t ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float slope;
    float scale;
    float bias;
    float val;
    float min;
    float max;
};
constant float GELU_COEF_A = 0.044715f;
constant float GELU_QUICK_COEF = -1.702f;
constant float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
constant float SQRT_2_INV = 0.70710678118654752440084436210484f;
constant float p_erf = 0.3275911f;
constant float a1_erf = 0.254829592f;
constant float a2_erf = -0.284496736f;
constant float a3_erf = 1.421413741f;
constant float a4_erf = -1.453152027f;
constant float a5_erf = 1.061405429f;
template<typename T>
inline T erf_approx(T x) {
    T sign_x = sign(x);
    x = fabs(x);
    T t = 1.0f / (1.0f + p_erf * x);
    T y = 1.0f - (((((a5_erf * t + a4_erf) * t) + a3_erf) * t + a2_erf) * t + a1_erf) * t * exp(-x * x);
    return sign_x * y;
}
template<typename T> T elu_approx(T x);
constant short FC_unary_op [[function_constant(1200 + 0)]];
constant bool FC_unary_cnt[[function_constant(1200 + 1)]];
template <typename T0, typename T, typename TC>
kernel void kernel_unary_impl(
        constant ds4_metal_args_unary & args,
        device const char * src0,
        device char * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    device const T0 * src0_ptr;
    device T * dst_ptr;
    int i0;
    if (FC_unary_cnt) {
        i0 = tgpig.x;
        src0_ptr = (device const T0 *) (src0);
        dst_ptr = (device T *) (dst);
    } else {
        const int i03 = tgpig.z;
        const int i02 = tgpig.y;
        const int k0 = tgpig.x/args.ne01;
        const int i01 = tgpig.x - k0*args.ne01;
        i0 = k0*ntg.x + tpitg.x;
        src0_ptr = (device const T0 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
        dst_ptr = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1 );
    }
    {
        if (!FC_unary_cnt) {
            if (i0 >= args.ne0) {
                return;
            }
        }
        const TC x = (TC) src0_ptr[i0];
        if (FC_unary_op == 10) {
            dst_ptr[i0] = (T) (args.scale * x + args.bias);
        }
        if (FC_unary_op == 11) {
            dst_ptr[i0] = (T) args.val;
        }
        if (FC_unary_op == 12) {
            dst_ptr[i0] = (T) clamp(x, args.min, args.max);
        }
        if (FC_unary_op == 13) {
            dst_ptr[i0] = (T) (x * x);
        }
        if (FC_unary_op == 14) {
            dst_ptr[i0] = (T) sqrt(x);
        }
        if (FC_unary_op == 15) {
            dst_ptr[i0] = (T) sin(x);
        }
        if (FC_unary_op == 16) {
            dst_ptr[i0] = (T) cos(x);
        }
        if (FC_unary_op == 17) {
            dst_ptr[i0] = (T) log(x);
        }
        if (FC_unary_op == 18) {
            dst_ptr[i0] = (T) (TC(x > 0)*x + TC(x <= 0)*(x * args.slope));
        }
        if (FC_unary_op == 100) {
            dst_ptr[i0] = (T) precise::tanh(x);
        }
        if (FC_unary_op == 101) {
            dst_ptr[i0] = (T) fmax(0, x);
        }
        if (FC_unary_op == 102) {
            dst_ptr[i0] = (T) (1 / (1 + exp(-x)));
        }
        if (FC_unary_op == 103) {
            dst_ptr[i0] = (T) (0.5*x*(1 + precise::tanh(SQRT_2_OVER_PI*x*(1 + GELU_COEF_A*x*x))));
        }
        if (FC_unary_op == 104) {
            dst_ptr[i0] = (T) (0.5*x*(1 + erf_approx(SQRT_2_INV*x)));
        }
        if (FC_unary_op == 105) {
            dst_ptr[i0] = (T) (x * (1/(1 + exp(GELU_QUICK_COEF*x))));
        }
        if (FC_unary_op == 106) {
            dst_ptr[i0] = (T) (x / (1 + exp(-x)));
        }
        if (FC_unary_op == 107) {
            dst_ptr[i0] = (T) elu_approx(x);
        }
        if (FC_unary_op == 108) {
            dst_ptr[i0] = (T) -x;
        }
        if (FC_unary_op == 109) {
            dst_ptr[i0] = (T) fabs(x);
        }
        if (FC_unary_op == 110) {
            dst_ptr[i0] = T(x > 0) - T(x < 0);
        }
        if (FC_unary_op == 111) {
            dst_ptr[i0] = T(x > 0);
        }
        if (FC_unary_op == 112) {
            dst_ptr[i0] = (T) (x * fmax(0, fmin(1, x/6 + 0.5)));
        }
        if (FC_unary_op == 113) {
            dst_ptr[i0] = (T) fmax(0, fmin(1, x/6 + 0.5));
        }
        if (FC_unary_op == 114) {
            dst_ptr[i0] = (T) exp(x);
        }
        if (FC_unary_op == 115) {
            const TC ex = exp(x);
            const TC em = min(ex, (TC)0.03125f);
            const TC poly = em*(1.0f - em*(0.5f - em*(1.0f/3.0f - 0.25f*em)));
            dst_ptr[i0] = (T) select(select(log(1 + ex), poly, ex < (TC)0.03125f), x, x > 20);
        }
        if (FC_unary_op == 116) {
            dst_ptr[i0] = (T) (exp(x) - 1);
        }
        if (FC_unary_op == 117) {
            dst_ptr[i0] = (T) floor(x);
        }
        if (FC_unary_op == 118) {
            dst_ptr[i0] = (T) ceil(x);
        }
        if (FC_unary_op == 119) {
            dst_ptr[i0] = (T) round(x);
        }
        if (FC_unary_op == 120) {
            dst_ptr[i0] = (T) trunc(x);
        }
        if (FC_unary_op == 121) {
            const TC xi = x;
            const TC gate = TC(xi > TC(0.0f));
            const TC clamped = fmin(xi, TC(args.val));
            const TC y_pos = TC(args.scale) * xi * xi + TC(args.bias) * xi;
            const TC y_neg = (exp(clamped) - TC(1.0f) - xi) * TC(args.slope) + TC(args.bias) * xi;
            dst_ptr[i0] = (T) (gate * y_pos + (TC(1.0f) - gate) * y_neg);
        }
    }
}
typedef decltype(kernel_unary_impl<float, float, float>) kernel_unary_t;
static inline float llms_binary_round(float x, uint shift, float minimum_normal,
                                        float units_per_one, float unit, float ceiling) {
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    const float ax = min(abs(x), ceiling);
    if (ax < minimum_normal) return sign * (rint(ax * units_per_one) * unit);
    uint b = as_type<uint>(ax);
    b += ((1u << (shift - 1u)) - 1u) + ((b >> shift) & 1u);
    return sign * as_type<float>(b & ~((1u << shift) - 1u));
}
static inline float dsv4_e4m3fn_dequant(float x) {
    return llms_binary_round(x, 20u, 0.015625f, 512.0f, 0.001953125f, 448.0f);
}
static inline float dsv4_e2m1fn_dequant(float x) {
    return llms_binary_round(x, 22u, 1.0f, 2.0f, 0.5f, 6.0f);
}
struct ds4_metal_args_dsv41_quantize {
    uint width;
    uint rows;
    uint mode;
};
static inline float dsv41_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + ((bits >> 16u) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}
static inline float dsv41_pow2_ceil(float x) {
    const uint bits = as_type<uint>(x);
    return as_type<float>((bits & 0x7f800000u) +
                         ((bits & 0x7fffffu) ? 0x800000u : 0u));
}
struct ds4_metal_args_dsv41_rope {
    uint width, heads, rows, start, inverse, stride;
    float frequencies[32];
};
kernel void kernel_dsv41_rope(
        constant ds4_metal_args_dsv41_rope &args,
        device float *x,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const float theta = float(args.start + group.y * args.stride) * args.frequencies[lane];
    const float c = precise::cos(theta);
    const float s = args.inverse ? -precise::sin(theta) : precise::sin(theta);
    const ulong i = ((ulong)group.y * args.heads + group.x) * args.width +
                    args.width - 64u + 2u * lane;
    const float re = x[i], im = x[i + 1u];
    x[i] = dsv41_bf16(re * c - im * s);
    x[i + 1u] = dsv41_bf16(re * s + im * c);
}
kernel void kernel_dsv41_quantize(
        constant ds4_metal_args_dsv41_quantize &args,
        device float *x,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint block = args.mode == 3u ? 16u : 32u;
    const uint column = group.x * block + lane;
    const bool valid = lane < block && column < args.width;
    const ulong index = (ulong)group.y * args.width + column;
    const float value = valid ? dsv41_bf16(x[index]) : 0.0f;
    const float amax = simd_max(abs(value));
    float result = value;
    if (args.mode == 1u) {
        const float scale = dsv41_pow2_ceil(max(amax, 1.0e-4f) * (1.0f / 448.0f));
        result = copysign(dsv4_e4m3fn_dequant(abs(value) / scale), value) * scale;
    } else if (args.mode == 2u || args.mode == 3u) {
        const float scale = args.mode == 3u
            ? dsv4_e4m3fn_dequant(max(amax, 0.01171875f) / 6.0f)
            : dsv41_pow2_ceil(max(amax, 7.052966104933725e-38f) * (1.0f / 6.0f));
        result = copysign(dsv4_e2m1fn_dequant(abs(value) / scale), value) * scale;
    }
    if (valid) x[index] = dsv41_bf16(result);
}
template<int D>
static inline float4 m1_x8_unpack(char4 v,int shift){
    if(D==0){
        ushort4 b=(ushort4(v)<<7u)&ushort4(0xbfff);
        return float4(as_type<half4>(b))*as_type<float>(uint(135+shift)<<23);
    }
    uint4 u=uint4(as_type<uchar4>(v)),a=u&127u;
    uint4 reg=(a+uint((120+shift)*8))<<20u;
    float4 small=float4(a)*as_type<float>(uint(118+shift)<<23);
    return as_type<float4>(select(as_type<uint4>(small),reg,a>=8u)|((u&128u)<<24u));
}
template<int C,int R,int D>
static inline void m1_x8_body(device const char4 *w,device const float4 *x,
        device float *out,uint rows,device const char *scale,
        uint2 tile,ushort lane,ushort sg){
    const uint first=(tile.x/16u)*C;
    const uint row=((tile.y*16u+tile.x%16u)*4u+sg)*R;
    float acc[R][C];

#pragma clang loop unroll(full)

    for(short r=0;r<R;r++)for(short t=0;t<C;t++)acc[r][t]=0.f;
    for(uint j=lane*2u;j<1536u;j+=64u){
        float4 a[C],b[C];

#pragma clang loop unroll(full)

        for(short t=0;t<C;t++){
            uint p=min(first+t,rows-1u)*1536u+j;
            a[t]=float4(half4(x[p]));
            b[t]=float4(half4(x[p+1]));
        }
        const int e=int(scale[(row>>5)*192u+(j>>3)]);

#pragma clang loop unroll(full)

        for(short r=0;r<R;r++){
            const uint i=(row+r)*1536u+j;
            const float4 u=m1_x8_unpack<D>(w[i],e),v=m1_x8_unpack<D>(w[i+1],e);

#pragma clang loop unroll(full)

            for(short t=0;t<C;t++){
                acc[r][t]=fma(v.w,b[t].w,fma(v.z,b[t].z,fma(v.y,b[t].y,fma(v.x,b[t].x,
                        fma(u.w,a[t].w,fma(u.z,a[t].z,fma(u.y,a[t].y,fma(u.x,a[t].x,acc[r][t]))))))));
            }
        }
    }
    for(short r=0;r<R;r++)for(short t=0;t<C;t++){
        const float y=simd_sum(acc[r][t]);
        if(lane==0 && first+t<rows)out[(first+t)*25600u+row+r]=y;
    }
}
kernel void m1_x8_c2r4(device const char4 *w, device const float4 *x, device float *out, constant uint &rows, device const char *scale,uint2 tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) { m1_x8_body<2,4,0>(w,x,out,rows,scale,tile,lane,sg);}
kernel void m1_x8_c4r4(device const char4 *w, device const float4 *x, device float *out, constant uint &rows, device const char *scale,uint2 tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) { m1_x8_body<4,4,0>(w,x,out,rows,scale,tile,lane,sg);}
kernel void m1_x8_f4r4(device const char4 *w, device const float4 *x, device float *out, constant uint &rows, device const char *scale,uint2 tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) { m1_x8_body<4,4,1>(w,x,out,rows,scale,tile,lane,sg);}
kernel void m1_x8_f5r4(device const char4 *w, device const float4 *x, device float *out, constant uint &rows, device const char *scale,uint2 tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) { m1_x8_body<5,4,1>(w,x,out,rows,scale,tile,lane,sg);}
kernel void m1_x8_f6r4(device const char4 *w, device const float4 *x, device float *out, constant uint &rows, device const char *scale,uint2 tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) { m1_x8_body<6,4,1>(w,x,out,rows,scale,tile,lane,sg);}
kernel void m1_x8_g64(device const uint4 *w [[buffer(0)]], device const half *xt [[buffer(1)]], device float *out [[buffer(2)]], constant uint &C [[buffer(3)]], device const char *scale [[buffer(4)]],
        threadgroup float *sh [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint r0=tg*64u;
    threadgroup half *Ws=(threadgroup half *)sh, *Xs=Ws+64*40;
    simdgroup_float8x8 acc[4][4];
    for (short i=0;i<4;i++) for (short j=0;j<4;j++) acc[i][j]=simdgroup_float8x8(0.f);
    const uint wr=tid>>1, wl=tid&1;
    device const uint4 *wq=w+(r0+wr)*384u+wl; device const char *sc=scale+((r0+wr)>>5)*192u;
    const short rq=sg>>1, tq=sg&1; const uint xr=tid>>2, xc=(tid&3)*16u;
    uint4 q=wq[0]; int e=int(sc[0]);
    for (uint b=0;b<192u;b++) {
        { threadgroup half4 *o=(threadgroup half4 *)(Ws+wr*40u+wl*16u);
          for (short k=0;k<4;k++) o[k]=half4(m1_x8_unpack<1>(as_type<char4>(q[k]),e)); }
        { device const half4 *s=(device const half4 *)(xt+(b*32u+xr)*64u+xc); threadgroup half4 *d=(threadgroup half4 *)(Xs+xr*64u+xc); for (short k=0;k<4;k++) d[k]=s[k]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b+1u<192u) { q=wq[(b+1u)*2u]; e=int(sc[b+1u]); }
        for (short kk=0;kk<4;kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (short i=0;i<4;i++) simdgroup_load(Am[i],Ws+(rq*32+i*8)*40+kk*8,40);
            for (short j=0;j<4;j++) simdgroup_load(Bm[j],Xs+(kk*8)*64+tq*32+j*8,64);
            for (short i=0;i<4;i++) for (short j=0;j<4;j++) simdgroup_multiply_accumulate(acc[i][j],Am[i],Bm[j],acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (short p=0;p<2;p++) {
        if (tq==p) for (short i=0;i<4;i++) for (short j=0;j<4;j++) simdgroup_store(acc[i][j],sh+(j*8)*64+rq*32+i*8,64,ulong2(0,0),true);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=tid;i<32u*64u;i+=128u) { const uint c=p*32u+(i>>6), r=i&63u; if (c<C) out[c*25600u+r0+r]=sh[(i>>6)*64u+r]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
struct ds4_metal_args_dsv41_pool {
    uint width;
    uint pairs;
    uint tail;
};
kernel void kernel_dsv41_pool2(
        constant ds4_metal_args_dsv41_pool &args,
        device float *out,
        device const float *kv,
        device const float *scores,
        device const float *previous_kv,
        device const float *previous_scores,
        uint2 index [[thread_position_in_grid]]) {
    if (index.x >= args.width || index.y >= args.pairs) return;
    const long a = (long)index.y * 2 - args.tail;
    const ulong b = (ulong)(a + 1) * args.width + index.x;
    const float ka = a < 0 ? previous_kv[index.x] : kv[(ulong)a * args.width + index.x];
    const float sa = a < 0 ? previous_scores[index.x] : scores[(ulong)a * args.width + index.x];
    const float sb = scores[b], peak = max(sa, sb);
    const float ea = exp(sa - peak), eb = exp(sb - peak);
    out[(ulong)index.y * args.width + index.x] = dsv41_bf16((ka * ea + kv[b] * eb) / (ea + eb));
}
struct ds4_metal_args_llms_rope_table {
    uint start;
    float frequencies[32];
};
kernel void kernel_llms_rope_table(
        constant ds4_metal_args_llms_rope_table &args,
        device float *tab,
        uint lane [[thread_index_in_simdgroup]]) {
    const float theta = float(args.start) * args.frequencies[lane];
    tab[2u * lane] = precise::cos(theta);
    tab[2u * lane + 1u] = precise::sin(theta);
}
struct ds4_metal_args_llms_rope_tab {
    uint width;
    uint heads;
    uint inverse;
};
kernel void kernel_llms_dsv41_rope_tab(
        constant ds4_metal_args_llms_rope_tab &args,
        device float *x,
        device const float *tab,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const float c = tab[2u * lane];
    const float s = args.inverse ? -tab[2u * lane + 1u] : tab[2u * lane + 1u];
    const ulong i = ((ulong)group.y * args.heads + group.x) * args.width +
                    args.width - 64u + 2u * lane;
    const float re = x[i], im = x[i + 1u];
    x[i] = dsv41_bf16(re * c - im * s);
    x[i + 1u] = dsv41_bf16(re * s + im * c);
}
struct llms_engpar_args { uint width; uint rows; float eps; uint masked; uint canary; };
kernel void kernel_llms_engram_add_par(
        constant llms_engpar_args &args,
        device float *residual,
        device const float *kv,
        device const float *q_weight,
        device const float *k_weight,
        device const uchar *mask,
        threadgroup float *tg [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    if (args.masked && !mask[group.x]) return;
    const uint lane = tid & 31u, sg = tid >> 5;
    const ulong offset = ((ulong)group.x * 4u + group.y) * args.width;
    const ulong key_offset = ((ulong)group.x * 5u + group.y) * args.width;
    const ulong value_offset = ((ulong)group.x * 5u + 4u) * args.width;
    threadgroup float *th = tg, *tk = tg + 1024, *tq = tg + 2048, *tw = tg + 3072, *tgate = tg + 4096;
    float h2 = 0.0f, k2 = 0.0f, dot = 0.0f;
    const uint nk = args.width / 32u;
    for (uint k0 = 0u; k0 < nk; k0 += 32u) {
        {
            const uint kk = k0 + sg;
            if (kk < nk) {
                const uint i = lane + 32u * kk;
                const uint wi = group.y * args.width + i;
                th[tid] = residual[offset + i];
                tk[tid] = dsv41_bf16(kv[key_offset + i]);
                tq[tid] = q_weight[wi];
                tw[tid] = k_weight[wi];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint kmax = min(32u, nk - k0);
            for (uint j = 0u; j < kmax; j++) {
                const float h = th[j * 32u + lane];
                const float k = tk[j * 32u + lane];
                h2 += h * h;
                k2 += k * k;
                dot += h * (tq[j * 32u + lane] * tw[j * 32u + lane]) * k;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 0u) {
        h2 = simd_sum(h2);
        k2 = simd_sum(k2);
        dot = simd_sum(dot) * rsqrt(h2 / args.width + args.eps) *
              rsqrt(k2 / args.width + args.eps) * rsqrt(float(args.width));
        float gate = 1.0f / (1.0f + exp(-copysign(sqrt(max(abs(dot), 1.0e-6f)), dot)));
        if (args.canary) gate *= 1.0009765625f;
        if (lane == 0u) tgate[0] = gate;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = tgate[0];
    for (uint i = tid; i < args.width; i += 1024u)
        residual[offset + i] = dsv41_bf16(residual[offset + i] +
            gate * dsv41_bf16(kv[value_offset + i]));
}
struct ds4_metal_args_dsv4_indexed_attention {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t n_raw;
    uint32_t raw_cap;
    uint32_t raw_start;
    uint32_t n_comp;
    uint32_t top_k;
    uint32_t pos0;
    uint32_t window;
    uint32_t ratio;
    uint32_t comp_kv_f16;
    uint32_t n_splits;
    uint64_t q_token_stride;
    uint64_t q_head_stride;
    uint64_t raw_row_stride;
    uint64_t comp_row_stride;
    uint64_t topk_token_stride;
    uint64_t dst_token_stride;
    uint64_t dst_head_stride;
    float scale;
    uint32_t ring_prev;
};
struct ds4_metal_args_glm_indexer_score_one {
    uint32_t n_rows;
    uint32_t n_head;
    uint32_t head_dim;
    uint32_t cache_f16;
    float scale;
};
struct ds4_metal_args_glm_attention_indexed_decode_split {
    uint32_t n_selected;
    uint32_t cache_cap;
    uint32_t cache_f16;
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t qk_rope;
    uint32_t value_dim;
    uint32_t n_ctx_orig;
    uint32_t value_row_bytes;
    uint32_t block_rows;
    uint32_t n_blocks;
    float scale;
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    uint32_t value_type;
};
struct ds4_metal_args_glm_attention_indexed_batch {
    uint32_t n_tokens;
    uint32_t n_selected;
    uint32_t cache_cap;
    uint32_t cache_f16;
    uint32_t n_head;
    uint32_t kv_lora_dim;
    uint32_t qk_nope;
    uint32_t qk_rope;
    uint32_t value_dim;
    uint32_t n_ctx_orig;
    uint32_t value_row_bytes;
    uint32_t value_type;
    uint32_t pos0;
    float scale;
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    uint32_t head_base;
};
static float glm_rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}
static void glm_rope_yarn(
        float theta_extrap,
        float freq_scale,
        float corr_dims[2],
        int i0,
        float ext_factor,
        float mscale,
        thread float *cos_theta,
        thread float *sin_theta) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = glm_rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * log(1.0f / freq_scale);
    }
    *cos_theta = cos(theta) * mscale;
    *sin_theta = sin(theta) * mscale;
}
static float glm_rope_yarn_corr_factor(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * log(n_ctx_orig / (n_rot * 2 * 3.14159265358979323846f)) / (2 * log(base));
}
static void glm_rope_yarn_corr_dims(
        int n_dims,
        int n_ctx_orig,
        float freq_base,
        float beta_fast,
        float beta_slow,
        float dims[2]) {
    dims[0] = max(0.0f,
                  floor(glm_rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_fast, freq_base)));
    dims[1] = min(n_dims - 1.0f,
                  ceil(glm_rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_slow, freq_base)));
}
static inline float glm_cache_load_f32_or_f16(
        device const char *base,
        uint64_t index,
        uint cache_f16) {
    if (cache_f16 != 0u) {
        return (float)((device const half *)base)[index];
    }
    return ((device const float *)base)[index];
}
static inline float glm_cache_load_f16_only(
        device const char *base,
        uint64_t index) {
    return (float)((device const half *)base)[index];
}
static inline float2 glm_cache_load_rotated_rope_pair(
        device const char *base,
        uint64_t rope_base,
        uint r,
        uint row,
        uint qk_rope,
        uint cache_f16,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float corr0,
        float corr1) {
    const float theta_base = (float)row;
    const float inv_ndims = -1.0f / (float)qk_rope;
    const float theta = theta_base * pow(freq_base, inv_ndims * (float)r);
    float corr_dims[2] = {corr0, corr1};
    float cos_theta;
    float sin_theta;
    glm_rope_yarn(theta,
                  freq_scale,
                  corr_dims,
                  (int)r,
                  ext_factor,
                  attn_factor,
                  &cos_theta,
                  &sin_theta);
    const float x0 = glm_cache_load_f32_or_f16(base, rope_base + r, cache_f16);
    const float x1 = glm_cache_load_f32_or_f16(base, rope_base + r + 1u, cache_f16);
    return float2(x0 * cos_theta - x1 * sin_theta,
                  x0 * sin_theta + x1 * cos_theta);
}
static inline float2 glm_cache_load_rotated_rope_pair_f16_only(
        device const char *base,
        uint64_t rope_base,
        uint r,
        uint row,
        uint qk_rope,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float corr0,
        float corr1) {
    const float theta_base = (float)row;
    const float inv_ndims = -1.0f / (float)qk_rope;
    const float theta = theta_base * pow(freq_base, inv_ndims * (float)r);
    float corr_dims[2] = {corr0, corr1};
    float cos_theta;
    float sin_theta;
    glm_rope_yarn(theta,
                  freq_scale,
                  corr_dims,
                  (int)r,
                  ext_factor,
                  attn_factor,
                  &cos_theta,
                  &sin_theta);
    const float x0 = glm_cache_load_f16_only(base, rope_base + r);
    const float x1 = glm_cache_load_f16_only(base, rope_base + r + 1u);
    return float2(x0 * cos_theta - x1 * sin_theta,
                  x0 * sin_theta + x1 * cos_theta);
}
kernel void kernel_glm_indexer_score_one_direct(
        constant ds4_metal_args_glm_indexer_score_one & args,
        device const char *q,
        device const float *weights,
        device const char *indexer_key_cache,
        device float *scores,
        threadgroup float *shared [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= args.n_rows || args.n_head != 32u || args.head_dim != 128u) {
        return;
    }
    threadgroup float *ktg = shared;
    threadgroup float *psum = ktg + 128u;
    if (tid < 128u) {
        ktg[tid] = glm_cache_load_f32_or_f16(indexer_key_cache,
                                             (uint64_t)row * 128u + tid,
                                             args.cache_f16);
    }
    float acc = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint head0 = 0; head0 < 32u; head0 += 4u) {
        const uint head = head0 + (uint)sg;
        device const float4 *q4 = (device const float4 *)(q +
            (uint64_t)head * 128u * sizeof(float));
        threadgroup const float4 *k4 = (threadgroup const float4 *)ktg;
        float s = dot(q4[lane], k4[lane]);
        s = simd_sum(s);
        if (lane == 0) {
            psum[sg] = max(s * args.scale, 0.0f) * weights[head];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            acc += psum[0];
            acc += psum[1];
            acc += psum[2];
            acc += psum[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        scores[row] = acc;
    }
}
template <bool assume_valid_rows, bool assume_valid_heads>
kernel void kernel_glm_attention_indexed_decode_split_group8_partial_impl(
        constant ds4_metal_args_glm_attention_indexed_decode_split & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device const uint32_t *selected,
        device char *partial_lora,
        device char *partial_ms,
        threadgroup half4 *scratch [[threadgroup(0)]],
        ushort tid_u [[thread_index_in_threadgroup]],
        ushort lane_u [[thread_index_in_simdgroup]],
        ushort sg_u [[simdgroup_index_in_threadgroup]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    constexpr uint group_heads = 8u;
    constexpr uint stage_rows = 16u;
    const uint tid = (uint)tid_u;
    const uint lane = (uint)lane_u;
    const uint head_in_group = (uint)sg_u;
    const uint head = tgpig.x * group_heads + head_in_group;
    const uint block = tgpig.y;
    if (args.n_selected == 0u ||
        args.cache_f16 == 0u ||
        args.kv_lora_dim != 512u ||
        args.qk_rope != 64u ||
        args.block_rows == 0u ||
        block >= args.n_blocks) {
        return;
    }
    const bool valid_head = assume_valid_heads || head < args.n_head;
    const uint safe_head = valid_head ? head : 0u;
    const uint kv_vecs = args.kv_lora_dim >> 2;
    const uint rope_vecs = args.qk_rope >> 2;
    const uint qk_dim = args.qk_nope + args.qk_rope;
    const uint block_start = block * args.block_rows;
    const uint block_end = min(args.n_selected, block_start + args.block_rows);
    threadgroup half4 *kv_shared = scratch;
    threadgroup float4 *rope_shared =
        (threadgroup float4 *)(kv_shared + stage_rows * kv_vecs);
    device const float *qh =
        (device const float *)(q + (uint64_t)safe_head * qk_dim * sizeof(float));
    device const float4 *low4 =
        (device const float4 *)(qk_low +
            (uint64_t)safe_head * args.kv_lora_dim * sizeof(float));
    float4 low0 = 0.0f;
    float4 low1 = 0.0f;
    float4 low2 = 0.0f;
    float4 low3 = 0.0f;
    float4 qrope = 0.0f;
    if (valid_head) {
        low0 = low4[lane + 0u];
        low1 = low4[lane + 32u];
        low2 = low4[lane + 64u];
        low3 = low4[lane + 96u];
        if (lane < rope_vecs) {
            qrope = *((device const float4 *)(qh + args.qk_nope + lane * 4u));
        }
    }
    float corr_dims[2] = {0.0f, 0.0f};
    if (args.ext_factor != 0.0f) {
        glm_rope_yarn_corr_dims((int)args.qk_rope,
                                (int)args.n_ctx_orig,
                                args.freq_base,
                                args.beta_fast,
                                args.beta_slow,
                                corr_dims);
    }
    float M = -FLT_MAX / 2.0f;
    float S = 0.0f;
    float4 o0 = 0.0f;
    float4 o1 = 0.0f;
    float4 o2 = 0.0f;
    float4 o3 = 0.0f;
    for (uint base = block_start; base < block_end; base += stage_rows) {
        const uint rows = min(stage_rows, block_end - base);
        for (uint off = tid; off < rows * kv_vecs; off += 256u) {
            const uint rr = off / kv_vecs;
            const uint vv = off - rr * kv_vecs;
            const uint row = selected[base + rr];
            const bool valid_row = assume_valid_rows || row < args.cache_cap;
            if (valid_row) {
                device const half4 *src =
                    (device const half4 *)((device const half *)kv_lora_cache +
                        (uint64_t)row * args.kv_lora_dim);
                kv_shared[off] = src[vv];
            } else {
                kv_shared[off] = half4(half(0.0f));
            }
        }
        for (uint off = tid; off < rows * rope_vecs; off += 256u) {
            const uint rr = off / rope_vecs;
            const uint vv = off - rr * rope_vecs;
            const uint r = vv * 4u;
            const uint row = selected[base + rr];
            const bool valid_row = assume_valid_rows || row < args.cache_cap;
            if (valid_row) {
                const uint64_t rope_base = (uint64_t)row * args.qk_rope;
                const float2 y0 =
                    glm_cache_load_rotated_rope_pair_f16_only(k_rope_cache,
                                                              rope_base,
                                                              r,
                                                              row,
                                                              args.qk_rope,
                                                              args.freq_base,
                                                              args.freq_scale,
                                                              args.ext_factor,
                                                              args.attn_factor,
                                                              corr_dims[0],
                                                              corr_dims[1]);
                const float2 y1 =
                    glm_cache_load_rotated_rope_pair_f16_only(k_rope_cache,
                                                              rope_base,
                                                              r + 2u,
                                                              row,
                                                              args.qk_rope,
                                                              args.freq_base,
                                                              args.freq_scale,
                                                              args.ext_factor,
                                                              args.attn_factor,
                                                              corr_dims[0],
                                                              corr_dims[1]);
                rope_shared[off] = float4(y0.x, y0.y, y1.x, y1.y);
            } else {
                rope_shared[off] = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rr = 0u; rr < rows; rr++) {
            const uint row = selected[base + rr];
            const bool valid_row = assume_valid_rows || row < args.cache_cap;
            threadgroup const half4 *kv_row = kv_shared + rr * kv_vecs;
            threadgroup const float4 *rope_row = rope_shared + rr * rope_vecs;
            float partial = 0.0f;
            if (valid_head && valid_row) {
                partial += dot(low0, (float4)kv_row[lane + 0u]);
                partial += dot(low1, (float4)kv_row[lane + 32u]);
                partial += dot(low2, (float4)kv_row[lane + 64u]);
                partial += dot(low3, (float4)kv_row[lane + 96u]);
                if (lane < rope_vecs) {
                    partial += dot(qrope, rope_row[lane]);
                }
            }
            const float sum = simd_sum(partial);
            const float score =
                (valid_head && valid_row) ? sum * args.scale : -FLT_MAX / 2.0f;
            if (valid_head && valid_row) {
                const float new_m = max(M, score);
                const float old_scale = exp(M - new_m);
                const float row_scale = exp(score - new_m);
                o0 = o0 * old_scale + (float4)kv_row[lane + 0u] * row_scale;
                o1 = o1 * old_scale + (float4)kv_row[lane + 32u] * row_scale;
                o2 = o2 * old_scale + (float4)kv_row[lane + 64u] * row_scale;
                o3 = o3 * old_scale + (float4)kv_row[lane + 96u] * row_scale;
                S = S * old_scale + row_scale;
                M = new_m;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_head) {
        device float4 *out4 =
            (device float4 *)(partial_lora +
                ((uint64_t)block * args.n_head + head) *
                    args.kv_lora_dim * sizeof(float));
        out4[lane + 0u] = o0;
        out4[lane + 32u] = o1;
        out4[lane + 64u] = o2;
        out4[lane + 96u] = o3;
        if (lane == 0u) {
            device float *ms =
                (device float *)(partial_ms +
                    ((uint64_t)block * args.n_head + head) * 2u * sizeof(float));
            ms[0] = M;
            ms[1] = S;
        }
    }
}
typedef decltype(kernel_glm_attention_indexed_decode_split_group8_partial_impl<false, false>)
        glm_attention_indexed_decode_split_group8_partial_t;
template <bool assume_valid_rows, bool assume_valid_heads>
kernel void kernel_glm_attention_indexed_batch_lora_group8_vec_impl(
        constant ds4_metal_args_glm_attention_indexed_batch & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device const uint32_t *selected,
        device char *lora_out,
        threadgroup half4 *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid_u [[thread_index_in_threadgroup]],
        ushort lane_u [[thread_index_in_simdgroup]],
        ushort sg_u [[simdgroup_index_in_threadgroup]]) {
    constexpr uint group_heads = 8u;
    constexpr uint stage_rows = 16u;
    const uint token = tgpig.y;
    const uint tid = (uint)tid_u;
    const uint lane = (uint)lane_u;
    const uint head_in_group = (uint)sg_u;
    const uint head = tgpig.x * group_heads + head_in_group + args.head_base;
    if (token >= args.n_tokens ||
        args.n_selected == 0u ||
        args.cache_f16 == 0u ||
        args.kv_lora_dim != 512u ||
        (args.qk_rope != 0u && args.qk_rope != 64u)) {
        return;
    }
    const bool valid_head = assume_valid_heads || head < args.n_head;
    const uint safe_head = valid_head ? head : 0u;
    const uint kv_vecs = args.kv_lora_dim >> 2;
    const uint rope_vecs = args.qk_rope >> 2;
    const uint qk_dim = args.qk_nope + args.qk_rope;
    const uint64_t q_token_stride = (uint64_t)args.n_head * qk_dim * sizeof(float);
    const uint64_t low_token_stride =
        (uint64_t)args.n_head * args.kv_lora_dim * sizeof(float);
    threadgroup half4 *kv_shared = scratch;
    threadgroup float4 *rope_shared =
        (threadgroup float4 *)(kv_shared + stage_rows * kv_vecs);
    device const float *qh =
        (device const float *)(q +
            (uint64_t)token * q_token_stride +
            (uint64_t)safe_head * qk_dim * sizeof(float));
    device const float4 *low4 =
        (device const float4 *)(qk_low +
            (uint64_t)token * low_token_stride +
            (uint64_t)safe_head * args.kv_lora_dim * sizeof(float));
    device const uint32_t *token_selected =
        selected + (uint64_t)token * args.n_selected;
    float4 low0 = 0.0f;
    float4 low1 = 0.0f;
    float4 low2 = 0.0f;
    float4 low3 = 0.0f;
    float4 qrope = 0.0f;
    if (valid_head) {
        low0 = low4[lane + 0u];
        low1 = low4[lane + 32u];
        low2 = low4[lane + 64u];
        low3 = low4[lane + 96u];
        if (lane < rope_vecs) {
            qrope = *((device const float4 *)(qh + args.qk_nope + lane * 4u));
        }
    }
    float corr_dims[2] = {0.0f, 0.0f};
    if (args.qk_rope != 0u && args.ext_factor != 0.0f) {
        glm_rope_yarn_corr_dims((int)args.qk_rope,
                                (int)args.n_ctx_orig,
                                args.freq_base,
                                args.beta_fast,
                                args.beta_slow,
                                corr_dims);
    }
    float M = -FLT_MAX / 2.0f;
    float S = 0.0f;
    float4 o0 = 0.0f;
    float4 o1 = 0.0f;
    float4 o2 = 0.0f;
    float4 o3 = 0.0f;
    for (uint base = 0u; base < args.n_selected; base += stage_rows) {
        const uint rows = min(stage_rows, args.n_selected - base);
        for (uint off = tid; off < rows * kv_vecs; off += 256u) {
            const uint rr = off / kv_vecs;
            const uint vv = off - rr * kv_vecs;
            const uint row = token_selected[base + rr];
            const bool valid_row = assume_valid_rows || row < args.cache_cap;
            if (valid_row) {
                device const half4 *src =
                    (device const half4 *)((device const half *)kv_lora_cache +
                        (uint64_t)row * args.kv_lora_dim);
                kv_shared[off] = src[vv];
            } else {
                kv_shared[off] = half4(half(0.0f));
            }
        }
        for (uint off = tid; off < rows * rope_vecs; off += 256u) {
            const uint rr = off / rope_vecs;
            const uint vv = off - rr * rope_vecs;
            const uint r = vv * 4u;
            const uint row = token_selected[base + rr];
            const bool valid_row = assume_valid_rows || row < args.cache_cap;
            if (valid_row) {
                const uint64_t rope_base = (uint64_t)row * args.qk_rope;
                const float2 y0 =
                    glm_cache_load_rotated_rope_pair_f16_only(k_rope_cache,
                                                              rope_base,
                                                              r,
                                                              row,
                                                              args.qk_rope,
                                                              args.freq_base,
                                                              args.freq_scale,
                                                              args.ext_factor,
                                                              args.attn_factor,
                                                              corr_dims[0],
                                                              corr_dims[1]);
                const float2 y1 =
                    glm_cache_load_rotated_rope_pair_f16_only(k_rope_cache,
                                                              rope_base,
                                                              r + 2u,
                                                              row,
                                                              args.qk_rope,
                                                              args.freq_base,
                                                              args.freq_scale,
                                                              args.ext_factor,
                                                              args.attn_factor,
                                                              corr_dims[0],
                                                              corr_dims[1]);
                rope_shared[off] = float4(y0.x, y0.y, y1.x, y1.y);
            } else {
                rope_shared[off] = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rr = 0u; rr < rows; rr++) {
            const uint row = token_selected[base + rr];
            const bool valid_row = assume_valid_rows || row < args.cache_cap;
            threadgroup const half4 *kv_row = kv_shared + rr * kv_vecs;
            threadgroup const float4 *rope_row = rope_shared + rr * rope_vecs;
            float partial = 0.0f;
            if (valid_head && valid_row) {
                partial += dot(low0, (float4)kv_row[lane + 0u]);
                partial += dot(low1, (float4)kv_row[lane + 32u]);
                partial += dot(low2, (float4)kv_row[lane + 64u]);
                partial += dot(low3, (float4)kv_row[lane + 96u]);
                if (lane < rope_vecs) {
                    partial += dot(qrope, rope_row[lane]);
                }
            }
            const float sum = simd_sum(partial);
            const float score =
                (valid_head && valid_row) ? sum * args.scale : -FLT_MAX / 2.0f;
            if (valid_head && valid_row) {
                const float new_m = max(M, score);
                const float old_scale = exp(M - new_m);
                const float row_scale = exp(score - new_m);
                o0 = o0 * old_scale + (float4)kv_row[lane + 0u] * row_scale;
                o1 = o1 * old_scale + (float4)kv_row[lane + 32u] * row_scale;
                o2 = o2 * old_scale + (float4)kv_row[lane + 64u] * row_scale;
                o3 = o3 * old_scale + (float4)kv_row[lane + 96u] * row_scale;
                S = S * old_scale + row_scale;
                M = new_m;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_head) {
        const float inv_s = S > 0.0f ? 1.0f / S : 0.0f;
        device float4 *out4 =
            (device float4 *)(lora_out +
                ((uint64_t)token * args.n_head + head) *
                    args.kv_lora_dim * sizeof(float));
        out4[lane + 0u] = o0 * inv_s;
        out4[lane + 32u] = o1 * inv_s;
        out4[lane + 64u] = o2 * inv_s;
        out4[lane + 96u] = o3 * inv_s;
    }
}
typedef decltype(kernel_glm_attention_indexed_batch_lora_group8_vec_impl<false, false>)
        glm_attention_indexed_batch_lora_group8_vec_t;
template <bool assume_valid_heads>
kernel void kernel_glm_attention_indexed_batch_lora_group8_vec_causal_impl(
        constant ds4_metal_args_glm_attention_indexed_batch & args,
        device const char *q,
        device const char *qk_low,
        device const char *kv_lora_cache,
        device const char *k_rope_cache,
        device char *lora_out,
        threadgroup half4 *scratch [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid_u [[thread_index_in_threadgroup]],
        ushort lane_u [[thread_index_in_simdgroup]],
        ushort sg_u [[simdgroup_index_in_threadgroup]]) {
    constexpr uint group_heads = 8u;
    constexpr uint stage_rows = 16u;
    const uint token = tgpig.y;
    const uint tid = (uint)tid_u;
    const uint lane = (uint)lane_u;
    const uint head_in_group = (uint)sg_u;
    const uint head = tgpig.x * group_heads + head_in_group + args.head_base;
    if (token >= args.n_tokens ||
        args.n_selected == 0u ||
        args.kv_lora_dim != 512u ||
        (args.qk_rope != 0u && args.qk_rope != 64u)) {
        return;
    }
    const uint visible = min(args.n_selected, args.pos0 + token + 1u);
    if (visible == 0u) return;
    const bool valid_head = assume_valid_heads || head < args.n_head;
    const uint safe_head = valid_head ? head : 0u;
    const uint kv_vecs = args.kv_lora_dim >> 2;
    const uint rope_vecs = args.qk_rope >> 2;
    const uint qk_dim = args.qk_nope + args.qk_rope;
    const uint64_t q_token_stride = (uint64_t)args.n_head * qk_dim * sizeof(float);
    const uint64_t low_token_stride =
        (uint64_t)args.n_head * args.kv_lora_dim * sizeof(float);
    threadgroup half4 *kv_shared = scratch;
    threadgroup float4 *rope_shared =
        (threadgroup float4 *)(kv_shared + stage_rows * kv_vecs);
    device const float *qh =
        (device const float *)(q +
            (uint64_t)token * q_token_stride +
            (uint64_t)safe_head * qk_dim * sizeof(float));
    device const float4 *low4 =
        (device const float4 *)(qk_low +
            (uint64_t)token * low_token_stride +
            (uint64_t)safe_head * args.kv_lora_dim * sizeof(float));
    float4 low0 = 0.0f;
    float4 low1 = 0.0f;
    float4 low2 = 0.0f;
    float4 low3 = 0.0f;
    float4 qrope = 0.0f;
    if (valid_head) {
        low0 = low4[lane + 0u];
        low1 = low4[lane + 32u];
        low2 = low4[lane + 64u];
        low3 = low4[lane + 96u];
        if (lane < rope_vecs) {
            qrope = *((device const float4 *)(qh + args.qk_nope + lane * 4u));
        }
    }
    float corr_dims[2] = {0.0f, 0.0f};
    if (args.qk_rope != 0u && args.ext_factor != 0.0f) {
        glm_rope_yarn_corr_dims((int)args.qk_rope,
                                (int)args.n_ctx_orig,
                                args.freq_base,
                                args.beta_fast,
                                args.beta_slow,
                                corr_dims);
    }
    float M = -FLT_MAX / 2.0f;
    float S = 0.0f;
    float4 o0 = 0.0f;
    float4 o1 = 0.0f;
    float4 o2 = 0.0f;
    float4 o3 = 0.0f;
    for (uint base = 0u; base < visible; base += stage_rows) {
        const uint rows = min(stage_rows, visible - base);
        for (uint off = tid; off < rows * kv_vecs; off += 256u) {
            const uint rr = off / kv_vecs;
            const uint vv = off - rr * kv_vecs;
            const uint row = base + rr;
            if (args.cache_f16 != 0u) {
                device const half4 *src =
                    (device const half4 *)((device const half *)kv_lora_cache +
                        (uint64_t)row * args.kv_lora_dim);
                kv_shared[off] = src[vv];
            } else {
                device const float4 *src =
                    (device const float4 *)((device const float *)kv_lora_cache +
                        (uint64_t)row * args.kv_lora_dim);
                kv_shared[off] = (half4)src[vv];
            }
        }
        for (uint off = tid; off < rows * rope_vecs; off += 256u) {
            const uint rr = off / rope_vecs;
            const uint vv = off - rr * rope_vecs;
            const uint r = vv * 4u;
            const uint row = base + rr;
            const uint64_t rope_base = (uint64_t)row * args.qk_rope;
            const float2 y0 =
                glm_cache_load_rotated_rope_pair(k_rope_cache,
                                                 rope_base,
                                                 r,
                                                 row,
                                                 args.qk_rope,
                                                 args.cache_f16,
                                                 args.freq_base,
                                                 args.freq_scale,
                                                 args.ext_factor,
                                                 args.attn_factor,
                                                 corr_dims[0],
                                                 corr_dims[1]);
            const float2 y1 =
                glm_cache_load_rotated_rope_pair(k_rope_cache,
                                                 rope_base,
                                                 r + 2u,
                                                 row,
                                                 args.qk_rope,
                                                 args.cache_f16,
                                                 args.freq_base,
                                                 args.freq_scale,
                                                 args.ext_factor,
                                                 args.attn_factor,
                                                 corr_dims[0],
                                                 corr_dims[1]);
            rope_shared[off] = float4(y0.x, y0.y, y1.x, y1.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rr = 0u; rr < rows; rr++) {
            threadgroup const half4 *kv_row = kv_shared + rr * kv_vecs;
            threadgroup const float4 *rope_row = rope_shared + rr * rope_vecs;
            float partial = 0.0f;
            if (valid_head) {
                partial += dot(low0, (float4)kv_row[lane + 0u]);
                partial += dot(low1, (float4)kv_row[lane + 32u]);
                partial += dot(low2, (float4)kv_row[lane + 64u]);
                partial += dot(low3, (float4)kv_row[lane + 96u]);
                if (lane < rope_vecs) {
                    partial += dot(qrope, rope_row[lane]);
                }
            }
            const float sum = simd_sum(partial);
            const float score = valid_head ? sum * args.scale : -FLT_MAX / 2.0f;
            if (valid_head) {
                const float new_m = max(M, score);
                const float old_scale = exp(M - new_m);
                const float row_scale = exp(score - new_m);
                o0 = o0 * old_scale + (float4)kv_row[lane + 0u] * row_scale;
                o1 = o1 * old_scale + (float4)kv_row[lane + 32u] * row_scale;
                o2 = o2 * old_scale + (float4)kv_row[lane + 64u] * row_scale;
                o3 = o3 * old_scale + (float4)kv_row[lane + 96u] * row_scale;
                S = S * old_scale + row_scale;
                M = new_m;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_head) {
        const float inv_s = S > 0.0f ? 1.0f / S : 0.0f;
        device float4 *out4 =
            (device float4 *)(lora_out +
                ((uint64_t)token * args.n_head + head) *
                    args.kv_lora_dim * sizeof(float));
        out4[lane + 0u] = o0 * inv_s;
        out4[lane + 32u] = o1 * inv_s;
        out4[lane + 64u] = o2 * inv_s;
        out4[lane + 96u] = o3 * inv_s;
    }
}
typedef decltype(kernel_glm_attention_indexed_batch_lora_group8_vec_causal_impl<false>)
        glm_attention_indexed_batch_lora_group8_vec_causal_t;
static inline half4 dsv4_load_cache_h4(
        device const char *kv,
        uint64_t row_stride,
        uint row,
        uint col,
        bool f16_rows) {
    device const char *base = kv + (uint64_t)row * row_stride;
    if (f16_rows) {
        return ((device const half4 *)base)[col];
    }
    return (half4)((device const float4 *)base)[col];
}
struct llms_rope_row { ulong x; uint pos; uint pad; };
struct llms_rope_rows_args { uint width; uint heads; uint rows; uint inverse; uint bf16_first; uint pad[3]; float frequencies[32]; };
kernel void kernel_llms_dsv41_rope_rows(
        constant llms_rope_rows_args &args [[buffer(0)]],
        constant llms_rope_row *rows [[buffer(1)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    device float *x = (device float *)rows[group.y].x;
    const float theta = float(rows[group.y].pos) * args.frequencies[lane];
    const float c = precise::cos(theta);
    const float s = args.inverse ? -precise::sin(theta) : precise::sin(theta);
    const ulong h0 = (ulong)group.x * args.width;
    if (args.bf16_first) for (uint e = lane; e < args.width - 64u; e += 32u) x[h0 + e] = dsv41_bf16(x[h0 + e]);
    const ulong i = h0 + args.width - 64u + 2u * lane;
    float re = x[i], im = x[i + 1u];
    if (args.bf16_first) { re = dsv41_bf16(re); im = dsv41_bf16(im); }
    x[i] = dsv41_bf16(re * c - im * s);
    x[i + 1u] = dsv41_bf16(re * s + im * c);
}

kernel void score_octets(constant uint4 &a [[buffer(0)]], device const uint *bits [[buffer(1)]],
                         device uint *pool [[buffer(2)]], uint2 t [[thread_position_in_grid]]) {
    const uint n=a.x, groups=(n+7u)>>3;
    pool+=t.y*(groups+512u);
    bits+=t.y*n;
    if (a.y) {
        const uint i=pool[groups+(t.x>>3)]*8u+(t.x&7u);
        pool[t.x]=i<n ? bits[i] : ~0u;
    } else {
        const uint first=8u*t.x;
        uint peak=0u;
        for (uint j=first;j<min(n,first+8u);j++) {
            const uint u=bits[j];
            peak=max(peak,(u>>31)?~u:u|0x80000000u);
        }
        pool[t.x]=(peak>>31)?peak^0x80000000u:~peak;
    }
}

struct llms_topk_args { uint n, k, rows, canary; ulong score_stride, sel_stride; uint mode; };
static inline uint llms_fkey(float f) { const uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
kernel void kernel_llms_topk_radix(constant llms_topk_args & a, device const float *scores, device int *selected,
                                   threadgroup uint *tg [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint *hist = tg;
    threadgroup uint *ctl = tg + 2048;
    threadgroup uint *skey = tg + 2048 + 16;
    threadgroup int *sidx = (threadgroup int *)(tg + 2048 + 16 + 1024);
    if (row >= a.rows) return;
    device const float *s = scores + (ulong)row * a.score_stride;
    const uint n = a.n, k = a.k;
    uint prefix = 0u, pmask = 0u, need = k;
    const bool all = k >= n;
    for(uint pass=0u;pass<(all?0u:3u);pass++) {
        const uint shift=pass==0u?21u:pass==1u?10u:0u;
        const uint nb=pass==2u?1024u:2048u;
        for(uint i=tid;i<nb;i+=1024u){tg[i]=0u;tg[2064u+i]=0u;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint lane=tid&31u,sg=tid>>5;
        threadgroup uint *local_hist=tg+(sg&1u)*2064u;
        for(uint i=tid;i<n;i+=1024u) {
            const uint key=llms_fkey(s[i]);
            if((key&pmask)==prefix)
                atomic_fetch_add_explicit((threadgroup atomic_uint*)&local_hist[(key>>shift)&(nb-1u)],1u,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint per=nb/1024u,b_hi=nb-1u-tid*per,b_lo=per==2u?b_hi-1u:b_hi;
        const uint c_hi=tg[b_hi]+tg[2064u+b_hi];
        const uint c_lo=per==2u?(tg[b_lo]+tg[2064u+b_lo]):0u,loc=c_hi+c_lo;
        const uint incl=simd_prefix_inclusive_sum(loc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup uint *rs=tg;
        threadgroup uint *rc=tg+96u;
        if(lane==31u)rs[sg]=incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg==0u){const uint v=rs[lane],vi=simd_prefix_inclusive_sum(v);rs[32u+lane]=vi-v;if(lane==31u)rs[64u]=vi;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint above=rs[32u+sg]+incl-loc;
        if(above<need&&above+c_hi>=need){rc[0]=b_hi;rc[1]=need-above;rc[2]=c_hi;}
        else if(per==2u&&above+c_hi<need&&above+loc>=need){rc[0]=b_lo;rc[1]=need-(above+c_hi);rc[2]=c_lo;}
        if(tid==0u&&rs[64u]<need){rc[0]=0u;rc[1]=need-rs[64u];rc[2]=0u;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix|=rc[0]<<shift;pmask|=(nb-1u)<<shift;need=rc[1];
        const bool saturated=rc[2]==need && prefix>0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(pass<2u && saturated){prefix-=1u;need=0u;break;}
    }
    if (a.mode >= 1u && a.mode <= 3u && n <= 62720u) {
        device int *out = selected + (ulong)row*a.sel_stride;
        if (all) { for(uint i=tid;i<k;i+=1024u) out[i]=i<n ? (int)i ^ (a.canary && i==0u ? 1:0) : -1; return; }
        const uint lane=tid&31u,sg=tid>>5;
        threadgroup uint *masks=tg+192u;
        for(uint phase=0u;phase<2u;phase++) {
            const uint extent=phase==0u?min(n,1024u):n;
            const uint span=((extent+1023u)/1024u)*32u;
            const uint begin=sg*span,end=min(begin+span,extent);
            uint eq_count=0u,gt_count=0u;
            for(uint i0=begin;i0<end;i0+=32u) {
                const uint i=i0+lane;
                const uint key=i<end?llms_fkey(s[i]):0u;
                const bool eq=i<end && key==prefix, gt=i<end && key>prefix;
                eq_count+=uint(eq);gt_count+=uint(gt);
                const uint eb=(uint)((uint64_t)simd_ballot(eq));
                const uint gb=(uint)((uint64_t)simd_ballot(gt));
                if(lane==0u){masks[2u*(i0>>5)]=eb;masks[2u*(i0>>5)+1u]=gb;}
            }
            const uint eq_total=simd_sum(eq_count),gt_total=simd_sum(gt_count);
            if(lane==0u){hist[sg]=eq_total;hist[32u+sg]=gt_total;}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(sg==0u) {
                const uint eq=hist[lane],gt=hist[32u+lane];
                const uint eq_inc=simd_prefix_inclusive_sum(eq),gt_inc=simd_prefix_inclusive_sum(gt);
                const uint tie_before=eq_inc-eq;
                const uint selected_count=gt+min(eq,need>tie_before?need-tie_before:0u);
                hist[64u+lane]=tie_before;hist[96u+lane]=simd_prefix_exclusive_sum(selected_count);
                hist[128u+lane]=selected_count;
                if(lane==31u) hist[160]=(gt_inc==k-need && eq_inc>=need)?1u:0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(phase==0u && hist[160]==0u) continue;
            const uint count=hist[128u+sg];
            if(count==0u) return;
            const uint tie_before=hist[64u+sg],lowmask=(1u<<lane)-1u;
            uint tbase=0u,obase=hist[96u+sg];const uint finish=obase+count;
            for(uint i0=begin;i0<end;i0+=32u) {
                const uint eb=masks[2u*(i0>>5)],gb=masks[2u*(i0>>5)+1u];
                const uint epre=popcount(eb&lowmask);
                const uint remain=need>tie_before+tbase?need-tie_before-tbase:0u;
                const bool sel=((gb>>lane)&1u) || (((eb>>lane)&1u) && epre<remain);
                const uint pos=obase+popcount(gb&lowmask)+min(epre,remain);
                if(sel) {
                    uint original=i0+lane;
                    if(a.mode>=2u) {
                        device const uint *blocks=(device const uint*)s+a.score_stride-(a.mode==3u ? 2048u : 512u);
                        original=blocks[original>>3]*8u+(original&7u);
                    }
                    out[pos]=(int)original ^ (a.canary && pos==0u ? 1:0);
                }
                tbase+=popcount(eb);obase+=popcount(gb)+min(popcount(eb),remain);
                if(obase>=finish) break;
            }
            return;
        }
    }
    if (a.mode == 1u) {
        device int *out = selected + (ulong)row*a.sel_stride;
        if (all) { for(uint i=tid;i<k;i+=1024u) out[i]=i<n ? (int)i ^ (a.canary && i==0u ? 1:0) : -1; return; }
        const uint lane=tid&31u,sg=tid>>5;
        for(uint phase=0u;phase<2u;phase++) {
            const uint extent=phase==0u?min(n,1024u):n;
            const uint span=((extent+1023u)/1024u)*32u;
            const uint begin=sg*span,end=min(begin+span,extent);
            uint eq_count=0u,gt_count=0u;
            for(uint i=begin+lane;i<end;i+=32u) {
                const uint key=llms_fkey(s[i]);eq_count+=(key==prefix);gt_count+=(key>prefix);
            }
            const uint eq_total=simd_sum(eq_count),gt_total=simd_sum(gt_count);
            if(lane==0u){hist[sg]=eq_total;hist[32u+sg]=gt_total;}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(sg==0u) {
                const uint eq=hist[lane],gt=hist[32u+lane];
                const uint eq_inc=simd_prefix_inclusive_sum(eq),gt_inc=simd_prefix_inclusive_sum(gt);
                const uint tie_before=eq_inc-eq;
                const uint selected_count=gt+min(eq,need>tie_before?need-tie_before:0u);
                hist[64u+lane]=tie_before;hist[96u+lane]=simd_prefix_exclusive_sum(selected_count);
                hist[128u+lane]=selected_count;
                if(lane==31u) ctl[4]=(gt_inc==k-need && eq_inc>=need)?1u:0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(phase==0u && ctl[4]==0u) continue;
            const uint count=hist[128u+sg];
            if(count==0u) return;
            const uint tie_before=hist[64u+sg];
            uint tbase=0u,obase=hist[96u+sg];const uint finish=obase+count;
            for(uint i0=begin;i0<end;i0+=32u) {
                const uint i=i0+lane,key=i<end?llms_fkey(s[i]):0u;
                const uint eq=(i<end && key==prefix)?1u:0u;
                const uint epre=simd_prefix_exclusive_sum(eq);
                const uint sel=(i<end && (key>prefix || (eq && tie_before+tbase+epre<need)))?1u:0u;
                const uint pos=obase+simd_prefix_exclusive_sum(sel);
                if(sel) out[pos]=(int)i ^ (a.canary && pos==0u ? 1:0);
                tbase+=simd_sum(eq);obase+=simd_sum(sel);
                if(obase>=finish) break;
            }
            return;
        }
    }
    if (tid == 0) { ctl[2] = 0u; ctl[3] = 0u; }
    for (uint i = tid; i < 1024u; i += 1024u) { skey[i] = 0u; sidx[i] = 0x7fffffff; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_gt = k - need;
    if (all) { for (uint i = tid; i < n; i += 1024u) { skey[i] = llms_fkey(s[i]); sidx[i] = (int)i; } }
    else
    for (uint i = tid; i < n; i += 1024u) {
        const uint key = llms_fkey(s[i]);
        if (key > prefix) { const uint slot = atomic_fetch_add_explicit((threadgroup atomic_uint *)&ctl[2], 1u, memory_order_relaxed); skey[slot] = key; sidx[slot] = (int)i; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!all) {
        threadgroup uint *sgt = hist;
        const uint lane = tid & 31u, sg = tid >> 5;
        uint tbase = 0u;
        for (uint i0 = 0u; i0 < n; i0 += 1024u) {
            const uint i = i0 + tid;
            const uint key = i < n ? llms_fkey(s[i]) : 0u;
            const uint t = (i < n && key == prefix) ? 1u : 0u;
            const uint pre = simd_prefix_exclusive_sum(t), tot = simd_sum(t);
            if (lane == 0u) sgt[sg] = tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint off = 0u, chunk = 0u;
            for (uint w = 0u; w < 32u; w++) { const uint v = sgt[w]; if (w < sg) off += v; chunk += v; }
            const uint e = tbase + off + pre;
            if (t && e < need) { skey[n_gt + e] = key; sidx[n_gt + e] = (int)i; }
            tbase += chunk;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tbase >= need) break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint m = 1u; while (m < k) m <<= 1;
    for (uint size = 2u; size <= m; size <<= 1) {
        for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
            for (uint i = tid; i < m; i += 1024u) {
                const uint j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0u;
                    const uint ki = skey[i], kj = skey[j]; const int ii = sidx[i], ij = sidx[j];
                    const bool i_first = ki > kj || (ki == kj && ii < ij);
                    if (desc ? !i_first : i_first) { skey[i] = kj; skey[j] = ki; sidx[i] = ij; sidx[j] = ii; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    device int *out = selected + (ulong)row * a.sel_stride;
    for (uint i = tid; i < k; i += 1024u) out[i] = sidx[i] == 0x7fffffff ? -1 : sidx[i] ^ (a.canary && i == 0u ? 1 : 0);
}

#include <metal_simdgroup_matrix>

struct llms_mqa_args { uint n_raw, raw_cap, raw_start, n_comp, n_head, comp_f16, n_chunk, pad0; float scale; };
kernel void llms_mqa_partial(constant llms_mqa_args & a [[buffer(0)]], device const float * q [[buffer(1)]], device const float * raw [[buffer(2)]],
        device const char * comp [[buffer(3)]], device float * part [[buffer(4)]], threadgroup half4 * kvs [[threadgroup(0)]],
        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint N = a.n_raw + a.n_comp, j0 = tg.x * 16u, j1 = min(N, j0 + 16u), nr = j1 > j0 ? j1 - j0 : 0u;
    for (uint idx = tid; idx < nr * 128u; idx += 256u) {
        const uint r = idx / 128u, e4 = idx % 128u, j = j0 + r;
        float4 v;
        if (j < a.n_raw) v = ((device const float4 *)(raw + (uint64_t)((a.raw_start + j) % a.raw_cap) * 512u))[e4];
        else if (a.comp_f16) v = float4(((device const half4 *)(comp + (uint64_t)(j - a.n_raw) * 1024u))[e4]);
        else v = ((device const float4 *)(comp + (uint64_t)(j - a.n_raw) * 2048u))[e4];
        kvs[r * 128u + e4] = half4(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint hh = 0; hh < 2u; hh++) {
        const uint h = tg.y * 16u + sg * 2u + hh;
        if (h >= a.n_head) break;
        float4 qv[4];
        for (uint k = 0; k < 4u; k++) qv[k] = float4(half4(((device const float4 *)(q + ((uint64_t)tg.z * a.n_head + h) * 512u))[lane + 32u * k]));
        float s[16u]; float m = -INFINITY;
        for (uint r = 0; r < nr; r++) {
            float d = 0.f;
            for (uint k = 0; k < 4u; k++) d += dot(qv[k], float4(kvs[r * 128u + lane + 32u * k]));
            d = simd_sum(d) * a.scale; s[r] = d; m = max(m, d);
        }
        float l = 0.f; float4 o[4] = { float4(0.f), float4(0.f), float4(0.f), float4(0.f) };
        for (uint r = 0; r < nr; r++) {
            const float p = exp(s[r] - m); l += p;
            for (uint k = 0; k < 4u; k++) o[k] += p * float4(kvs[r * 128u + lane + 32u * k]);
        }
        device float * pp = part + (((uint64_t)tg.z * a.n_chunk + tg.x) * a.n_head + h) * 516u;
        if (lane == 0) { pp[0] = nr ? m : -INFINITY; pp[1] = l; }
        for (uint k = 0; k < 4u; k++) ((device float4 *)(pp + 4))[lane + 32u * k] = o[k];
    }
}
kernel void llms_mqa_reduce(constant llms_mqa_args & a [[buffer(0)]], device const float * part [[buffer(1)]], device const float * sinks [[buffer(2)]],
        device float * heads [[buffer(3)]], uint2 at [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint h = at.x;
    part += (uint64_t)at.y * a.n_chunk * a.n_head * 516u; heads += (uint64_t)at.y * a.n_head * 512u;
    const float sk = sinks[h];
    float M = sk;
    for (uint c = 0; c < a.n_chunk; c++) M = max(M, part[((uint64_t)c * a.n_head + h) * 516u]);
    float L = exp(sk - M); float4 O = float4(0.f);
    for (uint c = 0; c < a.n_chunk; c++) {
        device const float * pp = part + ((uint64_t)c * a.n_head + h) * 516u;
        const float w = exp(pp[0] - M);
        L += pp[1] * w;
        O += w * ((device const float4 *)(pp + 4))[tid];
    }
    ((device float4 *)(heads + (uint64_t)h * 512u))[tid] = O / L;
}
struct llms_mqa4_args { uint n_raw, raw_cap, raw_start, n_comp, n_head, has_sel, n_chunk, pad0; float scale; };

kernel void llms_mqa7_partial(constant llms_mqa4_args *cfg [[buffer(0)]],device const half *q [[buffer(1)]],
    device const float *raw [[buffer(2)]],device const half *comp [[buffer(3)]],
    device const int *sel [[buffer(4)]],device float *part [[buffer(5)]],threadgroup half4 *store [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],ushort sg [[simdgroup_index_in_threadgroup]]){
    const uint chunk=group.x,begin=16*chunk,row=group.y>>1,side=tid>>8,h0=(group.y&1)*32+side*16;
    constant llms_mqa4_args &a=cfg[row];if(chunk>=a.n_chunk)return;
    const uint span=min(16u,a.n_raw+a.n_comp-begin);
    for(uint i=tid;i<16u*128u;i+=512u){
        const uint j=begin+min(i>>7,span-1u),c=i&127;
        if(j<a.n_raw)store[i]=half4(((device const float4*)raw)[((a.raw_start+j)&255)*128+c]);
        else{
            const uint ix=a.has_sel?uint(sel[row*512+j-a.n_raw]):j-a.n_raw;
            store[i]=((device const half4*)comp)[ix*128+c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half *values=(threadgroup half*)store;
    threadgroup float *tmp=(threadgroup float*)(store+17*128)+side*768;
    device const half *queries=q+(row*64+h0)*512;
    device float *out=part+((row*40+chunk)*64+h0)*516;
    const uint h0s=(sg&2)*4,k0s=(sg&1)*8,d0s=(sg&4)*64;
    simdgroup_float8x8 qk=make_filled_simdgroup_matrix<float,8>(0.f);
    for(uint i=0;i<32;i++){
        simdgroup_half8x8 A,B;
        simdgroup_load(A,queries+h0s*512+d0s+8*i,512);
        simdgroup_load(B,values+k0s*512+d0s+8*i,512,ulong2(0,0),true);
        simdgroup_multiply_accumulate(qk,A,B,qk);
    }
    simdgroup_store(qk,tmp+d0s+h0s*16+k0s,16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint t=tid&255, h=t>>4, key=t&15;
    const float s=(tmp[t]+tmp[t+256])*a.scale;
    float m=key<span?s:-INFINITY;
#pragma clang loop unroll(full)
    for(ushort i=1;i<16;i*=2)m=max(m,simd_shuffle_xor(m,i));
    float p=key<span?exp(s-m):0.f, sum=p;
#pragma clang loop unroll(full)
    for(ushort i=1;i<16;i*=2)sum+=simd_shuffle_xor(sum,i);
    tmp[512+t]=p;
    if(!key){out[h*516]=m;out[h*516+1]=sum;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 P0,P1;
    simdgroup_load(P0,tmp+512+k0s*16,16);
    simdgroup_load(P1,tmp+520+k0s*16,16);
    for(uint j=0;j<16;j++){
        const uint d=((sg>>1)&3)*128+8*j;
        simdgroup_half8x8 V0,V1;simdgroup_float8x8 result=make_filled_simdgroup_matrix<float,8>(0.f);
        simdgroup_load(V0,values+d,512);
        simdgroup_load(V1,values+4096+d,512);
        simdgroup_multiply_accumulate(result,P0,V0,result);
        simdgroup_multiply_accumulate(result,P1,V1,result);
        simdgroup_store(result,out+k0s*516+4+d,516);
    }
}

kernel void kernel_llms_att_reduce_v3(constant ds4_metal_args_dsv4_indexed_attention & args, device const char *tmp, device const char *sinks, device char *dst,
        uint2 gid [[thread_position_in_grid]]) {
    const uint v = gid.x, row = gid.y, ns = args.n_splits; const uint64_t n_rows = (uint64_t)args.n_tokens * args.n_head;
    if (v >= 128u || row >= n_rows || ns < 2u || ns > 31u) return;
    device const float4 *partials = (device const float4 *)tmp; device const float *stats = (device const float *)(partials + n_rows * 128u * ns);
    const float sink = ((device const float *)sinks)[row % args.n_head];
    float gmax = sink;
    for (uint s = 0; s < ns; s++) gmax = max(gmax, stats[(row * ns + s) * 2u + 1u]);
    float den = exp(sink - gmax); float4 acc = float4(0.f);
    for (uint s = 0; s < ns; s++) {
        const float S = stats[(row * ns + s) * 2u + 0u], M = stats[(row * ns + s) * 2u + 1u];
        const float sc = S > 0.0f ? exp(M - gmax) : 0.0f;
        den += S * sc; acc += partials[((uint64_t)s * n_rows + row) * 128u + v] * sc;
    }
    ((device float4 *)dst)[row * 128u + v] = den > 0.0f ? acc / den : float4(0.f);
}
kernel void kernel_llms_att2_r16qjh16(
        constant ds4_metal_args_dsv4_indexed_attention & args,
        device const char *q, device const char *raw_kv, device const char *comp_kv, device const char *topk, device char *tmp,
        device const char *new_kv,
        threadgroup half4 *kv_shared [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint token = tgpig.y, head0 = tgpig.x * 16u, split = tgpig.z, n_splits = args.n_splits;
    if (token >= args.n_tokens || head0 >= args.n_head || n_splits < 2u || n_splits > 31u || split >= n_splits) return;
    threadgroup half * kh = (threadgroup half *) kv_shared;
    threadgroup float * sp = (threadgroup float *) (kh + 16u * 512u);
    threadgroup float * pp = sp + 2048u;
    threadgroup float * dg = pp + 256u;
    threadgroup int * six = (threadgroup int *) (dg + 128u);
    const uint qpos = args.pos0 + token;
    const uint last_pos = args.pos0 + args.n_tokens - 1u;
    const uint first_raw_pos = last_pos + 1u - args.n_raw;
    const uint raw_last_pos = first_raw_pos + args.n_raw - 1u;
    const uint window_first = (args.window != 0u && qpos + 1u > args.window) ? qpos + 1u - args.window : 0u;
    const uint raw_first = max(first_raw_pos, window_first);
    const uint raw_last = min(qpos, raw_last_pos);
    const uint raw_count = raw_first <= raw_last ? raw_last - raw_first + 1u : 0u;
    const uint total_rows = raw_count + args.top_k;
    const uint rows_per_split = (total_rows + n_splits - 1u) / n_splits;
    const uint split_first = min(split * rows_per_split, total_rows);
    const uint split_last = min(split_first + rows_per_split, total_rows);
    const uint visible = min((qpos + 1u) / args.ratio, args.n_comp);
    device const int32_t *row_topk = (device const int32_t *)(topk + (uint64_t)token * args.topk_token_stride);
    const uint d_sg=(uint)sg*64u;
    const device float *query=(const device float *)(q+(uint64_t)token*args.q_token_stride+
            (uint64_t)head0*args.q_head_stride)+d_sg;
    const uint stride=(uint)(args.q_head_stride/sizeof(float));
    simdgroup_float8x8 O[8];
    for (uint n = 0; n < 8u; n++) O[n] = make_filled_simdgroup_matrix<float, 8>(0.f);
    simdgroup_float8x8 O2[8];
    for (uint n = 0; n < 8u; n++) O2[n] = make_filled_simdgroup_matrix<float, 8>(0.f);
    float m_run = -FLT_MAX / 2.0f, l_run = 0.0f;
    const uint hh = (uint)tid >> 4, kk = (uint)tid & 15u;
    for (uint i = tid; i < split_last - split_first; i += 256u) {
        const uint seq = split_first + i; int code;
        if (seq < raw_count) { const uint pos = raw_first + seq, logical = pos - first_raw_pos;
            code = (args.ring_prev != 0u && logical >= args.ring_prev) ? (-200 - (int)(logical - args.ring_prev))
                                                                       : (-2 - (int)((args.raw_start + logical) % args.raw_cap)); }
        else { const int32_t idx = row_topk[seq - raw_count]; code = (idx >= 0 && (uint)idx < visible) ? idx : -1; }
        six[i] = code;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint seq0 = split_first; seq0 < split_last; seq0 += 16u) {
        for (uint off = tid; off < 16u * 128u; off += 256u) {
            const uint r = off >> 7, c = off & 127u, seq = seq0 + r;
            half4 value = half4(0.0h);
            const int code = seq < split_last ? six[seq - split_first] : -1;
            if (code >= 0) value = dsv4_load_cache_h4(comp_kv, args.comp_row_stride, (uint)code, c, args.comp_kv_f16 != 0u);
            else if (args.ring_prev != 0u && code <= -200) value = (half4) ((device const float4 *)(new_kv + (uint64_t)(-200 - code) * args.raw_row_stride))[c];
            else if (code <= -2) value = (half4) ((device const float4 *)(raw_kv + (uint64_t)(-2 - code) * args.raw_row_stride))[c];
            kv_shared[off] = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8>(0.f), s1 = make_filled_simdgroup_matrix<float, 8>(0.f);
            simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8>(0.f), s3 = make_filled_simdgroup_matrix<float, 8>(0.f);
            for (uint k = 0; k < 8u; k++) {
                simdgroup_half8x8 a0,a1;
        simdgroup_float8x8 qf;
        simdgroup_load(qf,query+k*8u,stride);
        a0.thread_elements()[0]=half(qf.thread_elements()[0]);
        a0.thread_elements()[1]=half(qf.thread_elements()[1]);
        simdgroup_load(qf,query+8u*stride+k*8u,stride);
        a1.thread_elements()[0]=half(qf.thread_elements()[0]);
        a1.thread_elements()[1]=half(qf.thread_elements()[1]);
                simdgroup_half8x8 B0; simdgroup_load(B0, kh + 0u * 512u + d_sg + k * 8u, 512, ulong2(0, 0), true); simdgroup_multiply_accumulate(s0, a0, B0, s0); simdgroup_multiply_accumulate(s2, a1, B0, s2);
                simdgroup_half8x8 B1; simdgroup_load(B1, kh + 8u * 512u + d_sg + k * 8u, 512, ulong2(0, 0), true); simdgroup_multiply_accumulate(s1, a0, B1, s1); simdgroup_multiply_accumulate(s3, a1, B1, s3);
            }
            simdgroup_store(s0, sp + (uint)sg * 256u + 0u, 16);
            simdgroup_store(s1, sp + (uint)sg * 256u + 8u, 16);
            simdgroup_store(s2, sp + (uint)sg * 256u + 128u, 16);
            simdgroup_store(s3, sp + (uint)sg * 256u + 136u, 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            float s = 0.0f;
            for (uint j = 0; j < 8u; j++) s += sp[j * 256u + hh * 16u + kk];
            s *= args.scale;
            const uint seq = seq0 + kk;
            const bool ok = seq < split_last && six[seq - split_first] != -1;
            float mc = ok ? s : -INFINITY;
            mc = max(mc, simd_shuffle_xor(mc, (ushort)1)); mc = max(mc, simd_shuffle_xor(mc, (ushort)2)); mc = max(mc, simd_shuffle_xor(mc, (ushort)4)); mc = max(mc, simd_shuffle_xor(mc, (ushort)8));
            const float m_new = max(m_run, mc);
            const float alpha = exp(m_run - m_new);
            const float p = ok ? exp(s - m_new) : 0.0f;
            float lc = p;
            lc += simd_shuffle_xor(lc, (ushort)1); lc += simd_shuffle_xor(lc, (ushort)2); lc += simd_shuffle_xor(lc, (ushort)4); lc += simd_shuffle_xor(lc, (ushort)8);
            l_run = l_run * alpha + lc; m_run = m_new;
            pp[hh * 16u + kk] = p;
            if (kk == 0u) dg[hh] = 1 == 2 ? alpha * alpha : alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            simdgroup_float8x8 Dm; simdgroup_load(Dm, dg, 0, ulong2(0, 0), true);
            simdgroup_float8x8 P0; simdgroup_load(P0, pp + 0u, 16);
            simdgroup_float8x8 P1; simdgroup_load(P1, pp + 8u, 16);
            for (uint n = 0; n < 8u; n++) {
                simdgroup_float8x8 t = O[n]; t.thread_elements() *= Dm.thread_elements();
                simdgroup_half8x8 V0; simdgroup_load(V0, kh + 0u * 512u + d_sg + n * 8u, 512);
                simdgroup_multiply_accumulate(t, P0, V0, t);
                simdgroup_half8x8 V1; simdgroup_load(V1, kh + 8u * 512u + d_sg + n * 8u, 512);
                simdgroup_multiply_accumulate(O[n], P1, V1, t);
            }
        }
        {
            simdgroup_float8x8 Dm; simdgroup_load(Dm, dg + 8u, 0, ulong2(0, 0), true);
            simdgroup_float8x8 P0; simdgroup_load(P0, pp + 128u, 16);
            simdgroup_float8x8 P1; simdgroup_load(P1, pp + 136u, 16);
            for (uint n = 0; n < 8u; n++) {
                simdgroup_float8x8 t = O2[n]; t.thread_elements() *= Dm.thread_elements();
                simdgroup_half8x8 V0; simdgroup_load(V0, kh + 0u * 512u + d_sg + n * 8u, 512);
                simdgroup_multiply_accumulate(t, P0, V0, t);
                simdgroup_half8x8 V1; simdgroup_load(V1, kh + 8u * 512u + d_sg + n * 8u, 512);
                simdgroup_multiply_accumulate(O2[n], P1, V1, t);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float4 *partials = (device float4 *)tmp;
    const uint64_t n_rows = (uint64_t)args.n_tokens * args.n_head;
    device float *out=(device float *)tmp+
        ((uint64_t)split*n_rows+(uint64_t)token*args.n_head+head0)*512u+d_sg;
    for(uint n=0;n<8u;n++){
        simdgroup_store(O[n],out+n*8u,512u);
        simdgroup_store(O2[n],out+8u*512u+n*8u,512u);
    }
    if (kk == 0u) {
        device float *stats = (device float *)(partials + n_rows * 128u * n_splits);
        const uint64_t row = (uint64_t)token * args.n_head + head0 + hh;
        stats[(row * n_splits + split) * 2u + 0u] = l_run;
        stats[(row * n_splits + split) * 2u + 1u] = m_run;
    }
}
struct llms_idx_rows_batch { uint rows; uint score_stride; };
kernel void m1_ix_pack(device const float4 *q [[buffer(1)]],
                        device half4 *h [[buffer(4)]],uint i [[thread_position_in_grid]]) {
    h[i]=half4(q[i]);
}
kernel void m1_ix_scores(constant ds4_metal_args_glm_indexer_score_one *args [[buffer(0)]],
        device const half *query [[buffer(1)]], device const float *weights [[buffer(2)]],
        device const half *cache [[buffer(3)]], device float *scores [[buffer(4)]],
        constant llms_idx_rows_batch &b [[buffer(5)]], threadgroup float *dots [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint r=tg.y, first=tg.x*32;
    if (r>=b.rows || first>=args[r].n_rows) return;
    const uint base=min(first,args[r].n_rows-32u);
    simdgroup_float8x8 C[16];
#pragma clang loop unroll(full)
    for (short i=0;i<16;i++) C[i]=make_filled_simdgroup_matrix<float,8>(0.f);
    for(short z=0;z<16;z++){
        simdgroup_half8x8 B[4];
#pragma clang loop unroll(full)
        for (short h=0;h<4;h++) {
            simdgroup_load(B[h],query+r*4096+h*1024+8*z,128,ulong2(0,0),true);
        }
#pragma clang loop unroll(full)
        for (short t=0;t<4;t++){
            simdgroup_half8x8 A;
            simdgroup_load(A,cache+(base+t*8)*128+8*z,128);
#pragma clang loop unroll(full)
            for (short h=0;h<4;h++) {
                simdgroup_multiply_accumulate(C[4*t+h],A,B[h],C[4*t+h]);
            }
        }
    }
#pragma clang loop unroll(full)
    for (short t=0;t<4;t++) {
#pragma clang loop unroll(full)
        for (short h=0;h<4;h++) simdgroup_store(C[t*4+h],dots+t*256+h*8,32);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if(base+lane>=first){

#pragma clang fp reassociate(off)

#pragma clang fp contract(off)

        float v=0.f;
        for(uint h=0;h<32;h++)v=v+max(dots[lane*32+h]*args[r].scale,0.f)*weights[r*32+h];
        scores[r*b.score_stride+base+lane]=v;
    }
}

kernel void block_peaks(constant uint &n [[buffer(0)]], constant uint *own [[buffer(1)]], device const float *scores [[buffer(2)]], device uint *peaks [[buffer(3)]], uint2 t [[thread_position_in_grid]]) {
    const uint g = (n + 7) / 8, last = own[t.y]; uint best = 0; for (uint i = t.x * 8; i < min(last, t.x * 8 + 8); i++) best = max(best, llms_fkey(scores[(ulong)t.y * n + i]));
    if (t.x == (last - 1) / 8) best = 0xFF800000u;
    peaks[(ulong)t.y * g + t.x] = best >> 31 ? best ^ 0x80000000u : ~best;
}

kernel void block_rows(constant uint &stride [[buffer(0)]], device const uint *score [[buffer(1)]],
        device const uint *list [[buffer(2)]], device uint *compact [[buffer(3)]], uint2 t [[thread_position_in_grid]]) {
    const uint b = list[t.y * 2048 + (t.x >> 3)], i = b * 8 + (t.x & 7);
    device uint *out = compact + t.y * 18432;
    out[t.x] = i < stride ? score[t.y * stride + i] : 0xFFFFFFFFu;
    if (!(t.x & 7)) out[16384 + (t.x >> 3)] = b;
}
kernel void block_scores(constant ds4_metal_args_glm_indexer_score_one *args [[buffer(0)]], device const half *query [[buffer(1)]], device const float *weights [[buffer(2)]],
        device const half *cache [[buffer(3)]], device float *scores [[buffer(4)]], device const uint *list [[buffer(5)]], threadgroup float *dots [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.y; device const uint *four = list + r * 2048 + tg.x * 4; device float *out = scores + r * 18432; simdgroup_float8x8 C[16];
#pragma clang loop unroll(full)
    for (short i = 0; i < 16; i++) C[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (short z = 0; z < 16; z++) {
        simdgroup_half8x8 B[4];
#pragma clang loop unroll(full)
        for (short h = 0; h < 4; h++) simdgroup_load(B[h], query + r * 4096 + h * 1024 + 8 * z, 128, ulong2(0, 0), true);
#pragma clang loop unroll(full)
        for (short t = 0; t < 4; t++) { simdgroup_half8x8 A; simdgroup_load(A, cache + (ulong)four[t] * 1024 + 8 * z, 128);
#pragma clang loop unroll(full)
            for (short h = 0; h < 4; h++) simdgroup_multiply_accumulate(C[4 * t + h], A, B[h], C[4 * t + h]); }
    }
#pragma clang loop unroll(full)
    for (short t = 0; t < 4; t++) {
#pragma clang loop unroll(full)
        for (short h = 0; h < 4; h++) simdgroup_store(C[t * 4 + h], dots + t * 256 + h * 8, 32); }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 4) ((device uint *)out)[16384 + tg.x * 4 + lane] = four[lane];
    {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
        float v = 0.f; for (uint h = 0; h < 32; h++) v = v + max(dots[lane * 32 + h] * args[r].scale, 0.f) * weights[r * 32 + h];
        ((device uint *)out)[tg.x * 32 + lane] = four[lane >> 3] * 8 + (lane & 7) < args[r].n_rows ? as_type<uint>(v) : 0xFF800000u;
    }
}
kernel void blocks_gone(device uint *scores [[buffer(0)]], device const uint *list [[buffer(1)]], device const uint *gone [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint e = gone[i], b = e >> 3; uint lo = 0, hi = 2048; while (lo < hi) { const uint m = (lo + hi) / 2; if (list[m] < b) lo = m + 1; else hi = m; }
    if (lo < 2048 && list[lo] == b) scores[lo * 8 + (e & 7)] = 0xFF800000u;
}
kernel void kernel_llms_att2_h32pv2(
        constant ds4_metal_args_dsv4_indexed_attention & args,
        device const char *q, device const char *raw_kv, device const char *comp_kv, device const char *topk, device char *tmp,
        device const char *new_kv,
        device const float *sinks [[buffer(7)]],
        threadgroup half4 *kv_shared [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint token = tgpig.y, head0 = tgpig.x * 32u, split = tgpig.z, n_splits = args.n_splits;
    if (token >= args.n_tokens || head0 >= args.n_head || n_splits != 1u || split >= n_splits) return;
    threadgroup half * kh = (threadgroup half *) kv_shared;
    threadgroup float * sp = (threadgroup float *) (kh + 16u * 520u);
    threadgroup float * pp = sp + 2048u;
    threadgroup float * dg = pp + 512u;
    threadgroup int * six = (threadgroup int *) (dg + 256u);
    const uint qpos = args.pos0 + token;
    const uint last_pos = args.pos0 + args.n_tokens - 1u;
    const uint first_raw_pos = last_pos + 1u - args.n_raw;
    const uint raw_last_pos = first_raw_pos + args.n_raw - 1u;
    const uint window_first = (args.window != 0u && qpos + 1u > args.window) ? qpos + 1u - args.window : 0u;
    const uint raw_first = max(first_raw_pos, window_first);
    const uint raw_last = min(qpos, raw_last_pos);
    const uint raw_count = raw_first <= raw_last ? raw_last - raw_first + 1u : 0u;
    const uint total_rows = raw_count + args.top_k;
    const uint rows_per_split = (total_rows + n_splits - 1u) / n_splits;
    const uint split_first = min(split * rows_per_split, total_rows);
    const uint split_last = min(split_first + rows_per_split, total_rows);
    const uint visible = min((qpos + 1u) / args.ratio, args.n_comp);
    device const int32_t *row_topk = (device const int32_t *)(topk + (uint64_t)token * args.topk_token_stride);
    const uint hb = (uint)sg >> 2u;
    const uint d_sg = ((uint)sg & 3u) * 128u;
    simdgroup_half8x8 A[16];
    for (uint phase=0; phase<2u; phase++) {
        for (uint i=tid; i<16u*128u; i+=512u) {
            const uint h=i>>7, c=i&127u;
            device const float4 *q4=(device const float4 *)(q+(uint64_t)token*args.q_token_stride+(uint64_t)(head0+phase*16u+h)*args.q_head_stride);
            kv_shared[i]=(half4)q4[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((hb>>1u)==phase) {
            for (uint k=0; k<16u; k++)
                simdgroup_load(A[k],kh+(hb&1u)*8u*512u+d_sg+k*8u,512);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid<256u) dg[tid]=0.0f;
    simdgroup_float8x8 O[16];
    for (uint n=0; n<16u; n++) O[n]=make_filled_simdgroup_matrix<float,8>(0.f);
    float m_run = -FLT_MAX / 2.0f, l_run = 0.0f;
    const uint hh = (uint)tid >> 4, kk = (uint)tid & 15u;
    for (uint i = tid; i < split_last - split_first; i += 512u) {
        const uint seq = split_first + i; int code;
        if (seq < raw_count) { const uint pos = raw_first + seq, logical = pos - first_raw_pos;
            code = (args.ring_prev != 0u && logical >= args.ring_prev) ? (-200 - (int)(logical - args.ring_prev))
                                                                       : (-2 - (int)((args.raw_start + logical) % args.raw_cap)); }
        else { const int32_t idx = row_topk[seq - raw_count]; code = (idx >= 0 && (uint)idx < visible) ? idx : -1; }
        six[i] = code;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint seq0 = split_first; seq0 < split_last; seq0 += 16u) {
        for (uint off = tid; off < 16u * 128u; off += 512u) {
            const uint r = off >> 7, c = off & 127u, seq = seq0 + r;
            half4 value = half4(0.0h);
            const int code = seq < split_last ? six[seq - split_first] : -1;
            if (code >= 0) value = dsv4_load_cache_h4(comp_kv, args.comp_row_stride, (uint)code, c, args.comp_kv_f16 != 0u);
            else if (args.ring_prev != 0u && code <= -200) value = (half4) ((device const float4 *)(new_kv + (uint64_t)(-200 - code) * args.raw_row_stride))[c];
            else if (code <= -2) value = (half4) ((device const float4 *)(raw_kv + (uint64_t)(-2 - code) * args.raw_row_stride))[c];
            kv_shared[r * 130u + c] = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            simdgroup_float8x8 s0=make_filled_simdgroup_matrix<float,8>(0.f);
            simdgroup_float8x8 s1=make_filled_simdgroup_matrix<float,8>(0.f);
            for (uint k=0; k<16u; k++) {
                simdgroup_half8x8 B0;
                simdgroup_load(B0, kh+d_sg+k*8u, 520, ulong2(0,0), true);
                simdgroup_multiply_accumulate(s0,A[k],B0,s0);
                simdgroup_half8x8 B1;
                simdgroup_load(B1, kh+8u*520u+d_sg+k*8u, 520, ulong2(0,0), true);
                simdgroup_multiply_accumulate(s1,A[k],B1,s1);
            }
            simdgroup_store(s0,sp+(uint)sg*128u,16);
            simdgroup_store(s1,sp+(uint)sg*128u+8u,16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            float s = 0.0f;
            for (uint j=0; j<4u; j++) s += sp[((hh >> 3u)*4u+j)*128u + (hh & 7u)*16u + kk];
            s *= args.scale;
            const uint seq = seq0 + kk;
            const bool ok = seq < split_last && six[seq - split_first] != -1;
            float mc = ok ? s : -INFINITY;
            mc = max(mc, simd_shuffle_xor(mc, (ushort)1)); mc = max(mc, simd_shuffle_xor(mc, (ushort)2)); mc = max(mc, simd_shuffle_xor(mc, (ushort)4)); mc = max(mc, simd_shuffle_xor(mc, (ushort)8));
            const float m_new = max(m_run, mc);
            const float alpha = exp(m_run - m_new);
            const float p = ok ? exp(s - m_new) : 0.0f;
            float lc = p;
            lc += simd_shuffle_xor(lc, (ushort)1); lc += simd_shuffle_xor(lc, (ushort)2); lc += simd_shuffle_xor(lc, (ushort)4); lc += simd_shuffle_xor(lc, (ushort)8);
            l_run = l_run * alpha + lc; m_run = m_new;
            pp[hh * 16u + kk] = p;
            if (kk == 0u) dg[hh] = 1 == 2 ? alpha * alpha : alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint hp = (uint)sg >> 3u, d64 = ((uint)sg & 7u) * 64u;
            simdgroup_float8x8 Da; simdgroup_load(Da,dg+(2u*hp)*8u,0,ulong2(0,0),true);
            simdgroup_float8x8 Db; simdgroup_load(Db,dg+(2u*hp+1u)*8u,0,ulong2(0,0),true);
            simdgroup_float8x8 P0a; simdgroup_load(P0a,pp+(2u*hp)*128u,16);
            simdgroup_float8x8 P1a; simdgroup_load(P1a,pp+(2u*hp)*128u+8u,16);
            simdgroup_float8x8 P0b; simdgroup_load(P0b,pp+(2u*hp+1u)*128u,16);
            simdgroup_float8x8 P1b; simdgroup_load(P1b,pp+(2u*hp+1u)*128u+8u,16);
            for (uint n=0; n<8u; n++) {
                simdgroup_float8x8 ta=O[n]; ta.thread_elements() *= Da.thread_elements();
                simdgroup_float8x8 tb=O[8u+n]; tb.thread_elements() *= Db.thread_elements();
                simdgroup_half8x8 V0; simdgroup_load(V0,kh+d64+n*8u,520);
                simdgroup_multiply_accumulate(ta,P0a,V0,ta);
                simdgroup_multiply_accumulate(tb,P0b,V0,tb);
                simdgroup_half8x8 V1; simdgroup_load(V1,kh+8u*520u+d64+n*8u,520);
                simdgroup_multiply_accumulate(O[n],P1a,V1,ta);
                simdgroup_multiply_accumulate(O[8u+n],P1b,V1,tb);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (kk == 0u) {
        const float sink = sinks[head0 + hh];
        const float gmax = max(sink, m_run);
        const float sc = l_run > 0.0f ? exp(m_run - gmax) : 0.0f;
        const float den = exp(sink - gmax) + l_run * sc;
        dg[hh] = den > 0.0f ? sc / den : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float4 *out4 = (device float4 *)tmp;
    threadgroup float * of = (threadgroup float *) kv_shared;
    for (uint part=0; part<4u; part++) {
        if (((uint)sg >> 3u) == (part >> 1u)) {
            if ((part & 1u) == 0u) { for (uint n=0;n<8u;n++) simdgroup_store(O[n],of+((uint)sg & 7u)*64u+n*8u,512u); }
            else { for (uint n=0;n<8u;n++) simdgroup_store(O[8u+n],of+((uint)sg & 7u)*64u+n*8u,512u); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=tid;i<8u*128u;i+=512u) {
            const uint h=i>>7,v=i&127u;
            const uint64_t row=(uint64_t)token*args.n_head+head0+part*8u+h;
            out4[row*128u+v]=((threadgroup float4 *)of)[i]*dg[part*8u+h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
struct ds4_metal_args_argsort {
    int32_t ne00;
    int32_t ne01;
    int32_t ne02;
    int32_t ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne0;
    int32_t ne1;
    int32_t ne2;
    int32_t ne3;
    int32_t top_k;
    uint32_t causal_start;
    uint32_t causal_ratio;
};
struct ds4_metal_args_argsort_merge {
    int64_t ne00;
    int64_t ne01;
    int64_t ne02;
    int64_t ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne0;
    int32_t ne1;
    int32_t ne2;
    int32_t ne3;
    int32_t top_k;
    int32_t len;
    uint32_t causal_start;
    uint32_t causal_ratio;
    uint32_t block_width;
    uint32_t block_top_k;
};
typedef void (argsort_t)(
        constant ds4_metal_args_argsort & args,
        device const char * src0,
        device int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]);
template<ds4_sort_order order, bool causal = false, bool shuffle = false>
kernel void kernel_argsort_f32_i32(
        constant ds4_metal_args_argsort & args,
        device const char * src0,
        device int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    const int col = tpitg[0];
    const int ib = tgpig[0] / args.ne01;
    const int i00 = ib*ntg.x;
    const int i01 = tgpig[0] % args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];
    const int width = causal ? min(args.ne00,
        int((args.causal_start + uint(i01) + 1u) / args.causal_ratio)) : args.ne00;
    if (i00 >= width) return;
    const int work_width = causal ?
        ((width - 1) / ntg.x) * args.top_k + min((width - 1) % ntg.x + 1, args.top_k) : args.ne0;
    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);
    shmem_i32[col] = i00 + col;
    threadgroup float * shmem_f32 = (threadgroup float *) (shmem_i32 + ntg.x);
    if (i00 + col < width) {
        shmem_f32[col] = src0_row[i00 + col];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int reg_idx = i00 + col;
    float reg_value = reg_idx < width ? shmem_f32[col] : 0.0f;
    for (int k = 2; k <= ntg.x; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            if (shuffle && j < 32) {
                if (k > 32 && j == 16) {
                    reg_idx = shmem_i32[col];
                    reg_value = reg_idx < width ? shmem_f32[reg_idx - i00] : 0.0f;
                }
                const int other = simd_shuffle_xor(reg_idx, j);
                const float value = simd_shuffle_xor(reg_value, j);
                const bool first = ((col & k) == 0) == ((col & j) == 0);
                const bool exchange = first ?
                    (reg_idx >= width || (other < width && (order == DS4_SORT_ORDER_ASC ?
                        reg_value > value : reg_value < value))) :
                    (other >= width || (reg_idx < width && (order == DS4_SORT_ORDER_ASC ?
                        reg_value < value : reg_value > value)));
                if (exchange) { reg_idx = other; reg_value = value; }
                continue;
            }
            int ixj = col ^ j;
            if (ixj > col) {
                if ((col & k) == 0) {
                    if (shmem_i32[col] >= width ||
                       (shmem_i32[ixj] < width && (order == DS4_SORT_ORDER_ASC ?
                            shmem_f32[shmem_i32[col] - i00] > shmem_f32[shmem_i32[ixj] - i00] :
                            shmem_f32[shmem_i32[col] - i00] < shmem_f32[shmem_i32[ixj] - i00]))
                    ) {
                        { auto tmp = (shmem_i32[col]); (shmem_i32[col]) = (shmem_i32[ixj]); (shmem_i32[ixj]) = tmp; };
                    }
                } else {
                    if (shmem_i32[ixj] >= width ||
                       (shmem_i32[col] < width && (order == DS4_SORT_ORDER_ASC ?
                            shmem_f32[shmem_i32[col] - i00] < shmem_f32[shmem_i32[ixj] - i00] :
                            shmem_f32[shmem_i32[col] - i00] > shmem_f32[shmem_i32[ixj] - i00]))
                    ) {
                        { auto tmp = (shmem_i32[col]); (shmem_i32[col]) = (shmem_i32[ixj]); (shmem_i32[ixj]) = tmp; };
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (shuffle && k >= 32) {
            shmem_i32[col] = reg_idx;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const int64_t i0 = ib*args.top_k;
    if (i0 + col < work_width && col < args.top_k) {
        dst += i0 + args.ne0*i01 + args.ne0*args.ne1*i02 + args.ne0*args.ne1*args.ne2*i03;
        dst[col] = shuffle ? reg_idx : shmem_i32[col];
    }
}
template [[host_name("kernel_argsort_f32_i32_desc_shuffle")]] kernel argsort_t kernel_argsort_f32_i32<DS4_SORT_ORDER_DESC, false, true>;
typedef void (argsort_merge_t)(
        constant ds4_metal_args_argsort_merge & args,
        device const char * src0,
        device const int32_t * tmp,
        device int32_t * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]);
struct ds4_metal_args_cpy {
    int64_t nk0;
    int64_t ne00;
    int64_t ne01;
    int64_t ne02;
    int64_t ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int64_t ne0;
    int64_t ne1;
    int64_t ne2;
    int64_t ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
};
template<typename T0, typename T1>
kernel void kernel_cpy_t_t(
        constant ds4_metal_args_cpy & args,
        device const char * src0,
        device char * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig[2];
    const int i02 = tgpig[1];
    const int i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tiitg/ntg[0];
    const int iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;
    const int64_t n = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00;
    const int64_t i3 = n/(args.ne2*args.ne1*args.ne0);
    const int64_t i2 = (n - i3*args.ne2*args.ne1*args.ne0)/(args.ne1*args.ne0);
    const int64_t i1 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0)/args.ne0;
    const int64_t i0 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0 - i1*args.ne0);
    device T1 * dst_data = (device T1 *) (dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0);
    for (int64_t i00 = iw0*ntg[0] + tiitg%ntg[0]; i00 < args.ne00; ) {
        device const T0 * src = (device T0 *)(src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + i00*args.nb00);
        dst_data[i00] = (T1) src[0];
        break;
    }
}
typedef decltype(kernel_cpy_t_t<float, float>) kernel_cpy_t;
kernel void kernel_cpy_contig_f32_f16_4(
        constant uint & n,
        device const float * src,
        device half * dst,
        uint gid [[thread_position_in_grid]]) {
    const uint i = gid * 4u;
    if (i >= n) {
        return;
    }
    const uint remaining = n - i;
    if (remaining >= 4u) {
        const float4 value = float4(((device const packed_float4 *)src)[gid]);
        ((device packed_half4 *)dst)[gid] = packed_half4(half4(value));
        return;
    }
    for (uint lane = 0; lane < remaining; ++lane) {
        dst[i + lane] = half(src[i + lane]);
    }
}
kernel void kernel_cpy_contig_f16_f16_bits_4(
        constant uint & n,
        device const ushort * src,
        device ushort * dst,
        uint gid [[thread_position_in_grid]]) {
    const uint i = gid * 4u;
    if (i >= n) {
        return;
    }
    const uint remaining = n - i;
    if (remaining >= 4u) {
        ((device packed_ushort4 *)dst)[gid] = ((device const packed_ushort4 *)src)[gid];
        return;
    }
    for (uint lane = 0; lane < remaining; ++lane) {
        dst[i + lane] = src[i + lane];
    }
}
struct ds4_metal_args_get_rows {
    int32_t ne00t;
    int32_t ne00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne10;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
};
template<typename T0, typename T>
kernel void kernel_get_rows_f(
        constant ds4_metal_args_get_rows & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int32_t iw0 = tgpig.x/args.ne10;
    const int32_t i10 = tgpig.x%args.ne10;
    const int32_t i11 = tgpig.y;
    const int32_t i12 = tgpig.z;
    const int32_t r = ((const device int32_t *) (src1 + i12*args.nb12 + i11*args.nb11 + i10*args.nb10))[0];
    const int32_t i02 = i11;
    const int32_t i03 = i12;
    auto psrc = (const device T0 *) (src0 + i03*args.nb03 + i02*args.nb02 + r*args.nb01);
    auto pdst = ( device T *) (dst + i12*args.nb3 + i11*args.nb2 + i10*args.nb1);
    for (int ind = iw0*ntg.x + tiitg; ind < args.ne00t;) {
        pdst[ind] = psrc[ind];
        break;
    }
}
typedef decltype(kernel_get_rows_f<float, float>) get_rows_f_t;
struct ds4_metal_args_sum_rows {
    int64_t ne00;
    int64_t ne01;
    int64_t ne02;
    int64_t ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int64_t ne0;
    int64_t ne1;
    int64_t ne2;
    int64_t ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
};
static inline float sum(float x) {
    return x;
}
static inline float sum(float4 x) {
    return x[0] + x[1] + x[2] + x[3];
}
constant short FC_sum_rows_op [[function_constant(1400 + 0)]];
template <typename T0, typename T>
kernel void kernel_sum_rows_impl(
        constant ds4_metal_args_sum_rows & args,
        device const char * src0,
        device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;
    threadgroup T0 * shmem_t = (threadgroup T0 *) shmem;
    if (sgitg == 0) {
        shmem_t[tiisg] = 0.0f;
    }
    device const T0 * src_row = (device const T0 *) (src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03);
    device T * dst_row = (device T *) (dst + i1*args.nb1 + i2*args.nb2 + i3*args.nb3);
    T0 sumf = T0(0.0f);
    for (int64_t i0 = tpitg.x; i0 < args.ne00; i0 += ntg.x) {
        sumf += src_row[i0];
    }
    sumf = simd_sum(sumf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shmem_t[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = shmem_t[tiisg];
    sumf = simd_sum(sumf);
    if (tpitg.x == 0) {
        if (FC_sum_rows_op == 11) {
            if (is_same<float4, T0>::value) {
                dst_row[0] = sum(sumf) / (4*args.ne00);
            } else {
                dst_row[0] = sum(sumf) / args.ne00;
            }
        } else {
            dst_row[0] = sum(sumf);
        }
    }
}
typedef decltype(kernel_sum_rows_impl<float, float>) kernel_sum_rows_t;
struct ds4_metal_args_soft_max {
    int32_t ne00;
    int32_t ne01;
    int32_t ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne11;
    int32_t ne12;
    int32_t ne13;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float scale;
    float max_bias;
    float m0;
    float m1;
    int32_t n_head_log2;
};
template<typename T>
kernel void kernel_soft_max(
        constant ds4_metal_args_soft_max & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device char * dst,
        threadgroup float * buf [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint sgitg[[simdgroup_index_in_threadgroup]],
        uint tiisg[[thread_index_in_simdgroup]],
        uint3 tptg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig.z;
    const int32_t i02 = tgpig.y;
    const int32_t i01 = tgpig.x;
    const int32_t i13 = i03%args.ne13;
    const int32_t i12 = i02%args.ne12;
    const int32_t i11 = i01;
    device const float * psrc0 = (device const float *) (src0 + i01*args.nb01 + i02*args.nb02 + i03*args.nb03);
    device const T * pmask = src1 != src0 ? (device const T * ) (src1 + i11*args.nb11 + i12*args.nb12 + i13*args.nb13) : nullptr;
    device const float * psrc2 = src2 != src0 ? (device const float *) (src2) : nullptr;
    device float * pdst = (device float *) (dst + i01*args.nb1 + i02*args.nb2 + i03*args.nb3);
    float slope = 1.0f;
    if (args.max_bias > 0.0f) {
        const int32_t h = i02;
        const float base = h < args.n_head_log2 ? args.m0 : args.m1;
        const int exp = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;
        slope = pow(base, exp);
    }
    float lmax = psrc2 ? psrc2[i02] : -INFINITY;
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += tptg.x) {
        lmax = ((lmax) > (psrc0[i00]*args.scale + (pmask ? slope*pmask[i00] : 0.0f)) ? (lmax) : (psrc0[i00]*args.scale + (pmask ? slope*pmask[i00] : 0.0f)));
    }
    float max_val = simd_max(lmax);
    if (tptg.x > 32) {
        if (sgitg == 0) {
            buf[tiisg] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            buf[sgitg] = max_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        max_val = buf[tiisg];
        max_val = simd_max(max_val);
    }
    float lsum = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += tptg.x) {
        const float exp_psrc0 = exp((psrc0[i00]*args.scale + (pmask ? slope*pmask[i00] : 0.0f)) - max_val);
        lsum += exp_psrc0;
        pdst[i00] = exp_psrc0;
    }
    threadgroup_barrier(mem_flags::mem_none);
    float sum = simd_sum(lsum);
    if (tptg.x > 32) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            buf[sgitg] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = buf[tiisg];
        sum = simd_sum(sum);
    }
    if (psrc2) {
        sum += exp(psrc2[i02] - max_val);
    }
    const float inv_sum = 1.0f/sum;
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += tptg.x) {
        pdst[i00] *= inv_sum;
    }
}
template<typename T>
kernel void kernel_soft_max_4(
        constant ds4_metal_args_soft_max & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device char * dst,
        threadgroup float * buf [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint sgitg[[simdgroup_index_in_threadgroup]],
        uint tiisg[[thread_index_in_simdgroup]],
        uint3 tptg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig.z;
    const int32_t i02 = tgpig.y;
    const int32_t i01 = tgpig.x;
    const int32_t i13 = i03%args.ne13;
    const int32_t i12 = i02%args.ne12;
    const int32_t i11 = i01;
    device const float4 * psrc4 = (device const float4 *) (src0 + i01*args.nb01 + i02*args.nb02 + i03*args.nb03);
    device const T * pmask = src1 != src0 ? (device const T * ) (src1 + i11*args.nb11 + i12*args.nb12 + i13*args.nb13) : nullptr;
    device const float * psrc2 = src2 != src0 ? (device const float * ) (src2) : nullptr;
    device float4 * pdst4 = (device float4 *) (dst + i01*args.nb1 + i02*args.nb2 + i03*args.nb3);
    float slope = 1.0f;
    if (args.max_bias > 0.0f) {
        const int32_t h = i02;
        const float base = h < args.n_head_log2 ? args.m0 : args.m1;
        const int exp = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;
        slope = pow(base, exp);
    }
    float4 lmax4 = psrc2 ? psrc2[i02] : -INFINITY;
    for (int i00 = tpitg.x; i00 < args.ne00/4; i00 += tptg.x) {
        lmax4 = fmax(lmax4, psrc4[i00]*args.scale + (float4)((pmask ? slope*pmask[i00] : 0.0f)));
    }
    const float lmax = ((((lmax4[0]) > (lmax4[1]) ? (lmax4[0]) : (lmax4[1]))) > (((lmax4[2]) > (lmax4[3]) ? (lmax4[2]) : (lmax4[3]))) ? (((lmax4[0]) > (lmax4[1]) ? (lmax4[0]) : (lmax4[1]))) : (((lmax4[2]) > (lmax4[3]) ? (lmax4[2]) : (lmax4[3]))));
    float max_val = simd_max(lmax);
    if (tptg.x > 32) {
        if (sgitg == 0) {
            buf[tiisg] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            buf[sgitg] = max_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        max_val = buf[tiisg];
        max_val = simd_max(max_val);
    }
    float4 lsum4 = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00/4; i00 += tptg.x) {
        const float4 exp_psrc4 = exp((psrc4[i00]*args.scale + (float4)((pmask ? slope*pmask[i00] : 0.0f))) - max_val);
        lsum4 += exp_psrc4;
        pdst4[i00] = exp_psrc4;
    }
    const float lsum = lsum4[0] + lsum4[1] + lsum4[2] + lsum4[3];
    threadgroup_barrier(mem_flags::mem_none);
    float sum = simd_sum(lsum);
    if (tptg.x > 32) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            buf[sgitg] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = buf[tiisg];
        sum = simd_sum(sum);
    }
    if (psrc2) {
        sum += exp(psrc2[i02] - max_val);
    }
    const float inv_sum = 1.0f/sum;
    for (int i00 = tpitg.x; i00 < args.ne00/4; i00 += tptg.x) {
        pdst4[i00] *= inv_sum;
    }
}
typedef decltype(kernel_soft_max<float>) kernel_soft_max_t;
typedef decltype(kernel_soft_max_4<float4>) kernel_soft_max_4_t;
struct ds4_metal_args_repeat {
    int32_t ne00;
    int32_t ne01;
    int32_t ne02;
    int32_t ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne0;
    int32_t ne1;
    int32_t ne2;
    int32_t ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
};
template<typename T>
kernel void kernel_repeat(
        constant ds4_metal_args_repeat & args,
        device const char * src0,
        device char * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;
    const int i03 = i3%args.ne03;
    const int i02 = i2%args.ne02;
    const int i01 = i1%args.ne01;
    device const char * src0_ptr = src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01;
    device char * dst_ptr = dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1;
    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        const int i00 = i0%args.ne00;
        *((device T *)(dst_ptr + i0*args.nb0)) = *((device T *)(src0_ptr + i00*args.nb00));
    }
}
typedef decltype(kernel_repeat<float>) kernel_repeat_t;
struct ds4_metal_args_glu {
    int32_t ne00;
    uint64_t nb01;
    int32_t ne10;
    uint64_t nb11;
    int32_t ne0;
    uint64_t nb1;
    int32_t i00;
    int32_t i10;
    float alpha;
    float limit;
};
kernel void kernel_swiglu_flat_f32_hx(
        constant ds4_metal_args_glu & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        device half * dsth,
        uint i [[thread_position_in_grid]]) {
    if (i >= (uint)args.ne0) return;
    device const float * src0_f32 = (device const float *) src0 + args.i00;
    device const float * src1_f32 = (device const float *) src1 + args.i10;
    device float * dst_f32 = (device float *) dst;
    float x0 = src0_f32[i];
    float x1 = src1_f32[i];
    if (args.limit > 1.0e-6f) {
        x0 = min(x0, args.limit);
        x1 = clamp(x1, -args.limit, args.limit);
    }
    const float silu = x0 / (1.0f + exp(-x0));
    const float v = silu*x1*args.alpha;
    dst_f32[i] = v;
    dsth[i] = half(clamp(v, -65504.0f, 65504.0f));
}
struct ds4_metal_args_norm {
    int32_t ne00;
    int32_t ne00_t;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float eps;
    int32_t nef1[3];
    int32_t nef2[3];
    int32_t nef3[3];
    uint64_t nbf1[3];
    uint64_t nbf2[3];
    uint64_t nbf3[3];
};
template <typename T, short F>
kernel void kernel_rms_norm_fuse_impl(
        constant ds4_metal_args_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }
    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;
    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);
    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);
    float sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);
    const float mean = sumf/args.ne00;
    const float scale = 1.0f/sqrt(mean + args.eps);
    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = (x[i00]*scale);
        }
        if (F == 2) {
            y[i00] = (x[i00]*scale)*f0[i00];
        }
        if (F == 4) {
            uint4 bits = as_type<uint4>((float4)((x[i00]*scale)*f0[i00]));
            const bool4 fin = (bits & 0x7f800000u) != 0x7f800000u;
            bits += select(uint4(0), 0 ? uint4(0) : (uint4(0x7fffu) + ((bits >> 16u) & 1u)), fin);
            y[i00] = (T)as_type<float4>(bits & 0xffff0000u);
        }
        if (F == 3) {
            y[i00] = (x[i00]*scale)*f0[i00] + f1[i00];
        }
    }
}
typedef decltype(kernel_rms_norm_fuse_impl<float4, 1>) kernel_rms_norm_fuse_t;
template [[host_name("kernel_rms_norm_f32_4")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_rms_norm_mul_f32_4_b")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 4>;
kernel void kernel_rms_norm_mul_f32_4_hx(
        constant ds4_metal_args_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device char * dst,
        device half4 * dsth,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }
    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;
    device const float4 * x = (device const float4 *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);
    device const float4 * f0 = (device const float4 *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    float sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);
    const float mean = sumf/args.ne00;
    const float scale = 1.0f/sqrt(mean + args.eps);
    device float4 * y = (device float4 *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    device half4 * yh = dsth + (ulong)i01 * (ulong)args.ne00_t;
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        const float4 v = (x[i00]*scale)*f0[i00];
        y[i00] = v;
        yh[i00] = half4(clamp(v, -65504.0f, 65504.0f));
    }
}
struct ds4_metal_args_bin {
    int32_t ne00;
    int32_t ne01;
    int32_t ne02;
    int32_t ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne10;
    int32_t ne11;
    int32_t ne12;
    int32_t ne13;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t ne0;
    int32_t ne1;
    int32_t ne2;
    int32_t ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    uint64_t offs;
    uint64_t o1[8];
};
struct ds4_metal_args_add3 {
    uint32_t n;
};
constant short FC_bin_op [[function_constant(1300 + 0)]];
constant short FC_bin_f [[function_constant(1300 + 1)]];
constant bool FC_bin_rb [[function_constant(1300 + 2)]];
constant bool FC_bin_cb [[function_constant(1300 + 3)]];
template <typename T0, typename T1, typename T>
kernel void kernel_bin_fuse_impl(
        constant ds4_metal_args_bin & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    if (FC_bin_rb) {
        const uint i0 = tgpig.y*args.ne00 + tgpig.x;
        const uint i1 = FC_bin_cb ? tgpig.x%args.ne10 : tgpig.x;
        device const T0 * src0_row = (device const T0 *) (src0);
        device T * dst_row = (device T *) (dst);
        if (FC_bin_f == 1) {
            device const T1 * src1_row = (device const T1 *) (src1 + args.o1[0]);
            if (FC_bin_op == 0) {
                dst_row[i0] = src0_row[i0] + src1_row[i1];
            }
            if (FC_bin_op == 1) {
                dst_row[i0] = src0_row[i0] - src1_row[i1];
            }
            if (FC_bin_op == 2) {
                dst_row[i0] = src0_row[i0] * src1_row[i1];
            }
            if (FC_bin_op == 3) {
                dst_row[i0] = src0_row[i0] / src1_row[i1];
            }
        } else {
            T0 res = src0_row[i0];
            if (FC_bin_op == 0) {
#pragma clang loop unroll(full)
                for (short j = 0; j < FC_bin_f; ++j) {
                    res += ((device const T1 *) (src1 + args.o1[j]))[i1];
                }
            }
            if (FC_bin_op == 1) {
#pragma clang loop unroll(full)
                for (short j = 0; j < FC_bin_f; ++j) {
                    res -= ((device const T1 *) (src1 + args.o1[j]))[i1];
                }
            }
            if (FC_bin_op == 2) {
#pragma clang loop unroll(full)
                for (short j = 0; j < FC_bin_f; ++j) {
                    res *= ((device const T1 *) (src1 + args.o1[j]))[i1];
                }
            }
            if (FC_bin_op == 3) {
#pragma clang loop unroll(full)
                for (short j = 0; j < FC_bin_f; ++j) {
                    res /= ((device const T1 *) (src1 + args.o1[j]))[i1];
                }
            }
            dst_row[i0] = res;
        }
    } else {
        const int i03 = tgpig.z;
        const int i02 = tgpig.y;
        const int i01 = tgpig.x;
        if (i01 >= args.ne01) {
            return;
        }
        const int i13 = i03%args.ne13;
        const int i12 = i02%args.ne12;
        const int i11 = i01%args.ne11;
        device const T0 * src0_ptr = (device const T0 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + args.offs);
        device T * dst_ptr = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1 + args.offs);
        if (FC_bin_f == 1) {
            device const T1 * src1_ptr = (device const T1 *) (src1 + args.o1[0] + i13*args.nb13 + i12*args.nb12 + i11*args.nb11);
            for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
                const int i10 = FC_bin_cb ? i0%args.ne10 : i0;
                if (FC_bin_op == 0) {
                    dst_ptr[i0] = src0_ptr[i0] + src1_ptr[i10];
                }
                if (FC_bin_op == 1) {
                    dst_ptr[i0] = src0_ptr[i0] - src1_ptr[i10];
                }
                if (FC_bin_op == 2) {
                    dst_ptr[i0] = src0_ptr[i0] * src1_ptr[i10];
                }
                if (FC_bin_op == 3) {
                    dst_ptr[i0] = src0_ptr[i0] / src1_ptr[i10];
                }
            }
        } else {
            device const T1 * src1_ptr[8];
#pragma clang loop unroll(full)
            for (short j = 0; j < FC_bin_f; ++j) {
                src1_ptr[j] = (device const T1 *) (src1 + args.o1[j] + i13*args.nb13 + i12*args.nb12 + i11*args.nb11);
            }
            for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
                const int i10 = FC_bin_cb ? i0%args.ne10 : i0;
                T res = src0_ptr[i0];
                if (FC_bin_op == 0) {
#pragma clang loop unroll(full)
                    for (short j = 0; j < FC_bin_f; ++j) {
                        res += src1_ptr[j][i10];
                    }
                }
                if (FC_bin_op == 1) {
#pragma clang loop unroll(full)
                    for (short j = 0; j < FC_bin_f; ++j) {
                        res -= src1_ptr[j][i10];
                    }
                }
                if (FC_bin_op == 2) {
#pragma clang loop unroll(full)
                    for (short j = 0; j < FC_bin_f; ++j) {
                        res *= src1_ptr[j][i10];
                    }
                }
                if (FC_bin_op == 3) {
#pragma clang loop unroll(full)
                    for (short j = 0; j < FC_bin_f; ++j) {
                        res /= src1_ptr[j][i10];
                    }
                }
                dst_ptr[i0] = res;
            }
        }
    }
}
typedef decltype(kernel_bin_fuse_impl<float, float, float>) kernel_bin_fuse_t;
inline float4 radius_bf(float4 v){
    const uint4 x=as_type<uint4>(v);
    return as_type<float4>((x+0x7fffu+((x>>16)&1u))&0xffff0000u);
}
struct ds4_metal_args_set_rows {
    int32_t nk0;
    int32_t ne01;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne11;
    int32_t ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
};
template<typename T, typename TI>
kernel void kernel_set_rows_f(
        constant ds4_metal_args_set_rows & args,
        device const char * src0,
        device const char * src1,
        device float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint tiitg[[thread_index_in_threadgroup]],
        uint3 tptg [[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig.z;
    const int32_t i02 = tgpig.y;
    const int32_t i12 = i03%args.ne12;
    const int32_t i11 = i02%args.ne11;
    const int32_t i01 = tgpig.x*tptg.y + tiitg/tptg.x;
    if (i01 >= args.ne01) {
        return;
    }
    const int32_t i10 = i01;
    const TI i1 = ((const device TI *) (src1 + i10*args.nb10 + i11*args.nb11 + i12*args.nb12))[0];
          device T * dst_row = ( device T *) ((device char *) dst + i1*args.nb1 + i02*args.nb2 + i03*args.nb3);
    const device float * src_row = (const device float *) ( src0 + i01*args.nb01 + i02*args.nb02 + i03*args.nb03);
    for (int ind = tiitg%tptg.x; ind < args.nk0; ind += tptg.x) {
        dst_row[ind] = (T) src_row[ind];
    }
}
typedef decltype(kernel_set_rows_f<float, int64_t>) set_rows_f_t;
constant bool qwen4_expert_addresses [[function_constant(906)]];
static inline device const char *qwen4_expert_base(device const char *base,
                                                  uint expert, uint64_t bytes) {
    if (is_function_constant_defined(qwen4_expert_addresses) && qwen4_expert_addresses) {
        return (device const char *)((device const uint64_t *)base)[expert];
    }
    return base + (uint64_t)expert * bytes;
}
struct ds4_metal_args_qwen4_moe_mm {
    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t n_out;
    uint32_t in_dim;
    uint32_t out_rows;
    uint32_t weight_type;
    uint32_t row_bytes;
    uint32_t list_cap;
    uint64_t expert_bytes;
    uint32_t n_expert;
    uint32_t tiles_per_launch;
    uint32_t tail_base;
    uint32_t expert_major;
    uint32_t n_active_expert;
    uint32_t active_expert[512];
};
static inline uint qwen4_moe_mm_expert(constant ds4_metal_args_qwen4_moe_mm &args, uint grid_expert) {
    if (!args.n_active_expert) return grid_expert;
    return grid_expert < args.n_active_expert ? args.active_expert[grid_expert] : args.n_expert;
}
static inline uint2 qwen4_moe_mm_block(constant ds4_metal_args_qwen4_moe_mm & args, uint3 tgpig) {
    if (!args.expert_major) return uint2(tgpig.x, tgpig.z);
    const uint n_rb = (args.out_rows + 31u) / 32u;
    return uint2(tgpig.x % n_rb, tgpig.x / n_rb);
}
constant uint qwen4_moe_weight_type [[function_constant(900)]];
constant uint qwen4_moe_tail_base [[function_constant(905)]];
template <typename D>
static inline void qwen4_mm_stage8(device const char *row, uint b, uint q, uint type, threadgroup D *dst) {
    if (type == 2) {
        device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 18);
        const float d = (float)(*(device const half *)blk);
        device const uchar *qs = blk + 2 + (q & 1u) * 8;
        const bool hi = q >= 2;
        for (uint i = 0; i < 8; i++) {
            const uint nib = hi ? (qs[i] >> 4) : (qs[i] & 0xFu);
            dst[i] = (D)(d * ((float)nib - 8.0f));
        }
        return;
    }
    if (type == 12) {
        const uint sb = b / 8, group = b % 8, l = q * 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 144);
        const float d = (float)(*(device const half *)blk);
        const float dmin = (float)(*(device const half *)(blk + 2));
        device const uchar *sc = blk + 4;
        uint s, mn;
        if (group < 4) { s = sc[group] & 63u; mn = sc[group + 4] & 63u; }
        else { s = (sc[group + 4] & 0xFu) | ((sc[group - 4] & 0xC0u) >> 2); mn = (sc[group + 4] >> 4) | ((sc[group] & 0xC0u) >> 2); }
        const float ds = d * (float)s, dm = dmin * (float)mn;
        device const uchar *qs = blk + 16 + (group >> 1) * 32 + l;
        const uint shift = (group & 1u) * 4u;
        for (uint i = 0; i < 8; i++) dst[i] = (D)(ds * (float)((qs[i] >> shift) & 0xFu) - dm);
        return;
    }
    if (type == 10) {
        const uint sb = b / 8, group = (b % 8) * 2 + q / 2, l = (q % 2) * 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 84);
        const float d = (float)(*(device const half *)(blk + 80));
        const float dmin = (float)(*(device const half *)(blk + 82));
        const uint sc = blk[group];
        const float ds = d * (float)(sc & 0xFu), dm = dmin * (float)(sc >> 4);
        device const uchar *qs = blk + 16 + 32u * (group / 8u) + 16u * (group & 1u) + l;
        const uint shift = ((group / 2u) & 3u) * 2u;
        for (uint i = 0; i < 8; i++) dst[i] = (D)(ds * (float)((qs[i] >> shift) & 3u) - dm);
        return;
    }
    if (type == 16) {
        const uint sb = b / 8, ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 66);
        const float d = (float)(*(device const half *)blk);
        device const ushort *q2 = (device const ushort *)(blk + 2) + 4 * ib32;
        const uint aux_g = (uint)q2[0] | ((uint)q2[1] << 16);
        const uint aux_s = (uint)q2[2] | ((uint)q2[3] << 16);
        const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
        constant const uchar *grid = (constant const uchar *)(ds4_metal_iq2xxs_grid + ((aux_g >> (8 * q)) & 0xFFu));
        const uint signs = ds4_metal_ksigns_iq2xs[(aux_s >> (7 * q)) & 127u];
        for (uint i = 0; i < 8; i++) dst[i] = (D)(dl * (float)grid[i] * ((signs >> i) & 1u ? -1.0f : 1.0f));
        return;
    }
    if (type == 8) {
        device const char *blk = row + (uint64_t)b * 34;
        const float d = (float)(*(device const half *)blk);
        const packed_char4 q0 = *(device const packed_char4 *)(blk + 2 + q * 8);
        const packed_char4 q1 = *(device const packed_char4 *)(blk + 6 + q * 8);
        dst[0] = (D)(d * (float)q0.x); dst[1] = (D)(d * (float)q0.y); dst[2] = (D)(d * (float)q0.z); dst[3] = (D)(d * (float)q0.w);
        dst[4] = (D)(d * (float)q1.x); dst[5] = (D)(d * (float)q1.y); dst[6] = (D)(d * (float)q1.z); dst[7] = (D)(d * (float)q1.w);
    } else {
        device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 17);
        const float d = ds4_metal_e8m0_to_f32(blk[0]);
        const uint base = (q & 1u) * 8;
        const bool hi = q >= 2;
        for (uint i = 0; i < 8; i++) {
            const uint byte = blk[1 + base + i];
            dst[i] = (D)(d * ds4_metal_mxfp4_values[hi ? (byte >> 4) : (byte & 0xfu)]);
        }
    }
}
template <typename D>
static inline void qwen4_mm_stage16(device const char *row, uint b, uint q0, uint type, threadgroup D *dst) {
    if (type == 12) {
        const uint sb = b / 8, group = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 144);
        const float d = (float)(*(device const half *)blk);
        const float dmin = (float)(*(device const half *)(blk + 2));
        device const uchar *sc = blk + 4;
        uint s, mn;
        if (group < 4) { s = sc[group] & 63u; mn = sc[group + 4] & 63u; }
        else { s = (sc[group + 4] & 0xFu) | ((sc[group - 4] & 0xC0u) >> 2); mn = (sc[group + 4] >> 4) | ((sc[group] & 0xC0u) >> 2); }
        const float ds = d * (float)s, dm = dmin * (float)mn;
        const uint4 v = *(device const uint4 *)(blk + 16 + (group >> 1) * 32 + q0 * 8);
        const uint shift = (group & 1u) * 4u;
        for (uint i = 0; i < 16; i++) dst[i] = (D)(ds * (float)((v[i >> 2] >> (8u * (i & 3u) + shift)) & 0xFu) - dm);
        return;
    }
    if (type == 10) {
        const uint sb = b / 8, group = (b % 8) * 2 + q0 / 2;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 84);
        const float d = (float)(*(device const half *)(blk + 80));
        const float dmin = (float)(*(device const half *)(blk + 82));
        const uint sc = blk[group];
        const float ds = d * (float)(sc & 0xFu), dm = dmin * (float)(sc >> 4);
        device const uint *qs = (device const uint *)(blk + 16 + 32u * (group / 8u) + 16u * (group & 1u));
        const uint shift = ((group / 2u) & 3u) * 2u;
        for (uint i = 0; i < 16; i++) dst[i] = (D)(ds * (float)((qs[i >> 2] >> (8u * (i & 3u) + shift)) & 3u) - dm);
        return;
    }
    if (type == 16) {
        const uint sb = b / 8, ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 66);
        const float d = (float)(*(device const half *)blk);
        const packed_ushort4 header = *(device const packed_ushort4 *)(blk + 2 + 8 * ib32);
        const uint aux_g = (uint)header.x | ((uint)header.y << 16);
        const uint aux_s = (uint)header.z | ((uint)header.w << 16);
        const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
        const uint grid_pair = aux_g >> (8 * q0);
        const uint sign_pair = aux_s >> (7 * q0);

#pragma unroll

        for (uint h = 0; h < 2; h++) {
            const uint code = (grid_pair >> (8 * h)) & 0xFFu;
            const uint signs = ds4_metal_ksigns_iq2xs[(sign_pair >> (7 * h)) & 127u];
            constant const uchar4 *grid = (constant const uchar4 *)(ds4_metal_iq2xxs_grid + code);
            const uchar4 lo = grid[0], hi = grid[1];

#pragma unroll

            for (uint i = 0; i < 4; i++) dst[h * 8 + i] = (D)(dl * (float)lo[i] * ((signs >> i) & 1u ? -1.0f : 1.0f));

#pragma unroll

            for (uint i = 0; i < 4; i++) dst[h * 8 + 4 + i] = (D)(dl * (float)hi[i] * ((signs >> (i + 4)) & 1u ? -1.0f : 1.0f));
        }
        return;
    }
    if (type == 39) {
        device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 17);
        const float d = ds4_metal_e8m0_to_f32(blk[0]);
        const bool hi = q0 >= 2;

#pragma unroll

        for (uint j = 0; j < 4; j++) {
            const packed_uchar4 codes = *(device const packed_uchar4 *)(blk + 1 + j * 4);

#pragma unroll

            for (uint i = 0; i < 4; i++) {
                const uint byte = codes[i];
                dst[j * 4 + i] = (D)(d * ds4_metal_mxfp4_values[hi ? (byte >> 4) : (byte & 0xfu)]);
            }
        }
        return;
    }
    qwen4_mm_stage8(row, b, q0, type, dst);
    qwen4_mm_stage8(row, b, q0 + 1, type, dst + 8);
}
template <uint NT, typename MID, uint KS>
kernel void kernel_qwen4_moe_mm_down(
        constant ds4_metal_args_qwen4_moe_mm & args,
        device const char *down_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const MID *midv,
        device float *part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint TT = 8 * NT;
    static_assert(KS == 32u || KS == 64u, "supported MoE K staging widths");
    static_assert((KS * TT / 128u) % 4u == 0u, "B staging uses four-value loads");
    const uint2 block = qwen4_moe_mm_block(args, tgpig);
    const uint rb = block.x, e = qwen4_moe_mm_expert(args, tgpig.y);
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    if (!count) return;
    uint work_count = count, work_start = 0;
    if (qwen4_moe_tail_base) {
        const uint remainder = count % qwen4_moe_tail_base;
        const uint tail_tt = remainder <= 8u ? 8u : remainder <= 16u ? 16u : remainder <= 32u ? 32u : 64u;
        if (TT < qwen4_moe_tail_base) {
            if (!remainder || tail_tt != TT) return;
            work_start = count - remainder;
            work_count = remainder;
        } else if (remainder && tail_tt < TT) {
            work_count = count - remainder;
        }
    }
    threadgroup half As[32 * KS];
    threadgroup half Bs[KS * TT];
    threadgroup float Cs[4][64];
    device const char *dbase = qwen4_expert_base(down_base, e, args.expert_bytes);
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * 32;
    const uint nk = args.in_dim / KS;
    for (uint tile = block.y; tile * TT < work_count; tile += args.tiles_per_launch) {
        const uint t0 = work_start + tile * TT;
        const uint n_tile = min((uint)TT, work_count - tile * TT);
        simdgroup_float8x8 C[NT];
        for (uint nt = 0; nt < NT; nt++) C[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint my_tok = tid % TT;
        const int my_pair = my_tok < n_tile ? list[t0 + my_tok] : -1;
        const uint64_t my_row = my_pair >= 0 ?
            ((uint64_t)((uint)my_pair / args.n_slots) * args.n_out + (uint)my_pair % args.n_slots) : 0;
        for (uint kb = 0; kb < nk; kb++) {
            {
                const uint r = tid / 4, q = tid % 4;
                threadgroup half *dd = As + r * KS + q * (KS / 4u);
                if (row0 + r < args.out_rows) {
                    device const char *drow = dbase + (uint64_t)(row0 + r) * args.row_bytes;
                    const uint b = kb * (KS / 32u) + (KS == 64u ? q >> 1u : 0u);
                    const uint quarter0 = KS == 64u ? (q & 1u) * 2u : q;
                    const uint type = qwen4_moe_weight_type ? qwen4_moe_weight_type : args.weight_type;
                    if constexpr (KS == 32u) qwen4_mm_stage8(drow, b, quarter0, type, dd);
                    else qwen4_mm_stage16(drow, b, quarter0, type, dd);
                } else {
                    for (uint i = 0; i < KS / 4u; i++) dd[i] = 0.0h;
                }
            }
            {
                const uint tok = tid % TT, kq = tid / TT;
                constexpr uint K_PER_THREAD = KS * TT / 128;
                device const MID *mr = midv + my_row * args.in_dim + kb * KS + kq * K_PER_THREAD;
                for (uint j = 0; j < K_PER_THREAD; j += 4) {
                    if constexpr (is_same<MID, half>::value) {
                        const half4 v = my_pair >= 0 ? *(device const half4 *)(mr + j) : half4(0.0h);
                        Bs[(kq * K_PER_THREAD + j + 0) * TT + tok] = v.x;
                        Bs[(kq * K_PER_THREAD + j + 1) * TT + tok] = v.y;
                        Bs[(kq * K_PER_THREAD + j + 2) * TT + tok] = v.z;
                        Bs[(kq * K_PER_THREAD + j + 3) * TT + tok] = v.w;
                    } else {
                        const float4 v = my_pair >= 0 ? *(device const float4 *)(mr + j) : float4(0.0f);
                        Bs[(kq * K_PER_THREAD + j + 0) * TT + tok] = (half)v.x;
                        Bs[(kq * K_PER_THREAD + j + 1) * TT + tok] = (half)v.y;
                        Bs[(kq * K_PER_THREAD + j + 2) * TT + tok] = (half)v.z;
                        Bs[(kq * K_PER_THREAD + j + 3) * TT + tok] = (half)v.w;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0; sub < KS / 8; sub++) {
                simdgroup_half8x8 a, b;
                simdgroup_load(a, As + (sgitg * 8) * KS + sub * 8, KS, 0, false);
                for (uint nt = 0; nt < NT; nt++) {
                    simdgroup_load(b, Bs + sub * 8 * TT + nt * 8, TT, 0, false);
                    simdgroup_multiply_accumulate(C[nt], a, b, C[nt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint nt = 0; nt < NT; nt++) {
            simdgroup_store(C[nt], Cs[sgitg], 8, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 4 * 64; idx += 128) {
                const uint sg = idx / 64, el = idx % 64, r = el / 8, tok = nt * 8 + el % 8;
                const uint row = row0 + sg * 8 + r;
                if (tok >= n_tile || row >= args.out_rows) continue;
                const int pair = list[t0 + tok];
                const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
                part[((uint64_t)t * args.n_out + slot) * args.out_rows + row] = Cs[sg][el];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
template [[host_name("kernel_qwen4_moe_mm_down_f16_nt" "1")]] kernel void kernel_qwen4_moe_mm_down<1, half, 64>(constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const half *, device float *, uint3, ushort, ushort);
template [[host_name("kernel_qwen4_moe_mm_down_f16_nt" "2")]] kernel void kernel_qwen4_moe_mm_down<2, half, 64>(constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const half *, device float *, uint3, ushort, ushort);
template [[host_name("kernel_qwen4_moe_mm_down_f16_nt" "4")]] kernel void kernel_qwen4_moe_mm_down<4, half, 64>(constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const half *, device float *, uint3, ushort, ushort);
template [[host_name("kernel_qwen4_moe_mm_down_f16_nt" "8")]] kernel void kernel_qwen4_moe_mm_down<8, half, 64>(constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const half *, device float *, uint3, ushort, ushort);
static inline uint mx(uint w, uint i) { uint x = w ^ (i * 0x9E3779B9u); x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; x ^= x >> 16; return x; }
kernel void llms_router41(device atomic_uint *ticket [[buffer(8)]], constant float &scale [[buffer(0)]], constant uint4 &flags [[buffer(1)]], device const uint *tok [[buffer(7)]],
                          device const float *logits [[buffer(2)]], device const float *bias [[buffer(3)]],
                          device float *probs [[buffer(4)]], device int *selected [[buffer(5)]], device float *weights [[buffer(6)]],
                          uint tid [[thread_position_in_threadgroup]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]],
                          uint row [[threadgroup_position_in_grid]]) {
    logits += row * 384u; probs += row * 384u; selected += row * 6u; weights += row * 6u;
    threadgroup float sv[384]; threadgroup float pv[384]; threadgroup int sel[8];
    if (tid < 96u) {
        const float4 x = ((device const float4 *)logits)[tid];
        const float4 ex = exp(x);
        const float4 em = min(ex, (float4)0.03125f);
        const float4 poly = em*(1.0f - em*(0.5f - em*(1.0f/3.0f - 0.25f*em)));
        const float4 sp = (float4) select(select(log(1 + ex), poly, ex < (float4)0.03125f), x, x > 20);
        float4 p = (float4) sqrt(sp);
        if (flags.y && tok[row] != 0u) {
            const uint4 id = tid * 4u + uint4(1,2,3,4);
            const uint m = flags.y;
            p = select(p, float4(-0x1p60f), (id==(m&511u)) | (id==((m>>9)&511u)) | (id==(m>>18)));
        }
        ((device float4 *)probs)[tid] = p;
        for (uint k = 0; k < 4u; k++) { pv[4u * tid + k] = p[k]; sv[4u * tid + k] = p[k] + bias[4u * tid + k]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float group_max[12];
    threadgroup uint group_id[12];
    float s = sv[tid];
    for (uint k = 0; k < 6; ++k) {
        const float m = simd_max(s);
        const uint i = simd_min(s == m ? tid : 0xffffffffu);
        if (tiisg == 0) { group_max[sgitg] = m; group_id[sgitg] = i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            const float gm = tiisg < 12 ? group_max[tiisg] : -INFINITY;
            const float best = simd_max(gm);
            const uint gi = tiisg < 12 && gm == best ? group_id[tiisg] : 0xffffffffu;
            const uint winner = simd_min(gi);
            if (tiisg == 0) sel[k] = (int)winner;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == (uint)sel[k]) s = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float wq[8]; threadgroup float ssh[1];
    if (sgitg == 0 && tiisg < 6) {
        float w = pv[sel[tiisg]];
        if ((flags.x & 1u) && tiisg == 5) w = 0.0f;
        wq[tiisg] = w;
        const float S = simd_sum(w);
        if (tiisg == 0) ssh[0] = S;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) ssh[0] = clamp(ssh[0], 6.103515625e-5f, INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 6u) wq[tid] = wq[tid] / ssh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((flags.x & 2u) && row+1u==flags.w) {
        if (!tid) {
            float pair=wq[0]+wq[1];
            if (pair>0.f) {
                float mass=pair;
                for(uint k=2;k<6;k++) { mass+=wq[k]; wq[k]=0.f; sel[k]=-1; }
                wq[0]*=mass/pair; wq[1]*=mass/pair;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 6u) { selected[tid] = sel[tid]; weights[tid] = wq[tid] * scale; }
    if (flags.z) {
        uint c=mx(as_type<uint>(pv[tid]),384u*row+tid);
        if (tid<6u) {
            const uint j=384u*flags.w+6u*row+tid;
            c+=mx(as_type<uint>(sel[tid]),j);
            c+=mx(as_type<uint>(weights[tid]),j+6u*flags.w);
        }
        threadgroup uint part[12];
        uint subtotal=simd_sum(c);
        if (!tiisg) part[sgitg]=subtotal;
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        if (tid==0u) {
            uint s=0;
            for (uint i=0;i<12u;i++) s+=part[i];
            device atomic_uint *out=ticket+32u+16u*(flags.z&31u)+2u*row;
            atomic_store_explicit(out+1,s,memory_order_relaxed);
            atomic_store_explicit(out,flags.z,memory_order_relaxed);
        }
    }
}
struct route_args { uint n, used, stride; float scale; };
kernel void llms_draft_route(constant route_args &a [[buffer(0)]], device const float *x [[buffer(1)]], device const float *bias [[buffer(2)]], device int *sel [[buffer(3)]], device float *w [[buffer(4)]],
    threadgroup float *p [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    for (uint i=t;i<a.n;i+=nt) { const float v=x[row*a.n+i]; const float e=exp(-abs(v)); p[i]=sqrt(max(v,0.f)+(e<1.f/32.f ? e*(1.f-e*(.5f-e*(1.f/3.f-.25f*e))) : log(1.f+e))); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t) return;
    int best[8]; float sum=0.f;
    for (uint k=0;k<a.used;k++) { int at=-1; float top=-INFINITY; for (uint i=0;i<a.n;i++) { const float s=p[i]+bias[i]; bool had=false; for (uint q=0;q<k;q++) had=had || best[q]==int(i); if (!had && s>top) { top=s; at=int(i); } } best[k]=at; sum+=p[at]; }
    for (uint k=0;k<a.used;k++) { sel[row*a.stride+k]=best[k]; w[row*a.stride+k]=p[best[k]]/max(sum,1e-12f)*a.scale; }
}
struct q2s_args { int K; int N; int RS; int RB; };
static inline half q2s_sdec(uchar k) { return as_type<half>((ushort)(((ushort)(k & 0x80u) << 8) | ((ushort)(k & 0x7Fu) << 7))) * 4.0h; }
static inline float q2s_dot16(uint w, float4 x0, float4 x1, float4 x2, float4 x3, float nxs) {
    const uint w2 = w >> 8;
    const half2 h0 = as_type<half2>((w & 0x00030003u) | 0x64006400u), h1 = as_type<half2>((w & 0x000C000Cu) | 0x5C005C00u);
    const half2 h2 = as_type<half2>((w & 0x00300030u) | 0x54005400u), h3 = as_type<half2>((w & 0x00C000C0u) | 0x4C004C00u);
    const half2 g0 = as_type<half2>((w2 & 0x00030003u) | 0x64006400u), g1 = as_type<half2>((w2 & 0x000C000Cu) | 0x5C005C00u);
    const half2 g2 = as_type<half2>((w2 & 0x00300030u) | 0x54005400u), g3 = as_type<half2>((w2 & 0x00C000C0u) | 0x4C004C00u);
    return fma((float)g3.y, x3.w, fma((float)g2.y, x3.z, fma((float)g1.y, x3.y, fma((float)g0.y, x3.x,
           fma((float)h3.y, x2.w, fma((float)h2.y, x2.z, fma((float)h1.y, x2.y, fma((float)h0.y, x2.x,
           fma((float)g3.x, x1.w, fma((float)g2.x, x1.z, fma((float)g1.x, x1.y, fma((float)g0.x, x1.x,
           fma((float)h3.x, x0.w, fma((float)h2.x, x0.z, fma((float)h1.x, x0.y, fma((float)h0.x, x0.x, nxs))))))))))))))));
}
kernel void llms_q2s_k3_ix(constant q2s_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]],
                           device const int * ids [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, N = a.N, ng = K / 64; const int r0 = ((int)tg * 4 + (int)sgitg) * 4;
    device const uint * wq[4]; device const uchar * ws[4]; int rid[4];
#pragma clang loop unroll(full)
                                       for (short row = 0; row < 4; ++row) { rid[row] = ids[min(r0 + row, N - 1)]; device const char * rp = src0 + (ulong)rid[row] * (ulong)a.RS; wq[row] = (device const uint *) rp; ws[row] = (device const uchar *) (rp + K / 4); }
    float sumf[3][4] = {};
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ig = ix; ig < ng; ig += 8) {
#pragma clang loop unroll(full)
                                           for (short row = 0; row < 4; ++row) {
            const uint w = wq[row][ig * 4 + il]; const float sc = (float) q2s_sdec(ws[row][ig * 2 + il / 2]);
#pragma clang loop unroll(full)
                                       for (short c = 0; c < 3; ++c) {
        device const float * y = x + c * K + ig * 64 + il * 16;
        const float4 x0 = *((device const float4 *) (y)), x1 = *((device const float4 *) (y + 4)), x2 = *((device const float4 *) (y + 8)), x3 = *((device const float4 *) (y + 12));
        const float4 sk = (x0 + x1) + (x2 + x3); const float nxs = -(1025.5f * sk.x + 257.5f * sk.y + 65.5f * sk.z + 17.5f * sk.w);
            const float d = q2s_dot16(w, x0, x1, x2, x3, nxs);
            sumf[c][row] = fma(d, sc, sumf[c][row]);
            }
        }
    }
#pragma clang loop unroll(full)
                                       for (short c = 0; c < 3; ++c)
#pragma clang loop unroll(full)
                                                                                                            for (short row = 0; row < 4; ++row) { const float tot = simd_sum(sumf[c][row]); if (tiisg == 0 && r0 + row < N) dst[c * a.RB + rid[row]] = tot; }
}

static inline half2 centered_pair(uint nibble) {

    return as_type<half2>(0x60006000u|(((nibble&15u)*0x8002u)&0x00060006u))-513.5h;
}
template <int T>
static inline void joint_tiles(constant q2s_args &a,device const uchar *w,
        device const float *x,device float *y,device const int *ids,uint group,ushort lane){
    const int r=((lane&16)>>2)|((lane&6)>>1);
    const int c=((lane&8)>>1)|((lane&1)<<1);
    int t=T*8*group+r, row[T]; device const uchar *base[T];
    simdgroup_float8x8 acc[T];
    #pragma clang loop unroll(full)
    for(int j=0;j<T;j++){
        row[j]=ids[min(t+8*j,a.N-1)];
        base[j]=w+ulong(row[j])*1440;
        acc[j]=make_filled_simdgroup_matrix<float,8>(0.f);
    }
    const int sub=8*(r>>1)+(r&1);
    const device float *xp=x+min(c,4)*5120+sub;
    const device float *yp=x+min(c+1,4)*5120+sub;
    #pragma clang loop unroll(disable)
    for(ushort k=0;k<160;k++){
        ushort bits[T];half scale[T];
        #pragma clang loop unroll(full)
        for(int j=0;j<T;j++){
            bits[j]=((device const ushort *)base[j])[4*k+c/2];
            scale[j]=q2s_sdec(base[j][1280+k]);
        }
        #pragma clang loop unroll(full)
        for(int i=0;i<4;i++){
            simdgroup_half8x8 b;
            b.thread_elements()[0]=half(xp[32*k+2*i]);
            b.thread_elements()[1]=half(yp[32*k+2*i]);
            #pragma clang loop unroll(full)
            for(int j=0;j<T;j++){
                simdgroup_half8x8 a0;
                const half2 h=centered_pair(uint(bits[j])>>(4*i))*scale[j];
                a0.thread_elements()[0]=h.x;a0.thread_elements()[1]=h.y;
                simdgroup_multiply_accumulate(acc[j],a0,b,acc[j]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for(int j=0;j<T;j++)if(t+8*j<a.N&&c<5){
        y[c*a.RB+row[j]]=acc[j].thread_elements()[0];
        if(c<4)y[(c+1)*a.RB+row[j]]=acc[j].thread_elements()[1];
    }
}
kernel void llms_q2s_k5_ix(constant q2s_args &a [[buffer(0)]],device const uchar *w [[buffer(1)]],device const float *x [[buffer(2)]],device float *y [[buffer(3)]],device const int *ids [[buffer(4)]],uint tg [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) {joint_tiles<4>(a,w,x,y,ids,tg*4+sg,lane);}
struct a6args { uint ne0, nei0, nei1, ne02; ulong nbi1, nb1; };
kernel void llms_sum6_add(constant a6args &a [[buffer(0)]], device const ulong *addrs [[buffer(1)]], device const float *partial [[buffer(2)]],
                          device char *dst [[buffer(3)]], device const char *ids [[buffer(4)]], device const float *sh [[buffer(5)]], device float *blk [[buffer(6)]],
                          uint3 gid [[thread_position_in_grid]]) {
    const uint row = gid.x, token = gid.y;
    if (row >= a.ne0 || token >= a.nei1) return;
    device const int *token_ids = (device const int *)(ids + (ulong)token * a.nbi1);
    float s = 0.f;
    for (int slot = 0; slot < (int)a.nei0; slot++) {
        const int e = token_ids[slot];
        if (e < 0 || e >= (int)a.ne02 || e >= 384) continue;
        if (addrs[(uint)e] == 0) continue;
        s += partial[((ulong)token * (ulong)a.nei0 + (ulong)slot) * (ulong)a.ne0 + row];
    }
    ((device float *)(dst + (ulong)token * a.nb1))[row] = s;
    blk[(ulong)token * (ulong)a.ne0 + row] = s + sh[(ulong)token * (ulong)a.ne0 + row];
}
kernel void llms_db_wait(device atomic_uint *flag [[buffer(0)]], device atomic_uint *st [[buffer(1)]], constant uint2 &a [[buffer(2)]], uint t [[thread_position_in_grid]]) {
  if (t != 0u) return; const uint want = a.x, cap = a.y; uint i = 0u;
  for (; i < cap; i++) { const uint v = atomic_load_explicit(flag, memory_order_acquire, mem_flags::mem_device); if ((int)(v - want) >= 0) break; }
  atomic_fetch_add_explicit(&st[0], 1u, memory_order_relaxed); atomic_fetch_add_explicit(&st[1], i, memory_order_relaxed); atomic_fetch_max_explicit(&st[2], i, memory_order_relaxed);
  if (i >= cap) atomic_fetch_add_explicit(&st[3], 1u, memory_order_relaxed); }
kernel void llms_join713(device atomic_uint *flag [[buffer(0)]], device atomic_uint *st [[buffer(1)]], constant uint2 &a [[buffer(2)]], uint t [[thread_position_in_grid]]) {
  if (t != 0u) return; const uint want = a.x, cap = a.y; uint i = 0u;
  for (; i < cap; i++) { const uint v = atomic_load_explicit(flag, memory_order_acquire, mem_flags::mem_device); if ((int)(v - want) >= 0) break; }
  atomic_fetch_add_explicit(&st[4], 1u, memory_order_relaxed); atomic_fetch_add_explicit(&st[6], i, memory_order_relaxed); atomic_fetch_add_explicit(&st[5], uint(i > 0), memory_order_relaxed);
  if (i >= cap) atomic_fetch_add_explicit(&st[3], 1u, memory_order_relaxed); }

struct lean_args { uint in, out, rows, groups, share; float scale; };
kernel void lean(constant lean_args &a [[buffer(0)]], device const float *x [[buffer(1)]], device const float *v [[buffer(2)]], device const float *u [[buffer(3)]], device float *y [[buffer(4)]], threadgroup float *part [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint n [[threads_per_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]]) {
    if (row >= a.rows) return; device float *to = y + (ulong)row * a.out;
    for (uint g = 0; g < a.groups; g++) {
        device const float *from = x + ((ulong)row * (a.groups / a.share) + g / a.share) * a.in, *w = v + (ulong)g * a.in;
        float s = 0; for (uint i = t; i < a.in; i += n) s += from[i] * w[i]; part[sg] = simd_sum(s); threadgroup_barrier(mem_flags::mem_threadgroup);
        float all = 0; for (ushort i = 0; i < sgs; i++) all += part[i]; threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = t; i < a.out; i += n) to[i] += a.scale * all * u[(ulong)g * a.out + i];
    }
}
kernel void lean_far(constant lean_args &a [[buffer(0)]], device const float *x [[buffer(1)]], device const float *v [[buffer(2)]], device float *far [[buffer(3)]], threadgroup float *part [[threadgroup(0)]],
        uint2 at [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint2 size [[threads_per_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]]) {
    const uint n = size.x * size.y; device const float *from = x + ((ulong)at.y * (a.groups / a.share) + at.x / a.share) * a.in, *w = v + (ulong)at.x * a.in;
    float s = 0; for (uint i = t; i < a.in; i += n) s += from[i] * w[i]; part[sg] = simd_sum(s); threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!t) { float all = 0; for (ushort i = 0; i < sgs; i++) all += part[i]; far[at.y * 16 + at.x] = all; }
}
kernel void lean_add(constant lean_args &a [[buffer(0)]], device const float *far [[buffer(1)]], device const float *u [[buffer(2)]], device float *y [[buffer(3)]], uint2 i [[thread_position_in_grid]]) {
    float s = 0; for (uint g = 0; g < a.groups; g++) s += far[i.y * 16 + g] * u[(ulong)g * a.out + i.x]; y[(ulong)i.y * a.out + i.x] += s;
}

struct turned_args { uint taught, at; float speed[32]; };
static inline float all_of(float mine, threadgroup float *part, ushort sg, ushort sgs) { part[sg] = simd_sum(mine); threadgroup_barrier(mem_flags::mem_threadgroup); float all = 0; for (ushort i = 0; i < sgs; i++) all += part[i]; return all; }
static inline float4 turned(float4 v, float2 c, float2 s) { return llms_bf16r4(float4(v.x * c.x - v.y * s.x, v.x * s.x + v.y * c.x, v.z * c.y - v.w * s.y, v.z * s.y + v.w * c.y)); }

kernel void mix_next(constant uint &what [[buffer(0)]], device const float4 *block [[buffer(1)]], device const float4 *from [[buffer(2)]], device const float *split [[buffer(3)]], device float4 *to [[buffer(4)]], device float *mixes [[buffer(5)]], device const float4 *weight [[buffer(6)]],
        device float4 *normed [[buffer(7)]], device half4 *normed_half [[buffer(8)]], device const float *far [[buffer(9)]], device const float4 *u [[buffer(10)]], device const int *picked [[buffer(11)]], device const ulong *there [[buffer(12)]], device const float4 *tails [[buffer(13)]], device const float4 *sizes [[buffer(14)]],
        threadgroup float *part [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint n [[threads_per_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]]) {
    block += row * 1280; from += row * 5120; to += row * 5120; device const float *pre = split + row * 24, *post = pre + 4, *comb = pre + 8; far += row * 16; tails += row * 7680;
    bool on[6]; if (what == 2) for (int j = 0; j < 6; j++) { const int e = picked[row * 6 + j]; on[j] = e >= 0 && e < 384 && there[e] != 0; }
    float4 r[4]; float s1 = 0, sf = 0; int m = 0;
    for (uint i = t; i < 1280; i += n, m++) {
        float4 v = block[i], s = 0; if (what == 2) { for (int j = 0; j < 6; j++) if (on[j]) s += tails[j * 1280 + i]; v = s * sizes[2560 + i] + v * sizes[1280 + i]; } else { if (what == 1) for (int j = 0; j < 16; j++) s += far[j] * u[j * 1280 + i]; v = (v + s) * sizes[i] + sizes[3840 + i]; }
        const float4 r0 = from[i], r1 = from[1280 + i], r2 = from[2560 + i], r3 = from[3840 + i]; float4 mix = 0;
        for (int d = 0; d < 4; d++) { float4 a = v * post[d]; a += comb[d] * r0; a += comb[d + 4] * r1; a += comb[d + 8] * r2; a += comb[d + 12] * r3; a = llms_bf16r4(a); to[d * 1280 + i] = a; sf += dot(a, a); mix += a * pre[d]; }
        r[m] = llms_bf16r4(mix); s1 += dot(r[m], r[m]);
    }
    s1 = all_of(s1, part, sg, sgs); threadgroup_barrier(mem_flags::mem_threadgroup); sf = all_of(sf, part, sg, sgs);
    if (!t) mixes[row * 24] = 1.0f / sqrt(sf / 20480 + 9.999999682655225e-21f);
    const float scale = 1.0f / sqrt(s1 / 5120 + 9.999999682655225e-21f); m = 0;
    for (uint i = t; i < 1280; i += n, m++) { const float4 v = llms_bf16r4((r[m] * scale) * weight[i]); normed[row * 1280 + i] = v; normed_half[row * 1280 + i] = half4(clamp(v, -65504.0f, 65504.0f)); }
}

kernel void sum_ready(device const int *picked [[buffer(0)]], device const ulong *there [[buffer(1)]], device const float4 *tails [[buffer(2)]], device const float4 *shared_one [[buffer(3)]], device float4 *block [[buffer(4)]], device const float4 *sizes [[buffer(5)]], uint2 i [[thread_position_in_grid]]) {
    const uint at = i.y * 1280 + i.x; float4 s = 0; for (int j = 0; j < 6; j++) { const int e = picked[i.y * 6 + j]; if (e >= 0 && e < 384 && there[e] != 0) s += tails[(i.y * 6 + j) * 1280 + i.x]; } block[at] = s * sizes[2560 + i.x] + shared_one[at] * sizes[1280 + i.x];
}
kernel void sized(device float4 *block [[buffer(0)]], device const float4 *sizes [[buffer(1)]], uint2 i [[thread_position_in_grid]]) { block[i.y * 1280 + i.x] = block[i.y * 1280 + i.x] * sizes[i.x] + sizes[3840 + i.x]; }

kernel void low_ready(constant uint &taught [[buffer(0)]], device float4 *x [[buffer(1)]], device const float4 *weight [[buffer(2)]], device half4 *h [[buffer(3)]], device const float *far [[buffer(4)]], device const float4 *u [[buffer(5)]], threadgroup float *part [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]]) {
    const uint at = row * 320 + t; float4 v = x[at]; if (taught) v += far[row * 16] * u[t]; const float scale = 1.0f / sqrt(all_of(dot(v, v), part, sg, sgs) / 1280 + 9.999999682655225e-21f);
    v = (v * scale) * weight[t]; x[at] = v; h[at] = half4(clamp(v, -65504.0f, 65504.0f));
}

kernel void keys_ready(constant turned_args &a [[buffer(0)]], device float *kv [[buffer(1)]], device const float *weight [[buffer(2)]], device float *ring [[buffer(3)]], device const float *far [[buffer(4)]], device const float *u [[buffer(5)]], threadgroup float *part [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]]) {
    float v = kv[row * 512 + t]; if (a.taught) v += far[row * 16] * u[t]; const float scale = 1.0f / sqrt(all_of(v * v, part, sg, sgs) / 512 + 9.999999682655225e-21f); v = dsv41_bf16((v * scale) * weight[t]);
    if (t >= 448) { const float w = simd_shuffle(v, ushort(lane ^ 1)), angle = float(a.at + row) * a.speed[(t - 448) / 2], c = precise::cos(angle), s = precise::sin(angle); v = dsv41_bf16(t & 1 ? w * s + v * c : v * c - w * s); }
    const float size = dsv41_pow2_ceil(max(simd_max(abs(v)), 1.0e-4f) * (1.0f / 448.0f)); v = dsv41_bf16(copysign(dsv4_e4m3fn_dequant(abs(v) / size), v) * size);
    kv[row * 512 + t] = v; ring[((a.at + row) & 255) * 512 + t] = v;
}

kernel void query_ready(constant turned_args &a [[buffer(0)]], device float4 *q [[buffer(1)]], device const float *far [[buffer(2)]], device const float4 *u [[buffer(3)]], uint2 i [[thread_position_in_grid]]) {
    const uint at = i.y * 8192 + i.x, e = i.x & 127; if (!a.taught && e < 112) return; float4 v = q[at]; if (a.taught) v += far[i.y * 16] * u[i.x];
    if (e >= 112) { const float2 angle = float(a.at + i.y) * float2(a.speed[2 * e - 224], a.speed[2 * e - 223]); v = turned(v, precise::cos(angle), precise::sin(angle)); } q[at] = v;
}

kernel void heads_ready(constant llms_mqa4_args *u [[buffer(0)]],
    device const float *input [[buffer(1)]],device const float *sinks [[buffer(2)]],
    device float4 *heads [[buffer(3)]],device half4 *halves [[buffer(4)]],
    device const float2 *turns [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],
    ushort t [[thread_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]){
    constant llms_mqa4_args &a=u[g.y];const uint n=a.n_chunk,h=g.x;
    device const float *src=input+(g.y*40*64+h)*516;
    constexpr uint stride=64*516;
    const float sink=sinks[h];
    const float2 s0=lane<n?*((device const float2 *)(src+lane*stride)):float2(-INFINITY,0.f);
    const float2 s1=lane+32u<n?*((device const float2 *)(src+(lane+32u)*stride)):float2(-INFINITY,0.f);
    const float high=max(sink,simd_max(max(s0.x,s1.x)));
    const float2 weight=exp(float2(s0.x,s1.x)-high);
    float denom=exp(sink-high);
    float4 y=0;
    for(ushort i=0;i<min(n,32u);i++){
        const float w=simd_shuffle(weight.x,i);
        denom+=simd_shuffle(s0.y,i)*w;
        y+=w*((device const float4 *)(src+i*stride+4))[t];
    }
    for(ushort i=32;i<n;i++){
        const float w=simd_shuffle(weight.y,ushort(i-32));
        denom+=simd_shuffle(s1.y,ushort(i-32))*w;
        y+=w*((device const float4 *)(src+i*stride+4))[t];
    }
    y/=denom;
    if(t>=112){
        device const float2 *turn=turns+64*a.pad0;
        float2 p=turn[2*t-224],q=turn[2*t-223];
        y=turned(y,float2(p.x,q.x),-float2(p.y,q.y));
    }
    const uint idx=(g.y*64+h)*128+t;
    heads[idx]=y;halves[idx]=half4(clamp(y,-65504.0f,65504.0f));
}

kernel void query_halves(constant turned_args &a [[buffer(0)]], device const float4 *q [[buffer(1)]], device const float *far [[buffer(2)]], device const float4 *u [[buffer(3)]], device half4 *to [[buffer(4)]], uint2 i [[thread_position_in_grid]]) {
    const uint at = i.y * 8192 + i.x, e = i.x & 127; float4 v = q[at]; if (a.taught) v += far[i.y * 16] * u[i.x];
    if (e >= 112) { const float2 angle = float(a.at + i.y) * float2(a.speed[2 * e - 224], a.speed[2 * e - 223]); v = turned(v, precise::cos(angle), precise::sin(angle)); } to[at] = half4(clamp(v, -65504.0f, 65504.0f));
}
kernel void look_halves(constant llms_mqa4_args &a [[buffer(0)]], device const half *q [[buffer(1)]], device const float *raw [[buffer(2)]], device const half *comp [[buffer(3)]], device const int *sel [[buffer(4)]], device half *part [[buffer(5)]], threadgroup half4 *kvs [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint N = a.n_raw + a.n_comp, j0 = tg.x * 16u, j1 = min(N, j0 + 16u), nr = j1 > j0 ? j1 - j0 : 0u; threadgroup half4 *qs = kvs + 16u * 128u;
    for (uint idx = tid; idx < 16u * 128u; idx += 256u) {
        const uint r = idx >> 7, e4 = idx & 127u, j = j0 + min(r, nr - 1u); half4 v;
        if (j < a.n_raw) v = half4(((device const float4 *)(raw + (ulong)((a.raw_start + j) % a.raw_cap) * 512u))[e4]); else { const uint cj = a.has_sel ? (uint)sel[j - a.n_raw] : j - a.n_raw; v = ((device const half4 *)(comp + (ulong)cj * 512u))[e4]; }
        kvs[idx] = v; qs[idx] = ((device const half4 *)(q + (ulong)(tg.y * 16u + r) * 512u))[e4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tb = sg & 3u, hb = tb >> 1, kb = tb & 1u, kh = sg >> 2; simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.f); threadgroup const half *qh = (threadgroup const half *)qs, *kh8 = (threadgroup const half *)kvs;
    for (uint s = 0; s < 32u; s++) { const uint d0 = kh * 256u + s * 8u; simdgroup_half8x8 A, B; simdgroup_load(A, qh + (hb * 8u) * 512u + d0, 512); simdgroup_load(B, kh8 + (kb * 8u) * 512u + d0, 512, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc, A, B, acc); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *sh = (threadgroup float *)qs; simdgroup_store(acc, sh + kh * 256u + (hb * 8u) * 16u + kb * 8u, 16); threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half *ph = (threadgroup half *)(sh + 512u);
    {
        const uint hh = tid >> 4, kk = tid & 15u; const bool ok = kk < nr; const float s = (sh[hh * 16u + kk] + sh[256u + hh * 16u + kk]) * a.scale; float m = ok ? s : -INFINITY;
        m = max(m, simd_shuffle_xor(m, (ushort)1)); m = max(m, simd_shuffle_xor(m, (ushort)2)); m = max(m, simd_shuffle_xor(m, (ushort)4)); m = max(m, simd_shuffle_xor(m, (ushort)8));
        const float p = ok ? exp(s - m) : 0.f; float l = p; l += simd_shuffle_xor(l, (ushort)1); l += simd_shuffle_xor(l, (ushort)2); l += simd_shuffle_xor(l, (ushort)4); l += simd_shuffle_xor(l, (ushort)8);
        ph[hh * 16u + kk] = half(p); if (kk == 0u) { device float *pp = (device float *)(part + ((ulong)tg.x * a.n_head + tg.y * 16u + hh) * 516u); pp[0] = nr ? m : -INFINITY; pp[1] = l; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hb2 = sg & 1u, db0 = (sg >> 1) * 16u; simdgroup_half8x8 P0, P1; simdgroup_load(P0, ph + (hb2 * 8u) * 16u, 16); simdgroup_load(P1, ph + (hb2 * 8u) * 16u + 8u, 16);
    for (uint db = 0; db < 16u; db++) {
        const uint d = (db0 + db) * 8u; simdgroup_half8x8 V0, V1, O = make_filled_simdgroup_matrix<half, 8>(0.h); simdgroup_load(V0, kh8 + d, 512); simdgroup_load(V1, kh8 + 8u * 512u + d, 512);
        simdgroup_multiply_accumulate(O, P0, V0, O); simdgroup_multiply_accumulate(O, P1, V1, O); simdgroup_store(O, part + ((ulong)tg.x * a.n_head + tg.y * 16u + hb2 * 8u) * 516u + 4u + d, 516);
    }
}
kernel void heads_halves(constant llms_mqa4_args &a [[buffer(0)]], device const half *part [[buffer(1)]], device const float *sinks [[buffer(2)]], device float4 *heads [[buffer(3)]], device half4 *heads_half [[buffer(4)]], device const float2 *turn [[buffer(5)]],
        uint h [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    threadgroup float most[4], maximum, weights[128], whole; const uint n = a.n_chunk, sg = t >> 5; const float sink = sinks[h], own = t < n ? *(device const float *)(part + ((ulong)t * a.n_head + h) * 516) : -INFINITY, best = simd_max(own);
    if (!(t & 31)) most[sg] = best; threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!t) { float m = sink; for (uint j = 0; j < 4; j++) m = max(m, most[j]); maximum = m; } threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < n) weights[t] = exp(own - maximum); threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!t) { float l = exp(sink - maximum); for (uint c = 0; c < n; c++) l += ((device const float *)(part + ((ulong)c * a.n_head + h) * 516))[1] * weights[c]; whole = l; }
    float4 v = 0; for (uint c = 0; c < n; c++) v += weights[c] * float4(((device const half4 *)(part + ((ulong)c * a.n_head + h) * 516 + 4))[t]); threadgroup_barrier(mem_flags::mem_threadgroup); v = v / whole;
    if (t >= 112) { const float2 p = turn[2 * t - 224], q = turn[2 * t - 223]; v = turned(v, float2(p.x, q.x), -float2(p.y, q.y)); } heads[h * 128 + t] = v; heads_half[h * 128 + t] = half4(clamp(v, -65504.0f, 65504.0f));
}

kernel void gate_ready(device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]], device float *out [[buffer(2)]], device half *out_half [[buffer(3)]], device const float *far_gate [[buffer(4)]], device const float *far_up [[buffer(5)]], device const float *u_gate [[buffer(6)]], device const float *u_up [[buffer(7)]], constant uint &taught [[buffer(8)]], uint2 i [[thread_position_in_grid]]) {
    const uint at = i.y * 2304 + i.x; float g = gate[at], u = up[at]; if (taught) g += far_gate[i.y * 16] * u_gate[i.x], u += far_up[i.y * 16] * u_up[i.x]; const float x = min(g, 10.0f), y = clamp(u, -10.0f, 10.0f), v = x / (1.0f + exp(-x)) * y; out[at] = v; out_half[at] = half(clamp(v, -65504.0f, 65504.0f));
}

kernel void ngram_open(device const uchar *raw [[buffer(0)]], device float *to [[buffer(1)]], uint2 t [[thread_position_in_grid]]) {
    constexpr float of[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    device const uchar *b = raw + (ulong)t.y * 3456 + t.x * 18; const float d = as_type<half>(ushort(b[0] | b[1] << 8)); device float *o = to + (ulong)t.y * 6144 + t.x * 32;
    for (uint j = 0; j < 32; j++) { const uint q = b[2 + (j & 15)], u = as_type<uint>(d * of[j < 16 ? q & 15 : q >> 4]); o[j] = as_type<float>((u + 0x7fff + (u >> 16 & 1)) & 0xffff0000u); }
}

kernel void once_out(constant uint &width [[buffer(0)]], device float *scores [[buffer(1)]], device const uint *gone [[buffer(2)]], uint i [[thread_position_in_grid]]) { const uint e = gone[i]; if (e < width) scores[e] = -INFINITY; }

template [[host_name("kernel_glm53_mul_mm_bf16_f32")]]
kernel glm53_mul_mm_bf16_t kernel_mul_mm<
        half, half4x4, simdgroup_half8x8,
        half, half2x4, simdgroup_half8x8,
        glm53_bf16_block16, 1, glm53_dequantize_bf16,
        half, half4x4, float, float2x4>;
struct glm53_vision_rows_args {
    uint width;
    uint rows;
    float eps;
};
struct glm53_vision_attention_args {
    uint rows;
    float scale;
};
kernel void kernel_glm53_vision_add_bias(
        constant glm53_vision_rows_args &args,
        device float                    *x,
        device const ushort             *bias,
        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= args.width || gid.y >= args.rows) return;
    x[(ulong)gid.y * args.width + gid.x] += glm53_bf16_to_f32(bias[gid.x]);
}
kernel void kernel_glm53_vision_rms_bf16(
        constant glm53_vision_rows_args &args,
        device const float              *x,
        device const ushort             *weight,
        device float                    *out,
        threadgroup float               *partial,
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    if (row >= args.rows) return;
    device const float *xr = x + (ulong)row * args.width;
    device float *yr = out + (ulong)row * args.width;
    float sum = 0.0f;
    for (uint d = tid; d < args.width; d += 256u) sum = fma(xr[d], xr[d], sum);
    sum = simd_sum(sum);
    if (lane == 0u) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = lane < nsg ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) partial[0] = rsqrt(v / (float)args.width + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[0];
    for (uint d = tid; d < args.width; d += 256u) {
        yr[d] = xr[d] * inv * glm53_bf16_to_f32(weight[d]);
    }
}
kernel void kernel_glm53_vision_attention(
        constant glm53_vision_attention_args &args,
        device const float                   *q,
        device const float                   *k,
        device const float                   *v,
        device float                         *out,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = group.x;
    const uint head = group.y;
    if (row >= args.rows || head >= 16u) return;
    const ulong base = (ulong)row * 1024u + (ulong)head * 64u;
    const float q0 = q[base + lane];
    const float q1 = q[base + lane + 32u];
    float acc0 = 0.0f, acc1 = 0.0f;
    float max_score = -INFINITY;
    float denom = 0.0f;
    for (uint key_row = 0; key_row < args.rows; key_row++) {
        const ulong kb = (ulong)key_row * 1024u + (ulong)head * 64u;
        float score = simd_sum(q0 * k[kb + lane] + q1 * k[kb + lane + 32u]);
        score *= args.scale;
        const float next_max = max(max_score, score);
        const float old_scale = max_score == -INFINITY ? 0.0f : exp(max_score - next_max);
        const float new_scale = exp(score - next_max);
        denom = denom * old_scale + new_scale;
        acc0 = acc0 * old_scale + new_scale * v[kb + lane];
        acc1 = acc1 * old_scale + new_scale * v[kb + lane + 32u];
        max_score = next_max;
    }
    out[base + lane] = acc0 / denom;
    out[base + lane + 32u] = acc1 / denom;
}
struct deepseek4_vision_rows_args {
    uint width;
    uint rows;
};
struct deepseek4_vision_qkv_args {
    uint rows;
    uint grid_width;
};
struct deepseek4_vision_align_args {
    uint grid_height;
    uint grid_width;
    uint output_rows;
};
static inline float deepseek4_vision_round_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7f800000u) == 0x7f800000u) return value;
    bits += 0x00007fffu + ((bits >> 16u) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}
static inline float deepseek4_vision_erf(float x) {
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    const float a = abs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float p = (((((1.061405429f * t - 1.453152027f) * t) +
                       1.421413741f) * t - 0.284496736f) * t +
                       0.254829592f) * t;
    return sign * (1.0f - p * exp(-a * a));
}
kernel void kernel_deepseek4_vision_qkv_rope(
        constant deepseek4_vision_qkv_args &args,
        device const float                 *qkv,
        device const ushort                *bias,
        device float                       *q,
        device float                       *k,
        device float                       *v,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = group.x;
    const uint head = group.y;
    if (row >= args.rows || head >= 16u) return;
    const ulong qkv_base = (ulong)row * 3072u + (ulong)head * 64u;
    const ulong out_base = (ulong)row * 1024u + (ulong)head * 64u;
    const float q0 = deepseek4_vision_round_bf16(
        qkv[qkv_base + lane] +
        glm53_bf16_to_f32(bias[(ulong)head * 64u + lane]));
    const float q1 = deepseek4_vision_round_bf16(
        qkv[qkv_base + lane + 32u] +
        glm53_bf16_to_f32(bias[(ulong)head * 64u + lane + 32u]));
    const float k0 = deepseek4_vision_round_bf16(
        qkv[qkv_base + 1024u + lane] +
        glm53_bf16_to_f32(bias[1024u + (ulong)head * 64u + lane]));
    const float k1 = deepseek4_vision_round_bf16(
        qkv[qkv_base + 1024u + lane + 32u] +
        glm53_bf16_to_f32(bias[1024u + (ulong)head * 64u + lane + 32u]));
    const uint y = row / args.grid_width;
    const uint x = row - y * args.grid_width;
    const uint pos = lane < 16u ? y : x;
    const uint freq_index = lane & 15u;
    const float inv_freq = powr(10000.0f, -(float)freq_index / 16.0f);
    const float angle = (float)pos * inv_freq;
    const float cs = cos(angle);
    const float sn = sin(angle);
    q[out_base + lane] = deepseek4_vision_round_bf16(q0 * cs - q1 * sn);
    q[out_base + lane + 32u] =
        deepseek4_vision_round_bf16(q1 * cs + q0 * sn);
    k[out_base + lane] = deepseek4_vision_round_bf16(k0 * cs - k1 * sn);
    k[out_base + lane + 32u] =
        deepseek4_vision_round_bf16(k1 * cs + k0 * sn);
    v[out_base + lane] = deepseek4_vision_round_bf16(
        qkv[qkv_base + 2048u + lane] +
        glm53_bf16_to_f32(bias[2048u + (ulong)head * 64u + lane]));
    v[out_base + lane + 32u] = deepseek4_vision_round_bf16(
        qkv[qkv_base + 2048u + lane + 32u] +
        glm53_bf16_to_f32(
            bias[2048u + (ulong)head * 64u + lane + 32u]));
}
kernel void kernel_deepseek4_vision_round_bf16(
        constant deepseek4_vision_rows_args &args,
        device float                       *x,
        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= args.width || gid.y >= args.rows) return;
    const ulong off = (ulong)gid.y * args.width + gid.x;
    x[off] = deepseek4_vision_round_bf16(x[off]);
}
kernel void kernel_deepseek4_vision_add_residual(
        constant deepseek4_vision_rows_args &args,
        device float                       *x,
        device const float                 *residual,
        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= args.width || gid.y >= args.rows) return;
    const ulong off = (ulong)gid.y * args.width + gid.x;
    x[off] = deepseek4_vision_round_bf16(x[off] + residual[off]);
}
kernel void kernel_deepseek41_vision_bias_residual(
        constant deepseek4_vision_rows_args &args,
        device float                       *x,
        device const ushort                *bias,
        device const float                 *residual,
        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= args.width || gid.y >= args.rows) return;
    const ulong off = (ulong)gid.y * args.width + gid.x;
    const float projected = deepseek4_vision_round_bf16(
        x[off] + glm53_bf16_to_f32(bias[gid.x]));
    x[off] = deepseek4_vision_round_bf16(projected + residual[off]);
}
static inline void deepseek4_vision_swiglu_split(
        constant deepseek4_vision_rows_args &args,
        device const float                 *gate_up,
        device float                       *out,
        uint2 gid,
        bool round_silu) {
    if (gid.x >= args.width || gid.y >= args.rows) return;
    const ulong source = (ulong)gid.y * args.width * 2u + gid.x;
    const float gate = gate_up[source];
    const float up = gate_up[source + args.width];
    float activated = gate / (1.0f + exp(-gate));
    if (round_silu) activated = deepseek4_vision_round_bf16(activated);
    out[(ulong)gid.y * args.width + gid.x] = deepseek4_vision_round_bf16(activated * up);
}
kernel void kernel_deepseek41_vision_swiglu_split(
        constant deepseek4_vision_rows_args &args,
        device const float                 *gate_up,
        device float                       *out,
        uint2 gid [[thread_position_in_grid]]) {
    deepseek4_vision_swiglu_split(args, gate_up, out, gid, true);
}
/* Match F.unfold(x, 3, stride=3): channels are outermost, followed by the
 * row-major 3x3 neighborhood. Values outside the ViT grid are zero. */
kernel void kernel_deepseek4_vision_aligner_reorder(
        constant deepseek4_vision_align_args &args,
        device const float                  *x,
        device float                        *out,
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint row = gid.y;
    if (d >= 9216u || row >= args.output_rows) return;
    const uint output_width = (args.grid_width + 2u) / 3u;
    const uint block_y = row / output_width;
    const uint block_x = row - block_y * output_width;
    const uint channel = d / 9u;
    const uint within = d - channel * 9u;
    const uint source_y = block_y * 3u + within / 3u;
    const uint source_x = block_x * 3u + within % 3u;
    float value = 0.0f;
    if (source_y < args.grid_height && source_x < args.grid_width) {
        const ulong source_row = (ulong)source_y * args.grid_width + source_x;
        value = x[source_row * 1024u + channel];
    }
    out[(ulong)row * 9216u + d] = value;
}
kernel void kernel_deepseek4_vision_gelu_bias(
        constant deepseek4_vision_rows_args &args,
        device const float                 *x,
        device const ushort                *bias,
        device float                       *out,
        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= args.width || gid.y >= args.rows) return;
    const ulong off = (ulong)gid.y * args.width + gid.x;
    const float value = deepseek4_vision_round_bf16(
        x[off] + glm53_bf16_to_f32(bias[gid.x]));
    out[off] = deepseek4_vision_round_bf16(
        0.5f * value *
        (1.0f + deepseek4_vision_erf(value * 0.7071067811865475f)));
}

kernel void kernel_ds41_curved_b(constant uint &layer [[buffer(0)]],
        constant float &strength [[buffer(1)]], device float *output [[buffer(2)]],
        device const half *input [[buffer(3)]], device const float *pair [[buffer(4)]],
        device const float *defused [[buffer(5)]], constant float &amount [[buffer(6)]],
        constant uint &tiled [[buffer(7)]],
        uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 part[8];
    device const float4 *v=(device const float4 *)(pair+24u*5120u+layer*8192u);
    device float4 *o=(device float4 *)(output+row*5120u);
    device const float4 *q=(device const float4 *)(pair+layer*5120u);
    float b=0.f, a=0.f, c=0.f, norm=0.f;

    if (tiled) {
        device const half *x=input+(row/64u)*8192u*64u+(row&63u);
        for (uint j=tid;j<2048u;j+=256u) {
            device const half *u=x+j*256u;
            b+=dot(v[j],float4(u[0],u[64],u[128],u[192]));
        }
    } else {
        device const half4 *x=(device const half4 *)(input+row*8192u);
        for (uint j=tid;j<2048u;j+=256u) b+=dot(v[j],float4(x[j]));
    }
    if (amount==0.f) {
        b=simd_sum(b);
        if (!lane) part[sg].x=b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t=strength*simd_sum(lane<8 ? part[lane].x : 0.f);
        for (uint j=tid;j<1280u;j+=256u) o[j]-=t*q[j];
        return;
    }
    device const float4 *d=(device const float4 *)(defused+(layer+14u)*5120u);
    for (uint j=tid;j<1280u;j+=256u) {
        a+=dot(d[j],o[j]); c+=dot(d[j],q[j]); norm+=dot(q[j],q[j]);
    }
    float4 h=float4(simd_sum(b),simd_sum(a),simd_sum(c),simd_sum(norm));
    if (!lane) part[sg]=h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    h=lane<8 ? part[lane] : float4(0.f);
    float da=amount*simd_sum(h.y);
    float db=strength*(simd_sum(h.x)-da*(simd_sum(h.z)/simd_sum(h.w)));
    for (uint j=tid;j<1280u;j+=256u) o[j]-=da*d[j]+db*q[j];
}
