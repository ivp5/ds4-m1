// DS4 Metal matvec kernels used by generation.

constant short FC_mul_mv_nsg   [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_nxpsg [[function_constant(FC_MUL_MV + 1)]];

// Round to the nearest bfloat16 value in f32 storage (DeepSeek V4.1 keeps its
// activations at bf16 precision between operators).
static inline float ds4_bf16_round(float v) {
    uint bits = as_type<uint>(v);
    if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}
static inline float4 ds4_bf16_round(float4 v) {
    uint4 bits = as_type<uint4>(v);
    const bool4 finite = (bits & 0x7f800000u) != 0x7f800000u;
    bits += select(uint4(0), uint4(0x7fffu) + ((bits >> 16u) & 1u), finite);
    return as_type<float4>(bits & 0xffff0000u);
}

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

struct ds4_metal_args_compressor_pair_store {
    uint32_t width;
    uint32_t ratio;
    uint32_t pos;
    uint32_t ape_type;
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

// Each logical group publishes exactly one value per output. The second
// simd_sum keeps the original lane order and supplies positive-zero padding
// from registers. Only group zero consumes the totals. A caller reusing
// the same storage for another fold must separate the two with a barrier.
template<short R>
static inline void ds4_mv_fold(thread float *v, threadgroup char *sm,
                               ushort lane, ushort sg, ushort ns) {
    threadgroup float *part=(threadgroup float *)sm;
    FOR_UNROLL (short i=0;i<R;i++) {
        v[i]=simd_sum(v[i]);
        if (ns>1 && lane==0) part[i*ns+sg]=v[i];
    }
    if (ns>1) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg==0) {
        FOR_UNROLL (short i=0;i<R;i++) {
            float f=0.f;
            if (lane<ns) f=ns==1 ? v[i] : part[i*ns+lane];
            v[i]=simd_sum(f);
        }
    }
}

template<short R>
static inline void ds4_mv_pair(thread float *a, thread float *b,
        threadgroup char *sm, ushort lane, ushort sg, ushort ns) {
    float both[2*R];
    FOR_UNROLL (short i=0;i<R;i++) { both[i]=a[i]; both[R+i]=b[i]; }
    ds4_mv_fold<2*R>(both,sm,lane,sg,ns);
    FOR_UNROLL (short i=0;i<R;i++) { a[i]=both[i]; b[i]=both[R+i]; }
}

template<short R, bool Round=false>
static inline void helper_mv_reduce_and_write(
        device float *dst, thread float *v, int r, int n,
        ushort lane, ushort sg, threadgroup char *sm, ushort ns) {
    ds4_mv_fold<R>(v,sm,lane,sg,ns);
    if (lane || sg) return;
    for (short i=0;i<R && r+i<n;i++) dst[r+i]=Round ? ds4_bf16_round(v[i]) : v[i];
}

template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_plain_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = min(r0 + int(row), int(args.ne01)-1)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        // Packed activation loads also permit scalar-aligned tensor views.
        const float4 y0 = float4(((device const packed_float4 *)yb)[0]);
        const float4 y1 = float4(((device const packed_float4 *)yb)[1]);
        FOR_UNROLL (short i = 0; i < 4; ++i) {
            yl[i] = y0[i];
            yl[i + 4] = y1[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            // Preserve the reference eight-term loop. Pairing quants as
            // char2 changes Metal fast-math code generation and rounding;
            // small projection errors can amplify through recurrent decode.
            // The full GEMV oracle pins this arithmetic, not just reduction.
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem, NSG);
}

// Rope folded into a matvec: the last 64 columns of every `width`-wide head
// rotate at position `start` (ROPE_IN on the activation as it loads, after
// rounding it to bf16; ROPE_OUT on the bf16 outputs before they store).
struct ds4_metal_args_mv_rope {
    uint  width;
    uint  start;
    uint  inverse;
    float frequencies[32];
};

template<short NR0>
static inline void helper_mv_reduce_and_write_rope(
        device float * dst_f32,
        thread float *sumf,
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem,
        constant ds4_metal_args_mv_rope & rope) {
    static_assert(NR0 % 2 == 0, "rope pairs are adjacent output rows");
    ds4_mv_fold<NR0>(sumf,shmem,tiisg,sgitg,FC_mul_mv_nsg);
    if (tiisg == 0 && sgitg == 0) {
        float tot[NR0];
        for (short r=0;r<NR0;r++) tot[r]=ds4_bf16_round(sumf[r]);
        for (short p = 0; p < NR0 && r0 + p + 1 < ne01; p += 2) {
            const uint col = (uint)(r0 + p) % rope.width;
            if (col >= rope.width - 64u) {
                const float theta = float(rope.start) * rope.frequencies[(col - (rope.width - 64u)) >> 1u];
                const float c = precise::cos(theta);
                const float s = rope.inverse ? -precise::sin(theta) : precise::sin(theta);
                const float re = tot[p], im = tot[p + 1];
                dst_f32[r0 + p] = ds4_bf16_round(fma(re, c, -(im * s)));
                dst_f32[r0 + p + 1] = ds4_bf16_round(fma(im, c, re * s));
            } else {
                dst_f32[r0 + p] = tot[p];
                dst_f32[r0 + p + 1] = tot[p + 1];
            }
        }
    }
}

// The HC expand (kernel_dsv4_hc_expand4, one token, four streams) applied to
// each bf16 output as it is written: the row joins `add` when has_add and
// spreads into the streams with the same per-stream accumulation order.
struct ds4_metal_args_mv_hc_expand4 {
    uint n_embd;
    uint has_add;
    uint split_stride;   /* floats between the rows' post/comb weights */
};

template<short NR0>
static inline void helper_mv_reduce_and_write_hc_expand4(
        device float * dst_f32,
        thread float *sumf,
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem,
        constant ds4_metal_args_mv_hc_expand4 & hc,
        device const float * add,
        device const float * residual,
        device const float * post,
        device const float * comb) {
    ds4_mv_fold<NR0>(sumf,shmem,tiisg,sgitg,FC_mul_mv_nsg);
    if (!tiisg && !sgitg) {
        for (short row=0;row<NR0 && r0+row<ne01;row++) {
            float block_v=ds4_bf16_round(sumf[row]);
            const int d = r0 + row;
            if (hc.has_add) {
                block_v += add[d];
                block_v = ds4_bf16_round(block_v);
            }
            const float r0v = residual[d];
            const float r1v = residual[d + hc.n_embd];
            const float r2v = residual[d + 2*hc.n_embd];
            const float r3v = residual[d + 3*hc.n_embd];

            for (int dst_hc = 0; dst_hc < 4; ++dst_hc) {
                float acc = block_v * post[dst_hc];

                acc += comb[dst_hc + 0*4] * r0v;
                acc += comb[dst_hc + 1*4] * r1v;
                acc += comb[dst_hc + 2*4] * r2v;
                acc += comb[dst_hc + 3*4] * r3v;

                dst_f32[d + dst_hc*hc.n_embd] = ds4_bf16_round(acc);
            }
        }
    }
}

template<short NR0, typename args_t, bool ROUND = false, bool ROUND_IN = false,
         bool ROPE_IN = false, bool ROPE_OUT = false, bool HC_OUT = false>
void kernel_mul_mv_q8_0_f32_rope_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        constant ds4_metal_args_mv_rope * rope,
        constant ds4_metal_args_mv_hc_expand4 * hc = nullptr,
        device const float * hc_add = nullptr,
        device const float * hc_residual = nullptr,
        device const float * hc_post = nullptr,
        device const float * hc_comb = nullptr) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = min(r0 + int(row), int(args.ne01)-1)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = ROUND_IN ? ds4_bf16_round(yb[i]) : yb[i];
        }

        if (ROPE_IN) {
            const uint col = (uint)(ib*QK8_0 + il*NQ) % rope->width;
            if (col >= rope->width - 64u) {
                const uint pair0 = (col - (rope->width - 64u)) >> 1u;
                FOR_UNROLL (short p = 0; p < NQ/2; ++p) {
                    const float theta = float(rope->start) * rope->frequencies[pair0 + p];
                    float c;
                    const float sn = precise::sincos(theta, c);
                    const float s = rope->inverse ? -sn : sn;
                    const float re = yl[2*p], im = yl[2*p + 1];
                    yl[2*p] = ds4_bf16_round(fma(re, c, -(im * s)));
                    yl[2*p + 1] = ds4_bf16_round(fma(im, c, re * s));
                }
            }
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    if (HC_OUT) {
        helper_mv_reduce_and_write_hc_expand4<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem,
                                                   *hc, hc_add, hc_residual, hc_post, hc_comb);
    } else if (ROPE_OUT) {
        helper_mv_reduce_and_write_rope<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem, *rope);
    } else {
        helper_mv_reduce_and_write<NR0, ROUND>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem, NSG);
    }
}

template<short NR0, typename args_t, bool ROUND = false, bool ROUND_IN = false>
void kernel_mul_mv_q8_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    kernel_mul_mv_q8_0_f32_rope_impl<NR0, args_t, ROUND, ROUND_IN>(
        args, src0, src1, dst, shmem, tgpig, tiisg, sgitg, (constant ds4_metal_args_mv_rope *)nullptr);
}

/* Short V4.1 Q8 projections have only five or nine eight-block K tiles.
 * Map a whole output row to one physical SIMD group while retaining the four
 * logical accumulators and both reductions of the NSG=4 reference kernel.
 * All physical groups then execute the last K tile, without a cross-group
 * barrier. */
template<short NB, bool ROUND_IN>
static inline float ds4_q8_short_value(
        constant ds4_metal_args_mul_mv &args,
        device const char *weights, device const char *input,
        uint3 group, ushort lane, ushort simd) {
    const uint row = group.x * 4u + simd;
    device const block_q8_0 *w = (device const block_q8_0 *)(weights + row * args.nb01);
    device const float *x = (device const float *)input;
    const short ix = lane / 4, il = lane % 4;
    float partial[4] = {0.f, 0.f, 0.f, 0.f};
    FOR_UNROLL (short tile = 0; tile < NB / 8; ++tile) {
        const short ib = tile * 8 + ix;
        float yl[8];
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            const float v = x[ib * 32 + il * 8 + i];
            yl[i] = ROUND_IN ? ds4_bf16_round(v) : v;
        }
        device const int8_t *q = w[ib].qs + il * 8;
        float sumq = 0.f;
        FOR_UNROLL (short i = 0; i < 8; ++i) sumq += q[i] * yl[i];
        partial[tile % 4] += sumq * w[ib].d;
    }
    FOR_UNROLL (short i = 0; i < 4; ++i) partial[i] = simd_sum(partial[i]);
    const float slot = lane < 4 ? partial[lane] : 0.f;
    const float value = simd_sum(slot);
    return ds4_bf16_round(value);
}

// Side-by-side token rows own disjoint ranges of partials.
template<short NR0, typename args_t, bool ROUND=false, bool ROUND_IN=false>
void kernel_mul_mv_q8_0_f32_rows_impl(
        args_t args, device const char *w, device const char *x, device char *dst,
        threadgroup char *sm, uint3 pos, ushort lane, ushort sg) {
    const ushort ns=FC_mul_mv_nsg;
    pos.y=sg/ns;
    kernel_mul_mv_q8_0_f32_impl<NR0,args_t,ROUND,ROUND_IN>(
            args,w,x,dst,sm+pos.y*NR0*ns*sizeof(float),pos,lane,sg%ns);
}

// The rows one after another on the single-row simdgroup layout: the
// threadgroup keeps the weight lines hot across rows and runs at the
// single-row occupancy; every row's result matches the one-row kernel.
template<short NR0, typename args_t, bool ROUND = false, bool ROUND_IN = false, bool HC_OUT = false>
void kernel_mul_mv_q8_0_f32_rows_seq_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        constant ds4_metal_args_mv_hc_expand4 * hc = nullptr,
        device const float * hc_add = nullptr,
        device const float * hc_residual = nullptr,
        device const float * hc_post = nullptr,
        device const float * hc_comb = nullptr) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    const int nb = args.ne00/QK8_0;
    const int r0 = tgpig.x*NR0;
    const int im = tgpig.z;
    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = min(r0 + int(row), int(args.ne01)-1)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }
    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);
    const int ib0 = sgitg*NQ + ix;
    for (int r1 = 0; r1 < args.ne11; ++r1) {
        const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;
        device const float * y = (device const float *) (src1 + offset1);
        float sumf[NR0] = { 0.f };
        float yl[NQ];
        device const float * yb = y + ib0*QK8_0 + il*NQ;
        for (int ib = ib0; ib < nb; ib += NSG*NQ) {
            for (short i = 0; i < NQ; ++i) {
                yl[i] = ROUND_IN ? ds4_bf16_round(yb[i]) : yb[i];
            }
            for (short row = 0; row < NR0; row++) {
                device const int8_t * qs = ax[row][ib].qs + il*NQ;
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    sumq += qs[i] * yl[i];
                }
                sumf[row] += sumq*ax[row][ib].d;
            }
            yb += NSG*NQ*QK8_0;
        }
        if (HC_OUT) {
            const uint64_t hc_dim = 4ull * hc->n_embd, stride = hc->split_stride;
            helper_mv_reduce_and_write_hc_expand4<NR0>((device float *) dst + r1*hc_dim, sumf, r0, args.ne01,
                tiisg, sgitg, shmem, *hc, hc_add + r1*hc->n_embd, hc_residual + r1*hc_dim,
                hc_post + r1*stride, hc_comb + r1*stride);
        } else {
            device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;
            helper_mv_reduce_and_write<NR0, ROUND>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem, NSG);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);   /* the reduce scratch is reused */
    }
}

// NR0 output rows by NT activation rows per threadgroup. Each lane runs the
// one-row kernel's walk for every activation row, with the weight block
// dequantized once into registers, and each row then takes the one-row
// reduction: every result matches kernel_mul_mv_q8_0_f32_impl<NR0>.
template<short NR0, short NT>
void kernel_mul_mv_q8_0_f32_rows_tok_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    const int nb = args.ne00/QK8_0;
    const int r0 = tgpig.x*NR0;
    const int t0 = tgpig.y*NT;
    const int nt = min((int)NT, args.ne11 - t0);
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        ax[row] = (device const block_q8_0 *) ((device char *) src0 + (uint64_t)min(r0 + row,args.ne01-1)*args.nb01);
    }
    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);
    const int ib0 = sgitg*NQ + ix;
    float sumf[NT][NR0];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[t][row] = 0.f;
    }
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        float yl[NT][NQ];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device const float * yb = (device const float *) (src1 + (uint64_t)min(t0 + t, args.ne11 - 1)*args.nb11) +
                ib*QK8_0 + il*NQ;
            FOR_UNROLL (short i = 0; i < NQ; ++i) yl[t][i] = yb[i];
        }
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;
            const float d = ax[row][ib].d;
            float q[NQ];
            FOR_UNROLL (short i = 0; i < NQ; ++i) q[i] = qs[i];
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    sumq += q[i] * yl[t][i];
                }
                sumf[t][row] += sumq*d;
            }
        }
    }
    for (short t = 0; t < nt; ++t) {
        device float * dst_f32 = (device float *) dst + (uint64_t)(t0 + t)*args.ne0;
        helper_mv_reduce_and_write<NR0, false>(dst_f32, sumf[t], r0, args.ne01, tiisg, sgitg, shmem, NSG);
        threadgroup_barrier(mem_flags::mem_threadgroup);   /* the reduce scratch is reused */
    }
}

#define DS4_MUL_MV_Q8_0_ROWS_TOK(NAME, NR0, NT) \
[[host_name(#NAME)]] \
kernel void NAME( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_rows_tok_impl<NR0, NT>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}
DS4_MUL_MV_Q8_0_ROWS_TOK(kernel_mul_mv_q8_0_f32_rows8_tok2, 8, 2)
#undef DS4_MUL_MV_Q8_0_ROWS_TOK

#define DS4_MUL_MV_Q8_0_ROWS_SEQ(NAME, NR0, ...) \
[[host_name(#NAME)]] \
kernel void NAME( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_rows_seq_impl<NR0, constant ds4_metal_args_mul_mv &, ##__VA_ARGS__>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}
DS4_MUL_MV_Q8_0_ROWS_SEQ(kernel_mul_mv_q8_0_f32_rows_seq4, 4)
DS4_MUL_MV_Q8_0_ROWS_SEQ(kernel_mul_mv_q8_0_f32_bf16_rows_seq4, 4, true)
DS4_MUL_MV_Q8_0_ROWS_SEQ(kernel_mul_mv_q8_0_f32_bf16io_rows_seq4, 4, true, true)
#undef DS4_MUL_MV_Q8_0_ROWS_SEQ

#define DS4_MUL_MV_Q8_0_HC_ROWS_SEQ(NAME, NR0) \
[[host_name(#NAME)]] \
kernel void NAME( \
        constant ds4_metal_args_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        constant ds4_metal_args_mv_hc_expand4 & hc, \
        device const float * add, \
        device const float * residual, \
        device const float * post, \
        device const float * comb, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q8_0_f32_rows_seq_impl<NR0, constant ds4_metal_args_mul_mv &, true, true, true>( \
        args, src0, src1, dst, shmem, tgpig, tiisg, sgitg, &hc, add, residual, post, comb); \
}
DS4_MUL_MV_Q8_0_HC_ROWS_SEQ(kernel_mul_mv_q8_0_f32_bf16io_hc_expand4_rows_seq4, 4)
#undef DS4_MUL_MV_Q8_0_HC_ROWS_SEQ

// Decode-time Q8_0 matrix-vector multiply. DS4 uses this for Q8_0 dense
// projections such as shared experts and output-side small matvecs.
[[host_name("kernel_mul_mv_q8_0_f32")]]
kernel void kernel_mul_mv_q8_0_f32(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_plain_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// Four output rows reuse each activation load. The K walk, eight-term
// quantized dot and reduction tree are exactly the same as the two-row
// specialization above. Duplicate the last weight on inactive lanes of
// a partial tile. Only live rows write outputs. Scratch is 4*32 floats.
[[host_name("kernel_mul_mv_q8_0_f32_nr4")]]
kernel void kernel_mul_mv_q8_0_f32_nr4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_plain_impl<4, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_bf16")]]
kernel void kernel_mul_mv_q8_0_f32_bf16(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_rows8")]]
kernel void kernel_mul_mv_q8_0_f32_rows8(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<8, constant ds4_metal_args_mul_mv &, false>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_bf16io")]]
kernel void kernel_mul_mv_q8_0_f32_bf16io(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, true, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// BF16-rounded input, F32 output: a TP rank's K slice of a bf16 projection,
// whose partial is rounded only after the peer's half joins it.
[[host_name("kernel_mul_mv_q8_0_f32_bf16in")]]
kernel void kernel_mul_mv_q8_0_f32_bf16in(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, false, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// The q projection with its rope applied to the bf16 outputs.
[[host_name("kernel_mul_mv_q8_0_f32_bf16_rope")]]
kernel void kernel_mul_mv_q8_0_f32_bf16_rope(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        constant ds4_metal_args_mv_rope & rope,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_rope_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, true, false, false, true>(
        args, src0, src1, dst, shmem, tgpig, tiisg, sgitg, &rope);
}

// A bf16 in/out matvec whose outputs expand straight into the HC streams.
[[host_name("kernel_mul_mv_q8_0_f32_bf16io_hc_expand4")]]
kernel void kernel_mul_mv_q8_0_f32_bf16io_hc_expand4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        constant ds4_metal_args_mv_hc_expand4 & hc,
        device const float * add,
        device const float * residual,
        device const float * post,
        device const float * comb,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_rope_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, true, true, false, false, true>(
        args, src0, src1, dst, shmem, tgpig, tiisg, sgitg, nullptr, &hc, add, residual, post, comb);
}

/* A one-row Q8_0 matvec's arguments (nr0 2); called with literals, they fold into the address arithmetic. */
static inline ds4_metal_args_mul_mv ds4_q8_0_static_args(int in, int out) {
    const ulong row = (ulong)(in / 32) * 34;
    return ds4_metal_args_mul_mv{in, out, 1, 34, row, row * out, row * out, in, 1, 1, 4,
                                 (ulong)in * 4, (ulong)in * 4, (ulong)in * 4, out, 1, 2, 1, 1};
}

/* Attention output-B into the HC streams at its V4.1 shape (8192 -> 5120) as literals. */
constant ds4_metal_args_mv_hc_expand4 ds4_hc_static_8192_5120 = { /*.n_embd =*/ 5120, /*.has_add =*/ 0, /*.split_stride =*/ 24 };

[[host_name("kernel_mul_mv_q8_0_f32_bf16io_hc_expand4_static")]]
kernel void kernel_mul_mv_q8_0_f32_bf16io_hc_expand4_static(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        constant ds4_metal_args_mv_hc_expand4 & hc,
        device const float * add,
        device const float * residual,
        device const float * post,
        device const float * comb,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)args; (void)hc;
    ds4_metal_args_mul_mv sa = ds4_q8_0_static_args(8192, 5120);
    kernel_mul_mv_q8_0_f32_rope_impl<N_R0_Q8_0, thread ds4_metal_args_mul_mv &, true, true, false, false, true>(
        sa, src0, src1, dst, shmem, tgpig, tiisg, sgitg, nullptr, &ds4_hc_static_8192_5120, add, residual, post, comb);
}

// Two Q8_0 matrices over one activation row in one dispatch: the leading
// threadgroups take the first matrix's row groups, the rest the second's.
[[host_name("kernel_mul_mv_q8_0_f32_bf16_pair")]]
kernel void kernel_mul_mv_q8_0_f32_bf16_pair(
        constant ds4_metal_args_mul_mv & args_a,
        constant ds4_metal_args_mul_mv & args_b,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint groups_a = ((uint)args_a.ne01 + N_R0_Q8_0 - 1u) / N_R0_Q8_0;
    if (tgpig.x < groups_a) {
        kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, true>(args_a, src0_a, src1, dst_a, shmem, tgpig, tiisg, sgitg);
    } else {
        tgpig.x -= groups_a;
        kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &, true>(args_b, src0_b, src1, dst_b, shmem, tgpig, tiisg, sgitg);
    }
}

/* The q_a/kv pair at its V4.1 decode shape (5120 -> 1280, 5120 -> 512) as literals. */
[[host_name("kernel_mul_mv_q8_0_f32_bf16_pair_qa_kv")]]
kernel void kernel_mul_mv_q8_0_f32_bf16_pair_qa_kv(
        constant ds4_metal_args_mul_mv & args_a,
        constant ds4_metal_args_mul_mv & args_b,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    (void)args_a; (void)args_b;
    if (tgpig.x < 640u) {
        ds4_metal_args_mul_mv sa = ds4_q8_0_static_args(5120, 1280);
        kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, thread ds4_metal_args_mul_mv &, true>(sa, src0_a, src1, dst_a, shmem, tgpig, tiisg, sgitg);
    } else {
        ds4_metal_args_mul_mv sa = ds4_q8_0_static_args(5120, 512);
        tgpig.x -= 640u;
        kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, thread ds4_metal_args_mul_mv &, true>(sa, src0_b, src1, dst_b, shmem, tgpig, tiisg, sgitg);
    }
}

// Q8_0 matvec whose output is this rank's TP partial in its slab slot: same
// K walk and reduction tree as kernel_mul_mv_q8_0_f32_impl, plus the checked
// poll-gate flag published by the last-arriving threadgroup (see
// kernel_dsv4_add2_f32_tp_flag_checked).  Writes exactly the values the plain
// kernel writes; the checksum is the integer sum of the stored words.
template<short NR0>
void kernel_dsv4_mul_mv_q8_0_f32_tp_flag_impl(
        constant ds4_metal_args_mul_mv & args,
        device atomic_uint & flag,
        device atomic_uint & check,
        constant uint & value,
        device atomic_uint * ctl,
        constant uint & ntg,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        threadgroup uint * ctl_shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = min(r0 + row,args.ne01-1)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    {
        ds4_mv_fold<NR0>(sumf,shmem,tiisg,sgitg,NSG);
        uint words=0;
        if (!sgitg && !tiisg) {
            for (short r=0;r<NR0 && r0+r<args.ne01;r++) {
                dst_f32[r0+r]=sumf[r];
                words+=as_type<uint>(sumf[r]);
            }
        }
        // Publish: accumulate this threadgroup's words, then arrive; the
        // last arriver writes the checksum and the flag.
        if (tiisg == 0 && sgitg == 0) ctl_shmem[0] = words;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (tiisg == 0 && sgitg == 0) {
            atomic_fetch_add_explicit(&ctl[1], ctl_shmem[0], memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (tiisg == 0 && sgitg == 0) {
            const uint old = atomic_fetch_add_explicit(&ctl[0], 1u, memory_order_relaxed);
            if (old + 1u == ntg) {
                const uint total = atomic_exchange_explicit(&ctl[1], 0u, memory_order_relaxed);
                atomic_store_explicit(&ctl[0], 0u, memory_order_relaxed);
                atomic_store_explicit(&check, total ^ (value * 0x9E3779B9u), memory_order_relaxed);
                atomic_store_explicit(&flag, value, memory_order_relaxed);
            }
        }
    }
}

[[host_name("kernel_dsv4_mul_mv_q8_0_f32_tp_flag_checked")]]
kernel void kernel_dsv4_mul_mv_q8_0_f32_tp_flag_checked(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device atomic_uint & flag,
        device atomic_uint & check,
        constant uint & value,
        device atomic_uint * ctl,
        constant uint & ntg,
        threadgroup  char * shmem [[threadgroup(0)]],
        threadgroup  uint * ctl_shmem [[threadgroup(1)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_dsv4_mul_mv_q8_0_f32_tp_flag_impl<N_R0_Q8_0>(
            args, flag, check, value, ctl, ntg, src0, src1, dst, shmem,
            ctl_shmem, tgpig, tiisg, sgitg);
}

// Each logical Q8 projection pair owns a slice of partials. The spare
// half of an odd final physical group still participates in the barrier.
static inline void ds4_q8_pair(
        constant ds4_metal_args_mul_mv &args0, constant ds4_metal_args_mul_mv &args1,
        device const char *src0_a, device const char *src0_b, device const char *src1,
        device char *dst_a, device char *dst_b, threadgroup char *shmem,
        uint tile, bool valid, ushort tiisg, ushort sgitg, short NSG) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    constexpr short NR0 = N_R0_Q8_0;

    const int nb = valid ? args0.ne00 / QK8_0 : 0;
    const int r0 = tile * NR0;
    const bool active_a = r0 < args0.ne01;
    const bool active_b = r0 < args1.ne01;

    device const float *y = (device const float *)src1;
    device const block_q8_0 *ax_a[NR0];
    device const block_q8_0 *ax_b[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int out_row = r0 + row;
        ax_a[row] = active_a && out_row < args0.ne01
            ? (device const block_q8_0 *)(src0_a + (uint64_t)out_row * args0.nb01)
            : (device const block_q8_0 *)src0_a;
        ax_b[row] = active_b && out_row < args1.ne01
            ? (device const block_q8_0 *)(src0_b + (uint64_t)out_row * args1.nb01)
            : (device const block_q8_0 *)src0_b;
    }

    float suma[NR0] = { 0.f };
    float sumb[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;
    float yl[NQ];
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        FOR_UNROLL (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const int out_row = r0 + row;
            if (active_a && out_row < args0.ne01) {
                device const int8_t *qs = ax_a[row][ib].qs + il * NQ;
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    sumq += qs[i] * yl[i];
                }
                suma[row] += sumq * ax_a[row][ib].d;
            }
            if (active_b && out_row < args1.ne01) {
                device const int8_t *qs = ax_b[row][ib].qs + il * NQ;
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    sumq += qs[i] * yl[i];
                }
                sumb[row] += sumq * ax_b[row][ib].d;
            }
        }

        yb += NSG * NQ * QK8_0;
    }

    ds4_mv_pair<NR0>(suma,sumb,shmem,tiisg,sgitg,NSG);
    if (tiisg || sgitg || !valid) return;
    FOR_UNROLL (short r=0;r<NR0;r++) {
        const int i=r0+r;
        if (i<args0.ne01) ((device float *)dst_a)[i]=suma[r];
        if (i<args1.ne01) ((device float *)dst_b)[i]=sumb[r];
    }
}

[[host_name("kernel_mul_mv_q8_0_f32_pair")]]
kernel void kernel_mul_mv_q8_0_f32_pair(
        constant ds4_metal_args_mul_mv & args0,
        constant ds4_metal_args_mul_mv & args1,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    ds4_q8_pair(args0,args1,src0_a,src0_b,src1,dst_a,dst_b,shmem,
                tgpig.x,true,tiisg,sgitg,FC_mul_mv_nsg);
}

// Decode shared-expert gate/up projections followed by SwiGLU:
//
//     mid = silu(min(gate, limit)) * clamp(up, -limit, limit)
//
// DS4's shared expert uses two Q8_0 matrices with the same input row.  This
// kernel preserves the exact Q8_0 dot-product reduction shape for both
// projections, still writes gate/up for diagnostics, and derives `mid` in the
// same lane that owns the reduced output row.  The point is not to fuse two
// independent weight streams into one matmul; it is to remove the separate
// activation pass and its reread of the two 2048-wide rows.
template<short NR0, bool STORE_GATE_UP, bool ROUND_GATE_UP = false>
void kernel_dsv4_shared_gate_up_swiglu_q8_0_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        const short NSG, const int rows) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00 / QK8_0;
    const int r0 = tgpig.x * NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % args.ne12;
    const uint i13 = im / args.ne12;
    const uint64_t offset1 = r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13;
    device const float *y = (device const float *)(src1 + offset1);

    device const block_q8_0 *ag[NR0];
    device const block_q8_0 *au[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = min(r0 + int(row), rows-1) * args.nb01 +
                                 (i12 / args.r2) * args.nb02 +
                                 (i13 / args.r3) * args.nb03;
        ag[row] = (device const block_q8_0 *)((device const char *)src0_gate + offset0);
        au[row] = (device const block_q8_0 *)((device const char *)src0_up   + offset0);
    }

    float sumg[NR0] = { 0.f };
    float sumu[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;
    float yl[NQ];
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        FOR_UNROLL (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t *qg = ag[row][ib].qs + il * NQ;
            device const int8_t *qu = au[row][ib].qs + il * NQ;

            float sg = 0.f;
            float su = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sg += qg[i] * yl[i];
                su += qu[i] * yl[i];
            }

            sumg[row] += sg * ag[row][ib].d;
            sumu[row] += su * au[row][ib].d;
        }

        yb += NSG * NQ * QK8_0;
    }

    ds4_mv_pair<NR0>(sumg,sumu,shmem,tiisg,sgitg,NSG);

    device float *gate_f32 = (device float *)dst_gate +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;
    device float *up_f32 = (device float *)dst_up +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;
    device float *mid_f32 = (device float *)dst_mid +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;

    FOR_UNROLL (short row = 0; row < NR0 && r0 + row < rows; ++row) {
        const float gate = sumg[row];
        const float up = sumu[row];
        if (tiisg == 0 && sgitg == 0) {
            const uint out_row = r0 + row;
            if (STORE_GATE_UP) {
                gate_f32[out_row] = gate;
                up_f32[out_row] = up;
            }
            float g = ROUND_GATE_UP ? ds4_bf16_round(gate) : gate;
            float u = ROUND_GATE_UP ? ds4_bf16_round(up) : up;
            if (clamp_value > 1.0e-6f) {
                g = min(g, clamp_value);
                u = clamp(u, -clamp_value, clamp_value);
            }
            const float silu = g / (1.0f + exp(-g));
            mid_f32[out_row] = silu * u;
        }
    }
}

[[host_name("kernel_dsv4_shared_gate_up_swiglu_q8_0")]]
kernel void kernel_dsv4_shared_gate_up_swiglu_q8_0(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_dsv4_shared_gate_up_swiglu_q8_0_impl<N_R0_Q8_0, true>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid,
            clamp_value, shmem, tgpig, tiisg, sgitg, FC_mul_mv_nsg, args.ne01);
}

// Same K walk and reduction tree as kernel_mul_mv_q8_0_f32_impl with the
// K length taken from a thread value (GPU-decided lane count); the caller
// bumps src0 to the lane base inside every row.
template<short NR0>
void kernel_dsv4_shared_down_q8_0_k_impl(
        const int k_count,
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = k_count/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = min(r0 + row,args.ne01-1)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem, NSG);
}

// GPU-decided shared-expert lane split for two-rank TP decode.
//
// Routed experts are owned statically by expert id (ds4_tp_owns_expert), so
// the number of selected experts each rank streams changes per token (0..6
// of 6) while the shared expert used to be split in fixed halves.  The rank
// owning more selected experts is the critical path of the layer and the
// other rank idles at the gate.  Both ranks read the same selected ids, so
// every threadgroup recomputes the same partition without any host round
// trip: rank 0 takes lanes [0, lanes0), rank 1 takes [lanes0, shared_dim),
// lanes0 = shared_dim/2 + (n1 - n0) * shift * shared_dim, where n0/n1 count
// the selected experts owned by rank 0/1 and shift = routed expert bytes /
// (2 * shared expert bytes).  With the MXFP4 routed / Q8 shared mix of the
// V4 Flash file, one extra routed expert moves ~half of the shared expert to
// the other rank; one owning 4 of 6 hands over the whole shared expert and
// both ranks stream the same byte count.  shift_q16 == 0 reproduces the
// static halves bit-exactly.  The union of both ranges is always the full
// shared width, and a rank with zero lanes writes a zero partial.
typedef struct {
    int32_t tp_rank;
    int32_t tp_world;
    int32_t n_expert;
    int32_t n_expert_used;
    int32_t shared_dim;
    int32_t lane_granule;
    int32_t shift_q16;
} ds4_metal_shared_split_args;

static inline void ds4_shared_split_range(
        constant ds4_metal_shared_split_args &sp,
        device const int32_t *ids,
        thread int &base,
        thread int &count) {
    const int per_rank = sp.n_expert / sp.tp_world;
    int n0 = 0;
    for (int i = 0; i < sp.n_expert_used; ++i) {
        n0 += ids[i] < per_rank ? 1 : 0;
    }
    const int n1 = sp.n_expert_used - n0;
    // |n1 - n0| <= 64, shift_q16 <= 65536, shared_dim <= 32768: fits int64.
    const int64_t delta_q16 =
        (int64_t)(n1 - n0) * (int64_t)sp.shift_q16 * (int64_t)sp.shared_dim;
    const int delta = (int)(delta_q16 >= 0 ? (delta_q16 >> 16)
                                          : -((-delta_q16) >> 16));
    int lanes0 = sp.shared_dim / 2 + delta;
    lanes0 = clamp(lanes0, 0, sp.shared_dim);
    const int granule = sp.lane_granule;
    lanes0 = ((lanes0 + granule / 2) / granule) * granule;
    lanes0 = min(lanes0, sp.shared_dim);
    if (sp.tp_rank == 0) {
        base = 0;
        count = (int)lanes0;
    } else {
        base = (int)lanes0;
        count = sp.shared_dim - (int)lanes0;
    }
}

[[host_name("kernel_dsv4_shared_gate_up_swiglu_q8_0_split")]]
kernel void kernel_dsv4_shared_gate_up_swiglu_q8_0_split(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_shared_split_args & sp,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    int base = 0;
    int count = 0;
    ds4_shared_split_range(sp, (device const int32_t *)ids, base, count);
    // Uniform per threadgroup: rows past this rank's lane count exit before
    // any barrier.  The grid always covers the full shared width.
    if ((int)tgpig.x * N_R0_Q8_0 >= count) return;
    const uint64_t lane_bytes = (uint64_t)base * (uint64_t)args.nb01;
    kernel_dsv4_shared_gate_up_swiglu_q8_0_impl<N_R0_Q8_0, true>(
            args, src0_gate + lane_bytes, src0_up + lane_bytes, src1,
            dst_gate, dst_up, dst_mid, clamp_value, shmem,
            tgpig, tiisg, sgitg, FC_mul_mv_nsg, count);
}

// Shared-expert down projection over this rank's lane range: the K slice
// starts at the lane base inside every Q8_0 row and runs for the lane
// count; the SwiGLU intermediate is compact at the buffer base.  A rank
// with no lanes runs an empty K loop and writes zeros for every row.
[[host_name("kernel_dsv4_shared_down_q8_0_split")]]
kernel void kernel_dsv4_shared_down_q8_0_split(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_shared_split_args & sp,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    int base = 0;
    int count = 0;
    ds4_shared_split_range(sp, (device const int32_t *)ids, base, count);
    const uint64_t k_bytes = ((uint64_t)base / QK8_0) * (uint64_t)args.nb00;
    kernel_dsv4_shared_down_q8_0_k_impl<N_R0_Q8_0>(
            count, args, src0 + k_bytes, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// Decode-only fusion of the router logits matvec (F16, embd -> n_expert)
// with the shared-expert gate/up SwiGLU (Q8_0, embd -> shared).  Both read
// the same normalized FFN input back to back; one dispatch removes one
// launch per decode layer.  Router threadgroups replicate
// kernel_mul_mv_f16_f32_4 (nsg=8, nr0=2); shared threadgroups host two
// virtual 4-simdgroup cohorts replicating
// kernel_dsv4_shared_gate_up_swiglu_q8_0 (nsg=4, nr0=2), including its
// per-row simd/shmem reduction trees.  Bit-exact by construction.
kernel void kernel_dsv4_router_shared_gate_up_q8_0(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_mul_mv & sargs,
        device const char * src0_router,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_router,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    const uint router_tgs = ((uint)args.ne01 + 1u) / 2u;

    if (tgpig.x < router_tgs) {
        // Exact replica of kernel_mul_mv_f16_f32_4 with NSG=8, NR0=2.
        constexpr short NSG = 8;
        constexpr short NR0 = 2;
        constexpr short NB  = 32;
        constexpr short NF  = 16;
        constexpr short NF4 = NF/4;

        const int nb = args.ne00/NB;
        const int r0 = tgpig.x*NR0;

        device const float4 * y4 = (device const float4 *) src1;

        device const half4 * ax4[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            ax4[row] = (device const half4 *)
                (src0_router + (uint64_t)min(r0 + row,args.ne01-1)*args.nb01);
        }

        float sumf[NR0] = { 0.f };

        const short ix = tiisg/(NW/NF);
        const short il = tiisg%(NW/NF);
        const int ib0 = sgitg*NF + ix;

        device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

        for (int ib = ib0; ib < nb; ib += NSG*NF) {
            float4 yl4[NF4];
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                yl4[i] = yb4[i];
            }

            FOR_UNROLL (short row = 0; row < NR0; row++) {
                device const half4 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NF4; ++i) {
                    sumq += dot(float4(xb4[i]), yl4[i]);
                }

                sumf[row] += sumq;
            }

            yb4 += NSG*NF*NW/4;
        }

        device float * dst_f32 = (device float *) dst_router;
        helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01,
                                        tiisg, sgitg, shmem, NSG);
        return;
    }

    // One pair of independent four-group shared projections per tile.
    const uint cohort=sgitg/4;
    tgpig.x=(tgpig.x-router_tgs)*2+cohort;
    kernel_dsv4_shared_gate_up_swiglu_q8_0_impl<2,true>(
        sargs,src0_gate,src0_up,src1,dst_gate,dst_up,dst_mid,clamp_value,
        shmem+cohort*2*2*4*sizeof(float),tgpig,tiisg,sgitg%4,4,sargs.ne01);
}

[[host_name("kernel_dsv4_shared_mid_swiglu_q8_0")]]
kernel void kernel_dsv4_shared_mid_swiglu_q8_0(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_dsv4_shared_gate_up_swiglu_q8_0_impl<N_R0_Q8_0, false>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid,
            clamp_value, shmem, tgpig, tiisg, sgitg, FC_mul_mv_nsg, args.ne01);
}

// The gate and up sums round to bf16 before the SwiGLU, as the separate
// bf16 matvecs would have stored them.
[[host_name("kernel_dsv4_shared_mid_swiglu_q8_0_bf16")]]
kernel void kernel_dsv4_shared_mid_swiglu_q8_0_bf16(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_dsv4_shared_gate_up_swiglu_q8_0_impl<N_R0_Q8_0, false, true>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid,
            clamp_value, shmem, tgpig, tiisg, sgitg, FC_mul_mv_nsg, args.ne01);
}

// A few rows of the bf16 shared expert: grid x is the row so that the rows'
// threadgroups for the same weight rows run back to back.
[[host_name("kernel_dsv4_shared_mid_swiglu_q8_0_bf16_rows")]]
kernel void kernel_dsv4_shared_mid_swiglu_q8_0_bf16_rows(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_dsv4_shared_gate_up_swiglu_q8_0_impl<N_R0_Q8_0, false, true>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid,
            clamp_value, shmem, uint3(tgpig.y, tgpig.x, tgpig.z), tiisg, sgitg, FC_mul_mv_nsg, args.ne01);
}

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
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
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = min(r0 + row,args.ne01-1)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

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
            FOR_UNROLL (short i = 0; i < NF; ++i) {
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

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem, NSG);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 2: kernel_mul_mv_t_t_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_t_t_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

// Decode-time dense F32/F16 matrix-vector multiply. The instantiated kernels
// handle unquantized DS4 weights and activations that are already float rows.
template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_disp<T0, T1, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t<half, half>) mul_mv_t_t;

// Host-visible dense matvec variants used by the graph for F32 and F16 weights.
template [[host_name("kernel_mul_mv_f32_f32")]] kernel mul_mv_t_t kernel_mul_mv_t_t<float, float>;
template [[host_name("kernel_mul_mv_f16_f32")]] kernel mul_mv_t_t kernel_mul_mv_t_t<half,  float>;

template<typename T0, typename T04, typename T1, typename T14, short NR0, typename args_t, bool ROUND = false>
void kernel_mul_mv_t_t_4_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const T1  * y  = (device const T1  *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = min(r0 + row,args.ne01-1)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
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
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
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

    helper_mv_reduce_and_write<NR0, ROUND>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem, NSG);
}

template<typename T0, typename T04, typename T1, typename T14, typename args_t, bool ROUND = false>
void kernel_mul_mv_t_t_4_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 1: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 1, args_t, ROUND>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 2, args_t, ROUND>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 4, args_t, ROUND>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

// Vectorized dense matvec using float4/half4 loads. DS4 uses this where the
// inner dimension and alignment make vector loads cheaper than scalar lanes.
template<typename T0, typename T04, typename T1, typename T14>
kernel void kernel_mul_mv_t_t_4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T04, T1, T14, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4<half, half4, half, half4>) mul_mv_t_t_4;

// Host-visible vectorized dense matvec variants for F32 and F16 weights.
template [[host_name("kernel_mul_mv_f32_f32_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float, float4, float, float4>;
template [[host_name("kernel_mul_mv_f16_f32_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  half4,  float, float4>;
// BF16 weights widen exactly to the F32 kernel's values, walk and sums.
template [[host_name("kernel_mul_mv_bf16_f32_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, bfloat4, float, float4>;

// The same codes as F16 bit patterns, sign to bit 15 and exponent/mantissa
// shifted under the F16 exponent: exactly the E4M3 value / 256, subnormals
// included (both formats' subnormal steps differ by the same 2^8).
static inline float4 ds4_e4m3x4_div256(uchar4 b) {
    const ushort4 u = ushort4(b);
    return float4(as_type<half4>(((u & 0x80) << 8) | ((u & 0x7f) << 7)));
}

// The vectorized F16 matvec over E4M3 codes with one power-of-two scale per
// 32 x 32 block (V4.1's checkpoint format). Each lane's 16 weights sit in one
// block, so code times scale reproduces the F16 weights exactly when the
// host repack verified them; the K walk and reductions are the F16 kernel's.
template<short NR0, bool ROUND>
void kernel_mul_mv_e4m3_f32_4_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const float * scales,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;
    const int nb = args.ne00/NB;
    const int r0 = tgpig.x*NR0;

    device const float4 * y4 = (device const float4 *) src1;
    device const uchar4 * ax4[NR0];
    device const float  * sc [NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        ax4[row] = (device const uchar4 *) (src0 + (uint64_t)r*args.nb01);
        sc [row] = scales + (uint64_t)(r/32)*nb;
    }
    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib0 = sgitg*NF + ix;
    float4 yl4[NF4];
    device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }
        for (short row = 0; row < NR0; row++) {
            device const uchar4 * xb4 = ax4[row] + (ib*NB + il*NF)/4;
            const float s = sc[row][ib];
            float sumq = 0.f;
            const float s256 = s * 256.0f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(ds4_e4m3x4_div256(xb4[i]) * s256, yl4[i]);
            }
            sumf[row] += sumq;
        }
        yb4 += NSG*NF*NW/4;
    }

    helper_mv_reduce_and_write<NR0, ROUND>((device float *) dst, sumf, r0, args.ne01, tiisg, sgitg, shmem, NSG);
}

template<bool ROUND>
kernel void kernel_mul_mv_e4m3_f32_4_t(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const float * scales,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    switch (args.nr0) {
        case 1: kernel_mul_mv_e4m3_f32_4_impl<1, ROUND>(args, src0, src1, dst, scales, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_e4m3_f32_4_impl<2, ROUND>(args, src0, src1, dst, scales, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_e4m3_f32_4_impl<4, ROUND>(args, src0, src1, dst, scales, shmem, tgpig, tiisg, sgitg); break;
    }
}

template [[host_name("kernel_mul_mv_e4m3_f32_4_bf16")]] kernel void kernel_mul_mv_e4m3_f32_4_t<true>(
        constant ds4_metal_args_mul_mv &, device const char *, device const char *, device char *,
        device const float *, threadgroup char *, uint3, ushort, ushort);

/* The blend readers: the same products and sums as the narrow readers above, with wider loads. */

/* kernel_mul_mv_bf16_f32_4 with each lane's 16 weights loaded as two 16-byte words, one row per threadgroup; the same
 * floats, K walk and reduction. ne00 % 32 == 0, rows 16-byte aligned. */
kernel void kernel_router_blend_r1(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0 [[buffer(1)]],
        device const char * src1 [[buffer(2)]],
        device       char * dst  [[buffer(3)]],
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;
    const int r0 = tgpig.x;

    device const float4 * y4  = (device const float4 *) src1;
    device const uint4  * ax4 = (device const uint4 *) (src0 + (uint64_t)r0*args.nb01);

    float sumf[1] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib0 = sgitg*NF + ix;

    float4 yl4[NF4];
    device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }
        const uint4 a = ax4[ib*4 + il*2];
        const uint4 b = ax4[ib*4 + il*2 + 1];
        float sumq = 0.f;
        sumq += dot(as_type<float4>(uint4(a.x << 16, a.x & 0xffff0000u, a.y << 16, a.y & 0xffff0000u)), yl4[0]);
        sumq += dot(as_type<float4>(uint4(a.z << 16, a.z & 0xffff0000u, a.w << 16, a.w & 0xffff0000u)), yl4[1]);
        sumq += dot(as_type<float4>(uint4(b.x << 16, b.x & 0xffff0000u, b.y << 16, b.y & 0xffff0000u)), yl4[2]);
        sumq += dot(as_type<float4>(uint4(b.z << 16, b.z & 0xffff0000u, b.w << 16, b.w & 0xffff0000u)), yl4[3]);
        sumf[0] += sumq;
        yb4 += NSG*NF*NW/4;
    }

    helper_mv_reduce_and_write<1, false>((device float *) dst, sumf, r0, args.ne01, tiisg, sgitg, shmem, NSG);
}

/* E4M3 codes in bytes 0..3 as value / 256, two per half2. */
static inline float4 ds4_blend_dec4(uint w) {
    const half2 a = as_type<half2>(((w << 7) & 0x3f803f80u) | ((w << 8) & 0x80008000u));   /* c0, c2 */
    const half2 b = as_type<half2>(((w >> 1) & 0x3f803f80u) | (w & 0x80008000u));         /* c1, c3 */
    return float4(float(a.x), float(b.x), float(a.y), float(b.y));
}

/* kernel_mul_mv_e4m3_f32_4_bf16 with each lane's 16 codes per row as one 16-byte word and two rows sharing a scale
 * load; the same products, K walk and reduction. Codes 16-byte aligned, ne00 % 32 == 0, ne01 even. */
kernel void kernel_e4m3_blend_r2_bf16(
        constant ds4_metal_args_mul_mv & args,
        device const uchar * codes  [[buffer(1)]],
        device const char  * src1   [[buffer(2)]],
        device       char  * dst    [[buffer(3)]],
        device const float * scales [[buffer(4)]],
        threadgroup  char  * shmem  [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 2;
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb  = args.ne00/NB;
    const int k16 = args.ne00/16;
    const int r0  = tgpig.x*NR0;

    device const float4 * y4  = (device const float4 *) src1;
    device const uint4  * ax4 = (device const uint4 *) (codes + (uint64_t)r0*args.ne00);
    device const float  * sx  = scales + (uint64_t)(r0/32)*nb;

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib0 = sgitg*NF + ix;

    float4 yl4[NF4];
    device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }
        const float s256 = sx[ib] * 256.0f;
        FOR_UNROLL (short row = 0; row < NR0; row++) {
            const uint4 w = ax4[row*k16 + ib*2 + il];
            float sumq = 0.f;
            sumq += dot(ds4_blend_dec4(w.x) * s256, yl4[0]);
            sumq += dot(ds4_blend_dec4(w.y) * s256, yl4[1]);
            sumq += dot(ds4_blend_dec4(w.z) * s256, yl4[2]);
            sumq += dot(ds4_blend_dec4(w.w) * s256, yl4[3]);
            sumf[row] += sumq;
        }
        yb4 += NSG*NF*NW/4;
    }

    helper_mv_reduce_and_write<NR0, true>((device float *) dst, sumf, r0, args.ne01, tiisg, sgitg, shmem, NSG);
}

/* The same where each lane owns at most one 32-column block, dispatched with only the owning simdgroups (the others
 * would add +0); its one partial times a power-of-two scale is exact. */
kernel void kernel_e4m3_blend_owner_r2_bf16(
        constant ds4_metal_args_mul_mv & args [[buffer(0)]],
        device const uchar * codes  [[buffer(1)]],
        device const char  * src1   [[buffer(2)]],
        device       char  * dst    [[buffer(3)]],
        device const float * scales [[buffer(4)]],
        threadgroup  char  * shmem  [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 2;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;

    const int nb  = args.ne00/NB;
    const int k16 = args.ne00/16;
    const int r0  = tgpig.x*NR0;

    device const float4 * y4  = (device const float4 *) src1;
    device const uint4  * ax4 = (device const uint4 *) (codes + (uint64_t)r0*args.ne00);
    device const float  * sx  = scales + (uint64_t)(r0/32)*nb;

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib = sgitg*NF + ix;

    if (ib < nb) {
        device const float4 * yb4 = y4 + (ib*NB + il*NF)/4;
        float4 yl4[4];
        for (short i = 0; i < 4; ++i) {
            yl4[i] = yb4[i];
        }
        const float s256 = sx[ib] * 256.0f;
        FOR_UNROLL (short row = 0; row < NR0; row++) {
            const uint4 w = ax4[row*k16 + ib*2 + il];
            float sumq = 0.f;
            sumq += dot(ds4_blend_dec4(w.x), yl4[0]);
            sumq += dot(ds4_blend_dec4(w.y), yl4[1]);
            sumq += dot(ds4_blend_dec4(w.z), yl4[2]);
            sumq += dot(ds4_blend_dec4(w.w), yl4[3]);
            sumf[row] += sumq * s256;
        }
    }

    helper_mv_reduce_and_write<NR0, true>((device float *) dst, sumf, r0, args.ne01, tiisg, sgitg, shmem, FC_mul_mv_nsg);
}

// The same matvec with its output rounded to bf16.
template<typename T0, typename T04, typename T1, typename T14>
kernel void kernel_mul_mv_t_t_4_bf16(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T04, T1, T14, constant ds4_metal_args_mul_mv &, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4_bf16<half, half4, half, half4>) mul_mv_t_t_4_bf16;

template [[host_name("kernel_mul_mv_f16_f32_4_bf16")]] kernel mul_mv_t_t_4_bf16 kernel_mul_mv_t_t_4_bf16<half, half4, float, float4>;

// Use the single-row implementation on each cohort's input and scratch.
template<typename T0, typename T04, typename T1, typename T14, short NR0, typename args_t, bool ROUND=false>
void kernel_mul_mv_t_t_4_rows_impl(
        args_t args, device const char *w, device const char *x, device char *dst,
        threadgroup char *sm, uint3 pos, ushort lane, ushort sg) {
    const ushort ns=FC_mul_mv_nsg;
    pos.y=sg/ns;
    kernel_mul_mv_t_t_4_impl<T0,T04,T1,T14,NR0,args_t,ROUND>(
            args,w,x,dst,sm+pos.y*NR0*ns*sizeof(float),pos,lane,sg%ns);
}

template<typename T0, typename T04, typename T1, typename T14>
kernel void kernel_mul_mv_t_t_4_rows(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    switch (args.nr0) {
        case 1: kernel_mul_mv_t_t_4_rows_impl<T0, T04, T1, T14, 1, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_rows_impl<T0, T04, T1, T14, 2, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_t_t_4_rows_impl<T0, T04, T1, T14, 4, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

typedef decltype(kernel_mul_mv_t_t_4_rows<half, half4, half, half4>) mul_mv_t_t_4_rows;

template [[host_name("kernel_mul_mv_f16_f32_4_rows")]] kernel mul_mv_t_t_4_rows kernel_mul_mv_t_t_4_rows<half,  half4,  float, float4>;

template<typename T0, typename T04, typename T1, typename T14>
kernel void kernel_mul_mv_t_t_4_rows_bf16(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    switch (args.nr0) {
        case 1: kernel_mul_mv_t_t_4_rows_impl<T0, T04, T1, T14, 1, constant ds4_metal_args_mul_mv &, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_rows_impl<T0, T04, T1, T14, 2, constant ds4_metal_args_mul_mv &, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_t_t_4_rows_impl<T0, T04, T1, T14, 4, constant ds4_metal_args_mul_mv &, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

typedef decltype(kernel_mul_mv_t_t_4_rows_bf16<half, half4, half, half4>) mul_mv_t_t_4_rows_bf16;

template [[host_name("kernel_mul_mv_f16_f32_4_rows_bf16")]] kernel mul_mv_t_t_4_rows_bf16 kernel_mul_mv_t_t_4_rows_bf16<half,  half4,  float, float4>;

// DS4 compressor projections always compute two same-shaped F16 matvecs from
// the same normalized activation: one for projected KV and one for pooling
// scores.  This paired variant keeps the exact dense F16 row-reduction shape
// for each matrix, but shares one dispatch and one activation stream.
template<short NR0, typename args_t>
void kernel_mul_mv_f16_f32_pair_4_impl(
        args_t args,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        constant ds4_metal_args_compressor_pair_store *store=nullptr,
        device const char *ape=nullptr,
        device float *state_kv=nullptr, device float *state_score=nullptr) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float  * y  = (device const float  *) (src1 + offset1);
    device const float4 * y4 = (device const float4 *) (src1 + offset1);

    device const half  * ax_a [NR0];
    device const half4 * ax4_a[NR0];
    device const half  * ax_b [NR0];
    device const half4 * ax4_b[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = min(r0 + row,args.ne01-1)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax_a [row] = (device const half  *) ((device char *) src0_a + offset0);
        ax4_a[row] = (device const half4 *) ((device char *) src0_a + offset0);
        ax_b [row] = (device const half  *) ((device char *) src0_b + offset0);
        ax4_b[row] = (device const half4 *) ((device char *) src0_b + offset0);
    }

    float sum_a[NR0] = { 0.f };
    float sum_b[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    float4 yl4[NF4];

    device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const half4 * xb4_a = ax4_a[row] + (ib*NB + il*NF)/4;
            device const half4 * xb4_b = ax4_b[row] + (ib*NB + il*NF)/4;

            float suma = 0.f;
            float sumb = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                const float4 yv = float4(yl4[i]);
                suma += dot(float4(xb4_a[i]), yv);
                sumb += dot(float4(xb4_b[i]), yv);
            }

            sum_a[row] += suma;
            sum_b[row] += sumb;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            const float yi = y[i];
            sum_a[row] += ax_a[row][i] * yi;
            sum_b[row] += ax_b[row][i] * yi;
        }
    }

    device float * dst_a_f32 = (device float *) dst_a + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;
    device float * dst_b_f32 = (device float *) dst_b + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    // The host uses at most eight groups. Both folds together fit in
    // 2 * NR0 * 8 words. Keep the two output copies for their other readers.
    ds4_mv_pair<NR0>(sum_a,sum_b,shmem,tiisg,sgitg,NSG);
    if (tiisg || sgitg) return;
    for (short r=0;r<NR0 && r0+r<args.ne01;r++) {
        const uint c=r0+r;
        dst_a_f32[c]=sum_a[r];
        dst_b_f32[c]=sum_b[r];
        if (!store || c>=store->width || !store->ratio) continue;
        const uint i=(store->pos%store->ratio)*store->width+c;
        const uint d=i+(store->ratio==4 ? 4*store->width : 0);
        const float v=store->ape_type==1 ? float(((device const half *)ape)[i])
                                         : ((device const float *)ape)[i];
        state_kv[d]=sum_a[r];
        state_score[d]=sum_b[r]+v;
    }
}

template<typename args_t>
void kernel_mul_mv_f16_f32_pair_4_disp(
        args_t args,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        constant ds4_metal_args_compressor_pair_store *store=nullptr,
        device const char *ape=nullptr,
        device float *state_kv=nullptr, device float *state_score=nullptr) {
    switch (args.nr0) {
        case 2: kernel_mul_mv_f16_f32_pair_4_impl<2>(args, src0_a, src0_b, src1, dst_a, dst_b, shmem, tgpig, tiisg, sgitg, store, ape, state_kv, state_score); break;
        case 4: kernel_mul_mv_f16_f32_pair_4_impl<4>(args, src0_a, src0_b, src1, dst_a, dst_b, shmem, tgpig, tiisg, sgitg, store, ape, state_kv, state_score); break;
    }
}

kernel void kernel_mul_mv_f16_f32_pair_4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_f16_f32_pair_4_disp<constant ds4_metal_args_mul_mv &>(
            args, src0_a, src0_b, src1, dst_a, dst_b, shmem, tgpig, tiisg, sgitg);
}

// The paired projections own their output rows and the corresponding
// recurrent entries. A single writer emits both without a device reload.
kernel void kernel_mul_mv_f16_f32_pair_compressor_store_4(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_compressor_pair_store & store,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        device const char * ape,
        device       float * state_kv,
        device       float * state_score,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_f16_f32_pair_4_disp<constant ds4_metal_args_mul_mv &>(
            args,src0_a,src0_b,src1,dst_a,dst_b,shmem,tgpig,tiisg,sgitg,
            &store,ape,state_kv,state_score);
}

// Position x concatenates attention and indexer compressor tiles.
static inline void ds4_mv_quad(
        constant ds4_metal_args_mul_mv &args,
        constant ds4_metal_args_compressor_pair_store &s0,
        constant ds4_metal_args_compressor_pair_store &s1,
        device const char *a0, device const char *b0,
        device const char *a1, device const char *b1, device const char *x,
        device char *y0, device char *z0, device char *y1, device char *z1,
        device const char *ape0, device const char *ape1,
        device float *kv0, device float *sc0, device float *kv1, device float *sc1,
        threadgroup char *sm, uint3 pos, ushort lane, ushort sg) {
    const uint pivot=(s0.width+1)/2;
    const bool right=pos.x>=pivot;
    if (right) pos.x-=pivot;
    ds4_metal_args_mul_mv a=args;
    a.nr0=2;
    a.ne01=right ? s1.width : s0.width;
    kernel_mul_mv_f16_f32_pair_4_impl<2>(
            a,right?a1:a0,right?b1:b0,x,right?y1:y0,right?z1:z0,sm,pos,lane,sg,
            right?&s1:&s0,right?ape1:ape0,right?kv1:kv0,right?sc1:sc0);
}

kernel void kernel_mul_mv_f16_f32_quad_compressor_store_4(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_compressor_pair_store & store0,
        constant ds4_metal_args_compressor_pair_store & store1,
        device const char * src0_a0,
        device const char * src0_b0,
        device const char * src0_a1,
        device const char * src0_b1,
        device const char * src1,
        device       char * dst_a0,
        device       char * dst_b0,
        device       char * dst_a1,
        device       char * dst_b1,
        device const char * ape0,
        device const char * ape1,
        device       float * state0_kv,
        device       float * state0_score,
        device       float * state1_kv,
        device       float * state1_score,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig  [[threadgroup_position_in_grid]],
        ushort tiitg  [[thread_index_in_threadgroup]],
        ushort tiisg  [[thread_index_in_simdgroup]],
        ushort sgitg  [[simdgroup_index_in_threadgroup]]) {
    ds4_mv_quad(args,store0,store1,src0_a0,src0_b0,src0_a1,src0_b1,src1,
                dst_a0,dst_b0,dst_a1,dst_b1,ape0,ape1,
                state0_kv,state0_score,state1_kv,state1_score,shmem,tgpig,tiisg,sgitg);
}

// The first groups each project two Q8 pairs. The rest append two
// compressor projections with the same epilogue as the standalone pair.
kernel void kernel_dsv4_qkv_pair_quad_compressor_store_q8_0(
        constant ds4_metal_args_mul_mv & args0,
        constant ds4_metal_args_mul_mv & args1,
        constant ds4_metal_args_mul_mv & cargs,
        constant ds4_metal_args_compressor_pair_store & store0,
        constant ds4_metal_args_compressor_pair_store & store1,
        constant uint & pair_vtgs,
        device const char * qw0,
        device const char * qw1,
        device const char * cw0a,
        device const char * cw0b,
        device const char * cw1a,
        device const char * cw1b,
        device const char * src1,
        device       char * dst0,
        device       char * dst1,
        device       char * cdst_a0,
        device       char * cdst_b0,
        device       char * cdst_a1,
        device       char * cdst_b1,
        device const char * ape0,
        device const char * ape1,
        device       float * state0_kv,
        device       float * state0_score,
        device       float * state1_kv,
        device       float * state1_score,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig  [[threadgroup_position_in_grid]],
        ushort tiitg  [[thread_index_in_threadgroup]],
        ushort tiisg  [[thread_index_in_simdgroup]],
        ushort sgitg  [[simdgroup_index_in_threadgroup]]) {
    const uint pair_ctgs=(pair_vtgs+1u)/2u;
    if (tgpig.x<pair_ctgs) {
        const uint cohort=sgitg/4, tile=tgpig.x*2+cohort;
        ds4_q8_pair(args0,args1,qw0,qw1,src1,dst0,dst1,
                    shmem+cohort*2*N_R0_Q8_0*4*sizeof(float),
                    tile,tile<pair_vtgs,tiisg,sgitg%4,4);
        return;
    }
    tgpig.x-=pair_ctgs;
    ds4_mv_quad(cargs,store0,store1,cw0a,cw0b,cw1a,cw1b,src1,
                cdst_a0,cdst_b0,cdst_a1,cdst_b1,ape0,ape1,
                state0_kv,state0_score,state1_kv,state1_score,shmem,tgpig,tiisg,sgitg);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_short_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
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

// Scalar fallback for short rows. It trades parallelism for lower dispatch and
// reduction overhead when DS4 asks for tiny dense matvecs.
template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_short(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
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

// Host-visible short-row dense matvec variants.
template [[host_name("kernel_mul_mv_f32_f32_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  float>;

template <typename type4x4>
void dequantize_f32(device const float4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4x4>
void dequantize_f16(device const half4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4x4>
void dequantize_q8_0(device const block_q8_0 *xb, short il, thread type4x4 & reg) {
    device const int8_t * qs = ((device const int8_t *)xb->qs);
    const float d = xb->d;

    float4x4 reg_f;

    for (int i = 0; i < 16; i++) {
        reg_f[i/4][i%4] = (qs[i + 16*il] * d);
    }

    reg = (type4x4) reg_f;
}

struct ds4_dense_block_q4_0 {
    half d;
    uchar qs[16];
};

struct ds4_dense_block_q4_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

static inline uchar2 ds4_dense_q4_K_scale_min(int j, int k, device const uchar *q) {
    return j < 4 ? uchar2{uchar(q[j + 0 + k] & 63), uchar(q[j + 4 + k] & 63)}
                 : uchar2{uchar((q[j + 4 + k] & 0x0f) | ((q[j - 4 + k] & 0xc0) >> 2)),
                          uchar((q[j + 4 + k] >> 4) | ((q[j - 0 + k] & 0xc0) >> 2))};
}

template <typename type4x4>
void dequantize_dense_q4_0(device const ds4_dense_block_q4_0 *xb, short il, thread type4x4 &reg) {
    float4x4 reg_f;
    const float d = (float)xb->d;
    const int base = 16 * (int)il;
    for (int i = 0; i < 16; i++) {
        const int k = base + i;
        /* ggml Q4_0: elems 0..15 = low nibbles of qs[0..15], 16..31 = high. */
        const uchar packed = xb->qs[(uint)(k & 15)];
        const uchar q = (k < 16) ? (packed & 0x0f) : (packed >> 4);
        reg_f[i / 4][i % 4] = d * ((float)q - 8.0f);
    }
    reg = (type4x4)reg_f;
}

template <typename type4x4>
void dequantize_dense_q4_K(device const ds4_dense_block_q4_K *xb, short il, thread type4x4 &reg) {
    device const uchar *q = xb->qs;
    short is = (il / 4) * 2;
    q = q + (il / 4) * 32 + 16 * (il & 1);
    il = il & 3;
    const uchar2 sc = ds4_dense_q4_K_scale_min(is, il / 2, xb->scales);
    const float d = il < 2 ? (float)xb->d : (float)xb->d * (1.0f / 16.0f);
    const float min = (float)xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];
    const ushort mask = il < 2 ? 0x0F : 0xF0;

    float4x4 reg_f;
    for (int i = 0; i < 16; ++i) {
        reg_f[i / 4][i % 4] = dl * (q[i] & mask) - ml;
    }
    reg = (type4x4)reg_f;
}

/*
 * Bit-identical twin of dequantize_q8_0 for the MPP staging loop: same
 * half(float(qs[i]) * d) per element, but the 16 consecutive int8 lanes are
 * fetched as eight aligned 16-bit loads instead of sixteen byte loads.
 * xb->qs is always 2-byte aligned (block_q8_0.d is a half).
 */
void dequantize_q8_0_pairs(device const block_q8_0 *xb, short il, thread half4x4 & reg) {
    device const ushort *qs16 = (device const ushort *)(xb->qs + 16*il);
    const float d = xb->d;

    float4x4 reg_f;

    FOR_UNROLL (short i = 0; i < 8; i++) {
        const ushort u = qs16[i];
        reg_f[i/2][(i%2)*2 + 0] = ((float)(int8_t)(u & 0xFF)) * d;
        reg_f[i/2][(i%2)*2 + 1] = ((float)(int8_t)(u >> 8)) * d;
    }

    reg = (half4x4) reg_f;
}

/* Materialize the same half-rounded Q8 weights used by tiled matmul once
 * per projection. Eight threads cover each block, four adjacent values each. */
kernel void kernel_q8_prefill_unpack(
        constant uint &n_blocks,
        device const block_q8_0 *src,
        device half4 *dst,
        uint gid [[thread_position_in_grid]]) {
    const uint block = gid / 8u;
    if (block >= n_blocks) return;
    const uint i = (gid % 8u) * 4u;
    const float d = (float)src[block].d;
    float4 values;
    for (uint j = 0; j < 4; j++) values[j] = (float)src[block].qs[i+j] * d;
    dst[gid] = half4(values);
}

template <typename type4>
void dequantize_q8_0_t4(device const block_q8_0 *xb, short il, thread type4 & reg) {
    device const int8_t * qs = ((device const int8_t *)xb->qs);
    const float d = xb->d;

    for (int i = 0; i < 4; i++) {
        reg[i] = (qs[4*(il%4) + i + 16*(il/4)] * d);
    }
}

template <typename type4>
void dequantize_dense_q4_0_t4(device const ds4_dense_block_q4_0 *xb, short il, thread type4 &reg) {
    const float d = (float)xb->d;
    const int base = 4 * (int)il;
    for (int i = 0; i < 4; i++) {
        const int k = base + i;
        /* ggml Q4_0: elems 0..15 = low nibbles of qs[0..15], 16..31 = high. */
        const uchar packed = xb->qs[(uint)(k & 15)];
        const uchar q = (k < 16) ? (packed & 0x0f) : (packed >> 4);
        reg[i] = d * ((float)q - 8.0f);
    }
}

template <typename type4>
void dequantize_dense_q4_K_t4(device const ds4_dense_block_q4_K *xb, short il, thread type4 &reg) {
    float4x4 tmp;
    dequantize_dense_q4_K(xb, il / 4, tmp);
    const short row = il & 3;
    for (int i = 0; i < 4; i++) {
        reg[i] = tmp[row][i];
    }
}

// DS4 small-batch mat-vec kernel used for 2..8 prompt tokens.
template<short r1ptg, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_mul_mv_ext_q4_f32_impl(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4; // chunks per thread

    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%args.ne12;
    const int i13 = i1m/args.ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4 * y4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb; // current chunk index

    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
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

    // reduce only the threads in each row
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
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

// Small-batch prompt matvec for 2..5 tokens. It bridges decode-style matvec and
// full matmul when DS4 prefill chunks are too small to amortize matrix tiles.
template<short r1ptg, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_mul_mv_ext_q4_f32_disp(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4_f32_impl<r1ptg, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0, 32, dequantize_q8_0_t4>) mul_mv_ext_q4_f32_t;

// Host-visible small-batch variants for r1=2..5 during tiny prompt/support
// paths.
/* llms 12-08 (HY4_ROWS_EXACT): the one-row instance of the same template */
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_1")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<1, float4,     4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, float4,     4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, float4,     4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, float4,     4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, float4,     4,  dequantize_f32_t4>;
/* llms 12-08 (HY4_EXT_R1MAX): 6-8 rows of the F32 products in one threadgroup column */
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_6")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<6, float4,     4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_7")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<7, float4,     4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_8")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<8, float4,     4,  dequantize_f32_t4>;

template<short r1ptg>
void kernel_mul_mv_ext_q8_0_pair_swiglu_f32_impl(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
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
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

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
    float sum_up[r1ptg]   = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb;
    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lg[chpt];
        float4 lu[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            dequantize_q8_0_t4(xq_gate, cch, lg[ch]);
            dequantize_q8_0_t4(xq_up,   cch, lu[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq_gate += cch/chpb;
                xq_up   += cch/chpb;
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
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],   16);
        }
        if (nxpsg >= 16) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  8);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    8);
        }
        if (nxpsg >= 8) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  4);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    4);
        }
        if (nxpsg >= 4) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  2);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    2);
        }
        if (nxpsg >= 2) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  1);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    1);
        }
    }

    if (tx == 0 && i01 < args.ne01) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            const uint64_t dst_base =
                (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;
            device float * gate_f32 = (device float *)dst_gate + dst_base;
            device float * up_f32   = (device float *)dst_up   + dst_base;
            device float * mid_f32  = (device float *)dst_mid  + dst_base;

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
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q8_0_pair_swiglu_f32_impl<r1ptg>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid, clamp_value,
            tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<2>) mul_mv_ext_q8_0_pair_swiglu_f32_t;

// Host-visible small-batch variants. DS4 currently needs F16 and Q8_0 weights
// for r1=2..5 during the prompt path.
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, half4,      4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, half4,      4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, half4,      4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, half4,      4,  dequantize_f16_t4>;

/* llms 12-08 (HY4_ROWS_EXACT): the one-row instance of the same template */
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_1")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<1, block_q8_0, 32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0, 32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q8_0, 32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q8_0, 32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q8_0, 32, dequantize_q8_0_t4>;
/* llms 12-08 (HY4_EXT_R1MAX): 6-8 rows in one threadgroup column -- the weights read once for an 8-row verify instead of twice (r1 4 + 4); a row's
 * accumulator does not depend on r1ptg, so these round as r1 1 does */
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_6")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<6, block_q8_0, 32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_7")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<7, block_q8_0, 32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_8")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<8, block_q8_0, 32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_1")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<1, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_1")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<1, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_2")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<2>;
template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_3")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<3>;
template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_4")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<4>;
template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_5")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<5>;

constant bool FC_mul_mm_bc_inp [[function_constant(FC_MUL_MM + 0)]];
constant bool FC_mul_mm_bc_out [[function_constant(FC_MUL_MM + 1)]];

#ifdef DS4_METAL_HAS_TENSOR
// Retained Metal4/TensorOps dense prefill kernel.  The legacy MPP prototype
// staged both operands in threadgroup memory; this version stages only the
// model weight tile and lets MPP read the dense RHS activation matrix directly
// from device memory.  That direct-RHS shape was the clear win for DS4's large
// aligned F16/Q8_0 prompt matmuls.  The host selects the widest token tile that
// evenly divides the batch, with 128-token tiles retained after the 64-token
// retest was neutral or slower.
//
// The host dispatch guarantees M % NR0 == 0 and K % NK == 0, so the dequant
// stage does no bounds work.  The weight tile is double-buffered: the next
// k-step's dequant overlaps the current cooperative matmul, so the k-loop
// needs one threadgroup barrier per step instead of two.
template<
    short NR1,
    typename SA, typename SA_4x4, typename block_q, short nl,
    void (*dequantize_func)(device const block_q *, short, thread SA_4x4 &),
    typename T0, typename T0_4x4, typename T1>
kernel void kernel_mul_mm_mpp_direct_rhs(
        constant ds4_metal_args_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    (void) sgitg;

    constexpr int NR0 = 64;
    constexpr int NK  = 32;
    constexpr int NL  = NK/16;
    constexpr int NUM_THREADS = 128;

    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;
    const int im = tgpig.z;
    const int i12 = im%args.ne12;
    const int i13 = im/args.ne12;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

    threadgroup SA *sa = (threadgroup SA *)shmem;
    auto tA0 = tensor(sa,          dextents<int32_t, 2>(NK, NR0));
    auto tA1 = tensor(sa + NR0*NK, dextents<int32_t, 2>(NK, NR0));

    device T1 *ptrB = (device T1 *)(srcB + args.nb12*i12 + args.nb13*i13);
    const int strideB = args.nb11/sizeof(T1);
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, strideB}));

    matmul2d<
        matmul2d_descriptor(NR1, NR0, NK, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA0), float>();

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    // NR0*NL/NUM_THREADS 16-value weight chunks per thread (1 at NR0=64).
    auto stage_tile = [&](const int loop_k, threadgroup SA *buf) {
        FOR_UNROLL (int work = tiitg; work < NR0*NL; work += NUM_THREADS) {
            const int row = work / NL;
            const int k_chunk = work % NL;
            const int k_pos = loop_k + k_chunk*16;
            const short k_base = k_chunk*16;
            if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
                device const T0 *row_ptr_f =
                    (device const T0 *)(srcA + args.nb01*(r0 + row) + offset0);
                FOR_UNROLL (short i = 0; i < 16; i++) {
                    buf[row*NK + k_base + i] = (SA)row_ptr_f[k_pos + i];
                }
            } else {
                device const block_q *row_ptr =
                    (device const block_q *)(srcA + args.nb01*(r0 + row) + offset0);
                SA_4x4 temp_a;
                dequantize_func(row_ptr + k_pos/(16*nl), (k_pos/16)%nl, temp_a);
                typedef vec<SA, 4> SA4;
                threadgroup SA4 *dst4 = (threadgroup SA4 *)(buf + row*NK + k_base);
                dst4[0] = temp_a[0];
                dst4[1] = temp_a[1];
                dst4[2] = temp_a[2];
                dst4[3] = temp_a[3];
            }
        }
    };

    stage_tile(0, sa);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf_sel = 0;
    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        auto mA = (buf_sel ? tA1 : tA0).slice(0, 0);
        auto mB = tB.slice(loop_k, r1);
        mm.run(mB, mA, cT);

        const int next_k = loop_k + NK;
        if (next_k < K) {
            buf_sel ^= 1u;
            stage_tile(next_k, buf_sel ? sa + NR0*NK : sa);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *dst_batch = (device float *)dst + im*N*M;
    auto tD = tensor(dst_batch, dextents<int32_t, 2>(M, N), array<int, 2>({1, M}));
    auto mD = tD.slice(r0, r1);
    cT.store(mD);
}

typedef decltype(kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, float4x4, 1, dequantize_f32, float, float4x4, float>) mul_mm_mpp_direct_rhs_t;

template [[host_name("kernel_mul_mm_f16_f32_mpp_direct_rhs")]]  kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, half4x4, 1, dequantize_f16,  half,  half4x4,  float>;
template [[host_name("kernel_mul_mm_f16_f32_mpp_direct_rhs_n64")]]  kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<64, half, half4x4, half4x4, 1, dequantize_f16,  half,  half4x4,  float>;
template [[host_name("kernel_mul_mm_f16_f32_mpp_direct_rhs_n128")]]  kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, half4x4, 1, dequantize_f16,  half,  half4x4,  float>;
template [[host_name("kernel_mul_mm_q4_0_f32_nax_direct_rhs")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, ds4_dense_block_q4_0, 2, dequantize_dense_q4_0, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q4_0_f32_nax_direct_rhs_n64")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<64, half, half4x4, ds4_dense_block_q4_0, 2, dequantize_dense_q4_0, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q4_0_f32_nax_direct_rhs_n128")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, ds4_dense_block_q4_0, 2, dequantize_dense_q4_0, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q4_K_f32_nax_direct_rhs")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, ds4_dense_block_q4_K, 16, dequantize_dense_q4_K, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q4_K_f32_nax_direct_rhs_n64")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<64, half, half4x4, ds4_dense_block_q4_K, 16, dequantize_dense_q4_K, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q4_K_f32_nax_direct_rhs_n128")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, ds4_dense_block_q4_K, 16, dequantize_dense_q4_K, float, float4x4, float>;

template [[host_name("kernel_mul_mm_q8_0_f32_nax_direct_rhs")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, block_q8_0, 2, dequantize_q8_0_pairs, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q8_0_f32_nax_direct_rhs_n64")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<64, half, half4x4, block_q8_0, 2, dequantize_q8_0_pairs, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q8_0_f32_nax_direct_rhs_n128")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, block_q8_0, 2, dequantize_q8_0_pairs, float, float4x4, float>;
#endif

// The 64x32 projection and 32x16 HC projection share the same K32 stage.
// Each simdgroup owns M/16 columns of 8x8 tiles by two rows. Full output
// tiles store directly even in the last workgroup. An incomplete tile
// borrows 64 floats from the retired input stage, private to that SIMD group.
template<int M, bool Scaled, typename S0, typename A4, typename A8,
         typename S1, typename B4, typename B8, typename Block, short nl,
         void (*unpack)(device const Block *, short, thread A4 &),
         typename T, typename W4, typename X, typename X4>
static inline void ds4_dense_tile(
        constant ds4_metal_args_mul_mm &a,
        device const char *weights, device const char *inputs, device char *dst,
        device const float *scales, threadgroup char *sm,
        uint3 pos, ushort tid, ushort sg) {
    constexpr int N=M/2, C=M/16;
    threadgroup S0 *A=(threadgroup S0 *)sm;
    threadgroup S1 *B=(threadgroup S1 *)(sm+M*32*sizeof(S0));
    const int col=pos.y*M, row=pos.x*N;
    const int m=min(M,a.ne0-col), n=min(N,a.ne1-row);
    const int i=pos.z%a.ne12, j=pos.z/a.ne12;
    const int wi=tid/2, xi=tid/4;
    const int wx=tid%2, xx=tid%4;
    const int p=col+min(wi,m-1), q=row+min(xi,n-1);
    device const char *w=weights+(i/a.r2)*a.nb02+(j/a.r3)*a.nb03+p*a.nb01;
    device const X *x=(device const X *)(inputs+i*a.nb12+j*a.nb13+q*a.nb11+8*xx*a.nb10);
    const float scale=Scaled ? scales[q] : 1.f;
    const int dc=(sg&1)*C*8, dr=(sg>>1)*16;
    simdgroup_float8x8 acc[C*2];
    FOR_UNROLL (int b=0;b<C*2;b++) acc[b]=make_filled_simdgroup_matrix<float,8>(0.f);
    for (int k=0;k<a.ne00;k+=32) {
        const int z=k/16+wx;
        A4 tile;
        if (is_same<W4,Block>::value && FC_mul_mm_bc_inp) {
            FOR_UNROLL (short l=0;l<16;l++) {
                const int at=z*16+l;
                tile[l/4][l%4]=at<a.ne00 ? (S0)((device const T *)w)[at] : (S0)0;
            }
        } else {
            unpack((device const Block *)w+z/nl,z%nl,tile);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short l=0;l<16;l++) {
            const int block=(2*wx+l/8)*(M/8)+wi/8;
            *(A+64*block+8*(l%8)+wi%8)=tile[l/4][l%4];
        }
        threadgroup S1 *bp=B+64*(xx*(N/8)+xi/8)+8*(xi%8);
        if (FC_mul_mm_bc_inp) {
            FOR_UNROLL (short l=0;l<8;l++) {
                float v=k+8*xx+l<a.ne00 ? x[k+l] : 0.f;
                bp[l]=(S1)(Scaled ? v*scale : v);
            }
        } else {
            X4 v=*((device const X4 *)(x+k));
            if (Scaled) { v[0]*=scale; v[1]*=scale; }
            *((threadgroup B4 *)bp)=(B4)v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!FC_mul_mm_bc_out || (dc<m && dr<n)) {
            FOR_UNROLL (short step=0;step<4;step++) {
                A8 left[C]; B8 right[2];
                FOR_UNROLL (short l=0;l<C;l++)
                    simdgroup_load(left[l],A+64*(step*(M/8)+dc/8+l),8,0,false);
                FOR_UNROLL (short l=0;l<2;l++)
                    simdgroup_load(right[l],B+64*(step*(N/8)+dr/8+l),8,0,false);
                FOR_UNROLL (short b=0;b<C*2;b++)
                    simdgroup_multiply_accumulate(acc[b],right[b/C],left[b%C],acc[b]);
            }
        }
    }
    device float *out=(device float *)dst+((ulong)pos.z*a.ne1+row)*a.ne0+col;
    if (!FC_mul_mm_bc_out || (m==M && n==N)) {
        FOR_UNROLL (short b=0;b<2*C;b++)
            simdgroup_store(acc[b],out+dc+8*(b%C)+(dr+8*(b/C))*(ulong)a.ne0,a.ne0,0,false);
        return;
    }
    if ((m|n)&7) threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *edge=(threadgroup float *)sm+sg*64;
    FOR_UNROLL (short b=0;b<2*C;b++) {
        int u=dc+8*(b%C), v=dr+8*(b/C);
        if (u>=m || v>=n) continue;
        if (u+8<=m && v+8<=n) {
            simdgroup_store(acc[b],out+u+(ulong)v*a.ne0,a.ne0,0,false);
        } else {
            simdgroup_store(acc[b],edge,8,0,false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int l=tid%32;l<64;l+=32)
                if (u+l%8<m && v+l/8<n)
                    out[u+l%8+(ulong)(v+l/8)*a.ne0]=edge[l];
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm(
        constant ds4_metal_args_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    ds4_dense_tile<64,false,S0,S0_4x4,S0_8x8,S1,S1_2x4,S1_8x8,block_q,nl,dequantize_func,T0,T0_4x4,T1,T1_2x4>
        (args,src0,src1,dst,nullptr,shmem,tgpig,tiitg,sgitg);
}

template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_qwen4_hc_down_mm32x16(
        constant ds4_metal_args_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    ds4_dense_tile<32,false,S0,S0_4x4,S0_8x8,S1,S1_2x4,S1_8x8,block_q,nl,dequantize_func,T0,T0_4x4,T1,T1_2x4>
        (args,src0,src1,dst,nullptr,shmem,tgpig,tiitg,sgitg);
}

typedef decltype(kernel_qwen4_hc_down_mm32x16<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, half4x4, 1, dequantize_f16, half, half4x4, float, float2x4>) qwen4_hc_down_mm_t;
template [[host_name("kernel_qwen4_hc_down_mm_f16")]] kernel qwen4_hc_down_mm_t kernel_qwen4_hc_down_mm32x16<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, half4x4, 1, dequantize_f16, half, half4x4, float, float2x4>;

kernel void kernel_mul_mm_f16_f32_scaled(
        constant ds4_metal_args_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const float * scales,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    ds4_dense_tile<64,true,half,half4x4,simdgroup_half8x8,half,half2x4,simdgroup_half8x8,
                   half4x4,1,dequantize_f16,half,half4x4,float,float2x4>
        (args,src0,src1,dst,scales,shmem,tgpig,tiitg,sgitg);
}

typedef decltype(kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_t;

// Dense prefill variants, including a full-F32 router without half conversion.
template [[host_name("kernel_mul_mm_f32_f32_full")]] kernel mul_mm_t kernel_mul_mm<float, float4x4, simdgroup_float8x8, float, float2x4, simdgroup_float8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>;
template [[host_name("kernel_mul_mm_f16_f32")]]  kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, half4x4, 1, dequantize_f16,  half,  half4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q8_0_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_q8_0, 2, dequantize_q8_0, float, float4x4, float, float2x4>;
/* llms 12-08 (HY4_MM_WIDE): the same tiles in FLOAT -- dequantize_q8_0 forms qs x d in float, so the A tile holds the weights exactly */
template [[host_name("kernel_mul_mm_q8_0_f32_full")]] kernel mul_mm_t kernel_mul_mm<float, float4x4, simdgroup_float8x8, float, float2x4, simdgroup_float8x8, block_q8_0, 2, dequantize_q8_0, float, float4x4, float, float2x4>;
template [[host_name("kernel_mul_mm_q4_0_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, ds4_dense_block_q4_0, 2, dequantize_dense_q4_0, float, float4x4, float, float2x4>;
template [[host_name("kernel_mul_mm_q4_K_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, ds4_dense_block_q4_K, 16, dequantize_dense_q4_K, float, float4x4, float, float2x4>;
