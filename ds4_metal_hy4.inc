/* ds4_metal_hy4.inc -- host side of metal/hy4.metal (Hy4-flash, branch hy4); included once at the end of ds4_metal.m. */

/* Single encoding worker. A command captures the MTLBuffer and offset.
 * The wrapper itself never escapes encoding or enters the owned-view table. */
#define HY4_VIEW_POOL_CAP 4096u
static ds4_gpu_tensor G_HY4_VIEW_POOL[HY4_VIEW_POOL_CAP];
static uint32_t G_HY4_VIEW_NEXT;
ds4_gpu_tensor *ds4_gpu_hy4_view_acquire(const ds4_gpu_tensor *base, uint64_t offset, uint64_t bytes) {
    if (!ds4_gpu_contains(base, offset, bytes) || G_HY4_VIEW_NEXT >= HY4_VIEW_POOL_CAP) return NULL;
    ds4_gpu_tensor *v = G_HY4_VIEW_POOL + G_HY4_VIEW_NEXT++;
    v->buffer = base->buffer;
    v->offset = base->offset + offset;
    v->bytes = bytes;
    return v;
}
void ds4_gpu_hy4_view_reset(void) {
    while (G_HY4_VIEW_NEXT) G_HY4_VIEW_POOL[--G_HY4_VIEW_NEXT].buffer = nil;
}

int ds4_gpu_hy4_sigmoid_mul_tensor(ds4_gpu_tensor *a, const ds4_gpu_tensor *g, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!a || !g || n == 0) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_sigmoid_mul");
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&n length:sizeof(n) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(a) offset:ds4_gpu_tensor_offset(a) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(g) offset:ds4_gpu_tensor_offset(g) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)n, 256u), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 sigmoid gate");
    }
}

typedef struct {
    uint32_t in_dim;
    uint32_t kp;
    uint32_t row0;
    float    eps;
} hy4_kpool_args_host;

/* ---- Hy4 LT12 routed experts for one token (kernel_hy4_lt12_*; llms 12-07) ---- */
typedef struct {
    uint32_t k;
    uint32_t n_vec;
} hy4_lt12_pf_args_host;

typedef struct {
    uint32_t rows;
    uint32_t k;
    uint32_t rows_tg;
    float    lim;
    uint64_t exp_bytes;
    uint64_t plane_bytes;
} hy4_lt12_gus_args_host;

static int hy4_lt12_prefilter(id<MTLCommandBuffer> cb, const ds4_gpu_tensor *x, ds4_gpu_tensor *xe, ds4_gpu_tensor *xo,
                              uint32_t k, uint32_t n_vec) {
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_lt12_prefilter");
    if (!pipeline) return 0;
    hy4_lt12_pf_args_host args = { k, n_vec };
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
    [enc setBuffer:ds4_gpu_tensor_buffer(xe) offset:ds4_gpu_tensor_offset(xe) atIndex:2];
    [enc setBuffer:ds4_gpu_tensor_buffer(xo) offset:ds4_gpu_tensor_offset(xo) atIndex:3];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)k * n_vec, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

#include "hy4/tiles.h"
static ds4_gpu_tensor *hy4n_tables;
// One encoding owner. setBytes captures the order before the next router.
static struct { uint8_t order[128]; unsigned hot; } hy4n_split;
/* Preserve the Metal resource through the current batch, including
 * command buffers configured for unretained references. */
static int hy4_scratch(ds4_gpu_tensor **slot, uint64_t need) {
    if (*slot && ds4_gpu_tensor_bytes(*slot) >= need) return 1;
    ds4_gpu_tensor *next = ds4_gpu_tensor_alloc(need);
    if (!next) return 0;
    if (*slot) {
        [g_transient_buffers addObject:ds4_gpu_tensor_buffer(*slot)];
        ds4_gpu_tensor_free(*slot);
    }
    *slot = next;
    return 1;
}

/* 1,536 inputs give 384 groups of 4. Each group produces 16 half2s.
 * Preserve the input table until the cold gate and up work is encoded.
 * The split down prefilter packs the selected rows contiguously after it.
 * The two passes write disjoint positions of the original output array. */
static int hy4n_tmac_encode(id<MTLCommandBuffer> cb, unsigned phase, unsigned part, ds4_gpu_tensor *out, ds4_gpu_tensor *mid,
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids, const ds4_gpu_tensor *weights,
        id<MTLBuffer> gate, uint64_t gi, id<MTLBuffer> up, uint64_t ui, id<MTLBuffer> down, uint64_t di,
        uint32_t n, uint32_t k, float limit, uint64_t plane) {
    static int ring=-1;
    if (ring<0) {
        const char *v=getenv("DS4_M1_FIR_RING");
        ring=v && atoi(v);
        if (ring) HY4_DETAIL("hy4 FIR: eight SIMD groups per ring\n");
    }
    id<MTLComputePipelineState> pf=ds4_gpu_get_pipeline(ring ? "kernel_hy4n_tmac_ring" : "kernel_hy4n_tmac_prefilter");
    id<MTLComputePipelineState> gu=ds4_gpu_get_pipeline("kernel_hy4n_tmac_gus");
    static int once=-1;
    if (once<0) {
        const char *value=getenv("DS4_M1_DOWN_ONCE");
        once=value && atoi(value);
    }
    id<MTLComputePipelineState> dn=ds4_gpu_get_pipeline(!weights && once ?
            "kernel_hy4n_tmac_once" : "kernel_hy4n_tmac_down");
    const bool early=phase&1u, both=phase>=5 && !weights;
    const NSUInteger input=(NSUInteger)n*384*16*4;
    if (!pf || !gu || !dn || !hy4_scratch(&hy4n_tables,input*(k+both))) return 0;
    id<MTLBuffer> table=ds4_gpu_tensor_buffer(hy4n_tables);
    const NSUInteger ti=ds4_gpu_tensor_offset(hy4n_tables);
    struct { uint32_t k, flags; float limit; uint8_t order[128]; } a={k,weights!=NULL,limit,{0}};
    static int interlace=-1;
    if (interlace<0) {
        const char *mode=getenv("DS4_M1_INTERLACE");
        // Both grid orders preserve the per-dot reduction. 0 forces the old flat order.
        interlace=!mode || atoi(mode);
    }
    if (interlace) a.flags|=4;
    unsigned gates=n*k;
    if (phase && phase!=HY4_HIT_PASS) {
        const unsigned start=early ? 0 : hy4n_split.hot;
        gates=early ? hy4n_split.hot : n*k-start;
        if (!gates || n*k>128 || gates>n*k) return 0;
        a.flags|=2;
        memcpy(a.order,hy4n_split.order+start,gates);
    }
    const ds4_gpu_tensor *w=weights ? weights : x;
    for (unsigned step=part==HY4_DOWN_ONLY;step<((early && !both) || part==HY4_GATES_ONLY ? 1u : 2u);++step) {
        const bool indexed=step && both;
        const NSUInteger dest=ti+(indexed ? input : 0);
        if (step && !both) a.flags&=~2u;
        if (indexed && phase!=HY4_HIT_PASS) a.flags|=8u;
        const ds4_gpu_tensor *src=step ? mid : x, *dst=step ? out : mid;
        id<MTLComputeCommandEncoder> enc;
        if (step || !phase || early) {
            enc=ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pf];
            [enc setBuffer:ds4_gpu_tensor_buffer(src) offset:ds4_gpu_tensor_offset(src) atIndex:0];
            [enc setBuffer:table offset:dest atIndex:1];
            [enc setBytes:&a length:sizeof a atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(ring ? 6 : 48,indexed ? gates : step ? n*k : n,1)
                threadsPerThreadgroup:MTLSizeMake(ring ? 256 : 32,1,1)];
            ds4_gpu_end_compute_encoder(cb,enc);
        }

        enc=ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:step ? dn : gu];
        [enc setBytes:&a length:sizeof a atIndex:0];
        id<MTLBuffer> p=step ? down : gate;
        const NSUInteger off=step ? di : gi;
        id<MTLBuffer> __unsafe_unretained b[]={p,p,up,up,table,ds4_gpu_tensor_buffer(ids),
                                             ds4_gpu_tensor_buffer(dst),ds4_gpu_tensor_buffer(w)};
        const NSUInteger offs[]={off,off+plane,ui,ui+plane,dest,ds4_gpu_tensor_offset(ids),
                                 ds4_gpu_tensor_offset(dst),ds4_gpu_tensor_offset(w)};
        [enc setBuffers:b offsets:offs withRange:NSMakeRange(1,8)];
        const unsigned rows=a.flags&2u ? gates : step && weights ? n : n*k;
        MTLSize shape = !interlace ? MTLSizeMake(24,1,rows) :
            a.flags&2u ? MTLSizeMake(gates,1,24) : MTLSizeMake(n,step && weights ? 1 : k,24);
        [enc dispatchThreadgroups:shape threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        ds4_gpu_end_compute_encoder(cb,enc);
    }
    return 1;
}

/* ---- a one-row Q8_0 matvec (kernel_hy4_q8_mv; port step 4b) ---- */
typedef struct {
    uint32_t in_dim;
    uint32_t out_dim;
} hy4_q8mv_args_host;

int ds4_gpu_hy4_q8_mv_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t w_offset,
                             uint32_t in_dim, uint32_t out_dim, const ds4_gpu_tensor *x) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || in_dim % 32u || out_dim == 0) return 0;
    @autoreleasepool {
        uint64_t wi = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, w_offset, (uint64_t)out_dim * (in_dim / 32u) * 34u, &wi);
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_q8_mv");
        if (!wbuf || !pipeline) return 0;
        hy4_q8mv_args_host args = { in_dim, out_dim };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:wbuf offset:(NSUInteger)wi atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((out_dim + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 Q8_0 matvec");
    }
}

static int hy4_simple_dispatch(const char *name, const void *args, size_t args_len, id<MTLBuffer> __strong *bufs, const NSUInteger *offs,
                               int n_bufs, MTLSize grid, MTLSize tgsize, bool threads, NSUInteger tg_mem0, const char *label) {
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(name);
    if (!pipeline) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:args_len atIndex:0];
    [enc setBuffers:(const id<MTLBuffer> __unsafe_unretained *)bufs offsets:offs withRange:NSMakeRange(1,(NSUInteger)n_bufs)];
    if (tg_mem0) [enc setThreadgroupMemoryLength:((tg_mem0 + 15u) & ~(NSUInteger)15u) atIndex:0];
    if (threads) [enc dispatchThreads:grid threadsPerThreadgroup:tgsize];
    else [enc dispatchThreadgroups:grid threadsPerThreadgroup:tgsize];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned, label);
}
#define HY4_TB(t) ds4_gpu_tensor_buffer(t)
#define HY4_TO(t) (NSUInteger)ds4_gpu_tensor_offset(t)

int ds4_gpu_hy4_unpack_reads(ds4_gpu_tensor *bank,uint64_t offset,ds4_gpu_tensor *page,
                              const void *pairs,unsigned count) {
    id<MTLBuffer> b[]={ HY4_TB(page),HY4_TB(bank) };
    NSUInteger o[]={ HY4_TO(page),HY4_TO(bank)+offset };
    int ok=hy4_simple_dispatch("kernel_hy4_unpack_reads",pairs,count*2*sizeof(uint32_t),b,o,2,
        MTLSizeMake(38016,count,1),MTLSizeMake(256,1,1),true,0,"Hy4 aligned reads");
    if (g_batch_encoder_concurrent) [g_batch_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return ok;
}

int ds4_gpu_hy4_settle(ds4_gpu_tensor *bank,uint64_t offset,const hy4_moves *plan,unsigned groups) {
    if (g_batch_encoder_concurrent) [g_batch_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    id<MTLBuffer> b[]={ HY4_TB(bank) };
    NSUInteger o[]={ HY4_TO(bank)+offset };
    return hy4_simple_dispatch("kernel_hy4_settle",plan,sizeof *plan,b,o,1,
        MTLSizeMake(38016,groups,3),MTLSizeMake(256,1,1),true,0,"Hy4 settle");
}

typedef struct { uint32_t n_hc; float eps; float magnitude; uint32_t has_post; uint32_t mix_stride; } hy4_hc_split_rows_args_host;
int ds4_gpu_hy4_hc_split_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *mix, const void *model_map, uint64_t model_size,
                                     uint64_t scale_offset, uint64_t base_offset, uint32_t n_hc, float eps, float magnitude, uint32_t has_post,
                                     uint32_t mix_stride, uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !mix || !n_hc || !rows) return 0;
    @autoreleasepool {
        uint64_t si = 0, bi = 0;
        id<MTLBuffer> sbuf = ds4_gpu_wrap_model_range(model_map, model_size, scale_offset, (has_post ? 2u : 1u) * sizeof(float), &si);
        id<MTLBuffer> bbuf = ds4_gpu_wrap_model_range(model_map, model_size, base_offset, (has_post ? 2u : 1u) * n_hc * sizeof(float), &bi);
        if (!sbuf || !bbuf) return 0;
        hy4_hc_split_rows_args_host a = { n_hc, eps, magnitude, has_post, mix_stride };
        id<MTLBuffer> b[4] = { HY4_TB(mix), sbuf, bbuf, HY4_TB(out) };
        NSUInteger o[4] = { HY4_TO(mix), (NSUInteger)si, (NSUInteger)bi, HY4_TO(out) };
        return hy4_simple_dispatch("kernel_hy4_hc_split_rows", &a, sizeof a, b, o, 4, MTLSizeMake(n_hc, rows, 1), MTLSizeMake(n_hc, 1, 1), true, 0, "Hy4 HC split rows");
    }
}

typedef struct { uint32_t n_embd; uint32_t n_hc; } hy4_hc_rows_args_host;
int ds4_gpu_hy4_hc_wsum_rows_tensor(ds4_gpu_tensor *cur, const ds4_gpu_tensor *x, const ds4_gpu_tensor *split, uint32_t n_embd, uint32_t n_hc, uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!cur || !x || !split || !rows) return 0;
    @autoreleasepool {
        hy4_hc_rows_args_host a = { n_embd, n_hc };
        id<MTLBuffer> b[3] = { HY4_TB(x), HY4_TB(split), HY4_TB(cur) };
        NSUInteger o[3] = { HY4_TO(x), HY4_TO(split), HY4_TO(cur) };
        return hy4_simple_dispatch("kernel_hy4_hc_wsum_rows", &a, sizeof a, b, o, 3, MTLSizeMake(n_embd, rows, 1), MTLSizeMake(256, 1, 1), true, 0, "Hy4 HC sum rows");
    }
}
int ds4_gpu_hy4_hc_expand_rows_tensor(ds4_gpu_tensor *xo, const ds4_gpu_tensor *blk, const ds4_gpu_tensor *x, const ds4_gpu_tensor *split,
                                      uint32_t n_embd, uint32_t n_hc, uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!xo || !blk || !x || !split || !rows) return 0;
    @autoreleasepool {
        hy4_hc_rows_args_host a = { n_embd, n_hc };
        id<MTLBuffer> b[4] = { HY4_TB(blk), HY4_TB(x), HY4_TB(split), HY4_TB(xo) };
        NSUInteger o[4] = { HY4_TO(blk), HY4_TO(x), HY4_TO(split), HY4_TO(xo) };
        return hy4_simple_dispatch("kernel_hy4_hc_expand_rows", &a, sizeof a, b, o, 4, MTLSizeMake(n_embd, n_hc, rows), MTLSizeMake(256, 1, 1), true, 0, "Hy4 HC expand rows");
    }
}

typedef struct { uint32_t rows; uint32_t cols; uint32_t x_stride; uint32_t out_stride; uint64_t head_bytes; uint64_t row_bytes; uint32_t x_row_stride; uint32_t out_row_stride; uint32_t n_rows; uint32_t pad_; } hy4_heads_rows_args_host;
int ds4_gpu_hy4_heads_mv_rows_tensor(ds4_gpu_tensor *out, uint32_t out_stride, uint32_t out_row_stride, const ds4_gpu_tensor *x, uint32_t x_stride, uint32_t x_row_stride,
                                     const void *model_map, uint64_t model_size, uint64_t w_offset, uint32_t w_type,
                                     uint32_t rows, uint32_t cols, uint32_t heads, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !rows || !cols || !heads || !n) return 0;
    const char *name = NULL;
    uint64_t row_bytes = 0;
    switch (w_type) {
    case 8:  if (cols % 32u) return 0; name = "kernel_hy4_heads_rows_q8"; row_bytes = (uint64_t)cols / 32u * 34u; break;
    case 30: name = "kernel_hy4_heads_rows_bf16"; row_bytes = (uint64_t)cols * 2u; break;
    case 1:  name = "kernel_hy4_heads_rows_f16"; row_bytes = (uint64_t)cols * 2u; break;
    case 0:  name = "kernel_hy4_heads_rows_f32"; row_bytes = (uint64_t)cols * 4u; break;
    default: return 0;
    }
    @autoreleasepool {
        const uint64_t head_bytes = row_bytes * rows;
        uint64_t wi = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, w_offset, head_bytes * heads, &wi);
        if (!wbuf) return 0;
        /* Q8_0 at 1-8 rows: kernel_hy4_heads_rows_q8m reads each head's rows once a pass for every query row (HY4_HEADS_Q8M, default 1;
         * bit-equal a row to kernel_hy4_heads_rows_q8) */
        static int q8m = -1;
        /* default OFF since hy4_dsheadsf32_job (12-08 00:2x): 16.5 ms a 1-row pass against the old kernel's 3.8 */
        if (q8m < 0) { const char *v = getenv("HY4_HEADS_Q8M"); q8m = v && atoi(v) != 0; }
        const bool use_m = q8m && w_type == 8 && n <= 8;
        /* HY4_HEADS_B (llms 12-08, default on): Q8_0 at 1-8 rows by kernel_hy4_heads_rows_q8b_<n> -- one pass over a head's weights for every row */
        static int hb = -1;
        /* default ON since hy4_dsheadsb_job (12-08 01:4x): bitwise the old kernel at 1 and 4 rows; on identical passes the verify 105.3 -> 97.7 ms, 28.16 ->
         * 30.42 tok/s at cap 3. Off: HY4_HEADS_B=0 */
        if (hb < 0) { const char *v = getenv("HY4_HEADS_B"); hb = v ? atoi(v) != 0 : 1; }
        /* 12-08 (hy4_dspftl_job): more than 8 rows go in groups of 8 on the same kernel -- a 64-row prefill chunk had fallen back to the per-row kernel
         * (3.46 ms a prefill row, 29 % of it); a row's arithmetic is the same at every group size (hy4_dsheadsb_job: bitwise) */
        const bool use_b = hb && w_type == 8;
        if (use_b) {
            for (uint32_t t0 = 0; t0 < n; t0 += 8u) {
                const uint32_t nb = n - t0 < 8u ? n - t0 : 8u;
                char bname[48];
                snprintf(bname, sizeof bname, "kernel_hy4_heads_rows_q8b_%u", nb);
                hy4_heads_rows_args_host a = { rows, cols, x_stride, out_stride, head_bytes, row_bytes, x_row_stride, out_row_stride, nb, 0 };
                id<MTLBuffer> b[3] = { wbuf, HY4_TB(x), HY4_TB(out) };
                NSUInteger o[3] = { (NSUInteger)wi, HY4_TO(x) + (NSUInteger)t0 * x_row_stride * 4u, HY4_TO(out) + (NSUInteger)t0 * out_row_stride * 4u };
                if (!hy4_simple_dispatch(bname, &a, sizeof a, b, o, 3, MTLSizeMake((rows + 7u) / 8u, heads, 1), MTLSizeMake(256, 1, 1), false, 0, "Hy4 heads rows")) return 0;
            }
            return 1;
        }
        hy4_heads_rows_args_host a = { rows, cols, x_stride, out_stride, head_bytes, row_bytes, x_row_stride, out_row_stride, n, 0 };
        id<MTLBuffer> b[3] = { wbuf, HY4_TB(x), HY4_TB(out) };
        NSUInteger o[3] = { (NSUInteger)wi, HY4_TO(x), HY4_TO(out) };
        return hy4_simple_dispatch(use_m ? "kernel_hy4_heads_rows_q8m" : name, &a, sizeof a, b, o, 3,
                                   MTLSizeMake((rows + 7u) / 8u, heads, use_m ? 1 : n), MTLSizeMake(256, 1, 1), false, 0, "Hy4 heads rows");
    }
}

typedef struct { uint32_t src_stride; uint32_t src_off; uint32_t dst_stride; uint32_t dst_off; uint32_t n_rot; uint32_t pos0; float base; uint32_t src_row_stride; uint32_t dst_row_stride; } hy4_qrot_rows_args_host;
int ds4_gpu_hy4_qrot_rows_tensor(ds4_gpu_tensor *qabs, const ds4_gpu_tensor *qh, uint32_t heads, uint32_t src_stride, uint32_t src_off,
                                 uint32_t dst_stride, uint32_t dst_off, uint32_t n_rot, uint32_t pos0, float base,
                                 uint32_t src_row_stride, uint32_t dst_row_stride, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!qabs || !qh || !heads || !n_rot || (n_rot & 1u) || !n) return 0;
    @autoreleasepool {
        hy4_qrot_rows_args_host a = { src_stride, src_off, dst_stride, dst_off, n_rot, pos0, base, src_row_stride, dst_row_stride };
        id<MTLBuffer> b[2] = { HY4_TB(qh), HY4_TB(qabs) };
        NSUInteger o[2] = { HY4_TO(qh), HY4_TO(qabs) };
        return hy4_simple_dispatch("kernel_hy4_qrot_rows", &a, sizeof a, b, o, 2, MTLSizeMake(n_rot / 2u, heads, n), MTLSizeMake(n_rot / 2u, 1, 1), true, 0, "Hy4 q rope rows");
    }
}

/* One packet on either side of the router fence. The CPU fills it when
 * streaming experts. Resident layers build it entirely on the GPU. */
static ds4_gpu_tensor *hy4g_slots;
static unsigned hy4g_span8(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("DS4_M1_TILES");
        v = e ? atoi(e) : 0;
        if (v != 1 && v != 2) v = 0;
    }
    return v;
}
static uint64_t g_hy4g_span8, g_hy4g_few, g_hy4g_calls, g_hy4g_device;
static void hy4g_report(void) {
    HY4_DETAIL("hy4 grpexp: %llu passes (device plans %llu, few %llu, compact %llu)\n",
        g_hy4g_calls,g_hy4g_device,g_hy4g_few,g_hy4g_span8);
}
static int hy4g_pair(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_GRPEXP_PAIR"); v = e && atoi(e) != 0; if (v) HY4_DETAIL("hy4 grpexp: allow narrow tiles\n"); }
    return v;
}
static int hy4g_fewmax(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_GRPEXP_FEW"); v = e ? atoi(e) : 0; if (v < 0 || v > 8) v = 0; if (v) HY4_DETAIL("hy4 grpexp: the default's few-row path for tiles of 1..%d rows\n", v); }
    return v;
}
static int hy4g_f32(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("HY4_GRPEXP_F32");
        v = !e || !atoi(e) ? 0 : atoi(e)==2 ? 2 : 1;
        if (v) HY4_DETAIL("hy4 grpexp: float accumulators%s\n",v==2 ? " + few-row kernels" : "");
    }
    return v;
}
static unsigned hy4g_few_limit(void) {
    return hy4g_pair() && hy4g_f32()!=1 ? hy4g_fewmax() : 0;
}
typedef struct { uint32_t k; float limit; uint16_t slot[512]; } hy4g_args_host;
int ds4_gpu_hy4_hit_ids(ds4_gpu_tensor *out, const ds4_gpu_tensor *ids, const uint16_t *slot, unsigned count) {
    id<MTLBuffer> b[]={HY4_TB(ids),HY4_TB(out)};
    NSUInteger o[]={HY4_TO(ids),HY4_TO(out)};
    return hy4_simple_dispatch("kernel_hy4_hit_ids",slot,512*sizeof(*slot),b,o,2,
            MTLSizeMake(count,1,1),MTLSizeMake(128,1,1),true,0,"Hy4 known expert slots");
}

unsigned ds4_gpu_hy4_split_gates(const int32_t *id,const uint8_t *ready,unsigned count) {
    if (count>sizeof hy4n_split.order || hy4_grouped_form()!=4) return 0;
    unsigned hot=0,back=count,miss=0;
    for (unsigned i=0;i<count;i++) {
        if ((unsigned)id[i]<512 && ready[id[i]]) hy4n_split.order[hot++]=i;
        else {
            hy4n_split.order[--back]=i;
            miss+=id[i]>=0;
        }
    }
    return hy4n_split.hot=miss ? hot : 0;
}

/* Router submission has completed, including all older users of hy4g_slots.
 * One immutable packet covers both submits. -1 means use normal dispatch. */
int ds4_gpu_hy4_pack_rows(ds4_gpu_tensor *ids, uint32_t n, uint32_t k, const uint8_t *hit) {
    if (hy4_grouped_form()!=4) return -1;
    if (!k || n>HY4_TILE_MAX/k || !hy4_scratch(&hy4g_slots,sizeof(hy4_tile_plan))) return -2;
    unsigned few=hy4g_few_limit();
    int hot=hy4_tile_pack(ds4_gpu_tensor_contents(hy4g_slots),ds4_gpu_tensor_contents(ids),n*k,hit,few);
    return hot<0 ? -2 : hot;
}

static void hy4g_launch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                         NSUInteger index, NSUInteger offset, unsigned tiles,
                         unsigned width, unsigned threads, bool indirect) {
    if (!tiles) return;
    [enc setComputePipelineState:p];
    [enc setBuffer:HY4_TB(hy4g_slots) offset:offset+offsetof(hy4_tile_list,size) atIndex:index];
    MTLSize team=MTLSizeMake(threads,1,1);
    if (indirect)
        [enc dispatchThreadgroupsWithIndirectBuffer:HY4_TB(hy4g_slots) indirectBufferOffset:offset threadsPerThreadgroup:team];
    else [enc dispatchThreadgroups:MTLSizeMake(width,tiles,1) threadsPerThreadgroup:team];
}

static int hy4g_encode(id<MTLCommandBuffer> cb, const uint16_t *address, unsigned phase, unsigned part, ds4_gpu_tensor *outs, ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids,
                       id<MTLBuffer> gbuf, uint64_t gi, id<MTLBuffer> ubuf, uint64_t ui, id<MTLBuffer> dbuf, uint64_t di,
                       uint32_t n_tok, uint32_t n_used, uint32_t k, uint32_t rows, float lim, uint64_t exp_bytes, uint64_t plane_bytes) {
    if (!n_used || n_used>16 || n_tok>HY4_PREFILL_MAX || phase>2) return 0;
    if (k!=1536 || rows!=1536 || exp_bytes!=76032ull*8) return 0;
    if (!g_hy4g_calls) atexit(hy4g_report);
    const uint32_t n_sel = n_tok * n_used, max_tiles = hy4_tile_bound(n_sel);
    const unsigned fewmax=hy4g_few_limit();
    const unsigned small=!phase && n_tok<=8 && fewmax==8 ? hy4g_span8() : 0;
    if (!hy4_scratch(&hy4g_slots,sizeof(hy4_tile_plan))) return 0;
    const hy4_tile_plan *plan=phase ? ds4_gpu_tensor_contents(hy4g_slots) : NULL;
    const unsigned side=phase==2;
    const uint32_t n_big=small ? 0 : phase ? plan->big[side].size : max_tiles;
    const uint32_t n_few=!fewmax ? 0 : phase ? plan->few[side].size : max_tiles;
    if (!n_big && !n_few) return 1;
    const NSUInteger base=HY4_TO(hy4g_slots)+side*sizeof(hy4_tile_list);
    const NSUInteger bo=base+offsetof(hy4_tile_plan,big), fo=base+offsetof(hy4_tile_plan,few);
    const bool indirect=!phase && small!=1;
    id<MTLComputeCommandEncoder> enc;
    if (!phase) {
        id<MTLComputePipelineState> pt=ds4_gpu_get_pipeline(small ? "kernel_hy4g_span8" : "kernel_hy4g_tiles");
        if (!pt) return 0;
        uint32_t ta[4]={n_sel,fewmax};
        enc=ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pt];
        [enc setBytes:ta length:sizeof(ta) atIndex:0];
        [enc setBuffer:HY4_TB(ids) offset:HY4_TO(ids) atIndex:1];
        [enc setBuffer:HY4_TB(hy4g_slots) offset:HY4_TO(hy4g_slots) atIndex:2];
        [enc setBuffer:HY4_TB(hy4g_slots) offset:(small ? fo : bo) atIndex:3];
        if (!small) [enc setBuffer:HY4_TB(hy4g_slots) offset:fo atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(small ? 128 : 544,1,1)];
        ds4_gpu_end_compute_encoder(cb,enc);
        ++g_hy4g_device;
        g_hy4g_span8+=!!small;
    }
    id<MTLComputePipelineState> pg=nil,pd=nil,pfg=nil,pfd=nil,pack=nil;
    bool direct_down=false;
    if (n_big) {
        // VERDICT 12-15 triald. Width fitting leaves one owner per
        // weight pair, so down can also omit 95 tile barriers.
        static int stripe=-1;
        if (stripe<0) {
            const char *v=getenv("DS4_M1_STRIPE");
            stripe=v ? atoi(v) : 0;
        }
        bool f=hy4g_f32();
        // VERDICT 12-15 08:51: pairslot, same down result on both mixed
        // maps. One gate store per pair. Both endpoints change together.
        // VERDICT 12-16 coupleg. Reuse the dead output for wide
        // activation pairs. Narrow tiles retain their unpaired input.
        const bool couple=!f && (stripe==7 || stripe==8);
        direct_down=couple || (!f && (stripe==5 || stripe==6));
        if (couple && part!=HY4_DOWN_ONLY && !(pack=ds4_gpu_get_pipeline("kernel_hy4g_pack"))) return 0;
        const bool fit=direct_down || (!f && stripe==4), pair=!f && stripe==3;
        pg=ds4_gpu_get_pipeline(couple ? "kernel_hy4g_coupled" : fit ? "kernel_hy4g_rectg" : pair ? "kernel_hy4g_pairg" : f ? "kernel_hy4g_gus_f" :
                                stripe==2 ? "kernel_hy4g_reg" : stripe ? "kernel_hy4g_gus8" : "kernel_hy4g_gus");
        pd=ds4_gpu_get_pipeline(direct_down ? (stripe==6 || stripe==8 ? "kernel_hy4g_joined" : "kernel_hy4g_lined") :
                                fit ? "kernel_hy4g_rectd" : pair ? "kernel_hy4g_paird" : f ? "kernel_hy4g_dn_f" : "kernel_hy4g_dn");
        if (!pg || !pd) return 0;
    }
    if (n_few) {
        pfg=ds4_gpu_get_pipeline("kernel_hy4g_fewgus");
        pfd=ds4_gpu_get_pipeline("kernel_hy4g_fewdn");
        if (!pfg || !pfd) return 0;
        ++g_hy4g_few;
    }
    hy4g_args_host args={n_used,lim,{0}};
    if (address) memcpy(args.slot,address,sizeof args.slot);
    else for (unsigned e=0;e<512;++e) args.slot[e]=e;
    for (unsigned down=part==HY4_DOWN_ONLY;down<(part==HY4_GATES_ONLY ? 1u : 2u);++down) {
        const ds4_gpu_tensor *input=down ? mid : x, *output=down ? outs : mid;
        id<MTLBuffer> plane=down ? dbuf : gbuf;
        NSUInteger at=down ? di : gi;
        enc=ds4_gpu_compute_encoder(cb);
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        if (pack && !down) {
            [enc setBuffer:HY4_TB(x) offset:HY4_TO(x) atIndex:1];
            [enc setBuffer:HY4_TB(outs) offset:HY4_TO(outs) atIndex:2];
            [enc setBuffer:HY4_TB(hy4g_slots) offset:HY4_TO(hy4g_slots) atIndex:4];
            hy4g_launch(enc,pack,3,bo,n_big,24,256,indirect);
            input=outs;
        }
        [enc setBuffer:plane offset:at atIndex:1];
        [enc setBuffer:plane offset:at+plane_bytes atIndex:2];
        [enc setBuffer:ubuf offset:ui atIndex:3];
        [enc setBuffer:ubuf offset:ui+plane_bytes atIndex:4];
        [enc setBuffer:HY4_TB(input) offset:HY4_TO(input) atIndex:5];
        [enc setBuffer:HY4_TB(output) offset:HY4_TO(output) atIndex:6];
        [enc setBuffer:HY4_TB(hy4g_slots) offset:HY4_TO(hy4g_slots) atIndex:8];
        hy4g_launch(enc,down ? pd : pg,7,bo,n_big,24,down && !direct_down ? 128 : 256,indirect);
        if (pack && !down && n_few)
            [enc setBuffer:HY4_TB(x) offset:HY4_TO(x) atIndex:5];
        hy4g_launch(enc,down ? pfd : pfg,7,fo,n_few,48,256,indirect);
        ds4_gpu_end_compute_encoder(cb,enc);
    }
    g_hy4g_calls++;
    return 1;
}
int ds4_gpu_hy4_lt12_moe_rows_tensor(ds4_gpu_tensor *acc, const ds4_gpu_tensor *staged, const uint16_t *address, unsigned phase, const ds4_gpu_tensor *x, ds4_gpu_tensor *ids, const ds4_gpu_tensor *w,
                                     ds4_gpu_tensor *xe, ds4_gpu_tensor *xo, ds4_gpu_tensor *mid, ds4_gpu_tensor *outs,
                                     const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
                                     uint32_t n_expert, uint32_t n_used, uint32_t n, uint32_t k, uint32_t rows, float lim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!acc || !x || !ids || !w || !mid || !outs || !n_used || !n || k != 1536u || rows != 1536u) return 0;
    @autoreleasepool {
        const uint64_t plane_bytes = (uint64_t)rows * (k / 32u) * 8u, exp_bytes = plane_bytes + (uint64_t)rows * (k / 256u) * 2u;
        const uint64_t tbytes = (uint64_t)n_expert * exp_bytes;
        uint64_t gi = 0, ui = 0, di = 0;
        id<MTLBuffer> gbuf, ubuf, dbuf;
        if (staged) {
            const uint64_t capacity = ds4_gpu_tensor_bytes(staged);
            if (capacity < tbytes || gate_offset > capacity-tbytes ||
                up_offset > capacity-tbytes || down_offset > capacity-tbytes) return 0;
            gbuf = ubuf = dbuf = HY4_TB(staged);
            gi = HY4_TO(staged) + gate_offset;
            ui = HY4_TO(staged) + up_offset;
            di = HY4_TO(staged) + down_offset;
        } else {
            gbuf = ds4_gpu_wrap_model_range(model_map, model_size, gate_offset, tbytes, &gi);
            ubuf = ds4_gpu_wrap_model_range(model_map, model_size, up_offset, tbytes, &ui);
            dbuf = ds4_gpu_wrap_model_range(model_map, model_size, down_offset, tbytes, &di);
        }
        const int lt12_form_r=hy4_grouped_form();
        const bool f3 = lt12_form_r == 3;
        if (!gbuf || !ubuf || !dbuf) return 0;
        const uint32_t rows_tg = 32, n_sel = n * n_used;
        hy4_lt12_gus_args_host ga = { rows, k, rows_tg, lim, exp_bytes, plane_bytes };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        /* Group by the 512 logical IDs. Only the load uses a physical
         * slot. For row kernels, the CPU owns the just-published ID array. */
        const unsigned part=phase & (HY4_GATES_ONLY|HY4_DOWN_ONLY|HY4_SUM_ONLY);
        phase &= 7u;
        const bool grouped = lt12_form_r == 4 && ((phase && phase<3) || hy4_grouped(n));
        if (address && !grouped) {
            int32_t *sel=ds4_gpu_tensor_contents(ids);
            for (uint32_t j=0;j<n_sel;++j) if (sel[j]>=0) sel[j]=address[sel[j]];
        }
        if (lt12_form_r == 4) {
            if (grouped) {
                if (!hy4g_encode(cb, address, phase, part, outs, mid, x, ids, gbuf, gi, ubuf, ui, dbuf, di, n, n_used, k, rows, lim, exp_bytes, plane_bytes)) return 0;
                if (phase==1 || part==HY4_GATES_ONLY) return ds4_gpu_finish_command_buffer(cb,owned,"Hy4 resident tiles");
            }
            else {
                const bool fused=n>=8 && getenv("DS4_M1_DOWN_REDUCE");
                if (part!=HY4_SUM_ONLY && !hy4n_tmac_encode(cb,phase,part,fused ? acc : outs,mid,x,ids,fused ? w : NULL,
                                      gbuf,gi,ubuf,ui,dbuf,di,n,n_used,lim,plane_bytes)) return 0;
                if ((phase&1u) || part==HY4_GATES_ONLY) return ds4_gpu_finish_command_buffer(cb,owned,"Hy4 early projections");
                if (fused) return ds4_gpu_finish_command_buffer(cb,owned,"Hy4 fused reduction");
            }
        } else {
            if (!xe || !xo || !hy4_lt12_prefilter(cb, x, xe, xo, k, n)) return 0;
            id<MTLComputePipelineState> pgus = ds4_gpu_get_pipeline(f3 ? "kernel_hy4_lt12_gus3" : "kernel_hy4_lt12_gus2_rows");
            id<MTLComputePipelineState> pdn = ds4_gpu_get_pipeline(f3 ? "kernel_hy4_lt12_down3" : "kernel_hy4_lt12_down2");
            if (!pgus || !pdn) return 0;
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pgus];
            [enc setBytes:&ga length:sizeof(ga) atIndex:0];
            [enc setBuffer:gbuf offset:(NSUInteger)gi atIndex:1];
            [enc setBuffer:ubuf offset:(NSUInteger)ui atIndex:2];
            [enc setBuffer:HY4_TB(xe) offset:HY4_TO(xe) atIndex:3];
            [enc setBuffer:HY4_TB(xo) offset:HY4_TO(xo) atIndex:4];
            [enc setBuffer:HY4_TB(ids) offset:HY4_TO(ids) atIndex:5];
            [enc setBuffer:HY4_TB(mid) offset:HY4_TO(mid) atIndex:6];
            [enc setBytes:&n_used length:sizeof(n_used) atIndex:7];
            [enc setThreadgroupMemoryLength:(NSUInteger)2u * k * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(rows / rows_tg, n_sel, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            if (!hy4_lt12_prefilter(cb, mid, xe, xo, rows, n_sel)) return 0;
            hy4_lt12_gus_args_host gd = ga;
            if (f3) gd.rows_tg = 64;
            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pdn];
            [enc setBytes:&gd length:sizeof(gd) atIndex:0];
            [enc setBuffer:dbuf offset:(NSUInteger)di atIndex:1];
            [enc setBuffer:HY4_TB(xe) offset:HY4_TO(xe) atIndex:2];
            [enc setBuffer:HY4_TB(xo) offset:HY4_TO(xo) atIndex:3];
            [enc setBuffer:HY4_TB(ids) offset:HY4_TO(ids) atIndex:4];
            [enc setBuffer:HY4_TB(outs) offset:HY4_TO(outs) atIndex:5];
            [enc setThreadgroupMemoryLength:(NSUInteger)2u * k * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(rows / gd.rows_tg, n_sel, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        id<MTLComputePipelineState> pws = ds4_gpu_get_pipeline("kernel_hy4_wsum_rows");
        if (!pws) return 0;
        const uint32_t wa[2] = { rows, n_used };
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pws];
        [enc setBytes:wa length:sizeof(wa) atIndex:0];
        [enc setBuffer:HY4_TB(outs) offset:HY4_TO(outs) atIndex:1];
        [enc setBuffer:HY4_TB(w) offset:HY4_TO(w) atIndex:2];
        [enc setBuffer:HY4_TB(acc) offset:HY4_TO(acc) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(rows, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 LT12 experts rows");
    }
}


/* F32 products for 1-8 rows by kernel_hy4_f32_rows (one threadgroup an output row; HY4_F32_ROWS) */
typedef struct { uint32_t k, m, n, x_stride, y_stride; } hy4_f32r_args_host;
int ds4_gpu_hy4_f32_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                                uint64_t w_offset, uint32_t in_dim, uint32_t out_dim, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || n == 0 || n > 8 || out_dim == 0 || in_dim == 0) return 0;
    @autoreleasepool {
        uint64_t wi = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, w_offset, (uint64_t)in_dim * out_dim * 4u, &wi);
        if (!wbuf) return 0;
        hy4_f32r_args_host a = { in_dim, out_dim, n, in_dim, out_dim };
        id<MTLBuffer> b[3] = { wbuf, ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_buffer(out) };
        NSUInteger o[3] = { (NSUInteger)wi, (NSUInteger)ds4_gpu_tensor_offset(x), (NSUInteger)ds4_gpu_tensor_offset(out) };
        return hy4_simple_dispatch("kernel_hy4_f32_rows", &a, sizeof a, b, o, 3, MTLSizeMake(out_dim, 1, 1), MTLSizeMake(256, 1, 1), false, 0,
                                   "Hy4 F32 rows");
    }
}
/* dense Q8_0 for 1-8 rows with every weight block read once a pass (kernel_hy4_q8_rows_<n>; HY4_Q8_ROWS): out [n][out_dim] =
 * W [out_dim][in_dim] x [n][in_dim]; batch-shape-exact (a row's arithmetic does not depend on n) */
typedef struct { uint32_t k, m; uint64_t row_bytes; uint32_t x_stride, y_stride; } hy4_q8r_args_host;
int ds4_gpu_hy4_q8_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                               uint64_t w_offset, uint32_t in_dim, uint32_t out_dim, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || n == 0 || n > 8 || in_dim % 32u || out_dim == 0) return 0;
    @autoreleasepool {
        const uint64_t row_bytes = (uint64_t)in_dim / 32u * 34u;
        uint64_t wi = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, w_offset, row_bytes * out_dim, &wi);
        if (!wbuf) return 0;
        char name[64];
        snprintf(name, sizeof name, "kernel_hy4_q8_rows_%u", n);
        hy4_q8r_args_host a = { in_dim, out_dim, row_bytes, in_dim, out_dim };
        id<MTLBuffer> b[3] = { wbuf, ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_buffer(out) };
        NSUInteger o[3] = { (NSUInteger)wi, (NSUInteger)ds4_gpu_tensor_offset(x), (NSUInteger)ds4_gpu_tensor_offset(out) };
        return hy4_simple_dispatch(name, &a, sizeof a, b, o, 3, MTLSizeMake((out_dim + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1), false, 0,
                                   "Hy4 Q8_0 rows");
    }
}
/* wide float-tile products for the Hy4 rows path (HY4_MM_WIDE; llms 12-08): ds4's tiled kernel_mul_mm with FLOAT A and B tiles --
 * q8_0 weights dequantized exactly (qs x d in float), F32 weights as they are -- each weight read once a 32-row tile instead of once
 * an 8-row sub-chunk; out [n][out_dim] = W [out_dim][in_dim] x [n][in_dim] */
int ds4_gpu_hy4_mm_full_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                               uint64_t w_offset, uint32_t in_dim, uint32_t out_dim, uint32_t n, int is_q8) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || n == 0 || out_dim == 0 || (in_dim % 32u) != 0) return 0;
    @autoreleasepool {
        const uint64_t row_bytes = is_q8 ? (uint64_t)in_dim / 32u * 34u : (uint64_t)in_dim * 4u;
        uint64_t wi = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, w_offset, row_bytes * out_dim, &wi);
        if (!wbuf) return 0;
        const bool bc_out = (out_dim % 64u) != 0 || (n % 32u) != 0;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mm_pipeline(is_q8 ? "kernel_mul_mm_q8_0_f32_full" : "kernel_mul_mm_f32_f32_full", false, bc_out);
        if (!pipeline) return 0;
        ds4_gpu_mul_mm_args args = ds4_gpu_make_mm_args(in_dim, out_dim, n, row_bytes);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:wbuf offset:(NSUInteger)wi atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:(NSUInteger)ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:(NSUInteger)ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setThreadgroupMemoryLength:12288u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 31u) / 32u, ((NSUInteger)out_dim + 63u) / 64u, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 wide float-tile matmul");
    }
}
/* F32, activation adapters and HC use one scratch slot on the encoding worker.
 * Full blocks share one grid. At most one partial block follows. */
typedef struct { uint32_t k, m, kc, ks, n_embd, n_hc, has_post, n; float eps_flat, eps_hc, magnitude, eps_norm; } hy4_hcpre2_args_host;
static ds4_gpu_tensor *hy4_projection;
static int hy4_parts(const ds4_gpu_tensor *x,id<MTLBuffer> wbuf,NSUInteger wi,hy4_hcpre2_args_host a) {
    const uint32_t m=a.m+(a.n_hc!=0);
    if (!hy4_scratch(&hy4_projection,(uint64_t)a.n*m*a.kc*4)) return 0;
    static const char *part[] = {NULL, "kernel_hy4_hcpre_part_1", "kernel_hy4_hcpre_part_2",
        "kernel_hy4_hcpre_part_3", "kernel_hy4_hcpre_part_4", "kernel_hy4_hcpre_part_5",
        "kernel_hy4_hcpre_part_6", "kernel_hy4_hcpre_part_7", "kernel_hy4_hcpre_part_8"};
    id<MTLBuffer> b[]={wbuf,HY4_TB(x),HY4_TB(hy4_projection)};
    for (uint32_t t=0;t<a.n;) {
        const uint32_t nb=MIN(a.n-t,8u), groups=(a.n-t)/nb;
        NSUInteger o[]={wi,HY4_TO(x)+(NSUInteger)t*a.k*4,HY4_TO(hy4_projection)+(NSUInteger)t*m*a.kc*4};
        if (!hy4_simple_dispatch(part[nb],&a,sizeof a,b,o,3,MTLSizeMake(a.kc,m,groups),
                                 MTLSizeMake(32,1,1),false,0,"Hy4 split K")) return 0;
        t+=groups*nb;
    }
    return 1;
}
static int hy4_f32sk_run(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, id<MTLBuffer> wbuf, NSUInteger wi, uint32_t in_dim, uint32_t out_dim, uint32_t n) {
    hy4_hcpre2_args_host a={.k=in_dim,.m=out_dim,.kc=32,.ks=(in_dim+31)/32,.n=n};
    if (!hy4_parts(x,wbuf,wi,a)) return 0;
    id<MTLBuffer> b[]={HY4_TB(hy4_projection),HY4_TB(out)};
    NSUInteger o[]={HY4_TO(hy4_projection),HY4_TO(out)};
    return hy4_simple_dispatch("kernel_hy4_f32_splitk_reduce",&a,sizeof a,b,o,2,
        MTLSizeMake((NSUInteger)n*out_dim,1,1),MTLSizeMake(64,1,1),true,0,"Hy4 split K reduce");
}
int ds4_gpu_hy4_f32_splitk_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                                  uint64_t w_offset, uint32_t in_dim, uint32_t out_dim, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || n == 0 || out_dim == 0 || in_dim < 1024u) return 0;
    @autoreleasepool {
        uint64_t wi = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, w_offset, (uint64_t)in_dim * out_dim * 4u, &wi);
        if (!wbuf) return 0;
        return hy4_f32sk_run(out, x, wbuf, (NSUInteger)wi, in_dim, out_dim, n);
    }
}
/* the same product with its F32 weight [out_dim][in_dim] in a GPU tensor (llms 12-08, HY4V_LORA: the act adapter's A) */
int ds4_gpu_hy4_f32_splitk_buf_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *w, uint32_t in_dim, uint32_t out_dim, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !w || n == 0 || out_dim == 0 || out_dim > 32u || in_dim < 1024u) return 0;
    @autoreleasepool {
        return hy4_f32sk_run(out, x, ds4_gpu_tensor_buffer(w), (NSUInteger)ds4_gpu_tensor_offset(w), in_dim, out_dim, n);
    }
}
/* y[n][m] += scale * B[m][r] t[n][r] (llms 12-08, HY4V_LORA: the act adapter's second product) */
typedef struct { uint32_t r, m, n; float scale; } hy4_lora_up_args_host;
int ds4_gpu_hy4_lora_up_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *t, const ds4_gpu_tensor *b, uint32_t r, uint32_t m, uint32_t n, float scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!y || !t || !b || !r || !m || !n) return 0;
    @autoreleasepool {
        hy4_lora_up_args_host a = { r, m, n, scale };
        id<MTLBuffer> bb[3] = { ds4_gpu_tensor_buffer(b), ds4_gpu_tensor_buffer(t), ds4_gpu_tensor_buffer(y) };
        NSUInteger oo[3] = { (NSUInteger)ds4_gpu_tensor_offset(b), (NSUInteger)ds4_gpu_tensor_offset(t), (NSUInteger)ds4_gpu_tensor_offset(y) };
        return hy4_simple_dispatch("kernel_hy4_lora_up", &a, sizeof a, bb, oo, 3, MTLSizeMake(m, n, 1), MTLSizeMake(256, 1, 1), true, 0, "Hy4 LoRA up");
    }
}
/* the MMA Q8_0 product for 1-8 rows (HY4_Q8_MMA; llms 12-08): grid ceil(m / 64) threadgroups of 256 threads */
typedef struct { uint32_t k, m, n, x_stride, y_stride, pad_; uint64_t row_bytes; } hy4_q8mma_args_host;
int ds4_gpu_hy4_q8_mma_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                              uint64_t w_offset, uint32_t in_dim, uint32_t out_dim, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || n == 0 || n > 8 || (in_dim % 32u) != 0 || out_dim == 0) return 0;
    @autoreleasepool {
        const uint64_t row_bytes = (uint64_t)in_dim / 32u * 34u;
        uint64_t wi = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, w_offset, row_bytes * out_dim, &wi);
        if (!wbuf) return 0;
        hy4_q8mma_args_host a = { in_dim, out_dim, n, in_dim, out_dim, 0, row_bytes };
        id<MTLBuffer> b[3] = { wbuf, ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_buffer(out) };
        NSUInteger o[3] = { (NSUInteger)wi, (NSUInteger)ds4_gpu_tensor_offset(x), (NSUInteger)ds4_gpu_tensor_offset(out) };
        return hy4_simple_dispatch("kernel_hy4_q8_mma8", &a, sizeof a, b, o, 3, MTLSizeMake((out_dim + 63u) / 64u, 1, 1), MTLSizeMake(256, 1, 1), false,
                                   (256u + 8u * 256u) * sizeof(float), "Hy4 Q8_0 MMA");
    }
}
/* a Q8_0 product whose weight is an engine tensor, not a model range (the draft shortlist head; llms 12-08): kernel_hy4_heads_rows_q8b_<nb> with one
 * 'head' is a matrix-vector product for nb <= 8 rows; more rows in groups of 8 */
int ds4_gpu_hy4_q8_buf_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *w, uint32_t in_dim, uint32_t out_dim, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !w || n == 0 || (in_dim % 32u) != 0) return 0;
    @autoreleasepool {
        const uint64_t row_bytes = (uint64_t)in_dim / 32u * 34u;
        for (uint32_t t0 = 0; t0 < n; t0 += 8u) {
            const uint32_t nb = n - t0 < 8u ? n - t0 : 8u;
            hy4_heads_rows_args_host a = { out_dim, in_dim, 0, 0, row_bytes * out_dim, row_bytes, in_dim, out_dim, nb, 0 };
            char name[48];
            snprintf(name, sizeof name, "kernel_hy4_heads_rows_q8b_%u", nb);
            id<MTLBuffer> b[3] = { ds4_gpu_tensor_buffer(w), ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_buffer(out) };
            NSUInteger o[3] = { (NSUInteger)ds4_gpu_tensor_offset(w), (NSUInteger)ds4_gpu_tensor_offset(x) + (NSUInteger)t0 * in_dim * 4u,
                                (NSUInteger)ds4_gpu_tensor_offset(out) + (NSUInteger)t0 * out_dim * 4u };
            if (!hy4_simple_dispatch(name, &a, sizeof a, b, o, 3, MTLSizeMake((out_dim + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1), false, 0, "Hy4 draft head")) return 0;
        }
        return 1;
    }
}
int ds4_gpu_hy4_key(ds4_gpu_tensor *full, ds4_gpu_tensor *small, uint32_t slot,
                    const ds4_gpu_tensor *raw, const void *map, uint64_t size, uint64_t weight,
                    uint32_t n, uint32_t pos, float base, float eps,
                    const ds4_gpu_tensor *q, ds4_gpu_tensor *dst, uint32_t heads, uint32_t pitch) {
    const uint64_t off=(uint64_t)slot*576, end=off+(uint64_t)n*576;
    if (heads && (!q || !dst || heads>64 || (pitch!=256 && pitch!=576) ||
        ds4_gpu_tensor_bytes(q)<(uint64_t)n*heads*256*4 ||
        ds4_gpu_tensor_bytes(dst)<(uint64_t)n*heads*pitch*4)) return 0;
    if (!n || (!full && !small) || !raw || !map || weight>size || size-weight<512*4 ||
        ds4_gpu_tensor_bytes(raw)<(uint64_t)n*576*4 ||
        (full && ds4_gpu_tensor_bytes(full)<end*4) || (small && ds4_gpu_tensor_bytes(small)<end*2)) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        uint64_t inner=0;
        id<MTLBuffer> w=ds4_gpu_wrap_model_range(map,size,weight,512*4,&inner);
        if (!w) return 0;
        const uint32_t pack=n>=16 && !(heads%4) ? 4 : 1;
        struct { uint32_t pos,mask; float base,eps; uint32_t heads,pitch,pack; }
            a={pos,!!full+2u*!!small,base,eps,heads,pitch,pack};
        id<MTLBuffer> src=HY4_TB(raw);
        id<MTLBuffer> b[]={src,w,full?HY4_TB(full):src,small?HY4_TB(small):src,
                          heads?HY4_TB(q):src,heads?HY4_TB(dst):src};
        NSUInteger o[]={HY4_TO(raw),inner,full?HY4_TO(full)+off*4:0,small?HY4_TO(small)+off*2:0,
                        heads?HY4_TO(q):0,heads?HY4_TO(dst):0};
        return hy4_simple_dispatch("kernel_hy4_key",&a,sizeof a,b,o,6,
            MTLSizeMake(n,1+heads/pack,1),MTLSizeMake(32,1,1),false,0,"Hy4 rotate Q and store keys");
    }
}
typedef struct { uint32_t kvl, kd; } hy4_krow_args_host;
int ds4_gpu_hy4_krow_rows_tensor(ds4_gpu_tensor *krow, const ds4_gpu_tensor *kvn, const ds4_gpu_tensor *kvc, uint32_t kvl, uint32_t kd, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!krow || !kvn || !kvc || n == 0 || kvl >= kd) return 0;
    @autoreleasepool {
        hy4_krow_args_host a = { kvl, kd };
        id<MTLBuffer> b[3] = { ds4_gpu_tensor_buffer(kvn), ds4_gpu_tensor_buffer(kvc), ds4_gpu_tensor_buffer(krow) };
        NSUInteger o[3] = { (NSUInteger)ds4_gpu_tensor_offset(kvn), (NSUInteger)ds4_gpu_tensor_offset(kvc), (NSUInteger)ds4_gpu_tensor_offset(krow) };
        return hy4_simple_dispatch("kernel_hy4_krow_rows", &a, sizeof a, b, o, 3, MTLSizeMake(kd, n, 1), MTLSizeMake(64, 1, 1), true, 0, "Hy4 k rows");
    }
}
/* All fused HC variants share the split-K projection. Only the reduction
 * changes. Form 3 writes a weighted row for the standalone RMS norm. */
static int hy4_pre(unsigned form, ds4_gpu_tensor *nrm, ds4_gpu_tensor *split, ds4_gpu_tensor *cur, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                               uint64_t fn_off, uint64_t scale_off, uint64_t base_off, uint64_t gamma_off, uint32_t n_embd, uint32_t n_hc,
                               uint32_t has_post, float eps_flat, float eps_hc, float magnitude, float eps_norm, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!nrm || !split || !x || n == 0 || n_hc == 0 || n_hc > 4 || n_embd == 0) return 0;
    if (form != 2 && (n > 8 || (n_embd & 3u))) return 0;
    if (form == 3 && (!cur || (n_embd & 255u))) return 0;
    @autoreleasepool {
        const uint32_t k = n_hc * n_embd, m = has_post ? 2u * n_hc : n_hc, kc = 32u, ks = (k + kc - 1u) / kc;
        uint64_t wi = 0, si = 0, bi = 0, gi = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, fn_off, (uint64_t)k * m * 4u, &wi);
        id<MTLBuffer> sbuf = ds4_gpu_wrap_model_range(model_map, model_size, scale_off, (has_post ? 2u : 1u) * 4u, &si);
        id<MTLBuffer> bbuf = ds4_gpu_wrap_model_range(model_map, model_size, base_off, (uint64_t)m * 4u, &bi);
        id<MTLBuffer> gbuf = form == 3 ? nil : ds4_gpu_wrap_model_range(model_map, model_size, gamma_off, (uint64_t)n_embd * 4u, &gi);
        if (!wbuf || !sbuf || !bbuf || (form != 3 && !gbuf)) return 0;
        hy4_hcpre2_args_host a={k,m,kc,ks,n_embd,n_hc,has_post,n,eps_flat,eps_hc,magnitude,eps_norm};
        if (!hy4_parts(x,wbuf,wi,a)) return 0;
        id<MTLBuffer> scratch=HY4_TB(hy4_projection);
        const NSUInteger base=HY4_TO(hy4_projection);
        if (form==3) {
            id<MTLBuffer> b[]={scratch,HY4_TB(x),sbuf,bbuf,HY4_TB(split),HY4_TB(cur)};
            NSUInteger o[]={base,HY4_TO(x),si,bi,HY4_TO(split),HY4_TO(cur)};
            return hy4_simple_dispatch("kernel_hy4_hcpre_wsum",&a,sizeof a,b,o,6,MTLSizeMake(n_embd,n,1),
                                       MTLSizeMake(256,1,1),true,0,"Hy4 HC pre wsum")
                && ds4_gpu_rms_norm_weight_rows_tensor(nrm,cur,model_map,model_size,gamma_off,n_embd,n,eps_norm);
        }
        id<MTLBuffer> b[]={scratch,HY4_TB(x),sbuf,bbuf,gbuf,HY4_TB(split),HY4_TB(nrm)};
        NSUInteger o[]={base,HY4_TO(x),si,bi,gi,HY4_TO(split),HY4_TO(nrm)};
        return hy4_simple_dispatch(form==4 ? "kernel_hy4_hc_prenorm" : "kernel_hy4_hcpre_reduce",
                &a,sizeof a,b,o,7,MTLSizeMake(n,1,1),MTLSizeMake(form==4 ? ds4_gpu_rms_norm_threads(n_embd) : 256,1,1),
                false,0,"Hy4 HC pre reduce");
    }
}
#undef HY4_TB
#undef HY4_TO
int ds4_gpu_hy4_hc_pre2_tensor(ds4_gpu_tensor *nrm, ds4_gpu_tensor *split, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                               uint64_t fn_off, uint64_t scale_off, uint64_t base_off, uint64_t gamma_off, uint32_t n_embd, uint32_t n_hc,
                               uint32_t has_post, float eps_flat, float eps_hc, float magnitude, float eps_norm, uint32_t n) {
    return hy4_pre(2, nrm, split, NULL, x, model_map, model_size,
                   fn_off, scale_off, base_off, gamma_off, n_embd, n_hc, has_post, eps_flat, eps_hc, magnitude, eps_norm, n);
}
int ds4_gpu_hy4_hc_pre3_tensor(ds4_gpu_tensor *nrm, ds4_gpu_tensor *split, ds4_gpu_tensor *cur, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                               uint64_t fn_off, uint64_t scale_off, uint64_t base_off, uint64_t gamma_off, uint32_t n_embd, uint32_t n_hc,
                               uint32_t has_post, float eps_flat, float eps_hc, float magnitude, float eps_norm, uint32_t n) {
    return hy4_pre(3, nrm, split, cur, x, model_map, model_size,
                   fn_off, scale_off, base_off, gamma_off, n_embd, n_hc, has_post, eps_flat, eps_hc, magnitude, eps_norm, n);
}
int ds4_gpu_hy4_hc_pre4_tensor(ds4_gpu_tensor *nrm, ds4_gpu_tensor *split, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                               uint64_t fn_off, uint64_t scale_off, uint64_t base_off, uint64_t gamma_off, uint32_t n_embd, uint32_t n_hc,
                               uint32_t has_post, float eps_flat, float eps_hc, float magnitude, float eps_norm, uint32_t n) {
    return hy4_pre(4, nrm, split, NULL, x, model_map, model_size,
                   fn_off, scale_off, base_off, gamma_off, n_embd, n_hc, has_post, eps_flat, eps_hc, magnitude, eps_norm, n);
}
int ds4_gpu_hy4_resident_router(ds4_gpu_tensor *ids, ds4_gpu_tensor *w, const ds4_gpu_tensor *logits,
                                const void *map, uint64_t size, uint64_t off, float scale, float thr,
                                uint32_t k, uint32_t n, const uint16_t *slot, uint32_t flags,
                                ds4_gpu_tensor *trail, uint32_t layer) {
    @autoreleasepool {
        uint64_t bi=0;
        id<MTLBuffer> bias=ds4_gpu_wrap_model_range(map,size,off,512*sizeof(float),&bi);
        bool recent=(flags&4u)!=0;
        if (!bias || !n || !k || k>16 || !trail || !layer || layer>41 ||
            (recent && (n>8 || k<4))) return 0;
        struct { float scale, threshold; uint32_t width, flags; uint16_t slot[512]; } args={scale,thr,k,flags,{0}};
        memcpy(args.slot,slot,sizeof args.slot);
        id<MTLBuffer> b[]={ds4_gpu_tensor_buffer(logits),bias,ds4_gpu_tensor_buffer(ids),
                           ds4_gpu_tensor_buffer(w),ds4_gpu_tensor_buffer(trail)};
        NSUInteger o[]={ds4_gpu_tensor_offset(logits),bi,ds4_gpu_tensor_offset(ids),ds4_gpu_tensor_offset(w),
                        ds4_gpu_tensor_offset(trail)+(layer-1)*128};
        return hy4_simple_dispatch("kernel_hy4_resident_router",&args,sizeof args,b,o,5,
            MTLSizeMake(recent ? 1 : n,1,1),MTLSizeMake(recent ? n*32 : 32,1,1),false,0,"Hy4 direct resident router");
    }
}
int ds4_gpu_hy4_router_select_cut_tensor(ds4_gpu_tensor *selk, ds4_gpu_tensor *wk,
        const void *model_map, uint64_t model_size, uint64_t bias_offset, const ds4_gpu_tensor *logits,
        float expert_weight_scale, uint32_t k, uint32_t norm, float thr, uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!n_tokens || !k || k>norm || norm>16) return 0;
    @autoreleasepool {
        uint64_t bi=0;
        id<MTLBuffer> bias=ds4_gpu_wrap_model_range(model_map,model_size,bias_offset,512*sizeof(float),&bi);
        if (!bias) return 0;
        struct { float scale,threshold; uint32_t k,norm; } a={expert_weight_scale,thr,k,norm};
        id<MTLBuffer> b[]={ds4_gpu_tensor_buffer(logits),bias,ds4_gpu_tensor_buffer(selk),ds4_gpu_tensor_buffer(wk)};
        NSUInteger o[]={ds4_gpu_tensor_offset(logits),bi,ds4_gpu_tensor_offset(selk),ds4_gpu_tensor_offset(wk)};
        return hy4_simple_dispatch("kernel_hy4_router_select_cut",&a,sizeof a,b,o,4,
            MTLSizeMake(n_tokens,1,1),MTLSizeMake(32,1,1),false,0,"Hy4 rank and cut");
    }
}
/* HY4_GLUE_FUSE bit 8 (llms 12-10): a sublayer's post norm (after an add when b is given) and the stream expand in ONE dispatch, at the norm's own width */
typedef struct { uint32_t n_embd, n_hc, has_add; float eps; } hy4_normexp_args_host;
int ds4_gpu_hy4_norm_expand_rows_tensor(ds4_gpu_tensor *xn, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b, const ds4_gpu_tensor *xo, const ds4_gpu_tensor *split,
                                        const void *model_map, uint64_t model_size, uint64_t gamma_off, uint32_t n_embd, uint32_t n_hc, float eps, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!xn || !a || !xo || !split || n == 0 || n_hc == 0 || n_hc > 4 || (n_embd & 3u) != 0) return 0;
    @autoreleasepool {
        uint64_t gi = 0;
        id<MTLBuffer> gbuf = ds4_gpu_wrap_model_range(model_map, model_size, gamma_off, (uint64_t)n_embd * 4u, &gi);
        if (!gbuf) return 0;
        hy4_normexp_args_host ar = { n_embd, n_hc, b ? 1u : 0u, eps };
        const ds4_gpu_tensor *bb = b ? b : a;
        id<MTLBuffer> bufs[6] = { ds4_gpu_tensor_buffer(a), ds4_gpu_tensor_buffer(bb), gbuf, ds4_gpu_tensor_buffer(split), ds4_gpu_tensor_buffer(xo), ds4_gpu_tensor_buffer(xn) };
        NSUInteger offs[6] = { (NSUInteger)ds4_gpu_tensor_offset(a), (NSUInteger)ds4_gpu_tensor_offset(bb), (NSUInteger)gi, (NSUInteger)ds4_gpu_tensor_offset(split),
                               (NSUInteger)ds4_gpu_tensor_offset(xo), (NSUInteger)ds4_gpu_tensor_offset(xn) };
        return hy4_simple_dispatch("kernel_hy4_norm_expand", &ar, sizeof ar, bufs, offs, 6, MTLSizeMake(n, 1, 1), MTLSizeMake(ds4_gpu_rms_norm_threads(n_embd), 1, 1), false, 0,
                                   "Hy4 norm expand");
    }
}
/* the flash decode (kernel_hy4_fd_part + kernel_hy4_fd_reduce): n query rows, each against its own row range or list, kd 576,
 * vd 512 only.  A query row's blocks depend on its own row count only, so its result is bit-equal whatever the batch; the partials live
 * in a scratch that grows and is never freed (a pending command buffer may still read the old one). */
typedef struct { uint32_t n_head, kd, vd, pos0, window, use_rows, rows_stride, rows_n_fixed, q_row_stride, out_row_stride, block_rows, n_blocks; float scale; } hy4_fd_args_host;
static ds4_gpu_tensor *hy4_fd_po, *hy4_fd_pms;

// Scratch holds the K tile, partial dot products, rescale factors, sums and probabilities.
static inline NSUInteger hy4_attn_memory(unsigned heads) {
    const unsigned prob_bytes=heads==16 ? 2 : 4;
    return 16*576*2+heads*((4*16+2)*4+16*prob_bytes);
}
int ds4_gpu_hy4_fd_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kcache, const void *model_map, uint64_t model_size,
                          uint64_t sinks_offset, uint32_t n_head, uint32_t kd, uint32_t vd, uint32_t pos0, uint32_t window, float scale,
                          const ds4_gpu_tensor *rows, const ds4_gpu_tensor *rows_n, uint32_t rows_n_fixed, uint32_t rows_stride,
                          uint32_t q_row_stride, uint32_t out_row_stride, uint32_t n, uint32_t max_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !q || !kcache || !n_head || kd != 576u || vd != 512u || !n || !max_rows || (rows && !rows_n && !rows_n_fixed)) {
        fprintf(stderr, "hy4 fd: refused (kd %u vd %u n %u max_rows %u rows %d rows_n %d fixed %u): kd 576 and vd 512 only\n",
                kd, vd, n, max_rows, rows != NULL, rows_n != NULL, rows_n_fixed);
        return 0;
    }
    @autoreleasepool {
        const uint32_t hg = (n_head + 7u) / 8u;
        static int br_env = -1;
        if (br_env < 0) { const char *e = getenv("HY4_FD_BR"); br_env = e ? atoi(e) : 0; }
        /* batch-shape-exact blocks: the kernel sizes a query row's blocks from that row's own range (16 rows a block up to 512,
         * then at most 32 blocks); HY4_FD_BR forces a constant block (also exact across batch shapes) */
        const uint32_t br = br_env > 0 ? (((uint32_t)br_env + 7u) & ~7u) : 0u;
        if (!rows && window && window<max_rows) max_rows=window;
        const uint32_t nb = br ? (max_rows + br - 1u) / br : (max_rows <= 512u ? (max_rows + 15u) / 16u : 32u);
        const uint64_t need = (uint64_t)n * nb * n_head * vd * 4u;
        const uint64_t cap = need > (32ull << 20) ? need : (32ull << 20);
        if (!hy4_scratch(&hy4_fd_po,cap) || !hy4_scratch(&hy4_fd_pms,cap / vd * 2u)) return 0;
        uint64_t si = 0;
        id<MTLBuffer> sbuf = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, (uint64_t)n_head * sizeof(float), &si);
        if (!sbuf) return 0;
        hy4_fd_args_host a = { n_head, kd, vd, pos0, window, rows ? 1u : 0u, rows_stride, rows_n_fixed, q_row_stride, out_row_stride, br, nb, scale };
        id<MTLBuffer> b1[6] = { ds4_gpu_tensor_buffer(q), ds4_gpu_tensor_buffer(kcache), rows ? ds4_gpu_tensor_buffer(rows) : ds4_gpu_tensor_buffer(q), rows_n ? ds4_gpu_tensor_buffer(rows_n) : ds4_gpu_tensor_buffer(q), ds4_gpu_tensor_buffer(hy4_fd_po), ds4_gpu_tensor_buffer(hy4_fd_pms) };
        NSUInteger o1[6] = { (NSUInteger)ds4_gpu_tensor_offset(q), (NSUInteger)ds4_gpu_tensor_offset(kcache), rows ? (NSUInteger)ds4_gpu_tensor_offset(rows) : (NSUInteger)ds4_gpu_tensor_offset(q), rows_n ? (NSUInteger)ds4_gpu_tensor_offset(rows_n) : (NSUInteger)ds4_gpu_tensor_offset(q), (NSUInteger)ds4_gpu_tensor_offset(hy4_fd_po), (NSUInteger)ds4_gpu_tensor_offset(hy4_fd_pms) };
        /* HY4_FD_MMA (llms 12-08, apply_fdmma.py; off unless set): the part kernel on simdgroup matrices, 8 heads a threadgroup, the same partials */
        static int fdmma = -1;
        if (fdmma < 0) { const char *e = getenv("HY4_FD_MMA"); fdmma = e && atoi(e) != 0; if (fdmma) HY4_DETAIL("hy4 fd: the part kernel on simdgroup matrices\n"); }
        if (fdmma && (n_head % 8u) == 0) {
            if (!hy4_simple_dispatch("kernel_hy4_fd_part_mma", &a, sizeof a, b1, o1, 6, MTLSizeMake(hg, nb, n), MTLSizeMake(128, 1, 1), false,
                                     hy4_attn_memory(8), "Hy4 flash decode part (MMA)")) return 0;
        } else
        if (!hy4_simple_dispatch("kernel_hy4_fd_part", &a, sizeof a, b1, o1, 6, MTLSizeMake(hg, nb, n), MTLSizeMake(256, 1, 1), false,
                                 (NSUInteger)8u * kd * sizeof(float), "Hy4 flash decode part")) return 0;
        id<MTLBuffer> b2[4] = { ds4_gpu_tensor_buffer(hy4_fd_po), ds4_gpu_tensor_buffer(hy4_fd_pms), sbuf, ds4_gpu_tensor_buffer(out) };
        NSUInteger o2[4] = { (NSUInteger)ds4_gpu_tensor_offset(hy4_fd_po), (NSUInteger)ds4_gpu_tensor_offset(hy4_fd_pms), (NSUInteger)si, (NSUInteger)ds4_gpu_tensor_offset(out) };
        return hy4_simple_dispatch("kernel_hy4_fd_reduce", &a, sizeof a, b2, o2, 4, MTLSizeMake(n_head, n, 1), MTLSizeMake(128, 1, 1), false,
                                   (NSUInteger)nb * sizeof(float), "Hy4 flash decode reduce");
    }
}

/* the serving default's expert cut from a 16-way selection (llms 12-08): kernel_hy4_router_trunc over n rows -- the first k slots, no renormalization,
 * a slot whose weight is not above thr given id -1 and weight 0 */
typedef struct { uint32_t n_used, k; float thr; } hy4_rtrunc_args_host;
int ds4_gpu_hy4_deck_tensor(ds4_gpu_tensor *ids, ds4_gpu_tensor *w, const uint16_t *slot, uint32_t k, uint32_t n, int scale) {
    @autoreleasepool {
        id<MTLBuffer> b[2]={ds4_gpu_tensor_buffer(ids),ds4_gpu_tensor_buffer(w)};
        NSUInteger o[2]={(NSUInteger)ds4_gpu_tensor_offset(ids),(NSUInteger)ds4_gpu_tensor_offset(w)};
        if (scale) {
            if (!k || k>16) return 0;
            uint16_t args[513];
            memcpy(args,slot,512*sizeof(*slot)); args[512]=(uint16_t)k;
            return hy4_simple_dispatch("kernel_hy4_deck_rms",args,sizeof args,b,o,2,
                MTLSizeMake(n,1,1),MTLSizeMake(32,1,1),false,0,"Hy4 resident RMS");
        }
        uint32_t count=k*n;
        return hy4_simple_dispatch("kernel_hy4_deck",slot,512*sizeof(*slot),b,o,2,
            MTLSizeMake(count,1,1),MTLSizeMake(128,1,1),true,0,"Hy4 resident slots");
    }
}

int ds4_gpu_hy4_router_trunc_tensor(ds4_gpu_tensor *selk, ds4_gpu_tensor *wk, const ds4_gpu_tensor *sel16, const ds4_gpu_tensor *w16,
                                    uint32_t n_used, uint32_t k, float thr, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selk || !wk || !sel16 || !w16 || !n_used || !k || k > n_used || !n) return 0;
    @autoreleasepool {
        hy4_rtrunc_args_host a = { n_used, k, thr };
        id<MTLBuffer> b[4] = { ds4_gpu_tensor_buffer(sel16), ds4_gpu_tensor_buffer(w16), ds4_gpu_tensor_buffer(selk), ds4_gpu_tensor_buffer(wk) };
        NSUInteger o[4] = { (NSUInteger)ds4_gpu_tensor_offset(sel16), (NSUInteger)ds4_gpu_tensor_offset(w16), (NSUInteger)ds4_gpu_tensor_offset(selk), (NSUInteger)ds4_gpu_tensor_offset(wk) };
        return hy4_simple_dispatch("kernel_hy4_router_trunc", &a, sizeof a, b, o, 4, MTLSizeMake(k, n, 1), MTLSizeMake(k, 1, 1), true, 0, "Hy4 router trunc");
    }
}

/* the Q8U8 simdgroup-matrix product for any row count (llms 12-08, HY4_Q8U8_LIST; kernel_hy4_q8u8_mm_*): the weight [out_dim][in_dim] in Neon's U8 layout at w_offset
 * (codes out_dim x in_dim bytes, then the fp16 scales out_dim x in_dim / 16 bytes); grid (out_dim / 32, 1, ceil(n / 8)), nsg x 32 threads; nsg from the shape only
 * (Neon's rule: 8 when in_dim >= 8192 and out_dim <= 4096, else 4, else 2, halved while the K blocks are fewer), so a row computes alike at every n; HY4_Q8U8_NSG
 * overrides it; HY4_Q8U8_F16=1 runs Neon's half matrices */
typedef struct { int32_t M, K, B, nb11_elems, ne0, nsg, gz, x_head, dst_head, pad_; uint64_t w_head_bytes; } hy4_u8_args_host;
/* Each SIMD group consumes whole K blocks. Its contribution and reduction
 * order are independent of batch size, including a ragged last tile. */
static int hy4_block_groups(uint32_t k, uint32_t m, int override) {
    int n=(k>=8192 && m<=4096) ? 8 : k>=128 ? 4 : 2;
    if (override==1 || override==2 || override==4 || override==8) n=override;
    while (n>1 && k/32<(uint32_t)n) n/=2;
    return n;
}
static int g_hy4_dot4=-1,g_hy4_dot8=-1;
static uint64_t g_hy4_mv4,g_hy4_mv8;
static int hy4_narrow_rows(int *slot, const char *key) {
    if (*slot<0) {
        const char *v=getenv(key);
        int n=v ? atoi(v) : 0;
        *slot=n>0 && n<=4 ? n : 0;
    }
    return *slot;
}
static int g_hy4_q4_lane;
static uint64_t g_hy4_q4_lane_calls, g_hy4_u8pf64_calls, g_hy4_u8pf64h_calls, g_hy4_q4u4_calls, g_hy4_q4u4_pf;
static void hy4_dense_report(void) {
    if (g_hy4_mv4 || g_hy4_mv8) HY4_DETAIL("hy4 narrow: Q4 %llu Q8 %llu\n",g_hy4_mv4,g_hy4_mv8);
    if (g_hy4_q4_lane_calls) HY4_DETAIL("hy4 Q4 packed 32x32: %llu\n",g_hy4_q4_lane_calls);
    HY4_DETAIL("hy4 64x64: Q8 %llu, per-head %llu, Q4 %llu of %llu\n",
        (unsigned long long)g_hy4_u8pf64_calls,(unsigned long long)g_hy4_u8pf64h_calls,
        (unsigned long long)g_hy4_q4u4_pf,(unsigned long long)g_hy4_q4u4_calls);
}
static int hy4_prefill_rows(bool per_head) {
    static int pf, pfh, ready;
    if (!ready) {
        const char *v=getenv("HY4_U8_PF64"), *h=getenv("HY4_U8_PF64H");
        const char *lane=getenv("DS4_M1_Q4_LANE");
        g_hy4_q4_lane=lane && atoi(lane);
        pf=v ? atoi(v) : 0;
        pfh=h ? atoi(h) : 0;
        atexit(hy4_dense_report);
        ready=1;
    }
    return per_head ? pfh : pf;
}
typedef struct { int32_t K,M,N,nb32,x_row,out_row,gate; } hy4_pf64_args;
/* HY4_Q8U8_F16_PF forces prefill onto the small FP16 kernel. */
static int g_hy4_u8_f16pf = 0;
void ds4_gpu_hy4_set_u8_f16pf(int on) { g_hy4_u8_f16pf = on; }
static int hy4_q8u8_run(ds4_gpu_tensor *out, uint32_t out_head, uint32_t out_row, const ds4_gpu_tensor *x, uint32_t x_head, uint32_t x_row,
                        const void *model_map, uint64_t model_size, uint64_t w_offset, uint32_t M, uint32_t K, uint32_t heads, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !n || !heads || (K % 32u) || (M % 32u) || K < 64u) return 0;
    @autoreleasepool {
        static int f16 = -1, nsg_env = -1, rowfast = -1;
        if (rowfast < 0) { const char *v = getenv("HY4_U8_ROWFAST"); rowfast = v ? atoi(v) != 0 : 1; if (rowfast) HY4_DETAIL("hy4 u8: row tiles fastest in the grid\n"); }   /* default on since 12-08 (hy4_dsu8o_job: prompt x0.750 at 256-row chunks, bitwise); HY4_U8_ROWFAST=0 restores the old order */
        if (f16 < 0) { const char *v = getenv("HY4_Q8U8_F16"); f16 = v && atoi(v) != 0; }
        if (nsg_env < 0) { const char *v = getenv("HY4_Q8U8_NSG"); nsg_env = v ? atoi(v) : 0; }
        const int f16big_ = f16 && g_hy4_u8_f16pf;
        const int nb32 = (int)(K / 32u);
        const int nsg=hy4_block_groups(K,M,nsg_env);
        const uint64_t qbytes = (uint64_t)M * K, head_bytes = qbytes + qbytes / 16u;
        uint64_t wi = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, w_offset, head_bytes * heads, &wi);
        if (!wbuf) return 0;
        const uint32_t gz = (n + 7u) / 8u;
        hy4_u8_args_host a = { (int32_t)M, (int32_t)K, (int32_t)n, (int32_t)x_row, (int32_t)out_row, nsg, (int32_t)gz, (int32_t)x_head, (int32_t)out_head, rowfast ? 1 : 0, head_bytes };
        id<MTLBuffer> b[4] = { wbuf, wbuf, ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_buffer(out) };
        NSUInteger o[4] = { (NSUInteger)wi, (NSUInteger)(wi + qbytes), (NSUInteger)ds4_gpu_tensor_offset(x), (NSUInteger)ds4_gpu_tensor_offset(out) };
        /* HY4_U8_UNROLL=2|4 (llms 12-08, apply_u8unroll.py; 2 BY DEFAULT since hy4_dsu8u_job: bitwise over six runs, the verify x0.965 at 2 and x1.067 at 4; 0 restores
         * the plain kernel): passes of 1-8 rows on the kernels with U K-blocks in flight a simdgroup (bitwise the same) */
        static int unroll = -1;
        if (unroll < 0) { const char *v = getenv("HY4_U8_UNROLL"); unroll = v ? atoi(v) : 2; if (unroll != 2 && unroll != 4) unroll = 0; if (unroll) HY4_DETAIL("hy4 u8: %d K blocks in flight a simdgroup at 1-8 rows\n", unroll); }
        /* HY4_U8_STAGED=N (llms 12-08, apply_u8staged.py; off unless set): 2-D products of N+ rows on kernel_hy4_q8u8_mm_staged -- kernel_mul_mm's
         * float tiles (64 x 32 in threadgroup memory) with the A tile read from the U8 layout: a weight tile read once a 32-row batch tile, not once
         * an 8-row tile (hy4_dsu8pf_job: the float-tile q8_0 products x0.660 of the U8 kernel at 1,024 rows) */
        static int staged = -1;
        if (staged < 0) { const char *v = getenv("HY4_U8_STAGED"); staged = v ? atoi(v) : 0; if (staged > 0) HY4_DETAIL("hy4 u8: staged tiles from %d rows\n", staged); }
        const int pf=hy4_prefill_rows(heads>1);
        if (!f16big_ && pf>0 && n>=(uint32_t)pf && x_row%4==0 && x_head%4==0) {
            const int32_t gzh=(int32_t)((n+63u)/64u);
            if (heads==1) {
                hy4_pf64_args pa={ (int32_t)K,(int32_t)M,(int32_t)n,nb32,(int32_t)x_row,(int32_t)out_row,0 };
                g_hy4_u8pf64_calls++;
                return hy4_simple_dispatch("kernel_hy4_q8u8_pf64", &pa, sizeof pa, b, o, 4,
                        MTLSizeMake((M+63u)/64u,1,gzh),MTLSizeMake(128,1,1),false,0,"Hy4 Q8U8 64 x 64 product");
            }
            typedef struct { int32_t K, M, N, nb32, x_row, out_row, gz, pad; uint64_t head_bytes, x_head, out_head; } hy4_u8ph_args_host;
            hy4_u8ph_args_host ph_ = { (int32_t)K, (int32_t)M, (int32_t)n, nb32, (int32_t)x_row, (int32_t)out_row, gzh, 0, head_bytes, (uint64_t)x_head, (uint64_t)out_head };
            g_hy4_u8pf64h_calls++;
            return hy4_simple_dispatch("kernel_hy4_q8u8_pf64h", &ph_, sizeof ph_, b, o, 4, MTLSizeMake((M + 63u) / 64u, 1, (NSUInteger)heads * (NSUInteger)gzh),
                                       MTLSizeMake(128, 1, 1), false, 0, "Hy4 Q8U8 per-head 64 x 64 product");
        }
        if (staged > 0 && !f16big_ && heads == 1u && n >= (uint32_t)staged && (M % 64u) == 0) {
            typedef struct { int32_t K, M, N, nb32, x_row, out_row, bc_out, pad_; } hy4_u8s_args_host;
            hy4_u8s_args_host sa_ = { (int32_t)K, (int32_t)M, (int32_t)n, nb32, (int32_t)x_row, (int32_t)out_row, (n % 32u) != 0 ? 1 : 0, 0 };
            return hy4_simple_dispatch("kernel_hy4_q8u8_mm_staged", &sa_, sizeof sa_, b, o, 4, MTLSizeMake((n + 31u) / 32u, M / 64u, 1), MTLSizeMake(128, 1, 1), false,
                                       12288u, "Hy4 Q8U8 staged product");
        }
        if (f16 && n<=(uint32_t)hy4_narrow_rows(&g_hy4_dot8,"DS4_M1_DOT8") && !((x_row|x_head)&3)) {
            static const char *names[]={NULL,"kernel_hy4_q8p_1","kernel_hy4_q8p_2","kernel_hy4_q8p_3","kernel_hy4_q8p_4"};
            g_hy4_mv8++;
            return hy4_simple_dispatch(names[n],&a,sizeof a,b,o,4,MTLSizeMake(M/32,1,heads),MTLSizeMake(nsg*32,1,1),
                                       false,n*nsg*128,"Hy4 Q8 narrow");
        }
        const char *kn = f16 ? "kernel_hy4_q8u8_mm_f16" : "kernel_hy4_q8u8_mm_f32";
        if (unroll && n <= 8u) kn = f16 ? (unroll == 4 ? "kernel_hy4_q8u8_mm_f16_u4" : "kernel_hy4_q8u8_mm_f16_u2") : (unroll == 4 ? "kernel_hy4_q8u8_mm_f32_u4" : "kernel_hy4_q8u8_mm_f32_u2");
        return hy4_simple_dispatch(kn, &a, sizeof a, b, o, 4,
                                   rowfast ? MTLSizeMake(gz, M / 32u, heads) : MTLSizeMake(M / 32u, 1, (NSUInteger)heads * gz), MTLSizeMake((NSUInteger)nsg * 32u, 1, 1), false,
                                   (NSUInteger)nsg * 256u * sizeof(float), "Hy4 Q8U8 product");
    }
}
/* Q4U4 stores M*K/2 bytes of codes, then M*K/16 bytes of scales. */
int ds4_gpu_hy4_gather_q4(ds4_gpu_tensor *out, const ds4_gpu_tensor *ids, const void *map, uint64_t size,
                            uint64_t offset, uint32_t K, uint32_t V, uint32_t first, uint32_t rows) {
    if (!out || !ids || !K || !rows || first>V || rows>V-first || ((K|V|first|rows)&31u)) return 0;
    const uint64_t q=(uint64_t)V*K/2, start=(uint64_t)first*K/2;
    const uint64_t plane=ds4_gpu_tensor_bytes(out)/9*8;
    if (plane<(uint64_t)(first+rows)*K/2 || ds4_gpu_tensor_bytes(ids)<(uint64_t)(first+rows)*4) return 0;
    @autoreleasepool {
        uint64_t wi=0;
        id<MTLBuffer> w=ds4_gpu_wrap_model_range(map,size,offset,q+q/8,&wi);
        if (!w) return 0;
        const uint32_t blocks=K/32;
        id<MTLBuffer> b[]={w,w,ds4_gpu_tensor_buffer(ids),ds4_gpu_tensor_buffer(out),ds4_gpu_tensor_buffer(out)};
        const NSUInteger base=ds4_gpu_tensor_offset(out);
        NSUInteger o[]={wi,wi+q,ds4_gpu_tensor_offset(ids)+4ull*first,base+start,base+plane+start/8};
        return hy4_simple_dispatch("kernel_hy4_gather_q4",&blocks,sizeof blocks,b,o,5,
                      MTLSizeMake(rows*blocks,1,1),MTLSizeMake(128,1,1),true,0,"Hy4 gather draft rows");
    }
}
int ds4_gpu_hy4_q4_group(const void *map, uint64_t bytes, const ds4_gpu_tensor *x,
                         uint32_t n, uint32_t k, const uint32_t cols[3], const uint64_t offsets[3],
                         ds4_gpu_tensor *const outputs[3]) {
    // Each group handles one ordinary 32-output tile. The three matrices
    // can be in different Metal views, with no padding between products.
    if (!g_initialized || !x || !n || n>8 || !k || (k&31u)) return 0;
    const int groups=hy4_block_groups(k,cols[0],0);
    hy4_u8_args_host a[3]={0};
    id<MTLBuffer> b[7]={ds4_gpu_tensor_buffer(x)};
    NSUInteger o[7]={ds4_gpu_tensor_offset(x)};
    unsigned tiles=0;
    for (int i=0;i<3;i++) {
        const uint32_t m=cols[i];
        if (!m && i==2) {
            b[3]=b[1]; o[3]=o[1];
            b[6]=b[4]; o[6]=o[4];
            break;
        }
        if (!m || (m&31u) || !outputs[i] || groups!=hy4_block_groups(k,m,0)) return 0;
        uint64_t off=0;
        b[1+i]=ds4_gpu_wrap_model_range(map,bytes,offsets[i],(uint64_t)m*k/16*9,&off);
        if (!b[1+i]) return 0;
        o[1+i]=off;
        b[4+i]=ds4_gpu_tensor_buffer(outputs[i]);
        o[4+i]=ds4_gpu_tensor_offset(outputs[i]);
        a[i]=(hy4_u8_args_host){m,k,n,k,m,groups,1,0,0,0,0};
        tiles+=m/32;
    }
    g_hy4_q4u4_calls+=2+(cols[2]!=0);
    return hy4_simple_dispatch("kernel_hy4_q4_group",a,sizeof a,b,o,7,
             MTLSizeMake(1,tiles,1),MTLSizeMake(groups*32,1,1),false,
             groups*256*sizeof(float),"Hy4 shared-input projections");
}
int ds4_gpu_hy4_q4u4_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                            uint64_t w_offset, uint32_t in_dim, uint32_t out_dim, uint32_t n, unsigned flags, uint32_t draft_rows,
                            const ds4_gpu_tensor *gathered) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t M = gathered ? draft_rows : out_dim, K = in_dim;
    if (!out || !x || !n || (K % 32u) || (M % 32u) || K < 64u) return 0;
    @autoreleasepool {
        static int f16 = -1;
        if (f16 < 0) { const char *v = getenv("HY4_Q8U8_F16"); f16 = v && atoi(v) != 0; }
        const int nb32 = (int)(K / 32u);
        const int nsg=hy4_block_groups(K,M,0);
        /* Only draft proposals omit middle rows. Offsets of the separate
         * code and scale planes always use the full physical vocabulary. */
        const uint32_t emit = draft_rows ? draft_rows : M;
        if (gathered && (!draft_rows || draft_rows>out_dim)) return 0;
        if (draft_rows && (n!=1 || emit%32u || (!gathered && (emit<=1024 || emit>=M)))) return 0;
        const uint64_t qbytes = (uint64_t)M * K / 2u, sbytes = (uint64_t)M * K / 16u;
        uint64_t wi = 0;
        // The gathered plane spans capacity. The grid and the product
        // see only the live rows, even when a previous request used more.
        const uint64_t plane=gathered ? ds4_gpu_tensor_bytes(gathered)/9*8 : qbytes;
        if (plane<qbytes) return 0;
        id<MTLBuffer> wbuf = gathered ? ds4_gpu_tensor_buffer(gathered) :
            ds4_gpu_wrap_model_range(model_map, model_size, w_offset, qbytes + sbytes, &wi);
        if (gathered) wi=ds4_gpu_tensor_offset(gathered);
        if (!wbuf) return 0;
        const uint32_t gz = (n + 7u) / 8u;
        hy4_u8_args_host a = { (int32_t)M, (int32_t)K, (int32_t)n, (int32_t)in_dim, (int32_t)emit, nsg, (int32_t)gz, 0, 0, (int32_t)(flags & 2u), 0 };
        id<MTLBuffer> b[4] = { wbuf, wbuf, ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_buffer(out) };
        NSUInteger o[4] = { (NSUInteger)wi, (NSUInteger)(wi + plane), (NSUInteger)ds4_gpu_tensor_offset(x), (NSUInteger)ds4_gpu_tensor_offset(out) };
        g_hy4_q4u4_calls++;
        const int pf=hy4_prefill_rows(false);
        if (!draft_rows && pf>0 && n>=(uint32_t)pf) {
            hy4_pf64_args pa_ = { (int32_t)K, (int32_t)M, (int32_t)n, nb32, (int32_t)in_dim, (int32_t)out_dim, (int32_t)(flags & 2u) };
            // Reuse the split-K scratch. Every partial projection is reduced
            // in the same call, before the next dense operator can encode.
            if (g_hy4_q4_lane) {
                const NSUInteger packs=(n+7u)/8;
                if (!hy4_scratch(&hy4_projection,packs*K*16)) return 0;
                const NSUInteger start=ds4_gpu_tensor_offset(hy4_projection);
                id<MTLBuffer> v[]={b[2],ds4_gpu_tensor_buffer(hy4_projection)};
                NSUInteger pos[]={o[2],start};
                if (!hy4_simple_dispatch("kernel_hy4_lane_pack",&pa_,sizeof pa_,v,pos,2,
                    MTLSizeMake((nb32+3)/4,packs,1),MTLSizeMake(128,1,1),false,0,"Hy4 Q4 prompt pack")) return 0;
                b[2]=v[1]; o[2]=start;
                g_hy4_q4_lane_calls++;
                return hy4_simple_dispatch("kernel_hy4_lane_pf",&pa_,sizeof pa_,b,o,4,
                    MTLSizeMake((M+63u)/64,1,(n+31u)/32),MTLSizeMake(64,1,1),false,0,"Hy4 Q4 packed product");
            }
            g_hy4_q4u4_pf++;
            return hy4_simple_dispatch("kernel_hy4_q4u4_pf64", &pa_, sizeof pa_, b, o, 4, MTLSizeMake((M + 63u) / 64u, 1, (n + 63u) / 64u), MTLSizeMake(128, 1, 1), false,
                                       0, "Hy4 Q4U4 64 x 64 product");
        }
        if (f16 && n<=(uint32_t)hy4_narrow_rows(&g_hy4_dot4,"DS4_M1_DOT4")) {
            static const char *names[]={NULL,"kernel_hy4_q4p_1","kernel_hy4_q4p_2","kernel_hy4_q4p_3","kernel_hy4_q4p_4"};
            g_hy4_mv4++;
            return hy4_simple_dispatch(names[n],&a,sizeof a,b,o,4,MTLSizeMake(emit/32,1,1),MTLSizeMake(nsg*32,1,1),
                                       false,n*nsg*128,"Hy4 Q4 narrow");
        }
        const char *kernel = f16 ? "kernel_hy4_q4u4_mm_f16" : "kernel_hy4_q4u4_mm_f32";
        return hy4_simple_dispatch(kernel, &a, sizeof a, b, o, 4,
                                   MTLSizeMake(gz, emit / 32u, 1), MTLSizeMake((NSUInteger)nsg * 32u, 1, 1), false,
                                   (NSUInteger)nsg * 256u * sizeof(float), "Hy4 Q4U4 product");
    }
}
int ds4_gpu_hy4_q8u8_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                            uint64_t w_offset, uint32_t in_dim, uint32_t out_dim, uint32_t n) {
    return hy4_q8u8_run(out, 0, out_dim, x, 0, in_dim, model_map, model_size, w_offset, out_dim, in_dim, 1, n);
}
/* the per-head products (llms 12-08): attn_k_b [heads][512][192] and attn_v_b [heads][256][512] in the U8 layout head by head (make_parity_u8_heads.py) */
int ds4_gpu_hy4_q8u8_heads_tensor(ds4_gpu_tensor *out, uint32_t out_head, uint32_t out_row, const ds4_gpu_tensor *x, uint32_t x_head, uint32_t x_row,
                                  const void *model_map, uint64_t model_size, uint64_t w_offset, uint32_t M, uint32_t K, uint32_t heads, uint32_t n) {
    return hy4_q8u8_run(out, out_head, out_row, x, x_head, x_row, model_map, model_size, w_offset, M, K, heads, n);
}

int ds4_gpu_hy4_index_rows(ds4_gpu_tensor *out, const ds4_gpu_tensor *scores,
        uint32_t cols, uint32_t n, uint32_t first, uint32_t pool, uint32_t span) {
    if (!out || !pool || !n || !span || n-1>UINT32_MAX-first ||
        (uint64_t)n*span > ds4_gpu_tensor_bytes(out)/4) return 0;
    const uint32_t last=first+n-1;
    if (scores) {
        if (first<span || span%pool || last/pool!=cols) return 0;
        return ds4_gpu_topk_buffer(out,ds4_gpu_tensor_buffer(scores),ds4_gpu_tensor_offset(scores),
            ds4_gpu_tensor_bytes(scores),cols,n,span/pool-1,first-1,pool,false,span);
    }
    if (last>=span) return 0;
    const uint32_t a[]={first,span};
    id<MTLBuffer> b[]={ds4_gpu_tensor_buffer(out)};
    NSUInteger o[]={ds4_gpu_tensor_offset(out)};
    return hy4_simple_dispatch("kernel_hy4_prefix_rows",a,sizeof a,b,o,1,MTLSizeMake(n,1,1),
                               MTLSizeMake(256,1,1),false,0,"Hy4 prefix rows");
}

/* ---- Hy4 prefill attention on ds4's tiled FlashAttention (llms 12-08, HY4_FA_PREFILL; kernel_flash_attn_ext_f16_dk576_dv512) ----
 * out [n][n_head][512] from q [n][n_head][576] (F32) and the layer's cache kc [cells][576] (F32): the attended cells [k0, pos0 + n) copied to F16 (k0 = 0 with
 * selected lists or a causal layer, the window's first cell otherwise), the mask (kernel_hy4_fa_mask_*), then ds4's DeepSeek prefill steps -- pad, block map,
 * attention with the per-head sinks -- with K rows of 576 halfs whose first 512 are the values. */
static id<MTLBuffer> g_hy4_fa_mask_buffer;
static NSUInteger g_hy4_fa_mask_bytes;
static unsigned long long g_hy4_fa_calls;
static void hy4_fa_report(void) { HY4_DETAIL("hy4 fa: %llu prefill FlashAttention calls\n", g_hy4_fa_calls); }
typedef struct { uint32_t n_keys, k0, p0, window, use_rows, rows_stride, n_rows, rpp; } hy4_fa_mask_args_host;   /* llms 12-08: rpp (HY4_FA_HR) */
static unsigned long long g_hy4_fahr_calls;
static void hy4_fahr_report(void) { HY4_DETAIL("hy4 fa: %llu passes as heads as rows\n", g_hy4_fahr_calls); }
static uint32_t hy4_fahr(uint32_t n, uint32_t n_head) {
    static int on = -1;
    if (on < 0) { const char *v = getenv("HY4_FA_HR"); on = v && atoi(v) != 0; if (on) { atexit(hy4_fahr_report); HY4_DETAIL("hy4 fa: heads as rows for passes under 20 rows (HY4_FA_HR)\n"); } }
    return (on && n < 20u && n_head > 1u) ? n_head : 1u;
}
/* HY4_SPHR_PF (llms 12-08, apply_sphrpf.py; off unless set): an indexed layer's prefill attention over each row's own list (kernel_hy4_sphr: one
 * threadgroup a row and 8 heads, the list in blocks of 16 cells, the F32 cache rows halved when staged, Hy4's sinks) */
typedef struct { uint32_t q_row_stride, out_row_stride, rows_stride; float scale; } hy4_sphr_args_host;
int ds4_gpu_hy4_sphr_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kc, const void *model_map, uint64_t model_size,
                            uint64_t sinks_offset, uint32_t n_head, const ds4_gpu_tensor *rows, const ds4_gpu_tensor *rows_n, uint32_t rows_stride,
                            uint32_t q_row_stride, uint32_t out_row_stride, float scale, uint32_t n, uint32_t cached_half) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !q || !kc || !rows || !rows_n || !n || !n_head || (n_head % 8u)) return 0;
    static int h16=-1;
    if (h16<0) {
        const char *v=getenv("HY4_SPHR16"), *p=getenv("HY4_SPHR_H16");
        h16=v && atoi(v)!=0 && p && atoi(p)!=0;
    }
    const uint32_t heads=h16 && !(n_head%16) ? 16 : 8;
    const char *name=heads==16 ? (cached_half ? "kernel_hy4_sphr16" : "kernel_hy4_sphr16_f32")
                               : (cached_half ? "kernel_hy4_sphr_h" : "kernel_hy4_sphr");
    @autoreleasepool {
        uint64_t si = 0;
        id<MTLBuffer> sb = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, (uint64_t)n_head * 4u, &si);
        if (!sb) return 0;
        hy4_sphr_args_host a = { q_row_stride, out_row_stride, rows_stride, scale };
        id<MTLBuffer> b[6] = { ds4_gpu_tensor_buffer(q), ds4_gpu_tensor_buffer(kc), ds4_gpu_tensor_buffer(rows), ds4_gpu_tensor_buffer(rows_n), sb, ds4_gpu_tensor_buffer(out) };
        NSUInteger o[6] = { (NSUInteger)ds4_gpu_tensor_offset(q), (NSUInteger)ds4_gpu_tensor_offset(kc), (NSUInteger)ds4_gpu_tensor_offset(rows),
                            (NSUInteger)ds4_gpu_tensor_offset(rows_n), (NSUInteger)si, (NSUInteger)ds4_gpu_tensor_offset(out) };
        return hy4_simple_dispatch(name,&a,sizeof a,b,o,6,MTLSizeMake(n,n_head/heads,1),
            MTLSizeMake(16*heads,1,1),false,hy4_attn_memory(heads),"Hy4 indexed prefill");
    }
}
/* F16 keys are written once. A causal window is just two counters. */
int ds4_gpu_hy4_f16_rows_tensor(ds4_gpu_tensor *dst16, uint64_t dst_off_bytes, const ds4_gpu_tensor *src, uint64_t src_off_bytes, uint64_t n_elems) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!n_elems || n_elems>UINT32_MAX ||
        !ds4_gpu_contains(dst16,dst_off_bytes,2*n_elems) ||
        !ds4_gpu_contains(src,src_off_bytes,4*n_elems)) return 0;
    @autoreleasepool {
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (!ds4_gpu_encode_cpy_f32_f16_1d(cb, ds4_gpu_tensor_buffer(src), (NSUInteger)ds4_gpu_tensor_offset(src) + (NSUInteger)src_off_bytes,
                                           ds4_gpu_tensor_buffer(dst16), (NSUInteger)ds4_gpu_tensor_offset(dst16) + (NSUInteger)dst_off_bytes, (uint32_t)n_elems)) return 0;
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 F16 key rows");
    }
}
/* One encoder for absorbed and expanded K/V. The latter has already
 * trimmed k0 and padded its two distinct tensors to full 64-key blocks. */
static int hy4_flash(const ds4_gpu_tensor *kc16, const ds4_gpu_tensor *vh,
        ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kc,
        const void *model_map, uint64_t model_size, uint64_t sinks_offset,
        uint32_t n_head, uint32_t kd, uint32_t vd, uint32_t pos0,
        uint32_t window, float scale, const ds4_gpu_tensor *rows,
        const ds4_gpu_tensor *rows_n, uint32_t rows_stride, uint32_t n,
        uint32_t k0, uint32_t n_keys) {
    const bool mha=vh!=NULL;
    const uint32_t hkv=mha ? n_head : 1, stride=hkv*kd;
    const uint32_t nqptg = 8, ncpsg = 64, nsg = 8;
    const uint32_t hr = mha ? 1u : hy4_fahr(n, n_head), nr = n * hr;   /* llms 12-08 HY4_FA_HR: nr rows of n_head / hr heads */
    if (hr > 1u) g_hy4_fahr_calls++;
    /* Reuse only complete backing tiles. A tight view gets one tail pad.
     * The expanded path already owns padded keys and values per head. */
    const bool use16=kc16 && !rows;
    const uint32_t rounded=(n_keys+63u)&~63u;
    const bool full_tile=use16 && (mha || ((uint64_t)k0+rounded)*kd*2<=kc16->bytes);
    const uint32_t nk=full_tile ? rounded : n_keys;
    const bool has_kvpad=nk%ncpsg!=0, bc_mask=nr%nqptg!=0;
    const NSUInteger row_f16 = (NSUInteger)kd * 2u, mask_bytes = (NSUInteger)nk * nr * 2u, kv_bytes = use16 ? 16u : (NSUInteger)n_keys * row_f16;
    const NSUInteger pad_bytes = has_kvpad ? (NSUInteger)ncpsg * (2u * row_f16 + (rows ? (NSUInteger)nr * 2u : 0u)) : 16u;
    const NSUInteger nblk0 = ((NSUInteger)nk + ncpsg - 1u) / ncpsg, nblk1 = ((NSUInteger)nr + nqptg - 1u) / nqptg;
    const NSUInteger blk_bytes = ds4_gpu_align_up_ns(nblk0 * nblk1, 32u);
    @autoreleasepool {
        if ((!use16 && !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer,&g_flash_attn_kv_bytes,kv_bytes,"ds4_flash_attn_kv_f16")) ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer,&g_flash_attn_pad_bytes,pad_bytes,"ds4_flash_attn_pad")) return 0;
        if (rows && (!ds4_gpu_ensure_scratch_buffer(&g_flash_attn_blk_buffer,&g_flash_attn_blk_bytes,blk_bytes,"ds4_flash_attn_blk") ||
                     !ds4_gpu_ensure_scratch_buffer(&g_hy4_fa_mask_buffer,&g_hy4_fa_mask_bytes,mask_bytes,"hy4_fa_mask"))) return 0;
        uint64_t si = 0;
        id<MTLBuffer> sb = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, (uint64_t)n_head * 4u, &si);
        id<MTLComputePipelineState> pf = !rows ? nil : ds4_gpu_get_pipeline("kernel_hy4_fa_mask_fill"), pr = rows ? ds4_gpu_get_pipeline("kernel_hy4_fa_mask_rows") : nil;
        id<MTLComputePipelineState> pp = has_kvpad ? ds4_gpu_get_flash_attn_pad_pipeline(rows!=NULL, (int32_t)ncpsg) : nil;
        id<MTLComputePipelineState> pb = !rows ? nil : ds4_gpu_get_flash_attn_blk_pipeline((int32_t)nqptg, (int32_t)ncpsg);
        id<MTLComputePipelineState> pa = ds4_gpu_get_flash_attn_pipeline(mha ? "kernel_flash_attn_ext_f16_dk256_dv256" : "kernel_flash_attn_ext_f16_dk576_dv512", rows!=NULL, true, false, false, has_kvpad, bc_mask,
                                                                         (int32_t)stride, (int32_t)stride, (int32_t)nsg);
        if (!sb || (rows && (!pr || !pf || !pb)) || (has_kvpad && !pp) || !pa) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (!use16 && !ds4_gpu_encode_cpy_f32_f16_1d(cb, ds4_gpu_tensor_buffer(kc), (NSUInteger)ds4_gpu_tensor_offset(kc) + (NSUInteger)k0 * kd * 4u,
                                                     g_flash_attn_kv_buffer, 0, n_keys * kd)) return 0;
        id<MTLBuffer> KB = use16 ? ds4_gpu_tensor_buffer(kc16) : g_flash_attn_kv_buffer;
        const NSUInteger KO = use16 ? (NSUInteger)ds4_gpu_tensor_offset(kc16) + (mha ? 0 : (NSUInteger)k0 * row_f16) : 0u;
        id<MTLBuffer> MB=rows ? g_hy4_fa_mask_buffer : KB, BB=rows ? g_flash_attn_blk_buffer : KB;
        hy4_fa_mask_args_host ma = { nk, k0, pos0, window, rows ? 1u : 0u, rows_stride, nr, hr };
        id<MTLComputeCommandEncoder> enc = nil;
        if (rows) {
            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pf];
            [enc setBytes:&ma length:sizeof ma atIndex:0];
            [enc setBuffer:MB offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nk, nr, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pr];
            [enc setBytes:&ma length:sizeof ma atIndex:0];
            [enc setBuffer:MB offset:0 atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(rows) offset:ds4_gpu_tensor_offset(rows) atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(rows_n) offset:ds4_gpu_tensor_offset(rows_n) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(nr, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        if (has_kvpad && !ds4_fa_pad(cb,pp,nk,kd,nr,ncpsg,KB,KO,rows ? MB : nil)) return 0;
        if (rows && !ds4_fa_blocks(cb,pb,nr,nk,MB,BB)) return 0;
        ds4_gpu_flash_attn_vec_args fa=ds4_fa_rows(nr,n_head/hr,kd,nk,scale,true);
        fa.first_query=pos0-k0;
        fa.window=window;
        if (hr>1) {
            fa.nb01=kd*4ull;
            fa.nb02=nr*fa.nb01;
            fa.n_sink_rows=n_head;
        } else if (mha) {
            fa.ne_12_2=hkv;
            fa.ns10=fa.ns20=stride;
            fa.nb11=fa.nb21=stride*2ull;
            fa.nb12=fa.nb22=row_f16;
            fa.nb13=fa.nb23=nk*fa.nb11;
        }
        if (!ds4_fa_tile(cb,pa,&fa,q,KB,KO,vh,rows ? MB : nil,sb,si,rows ? BB : nil,out,
                         ds4_flash_tile_bytes(kd,vd),8)) return 0;
        return ds4_gpu_finish_command_buffer(cb,owned,"Hy4 prefill FlashAttention");
    }
}
int ds4_gpu_hy4_fa_prefill16(const ds4_gpu_tensor *kc16, ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kc, const void *model_map, uint64_t model_size,
                                  uint64_t sinks_offset, uint32_t n_head, uint32_t kd, uint32_t vd, uint32_t pos0, uint32_t window, float scale,
                                  const ds4_gpu_tensor *rows, const ds4_gpu_tensor *rows_n, uint32_t rows_stride, uint32_t q_row_stride,
                                  uint32_t out_row_stride, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!n || !n_head || kd!=576 || vd!=512 || n>UINT32_MAX-pos0 ||
        (uint64_t)n_head*kd>INT32_MAX || (uint64_t)n*n_head>INT32_MAX ||
        q_row_stride!=n_head*kd || out_row_stride!=n_head*vd ||
        !ds4_gpu_contains(q,0,(uint64_t)n*q_row_stride*4) ||
        !ds4_gpu_contains(out,0,(uint64_t)n*out_row_stride*4)) return 0;
    const bool read16=kc16 && !rows;
    const uint64_t used=(uint64_t)(pos0+n)*kd;
    if ((!read16 && used>UINT32_MAX) ||
        !ds4_gpu_contains(read16 ? kc16 : kc,0,used*(read16 ? 2 : 4)) ||
        (rows && (!rows_stride || (uint64_t)n*rows_stride>rows->bytes/4 ||
                  !ds4_gpu_contains(rows_n,0,4ull*n)))) return 0;
    static bool reg = false;
    if (!reg) { reg = true; atexit(hy4_fa_report); }
    g_hy4_fa_calls++;
    /* llms 12-08 (apply_bigchunk.py): a window layer's first key rounded down to the kernel's 64-key block, so a row meets the same absolute key
     * blocks in a chunk of any size (bitwise across chunkings); each tile clips its own causal span */
    const uint32_t k0 = rows ? 0u : (window && pos0 + 1u > window ? ((pos0 + 1u - window) / 64u) * 64u : 0u);
    const uint32_t n_keys = pos0 + n - k0;
    if (n_keys>INT32_MAX-63) return 0;
    /* HY4_FA_VEC=R (llms 12-08, apply_favec.py; off unless set): passes of at most R rows without row lists (the window layers at the verify and the
     * one-row decode) on the vec kernel; HY4_FA_VEC_NWG=32 splits a row's keys over 32 workgroups and a reduce, 1 (default) one threadgroup a row */
    static int favec = -1, favnwg = 1;
    if (favec < 0) {
        const char *v = getenv("HY4_FA_VEC"); favec = v ? atoi(v) : 0; if (favec > 16) favec = 16;
        v = getenv("HY4_FA_VEC_NWG"); favnwg = v && atoi(v) == 32 ? 32 : 1;
        if (favec > 0) HY4_DETAIL("hy4 fa: passes of up to %d rows on the vec kernel at the window layers (%d workgroups a row)\n", favec, favnwg);
    }
    /* HY4_FA_WIN_MMA=1 (llms 12-08, apply_winmma.py; off unless set): the passes HY4_FA_VEC routes here take the MMA kernel below, not the vec kernel */
    static int winmma = -1;
    if (winmma < 0) { const char *v = getenv("HY4_FA_WIN_MMA"); winmma = v && atoi(v) != 0; if (winmma) HY4_DETAIL("hy4 fa: the window layers' decode-shaped passes on the MMA kernel\n"); }
    if (favec > 0 && !winmma && !rows && n <= (uint32_t)favec) {
        const uint32_t C = 32u, nwg = (uint32_t)favnwg, vsg = ds4_gpu_flash_attn_vec_nsg(n_keys, nwg, C);
        const bool kvpad = (n_keys % C) != 0;
        const NSUInteger rf16 = (NSUInteger)kd * 2u, kvbytes = (NSUInteger)n_keys * rf16;
        const NSUInteger pbytes = kvpad ? (NSUInteger)C * 2u * rf16 : 16u;
        const NSUInteger nrows = (NSUInteger)n * n_head;
        const NSUInteger tbytes = nwg > 1u ? nrows * (NSUInteger)vd * nwg * 4u + nrows * 2u * nwg * 4u : 16u;
        @autoreleasepool {
            if ((!kc16 && !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer, &g_flash_attn_kv_bytes, kvbytes, "ds4_flash_attn_kv_f16")) ||
                !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer, &g_flash_attn_pad_bytes, pbytes, "ds4_flash_attn_pad") ||
                !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_tmp_buffer, &g_flash_attn_tmp_bytes, tbytes, "ds4_flash_attn_tmp")) return 0;
            uint64_t vsi = 0;
            id<MTLBuffer> vsb = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, (uint64_t)n_head * 4u, &vsi);
            id<MTLComputePipelineState> vpp = kvpad ? ds4_gpu_get_flash_attn_pad_pipeline(false, (int32_t)C) : nil;
            id<MTLComputePipelineState> vpa = ds4_gpu_get_flash_attn_vec_pipeline("kernel_flash_attn_ext_vec_f16_dk576_dv512", false, true, false, false, kvpad, false,
                                                                                  (int32_t)kd, (int32_t)kd, (int32_t)vsg, (int32_t)nwg);
            id<MTLComputePipelineState> vpr = nwg > 1u ? ds4_gpu_get_flash_attn_reduce_pipeline((int32_t)vd, (int32_t)nwg, false) : nil;
            if (!vsb || (kvpad && !vpp) || !vpa || (nwg > 1u && !vpr)) return 0;
            int vowned = 0;
            id<MTLCommandBuffer> vcb = ds4_gpu_command_buffer(&vowned);
            if (!vcb) return 0;
            if (!kc16 && !ds4_gpu_encode_cpy_f32_f16_1d(vcb, ds4_gpu_tensor_buffer(kc), (NSUInteger)ds4_gpu_tensor_offset(kc) + (NSUInteger)k0 * kd * 4u,
                                               g_flash_attn_kv_buffer, 0, n_keys * kd)) return 0;
            id<MTLBuffer> keys=kc16 ? ds4_gpu_tensor_buffer(kc16) : g_flash_attn_kv_buffer;
            const NSUInteger keyoff=kc16 ? ds4_gpu_tensor_offset(kc16)+k0*rf16 : 0;
            id<MTLComputeCommandEncoder> venc;
            if (kvpad && !ds4_fa_pad(vcb,vpp,n_keys,kd,n,C,keys,keyoff,nil)) return 0;
            ds4_gpu_flash_attn_vec_args va=ds4_fa_rows(n,n_head,kd,n_keys,scale,true);
            va.first_query=pos0-k0;
            va.window=window;
            const NSUInteger vshared = ds4_flash_vec_bytes(vsg);
            venc = ds4_gpu_compute_encoder(vcb);
            [venc setComputePipelineState:vpa];
            [venc setBytes:&va length:sizeof va atIndex:0];
            [venc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
            [venc setBuffer:keys offset:keyoff atIndex:2];
            [venc setBuffer:keys offset:keyoff atIndex:3];
            [venc setBuffer:keys offset:keyoff atIndex:4];
            [venc setBuffer:vsb offset:(NSUInteger)vsi atIndex:5];
            [venc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
            if (nwg > 1u) [venc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:7];
            else [venc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:7];
            [venc setThreadgroupMemoryLength:vshared atIndex:0];
            [venc dispatchThreadgroups:MTLSizeMake(n, n_head, nwg) threadsPerThreadgroup:MTLSizeMake(32, vsg, 1)];
            ds4_gpu_end_compute_encoder(vcb, venc);
            if (nwg > 1u) {
                ds4_gpu_flash_attn_reduce_args vra = { .nrows = (int32_t)nrows };
                venc = ds4_gpu_compute_encoder(vcb);
                [venc setComputePipelineState:vpr];
                [venc setBytes:&vra length:sizeof vra atIndex:0];
                [venc setBuffer:g_flash_attn_tmp_buffer offset:0 atIndex:1];
                [venc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:2];
                [venc dispatchThreadgroups:MTLSizeMake(nrows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32u * nwg, 1, 1)];
                ds4_gpu_end_compute_encoder(vcb, venc);
            }
            return ds4_gpu_finish_command_buffer(vcb, vowned, "Hy4 vec FlashAttention");
        }
    }
    return hy4_flash(kc16,NULL,out,q,kc,model_map,model_size,sinks_offset,n_head,kd,vd,
                     pos0,window,scale,rows,rows_n,rows_stride,n,k0,n_keys);
}
int ds4_gpu_hy4_response_gate(ds4_gpu_tensor *scores, const ds4_gpu_tensor *input, const ds4_gpu_tensor *edges,
                              const ds4_gpu_tensor *route, uint32_t rows, uint32_t width) {
    if (!rows || !width || width>16 || !input || !edges || !route || !scores) return 0;
    if (ds4_gpu_tensor_bytes(scores)<(uint64_t)rows*1952*4 ||
        ds4_gpu_tensor_bytes(input)<(uint64_t)rows*1536*4 ||
        ds4_gpu_tensor_bytes(edges)<(uint64_t)rows*width*8 ||
        ds4_gpu_tensor_bytes(route)<512u*1952*2) return 0;
    @autoreleasepool {
        id<MTLBuffer> b[]={ds4_gpu_tensor_buffer(input),ds4_gpu_tensor_buffer(edges),
                           ds4_gpu_tensor_buffer(route),ds4_gpu_tensor_buffer(scores)};
        NSUInteger o[]={ds4_gpu_tensor_offset(input),ds4_gpu_tensor_offset(edges),
                        ds4_gpu_tensor_offset(route),ds4_gpu_tensor_offset(scores)};
        return hy4_simple_dispatch("kernel_hy4_response_gate",&width,sizeof width,b,o,4,
            MTLSizeMake(rows,1,1),MTLSizeMake(256,1,1),false,0,"Hy4 omitted expert response");
    }
}

int ds4_gpu_hy4_window_kv_tensor(ds4_gpu_tensor *kh, ds4_gpu_tensor *vh, const ds4_gpu_tensor *cache,
                                 const void *map, uint64_t size, uint64_t kw, uint64_t vw,
                                 uint32_t n, uint32_t padded, uint32_t heads) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!kh || !vh || !cache || !heads || heads>64u || !n || padded<n || (padded%64u)) return 0;
    const uint64_t out=(uint64_t)padded*heads*256u*2u;
    const uint64_t bytes=ds4_gpu_tensor_bytes(cache), words=(uint64_t)n*576;
    if (ds4_gpu_tensor_bytes(kh)<out || ds4_gpu_tensor_bytes(vh)<out ||
        (bytes!=2*words && bytes!=4*words)) return 0;
    @autoreleasepool {
        const uint64_t step=512u*17u/16u;
        uint64_t ko=0,vo=0;
        id<MTLBuffer> kb=ds4_gpu_wrap_model_range(map,size,kw,heads*step*192u,&ko);
        id<MTLBuffer> vb=ds4_gpu_wrap_model_range(map,size,vw,heads*step*256u,&vo);
        id<MTLComputePipelineState> pipe=ds4_gpu_get_pipeline(bytes==2*words ? "kernel_hy4_window_kv16" : "kernel_hy4_window_kv");
        if (!kb || !vb || !pipe || pipe.maxTotalThreadsPerThreadgroup<128) return 0;
        int owned=0;
        id<MTLCommandBuffer> cb=ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc=ds4_gpu_compute_encoder(cb);
        uint32_t args[]={n,heads};
        [enc setComputePipelineState:pipe];
        [enc setBytes:args length:sizeof args atIndex:0];
        [enc setBuffer:kb offset:ko atIndex:1];
        [enc setBuffer:vb offset:vo atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(cache) offset:ds4_gpu_tensor_offset(cache) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(kh) offset:ds4_gpu_tensor_offset(kh) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(vh) offset:ds4_gpu_tensor_offset(vh) atIndex:5];
        [enc setThreadgroupMemoryLength:2*64*36*2 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(7,padded/64,heads) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        ds4_gpu_end_compute_encoder(cb,enc);
        return ds4_gpu_finish_command_buffer(cb,owned,"Hy4 packed window K and V");
    }
}

/* ---- llms 12-08 HY4_WIN_DECOMP (apply_windecomp.py): the decompressed window attention's three GPU pieces ---- */
/* out [n][out_dim] (F32) = x [n rows, x_row floats apart, the first in_dim used] times w [out_dim][in_dim] (F16, a tensor), on ds4's tiled F16 product */
int ds4_gpu_hy4_mm_f16w_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, uint32_t x_row, const ds4_gpu_tensor *w, uint32_t in_dim, uint32_t out_dim, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !w || !n || (in_dim % 32u) || x_row < in_dim) return 0;
    @autoreleasepool {
        const bool bc_out = (out_dim % 64u) != 0 || (n % 32u) != 0;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mm_pipeline("kernel_mul_mm_f16_f32", false, bc_out);
        if (!pipeline) return 0;
        ds4_gpu_mul_mm_args args = ds4_gpu_make_mm_args(in_dim, out_dim, n, (uint64_t)in_dim * 2u);
        args.nb11 = (uint64_t)x_row * sizeof(float);
        args.nb12 = args.nb13 = (uint64_t)x_row * n * sizeof(float);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(w) offset:ds4_gpu_tensor_offset(w) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setThreadgroupMemoryLength:6144u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 31u) / 32u, ((NSUInteger)out_dim + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 F16-weight product");
    }
}
typedef struct { uint32_t n_keys, n_keys_pad, n_head, nope, hk, hv, kd, kvl; } hy4_kvd_args_host;
int ds4_gpu_hy4_kv_decomp_tensor(ds4_gpu_tensor *kh, ds4_gpu_tensor *vh, const ds4_gpu_tensor *kn, const ds4_gpu_tensor *vf, const ds4_gpu_tensor *kc,
                                 uint32_t n_keys, uint32_t n_keys_pad, uint32_t n_head, uint32_t nope, uint32_t hk, uint32_t hv, uint32_t kd, uint32_t kvl) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!kh || !vh || !kn || !vf || !kc || !n_keys_pad || !n_head) return 0;
    @autoreleasepool {
        hy4_kvd_args_host a = { n_keys, n_keys_pad, n_head, nope, hk, hv, kd, kvl };
        id<MTLBuffer> b[5] = { ds4_gpu_tensor_buffer(kn), ds4_gpu_tensor_buffer(vf), ds4_gpu_tensor_buffer(kc), ds4_gpu_tensor_buffer(kh), ds4_gpu_tensor_buffer(vh) };
        NSUInteger o[5] = { (NSUInteger)ds4_gpu_tensor_offset(kn), (NSUInteger)ds4_gpu_tensor_offset(vf), (NSUInteger)ds4_gpu_tensor_offset(kc),
                            (NSUInteger)ds4_gpu_tensor_offset(kh), (NSUInteger)ds4_gpu_tensor_offset(vh) };
        return hy4_simple_dispatch("kernel_hy4_kv_decomp", &a, sizeof a, b, o, 5, MTLSizeMake(n_keys_pad, n_head, 1), MTLSizeMake(256, 1, 1), false, 0,
                                   "Hy4 decompressed keys and values");
    }
}
/* out [n][n_head][hd] from q [n][n_head][hd] (F32) and kh / vh [n_keys][n_head][hd] (half, n_keys a multiple of 64): the window and causal mask, the block
 * map, kernel_flash_attn_ext_f16_dk256_dv256 with n_head key / value heads (ne_12_2) and the per-head sinks */
int ds4_gpu_hy4_fa_mha_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kh, const ds4_gpu_tensor *vh, const void *model_map, uint64_t model_size,
                              uint64_t sinks_offset, uint32_t n_head, uint32_t hd, uint32_t pos0, uint32_t k0, uint32_t n_keys, uint32_t window, float scale, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!n || !n_head || hd!=256 || !n_keys || n_keys%64 || k0>pos0 ||
        n_keys>INT32_MAX || (uint64_t)pos0-k0+n>n_keys || n_head>INT32_MAX/hd ||
        (uint64_t)n_head*n>INT32_MAX) return 0;
    const uint64_t width=(uint64_t)n_head*hd;
    if (!ds4_gpu_contains(out,0,n*width*4) || !ds4_gpu_contains(q,0,n*width*4) ||
        !ds4_gpu_contains(kh,0,n_keys*width*2) || !ds4_gpu_contains(vh,0,n_keys*width*2)) return 0;
    return hy4_flash(kh,vh,out,q,NULL,model_map,model_size,sinks_offset,n_head,hd,hd,
                     pos0,window,scale,NULL,NULL,0,n,k0,n_keys);
}

/* ---- llms 12-08 HY4_NGRAM_ROWS / HY4_KPOOL_ROWS (apply_ngrows.py): the per-row n-gram block and the per-group key pooling once over a pass */
typedef struct { uint32_t width, total; } hy4_bcast_rows_args_host;

static int hy4_bcast(const char *kernel, ds4_gpu_tensor *out, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b, uint32_t width, uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !a || !b || width == 0 || rows == 0) return 0;
    const uint64_t total = (uint64_t)width * rows;
    if (total > 0xFFFFFFFFull || ds4_gpu_tensor_bytes(a) < total * 4 || ds4_gpu_tensor_bytes(out) < total * 4 || ds4_gpu_tensor_bytes(b) < (uint64_t)width * 4) {
        fprintf(stderr, "ds4: Hy4 broadcast received undersized buffers\n");
        return 0;
    }
    @autoreleasepool {
        hy4_bcast_rows_args_host args = { width, (uint32_t)total };
        id<MTLBuffer> bufs[] = {ds4_gpu_tensor_buffer(a),ds4_gpu_tensor_buffer(b),ds4_gpu_tensor_buffer(out)};
        NSUInteger offsets[] = {ds4_gpu_tensor_offset(a),ds4_gpu_tensor_offset(b),ds4_gpu_tensor_offset(out)};
        return hy4_simple_dispatch(kernel,&args,sizeof args,bufs,offsets,3,MTLSizeMake(total,1,1),
                                   MTLSizeMake(256,1,1),true,0,kernel);
    }
}
int ds4_gpu_hy4_add_bcast_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b, uint32_t width, uint32_t rows) {
    return hy4_bcast("kernel_hy4_add_bcast_rows", out, a, b, width, rows);
}
int ds4_gpu_hy4_mul_bcast_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b, uint32_t width, uint32_t rows) {
    return hy4_bcast("kernel_hy4_mul_bcast_rows", out, a, b, width, rows);
}

int ds4_gpu_hy4_rms_norm_weight_strided_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                                               uint64_t weight_offset, uint32_t n, uint32_t rows, uint32_t x_stride,
                                               uint32_t y_stride, uint32_t y_col, float eps) {
    return ds4_learned_norm(out,x,model_map,model_size,weight_offset,n,rows,eps,
                              false,x_stride,y_stride,y_col,NULL,NULL);
}

int ds4_gpu_hy4_mtp_norm_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *state, const void *model_map, uint64_t model_size,
        uint64_t x_weight, uint64_t state_weight, uint32_t n, uint32_t rows, float eps) {
    return ds4_gpu_two_norms(out,x,model_map,model_size,x_weight,n,
                             out,state,state_weight,n,rows,eps,true);
}

typedef struct { uint32_t n_embd; float eps; uint32_t n_hc; uint32_t pad; } hy4_engram_mix_rows_args_host;

int ds4_gpu_hy4_engram_mix_rows_tensor(ds4_gpu_tensor *x, const ds4_gpu_tensor *kv, const ds4_gpu_tensor *vn,
                                       const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t hc_scale_offset,
                                       uint32_t n_hc, uint32_t n_embd, uint32_t rows, float eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || !kv || !vn || n_hc == 0 || n_embd == 0 || rows == 0) return 0;
    const uint64_t rb = (uint64_t)n_embd * 4;
    if (ds4_gpu_tensor_bytes(x) < rb * n_hc * rows || ds4_gpu_tensor_bytes(kv) < rb * (n_hc + 1) * rows || ds4_gpu_tensor_bytes(vn) < rb * rows) {
        fprintf(stderr, "ds4: Hy4 n-gram mix (rows) received undersized buffers\n");
        return 0;
    }
    @autoreleasepool {
        uint64_t gi = 0, hi = 0;
        id<MTLBuffer> gbuf = ds4_gpu_wrap_model_range(model_map, model_size, gate_offset, (uint64_t)n_hc * n_embd * sizeof(float), &gi);
        id<MTLBuffer> hbuf = ds4_gpu_wrap_model_range(model_map, model_size, hc_scale_offset, (uint64_t)n_hc * n_embd * sizeof(float), &hi);
        if (!gbuf || !hbuf) return 0;
        hy4_engram_mix_rows_args_host args = { n_embd, eps, n_hc, 0 };
        id<MTLBuffer> b[]={ds4_gpu_tensor_buffer(x),ds4_gpu_tensor_buffer(kv),ds4_gpu_tensor_buffer(vn),gbuf,hbuf};
        NSUInteger o[]={ds4_gpu_tensor_offset(x),ds4_gpu_tensor_offset(kv),ds4_gpu_tensor_offset(vn),gi,hi};
        return hy4_simple_dispatch("kernel_hy4_engram_mix_rows",&args,sizeof args,b,o,5,
            MTLSizeMake(n_hc,rows,1),MTLSizeMake(256,1,1),false,2*256*sizeof(float),"Hy4 n-gram mix");
    }
}

int ds4_gpu_hy4_kpool_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *vals, const ds4_gpu_tensor *gates,
                                  const void *model_map, uint64_t model_size, uint64_t ape_offset, uint64_t norm_offset,
                                  uint32_t in_dim, uint32_t kp, uint32_t row0, uint32_t n_groups, float eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !vals || !gates || in_dim == 0 || in_dim > 1024 || kp == 0 || n_groups == 0) return 0;
    if (ds4_gpu_tensor_bytes(out) < (uint64_t)n_groups * in_dim * 4) { fprintf(stderr, "ds4: Hy4 kpool (rows) received an undersized output\n"); return 0; }
    @autoreleasepool {
        uint64_t ai = 0, ni = 0;
        id<MTLBuffer> abuf = ds4_gpu_wrap_model_range(model_map, model_size, ape_offset, (uint64_t)kp * in_dim * sizeof(float), &ai);
        id<MTLBuffer> nbuf = ds4_gpu_wrap_model_range(model_map, model_size, norm_offset, (uint64_t)in_dim * sizeof(float), &ni);
        if (!abuf || !nbuf) return 0;
        hy4_kpool_args_host args={in_dim,kp,row0,eps};
        NSUInteger nt=32;
        while (nt<in_dim) nt<<=1;
        id<MTLBuffer> b[]={ds4_gpu_tensor_buffer(vals),ds4_gpu_tensor_buffer(gates),abuf,nbuf,ds4_gpu_tensor_buffer(out)};
        NSUInteger o[]={ds4_gpu_tensor_offset(vals),ds4_gpu_tensor_offset(gates),ai,ni,ds4_gpu_tensor_offset(out)};
        return hy4_simple_dispatch("kernel_hy4_kpool_rows",&args,sizeof args,b,o,5,
            MTLSizeMake(n_groups,1,1),MTLSizeMake(nt,1,1),false,nt*sizeof(float),"Hy4 pooled keys");
    }
}

/* ---- llms 12-08 HY4_Q6U6_FILES (apply_q6u6.py): the 6-bit packs, one Metal buffer a mapped file, and their products */
static id<MTLBuffer> g_hy4q6_buf[8];
static int g_hy4q6_nbuf = 0;
static unsigned g_hy4q6_resident;
int ds4_gpu_hy4_q6_attach(const void *map, uint64_t size) {
    if (!g_initialized && !ds4_gpu_init()) return -1;
    if (!map || !size || g_hy4q6_nbuf >= 8) return -1;
    const uint64_t page = (uint64_t)getpagesize(), len = (size + page - 1) / page * page;
    /* On a successful attach the last Metal reference owns the mapping. */
    id<MTLBuffer> b=[g_device newBufferWithBytesNoCopy:(void *)map length:(NSUInteger)len
                           options:ds4_gpu_model_resource_options()
                           deallocator:^(void *p,NSUInteger n) { munmap(p,n); }];
    if (!b) { fprintf(stderr, "ds4: a Hy4 Q6U6 pack of %.2f GiB could not be wrapped\n", (double)size / 1073741824.0); return -1; }
    /* into the model's residency set, as the model views are (ds4_gpu_model_residency_setup): a large shared allocation the driver discovers lazily is paid for
     * in every later command buffer (hy4_dsq6u6_job: draft steps 2.49 -> 3.45 ms and the catch-up x2.5-4 with the packs outside the set) */
    int in_set = 0;
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        static int no_set = -1;
        if (no_set < 0) { const char *v = getenv("HY4_Q6U6_NO_RESIDENCY"); no_set = v && atoi(v) != 0; }
        if (g_model_residency_set && !no_set) {
            id<MTLResidencySet> rs = (id<MTLResidencySet>)g_model_residency_set;
            [rs addAllocation:b];
            [rs commit];
            [rs requestResidency];
            g_hy4q6_resident |= 1u<<g_hy4q6_nbuf;
            in_set = 1;
        }
    }
#endif
    fprintf(stderr, "hy4 q6u6: a pack buffer of %.2f GiB, %s the model residency set\n", (double)len / 1073741824.0, in_set ? "in" : "NOT in");
    g_hy4q6_buf[g_hy4q6_nbuf] = b;
    return g_hy4q6_nbuf++;
}
static int hy4q6_run(id<MTLBuffer> wb, uint64_t off, ds4_gpu_tensor *out, const ds4_gpu_tensor *x, uint32_t K, uint32_t M, uint32_t n) {
    if (!wb || !out || !x || !n || !K || !M || (K % 32u) || (M % 32u)) return 0;
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)n * K * 4 || ds4_gpu_tensor_bytes(out) < (uint64_t)n * M * 4) {
        fprintf(stderr, "ds4: Hy4 Q6U6 product received undersized buffers\n");
        return 0;
    }
    @autoreleasepool {
        static int pfmin = -1;
        if (pfmin < 0) { const char *v = getenv("HY4_Q6U6_PF"); pfmin = v ? atoi(v) : 48; if (pfmin < 9) pfmin = 9; HY4_DETAIL("hy4 q6u6: the 64 x 64 tiles from %d rows\n", pfmin); }
        const uint64_t lohi = (uint64_t)M * K * 3u / 4u;
        const int nb32 = (int)(K / 32u);
        id<MTLBuffer> b[4] = { wb, wb, ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_buffer(out) };
        NSUInteger o[4] = { (NSUInteger)off, (NSUInteger)(off + lohi), (NSUInteger)ds4_gpu_tensor_offset(x), (NSUInteger)ds4_gpu_tensor_offset(out) };
        if (n >= (uint32_t)pfmin) {
            const int gz = (int)((n + 63u) / 64u);
            hy4_pf64_args qa={ (int32_t)K,(int32_t)M,(int32_t)n,nb32,(int32_t)K,(int32_t)M,0 };
            return hy4_simple_dispatch("kernel_hy4_q6_pf64", &qa, sizeof qa, b, o, 4, MTLSizeMake((M + 63u) / 64u, 1, (NSUInteger)gz), MTLSizeMake(128, 1, 1), false,
                                       0, "Hy4 Q6U6 64 x 64 product");
        }
        const int nsg=hy4_block_groups(K,M,n<=4 ? K>=2048u ? 8 : 4 : 0);
        const int gz=(int)((n+7u)/8u);
        hy4_u8_args_host qa={ (int32_t)M,(int32_t)K,(int32_t)n,(int32_t)K,(int32_t)M,nsg,gz,0,0,0,0 };
        if (n>4)
            return hy4_simple_dispatch("kernel_hy4_q6rt1", &qa, sizeof qa, b, o, 4, MTLSizeMake(M / 32u, 1, (NSUInteger)gz), MTLSizeMake((NSUInteger)nsg * 32u, 1, 1), false,
                                       (NSUInteger)nsg * 256u * sizeof(float), "Hy4 Q6U6 product (8-padded tiles)");
        static const char *kn[5] = { NULL, "kernel_hy4_q6p_1", "kernel_hy4_q6p_2", "kernel_hy4_q6p_3", "kernel_hy4_q6p_4" };
        return hy4_simple_dispatch(kn[n], &qa, sizeof qa, b, o, 4, MTLSizeMake(M / 32u, 1, 1), MTLSizeMake((NSUInteger)nsg * 32u, 1, 1), false,
                                   (NSUInteger)n * (NSUInteger)nsg * 32u * sizeof(float), "Hy4 Q6U6 product");
    }
}
int ds4_gpu_hy4_q6u6_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, int fb, uint64_t off, uint32_t K, uint32_t M, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (fb < 0 || fb >= g_hy4q6_nbuf) return 0;
    return hy4q6_run(g_hy4q6_buf[fb], off, out, x, K, M, n);
}
/* the in-place form (HY4_Q6U6_LIST): the Q6U6 bytes sit in the model's own slot of the tensor, read through the model's views */
int ds4_gpu_hy4_q6u6_model_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size, uint64_t woff,
                                  uint32_t K, uint32_t M, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    uint64_t inner = 0;
    id<MTLBuffer> wb = ds4_gpu_wrap_model_range(model_map, model_size, woff, (uint64_t)M * K * 13u / 16u, &inner);
    if (!wb) return 0;
    return hy4q6_run(wb, inner, out, x, K, M, n);
}


/* ---- llms 12-08 HY4_DRAFT_PIPE (apply_draftpipe.py): a batch committed without a wait, waited for by its handle; the GPU pick */
/* One owned completion handle per submitted draft, consumed once. */
void *ds4_gpu_hy4_commit_async(void) {
    if (!g_batch_cb) return NULL;
    ds4_gpu_parallel_ffn_reset_state(YES);
    ds4_gpu_close_batch_encoder();
    id<MTLCommandBuffer> cb = g_batch_cb;
    g_batch_cb = nil;
    g_batch_has_work = NO;
    [cb commit];
    return (__bridge_retained void *)cb;
}
int ds4_gpu_hy4_wait_async(void *h) {
    if (!h) return 0;
    id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)h;
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted;
}
typedef struct { uint32_t n, use_map, slot, pad; } hy4_argmax_args_host;
int ds4_gpu_hy4_argmax_map_tensor(ds4_gpu_tensor *ids, const ds4_gpu_tensor *v, uint32_t n, const ds4_gpu_tensor *map, ds4_gpu_tensor *pick, uint32_t slot) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ids || !v || !pick || n == 0 || ds4_gpu_tensor_bytes(v) < (uint64_t)n * 4 || ds4_gpu_tensor_bytes(pick) < (uint64_t)(slot + 1) * 4) return 0;
    if (map && ds4_gpu_tensor_bytes(map) < (uint64_t)n * 4) return 0;
    @autoreleasepool {
        hy4_argmax_args_host args = { n, map ? 1u : 0u, slot, 0 };
        id<MTLBuffer> b[4] = { ds4_gpu_tensor_buffer(v), ds4_gpu_tensor_buffer(map ? map : v), ds4_gpu_tensor_buffer(ids), ds4_gpu_tensor_buffer(pick) };
        NSUInteger o[4] = { (NSUInteger)ds4_gpu_tensor_offset(v), (NSUInteger)ds4_gpu_tensor_offset(map ? map : v), (NSUInteger)ds4_gpu_tensor_offset(ids),
                            (NSUInteger)ds4_gpu_tensor_offset(pick) };
        return hy4_simple_dispatch("kernel_hy4_argmax_map", &args, sizeof args, b, o, 4, MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1), false, 0, "Hy4 draft pick");
    }
}
/* QK and PV share the actual cache and row indices. Only the per-head
 * half scores survive the first product. */
typedef struct { uint32_t ks, stride; float scale; } hy4_fa2p_args_host;
static id<MTLBuffer> g_hy4_fa2p_slc;
static NSUInteger g_hy4_fa2p_slc_bytes;
static int hy4_fa2p(bool fp32, ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kv,
                    const void *map, uint64_t size, uint64_t off, uint32_t heads,
                    const ds4_gpu_tensor *rows, const ds4_gpu_tensor *counts, uint32_t stride,
                    uint32_t qr, uint32_t yr, float scale, uint32_t max_cells, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !q || !kv || !rows || !counts || heads!=32 || !n || !stride ||
        stride>max_cells || qr!=32*576 || yr!=32*512) return 0;
    @autoreleasepool {
        uint64_t si=0;
        id<MTLBuffer> sinks=ds4_gpu_wrap_model_range(map,size,off,32*4,&si);
        const hy4_fa2p_args_host a={(stride+63)&~63u,stride,scale};
        const NSUInteger bytes=(NSUInteger)n*32*a.ks*2;
        if (!sinks || !ds4_gpu_ensure_scratch_buffer(&g_hy4_fa2p_slc,&g_hy4_fa2p_slc_bytes,bytes,"hy4 scores")) return 0;
        id<MTLBuffer> b[]={ds4_gpu_tensor_buffer(q),ds4_gpu_tensor_buffer(kv),ds4_gpu_tensor_buffer(counts),
                           ds4_gpu_tensor_buffer(rows),g_hy4_fa2p_slc};
        NSUInteger o[]={ds4_gpu_tensor_offset(q),ds4_gpu_tensor_offset(kv),ds4_gpu_tensor_offset(counts),
                        ds4_gpu_tensor_offset(rows),0};
        id<MTLBuffer> s[]={sinks,b[2],b[4]};
        NSUInteger so[]={si,o[2],0};
        MTLSize team=MTLSizeMake(128,1,1), heads8=MTLSizeMake(8,n,1);
        if (!hy4_simple_dispatch(fp32 ? "kernel_hy4_fa2p_qk32" : "kernel_hy4_fa2p_qk",
                &a,sizeof a,b,o,5,MTLSizeMake(a.ks/64,n,1),team,false,0,"Hy4 indexed QK") ||
            !hy4_simple_dispatch("kernel_hy4_fa2p_softmax",&a,sizeof a,s,so,3,heads8,team,false,0,"Hy4 indexed softmax")) return 0;
        b[0]=ds4_gpu_tensor_buffer(out);
        o[0]=ds4_gpu_tensor_offset(out);
        return hy4_simple_dispatch(fp32 ? "kernel_hy4_fa2p_pv32" : "kernel_hy4_fa2p_pv",
                &a,sizeof a,b,o,5,heads8,team,false,0,"Hy4 indexed PV");
    }
}
int ds4_gpu_hy4_fa2p_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kc16, const void *model_map, uint64_t model_size,
                            uint64_t sinks_offset, uint32_t n_head, const ds4_gpu_tensor *rows, const ds4_gpu_tensor *rows_n, uint32_t rows_stride,
                            uint32_t q_row_stride, uint32_t out_row_stride, float scale, uint32_t max_cells, uint32_t n) {
    return hy4_fa2p(false,out,q,kc16,model_map,model_size,sinks_offset,n_head,rows,rows_n,rows_stride,
                     q_row_stride,out_row_stride,scale,max_cells,n);
}
int ds4_gpu_hy4_fa2pg_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kc, const void *model_map, uint64_t model_size,
                             uint64_t sinks_offset, uint32_t n_head, const ds4_gpu_tensor *rows, const ds4_gpu_tensor *rows_n, uint32_t rows_stride,
                             uint32_t q_row_stride, uint32_t out_row_stride, float scale, uint32_t max_cells, uint32_t n) {
    return hy4_fa2p(true,out,q,kc,model_map,model_size,sinks_offset,n_head,rows,rows_n,rows_stride,
                     q_row_stride,out_row_stride,scale,max_cells,n);
}

/* ---- llms 12-09 HY4_COPY_COMPUTE (apply_cpcompute.py; off unless set): ds4_gpu_tensor_copy's 16-byte-aligned copies as kernel_hy4_copy_u4 on the batch's
 * compute encoder -- every ds4_gpu_tensor_copy of the Hy4 path (the per-layer key store, the draft and catch-up state rows) closes the compute pass for a blit
 * pass and opens a new one; a layer-grained timeline put ~18 ms of GPU idle inside a verify among ~42 blits and ~90 passes (hy4_dstllayers_job). Unaligned
 * copies, or a copy outside a batch, stay blits. Exact: the same bytes. ---- */
static unsigned long long g_hy4_cpc_calls = 0, g_hy4_cpc_blits = 0;
static void hy4_cpc_report(void) { HY4_DETAIL("hy4 copy: %llu copies on the compute encoder, %llu left as blits\n", g_hy4_cpc_calls, g_hy4_cpc_blits); }
int ds4_gpu_tensor_copy_compute(ds4_gpu_tensor *dst, uint64_t dst_offset, const ds4_gpu_tensor *src, uint64_t src_offset, uint64_t bytes) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("HY4_COPY_COMPUTE"); on = v && atoi(v) != 0;
        if (on) { HY4_DETAIL("hy4 copy: tensor copies of 16-byte units on the compute encoder\n"); atexit(hy4_cpc_report); }
    }
    if (!on || !dst || !src || bytes == 0 || (bytes % 16u) != 0 || !g_batch_cb ||
        ((uint64_t)ds4_gpu_tensor_offset(dst) + dst_offset) % 16u != 0 || ((uint64_t)ds4_gpu_tensor_offset(src) + src_offset) % 16u != 0) {
        if (on) g_hy4_cpc_blits++;
        return ds4_gpu_tensor_copy(dst, dst_offset, src, src_offset, bytes);
    }
    @autoreleasepool {
        const uint32_t n4 = (uint32_t)(bytes / 16u);
        id<MTLBuffer> b[2] = { ds4_gpu_tensor_buffer(src), ds4_gpu_tensor_buffer(dst) };
        NSUInteger o[2] = { (NSUInteger)((uint64_t)ds4_gpu_tensor_offset(src) + src_offset), (NSUInteger)((uint64_t)ds4_gpu_tensor_offset(dst) + dst_offset) };
        g_hy4_cpc_calls++;
        return hy4_simple_dispatch("kernel_hy4_copy_u4", &n4, sizeof n4, b, o, 2, MTLSizeMake(n4, 1, 1), MTLSizeMake(256, 1, 1), true, 0, "Hy4 copy (compute)");
    }
}

/* Token selection consumes a single ID in DeepSeek and GLM. Only the Hy4
 * verification caller asks for the maximum value alongside each ID. */
static int ds4_row_winners(ds4_gpu_tensor *out, const ds4_gpu_tensor *logits,
                           uint32_t rows, uint32_t width, uint32_t stride) {
    if (!out || !logits || !rows || !width ||
        (uint64_t)rows * width > ds4_gpu_tensor_bytes(logits) / sizeof(float) ||
        (uint64_t)rows * stride > ds4_gpu_tensor_bytes(out) / sizeof(uint32_t)) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        const uint32_t a[] = { width, stride };
        id<MTLBuffer> b[] = { ds4_gpu_tensor_buffer(logits), ds4_gpu_tensor_buffer(out) };
        NSUInteger o[] = { ds4_gpu_tensor_offset(logits), ds4_gpu_tensor_offset(out) };
        return hy4_simple_dispatch("kernel_hy4_row_argmax", a, sizeof a, b, o, 2,
                MTLSizeMake(rows,1,1), MTLSizeMake(1024,1,1), false, 0, "row argmax");
    }
}

int ds4_gpu_argmax_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, uint32_t width) {
    return ds4_row_winners(out, x, 1, width, 1);
}

int ds4_gpu_hy4_row_argmax_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                                  uint32_t rows, uint32_t width) {
    return ds4_row_winners(out, x, rows, width, 2);
}

// Persistent buffers owned by the single Hy4 serving context.
int ds4_gpu_hy4_recur_entry(ds4_gpu_tensor *state, const ds4_gpu_tensor *anchor,
        const ds4_gpu_tensor *weights, ds4_gpu_tensor *pair, ds4_gpu_tensor *scale,
        ds4_gpu_tensor *mid, uint32_t n, uint32_t erase) {
    if(!n || n>UINT32_MAX/4 || !state || !anchor || !weights || !pair || !scale || !mid) return 0;
    const uint32_t rows=n*4, cfg[]={rows,erase};
    if(ds4_gpu_tensor_bytes(anchor)<49152ull*n || ds4_gpu_tensor_bytes(state)<49152ull*n ||
       ds4_gpu_tensor_bytes(weights)<4816896ull || ds4_gpu_tensor_bytes(pair)<98304ull*n ||
       ds4_gpu_tensor_bytes(scale)<32ull*n || ds4_gpu_tensor_bytes(mid)<2048ull*n) return 0;
    @autoreleasepool {
        const ds4_gpu_tensor *t[]={anchor,state,pair,scale,weights,mid};
        id<MTLBuffer> b[6]; NSUInteger o[6];
        for(int i=0;i<6;i++){ b[i]=ds4_gpu_tensor_buffer(t[i]); o[i]=ds4_gpu_tensor_offset(t[i]); }
        if(!hy4_simple_dispatch("kernel_hy4_recur_join",cfg,sizeof cfg,b,o,4,
            MTLSizeMake(rows,1,1),MTLSizeMake(256,1,1),false,0,"Hy4 recurrent normalization"))return 0;
        id<MTLBuffer> down[]={b[4],b[2],b[5]};
        NSUInteger d[]={o[4],o[2],o[5]};
        if(!hy4_simple_dispatch("kernel_hy4_recur_down",cfg,sizeof cfg,down,d,3,
            MTLSizeMake(32,rows,1),MTLSizeMake(128,1,1),false,0,"Hy4 recurrent rank 128"))return 0;
        id<MTLBuffer> up[]={b[4],b[0],b[2],b[3],b[5],b[1]};
        NSUInteger u[]={o[4],o[0],o[2],o[3],o[5],o[1]};
        return hy4_simple_dispatch("kernel_hy4_recur_up",cfg,sizeof cfg,up,u,6,
            MTLSizeMake(12,rows,1),MTLSizeMake(256,1,1),false,0,"Hy4 recurrent update");
    }
}
int ds4_gpu_hy4_recur_mix(ds4_gpu_tensor *out,const ds4_gpu_tensor *base,
        const ds4_gpu_tensor *loop,const ds4_gpu_tensor *once,uint32_t n,float weight) {
    if(!out || !base || !loop || !once || !n) return 0;
    @autoreleasepool {
        const ds4_gpu_tensor *t[]={base,loop,once,out};
        id<MTLBuffer> b[4]; NSUInteger o[4];
        for(int i=0;i<4;i++){
            if(ds4_gpu_tensor_bytes(t[i])<12288ull*n)return 0;
            b[i]=ds4_gpu_tensor_buffer(t[i]); o[i]=ds4_gpu_tensor_offset(t[i]);
        }
        return hy4_simple_dispatch("kernel_hy4_recur_mix",&weight,sizeof weight,b,o,4,
            MTLSizeMake(3*n,1,1),MTLSizeMake(256,1,1),false,0,"Hy4 feedback contrast");
    }
}

/* One Metal encoding worker. Release every replaceable slot after its last
 * fence. Capacity lives on the resource and cannot outlive its allocation. */
void ds4_gpu_hy4_release_scratch(void) {
    ds4_gpu_tensor **slots[] = {
        &hy4n_tables,&hy4g_slots,
        &hy4_projection,&hy4_fd_po,&hy4_fd_pms
    };
    for (size_t i=0; i<sizeof slots/sizeof slots[0]; i++) {
        if (*slots[i]) ds4_gpu_tensor_free(*slots[i]);
        *slots[i]=NULL;
    }
    g_hy4_fa_mask_buffer=g_hy4_fa2p_slc=nil;
    g_hy4_fa_mask_bytes=g_hy4_fa2p_slc_bytes=0;
#if TARGET_OS_OSX
    if (@available(macOS 15.0,*)) {
        id<MTLResidencySet> rs=(id<MTLResidencySet>)g_model_residency_set;
        for (int i=0;i<g_hy4q6_nbuf;i++)
            if (g_hy4q6_resident & (1u<<i)) [rs removeAllocation:g_hy4q6_buf[i]];
        if (g_hy4q6_resident) [rs commit];
    }
#endif
    while (g_hy4q6_nbuf) g_hy4q6_buf[--g_hy4q6_nbuf]=nil;
    g_hy4q6_resident=0;
}
