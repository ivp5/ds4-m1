/* ds4_metal_hy4.inc -- host side of metal/hy4.metal (Hy4-flash, branch hy4); included once at the end of ds4_metal.m. */

/* Single encoding worker. A command captures the MTLBuffer and offset.
 * The wrapper itself never escapes encoding or enters the owned-view table. */
#define HY4_VIEW_POOL_CAP 4096u
static __strong DS4MetalTensor *G_HY4_VIEW_POOL[HY4_VIEW_POOL_CAP];
static uint32_t G_HY4_VIEW_NEXT = 0u;
ds4_gpu_tensor *ds4_gpu_hy4_view_acquire(const ds4_gpu_tensor *base, uint64_t offset, uint64_t bytes) {
    if (!base) return NULL;
    const DS4MetalTensor *base_obj = ds4_gpu_tensor_const_obj(base);
    if (offset > base_obj.bytes || bytes > base_obj.bytes - offset) return NULL;
    if (base_obj.offset > UINT64_MAX - offset) return NULL;
    const uint64_t abs_off = base_obj.offset + offset;
    if (abs_off > (uint64_t)NSUIntegerMax || G_HY4_VIEW_NEXT >= HY4_VIEW_POOL_CAP) return NULL;
    const uint32_t idx = G_HY4_VIEW_NEXT++;
    DS4MetalTensor *v = G_HY4_VIEW_POOL[idx];
    if (!v) {
        v = [DS4MetalTensor new];
        if (!v) { G_HY4_VIEW_NEXT--; return NULL; }
        v.owner = 0;
        G_HY4_VIEW_POOL[idx] = v;
    }
    v.buffer = base_obj.buffer;
    v.offset = abs_off;
    v.bytes = bytes;
    return (__bridge ds4_gpu_tensor *)v;
}
void ds4_gpu_hy4_view_reset(void) {
    for (uint32_t i = 0u; i < G_HY4_VIEW_NEXT; i++) G_HY4_VIEW_POOL[i].buffer = nil;
    G_HY4_VIEW_NEXT = 0u;
}
typedef struct {
    uint32_t n_hc;
    float    eps;
    float    magnitude;
    uint32_t has_post;
} hy4_hc_split_args_host;

typedef struct {
    uint32_t n_head;
    uint32_t kd;
    uint32_t vd;
    uint32_t row0;
    uint32_t n_rows;
    float    scale;
    uint32_t use_rows;
} hy4_mla_attn_args_host;

int ds4_gpu_hy4_hc_split_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *mix, const void *model_map,
                                uint64_t model_size, uint64_t scale_offset, uint64_t base_offset,
                                uint32_t n_hc, float eps, float magnitude, uint32_t has_post) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !mix || n_hc == 0 || n_hc > 16) return 0;
    @autoreleasepool {
        uint64_t si = 0, bi = 0;
        id<MTLBuffer> sbuf = ds4_gpu_wrap_model_range(model_map, model_size, scale_offset, (has_post ? 2u : 1u) * sizeof(float), &si);
        id<MTLBuffer> sbuf2 = nil;
        (void)sbuf2;
        id<MTLBuffer> bbuf = ds4_gpu_wrap_model_range(model_map, model_size, base_offset, (has_post ? 2u : 1u) * n_hc * sizeof(float), &bi);
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_hc_split");
        if (!sbuf || !bbuf || !pipeline) return 0;
        hy4_hc_split_args_host args = { n_hc, eps, magnitude, has_post };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(mix) offset:ds4_gpu_tensor_offset(mix) atIndex:1];
        [enc setBuffer:sbuf offset:(NSUInteger)si atIndex:2];
        [enc setBuffer:bbuf offset:(NSUInteger)bi atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(n_hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_hc, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 HC split");
    }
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

int ds4_gpu_hy4_mla_sink_attn_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kcache,
                                     uint32_t row0, uint32_t n_rows, const ds4_gpu_tensor *rows, const void *model_map, uint64_t model_size,
                                     uint64_t sinks_offset, uint32_t n_head, uint32_t kd, uint32_t vd, float scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !q || !kcache || n_head == 0 || kd == 0 || vd == 0 || vd > kd || n_rows == 0 || n_rows > 8192) return 0;
    @autoreleasepool {
        uint64_t si = 0;
        id<MTLBuffer> sbuf = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, (uint64_t)n_head * sizeof(float), &si);
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_mla_sink_attn");
        if (!sbuf || !pipeline) return 0;
        hy4_mla_attn_args_host args = { n_head, kd, vd, row0, n_rows, scale, rows ? 1u : 0u };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(kcache) offset:ds4_gpu_tensor_offset(kcache) atIndex:2];
        [enc setBuffer:sbuf offset:(NSUInteger)si atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:4];
        if (rows) [enc setBuffer:ds4_gpu_tensor_buffer(rows) offset:ds4_gpu_tensor_offset(rows) atIndex:5];
        else [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:5];
        [enc setThreadgroupMemoryLength:(NSUInteger)(((n_rows * sizeof(float)) + 15u) & ~15u) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_head, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 MLA sink attention");
    }
}

typedef struct {
    uint32_t n_embd;
    float    eps;
} hy4_engram_mix_args_host;

int ds4_gpu_hy4_engram_mix_tensor(ds4_gpu_tensor *x, const ds4_gpu_tensor *kv, const ds4_gpu_tensor *vn,
                                  const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t hc_scale_offset,
                                  uint32_t n_hc, uint32_t n_embd, float eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || !kv || !vn || n_hc == 0 || n_embd == 0) return 0;
    @autoreleasepool {
        uint64_t gi = 0, hi = 0;
        id<MTLBuffer> gbuf = ds4_gpu_wrap_model_range(model_map, model_size, gate_offset, (uint64_t)n_hc * n_embd * sizeof(float), &gi);
        id<MTLBuffer> hbuf = ds4_gpu_wrap_model_range(model_map, model_size, hc_scale_offset, (uint64_t)n_hc * n_embd * sizeof(float), &hi);
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_engram_mix");
        if (!gbuf || !hbuf || !pipeline) return 0;
        hy4_engram_mix_args_host args = { n_embd, eps };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        const NSUInteger nt = 256;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(kv) offset:ds4_gpu_tensor_offset(kv) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(vn) offset:ds4_gpu_tensor_offset(vn) atIndex:3];
        [enc setBuffer:gbuf offset:(NSUInteger)gi atIndex:4];
        [enc setBuffer:hbuf offset:(NSUInteger)hi atIndex:5];
        [enc setThreadgroupMemoryLength:2 * nt * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 n-gram mix");
    }
}

typedef struct {
    uint32_t in_dim;
    uint32_t kp;
    uint32_t row0;
    float    eps;
} hy4_kpool_args_host;

int ds4_gpu_hy4_kpool_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *vals, const ds4_gpu_tensor *gates,
                             const void *model_map, uint64_t model_size, uint64_t ape_offset, uint64_t norm_offset,
                             uint32_t in_dim, uint32_t kp, uint32_t row0, float eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !vals || !gates || in_dim == 0 || in_dim > 1024 || kp == 0) return 0;
    @autoreleasepool {
        uint64_t ai = 0, ni = 0;
        id<MTLBuffer> abuf = ds4_gpu_wrap_model_range(model_map, model_size, ape_offset, (uint64_t)kp * in_dim * sizeof(float), &ai);
        id<MTLBuffer> nbuf = ds4_gpu_wrap_model_range(model_map, model_size, norm_offset, (uint64_t)in_dim * sizeof(float), &ni);
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_kpool");
        if (!abuf || !nbuf || !pipeline) return 0;
        hy4_kpool_args_host args = { in_dim, kp, row0, eps };
        NSUInteger nt = 32;
        while (nt < in_dim) nt <<= 1;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(vals) offset:ds4_gpu_tensor_offset(vals) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(gates) offset:ds4_gpu_tensor_offset(gates) atIndex:2];
        [enc setBuffer:abuf offset:(NSUInteger)ai atIndex:3];
        [enc setBuffer:nbuf offset:(NSUInteger)ni atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:5];
        [enc setThreadgroupMemoryLength:nt * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 kpool");
    }
}

typedef struct {
    uint32_t g_cur;
    uint32_t kp;
    uint32_t pos;
    uint32_t top;
} hy4_group_rows_args_host;


/* group_rows writes one byte per past group plus 257 prefix counts.
 * Metal requires 16-byte alignment per dynamic argument. */
static bool hy4_group_rows_fit(id<MTLComputePipelineState> pipeline, uint32_t groups) {
    const NSUInteger prefix = ((257u * sizeof(uint32_t)) + 15u) & ~(NSUInteger)15u;
    const NSUInteger marks = ((NSUInteger)groups + 15u) & ~(NSUInteger)15u;
    return pipeline.staticThreadgroupMemoryLength + prefix + marks <= g_device.maxThreadgroupMemoryLength;
}

int ds4_gpu_hy4_group_rows_tensor(ds4_gpu_tensor *rows, const ds4_gpu_tensor *chosen, uint32_t g_cur, uint32_t kp,
                                  uint32_t pos, uint32_t top) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!rows || !chosen || g_cur == 0 || kp == 0 || top > g_cur) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_group_rows");
        if (!pipeline || !hy4_group_rows_fit(pipeline, g_cur)) return 0;
        hy4_group_rows_args_host args = { g_cur, kp, pos, top };
        const NSUInteger nt = 256;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(chosen) offset:ds4_gpu_tensor_offset(chosen) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(rows) offset:ds4_gpu_tensor_offset(rows) atIndex:2];
        [enc setThreadgroupMemoryLength:(((nt + 1) * sizeof(uint32_t)) + 15u) & ~(NSUInteger)15u atIndex:0];
        [enc setThreadgroupMemoryLength:((NSUInteger)g_cur + 15u) & ~(NSUInteger)15u atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 group rows");
    }
}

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

/* HY4_LT12_FORM=4: Neon's production T-MAC path (kernel_hy4n_tmac_*, ported from her library; see metal/hy4.metal): the prefilter
 * of the input into 16-entry FP16 tables a token, the fused gate-up-SwiGLU, the prefilter of the mids a (token, slot), the down;
 * then this file's weighted sum.  n_tok tokens, n_used slots each, ids [n_tok][n_used]; k = rows = 1,536.  Its numerics are her
 * FP16 tables' (the serving default's), not the float prefilter of forms 1-3. */
typedef struct { uint32_t D, ne11, t0, ntok, nb11_f32, nb12_f32; int32_t nxp; float gain; uint32_t src1_is_f16; } hy4n_prep_args_host;
typedef struct { uint32_t M, D, ne11, ne20, t0, ntok, nb21_i32, nb1_f32, nb2_f32; int32_t nxp, nsg; uint32_t exp_stride_u2; } hy4n_id_args_host;
typedef struct { uint32_t M, D, ne11, ne20, t0, ntok, nb21_i32, nb1_f32, nb2_f32; int32_t nxp, nsg; uint32_t exp_stride_u2; int32_t has_limit; float limit; } hy4n_gus_args_host;
static ds4_gpu_tensor *hy4n_le1, *hy4n_lo1, *hy4n_le2, *hy4n_lo2;
static uint64_t hy4n_cap1, hy4n_cap2, hy4n_odd1, hy4n_odd2;
static const uint32_t hy4n_taps_hex[12] = { 0xbee2c977u, 0xbedcd815u, 0x3e860109u, 0xbe556a9cu, 0xbe067ca7u, 0xbe60f484u,
                                            0x3c845617u, 0x3dac818cu, 0x3e819306u, 0x3e8a253au, 0x3ef665f9u, 0xbef533e5u };
/* Preserve the Metal resource through the current batch, including
 * command buffers configured for unretained references. */
static int hy4_scratch(ds4_gpu_tensor **slot, uint64_t *capacity, uint64_t need) {
    if (*capacity >= need) return 1;
    ds4_gpu_tensor *next = ds4_gpu_tensor_alloc(need);
    if (!next) return 0;
    if (*slot) {
        [g_transient_buffers addObject:ds4_gpu_tensor_buffer(*slot)];
        ds4_gpu_tensor_free(*slot);
    }
    *slot = next;
    *capacity = need;
    return 1;
}

static int hy4n_tmac_encode(id<MTLCommandBuffer> cb, ds4_gpu_tensor *outs, ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids, const ds4_gpu_tensor *weights,
                            id<MTLBuffer> gbuf, uint64_t gi, id<MTLBuffer> ubuf, uint64_t ui, id<MTLBuffer> dbuf, uint64_t di,
                            uint32_t n_tok, uint32_t n_used, uint32_t k, uint32_t rows, float lim, uint64_t exp_bytes, uint64_t plane_bytes) {
    if (k != 1536u || rows != 1536u || exp_bytes % 8u) return 0;
    const uint64_t tab = 3ull * 2048ull * 2ull;   /* one vector's tables (even or odd): 3 chunks x 2,048 halves */
    const uint64_t need1 = (uint64_t)n_tok * tab, need2 = (uint64_t)n_tok * n_used * tab;
    if (!hy4_scratch(&hy4n_le1, &hy4n_cap1, need1) ||
        !hy4_scratch(&hy4n_lo1, &hy4n_odd1, need1) ||
        !hy4_scratch(&hy4n_le2, &hy4n_cap2, need2) ||
        !hy4_scratch(&hy4n_lo2, &hy4n_odd2, need2)) return 0;
    id<MTLComputePipelineState> ppf = ds4_gpu_get_pipeline("kernel_hy4n_tmac_prefilter");
    id<MTLComputePipelineState> pgus = ds4_gpu_get_pipeline("kernel_hy4n_tmac_gus");
    id<MTLComputePipelineState> pdn = ds4_gpu_get_pipeline("kernel_hy4n_tmac_down");
    if (!ppf || !pgus || !pdn) return 0;
    float alpha[12];
    for (int i = 0; i < 12; i++) memcpy(&alpha[i], &hy4n_taps_hex[i], 4);
    const uint32_t stride_u2 = (uint32_t)(exp_bytes / 8u);
    /* 1. the input's tables, one vector a token */
    hy4n_prep_args_host p1 = { k, 1, 0, n_tok, 0, k, 7, 1.0f, 0 };
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:ppf];
    [enc setBytes:&p1 length:sizeof(p1) atIndex:0];
    [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
    [enc setBytes:alpha length:sizeof(alpha) atIndex:2];
    [enc setBuffer:ds4_gpu_tensor_buffer(hy4n_le1) offset:ds4_gpu_tensor_offset(hy4n_le1) atIndex:3];
    [enc setBuffer:ds4_gpu_tensor_buffer(hy4n_lo1) offset:ds4_gpu_tensor_offset(hy4n_lo1) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(k / 32u, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    /* 2. gate, up and the clamped SwiGLU into mid [tok][slot][rows] */
    hy4n_gus_args_host ga = { rows, k, 1, n_used, 0, n_tok, n_used, rows, n_used * rows, 7, 8, stride_u2, lim > 1e-6f ? 1 : 0, lim };
    enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pgus];
    [enc setBytes:&ga length:sizeof(ga) atIndex:0];
    [enc setBuffer:gbuf offset:(NSUInteger)gi atIndex:1];
    [enc setBuffer:gbuf offset:(NSUInteger)(gi + plane_bytes) atIndex:2];
    [enc setBuffer:ubuf offset:(NSUInteger)ui atIndex:3];
    [enc setBuffer:ubuf offset:(NSUInteger)(ui + plane_bytes) atIndex:4];
    [enc setBuffer:ds4_gpu_tensor_buffer(hy4n_le1) offset:ds4_gpu_tensor_offset(hy4n_le1) atIndex:5];
    [enc setBuffer:ds4_gpu_tensor_buffer(hy4n_lo1) offset:ds4_gpu_tensor_offset(hy4n_lo1) atIndex:6];
    [enc setBuffer:ds4_gpu_tensor_buffer(ids) offset:ds4_gpu_tensor_offset(ids) atIndex:7];
    [enc setBuffer:ds4_gpu_tensor_buffer(mid) offset:ds4_gpu_tensor_offset(mid) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(rows / 64u, 1, (NSUInteger)n_tok * n_used) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    /* 3. the mids' tables, one vector a (token, slot) */
    hy4n_prep_args_host p2 = { rows, n_used, 0, n_tok, rows, n_used * rows, 7, 1.0f, 0 };
    enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:ppf];
    [enc setBytes:&p2 length:sizeof(p2) atIndex:0];
    [enc setBuffer:ds4_gpu_tensor_buffer(mid) offset:ds4_gpu_tensor_offset(mid) atIndex:1];
    [enc setBytes:alpha length:sizeof(alpha) atIndex:2];
    [enc setBuffer:ds4_gpu_tensor_buffer(hy4n_le2) offset:ds4_gpu_tensor_offset(hy4n_le2) atIndex:3];
    [enc setBuffer:ds4_gpu_tensor_buffer(hy4n_lo2) offset:ds4_gpu_tensor_offset(hy4n_lo2) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows / 32u, (NSUInteger)n_tok * n_used, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    /* 4. the down products into outs [tok][slot][rows] */
    hy4n_id_args_host da = { rows, rows, n_used, n_used, 0, n_tok, n_used, rows, weights ? 0u : n_used * rows, 7, 8, stride_u2 };
    enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pdn];
    [enc setBytes:&da length:sizeof(da) atIndex:0];
    [enc setBuffer:dbuf offset:(NSUInteger)di atIndex:1];
    [enc setBuffer:dbuf offset:(NSUInteger)(di + plane_bytes) atIndex:2];
    [enc setBuffer:ds4_gpu_tensor_buffer(hy4n_le2) offset:ds4_gpu_tensor_offset(hy4n_le2) atIndex:3];
    [enc setBuffer:ds4_gpu_tensor_buffer(hy4n_lo2) offset:ds4_gpu_tensor_offset(hy4n_lo2) atIndex:4];
    [enc setBuffer:ds4_gpu_tensor_buffer(ids) offset:ds4_gpu_tensor_offset(ids) atIndex:5];
    [enc setBuffer:ds4_gpu_tensor_buffer(outs) offset:ds4_gpu_tensor_offset(outs) atIndex:6];
    const ds4_gpu_tensor *binding = weights ? weights : x;
    [enc setBuffer:ds4_gpu_tensor_buffer(binding) offset:ds4_gpu_tensor_offset(binding) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(rows / 64u, 1, weights ? n_tok : (NSUInteger)n_tok * n_used) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

/* acc (rows) = sum_k w[k] down_k(swiglu(gate_k(x), up_k(x))) over the n_sel experts in ids, every matrix rows x k = k x rows LT12.
 * Scratch: xe, xo (n_sel x k each), mid and outs (n_sel x rows each). */
int ds4_gpu_hy4_lt12_moe_tensor(ds4_gpu_tensor *acc, const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids, const ds4_gpu_tensor *w,
                                ds4_gpu_tensor *xe, ds4_gpu_tensor *xo, ds4_gpu_tensor *mid, ds4_gpu_tensor *outs,
                                const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
                                uint32_t n_expert, uint32_t n_sel, uint32_t k, uint32_t rows, float lim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!acc || !x || !ids || !w || !xe || !xo || !mid || !outs || n_sel == 0 || k % 256u || rows % 256u || k != rows) return 0;
    @autoreleasepool {
        const uint64_t plane_bytes = (uint64_t)rows * (k / 32u) * 8u, exp_bytes = plane_bytes + (uint64_t)rows * (k / 256u) * 2u;
        const uint64_t tbytes = (uint64_t)n_expert * exp_bytes;
        uint64_t gi = 0, ui = 0, di = 0;
        id<MTLBuffer> gbuf = ds4_gpu_wrap_model_range(model_map, model_size, gate_offset, tbytes, &gi);
        id<MTLBuffer> ubuf = ds4_gpu_wrap_model_range(model_map, model_size, up_offset, tbytes, &ui);
        id<MTLBuffer> dbuf = ds4_gpu_wrap_model_range(model_map, model_size, down_offset, tbytes, &di);
        /* HY4_LT12_V1=1: the first kernels (a SIMD group a row, the lanes on one word at a time); default the coalesced pair (half a
         * SIMD group a row, three words a lane) -- nw must be 48 (k = 1,536) for the coalesced form */
        /* HY4_LT12_FORM: 1 the first kernels (HY4_LT12_V1=1 too), 2 the coalesced pair, 3 (default) a lane a bit position and
         * several rows a SIMD group (kernel_hy4_lt12_gus3 / _down3); forms 2 and 3 need k = 1,536 */
        static int lt12_form = -1;
        if (lt12_form < 0) {
            const char *f = getenv("HY4_LT12_FORM"), *v = getenv("HY4_LT12_V1");
            /* default 4 since 12-07 23:3x: Neon's production T-MAC (hy4_dstmac_job; its harm read hy4_dsf4agree_job behind it) */
            lt12_form = f && *f ? atoi(f) : (v && atoi(v) != 0 ? 1 : 4);
        }
        const int form = k == 1536u ? lt12_form : 1;
        id<MTLComputePipelineState> pgus = ds4_gpu_get_pipeline(form >= 3 ? "kernel_hy4_lt12_gus3" : form == 2 ? "kernel_hy4_lt12_gus2" : "kernel_hy4_lt12_gus");
        id<MTLComputePipelineState> pdn = ds4_gpu_get_pipeline(form >= 3 ? "kernel_hy4_lt12_down3" : form == 2 ? "kernel_hy4_lt12_down2" : "kernel_hy4_lt12_down");
        id<MTLComputePipelineState> pws = ds4_gpu_get_pipeline("kernel_hy4_wsum");
        if (!gbuf || !ubuf || !dbuf || !pws) return 0;
        const uint32_t rows_tg = 32;
        hy4_lt12_gus_args_host ga = { rows, k, rows_tg, lim, exp_bytes, plane_bytes };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (form == 4) {
            if (!hy4n_tmac_encode(cb, outs, mid, x, ids, NULL, gbuf, gi, ubuf, ui, dbuf, di, 1, n_sel, k, rows, lim, exp_bytes, plane_bytes)) return 0;
            const uint32_t wa4[2] = { rows, n_sel };
            id<MTLComputeCommandEncoder> e4 = ds4_gpu_compute_encoder(cb);
            [e4 setComputePipelineState:pws];
            [e4 setBytes:wa4 length:sizeof(wa4) atIndex:0];
            [e4 setBuffer:ds4_gpu_tensor_buffer(outs) offset:ds4_gpu_tensor_offset(outs) atIndex:1];
            [e4 setBuffer:ds4_gpu_tensor_buffer(w) offset:ds4_gpu_tensor_offset(w) atIndex:2];
            [e4 setBuffer:ds4_gpu_tensor_buffer(acc) offset:ds4_gpu_tensor_offset(acc) atIndex:3];
            [e4 dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, e4);
            return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 LT12 experts (T-MAC)");
        }
        if (!pgus || !pdn) return 0;
        if (!hy4_lt12_prefilter(cb, x, xe, xo, k, 1)) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pgus];
        [enc setBytes:&ga length:sizeof(ga) atIndex:0];
        [enc setBuffer:gbuf offset:(NSUInteger)gi atIndex:1];
        [enc setBuffer:ubuf offset:(NSUInteger)ui atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(xe) offset:ds4_gpu_tensor_offset(xe) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(xo) offset:ds4_gpu_tensor_offset(xo) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(ids) offset:ds4_gpu_tensor_offset(ids) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(mid) offset:ds4_gpu_tensor_offset(mid) atIndex:6];
        const uint32_t n_used0 = 0;
        if (form == 3) [enc setBytes:&n_used0 length:sizeof(n_used0) atIndex:7];
        [enc setThreadgroupMemoryLength:(NSUInteger)2u * k * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows / rows_tg, n_sel, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!hy4_lt12_prefilter(cb, mid, xe, xo, rows, n_sel)) return 0;
        hy4_lt12_gus_args_host gd = ga;
        if (form == 3) gd.rows_tg = 64;
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pdn];
        [enc setBytes:&gd length:sizeof(gd) atIndex:0];
        [enc setBuffer:dbuf offset:(NSUInteger)di atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(xe) offset:ds4_gpu_tensor_offset(xe) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(xo) offset:ds4_gpu_tensor_offset(xo) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(ids) offset:ds4_gpu_tensor_offset(ids) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(outs) offset:ds4_gpu_tensor_offset(outs) atIndex:5];
        [enc setThreadgroupMemoryLength:(NSUInteger)2u * k * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows / gd.rows_tg, n_sel, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        const uint32_t wa[2] = { rows, n_sel };
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pws];
        [enc setBytes:wa length:sizeof(wa) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(outs) offset:ds4_gpu_tensor_offset(outs) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(w) offset:ds4_gpu_tensor_offset(w) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(acc) offset:ds4_gpu_tensor_offset(acc) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 LT12 experts");
    }
}

/* ---- every head's product in one dispatch, and the query's rope part of every head (port step 4b) ---- */
typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t x_stride;
    uint32_t out_stride;
    uint64_t head_bytes;
    uint64_t row_bytes;
} hy4_heads_args_host;

int ds4_gpu_hy4_heads_mv_tensor(ds4_gpu_tensor *out, uint32_t out_stride, const ds4_gpu_tensor *x, uint32_t x_stride,
                                const void *model_map, uint64_t model_size, uint64_t w_offset, uint32_t w_type,
                                uint32_t rows, uint32_t cols, uint32_t heads) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || rows == 0 || cols == 0 || heads == 0) return 0;
    const char *name = NULL;
    uint64_t row_bytes = 0;
    switch (w_type) {
    case 8:  if (cols % 32u) return 0; name = "kernel_hy4_heads_q8"; row_bytes = (uint64_t)cols / 32u * 34u; break;   /* Q8_0 */
    case 30: name = "kernel_hy4_heads_bf16"; row_bytes = (uint64_t)cols * 2u; break;                               /* BF16 */
    case 1:  name = "kernel_hy4_heads_f16"; row_bytes = (uint64_t)cols * 2u; break;                                /* F16 */
    case 0:  name = "kernel_hy4_heads_f32"; row_bytes = (uint64_t)cols * 4u; break;                                /* F32 */
    default: return 0;
    }
    @autoreleasepool {
        const uint64_t head_bytes = row_bytes * rows;
        uint64_t wi = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, w_offset, head_bytes * heads, &wi);
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(name);
        if (!wbuf || !pipeline) return 0;
        hy4_heads_args_host args = { rows, cols, x_stride, out_stride, head_bytes, row_bytes };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:wbuf offset:(NSUInteger)wi atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 7u) / 8u, heads, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 heads product");
    }
}

typedef struct {
    uint32_t src_stride;
    uint32_t src_off;
    uint32_t dst_stride;
    uint32_t dst_off;
    uint32_t n_rot;
    uint32_t pos;
    float    base;
} hy4_qrot_args_host;

int ds4_gpu_hy4_qrot_tensor(ds4_gpu_tensor *qabs, const ds4_gpu_tensor *qh, uint32_t heads, uint32_t src_stride, uint32_t src_off,
                            uint32_t dst_stride, uint32_t dst_off, uint32_t n_rot, uint32_t pos, float base) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!qabs || !qh || heads == 0 || n_rot == 0 || (n_rot & 1u)) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_qrot");
        if (!pipeline) return 0;
        hy4_qrot_args_host args = { src_stride, src_off, dst_stride, dst_off, n_rot, pos, base };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(qh) offset:ds4_gpu_tensor_offset(qh) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(qabs) offset:ds4_gpu_tensor_offset(qabs) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n_rot / 2u, heads, 1) threadsPerThreadgroup:MTLSizeMake(n_rot / 2u, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 q rope");
    }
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

/* ---- the hyper-connection pre-mix in one dispatch (kernel_hy4_hc_pre; port step 4b) ---- */
typedef struct {
    uint32_t n_embd;
    uint32_t n_hc;
    float    rms_eps;
    float    hc_eps;
    float    magnitude;
    uint32_t has_post;
} hy4_hc_pre_args_host;

int ds4_gpu_hy4_hc_pre_tensor(ds4_gpu_tensor *nrm, ds4_gpu_tensor *split, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                              uint64_t fn_offset, uint64_t scale_offset, uint64_t base_offset, uint64_t normw_offset,
                              uint32_t n_embd, uint32_t n_hc, float rms_eps, float hc_eps, float magnitude, uint32_t has_post) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!nrm || !split || !x || n_hc == 0 || n_hc > 4 || n_embd == 0 || n_embd > 8192) return 0;
    @autoreleasepool {
        const uint32_t mo = has_post ? 2u * n_hc : n_hc;
        uint64_t fi = 0, si = 0, bi = 0, ni = 0;
        id<MTLBuffer> fbuf = ds4_gpu_wrap_model_range(model_map, model_size, fn_offset, (uint64_t)mo * n_hc * n_embd * sizeof(float), &fi);
        id<MTLBuffer> sbuf = ds4_gpu_wrap_model_range(model_map, model_size, scale_offset, (has_post ? 2u : 1u) * sizeof(float), &si);
        id<MTLBuffer> bbuf = ds4_gpu_wrap_model_range(model_map, model_size, base_offset, (uint64_t)mo * sizeof(float), &bi);
        id<MTLBuffer> nbuf = ds4_gpu_wrap_model_range(model_map, model_size, normw_offset, (uint64_t)n_embd * sizeof(float), &ni);
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_hc_pre");
        if (!fbuf || !sbuf || !bbuf || !nbuf || !pipeline) return 0;
        hy4_hc_pre_args_host args = { n_embd, n_hc, rms_eps, hc_eps, magnitude, has_post };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:fbuf offset:(NSUInteger)fi atIndex:2];
        [enc setBuffer:sbuf offset:(NSUInteger)si atIndex:3];
        [enc setBuffer:bbuf offset:(NSUInteger)bi atIndex:4];
        [enc setBuffer:nbuf offset:(NSUInteger)ni atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(split) offset:ds4_gpu_tensor_offset(split) atIndex:6];
        [enc setBuffer:ds4_gpu_tensor_buffer(nrm) offset:ds4_gpu_tensor_offset(nrm) atIndex:7];
        [enc setThreadgroupMemoryLength:(32u * 9u + 16u) * sizeof(float) atIndex:0];
        [enc setThreadgroupMemoryLength:(((NSUInteger)n_embd * sizeof(float)) + 15u) & ~(NSUInteger)15u atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 HC pre-mix");
    }
}

/* ==== THE MULTI-ROW PASS (port step 4c; llms 12-07): host side of the *_rows kernels ==== */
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
    for (int i = 0; i < n_bufs; i++) [enc setBuffer:bufs[i] offset:offs[i] atIndex:(NSUInteger)(i + 1)];
    if (tg_mem0) [enc setThreadgroupMemoryLength:((tg_mem0 + 15u) & ~(NSUInteger)15u) atIndex:0];
    if (threads) [enc dispatchThreads:grid threadsPerThreadgroup:tgsize];
    else [enc dispatchThreadgroups:grid threadsPerThreadgroup:tgsize];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned, label);
}
#define HY4_TB(t) ds4_gpu_tensor_buffer(t)
#define HY4_TO(t) (NSUInteger)ds4_gpu_tensor_offset(t)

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

typedef struct { uint32_t n_head; uint32_t kd; uint32_t vd; uint32_t pos0; uint32_t window; float scale; uint32_t use_rows; uint32_t rows_stride; uint32_t q_row_stride; uint32_t out_row_stride; } hy4_mla_rows_args_host;
int ds4_gpu_hy4_mla_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kcache, const void *model_map, uint64_t model_size,
                                uint64_t sinks_offset, uint32_t n_head, uint32_t kd, uint32_t vd, uint32_t pos0, uint32_t window, float scale,
                                const ds4_gpu_tensor *rows, const ds4_gpu_tensor *rows_n, uint32_t rows_stride,
                                uint32_t q_row_stride, uint32_t out_row_stride, uint32_t n, uint32_t max_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !q || !kcache || !n_head || !n || !max_rows || max_rows > 8192 || (rows && !rows_n)) return 0;
    @autoreleasepool {
        uint64_t si = 0;
        id<MTLBuffer> sbuf = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, (uint64_t)n_head * sizeof(float), &si);
        if (!sbuf) return 0;
        hy4_mla_rows_args_host a = { n_head, kd, vd, pos0, window, scale, rows ? 1u : 0u, rows_stride, q_row_stride, out_row_stride };
        id<MTLBuffer> b[6] = { HY4_TB(q), HY4_TB(kcache), sbuf, HY4_TB(out), rows ? HY4_TB(rows) : HY4_TB(q), rows_n ? HY4_TB(rows_n) : HY4_TB(q) };
        NSUInteger o[6] = { HY4_TO(q), HY4_TO(kcache), (NSUInteger)si, HY4_TO(out), rows ? HY4_TO(rows) : HY4_TO(q), rows_n ? HY4_TO(rows_n) : HY4_TO(q) };
        return hy4_simple_dispatch("kernel_hy4_mla_sink_attn_rows", &a, sizeof a, b, o, 6, MTLSizeMake(n_head, n, 1), MTLSizeMake(256, 1, 1), false,
                                   (NSUInteger)max_rows * sizeof(float), "Hy4 MLA rows");
    }
}

/* acc [n][rows] = sum_k w[t][k] down_k(swiglu(gate_k(x_t), up_k(x_t))) over the n_used experts of each row t; ids / w [n][n_used];
 * scratch xe / xo at least n x n_used x max(k, rows) each, mid and outs n x n_used x rows */
/* HY4_GRPEXP=R (llms 12-08, apply_grpexp.py; off unless set): a pass of R or more rows runs the trunk's LT12 experts on the vendor shim's grouped prefill
 * kernels (k_my_gus_w32 / k_my_dn_cw, NEON_PFX bits 1-2, renamed kernel_hy4g_gus / kernel_hy4g_dn): each expert's weights dequantized once a tile of up to
 * 32 of its (row, slot) pairs into half tiles, simdgroup MMA with half accumulators (the vendor's precision class); kernel_hy4g_tiles builds the tiles,
 * one thread a bucket, pairs in row order (deterministic) */
static ds4_gpu_tensor *hy4g_slots, *hy4g_tiles, *hy4g_cnt, *hy4g_tbig, *hy4g_tfew, *hy4g_thot;
static uint64_t g_hy4g_few = 0, hy4g_cap_f = 0;
static uint64_t hy4g_cap_s, hy4g_cap_t, g_hy4g_calls, g_hy4g_pair, g_hy4g_tpar;
static void hy4g_report(void) { fprintf(stderr, "hy4 grpexp: %llu layer passes on the grouped kernels (pair %llu, parallel tiles %llu, few-row passes %llu)\n", (unsigned long long)g_hy4g_calls,
                                        (unsigned long long)g_hy4g_pair, (unsigned long long)g_hy4g_tpar, (unsigned long long)g_hy4g_few); }
/* HY4_GRPEXP_PAIR / HY4_GRPEXP_TPAR (llms 12-08, apply_grppair.py; off unless set): the pair-table kernels; the three-pass tile builder */
static int hy4g_pair(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_GRPEXP_PAIR"); v = e && atoi(e) != 0; if (v) fprintf(stderr, "hy4 grpexp: the half2 pair-table kernels\n"); }
    return v;
}
static int hy4g_tpar(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_GRPEXP_TPAR"); v = e && atoi(e) != 0; if (v) fprintf(stderr, "hy4 grpexp: tiles in three passes over 17 threadgroups\n"); }
    return v;
}
static int hy4g_fewmax(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_GRPEXP_FEW"); v = e ? atoi(e) : 0; if (v < 0 || v > 8) v = 0; if (v) fprintf(stderr, "hy4 grpexp: the default's few-row path for tiles of 1..%d rows\n", v); }
    return v;
}
static int hy4g_f32(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_GRPEXP_F32"); v = e && atoi(e) != 0; if (v) fprintf(stderr, "hy4 grpexp: float accumulators\n"); }
    return v;
}
static int hy4g_on(uint32_t n) {
    static int rows = -1;
    if (rows < 0) {
        const char *v = getenv("HY4_GRPEXP"); rows = v ? atoi(v) : 0; if (rows < 0) rows = 0;
        if (rows > 0) { atexit(hy4g_report); fprintf(stderr, "hy4 grpexp: grouped experts from %d rows\n", rows); }
    }
    return rows > 0 && n >= (uint32_t)rows;
}
typedef struct { uint32_t M, K, ne11, ne20, ne21, nb11_elem, nb12_elem, nb1_f32, nb2_f32, exp_stride_u2; float gain; uint32_t src1_is_f16; } hy4g_mm_args_host;
typedef struct { uint32_t M, K, ne11, ne20, ne21, nb11_f32, nb12_f32, nb1_elem, nb2_elem, exp_stride_u2; float gain; uint32_t dst_is_f16; int32_t has_limit; float limit; } hy4g_gus_args_host;
static int hy4g_encode(id<MTLCommandBuffer> cb, ds4_gpu_tensor *outs, ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids,
                       id<MTLBuffer> gbuf, uint64_t gi, id<MTLBuffer> ubuf, uint64_t ui, id<MTLBuffer> dbuf, uint64_t di,
                       uint32_t n_tok, uint32_t n_used, uint32_t k, uint32_t rows, float lim, uint64_t exp_bytes, uint64_t plane_bytes) {
    if (k != 1536u || rows != 1536u || exp_bytes % 8u) return 0;
    const uint32_t n_sel = n_tok * n_used, max_tiles = (n_sel + 31u) / 32u + 513u;
    if (!hy4_scratch(&hy4g_slots, &hy4g_cap_s, (uint64_t)n_sel * 4u) ||
        !hy4_scratch(&hy4g_tiles, &hy4g_cap_t, (uint64_t)(1u + 3u * max_tiles) * 4u)) return 0;
    id<MTLComputePipelineState> pt = ds4_gpu_get_pipeline("kernel_hy4g_tiles"), pg = ds4_gpu_get_pipeline(hy4g_f32() ? "kernel_hy4g_gus_f" : (hy4g_pair() ? "kernel_hy4g_gus_p" : "kernel_hy4g_gus")),
                                pd = ds4_gpu_get_pipeline(hy4g_f32() ? "kernel_hy4g_dn_f" : (hy4g_pair() ? "kernel_hy4g_dn_p" : "kernel_hy4g_dn"));
    if (hy4g_pair() && !hy4g_f32()) g_hy4g_pair++;
    if (!pt || !pg || !pd) return 0;
    float alpha[12];
    for (int i = 0; i < 12; i++) memcpy(&alpha[i], &hy4n_taps_hex[i], 4);
    const uint32_t stride_u2 = (uint32_t)(exp_bytes / 8u);
    const uint32_t ta[4] = { n_sel, n_used, n_used, max_tiles };
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    if (hy4g_tpar()) {
        if (!hy4g_cnt) { hy4g_cnt = ds4_gpu_tensor_alloc(1539u * 4u); if (!hy4g_cnt) return 0; }
        id<MTLComputePipelineState> pc = ds4_gpu_get_pipeline("kernel_hy4g_tcount"), ps = ds4_gpu_get_pipeline("kernel_hy4g_tscan"), pf = ds4_gpu_get_pipeline("kernel_hy4g_tfill");
        if (!pc || !ps || !pf) return 0;
        [enc setComputePipelineState:pc];
        [enc setBytes:ta length:sizeof(ta) atIndex:0];
        [enc setBuffer:HY4_TB(ids) offset:HY4_TO(ids) atIndex:1];
        [enc setBuffer:HY4_TB(hy4g_cnt) offset:HY4_TO(hy4g_cnt) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(17, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:ps];
        [enc setBuffer:HY4_TB(hy4g_cnt) offset:HY4_TO(hy4g_cnt) atIndex:0];
        [enc setBuffer:HY4_TB(hy4g_tiles) offset:HY4_TO(hy4g_tiles) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pf];
        [enc setBytes:ta length:sizeof(ta) atIndex:0];
        [enc setBuffer:HY4_TB(ids) offset:HY4_TO(ids) atIndex:1];
        [enc setBuffer:HY4_TB(hy4g_slots) offset:HY4_TO(hy4g_slots) atIndex:2];
        [enc setBuffer:HY4_TB(hy4g_tiles) offset:HY4_TO(hy4g_tiles) atIndex:3];
        [enc setBuffer:HY4_TB(hy4g_cnt) offset:HY4_TO(hy4g_cnt) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(17, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        g_hy4g_tpar++;
    } else {
        [enc setComputePipelineState:pt];
        [enc setBytes:ta length:sizeof(ta) atIndex:0];
        [enc setBuffer:HY4_TB(ids) offset:HY4_TO(ids) atIndex:1];
        [enc setBuffer:HY4_TB(hy4g_slots) offset:HY4_TO(hy4g_slots) atIndex:2];
        [enc setBuffer:HY4_TB(hy4g_tiles) offset:HY4_TO(hy4g_tiles) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(544, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
    }
    const int fewmax = (hy4g_pair() && !hy4g_f32() && (k >= 256u) && (k % 256u) == 0u) ? hy4g_fewmax() : 0;
    id<MTLComputePipelineState> pfg = nil, pfd = nil;
    if (fewmax) {
        const uint64_t tb = (uint64_t)(1u + 3u * max_tiles) * 4u;
        if (tb > hy4g_cap_f) {
            ds4_gpu_tensor *a1 = ds4_gpu_tensor_alloc(tb), *a2 = ds4_gpu_tensor_alloc(tb), *a3 = ds4_gpu_tensor_alloc(tb);
            if (!a1 || !a2 || !a3) return 0;
            hy4g_tbig = a1; hy4g_tfew = a2; hy4g_thot = a3; hy4g_cap_f = tb;
        }
        id<MTLComputePipelineState> pfl = ds4_gpu_get_pipeline("kernel_hy4g_filter");
        pfg = ds4_gpu_get_pipeline("kernel_hy4g_fewgus"); pfd = ds4_gpu_get_pipeline("kernel_hy4g_fewdn");
        if (!pfl || !pfg || !pfd) return 0;
        const uint32_t fa[4] = { 0u, 0u, (uint32_t)fewmax, 1u };
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pfl];
        [enc setBytes:fa length:sizeof(fa) atIndex:0];
        [enc setBuffer:HY4_TB(hy4g_tiles) offset:HY4_TO(hy4g_tiles) atIndex:1];
        [enc setBuffer:HY4_TB(hy4g_tiles) offset:HY4_TO(hy4g_tiles) atIndex:2];
        [enc setBuffer:HY4_TB(hy4g_tbig) offset:HY4_TO(hy4g_tbig) atIndex:3];
        [enc setBuffer:HY4_TB(hy4g_tfew) offset:HY4_TO(hy4g_tfew) atIndex:4];
        [enc setBuffer:HY4_TB(hy4g_thot) offset:HY4_TO(hy4g_thot) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        g_hy4g_few++;
    }
    ds4_gpu_tensor *tlist = fewmax ? hy4g_tbig : hy4g_tiles;
    hy4g_gus_args_host ga = { rows, k, 1, n_used, n_tok, k, k, rows, n_used * rows, stride_u2, 1.0f, 0, lim > 1e-6f ? 1 : 0, lim };
    enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pg];
    [enc setBytes:&ga length:sizeof(ga) atIndex:0];
    [enc setBuffer:gbuf offset:(NSUInteger)gi atIndex:1];
    [enc setBuffer:gbuf offset:(NSUInteger)(gi + plane_bytes) atIndex:2];
    [enc setBuffer:ubuf offset:(NSUInteger)ui atIndex:3];
    [enc setBuffer:ubuf offset:(NSUInteger)(ui + plane_bytes) atIndex:4];
    [enc setBytes:alpha length:sizeof(alpha) atIndex:5];
    [enc setBuffer:HY4_TB(x) offset:HY4_TO(x) atIndex:6];
    [enc setBuffer:HY4_TB(mid) offset:HY4_TO(mid) atIndex:7];
    [enc setBuffer:HY4_TB(tlist) offset:HY4_TO(tlist) atIndex:8];
    [enc setBuffer:HY4_TB(hy4g_slots) offset:HY4_TO(hy4g_slots) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake((rows + 63u) / 64u, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (fewmax) {
        [enc setComputePipelineState:pfg];
        [enc setBuffer:HY4_TB(hy4g_tfew) offset:HY4_TO(hy4g_tfew) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 31u) / 32u, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    ds4_gpu_end_compute_encoder(cb, enc);
    hy4g_mm_args_host da = { rows, rows, n_used, n_used, n_tok, rows, n_used * rows, rows, n_used * rows, stride_u2, 1.0f, 0 };
    enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pd];
    [enc setBytes:&da length:sizeof(da) atIndex:0];
    [enc setBuffer:dbuf offset:(NSUInteger)di atIndex:1];
    [enc setBuffer:dbuf offset:(NSUInteger)(di + plane_bytes) atIndex:2];
    [enc setBytes:alpha length:sizeof(alpha) atIndex:3];
    [enc setBuffer:HY4_TB(mid) offset:HY4_TO(mid) atIndex:4];
    [enc setBuffer:HY4_TB(outs) offset:HY4_TO(outs) atIndex:5];
    [enc setBuffer:HY4_TB(tlist) offset:HY4_TO(tlist) atIndex:6];
    [enc setBuffer:HY4_TB(hy4g_slots) offset:HY4_TO(hy4g_slots) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((rows + 63u) / 64u, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (fewmax) {
        [enc setComputePipelineState:pfd];
        [enc setBuffer:HY4_TB(hy4g_tfew) offset:HY4_TO(hy4g_tfew) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 31u) / 32u, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    ds4_gpu_end_compute_encoder(cb, enc);
    g_hy4g_calls++;
    return 1;
}
int ds4_gpu_hy4_lt12_moe_rows_tensor(ds4_gpu_tensor *acc, const ds4_gpu_tensor *staged, const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids, const ds4_gpu_tensor *w,
                                     ds4_gpu_tensor *xe, ds4_gpu_tensor *xo, ds4_gpu_tensor *mid, ds4_gpu_tensor *outs,
                                     const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
                                     uint32_t n_expert, uint32_t n_used, uint32_t n, uint32_t k, uint32_t rows, float lim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!acc || !x || !ids || !w || !xe || !xo || !mid || !outs || !n_used || !n || k != 1536u || rows != 1536u) return 0;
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
        static int lt12_form_r = -1;
        if (lt12_form_r < 0) { const char *f = getenv("HY4_LT12_FORM"); lt12_form_r = f && *f ? atoi(f) : 4; }
        const bool f3 = lt12_form_r == 3;
        id<MTLComputePipelineState> pgus = ds4_gpu_get_pipeline(f3 ? "kernel_hy4_lt12_gus3" : "kernel_hy4_lt12_gus2_rows");
        id<MTLComputePipelineState> pdn = ds4_gpu_get_pipeline(f3 ? "kernel_hy4_lt12_down3" : "kernel_hy4_lt12_down2");
        id<MTLComputePipelineState> pws = ds4_gpu_get_pipeline("kernel_hy4_wsum_rows");
        if (!gbuf || !ubuf || !dbuf || !pgus || !pdn || !pws) return 0;
        const uint32_t rows_tg = 32, n_sel = n * n_used;
        hy4_lt12_gus_args_host ga = { rows, k, rows_tg, lim, exp_bytes, plane_bytes };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (lt12_form_r == 4) {
            if (hy4g_on(n)) { if (!hy4g_encode(cb, outs, mid, x, ids, gbuf, gi, ubuf, ui, dbuf, di, n, n_used, k, rows, lim, exp_bytes, plane_bytes)) return 0; }
            else if (n>=8 && getenv("DS4_M1_DOWN_REDUCE")) {
                if (!hy4n_tmac_encode(cb, acc, mid, x, ids, w, gbuf, gi, ubuf, ui, dbuf, di, n, n_used, k, rows, lim, exp_bytes, plane_bytes)) return 0;
                static int shown;
                if (!shown++) fprintf(stderr, "hy4 fused down reduction active\n");
                return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 fused reduction");
            }
            else if (!hy4n_tmac_encode(cb, outs, mid, x, ids, NULL, gbuf, gi, ubuf, ui, dbuf, di, n, n_used, k, rows, lim, exp_bytes, plane_bytes)) return 0;
            const uint32_t wa4[2] = { rows, n_used };
            id<MTLComputeCommandEncoder> e4 = ds4_gpu_compute_encoder(cb);
            [e4 setComputePipelineState:pws];
            [e4 setBytes:wa4 length:sizeof(wa4) atIndex:0];
            [e4 setBuffer:HY4_TB(outs) offset:HY4_TO(outs) atIndex:1];
            [e4 setBuffer:HY4_TB(w) offset:HY4_TO(w) atIndex:2];
            [e4 setBuffer:HY4_TB(acc) offset:HY4_TO(acc) atIndex:3];
            [e4 dispatchThreads:MTLSizeMake(rows, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, e4);
            return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 LT12 experts rows (T-MAC)");
        }
        if (!hy4_lt12_prefilter(cb, x, xe, xo, k, n)) return 0;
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
        const uint32_t wa[2] = { rows, n_used };
        enc = ds4_gpu_compute_encoder(cb);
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
/* the split-K F32 product (HY4_F32_SPLITK; llms 12-08): out [n][m] = W [m][k] x [n][k] for few outputs and long inputs, n <= 8 a pair of dispatches
 * (larger n in groups of 8); the partials live in a scratch that grows and is never freed */
typedef struct { uint32_t k, m, kc, ks, x_stride, y_stride, n; } hy4_f32sk_args_host;
static ds4_gpu_tensor *hy4_f32sk_part = NULL;
static uint64_t hy4_f32sk_part_bytes = 0;
/* llms 12-08: the split-K runner shared by the model-map weight (the stream mixes) and a GPU-tensor weight (the act adapter's A) */
static int hy4_f32sk_run(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, id<MTLBuffer> wbuf, NSUInteger wi, uint32_t in_dim, uint32_t out_dim, uint32_t n) {
    const uint32_t kc = 32u, ks = (in_dim + kc - 1u) / kc;
    /* HY4_F32SK_BATCH (llms 12-08, off unless set): more than 8 rows in one part dispatch for the full 8-row groups (grid z), one for the rest, one reduce */
    static int skb = -1;
    if (skb < 0) { const char *e = getenv("HY4_F32SK_BATCH"); skb = e ? atoi(e) != 0 : 0; if (skb) fprintf(stderr, "hy4 f32 split-K: the 8-row groups of a product in one dispatch\n"); }
    const bool batch = skb && n > 8u;
    const uint64_t need = (uint64_t)(batch ? n : 8u) * out_dim * kc * 4u;
    if (need > hy4_f32sk_part_bytes) {
        if (hy4_f32sk_part) ds4_gpu_tensor_free(hy4_f32sk_part);
        hy4_f32sk_part = ds4_gpu_tensor_alloc(need);
        hy4_f32sk_part_bytes = hy4_f32sk_part ? need : 0;
        if (!hy4_f32sk_part) return 0;
    }
    if (batch) {
        const uint32_t full = n / 8u, rem = n % 8u;
        hy4_f32sk_args_host a = { in_dim, out_dim, kc, ks, in_dim, out_dim, n };
        id<MTLBuffer> b1[3] = { wbuf, ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_buffer(hy4_f32sk_part) };
        if (full) {
            NSUInteger o1[3] = { wi, (NSUInteger)ds4_gpu_tensor_offset(x), (NSUInteger)ds4_gpu_tensor_offset(hy4_f32sk_part) };
            if (!hy4_simple_dispatch("kernel_hy4_f32_splitk_part_8", &a, sizeof a, b1, o1, 3, MTLSizeMake(kc, out_dim, full), MTLSizeMake(32, 1, 1), false, 0,
                                     "Hy4 F32 split-K part (groups)")) return 0;
        }
        if (rem) {
            char pname[48];
            snprintf(pname, sizeof pname, "kernel_hy4_f32_splitk_part_%u", rem);
            NSUInteger o1[3] = { wi, (NSUInteger)ds4_gpu_tensor_offset(x) + (NSUInteger)full * 8u * in_dim * 4u,
                                 (NSUInteger)ds4_gpu_tensor_offset(hy4_f32sk_part) + (NSUInteger)full * 8u * out_dim * kc * 4u };
            if (!hy4_simple_dispatch(pname, &a, sizeof a, b1, o1, 3, MTLSizeMake(kc, out_dim, 1), MTLSizeMake(32, 1, 1), false, 0, "Hy4 F32 split-K part (rest)")) return 0;
        }
        id<MTLBuffer> b2[2] = { ds4_gpu_tensor_buffer(hy4_f32sk_part), ds4_gpu_tensor_buffer(out) };
        NSUInteger o2[2] = { (NSUInteger)ds4_gpu_tensor_offset(hy4_f32sk_part), (NSUInteger)ds4_gpu_tensor_offset(out) };
        return hy4_simple_dispatch("kernel_hy4_f32_splitk_reduce", &a, sizeof a, b2, o2, 2, MTLSizeMake(n * out_dim, 1, 1), MTLSizeMake(64, 1, 1), true, 0,
                                   "Hy4 F32 split-K reduce (rows)");
    }
    for (uint32_t t0 = 0; t0 < n; t0 += 8u) {
        const uint32_t nb = n - t0 < 8u ? n - t0 : 8u;
        hy4_f32sk_args_host a = { in_dim, out_dim, kc, ks, in_dim, out_dim, nb };
        char pname[48];
        snprintf(pname, sizeof pname, "kernel_hy4_f32_splitk_part_%u", nb);
        id<MTLBuffer> b1[3] = { wbuf, ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_buffer(hy4_f32sk_part) };
        NSUInteger o1[3] = { wi, (NSUInteger)ds4_gpu_tensor_offset(x) + (NSUInteger)t0 * in_dim * 4u, (NSUInteger)ds4_gpu_tensor_offset(hy4_f32sk_part) };
        if (!hy4_simple_dispatch(pname, &a, sizeof a, b1, o1, 3, MTLSizeMake(kc, out_dim, 1), MTLSizeMake(32, 1, 1), false, 0, "Hy4 F32 split-K part")) return 0;
        id<MTLBuffer> b2[2] = { ds4_gpu_tensor_buffer(hy4_f32sk_part), ds4_gpu_tensor_buffer(out) };
        NSUInteger o2[2] = { (NSUInteger)ds4_gpu_tensor_offset(hy4_f32sk_part), (NSUInteger)ds4_gpu_tensor_offset(out) + (NSUInteger)t0 * out_dim * 4u };
        if (!hy4_simple_dispatch("kernel_hy4_f32_splitk_reduce", &a, sizeof a, b2, o2, 2, MTLSizeMake(nb * out_dim, 1, 1), MTLSizeMake(nb * out_dim < 64u ? nb * out_dim : 64u, 1, 1),
                                 true, 0, "Hy4 F32 split-K reduce")) return 0;
    }
    return 1;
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
/* the fused hyper-connection pre step, split-K form (HY4_HC_FUSE2; llms 12-08): nrm [n][E] and split [n][2 hc + hc hc] from x [n][hc][E] -- not
 * ds4_gpu_hy4_hc_pre_tensor above (12-07: one threadgroup a row for the whole mix, refuted 67.4 against 64.9 ms) */
typedef struct { uint32_t k, m, kc, ks, n_embd, n_hc, has_post, n; float eps_flat, eps_hc, magnitude, eps_norm; } hy4_hcpre2_args_host;
static ds4_gpu_tensor *hy4_hcpre2_part = NULL;
static uint64_t hy4_hcpre2_part_bytes = 0;
int ds4_gpu_hy4_hc_pre2_tensor(ds4_gpu_tensor *nrm, ds4_gpu_tensor *split, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                               uint64_t fn_off, uint64_t scale_off, uint64_t base_off, uint64_t gamma_off, uint32_t n_embd, uint32_t n_hc,
                               uint32_t has_post, float eps_flat, float eps_hc, float magnitude, float eps_norm, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!nrm || !split || !x || n == 0 || n_hc == 0 || n_hc > 4 || n_embd == 0) return 0;
    @autoreleasepool {
        const uint32_t k = n_hc * n_embd, m = has_post ? 2u * n_hc : n_hc, kc = 32u, ks = (k + kc - 1u) / kc, ns = 2u * n_hc + n_hc * n_hc;
        const uint64_t need = (uint64_t)8u * (m + 1u) * kc * 4u;
        if (need > hy4_hcpre2_part_bytes) {
            if (hy4_hcpre2_part) ds4_gpu_tensor_free(hy4_hcpre2_part);
            hy4_hcpre2_part = ds4_gpu_tensor_alloc(need);
            hy4_hcpre2_part_bytes = hy4_hcpre2_part ? need : 0;
            if (!hy4_hcpre2_part) return 0;
        }
        uint64_t wi = 0, si = 0, bi = 0, gi = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, fn_off, (uint64_t)k * m * 4u, &wi);
        id<MTLBuffer> sbuf = ds4_gpu_wrap_model_range(model_map, model_size, scale_off, (has_post ? 2u : 1u) * 4u, &si);
        id<MTLBuffer> bbuf = ds4_gpu_wrap_model_range(model_map, model_size, base_off, (uint64_t)m * 4u, &bi);
        id<MTLBuffer> gbuf = ds4_gpu_wrap_model_range(model_map, model_size, gamma_off, (uint64_t)n_embd * 4u, &gi);
        if (!wbuf || !sbuf || !bbuf || !gbuf) return 0;
        for (uint32_t t0 = 0; t0 < n; t0 += 8u) {
            const uint32_t nb = n - t0 < 8u ? n - t0 : 8u;
            hy4_hcpre2_args_host a = { k, m, kc, ks, n_embd, n_hc, has_post, nb, eps_flat, eps_hc, magnitude, eps_norm };
            char pname[48];
            snprintf(pname, sizeof pname, "kernel_hy4_hcpre_part_%u", nb);
            id<MTLBuffer> b1[3] = { wbuf, ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_buffer(hy4_hcpre2_part) };
            NSUInteger o1[3] = { (NSUInteger)wi, (NSUInteger)ds4_gpu_tensor_offset(x) + (NSUInteger)t0 * k * 4u, (NSUInteger)ds4_gpu_tensor_offset(hy4_hcpre2_part) };
            if (!hy4_simple_dispatch(pname, &a, sizeof a, b1, o1, 3, MTLSizeMake(kc, m + 1u, 1), MTLSizeMake(32, 1, 1), false, 0, "Hy4 HC pre part")) return 0;
            id<MTLBuffer> b2[7] = { ds4_gpu_tensor_buffer(hy4_hcpre2_part), ds4_gpu_tensor_buffer(x), sbuf, bbuf, gbuf, ds4_gpu_tensor_buffer(split), ds4_gpu_tensor_buffer(nrm) };
            NSUInteger o2[7] = { (NSUInteger)ds4_gpu_tensor_offset(hy4_hcpre2_part), (NSUInteger)ds4_gpu_tensor_offset(x) + (NSUInteger)t0 * k * 4u, (NSUInteger)si,
                                 (NSUInteger)bi, (NSUInteger)gi, (NSUInteger)ds4_gpu_tensor_offset(split) + (NSUInteger)t0 * ns * 4u,
                                 (NSUInteger)ds4_gpu_tensor_offset(nrm) + (NSUInteger)t0 * n_embd * 4u };
            if (!hy4_simple_dispatch("kernel_hy4_hcpre_reduce", &a, sizeof a, b2, o2, 7, MTLSizeMake(nb, 1, 1), MTLSizeMake(256, 1, 1), false, 0, "Hy4 HC pre reduce")) return 0;
        }
        return 1;
    }
}
#undef HY4_TB
#undef HY4_TO
/* HY4_GLUE_FUSE bit 1 (llms 12-10): the HC pre step in THREE dispatches at full width -- kernel_hy4_hcpre_part (the mixes and the x.x row by K chunk, HY4_HC_FUSE2's),
 * kernel_hy4_hcpre_wsum (reduce, split, weighted stream sum on the weighted sum's 3,072-wide grid) and the layer's RMS norm on its own dispatch; the default runs six
 * (flat norm, part, reduce, split, weighted sum, layer norm). cur is the weighted sum's scratch [n][E]. n <= 8 (one part dispatch). */
int ds4_gpu_hy4_hc_pre3_tensor(ds4_gpu_tensor *nrm, ds4_gpu_tensor *split, ds4_gpu_tensor *cur, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                               uint64_t fn_off, uint64_t scale_off, uint64_t base_off, uint64_t gamma_off, uint32_t n_embd, uint32_t n_hc,
                               uint32_t has_post, float eps_flat, float eps_hc, float magnitude, float eps_norm, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!nrm || !split || !cur || !x || n == 0 || n > 8u || n_hc == 0 || n_hc > 4 || n_embd == 0 || (n_embd % 256u) != 0) return 0;
    @autoreleasepool {
        const uint32_t k = n_hc * n_embd, m = has_post ? 2u * n_hc : n_hc, kc = 32u, ks = (k + kc - 1u) / kc;
        const uint64_t need = (uint64_t)8u * (m + 1u) * kc * 4u;
        if (need > hy4_hcpre2_part_bytes) {
            if (hy4_hcpre2_part) ds4_gpu_tensor_free(hy4_hcpre2_part);
            hy4_hcpre2_part = ds4_gpu_tensor_alloc(need);
            hy4_hcpre2_part_bytes = hy4_hcpre2_part ? need : 0;
            if (!hy4_hcpre2_part) return 0;
        }
        uint64_t wi = 0, si = 0, bi = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, fn_off, (uint64_t)k * m * 4u, &wi);
        id<MTLBuffer> sbuf = ds4_gpu_wrap_model_range(model_map, model_size, scale_off, (has_post ? 2u : 1u) * 4u, &si);
        id<MTLBuffer> bbuf = ds4_gpu_wrap_model_range(model_map, model_size, base_off, (uint64_t)m * 4u, &bi);
        if (!wbuf || !sbuf || !bbuf) return 0;
        hy4_hcpre2_args_host a = { k, m, kc, ks, n_embd, n_hc, has_post, n, eps_flat, eps_hc, magnitude, eps_norm };
        char pname[48];
        snprintf(pname, sizeof pname, "kernel_hy4_hcpre_part_%u", n);
        id<MTLBuffer> b1[3] = { wbuf, ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_buffer(hy4_hcpre2_part) };
        NSUInteger o1[3] = { (NSUInteger)wi, (NSUInteger)ds4_gpu_tensor_offset(x), (NSUInteger)ds4_gpu_tensor_offset(hy4_hcpre2_part) };
        if (!hy4_simple_dispatch(pname, &a, sizeof a, b1, o1, 3, MTLSizeMake(kc, m + 1u, 1), MTLSizeMake(32, 1, 1), false, 0, "Hy4 HC pre part")) return 0;
        id<MTLBuffer> b2[6] = { ds4_gpu_tensor_buffer(hy4_hcpre2_part), ds4_gpu_tensor_buffer(x), sbuf, bbuf, ds4_gpu_tensor_buffer(split), ds4_gpu_tensor_buffer(cur) };
        NSUInteger o2[6] = { (NSUInteger)ds4_gpu_tensor_offset(hy4_hcpre2_part), (NSUInteger)ds4_gpu_tensor_offset(x), (NSUInteger)si, (NSUInteger)bi,
                             (NSUInteger)ds4_gpu_tensor_offset(split), (NSUInteger)ds4_gpu_tensor_offset(cur) };
        if (!hy4_simple_dispatch("kernel_hy4_hcpre_wsum", &a, sizeof a, b2, o2, 6, MTLSizeMake(n_embd, n, 1), MTLSizeMake(256, 1, 1), true, 0, "Hy4 HC pre wsum")) return 0;
        return ds4_gpu_rms_norm_weight_rows_tensor(nrm, cur, model_map, model_size, gamma_off, n_embd, n, eps_norm);
    }
}
/* HY4_GLUE_FUSE bit 16 (llms 12-10): the router's select of n_used and its cut to k in ONE dispatch (kernel_hy4_router_select_cut; the two kernels' arithmetic) */
typedef struct { uint32_t n_expert, n_expert_used; float expert_weight_scale; uint32_t k; float thr; uint32_t pad0, pad1, pad2; } hy4_rsc_args_host;
int ds4_gpu_hy4_router_select_cut_tensor(ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs, ds4_gpu_tensor *selk, ds4_gpu_tensor *wk,
                                         const void *model_map, uint64_t model_size, uint64_t bias_offset, const ds4_gpu_tensor *logits, uint32_t n_expert,
                                         uint32_t n_expert_used, float expert_weight_scale, uint32_t k, float thr, uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !weights || !probs || !selk || !wk || !logits || !model_map || n_tokens == 0 || n_expert == 0 || n_expert > 512u ||
        n_expert_used == 0 || n_expert_used > n_expert || k == 0 || k > n_expert_used) return 0;
    @autoreleasepool {
        uint64_t bi = 0;
        id<MTLBuffer> biasbuf = ds4_gpu_wrap_model_range(model_map, model_size, bias_offset, (uint64_t)n_expert * sizeof(float), &bi);
        if (!biasbuf) return 0;
        hy4_rsc_args_host a = { n_expert, n_expert_used, expert_weight_scale, k, thr, 0u, 0u, 0u };
        const NSUInteger th = n_expert > 256u ? 512u : 256u;
        id<MTLBuffer> b[7] = { ds4_gpu_tensor_buffer(logits), biasbuf, ds4_gpu_tensor_buffer(selected), ds4_gpu_tensor_buffer(weights), ds4_gpu_tensor_buffer(probs),
                               ds4_gpu_tensor_buffer(selk), ds4_gpu_tensor_buffer(wk) };
        NSUInteger o[7] = { (NSUInteger)ds4_gpu_tensor_offset(logits), (NSUInteger)bi, (NSUInteger)ds4_gpu_tensor_offset(selected), (NSUInteger)ds4_gpu_tensor_offset(weights),
                            (NSUInteger)ds4_gpu_tensor_offset(probs), (NSUInteger)ds4_gpu_tensor_offset(selk), (NSUInteger)ds4_gpu_tensor_offset(wk) };
        return hy4_simple_dispatch("kernel_hy4_router_select_cut", &a, sizeof a, b, o, 7, MTLSizeMake(n_tokens, 1, 1), MTLSizeMake(th, 1, 1), false,
                                   th * (sizeof(float) + sizeof(int32_t)), "Hy4 router select + cut");
    }
}
/* HY4_GLUE_FUSE bit 4 (llms 12-10): the HC pre step in TWO dispatches -- kernel_hy4_hcpre_part and kernel_hy4_hc_prenorm (reduce, split, weighted stream sum and
 * layer norm at the norm's own width: one threadgroup a row of ds4_gpu_rms_norm_threads(E) threads). n <= 8. */
int ds4_gpu_hy4_hc_pre4_tensor(ds4_gpu_tensor *nrm, ds4_gpu_tensor *split, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                               uint64_t fn_off, uint64_t scale_off, uint64_t base_off, uint64_t gamma_off, uint32_t n_embd, uint32_t n_hc,
                               uint32_t has_post, float eps_flat, float eps_hc, float magnitude, float eps_norm, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!nrm || !split || !x || n == 0 || n > 8u || n_hc == 0 || n_hc > 4 || n_embd == 0 || (n_embd & 3u) != 0) return 0;
    @autoreleasepool {
        const uint32_t k = n_hc * n_embd, m = has_post ? 2u * n_hc : n_hc, kc = 32u, ks = (k + kc - 1u) / kc;
        const uint64_t need = (uint64_t)8u * (m + 1u) * kc * 4u;
        if (need > hy4_hcpre2_part_bytes) {
            if (hy4_hcpre2_part) ds4_gpu_tensor_free(hy4_hcpre2_part);
            hy4_hcpre2_part = ds4_gpu_tensor_alloc(need);
            hy4_hcpre2_part_bytes = hy4_hcpre2_part ? need : 0;
            if (!hy4_hcpre2_part) return 0;
        }
        uint64_t wi = 0, si = 0, bi = 0, gi = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, fn_off, (uint64_t)k * m * 4u, &wi);
        id<MTLBuffer> sbuf = ds4_gpu_wrap_model_range(model_map, model_size, scale_off, (has_post ? 2u : 1u) * 4u, &si);
        id<MTLBuffer> bbuf = ds4_gpu_wrap_model_range(model_map, model_size, base_off, (uint64_t)m * 4u, &bi);
        id<MTLBuffer> gbuf = ds4_gpu_wrap_model_range(model_map, model_size, gamma_off, (uint64_t)n_embd * 4u, &gi);
        if (!wbuf || !sbuf || !bbuf || !gbuf) return 0;
        hy4_hcpre2_args_host a = { k, m, kc, ks, n_embd, n_hc, has_post, n, eps_flat, eps_hc, magnitude, eps_norm };
        char pname[48];
        snprintf(pname, sizeof pname, "kernel_hy4_hcpre_part_%u", n);
        id<MTLBuffer> b1[3] = { wbuf, ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_buffer(hy4_hcpre2_part) };
        NSUInteger o1[3] = { (NSUInteger)wi, (NSUInteger)ds4_gpu_tensor_offset(x), (NSUInteger)ds4_gpu_tensor_offset(hy4_hcpre2_part) };
        if (!hy4_simple_dispatch(pname, &a, sizeof a, b1, o1, 3, MTLSizeMake(kc, m + 1u, 1), MTLSizeMake(32, 1, 1), false, 0, "Hy4 HC pre part")) return 0;
        id<MTLBuffer> b2[7] = { ds4_gpu_tensor_buffer(hy4_hcpre2_part), ds4_gpu_tensor_buffer(x), sbuf, bbuf, gbuf, ds4_gpu_tensor_buffer(split), ds4_gpu_tensor_buffer(nrm) };
        NSUInteger o2[7] = { (NSUInteger)ds4_gpu_tensor_offset(hy4_hcpre2_part), (NSUInteger)ds4_gpu_tensor_offset(x), (NSUInteger)si, (NSUInteger)bi, (NSUInteger)gi,
                             (NSUInteger)ds4_gpu_tensor_offset(split), (NSUInteger)ds4_gpu_tensor_offset(nrm) };
        return hy4_simple_dispatch("kernel_hy4_hc_prenorm", &a, sizeof a, b2, o2, 7, MTLSizeMake(n, 1, 1), MTLSizeMake(ds4_gpu_rms_norm_threads(n_embd), 1, 1), false, 0,
                                   "Hy4 HC pre norm");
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
/* HY4_GLUE_FUSE bit 2 (llms 12-10): a residual add and the RMS norm after it in ONE dispatch over rows -- ds4's kernel_add_rms_norm_mul_f32_4 at the row norm's own
 * arguments and threadgroup size (ds4_gpu_make_rms_norm_args, ds4_gpu_rms_norm_threads): the same reduction order as add2 + rms_norm_mul, so bitwise */
int ds4_gpu_hy4_add_rms_norm_weight_rows_tensor(ds4_gpu_tensor *norm_out, ds4_gpu_tensor *sum_out, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
                                                const void *model_map, uint64_t model_size, uint64_t weight_offset, uint32_t n, uint32_t rows, float eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!norm_out || !sum_out || !a || !b || n == 0 || rows == 0 || (n & 3u) != 0 || !g_add_rms_norm_pipeline) return 0;
    @autoreleasepool {
        const uint64_t row_bytes = (uint64_t)n * sizeof(float), bytes = row_bytes * rows;
        if (ds4_gpu_tensor_bytes(a) < bytes || ds4_gpu_tensor_bytes(b) < bytes || ds4_gpu_tensor_bytes(sum_out) < bytes || ds4_gpu_tensor_bytes(norm_out) < bytes) return 0;
        uint64_t inner = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, row_bytes, &inner);
        if (!wbuf) return 0;
        ds4_gpu_rms_norm_args args = ds4_gpu_make_rms_norm_args(n, rows, eps);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_add_rms_norm_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(a) offset:ds4_gpu_tensor_offset(a) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(b) offset:ds4_gpu_tensor_offset(b) atIndex:2];
        [enc setBuffer:wbuf offset:(NSUInteger)inner atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(sum_out) offset:ds4_gpu_tensor_offset(sum_out) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(norm_out) offset:ds4_gpu_tensor_offset(norm_out) atIndex:5];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(ds4_gpu_rms_norm_threads(n), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "Hy4 add+RMS norm rows")) return 0;
    }
    return 1;
}


/* the flash decode (kernel_hy4_fd_part + kernel_hy4_fd_reduce): n query rows, each against its own row range or list, kd 576,
 * vd 512 only.  A query row's blocks depend on its own row count only, so its result is bit-equal whatever the batch; the partials live
 * in a scratch that grows and is never freed (a pending command buffer may still read the old one). */
typedef struct { uint32_t n_head, kd, vd, pos0, window, use_rows, rows_stride, rows_n_fixed, q_row_stride, out_row_stride, block_rows, n_blocks; float scale; } hy4_fd_args_host;
static ds4_gpu_tensor *hy4_fd_po, *hy4_fd_pms;
static uint64_t hy4_fd_cap;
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
        const uint32_t nb = br ? (max_rows + br - 1u) / br : (max_rows <= 512u ? (max_rows + 15u) / 16u : 32u);
        (void)hg;
        const uint64_t need = (uint64_t)n * nb * n_head * vd * 4u;
        if (need > hy4_fd_cap) {
            const uint64_t cap = need > (32ull << 20) ? need : (32ull << 20);
            ds4_gpu_tensor *po = ds4_gpu_tensor_alloc(cap), *pms = ds4_gpu_tensor_alloc(cap / vd * 2u);
            if (!po || !pms) return 0;
            hy4_fd_po = po;
            hy4_fd_pms = pms;
            hy4_fd_cap = cap;
        }
        uint64_t si = 0;
        id<MTLBuffer> sbuf = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, (uint64_t)n_head * sizeof(float), &si);
        if (!sbuf) return 0;
        hy4_fd_args_host a = { n_head, kd, vd, pos0, window, rows ? 1u : 0u, rows_stride, rows_n_fixed, q_row_stride, out_row_stride, br, nb, scale };
        id<MTLBuffer> b1[6] = { ds4_gpu_tensor_buffer(q), ds4_gpu_tensor_buffer(kcache), rows ? ds4_gpu_tensor_buffer(rows) : ds4_gpu_tensor_buffer(q), rows_n ? ds4_gpu_tensor_buffer(rows_n) : ds4_gpu_tensor_buffer(q), ds4_gpu_tensor_buffer(hy4_fd_po), ds4_gpu_tensor_buffer(hy4_fd_pms) };
        NSUInteger o1[6] = { (NSUInteger)ds4_gpu_tensor_offset(q), (NSUInteger)ds4_gpu_tensor_offset(kcache), rows ? (NSUInteger)ds4_gpu_tensor_offset(rows) : (NSUInteger)ds4_gpu_tensor_offset(q), rows_n ? (NSUInteger)ds4_gpu_tensor_offset(rows_n) : (NSUInteger)ds4_gpu_tensor_offset(q), (NSUInteger)ds4_gpu_tensor_offset(hy4_fd_po), (NSUInteger)ds4_gpu_tensor_offset(hy4_fd_pms) };
        /* HY4_FD_MMA (llms 12-08, apply_fdmma.py; off unless set): the part kernel on simdgroup matrices, 8 heads a threadgroup, the same partials */
        static int fdmma = -1;
        if (fdmma < 0) { const char *e = getenv("HY4_FD_MMA"); fdmma = e && atoi(e) != 0; if (fdmma) fprintf(stderr, "hy4 fd: the part kernel on simdgroup matrices\n"); }
        if (fdmma && (n_head % 8u) == 0) {
            if (!hy4_simple_dispatch("kernel_hy4_fd_part_mma", &a, sizeof a, b1, o1, 6, MTLSizeMake(hg, nb, n), MTLSizeMake(128, 1, 1), false,
                                     (NSUInteger)(16u * 576u * 2u + (4u * 8u * 16u + 8u * 16u + 64u + 8u + 8u) * 4u), "Hy4 flash decode part (MMA)")) return 0;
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
/* the shared dispatch: heads matrices [M][K] in the U8 layout one after another (head_bytes apart), the batch's row r of head h at x + r x_row + h x_head, written at
 * out + r out_row + h out_head; grid (M / 32, 1, heads x ceil(n / 8)) */
static uint64_t g_hy4_u8pf64_calls = 0, g_hy4_u8pf64_chk = 0;
static double g_hy4_u8pf64_sd = 0, g_hy4_u8pf64_sr = 0, g_hy4_u8pf64_mrel = 0;
static void hy4_u8pf64_report(void) { fprintf(stderr, "hy4 u8: %llu products on the 64 x 64 half-operand tiles; check %llu calls, max |d| / max |ref| %.3e, rms relative %.3e\n",
    (unsigned long long)g_hy4_u8pf64_calls, (unsigned long long)g_hy4_u8pf64_chk, g_hy4_u8pf64_mrel, g_hy4_u8pf64_sr > 0 ? sqrt(g_hy4_u8pf64_sd / g_hy4_u8pf64_sr) : 0.0); }
/* HY4_U8_PF64H's counter (apply_u8pf64h.py) */
static uint64_t g_hy4_u8pf64h_calls = 0;
static void hy4_u8pf64h_report(void) { fprintf(stderr, "hy4 u8: %llu per-head products on the 64 x 64 tiles\n", (unsigned long long)g_hy4_u8pf64h_calls); }
/* HY4_Q8U8_F16_PF (llms 12-10 23:4x; 0 unless set): whether HY4_Q8U8_F16 also takes the prefill products. Until now the half-matrix flag (adopted 12-09 20:3x for the
 * decode products: verify wait x0.987) sat in the guards of the three prefill paths (the 64 x 64 tiles, their per-head form, the staged tiles), so every prompt row's dense
 * products ran on the 8-row kernel: big feeds 198.5 -> 150.3 rows/s at one shape (tmp/20261210_minp/feedfit.py), the tile counter line in 0 serve logs since 12-09 22h
 * (pf64chk.py). 0: the prefill keeps its tile paths and the flag governs the small products only; 1: the 12-09 20:3x behaviour. Set per prefill chunk by ds4_hy4.h's poll
 * (HY4_Q8U8_F16_PF_SWITCH: a control file, while it exists 1) so one engine times both arms. */
static int g_hy4_u8_f16pf = 0;
void ds4_gpu_hy4_set_u8_f16pf(int on) { g_hy4_u8_f16pf = on; }
static int hy4_q8u8_run(ds4_gpu_tensor *out, uint32_t out_head, uint32_t out_row, const ds4_gpu_tensor *x, uint32_t x_head, uint32_t x_row,
                        const void *model_map, uint64_t model_size, uint64_t w_offset, uint32_t M, uint32_t K, uint32_t heads, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !n || !heads || (K % 32u) || (M % 32u) || K < 64u) return 0;
    @autoreleasepool {
        static int f16 = -1, nsg_env = -1, rowfast = -1;
        if (rowfast < 0) { const char *v = getenv("HY4_U8_ROWFAST"); rowfast = v ? atoi(v) != 0 : 1; if (rowfast) fprintf(stderr, "hy4 u8: row tiles fastest in the grid\n"); }   /* default on since 12-08 (hy4_dsu8o_job: prompt x0.750 at 256-row chunks, bitwise); HY4_U8_ROWFAST=0 restores the old order */
        if (f16 < 0) { const char *v = getenv("HY4_Q8U8_F16"); f16 = v && atoi(v) != 0; }
        if (nsg_env < 0) { const char *v = getenv("HY4_Q8U8_NSG"); nsg_env = v ? atoi(v) : 0; }
        const int f16big_ = f16 && g_hy4_u8_f16pf;
        const int nb32 = (int)(K / 32u);
        int nsg = (K >= 8192u && M <= 4096u) ? 8 : (nb32 >= 4 ? 4 : 2);
        if (nsg_env == 1 || nsg_env == 2 || nsg_env == 4 || nsg_env == 8) nsg = nsg_env;
        while (nsg > 1 && nb32 < nsg) nsg /= 2;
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
        if (unroll < 0) { const char *v = getenv("HY4_U8_UNROLL"); unroll = v ? atoi(v) : 2; if (unroll != 2 && unroll != 4) unroll = 0; if (unroll) fprintf(stderr, "hy4 u8: %d K blocks in flight a simdgroup at 1-8 rows\n", unroll); }
        /* HY4_U8_STAGED=N (llms 12-08, apply_u8staged.py; off unless set): 2-D products of N+ rows on kernel_hy4_q8u8_mm_staged -- kernel_mul_mm's
         * float tiles (64 x 32 in threadgroup memory) with the A tile read from the U8 layout: a weight tile read once a 32-row batch tile, not once
         * an 8-row tile (hy4_dsu8pf_job: the float-tile q8_0 products x0.660 of the U8 kernel at 1,024 rows) */
        static int staged = -1;
        if (staged < 0) { const char *v = getenv("HY4_U8_STAGED"); staged = v ? atoi(v) : 0; if (staged > 0) fprintf(stderr, "hy4 u8: staged tiles from %d rows\n", staged); }
        /* HY4_U8_PF64=N (llms 12-08, apply_u8pf64.py; off unless set): 2-D products of N+ rows on kernel_hy4_q8u8_pf64 (Neon's pf64 tiling, the U8 operands) */
        static int pf64 = -1;
        static uint64_t pf64_calls = 0;
        if (pf64 < 0) { const char *v = getenv("HY4_U8_PF64"); pf64 = v ? atoi(v) : 0; if (pf64 > 0) fprintf(stderr, "hy4 u8: the 64 x 64 half-operand tiles from %d rows\n", pf64); }
        if (pf64 > 0 && !f16big_ && heads == 1u && n >= (uint32_t)pf64 && (M % 32u) == 0 && (x_row % 4u) == 0) {
            typedef struct { int32_t K, M, N, nb32, x_row, out_row, pad0, pad1; } hy4_u8p_args_host;
            hy4_u8p_args_host pa_ = { (int32_t)K, (int32_t)M, (int32_t)n, nb32, (int32_t)x_row, (int32_t)out_row, 0, 0 };
            if (pf64_calls++ == 0) atexit(hy4_u8pf64_report);
            g_hy4_u8pf64_calls = pf64_calls;
            const int r_ = hy4_simple_dispatch("kernel_hy4_q8u8_pf64", &pa_, sizeof pa_, b, o, 4, MTLSizeMake((M + 63u) / 64u, 1, (n + 63u) / 64u), MTLSizeMake(128, 1, 1), false,
                                               9216u, "Hy4 Q8U8 64 x 64 product");
            /* HY4_U8_PF64_CHECK=1: the staged kernel beside it into scratch, both read back and compared (max |d| / max |ref|, rms relative in the exit line) */
            static int pfchk = -1;
            if (pfchk < 0) { const char *v = getenv("HY4_U8_PF64_CHECK"); pfchk = v && atoi(v) != 0; }
            if (r_ && pfchk && (M % 64u) == 0 && g_hy4_u8pf64_chk < 300u) {
                static ds4_gpu_tensor *ck_ = NULL; static uint64_t ckcap_ = 0;
                const uint64_t cb_ = (uint64_t)n * out_row * 4u;
                if (cb_ > ckcap_) { ck_ = ds4_gpu_tensor_alloc(cb_); ckcap_ = ck_ ? cb_ : 0; }
                if (ck_) {
                    id<MTLBuffer> bc_[4] = { wbuf, wbuf, ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_buffer(ck_) };
                    NSUInteger oc_[4] = { (NSUInteger)wi, (NSUInteger)(wi + qbytes), (NSUInteger)ds4_gpu_tensor_offset(x), (NSUInteger)ds4_gpu_tensor_offset(ck_) };
                    typedef struct { int32_t K, M, N, nb32, x_row, out_row, bc_out, pad_; } hy4_u8s_ck_args_host;
                    hy4_u8s_ck_args_host sc_ = { (int32_t)K, (int32_t)M, (int32_t)n, nb32, (int32_t)x_row, (int32_t)out_row, (n % 32u) != 0 ? 1 : 0, 0 };
                    if (hy4_simple_dispatch("kernel_hy4_q8u8_mm_staged", &sc_, sizeof sc_, bc_, oc_, 4, MTLSizeMake((n + 31u) / 32u, M / 64u, 1), MTLSizeMake(128, 1, 1), false,
                                            12288u, "Hy4 Q8U8 check (staged)") && ds4_gpu_end_commands()) {
                        const uint64_t cnt_ = (uint64_t)n * out_row;
                        float *pa = malloc(cnt_ * 4), *pb = malloc(cnt_ * 4);
                        if (pa && pb && ds4_gpu_tensor_read(out, 0, pa, cnt_ * 4) && ds4_gpu_tensor_read(ck_, 0, pb, cnt_ * 4)) {
                            double md = 0, mr = 0, sd = 0, sr = 0;
                            for (uint64_t i = 0; i < cnt_; i++) { const double d = (double)pa[i] - (double)pb[i], rr = pb[i]; if (fabs(d) > md) md = fabs(d); if (fabs(rr) > mr) mr = fabs(rr); sd += d * d; sr += rr * rr; }
                            g_hy4_u8pf64_chk++; g_hy4_u8pf64_sd += sd; g_hy4_u8pf64_sr += sr; if (md / (mr > 0 ? mr : 1) > g_hy4_u8pf64_mrel) g_hy4_u8pf64_mrel = md / (mr > 0 ? mr : 1);
                        }
                        free(pa); free(pb);
                        ds4_gpu_begin_commands();
                    }
                }
            }
            return r_;
        }
        /* HY4_U8_PF64H=N (llms 12-08, apply_u8pf64h.py; off unless set): the per-head products of N+ rows on kernel_hy4_q8u8_pf64h (the 64 x 64 tiles, a head a grid z block) */
        static int pf64h = -1;
        static uint64_t pf64h_calls = 0;
        if (pf64h < 0) { const char *v = getenv("HY4_U8_PF64H"); pf64h = v ? atoi(v) : 0; if (pf64h > 0) fprintf(stderr, "hy4 u8: per-head products on the 64 x 64 tiles from %d rows\n", pf64h); }
        if (pf64h > 0 && !f16big_ && heads > 1u && n >= (uint32_t)pf64h && (M % 32u) == 0 && (x_row % 4u) == 0 && (x_head % 4u) == 0) {
            typedef struct { int32_t K, M, N, nb32, x_row, out_row, gz, pad; uint64_t head_bytes, x_head, out_head; } hy4_u8ph_args_host;
            const int32_t gzh = (int32_t)((n + 63u) / 64u);
            hy4_u8ph_args_host ph_ = { (int32_t)K, (int32_t)M, (int32_t)n, nb32, (int32_t)x_row, (int32_t)out_row, gzh, 0, head_bytes, (uint64_t)x_head, (uint64_t)out_head };
            if (pf64h_calls++ == 0) atexit(hy4_u8pf64h_report);
            g_hy4_u8pf64h_calls = pf64h_calls;
            return hy4_simple_dispatch("kernel_hy4_q8u8_pf64h", &ph_, sizeof ph_, b, o, 4, MTLSizeMake((M + 63u) / 64u, 1, (NSUInteger)heads * (NSUInteger)gzh),
                                       MTLSizeMake(128, 1, 1), false, 9216u, "Hy4 Q8U8 per-head 64 x 64 product");
        }
        if (staged > 0 && !f16big_ && heads == 1u && n >= (uint32_t)staged && (M % 64u) == 0) {
            typedef struct { int32_t K, M, N, nb32, x_row, out_row, bc_out, pad_; } hy4_u8s_args_host;
            hy4_u8s_args_host sa_ = { (int32_t)K, (int32_t)M, (int32_t)n, nb32, (int32_t)x_row, (int32_t)out_row, (n % 32u) != 0 ? 1 : 0, 0 };
            return hy4_simple_dispatch("kernel_hy4_q8u8_mm_staged", &sa_, sizeof sa_, b, o, 4, MTLSizeMake((n + 31u) / 32u, M / 64u, 1), MTLSizeMake(128, 1, 1), false,
                                       12288u, "Hy4 Q8U8 staged product");
        }
        const char *kn = f16 ? "kernel_hy4_q8u8_mm_f16" : "kernel_hy4_q8u8_mm_f32";
        if (unroll && n <= 8u) kn = f16 ? (unroll == 4 ? "kernel_hy4_q8u8_mm_f16_u4" : "kernel_hy4_q8u8_mm_f16_u2") : (unroll == 4 ? "kernel_hy4_q8u8_mm_f32_u4" : "kernel_hy4_q8u8_mm_f32_u2");
        return hy4_simple_dispatch(kn, &a, sizeof a, b, o, 4,
                                   rowfast ? MTLSizeMake(gz, M / 32u, heads) : MTLSizeMake(M / 32u, 1, (NSUInteger)heads * gz), MTLSizeMake((NSUInteger)nsg * 32u, 1, 1), false,
                                   (NSUInteger)nsg * 256u * sizeof(float), "Hy4 Q8U8 product");
    }
}
/* ---- llms 12-11 HY4_Q4U4_LIST: a Q8_0 slot that holds the 4-bit form IN PLACE (metal/hy4.metal says the layout; work/20261211_q4u4/make_q4kx4.py writes it):
 * codes M K / 2 bytes, then the U8 layout's fp16 scales M K / 16 bytes. One kernel at every row count (8-row tiles, the U8 small-product grid); the prefill's
 * 64 x 64 tile forms are not built for it, so a listed tensor's prompt products run on the 8-row tiles (a decode read first). */
static uint64_t g_hy4_q4u4_calls = 0;
static uint64_t g_hy4_q4u4_pf = 0;
static void hy4_q4u4_report(void) { fprintf(stderr, "hy4 q4u4: %llu products on the 4-bit kernel, %llu of them on the 64 x 64 tiles\n", (unsigned long long)g_hy4_q4u4_calls, (unsigned long long)g_hy4_q4u4_pf); }
int ds4_gpu_hy4_q4u4_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                            uint64_t w_offset, uint32_t in_dim, uint32_t out_dim, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t M = out_dim, K = in_dim;
    if (!out || !x || !n || (K % 32u) || (M % 32u) || K < 64u) return 0;
    @autoreleasepool {
        static int f16 = -1;
        if (f16 < 0) { const char *v = getenv("HY4_Q8U8_F16"); f16 = v && atoi(v) != 0; }
        const int nb32 = (int)(K / 32u);
        int nsg = (K >= 8192u && M <= 4096u) ? 8 : (nb32 >= 4 ? 4 : 2);
        while (nsg > 1 && nb32 < nsg) nsg /= 2;
        const uint64_t qbytes = (uint64_t)M * K / 2u, sbytes = (uint64_t)M * K / 16u;
        uint64_t wi = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, w_offset, qbytes + sbytes, &wi);
        if (!wbuf) return 0;
        const uint32_t gz = (n + 7u) / 8u;
        hy4_u8_args_host a = { (int32_t)M, (int32_t)K, (int32_t)n, (int32_t)in_dim, (int32_t)out_dim, nsg, (int32_t)gz, 0, 0, 1, 0 };
        id<MTLBuffer> b[4] = { wbuf, wbuf, ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_buffer(out) };
        NSUInteger o[4] = { (NSUInteger)wi, (NSUInteger)(wi + qbytes), (NSUInteger)ds4_gpu_tensor_offset(x), (NSUInteger)ds4_gpu_tensor_offset(out) };
        if (g_hy4_q4u4_calls++ == 0) atexit(hy4_q4u4_report);
        /* the prefill form: from HY4_U8_PF64 rows (the U8 tile's own threshold) the 64 x 64 tiles on the 4-bit codes */
        static int pf64q = -1;
        if (pf64q < 0) { const char *v = getenv("HY4_U8_PF64"); pf64q = v ? atoi(v) : 0; }
        if (pf64q > 0 && n >= (uint32_t)pf64q && (in_dim % 4u) == 0) {
            typedef struct { int32_t K, M, N, nb32, x_row, out_row, pad0, pad1; } hy4_q4p_args_host;
            hy4_q4p_args_host pa_ = { (int32_t)K, (int32_t)M, (int32_t)n, nb32, (int32_t)in_dim, (int32_t)out_dim, 0, 0 };
            g_hy4_q4u4_pf++;
            return hy4_simple_dispatch("kernel_hy4_q4u4_pf64", &pa_, sizeof pa_, b, o, 4, MTLSizeMake((M + 63u) / 64u, 1, (n + 63u) / 64u), MTLSizeMake(128, 1, 1), false,
                                       9216u, "Hy4 Q4U4 64 x 64 product");
        }
        return hy4_simple_dispatch(f16 ? "kernel_hy4_q4u4_mm_f16" : "kernel_hy4_q4u4_mm_f32", &a, sizeof a, b, o, 4,
                                   MTLSizeMake(gz, M / 32u, 1), MTLSizeMake((NSUInteger)nsg * 32u, 1, 1), false,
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

/* the row lists of n rows at once (llms 12-08, HY4_IDX_BATCH; kernel_hy4_group_rows_n): one 256-thread threadgroup a row, the mark array sized for the last row */
typedef struct { uint32_t kp, p0, top, chosen_stride, rows_stride; } hy4_group_rows_n_args_host;
int ds4_gpu_hy4_group_rows_n_tensor(ds4_gpu_tensor *rows, const ds4_gpu_tensor *chosen, uint32_t kp, uint32_t p0, uint32_t top, uint32_t chosen_stride,
                                    uint32_t rows_stride, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!rows || !chosen || !kp || !n) return 0;
    if (n - 1u > UINT32_MAX - p0) return 0;
    const uint32_t g_max = (p0 + n - 1u) / kp;
    if (g_max == 0 || top > p0 / kp) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_group_rows_n");
        if (!pipeline || !hy4_group_rows_fit(pipeline, g_max)) return 0;
        hy4_group_rows_n_args_host args = { kp, p0, top, chosen_stride, rows_stride };
        const NSUInteger nt = 256;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(chosen) offset:ds4_gpu_tensor_offset(chosen) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(rows) offset:ds4_gpu_tensor_offset(rows) atIndex:2];
        [enc setThreadgroupMemoryLength:(((nt + 1) * sizeof(uint32_t)) + 15u) & ~(NSUInteger)15u atIndex:0];
        [enc setThreadgroupMemoryLength:((NSUInteger)g_max + 15u) & ~(NSUInteger)15u atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 group rows (n)");
    }
}

/* ---- Hy4 prefill attention on ds4's tiled FlashAttention (llms 12-08, HY4_FA_PREFILL; kernel_flash_attn_ext_f16_dk576_dv512) ----
 * out [n][n_head][512] from q [n][n_head][576] (F32) and the layer's cache kc [cells][576] (F32): the attended cells [k0, pos0 + n) copied to F16 (k0 = 0 with
 * selected lists or a causal layer, the window's first cell otherwise), the mask (kernel_hy4_fa_mask_*), then ds4's DeepSeek prefill steps -- pad, block map,
 * attention with the per-head sinks -- with K rows of 576 halfs whose first 512 are the values. */
static id<MTLBuffer> g_hy4_fa_mask_buffer;
static NSUInteger g_hy4_fa_mask_bytes;
static unsigned long long g_hy4_fa_calls;
static void hy4_fa_report(void) { fprintf(stderr, "hy4 fa: %llu prefill FlashAttention calls\n", g_hy4_fa_calls); }
typedef struct { uint32_t n_keys, k0, p0, window, use_rows, rows_stride, n_rows, rpp; } hy4_fa_mask_args_host;   /* llms 12-08: rpp (HY4_FA_HR) */
static unsigned long long g_hy4_fahr_calls;
static void hy4_fahr_report(void) { fprintf(stderr, "hy4 fa: %llu passes as heads as rows\n", g_hy4_fahr_calls); }
static uint32_t hy4_fahr(uint32_t n, uint32_t n_head) {
    static int on = -1;
    if (on < 0) { const char *v = getenv("HY4_FA_HR"); on = v && atoi(v) != 0; if (on) { atexit(hy4_fahr_report); fprintf(stderr, "hy4 fa: heads as rows for passes under 20 rows (HY4_FA_HR)\n"); } }
    return (on && n < 20u && n_head > 1u) ? n_head : 1u;
}
/* HY4_SPHR_PF (llms 12-08, apply_sphrpf.py; off unless set): an indexed layer's prefill attention over each row's own list (kernel_hy4_sphr: one
 * threadgroup a row and 8 heads, the list in blocks of 16 cells, the F32 cache rows halved when staged, Hy4's sinks) */
typedef struct { uint32_t q_row_stride, out_row_stride, rows_stride; float scale; } hy4_sphr_args_host;
static uint64_t g_hy4_sphr_calls = 0, g_hy4_sphr_h16 = 0, g_hy4_sphr16 = 0, g_hy4_sphr_unr = 0;
static void hy4_sphr_report(void) { fprintf(stderr, "hy4 sphr: %llu sparse prefill attention calls (F16 rows %llu, sixteen-head K %llu, unrolled eight-head %llu)\n", (unsigned long long)g_hy4_sphr_calls, (unsigned long long)g_hy4_sphr_h16, (unsigned long long)g_hy4_sphr16, (unsigned long long)g_hy4_sphr_unr); }
int ds4_gpu_hy4_sphr_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kc, const void *model_map, uint64_t model_size,
                            uint64_t sinks_offset, uint32_t n_head, const ds4_gpu_tensor *rows, const ds4_gpu_tensor *rows_n, uint32_t rows_stride,
                            uint32_t q_row_stride, uint32_t out_row_stride, float scale, uint32_t n, uint32_t n_cells) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !q || !kc || !rows || !rows_n || !n || !n_head || (n_head % 8u)) return 0;
    static int h16 = -1, s16 = -1;
    if (h16 < 0) { const char *v = getenv("HY4_SPHR_H16"); h16 = v && atoi(v) != 0; if (h16) fprintf(stderr, "hy4 sphr: F16 cache rows (the layer's cells converted once a call)\n"); }
    if (s16 < 0) { const char *v = getenv("HY4_SPHR16"); s16 = v && atoi(v) != 0; if (s16) fprintf(stderr, "hy4 sphr: the default's sixteen-head kernel (kernel_hy4_sphr16)\n"); }
    static bool reg = false;
    if (!reg) { reg = true; atexit(hy4_sphr_report); }
    g_hy4_sphr_calls++;
    @autoreleasepool {
        uint64_t si = 0;
        id<MTLBuffer> sb = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, (uint64_t)n_head * 4u, &si);
        if (!sb) return 0;
        hy4_sphr_args_host a = { q_row_stride, out_row_stride, rows_stride, scale };
        id<MTLBuffer> b[6] = { ds4_gpu_tensor_buffer(q), ds4_gpu_tensor_buffer(kc), ds4_gpu_tensor_buffer(rows), ds4_gpu_tensor_buffer(rows_n), sb, ds4_gpu_tensor_buffer(out) };
        NSUInteger o[6] = { (NSUInteger)ds4_gpu_tensor_offset(q), (NSUInteger)ds4_gpu_tensor_offset(kc), (NSUInteger)ds4_gpu_tensor_offset(rows),
                            (NSUInteger)ds4_gpu_tensor_offset(rows_n), (NSUInteger)si, (NSUInteger)ds4_gpu_tensor_offset(out) };
        const NSUInteger shm = (NSUInteger)(16u * 576u * 2u + (4u * 8u * 16u + 8u * 16u + 64u + 8u + 8u) * 4u);
        if (h16 && n_cells) {
            const uint64_t cnt = (uint64_t)n_cells * 576u;
            if ((uint64_t)ds4_gpu_tensor_offset(kc) + cnt * 4u > ds4_gpu_tensor_bytes(kc)) return 0;
            if (!ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer, &g_flash_attn_kv_bytes, (NSUInteger)(cnt * 2u), "ds4_flash_attn_kv_f16")) return 0;
            const bool k16 = s16 && (n_head % 16u) == 0;
            id<MTLComputePipelineState> ph = ds4_gpu_get_pipeline(k16 ? "kernel_hy4_sphr16" : "kernel_hy4_sphr_h");
            if (!ph) return 0;
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;
            if (!ds4_gpu_encode_cpy_f32_f16_1d(cb, ds4_gpu_tensor_buffer(kc), (NSUInteger)ds4_gpu_tensor_offset(kc), g_flash_attn_kv_buffer, 0, cnt)) return 0;
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:ph];
            [enc setBytes:&a length:sizeof a atIndex:0];
            [enc setBuffer:b[0] offset:o[0] atIndex:1];
            [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
            for (int bi = 2; bi < 6; bi++) [enc setBuffer:b[bi] offset:o[bi] atIndex:(NSUInteger)(bi + 1)];
            if (k16) {
                [enc setThreadgroupMemoryLength:23744u atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(n, n_head / 16u, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                g_hy4_sphr16++;
            } else {
                [enc setThreadgroupMemoryLength:((shm + 15u) & ~(NSUInteger)15u) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(n, n_head / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            ds4_gpu_end_compute_encoder(cb, enc);
            g_hy4_sphr_h16++;
            return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 sparse prefill attention (F16 rows)");
        }
        static int unr = -1;
        if (unr < 0) { const char *v = getenv("HY4_SPHR_UNROLL"); unr = v && atoi(v) != 0; if (unr) fprintf(stderr, "hy4 sphr: the unrolled eight-head kernel (kernel_hy4_sphr_u)\n"); }
        if (unr) g_hy4_sphr_unr++;
        return hy4_simple_dispatch(unr ? "kernel_hy4_sphr_u" : "kernel_hy4_sphr", &a, sizeof a, b, o, 6, MTLSizeMake(n, n_head / 8u, 1), MTLSizeMake(128, 1, 1), false, shm,
                                   "Hy4 sparse prefill attention");
    }
}
/* ---- llms 12-08 HY4_KV16 (apply_kv16.py): F16 key rows written once, read in place; the window mask and block map once a pass ---- */
static const ds4_gpu_tensor *g_hy4_kc16 = NULL;
static unsigned long long g_hy4_kv16_calls, g_hy4_kv16_hits, g_hy4_kv16_builds;
static void hy4_kv16_report(void) { fprintf(stderr, "hy4 kv16: %llu calls on F16 keys, window mask built %llu, reused %llu\n", g_hy4_kv16_calls, g_hy4_kv16_builds, g_hy4_kv16_hits); }
typedef struct { uint32_t nk, k0, p0, window, nr, rpp; } hy4_kv16_key;
static hy4_kv16_key g_kv16_key[2]; static int g_kv16_valid[2], g_kv16_next;
static id<MTLBuffer> g_kv16_mask[2], g_kv16_blk[2]; static NSUInteger g_kv16_mask_bytes[2], g_kv16_blk_bytes[2];
int ds4_gpu_hy4_f16_rows_tensor(ds4_gpu_tensor *dst16, uint64_t dst_off_bytes, const ds4_gpu_tensor *src, uint64_t src_off_bytes, uint64_t n_elems) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst16 || !src || !n_elems) return 0;
    @autoreleasepool {
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (!ds4_gpu_encode_cpy_f32_f16_1d(cb, ds4_gpu_tensor_buffer(src), (NSUInteger)ds4_gpu_tensor_offset(src) + (NSUInteger)src_off_bytes,
                                           ds4_gpu_tensor_buffer(dst16), (NSUInteger)ds4_gpu_tensor_offset(dst16) + (NSUInteger)dst_off_bytes, (uint32_t)n_elems)) return 0;
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 F16 key rows");
    }
}
int ds4_gpu_hy4_fa_prefill_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kc, const void *model_map, uint64_t model_size,
                                  uint64_t sinks_offset, uint32_t n_head, uint32_t kd, uint32_t vd, uint32_t pos0, uint32_t window, float scale,
                                  const ds4_gpu_tensor *rows, const ds4_gpu_tensor *rows_n, uint32_t rows_stride, uint32_t q_row_stride,
                                  uint32_t out_row_stride, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !q || !kc || !n || !n_head || kd != 576u || vd != 512u || q_row_stride != n_head * kd || out_row_stride != n_head * vd || (rows && !rows_n)) return 0;
    static bool reg = false;
    if (!reg) { reg = true; atexit(hy4_fa_report); }
    g_hy4_fa_calls++;
    const ds4_gpu_tensor *kc16 = g_hy4_kc16;   /* llms 12-08 HY4_KV16: consumed by this call */
    g_hy4_kc16 = NULL;
    /* llms 12-08 (apply_bigchunk.py): a window layer's first key rounded down to the kernel's 64-key block, so a row meets the same absolute key
     * blocks in a chunk of any size (bitwise across chunkings); the keys before the window are masked by kernel_hy4_fa_mask_fill */
    const uint32_t k0 = rows ? 0u : (window && pos0 + 1u > window ? ((pos0 + 1u - window) / 64u) * 64u : 0u);
    const uint32_t n_keys = pos0 + n - k0;
    /* HY4_FA_VEC=R (llms 12-08, apply_favec.py; off unless set): passes of at most R rows without row lists (the window layers at the verify and the
     * one-row decode) on the vec kernel; HY4_FA_VEC_NWG=32 splits a row's keys over 32 workgroups and a reduce, 1 (default) one threadgroup a row */
    static int favec = -1, favnwg = 1;
    if (favec < 0) {
        const char *v = getenv("HY4_FA_VEC"); favec = v ? atoi(v) : 0; if (favec > 16) favec = 16;
        v = getenv("HY4_FA_VEC_NWG"); favnwg = v && atoi(v) == 32 ? 32 : 1;
        if (favec > 0) fprintf(stderr, "hy4 fa: passes of up to %d rows on the vec kernel at the window layers (%d workgroups a row)\n", favec, favnwg);
    }
    /* HY4_FA_WIN_MMA=1 (llms 12-08, apply_winmma.py; off unless set): the passes HY4_FA_VEC routes here take the MMA kernel below, not the vec kernel */
    static int winmma = -1;
    if (winmma < 0) { const char *v = getenv("HY4_FA_WIN_MMA"); winmma = v && atoi(v) != 0; if (winmma) fprintf(stderr, "hy4 fa: the window layers' decode-shaped passes on the MMA kernel\n"); }
    if (favec > 0 && !winmma && !rows && n <= (uint32_t)favec) {
        const uint32_t C = 32u, nwg = (uint32_t)favnwg, vsg = ds4_gpu_flash_attn_vec_nsg(n_keys, nwg, C);
        const bool kvpad = (n_keys % C) != 0;
        const NSUInteger rf16 = (NSUInteger)kd * 2u, mbytes = (NSUInteger)n_keys * n * 2u, kvbytes = (NSUInteger)n_keys * rf16;
        const NSUInteger pbytes = kvpad ? (NSUInteger)C * (2u * rf16 + (NSUInteger)n * 2u) : 16u;
        const NSUInteger nrows = (NSUInteger)n * n_head;
        const NSUInteger tbytes = nwg > 1u ? nrows * (NSUInteger)vd * nwg * 4u + nrows * 2u * nwg * 4u : 16u;
        @autoreleasepool {
            if (!ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer, &g_flash_attn_kv_bytes, kvbytes, "ds4_flash_attn_kv_f16") ||
                !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer, &g_flash_attn_pad_bytes, pbytes, "ds4_flash_attn_pad") ||
                !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_tmp_buffer, &g_flash_attn_tmp_bytes, tbytes, "ds4_flash_attn_tmp") ||
                !ds4_gpu_ensure_scratch_buffer(&g_hy4_fa_mask_buffer, &g_hy4_fa_mask_bytes, mbytes, "hy4_fa_mask")) return 0;
            uint64_t vsi = 0;
            id<MTLBuffer> vsb = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, (uint64_t)n_head * 4u, &vsi);
            id<MTLComputePipelineState> vpf = ds4_gpu_get_pipeline("kernel_hy4_fa_mask_fill");
            id<MTLComputePipelineState> vpp = kvpad ? ds4_gpu_get_flash_attn_pad_pipeline(true, (int32_t)C) : nil;
            id<MTLComputePipelineState> vpa = ds4_gpu_get_flash_attn_vec_pipeline("kernel_flash_attn_ext_vec_f16_dk576_dv512", true, true, false, false, kvpad, false,
                                                                                  (int32_t)kd, (int32_t)kd, (int32_t)vsg, (int32_t)nwg);
            id<MTLComputePipelineState> vpr = nwg > 1u ? ds4_gpu_get_flash_attn_reduce_pipeline((int32_t)vd, (int32_t)nwg, false) : nil;
            if (!vsb || !vpf || (kvpad && !vpp) || !vpa || (nwg > 1u && !vpr)) return 0;
            int vowned = 0;
            id<MTLCommandBuffer> vcb = ds4_gpu_command_buffer(&vowned);
            if (!vcb) return 0;
            if (!ds4_gpu_encode_cpy_f32_f16_1d(vcb, ds4_gpu_tensor_buffer(kc), (NSUInteger)ds4_gpu_tensor_offset(kc) + (NSUInteger)k0 * kd * 4u,
                                               g_flash_attn_kv_buffer, 0, n_keys * kd)) return 0;
            hy4_fa_mask_args_host vma = { n_keys, k0, pos0, window, 0u, rows_stride, n, 0u };
            id<MTLComputeCommandEncoder> venc = ds4_gpu_compute_encoder(vcb);
            [venc setComputePipelineState:vpf];
            [venc setBytes:&vma length:sizeof vma atIndex:0];
            [venc setBuffer:g_hy4_fa_mask_buffer offset:0 atIndex:1];
            [venc dispatchThreads:MTLSizeMake(n_keys, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(vcb, venc);
            if (kvpad) {
                ds4_gpu_flash_attn_pad_args vpd = { .ne11 = (int32_t)n_keys, .ne_12_2 = 1, .ne_12_3 = 1, .nb11 = rf16, .nb12 = (uint64_t)n_keys * rf16,
                    .nb13 = (uint64_t)n_keys * rf16, .nb21 = rf16, .nb22 = (uint64_t)n_keys * rf16, .nb23 = (uint64_t)n_keys * rf16,
                    .ne31 = (int32_t)n, .ne32 = 1, .ne33 = 1, .nb31 = (uint64_t)n_keys * 2u, .nb32 = mbytes, .nb33 = mbytes };
                venc = ds4_gpu_compute_encoder(vcb);
                [venc setComputePipelineState:vpp];
                [venc setBytes:&vpd length:sizeof vpd atIndex:0];
                [venc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:1];
                [venc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
                [venc setBuffer:g_hy4_fa_mask_buffer offset:0 atIndex:3];
                [venc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:4];
                [venc dispatchThreadgroups:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                ds4_gpu_end_compute_encoder(vcb, venc);
            }
            ds4_gpu_flash_attn_vec_args va = { .ne01 = (int32_t)n, .ne02 = (int32_t)n_head, .ne03 = 1, .nb01 = (uint64_t)n_head * kd * 4u, .nb02 = (uint64_t)kd * 4u,
                .nb03 = (uint64_t)n * n_head * kd * 4u, .ne11 = (int32_t)n_keys, .ne_12_2 = 1, .ne_12_3 = 1, .ns10 = (int32_t)kd, .nb11 = rf16,
                .nb12 = (uint64_t)n_keys * rf16, .nb13 = (uint64_t)n_keys * rf16, .ns20 = (int32_t)kd, .nb21 = rf16,
                .nb22 = (uint64_t)n_keys * rf16, .nb23 = (uint64_t)n_keys * rf16, .ne31 = (int32_t)n, .ne32 = 1, .ne33 = 1,
                .nb31 = (uint64_t)n_keys * 2u, .nb32 = mbytes, .nb33 = mbytes, .ne1 = (int32_t)n_head, .ne2 = (int32_t)n, .ne3 = 1,
                .scale = scale, .max_bias = 0.0f, .m0 = 0.0f, .m1 = 0.0f, .n_head_log2 = 0, .logit_softcap = 0.0f };
            const NSUInteger vshared = ds4_gpu_align_up_ns((ds4_gpu_align_up_ns(kd, 128u) + 4u * C + 2u * ds4_gpu_align_up_ns(vd, 128u)) * (NSUInteger)vsg * 2u, 16u);
            venc = ds4_gpu_compute_encoder(vcb);
            [venc setComputePipelineState:vpa];
            [venc setBytes:&va length:sizeof va atIndex:0];
            [venc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
            [venc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
            [venc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:3];
            [venc setBuffer:g_hy4_fa_mask_buffer offset:0 atIndex:4];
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
    const uint32_t nqptg = 8, ncpsg = 64, nsg = 8;
    const uint32_t hr = hy4_fahr(n, n_head), nr = n * hr;   /* llms 12-08 HY4_FA_HR: nr rows of n_head / hr heads */
    if (hr > 1u) g_hy4_fahr_calls++;
    /* HY4_KV16: F16 key rows in place, the key count padded to the 64-key block inside the zeroed slack, the window mask / block map from the slot cache */
    const bool use16 = kc16 != NULL && !rows;
    const uint32_t nk = use16 ? ((n_keys + ncpsg - 1u) / ncpsg) * ncpsg : n_keys;
    const bool has_kvpad = !use16 && (n_keys % ncpsg) != 0, bc_mask = (nr % nqptg) != 0;
    const NSUInteger row_f16 = (NSUInteger)kd * 2u, mask_bytes = (NSUInteger)nk * nr * 2u, kv_bytes = use16 ? 16u : (NSUInteger)n_keys * row_f16;
    const NSUInteger pad_bytes = has_kvpad ? (NSUInteger)ncpsg * (2u * row_f16 + (NSUInteger)nr * 2u) : 16u;
    const NSUInteger nblk0 = ((NSUInteger)nk + ncpsg - 1u) / ncpsg, nblk1 = ((NSUInteger)nr + nqptg - 1u) / nqptg;
    const NSUInteger blk_bytes = ds4_gpu_align_up_ns(nblk0 * nblk1, 32u);
    @autoreleasepool {
        if (!ds4_gpu_ensure_scratch_buffer(&g_flash_attn_kv_buffer, &g_flash_attn_kv_bytes, kv_bytes, "ds4_flash_attn_kv_f16") ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer, &g_flash_attn_pad_bytes, pad_bytes, "ds4_flash_attn_pad") ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_blk_buffer, &g_flash_attn_blk_bytes, blk_bytes, "ds4_flash_attn_blk") ||
            !ds4_gpu_ensure_scratch_buffer(&g_hy4_fa_mask_buffer, &g_hy4_fa_mask_bytes, use16 ? 16u : mask_bytes, "hy4_fa_mask")) return 0;
        id<MTLBuffer> MB = g_hy4_fa_mask_buffer, BB = g_flash_attn_blk_buffer;
        bool mhit = false;
        if (use16) {
            static bool kreg = false;
            if (!kreg) { kreg = true; atexit(hy4_kv16_report); }
            const hy4_kv16_key key = { nk, k0, pos0, window, nr, hr };
            int slot = -1;
            for (int i = 0; i < 2; i++) if (g_kv16_valid[i] && memcmp(&g_kv16_key[i], &key, sizeof key) == 0) slot = i;
            mhit = slot >= 0;
            if (!mhit) { slot = g_kv16_next; g_kv16_next ^= 1; g_kv16_key[slot] = key; g_kv16_valid[slot] = 1; }
            if (!ds4_gpu_ensure_scratch_buffer(&g_kv16_mask[slot], &g_kv16_mask_bytes[slot], mask_bytes, "hy4_kv16_mask") ||
                !ds4_gpu_ensure_scratch_buffer(&g_kv16_blk[slot], &g_kv16_blk_bytes[slot], blk_bytes, "hy4_kv16_blk")) { g_kv16_valid[slot] = 0; return 0; }
            MB = g_kv16_mask[slot]; BB = g_kv16_blk[slot];
            g_hy4_kv16_calls++; if (mhit) g_hy4_kv16_hits++; else g_hy4_kv16_builds++;
        }
        uint64_t si = 0;
        id<MTLBuffer> sb = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, (uint64_t)n_head * 4u, &si);
        id<MTLComputePipelineState> pf = ds4_gpu_get_pipeline("kernel_hy4_fa_mask_fill"), pr = rows ? ds4_gpu_get_pipeline("kernel_hy4_fa_mask_rows") : nil;
        id<MTLComputePipelineState> pp = has_kvpad ? ds4_gpu_get_flash_attn_pad_pipeline(true, (int32_t)ncpsg) : nil;
        id<MTLComputePipelineState> pb = ds4_gpu_get_flash_attn_blk_pipeline((int32_t)nqptg, (int32_t)ncpsg);
        id<MTLComputePipelineState> pa = ds4_gpu_get_flash_attn_pipeline("kernel_flash_attn_ext_f16_dk576_dv512", true, true, false, false, has_kvpad, bc_mask,
                                                                         (int32_t)kd, (int32_t)kd, (int32_t)nsg);
        if (!sb || !pf || (rows && !pr) || (has_kvpad && !pp) || !pb || !pa) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (!use16 && !ds4_gpu_encode_cpy_f32_f16_1d(cb, ds4_gpu_tensor_buffer(kc), (NSUInteger)ds4_gpu_tensor_offset(kc) + (NSUInteger)k0 * kd * 4u,
                                                     g_flash_attn_kv_buffer, 0, n_keys * kd)) return 0;
        id<MTLBuffer> KB = use16 ? ds4_gpu_tensor_buffer(kc16) : g_flash_attn_kv_buffer;
        const NSUInteger KO = use16 ? (NSUInteger)ds4_gpu_tensor_offset(kc16) + (NSUInteger)k0 * row_f16 : 0u;
        hy4_fa_mask_args_host ma = { nk, k0, pos0, window, rows ? 1u : 0u, rows_stride, nr, hr };
        id<MTLComputeCommandEncoder> enc = nil;
        if (!mhit) {
            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pf];
            [enc setBytes:&ma length:sizeof ma atIndex:0];
            [enc setBuffer:MB offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nk, nr, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        if (rows) {
            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pr];
            [enc setBytes:&ma length:sizeof ma atIndex:0];
            [enc setBuffer:MB offset:0 atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(rows) offset:ds4_gpu_tensor_offset(rows) atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(rows_n) offset:ds4_gpu_tensor_offset(rows_n) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(nr, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        if (has_kvpad) {
            ds4_gpu_flash_attn_pad_args pd = { .ne11 = (int32_t)n_keys, .ne_12_2 = 1, .ne_12_3 = 1, .nb11 = row_f16, .nb12 = (uint64_t)n_keys * row_f16,
                .nb13 = (uint64_t)n_keys * row_f16, .nb21 = row_f16, .nb22 = (uint64_t)n_keys * row_f16, .nb23 = (uint64_t)n_keys * row_f16,
                .ne31 = (int32_t)nr, .ne32 = 1, .ne33 = 1, .nb31 = (uint64_t)n_keys * 2u, .nb32 = mask_bytes, .nb33 = mask_bytes };
            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pp];
            [enc setBytes:&pd length:sizeof pd atIndex:0];
            [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:1];
            [enc setBuffer:g_flash_attn_kv_buffer offset:0 atIndex:2];
            [enc setBuffer:g_hy4_fa_mask_buffer offset:0 atIndex:3];
            [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ncpsg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        if (!mhit) {
            ds4_gpu_flash_attn_blk_args ba = { .ne01 = (int32_t)nr, .ne30 = (int32_t)nk, .ne31 = (int32_t)nr, .ne32 = 1, .ne33 = 1,
                                               .nb31 = (uint64_t)nk * 2u, .nb32 = mask_bytes, .nb33 = mask_bytes };
            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pb];
            [enc setBytes:&ba length:sizeof ba atIndex:0];
            [enc setBuffer:MB offset:0 atIndex:1];
            [enc setBuffer:BB offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(nblk0, nblk1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
        }
        ds4_gpu_flash_attn_vec_args fa = { .ne01 = (int32_t)nr, .ne02 = (int32_t)(n_head / hr), .ne03 = 1, .nb01 = hr > 1u ? (uint64_t)kd * 4u : (uint64_t)n_head * kd * 4u, .nb02 = hr > 1u ? (uint64_t)nr * kd * 4u : (uint64_t)kd * 4u,
            .nb03 = (uint64_t)n * n_head * kd * 4u, .ne11 = (int32_t)nk, .ne_12_2 = 1, .ne_12_3 = 1, .ns10 = (int32_t)kd, .nb11 = row_f16,
            .nb12 = (uint64_t)nk * row_f16, .nb13 = (uint64_t)nk * row_f16, .ns20 = (int32_t)kd, .nb21 = row_f16,
            .nb22 = (uint64_t)nk * row_f16, .nb23 = (uint64_t)nk * row_f16, .ne31 = (int32_t)nr, .ne32 = 1, .ne33 = 1,
            .nb31 = (uint64_t)nk * 2u, .nb32 = mask_bytes, .nb33 = mask_bytes, .ne1 = (int32_t)(n_head / hr), .ne2 = (int32_t)nr, .ne3 = 1,
            .scale = scale, .max_bias = 0.0f, .m0 = 0.0f, .m1 = 0.0f, .n_head_log2 = 0, .logit_softcap = 0.0f, .n_sink_rows = hr > 1u ? (int32_t)n_head : 0 };
        const NSUInteger shared = ds4_gpu_align_up_ns((NSUInteger)nqptg * ((NSUInteger)kd + 2u * ds4_gpu_align_up_ns(vd, 64u) + 4u * ncpsg) * 2u, 16u);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pa];
        [enc setBytes:&fa length:sizeof fa atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:KB offset:KO atIndex:2];
        [enc setBuffer:KB offset:KO atIndex:3];
        [enc setBuffer:MB offset:0 atIndex:4];
        [enc setBuffer:sb offset:(NSUInteger)si atIndex:5];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
        [enc setBuffer:BB offset:0 atIndex:7];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:8];
        [enc setThreadgroupMemoryLength:shared atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(nblk1, n_head / hr, 1) threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 prefill FlashAttention");
    }
}
int ds4_gpu_hy4_fa_prefill16(const ds4_gpu_tensor *kc16, ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kc, const void *model_map, uint64_t model_size,
                             uint64_t sinks_offset, uint32_t n_head, uint32_t kd, uint32_t vd, uint32_t pos0, uint32_t window, float scale,
                             const ds4_gpu_tensor *rows, const ds4_gpu_tensor *rows_n, uint32_t rows_stride, uint32_t q_row_stride,
                             uint32_t out_row_stride, uint32_t n) {
    g_hy4_kc16 = kc16;
    return ds4_gpu_hy4_fa_prefill_tensor(out, q, kc, model_map, model_size, sinks_offset, n_head, kd, vd, pos0, window, scale, rows, rows_n, rows_stride,
                                         q_row_stride, out_row_stride, n);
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
        [enc setThreadgroupMemoryLength:(bc_out ? 8192u : 6144u) atIndex:0];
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
    if (!out || !q || !kh || !vh || !n || !n_head || hd != 256u || (n_keys % 64u)) return 0;
    const uint32_t nqptg = 8, ncpsg = 64, nsg = 8;
    const bool bc_mask = (n % nqptg) != 0;
    const NSUInteger mask_bytes = (NSUInteger)n_keys * n * 2u, row = (NSUInteger)n_head * hd * 2u;
    const NSUInteger nblk0 = (NSUInteger)n_keys / ncpsg, nblk1 = ((NSUInteger)n + nqptg - 1u) / nqptg;
    const NSUInteger blk_bytes = ds4_gpu_align_up_ns(nblk0 * nblk1, 32u);
    @autoreleasepool {
        if (!ds4_gpu_ensure_scratch_buffer(&g_flash_attn_blk_buffer, &g_flash_attn_blk_bytes, blk_bytes, "ds4_flash_attn_blk") ||
            !ds4_gpu_ensure_scratch_buffer(&g_flash_attn_pad_buffer, &g_flash_attn_pad_bytes, 16u, "ds4_flash_attn_pad") ||
            !ds4_gpu_ensure_scratch_buffer(&g_hy4_fa_mask_buffer, &g_hy4_fa_mask_bytes, mask_bytes, "hy4_fa_mask")) return 0;
        uint64_t si = 0;
        id<MTLBuffer> sb = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, (uint64_t)n_head * 4u, &si);
        id<MTLComputePipelineState> pf = ds4_gpu_get_pipeline("kernel_hy4_fa_mask_fill");
        id<MTLComputePipelineState> pb = ds4_gpu_get_flash_attn_blk_pipeline((int32_t)nqptg, (int32_t)ncpsg);
        id<MTLComputePipelineState> pa = ds4_gpu_get_flash_attn_pipeline("kernel_flash_attn_ext_f16_dk256_dv256", true, true, false, false, false, bc_mask,
                                                                         (int32_t)(n_head * hd), (int32_t)(n_head * hd), (int32_t)nsg);
        if (!sb || !pf || !pb || !pa) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        hy4_fa_mask_args_host ma = { n_keys, k0, pos0, window, 0u, 0u, n, 0u };
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pf];
        [enc setBytes:&ma length:sizeof ma atIndex:0];
        [enc setBuffer:g_hy4_fa_mask_buffer offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(n_keys, n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        ds4_gpu_flash_attn_blk_args ba = { .ne01 = (int32_t)n, .ne30 = (int32_t)n_keys, .ne31 = (int32_t)n, .ne32 = 1, .ne33 = 1,
                                           .nb31 = (uint64_t)n_keys * 2u, .nb32 = mask_bytes, .nb33 = mask_bytes };
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pb];
        [enc setBytes:&ba length:sizeof ba atIndex:0];
        [enc setBuffer:g_hy4_fa_mask_buffer offset:0 atIndex:1];
        [enc setBuffer:g_flash_attn_blk_buffer offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(nblk0, nblk1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        ds4_gpu_flash_attn_vec_args fa = { .ne01 = (int32_t)n, .ne02 = (int32_t)n_head, .ne03 = 1, .nb01 = (uint64_t)n_head * hd * 4u, .nb02 = (uint64_t)hd * 4u,
            .nb03 = (uint64_t)n * n_head * hd * 4u, .ne11 = (int32_t)n_keys, .ne_12_2 = (int32_t)n_head, .ne_12_3 = 1, .ns10 = (int32_t)(n_head * hd), .nb11 = row,
            .nb12 = (uint64_t)hd * 2u, .nb13 = (uint64_t)n_keys * row, .ns20 = (int32_t)(n_head * hd), .nb21 = row,
            .nb22 = (uint64_t)hd * 2u, .nb23 = (uint64_t)n_keys * row, .ne31 = (int32_t)n, .ne32 = 1, .ne33 = 1,
            .nb31 = (uint64_t)n_keys * 2u, .nb32 = mask_bytes, .nb33 = mask_bytes, .ne1 = (int32_t)n_head, .ne2 = (int32_t)n, .ne3 = 1,
            .scale = scale, .max_bias = 0.0f, .m0 = 0.0f, .m1 = 0.0f, .n_head_log2 = 0, .logit_softcap = 0.0f };
        const NSUInteger shared = ds4_gpu_align_up_ns((NSUInteger)nqptg * ((NSUInteger)hd + 2u * ds4_gpu_align_up_ns(hd, 64u) + 4u * ncpsg) * 2u, 16u);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pa];
        [enc setBytes:&fa length:sizeof fa atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(kh) offset:ds4_gpu_tensor_offset(kh) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(vh) offset:ds4_gpu_tensor_offset(vh) atIndex:3];
        [enc setBuffer:g_hy4_fa_mask_buffer offset:0 atIndex:4];
        [enc setBuffer:sb offset:(NSUInteger)si atIndex:5];
        [enc setBuffer:g_flash_attn_pad_buffer offset:0 atIndex:6];
        [enc setBuffer:g_flash_attn_blk_buffer offset:0 atIndex:7];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:8];
        [enc setThreadgroupMemoryLength:shared atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(nblk1, n_head, 1) threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 decompressed FlashAttention");
    }
}



/* ---- llms 12-08 HY4_NGRAM_ROWS / HY4_KPOOL_ROWS (apply_ngrows.py): the per-row n-gram block and the per-group key pooling once over a pass */
typedef struct { uint32_t width, total; } hy4_bcast_rows_args_host;

int ds4_gpu_hy4_add_bcast_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b, uint32_t width, uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !a || !b || width == 0 || rows == 0) return 0;
    const uint64_t total = (uint64_t)width * rows;
    if (total > 0xFFFFFFFFull || ds4_gpu_tensor_bytes(a) < total * 4 || ds4_gpu_tensor_bytes(out) < total * 4 || ds4_gpu_tensor_bytes(b) < (uint64_t)width * 4) {
        fprintf(stderr, "ds4: Hy4 broadcast add received undersized buffers\n");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_add_bcast_rows");
        if (!pipeline) return 0;
        hy4_bcast_rows_args_host args = { width, (uint32_t)total };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(a) offset:ds4_gpu_tensor_offset(a) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(b) offset:ds4_gpu_tensor_offset(b) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
        const NSUInteger nt = 256;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((total + nt - 1) / nt), 1, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 broadcast add");
    }
}

/* llms 12-10 HY4_LOOP_FILE: out = a * b per column (b one row of width floats) */
int ds4_gpu_hy4_mul_bcast_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b, uint32_t width, uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !a || !b || width == 0 || rows == 0) return 0;
    const uint64_t total = (uint64_t)width * rows;
    if (total > 0xFFFFFFFFull || ds4_gpu_tensor_bytes(a) < total * 4 || ds4_gpu_tensor_bytes(out) < total * 4 || ds4_gpu_tensor_bytes(b) < (uint64_t)width * 4) {
        fprintf(stderr, "ds4: Hy4 broadcast multiply received undersized buffers\n");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_mul_bcast_rows");
        if (!pipeline) return 0;
        hy4_bcast_rows_args_host args = { width, (uint32_t)total };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(a) offset:ds4_gpu_tensor_offset(a) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(b) offset:ds4_gpu_tensor_offset(b) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
        const NSUInteger nt = 256;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((total + nt - 1) / nt), 1, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 broadcast add");
    }
}

int ds4_gpu_hy4_rms_norm_weight_strided_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                                               uint64_t weight_offset, uint32_t n, uint32_t rows, uint32_t x_stride, float eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || n == 0 || rows == 0 || (n & 3u) != 0 || x_stride < n || (x_stride & 3u) != 0) return 0;
    id<MTLComputePipelineState> pipeline = g_rms_norm_pipeline;
    if (!pipeline) return 0;
    @autoreleasepool {
        const uint64_t row_bytes = (uint64_t)n * sizeof(float), xs = (uint64_t)x_stride * sizeof(float);
        if (ds4_gpu_tensor_bytes(x) < xs * (uint64_t)(rows - 1) + row_bytes || ds4_gpu_tensor_bytes(out) < row_bytes * rows) {
            fprintf(stderr, "ds4: Hy4 strided RMS norm received undersized buffers\n");
            return 0;
        }
        if (weight_offset > model_size || row_bytes > model_size - weight_offset) return 0;
        uint64_t inner = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, row_bytes, &inner);
        if (!wbuf) return 0;
        /* ds4_gpu_rms_norm_weight_rows_impl's arguments and dispatch with the source rows x_stride floats apart */
        ds4_gpu_rms_norm_args args = ds4_gpu_make_rms_norm_args(n, rows, eps);
        args.nbf1[0] = xs; args.nbf2[0] = xs * rows; args.nbf3[0] = xs * rows;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:wbuf offset:(NSUInteger)inner atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:4];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(ds4_gpu_rms_norm_threads(n), 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 strided RMS norm");
    }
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
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_engram_mix_rows");
        if (!gbuf || !hbuf || !pipeline) return 0;
        hy4_engram_mix_rows_args_host args = { n_embd, eps, n_hc, 0 };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        const NSUInteger nt = 256;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(kv) offset:ds4_gpu_tensor_offset(kv) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(vn) offset:ds4_gpu_tensor_offset(vn) atIndex:3];
        [enc setBuffer:gbuf offset:(NSUInteger)gi atIndex:4];
        [enc setBuffer:hbuf offset:(NSUInteger)hi atIndex:5];
        [enc setThreadgroupMemoryLength:2 * nt * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_hc, rows, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 n-gram mix (rows)");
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
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_hy4_kpool_rows");
        if (!abuf || !nbuf || !pipeline) return 0;
        hy4_kpool_args_host args = { in_dim, kp, row0, eps };
        NSUInteger nt = 32;
        while (nt < in_dim) nt <<= 1;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(vals) offset:ds4_gpu_tensor_offset(vals) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(gates) offset:ds4_gpu_tensor_offset(gates) atIndex:2];
        [enc setBuffer:abuf offset:(NSUInteger)ai atIndex:3];
        [enc setBuffer:nbuf offset:(NSUInteger)ni atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:5];
        [enc setThreadgroupMemoryLength:nt * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 kpool (rows)");
    }
}

int ds4_gpu_hy4_rope_tail_step_tensor(ds4_gpu_tensor *x, uint32_t n_tok, uint32_t n_head, uint32_t head_dim, uint32_t n_rot, uint32_t pos0,
                                      uint32_t pos_step, uint32_t n_ctx_orig, bool inverse, float freq_base, float freq_scale, float ext_factor,
                                      float attn_factor, float beta_fast, float beta_slow) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || n_tok == 0 || n_head == 0 || head_dim == 0 || n_rot > head_dim || (n_rot & 1u) != 0) return 0;
    if (n_rot == 0) return 1;
    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        const uint64_t bytes = (uint64_t)n_tok * n_head * head_dim * sizeof(float);
        if (!xbuf || ds4_gpu_tensor_bytes(x) < bytes) { fprintf(stderr, "ds4: Hy4 stepped RoPE received an undersized buffer\n"); return 0; }
        /* ds4_gpu_rope_tail_tensor with the positions pos0 + t * pos_step */
        ds4_gpu_rope_tail_batch_args args = ds4_gpu_make_rope_tail_args(n_tok, n_head, head_dim, n_rot, n_ctx_orig, inverse,
                                                                         freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (!ds4_gpu_encode_rope_tail_inplace(cb, xbuf, ds4_gpu_tensor_offset(x), &args, n_tok, n_head, head_dim, pos0, pos_step)) return 0;
        if (!ds4_gpu_finish_command_buffer(cb, owned, "Hy4 stepped RoPE")) return 0;
    }
    return 1;
}


/* ---- llms 12-08 HY4_Q6U6_FILES (apply_q6u6.py): the 6-bit packs, one Metal buffer a mapped file, and their products */
static id<MTLBuffer> g_hy4q6_buf[8];
static int g_hy4q6_nbuf = 0;
int ds4_gpu_hy4_q6_attach(const void *map, uint64_t size) {
    if (!g_initialized && !ds4_gpu_init()) return -1;
    if (!map || !size || g_hy4q6_nbuf >= 8) return -1;
    const uint64_t page = (uint64_t)getpagesize(), len = (size + page - 1) / page * page;
    id<MTLBuffer> b = [g_device newBufferWithBytesNoCopy:(void *)map length:(NSUInteger)len options:ds4_gpu_model_resource_options() deallocator:nil];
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
            in_set = 1;
        }
    }
#endif
    fprintf(stderr, "hy4 q6u6: a pack buffer of %.2f GiB, %s the model residency set\n", (double)len / 1073741824.0, in_set ? "in" : "NOT in");
    g_hy4q6_buf[g_hy4q6_nbuf] = b;
    return g_hy4q6_nbuf++;
}
typedef struct {
    int32_t M, K, B, nb11_elems, ne0, nsg, ksplit, has_add, gz_b, r2;
    uint64_t head_stride_b, nb12_elems, dst_stride2;
    float qhl_margin, qhl_emax;
    int32_t qhl_mode, qhl_pad;
} hy4_qxu_args_host;
static int hy4q6_run(id<MTLBuffer> wb, uint64_t off, ds4_gpu_tensor *out, const ds4_gpu_tensor *x, uint32_t K, uint32_t M, uint32_t n) {
    if (!wb || !out || !x || !n || (K % 32u) || (M % 32u)) return 0;
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)n * K * 4 || ds4_gpu_tensor_bytes(out) < (uint64_t)n * M * 4) {
        fprintf(stderr, "ds4: Hy4 Q6U6 product received undersized buffers\n");
        return 0;
    }
    @autoreleasepool {
        static int pfmin = -1;
        if (pfmin < 0) { const char *v = getenv("HY4_Q6U6_PF"); pfmin = v ? atoi(v) : 48; if (pfmin < 9) pfmin = 9; fprintf(stderr, "hy4 q6u6: the 64 x 64 tiles from %d rows\n", pfmin); }
        const uint64_t lohi = (uint64_t)M * K * 3u / 4u;
        const int nb32 = (int)(K / 32u);
        id<MTLBuffer> b[4] = { wb, wb, ds4_gpu_tensor_buffer(x), ds4_gpu_tensor_buffer(out) };
        NSUInteger o[4] = { (NSUInteger)off, (NSUInteger)(off + lohi), (NSUInteger)ds4_gpu_tensor_offset(x), (NSUInteger)ds4_gpu_tensor_offset(out) };
        if (n >= (uint32_t)pfmin) {
            const int gz = (int)((n + 63u) / 64u);
            hy4_qxu_args_host qa = { (int32_t)M, (int32_t)K, (int32_t)n, (int32_t)K, (int32_t)M, 4, 1, 0, gz, 1, 0, 0, 0, 12.0f, 0.0f, 0, 0 };
            return hy4_simple_dispatch("kernel_hy4_q6_pf64", &qa, sizeof qa, b, o, 4, MTLSizeMake((M + 63u) / 64u, 1, (NSUInteger)gz), MTLSizeMake(128, 1, 1), false,
                                       9216u, "Hy4 Q6U6 64 x 64 product");
        }
        if (n >= 5u) {
            /* the default's rt path (k_my_q6rt1p_f32): ks 1, its simdgroup rule, 8-row tiles in grid z */
            int nsg = (K >= 8192u && M <= 4096u) ? 8 : ((nb32 >= 4) ? 4 : 2);
            while (nsg > 1 && nb32 < nsg) nsg /= 2;
            const int gz = (int)((n + 7u) / 8u);
            hy4_qxu_args_host qa = { (int32_t)M, (int32_t)K, (int32_t)n, (int32_t)K, (int32_t)M, nsg, 1, 0, gz, 1, 0, 0, 0, 12.0f, 0.0f, 0, 0 };
            return hy4_simple_dispatch("kernel_hy4_q6rt1", &qa, sizeof qa, b, o, 4, MTLSizeMake(M / 32u, 1, (NSUInteger)gz), MTLSizeMake((NSUInteger)nsg * 32u, 1, 1), false,
                                       (NSUInteger)nsg * 256u * sizeof(float), "Hy4 Q6U6 product (8-padded tiles)");
        }
        /* 1-4 rows: the default's b1 / pbo rule (k_my_q6p1, k_my_q6pbo2-4) */
        int nsg = (K >= 2048u) ? 8 : 4;
        while (nsg > 1 && nb32 < nsg) nsg /= 2;
        static const char *kn[5] = { NULL, "kernel_hy4_q6p_1", "kernel_hy4_q6p_2", "kernel_hy4_q6p_3", "kernel_hy4_q6p_4" };
        hy4_qxu_args_host qa = { (int32_t)M, (int32_t)K, (int32_t)n, (int32_t)K, (int32_t)M, nsg, 1, 0, 1, 1, 0, 0, 0, 12.0f, 0.0f, 0, 0 };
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
static id<MTLCommandBuffer> g_hy4_async_cb[4];
static int g_hy4_async_next = 0;
void *ds4_gpu_hy4_commit_async(void) {
    if (!g_batch_cb) return NULL;
    ds4_gpu_parallel_ffn_reset_state(YES);
    ds4_gpu_close_batch_encoder();
    id<MTLCommandBuffer> cb = g_batch_cb;
    g_batch_cb = nil;
    g_batch_has_work = NO;
    [cb commit];
    const int slot = g_hy4_async_next++ & 3;
    g_hy4_async_cb[slot] = cb;
    return (void *)(intptr_t)(slot + 1);
}
int ds4_gpu_hy4_wait_async(void *h) {
    const intptr_t i = (intptr_t)h - 1;
    if (i < 0 || i > 3) return 0;
    id<MTLCommandBuffer> cb = g_hy4_async_cb[i];
    if (!cb) return 1;
    [cb waitUntilCompleted];
    g_hy4_async_cb[i] = nil;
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

/* ---- llms 12-08 HY4_FA2P (apply_fa2p.py): the indexed layers' verify attention on the two-pass kernels ---- */
typedef struct { int32_t ne01, ne02; uint64_t nb01, nb02, nb03; int32_t ne11; uint64_t nb11, nb31, nb33; int32_t ne30, ne31, ne32, ne33, k_stride, idx_stride, t_base, t_len, ne1, ne2; float scale; int32_t has_sinks; } hy4_fa2p_args_host;
static id<MTLBuffer> g_hy4_fa2p_slc; static NSUInteger g_hy4_fa2p_slc_bytes; static unsigned long long g_hy4_fa2p_calls;
static void hy4_fa2p_report(void) { fprintf(stderr, "hy4 fa2p: %llu two-pass calls\n", g_hy4_fa2p_calls); }
int ds4_gpu_hy4_fa2p_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kc16, const void *model_map, uint64_t model_size,
                            uint64_t sinks_offset, uint32_t n_head, const ds4_gpu_tensor *rows, const ds4_gpu_tensor *rows_n, uint32_t rows_stride,
                            uint32_t q_row_stride, uint32_t out_row_stride, float scale, uint32_t max_cells, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !q || !kc16 || !rows || !rows_n || n_head != 32u || !n || q_row_stride != 32u * 576u || out_row_stride != 32u * 512u) return 0;
    static bool reg = false;
    if (!reg) { reg = true; atexit(hy4_fa2p_report); }
    const uint32_t ks = ((max_cells + 63u) / 64u) * 64u;
    const NSUInteger slc = (NSUInteger)n * 32u * ks * 2u;
    @autoreleasepool {
        if (!ds4_gpu_ensure_scratch_buffer(&g_hy4_fa2p_slc, &g_hy4_fa2p_slc_bytes, slc, "hy4_fa2p_slc")) return 0;
        uint64_t si = 0;
        id<MTLBuffer> sb = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, 32u * 4u, &si);
        id<MTLComputePipelineState> pq = ds4_gpu_get_pipeline("kernel_hy4_fa2p_qk"), ps = ds4_gpu_get_pipeline("kernel_hy4_fa2p_softmax"), pv = ds4_gpu_get_pipeline("kernel_hy4_fa2p_pv");
        if (!sb || !pq || !ps || !pv) return 0;
        hy4_fa2p_args_host a;
        memset(&a, 0, sizeof a);
        a.nb01 = (uint64_t)q_row_stride * 4u; a.nb02 = 576u * 4u; a.nb11 = 576u * 2u;
        a.k_stride = (int32_t)ks; a.idx_stride = (int32_t)rows_stride; a.t_base = 0; a.t_len = (int32_t)n; a.ne1 = 32; a.ne2 = (int32_t)n; a.scale = scale; a.has_sinks = 1;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pq];
        [enc setBytes:&a length:sizeof a atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(kc16) offset:ds4_gpu_tensor_offset(kc16) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(rows_n) offset:ds4_gpu_tensor_offset(rows_n) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(rows) offset:ds4_gpu_tensor_offset(rows) atIndex:4];
        [enc setBuffer:g_hy4_fa2p_slc offset:0 atIndex:5];
        [enc setThreadgroupMemoryLength:7680 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(ks / 64u, n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:ps];
        [enc setBytes:&a length:sizeof a atIndex:0];
        [enc setBuffer:sb offset:(NSUInteger)si atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(rows_n) offset:ds4_gpu_tensor_offset(rows_n) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(rows) offset:ds4_gpu_tensor_offset(rows) atIndex:3];
        [enc setBuffer:g_hy4_fa2p_slc offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(8, n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pv];
        [enc setBytes:&a length:sizeof a atIndex:0];
        [enc setBuffer:g_hy4_fa2p_slc offset:0 atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(kc16) offset:ds4_gpu_tensor_offset(kc16) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(rows_n) offset:ds4_gpu_tensor_offset(rows_n) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(rows) offset:ds4_gpu_tensor_offset(rows) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:5];
        [enc setThreadgroupMemoryLength:7168 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(8, n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        g_hy4_fa2p_calls++;
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 two-pass indexed attention");
    }
}

/* ---- llms 12-08 HY4_FA2P_GATHER (apply_fa2pg.py): the two-pass kernels on a compact F16 scratch gathered a call ---- */
static id<MTLBuffer> g_fa2pg_k = nil, g_fa2pg_iota = nil;
static NSUInteger g_fa2pg_k_bytes = 0;
static uint32_t g_fa2pg_iota_s = 0;
static unsigned long long g_fa2pg_calls = 0;
static void hy4_fa2pg_report(void) { fprintf(stderr, "hy4 fa2p gather: %llu calls\n", g_fa2pg_calls); }
int ds4_gpu_hy4_fa2pg_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kc, const void *model_map, uint64_t model_size,
                             uint64_t sinks_offset, uint32_t n_head, const ds4_gpu_tensor *rows, const ds4_gpu_tensor *rows_n, uint32_t rows_stride,
                             uint32_t q_row_stride, uint32_t out_row_stride, float scale, uint32_t max_cells, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !q || !kc || !rows || !rows_n || n_head != 32u || !n || n > 16u || q_row_stride != 32u * 576u || out_row_stride != 32u * 512u) return 0;
    static bool reg = false;
    if (!reg) { reg = true; atexit(hy4_fa2pg_report); }
    const uint32_t S = ((max_cells + 63u) / 64u) * 64u;
    const NSUInteger slc = (NSUInteger)n * 32u * S * 2u;
    @autoreleasepool {
        if (!g_fa2pg_iota || g_fa2pg_iota_s != S) {
            g_fa2pg_iota = [g_device newBufferWithLength:(NSUInteger)16u * S * 4u options:MTLResourceStorageModeShared];
            if (!g_fa2pg_iota) return 0;
            int32_t *p = (int32_t *)[g_fa2pg_iota contents];
            for (uint32_t t = 0; t < 16u; t++) for (uint32_t j = 0; j < S; j++) p[(uint64_t)t * S + j] = (int32_t)(t * S + j);
            g_fa2pg_iota_s = S;
        }
        if (!ds4_gpu_ensure_scratch_buffer(&g_fa2pg_k, &g_fa2pg_k_bytes, (NSUInteger)n * S * 576u * 2u, "hy4_fa2pg_k") ||
            !ds4_gpu_ensure_scratch_buffer(&g_hy4_fa2p_slc, &g_hy4_fa2p_slc_bytes, slc, "hy4_fa2p_slc")) return 0;
        uint64_t si = 0;
        id<MTLBuffer> sb = ds4_gpu_wrap_model_range(model_map, model_size, sinks_offset, 32u * 4u, &si);
        id<MTLComputePipelineState> pg = ds4_gpu_get_pipeline("kernel_hy4_fa2pg_gather"), pq = ds4_gpu_get_pipeline("kernel_hy4_fa2p_qk"),
                                    ps = ds4_gpu_get_pipeline("kernel_hy4_fa2p_softmax"), pv = ds4_gpu_get_pipeline("kernel_hy4_fa2p_pv");
        if (!sb || !pg || !pq || !ps || !pv) return 0;
        hy4_fa2p_args_host a;
        memset(&a, 0, sizeof a);
        a.nb01 = (uint64_t)q_row_stride * 4u; a.nb02 = 576u * 4u; a.nb11 = 576u * 2u;
        a.k_stride = (int32_t)S; a.idx_stride = (int32_t)S; a.t_base = 0; a.t_len = (int32_t)n; a.ne1 = 32; a.ne2 = (int32_t)n; a.scale = scale; a.has_sinks = 1;
        const uint32_t ga[4] = { S, rows_stride, 576u, n };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pg];
        [enc setBytes:ga length:sizeof ga atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(kc) offset:ds4_gpu_tensor_offset(kc) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(rows_n) offset:ds4_gpu_tensor_offset(rows_n) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(rows) offset:ds4_gpu_tensor_offset(rows) atIndex:3];
        [enc setBuffer:g_fa2pg_k offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(S, n, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pq];
        [enc setBytes:&a length:sizeof a atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(q) offset:ds4_gpu_tensor_offset(q) atIndex:1];
        [enc setBuffer:g_fa2pg_k offset:0 atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(rows_n) offset:ds4_gpu_tensor_offset(rows_n) atIndex:3];
        [enc setBuffer:g_fa2pg_iota offset:0 atIndex:4];
        [enc setBuffer:g_hy4_fa2p_slc offset:0 atIndex:5];
        [enc setThreadgroupMemoryLength:7680 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(S / 64u, n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:ps];
        [enc setBytes:&a length:sizeof a atIndex:0];
        [enc setBuffer:sb offset:(NSUInteger)si atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(rows_n) offset:ds4_gpu_tensor_offset(rows_n) atIndex:2];
        [enc setBuffer:g_fa2pg_iota offset:0 atIndex:3];
        [enc setBuffer:g_hy4_fa2p_slc offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(8, n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pv];
        [enc setBytes:&a length:sizeof a atIndex:0];
        [enc setBuffer:g_hy4_fa2p_slc offset:0 atIndex:1];
        [enc setBuffer:g_fa2pg_k offset:0 atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(rows_n) offset:ds4_gpu_tensor_offset(rows_n) atIndex:3];
        [enc setBuffer:g_fa2pg_iota offset:0 atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:5];
        [enc setThreadgroupMemoryLength:7168 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(8, n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        g_fa2pg_calls++;
        return ds4_gpu_finish_command_buffer(cb, owned, "Hy4 two-pass indexed attention, gathered");
    }
}


/* ---- llms 12-09 HY4_COPY_COMPUTE (apply_cpcompute.py; off unless set): ds4_gpu_tensor_copy's 16-byte-aligned copies as kernel_hy4_copy_u4 on the batch's
 * compute encoder -- every ds4_gpu_tensor_copy of the Hy4 path (the per-layer key store, the draft and catch-up state rows) closes the compute pass for a blit
 * pass and opens a new one; a layer-grained timeline put ~18 ms of GPU idle inside a verify among ~42 blits and ~90 passes (hy4_dstllayers_job). Unaligned
 * copies, or a copy outside a batch, stay blits. Exact: the same bytes. ---- */
static unsigned long long g_hy4_cpc_calls = 0, g_hy4_cpc_blits = 0;
static void hy4_cpc_report(void) { fprintf(stderr, "hy4 copy: %llu copies on the compute encoder, %llu left as blits\n", g_hy4_cpc_calls, g_hy4_cpc_blits); }
int ds4_gpu_tensor_copy_compute(ds4_gpu_tensor *dst, uint64_t dst_offset, const ds4_gpu_tensor *src, uint64_t src_offset, uint64_t bytes) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("HY4_COPY_COMPUTE"); on = v && atoi(v) != 0;
        if (on) { fprintf(stderr, "hy4 copy: tensor copies of 16-byte units on the compute encoder\n"); atexit(hy4_cpc_report); }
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

/* ---- llms 12-10 HY4_GPU_ARGMAX (ds4_hy4.h; off unless set): kernel_hy4_row_argmax, one threadgroup of 1,024 a row: out[2r] the row's first argmax, out[2r+1] its max's bits */
int ds4_gpu_hy4_row_argmax_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *logits, uint32_t rows, uint32_t V) {
    if (!out || !logits || !rows || !V) return 0;
    @autoreleasepool {
        const uint32_t a = V;
        id<MTLBuffer> b[2] = { ds4_gpu_tensor_buffer((ds4_gpu_tensor *)logits), ds4_gpu_tensor_buffer(out) };
        NSUInteger o[2] = { (NSUInteger)ds4_gpu_tensor_offset((ds4_gpu_tensor *)logits), (NSUInteger)ds4_gpu_tensor_offset(out) };
        return hy4_simple_dispatch("kernel_hy4_row_argmax", &a, sizeof a, b, o, 2, MTLSizeMake(rows, 1, 1), MTLSizeMake(1024, 1, 1), false, 32 * sizeof(float), "Hy4 row argmax");
    }
}
