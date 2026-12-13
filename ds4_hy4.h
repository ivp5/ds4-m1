#include <sys/stat.h>
#include <pthread.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
/* ds4_hy4.h -- Hy4-flash ('hy_v4_flash' GGUF) as a ds4 model family.
 *
 * Included once by ds4.c, after the metadata helpers and before config_validate_model.
 * Hy4-flash is assembled from parts ds4 already runs: GLM-DSA's MLA attention shape
 * (kv_lora 512, key / value MLA 256), DeepSeek V4's hyper-connection streams and indexer,
 * and Qwen4's hashed n-gram per-layer embeddings (here on four layers).  What it adds:
 * routed experts in a latent (ffn_routed_down before, ffn_routed_up after), a second norm
 * after each sublayer, an elementwise attention gate, per-layer head counts and window
 * pattern, kpool-4 indexer keys, and an F8_E4M3 n-gram table in the second file.
 */

typedef struct {
    uint32_t n_trunk;                               /* block_count minus the MTP block */
    uint8_t  head_count[DS4_MAX_LAYER];             /* 32 on full-attention layers, 64 on window layers */
    uint8_t  window[DS4_MAX_LAYER];                 /* sliding_window_pattern: 1 = window layer */
    uint8_t  indexed[DS4_MAX_LAYER];                /* attention.indexer.types: 1 = indexer layer */
    float    swiglu_clamp[DS4_MAX_LAYER];
    uint32_t n_latent;                              /* expert_latent_length */
    uint32_t kpool;
    bool     kpool_select_tail;
    float    hc_magnitude;
    float    rope_freq_base_window;
    uint32_t expert_gating_func;                    /* 2 = sigmoid */
    bool     expert_weights_norm;
    uint32_t n_ple_layers;
    uint32_t ple_layer[8];
    uint64_t ple_multiplier[8][DS4_MAX_PLE_NGRAM];  /* per n-gram layer, one per n-gram position */
    uint32_t ple_head_offset[DS4_MAX_PLE_HEADS];    /* all n-gram layers' heads, in order */
    uint32_t ple_head_vocab[DS4_MAX_PLE_HEADS];
    uint64_t ple_rows;
    uint32_t engram_pad_token;
    const ds4_tensor *ngram_table;                  /* per_layer_token_embd.weight, F8_E4M3 [head_dim x rows] */
    uint32_t n_bound;                               /* layer tensors bound by weights_bind_layer_hy4 */
    bool     expert_lt12;                           /* HY4_EXPERTS_LT12=1: the routed experts hold Neon's LT12 bit-planes under the
                                                     * IQ2_XXS tag (the serving file models/Hy4-flash-LT12-ALL41-d2q8) */
    bool     fd;                                    /* HY4_FD (default 1): the attention core by flash decode (kernel_hy4_fd_part / _reduce);
                                                       0: the head-serial kernels kernel_hy4_mla_sink_attn{,_rows} */
    uint8_t  nexp_dec[DS4_MAX_LAYER];               /* experts a row by layer for passes under 16 rows (HY4_DEC_NEXP_L "A-B:K,C:K"; 0 = all) */
    uint8_t  nexp_pf[DS4_MAX_LAYER];                /* the same for passes of 16 rows or more (HY4_PF_NEXP_L) -- the cut of the llama.cpp
                                                     * path's graph (hy4_pf_nexp: the top K of the router's own order, renormalized over K) */
} ds4_hy4_config;

static ds4_hy4_config g_hy4;

#if defined(__APPLE__) && !defined(DS4_NO_GPU)
/* One Metal worker. Allocate once on startup. Each request overwrites its
 * token prefix. Only the current verify rows of logits are ever read. */
static struct {
    float *logits, *zero;
    int32_t *request;
    uint8_t *ng_ok;
    dispatch_group_t ng_group;
} g_hy4_host;

enum { HY4_STREAM_MAX = DS4_MAX_LAYER, HY4_STREAM_NE = 512, HY4_STREAM_STRIDE = 1536*1536/256*66 };
static struct {
    uint32_t count;
    uint64_t slot[HY4_STREAM_MAX][3];
    uint64_t source[HY4_STREAM_MAX][3]; /* zero denotes a resident layer */
    uint64_t offsets[3 * HY4_STREAM_MAX + 1], sizes[3 * HY4_STREAM_MAX + 1];
    uint64_t max_tensor, saved;
    ds4_gpu_tensor *banks[HY4_STREAM_MAX];
    uint8_t *owner[HY4_STREAM_MAX];
    uint32_t capacity, layers;
    bool striped, overlap;
    uint64_t hits, misses, calls, fill_ns;
} g_hy4_stream;
#endif

static bool ds4_model_is_hy4(void) {
    return DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_HY4;
}

static const ds4_shape DS4_SHAPE_HY4_FLASH = {
    .name = "Hy4-flash",
    .family = DS4_MODEL_FAMILY_HY4,
    .variant = DS4_VARIANT_HY4_FLASH,
    .n_layer = 43,
    .n_embd = 3072,
    .n_vocab = 120832,
    .n_head = 64,
    .n_head_kv = 1,
    .n_head_dim = 576,
    .n_value_dim = 512,
    .n_rot = 64,
    .n_lora_q = 1024,
    .n_expert = 512,
    .n_expert_used = 16,
    .n_expert_shared = 1,
    .n_ff_exp = 1536,
    .n_ff_dense = 13824,
    .n_swa = 512,
    .n_indexer_head = 16,
    .n_indexer_head_dim = 128,
    .n_indexer_top_k = 2048,
    .n_hc = 4,
    .n_nextn_predict = 1,
    .n_leading_dense = 1,
    .n_kv_lora = 512,
    .n_key_mla = 256,
    .n_value_mla = 256,
    .n_ple_ngram = 3,
    .n_ple_heads_per_ngram = 8,
    .n_ple_head_dim = 96,
    .rms_eps = 1.0e-5f,
    .hc_eps = 1.0e-6f,
    .expert_weight_scale = 3.998f,
    .swiglu_clamp_exp = 10.0f,
    .rope_freq_base = 10000000.0f,
    .rope_orig_ctx = 1048576,
};

/* A metadata array of booleans, integers or floats, read element by element. */
static uint32_t hy4_read_array(const ds4_model *m, const char *key, double *out, uint32_t max) {
    ds4_array_ref arr;
    if (!model_get_array(m, key, &arr)) {
        fprintf(stderr, "ds4: required array metadata key is missing: %s\n", key);
        exit(1);
    }
    if (arr.len > max) {
        fprintf(stderr, "ds4: metadata array %s has %" PRIu64 " entries, at most %u supported\n", key, arr.len, max);
        exit(1);
    }
    ds4_cursor c = cursor_at(m, arr.data_pos);
    for (uint64_t i = 0; i < arr.len; i++) {
        if (arr.type == GGUF_VALUE_BOOL || arr.type == GGUF_VALUE_UINT8 || arr.type == GGUF_VALUE_INT8) {
            uint8_t v = 0;
            if (!cursor_read(&c, &v, 1)) ds4_die(c.error);
            out[i] = arr.type == GGUF_VALUE_INT8 ? (double)(int8_t)v : (double)v;
        } else if (arr.type == GGUF_VALUE_UINT32 || arr.type == GGUF_VALUE_INT32) {
            uint32_t v = 0;
            if (!cursor_u32(&c, &v)) ds4_die(c.error);
            out[i] = arr.type == GGUF_VALUE_INT32 ? (double)(int32_t)v : (double)v;
        } else if (arr.type == GGUF_VALUE_FLOAT32) {
            float v = 0;
            if (!cursor_read(&c, &v, sizeof v)) ds4_die(c.error);
            out[i] = v;
        } else {
            fprintf(stderr, "ds4: metadata array %s has an unsupported element type %u\n", key, arr.type);
            exit(1);
        }
    }
    return (uint32_t)arr.len;
}

static void config_validate_hy4_model(const ds4_model *m) {
    g_ds4_shape = DS4_SHAPE_HY4_FLASH;
    memset(&g_hy4, 0, sizeof g_hy4);
    memset(g_ds4_compress_ratios, 0, sizeof(g_ds4_compress_ratios));
    const char *P = "hy_v4_flash.";
    char key[160];
#define HY4_KEY(k) (snprintf(key, sizeof key, "%s%s", P, (k)), key)
    const uint32_t blocks = required_u32(m, HY4_KEY("block_count"));
    uint32_t nextn = 0;
    (void)model_get_u32(m, HY4_KEY("nextn_predict_layers"), &nextn);
    if (blocks == 0 || blocks > DS4_MAX_LAYER || nextn > 1 || nextn >= blocks) ds4_die("hy_v4_flash: unsupported block_count / nextn_predict_layers");
    g_ds4_shape.n_layer = blocks;
    g_ds4_shape.n_nextn_predict = nextn;
    g_hy4.n_trunk = blocks - nextn;
    g_ds4_shape.n_embd = required_u32(m, HY4_KEY("embedding_length"));
    g_ds4_shape.n_vocab = required_u32(m, HY4_KEY("vocab_size"));
    g_ds4_shape.n_ff_dense = required_u32(m, HY4_KEY("feed_forward_length"));
    g_ds4_shape.n_head_kv = required_u32(m, HY4_KEY("attention.head_count_kv"));
    g_ds4_shape.n_head_dim = required_u32(m, HY4_KEY("attention.key_length"));
    g_ds4_shape.n_value_dim = required_u32(m, HY4_KEY("attention.value_length"));
    g_ds4_shape.n_lora_q = required_u32(m, HY4_KEY("attention.q_lora_rank"));
    g_ds4_shape.n_kv_lora = required_u32(m, HY4_KEY("attention.kv_lora_rank"));
    g_ds4_shape.n_key_mla = required_u32(m, HY4_KEY("attention.key_length_mla"));
    g_ds4_shape.n_value_mla = required_u32(m, HY4_KEY("attention.value_length_mla"));
    g_ds4_shape.n_rot = required_u32(m, HY4_KEY("rope.dimension_count"));
    g_ds4_shape.rope_freq_base = required_f32(m, HY4_KEY("rope.freq_base"));
    g_hy4.rope_freq_base_window = required_f32(m, HY4_KEY("rope.freq_base_swa"));
    g_ds4_shape.rms_eps = required_f32(m, HY4_KEY("attention.layer_norm_rms_epsilon"));
    g_ds4_shape.n_swa = required_u32(m, HY4_KEY("attention.sliding_window"));
    g_ds4_shape.n_expert = required_u32(m, HY4_KEY("expert_count"));
    g_ds4_shape.n_expert_used = required_u32(m, HY4_KEY("expert_used_count"));
    g_ds4_shape.n_expert_shared = required_u32(m, HY4_KEY("expert_shared_count"));
    g_ds4_shape.n_ff_exp = required_u32(m, HY4_KEY("expert_feed_forward_length"));
    g_hy4.n_latent = required_u32(m, HY4_KEY("expert_latent_length"));
    g_ds4_shape.expert_weight_scale = required_f32(m, HY4_KEY("expert_weights_scale"));
    /* HY4_ROUTED_GAIN=g (llms 12-10 16:3x, work/20261210_jit/hy4_dsgain_job.py; off unless set): every Hy4 router path scales the normalized expert weights by
     * DS4_EXPERT_WEIGHT_SCALE, so g here multiplies the routed MoE output of every layer (the draft block's too), and the expert cut's threshold tau x scale moves
     * with it (the cut is unchanged). WHY: box_moeprofile.py (one token, layers 1-41, against the BF16 originals with hy4.c's clamp and scale) -- the served LT12
     * routed output keeps 0.79 of the BF16 output's component at 0.83 of its norm (three least-squares-shrunk matrices in a row); its error to BF16 is least at
     * g ~1.13 (the median over layers), where the vendor's IQ2_XXS keeps 0.95. */
    { const char *g_ = getenv("HY4_ROUTED_GAIN"); const float gf = g_ && *g_ ? strtof(g_, NULL) : 0.0f;
      if (gf > 0.0f && gf != 1.0f) {
          g_ds4_shape.expert_weight_scale *= gf;
          fprintf(stderr, "hy4 routed gain %.4f: expert weight scale %.4f\n", (double)gf, (double)g_ds4_shape.expert_weight_scale);
      } }
    g_hy4.expert_weights_norm = required_bool(m, HY4_KEY("expert_weights_norm"));
    g_hy4.expert_gating_func = required_u32(m, HY4_KEY("expert_gating_func"));
    g_ds4_shape.n_leading_dense = required_u32(m, HY4_KEY("leading_dense_block_count"));
    g_ds4_shape.n_hc = required_u32(m, HY4_KEY("hyper_connection.count"));
    g_ds4_shape.hc_eps = required_f32(m, HY4_KEY("hyper_connection.epsilon"));
    g_hy4.hc_magnitude = required_f32(m, HY4_KEY("hyper_connection.magnitude"));
    g_ds4_shape.n_indexer_head = required_u32(m, HY4_KEY("attention.indexer.head_count"));
    g_ds4_shape.n_indexer_head_dim = required_u32(m, HY4_KEY("attention.indexer.key_length"));
    g_ds4_shape.n_indexer_top_k = required_u32(m, HY4_KEY("attention.indexer.top_k"));
    g_hy4.kpool = required_u32(m, HY4_KEY("attention.indexer.kpool"));
    g_hy4.kpool_select_tail = required_bool(m, HY4_KEY("attention.indexer.kpool_select_tail"));
    { const char *lt = getenv("HY4_EXPERTS_LT12"); g_hy4.expert_lt12 = lt && atoi(lt) != 0; }
    { const char *fd = getenv("HY4_FD"); g_hy4.fd = !fd || atoi(fd) != 0; }
    for (int which = 0; which < 2; which++) {
        const char *e = getenv(which ? "HY4_PF_NEXP_L" : "HY4_DEC_NEXP_L");
        uint8_t *dst = which ? g_hy4.nexp_pf : g_hy4.nexp_dec;
        while (e && *e) {
            char *q;
            long a = strtol(e, &q, 10);
            if (q == e) break;
            long b = a;
            e = q;
            if (*e == '-') { b = strtol(e + 1, &q, 10); e = q; }
            if (*e != ':') break;
            long k = strtol(e + 1, &q, 10);
            e = q;
            for (long i = a; i <= b && i >= 0 && i < DS4_MAX_LAYER; i++) dst[i] = (uint8_t)(k > 0 && k < 255 ? k : 0);
            if (*e == ',') e++;
        }
    }
    if (g_ds4_shape.n_expert > 512 || g_ds4_shape.n_expert_used > g_ds4_shape.n_expert || g_ds4_shape.n_hc > DS4_MAX_HC ||
        g_ds4_shape.n_indexer_top_k > DS4_MAX_INDEXER_TOP_K || g_ds4_shape.n_indexer_head > DS4_MAX_INDEXER_HEAD ||
        g_ds4_shape.n_head_dim != g_ds4_shape.n_kv_lora + g_ds4_shape.n_rot || g_hy4.expert_gating_func != 2 || g_hy4.kpool == 0)
        ds4_die("hy_v4_flash: shape outside this build's limits");

    double v[DS4_MAX_LAYER > 64 ? DS4_MAX_LAYER : 64];
    uint32_t n = hy4_read_array(m, HY4_KEY("attention.head_count"), v, DS4_MAX_LAYER);
    if (n < blocks) ds4_die("hy_v4_flash.attention.head_count is shorter than block_count");
    uint32_t max_heads = 0;
    for (uint32_t il = 0; il < blocks; il++) {
        if (v[il] < 1 || v[il] > 255) ds4_die("hy_v4_flash: a layer's head count is out of range");
        g_hy4.head_count[il] = (uint8_t)v[il];
        if (g_hy4.head_count[il] > max_heads) max_heads = g_hy4.head_count[il];
    }
    g_ds4_shape.n_head = max_heads;
    n = hy4_read_array(m, HY4_KEY("attention.sliding_window_pattern"), v, DS4_MAX_LAYER);
    if (n < blocks) ds4_die("hy_v4_flash.attention.sliding_window_pattern is shorter than block_count");
    for (uint32_t il = 0; il < blocks; il++) g_hy4.window[il] = v[il] != 0.0;
    n = hy4_read_array(m, HY4_KEY("attention.indexer.types"), v, DS4_MAX_LAYER);
    if (n < g_hy4.n_trunk) ds4_die("hy_v4_flash.attention.indexer.types is shorter than the trunk");
    for (uint32_t il = 0; il < n && il < blocks; il++) g_hy4.indexed[il] = v[il] != 0.0;
    n = hy4_read_array(m, HY4_KEY("swiglu_clamp_exp"), v, DS4_MAX_LAYER);
    if (n < blocks) ds4_die("hy_v4_flash.swiglu_clamp_exp is shorter than block_count");
    for (uint32_t il = 0; il < blocks; il++) g_hy4.swiglu_clamp[il] = (float)v[il];

    /* the hashed n-gram tables: ds4's Qwen4 scheme (qwen4_ple_step) on several layers */
    g_ds4_shape.n_ple_ngram = required_u32(m, HY4_KEY("ple.ngram_size"));
    g_ds4_shape.n_ple_heads_per_ngram = required_u32(m, HY4_KEY("ple.heads_per_ngram"));
    g_ds4_shape.n_ple_head_dim = required_u32(m, HY4_KEY("embedding_length_per_layer_input"));
    if (g_ds4_shape.n_ple_ngram < 2 || g_ds4_shape.n_ple_ngram > DS4_MAX_PLE_NGRAM) ds4_die("hy_v4_flash: unsupported ple.ngram_size");
    const uint32_t heads_per_layer = DS4_N_PLE_HEADS;
    n = hy4_read_array(m, HY4_KEY("ple.layers"), v, 8);
    if (n == 0 || n * heads_per_layer > DS4_MAX_PLE_HEADS) ds4_die("hy_v4_flash: unsupported ple.layers");
    g_hy4.n_ple_layers = n;
    for (uint32_t i = 0; i < n; i++) {
        if (v[i] < 0 || v[i] > 1e6) ds4_die("hy_v4_flash: a ple layer index is out of range");
        g_hy4.ple_layer[i] = (uint32_t)v[i];
    }
    {
        uint64_t u[DS4_MAX_PLE_HEADS];
        uint32_t k = 0;
        config_read_qwen4_u64_array(m, HY4_KEY("ple.layer_multipliers"), u, DS4_MAX_PLE_HEADS, &k);
        if (k != g_hy4.n_ple_layers * g_ds4_shape.n_ple_ngram) ds4_die("hy_v4_flash.ple.layer_multipliers has the wrong length");
        for (uint32_t i = 0; i < k; i++) g_hy4.ple_multiplier[i / g_ds4_shape.n_ple_ngram][i % g_ds4_shape.n_ple_ngram] = u[i];
        config_read_qwen4_u64_array(m, HY4_KEY("ple.head_offsets"), u, DS4_MAX_PLE_HEADS, &k);
        if (k != g_hy4.n_ple_layers * heads_per_layer) ds4_die("hy_v4_flash.ple.head_offsets has the wrong length");
        for (uint32_t i = 0; i < k; i++) {
            if (u[i] > UINT32_MAX) ds4_die("hy_v4_flash: an n-gram head offset does not fit 32 bits");
            g_hy4.ple_head_offset[i] = (uint32_t)u[i];
        }
        config_read_qwen4_u64_array(m, HY4_KEY("ple.head_vocab_sizes"), u, DS4_MAX_PLE_HEADS, &k);
        if (k != g_hy4.n_ple_layers * heads_per_layer) ds4_die("hy_v4_flash.ple.head_vocab_sizes has the wrong length");
        for (uint32_t i = 0; i < k; i++) {
            if (u[i] == 0 || u[i] > UINT32_MAX) ds4_die("hy_v4_flash: an n-gram head table size is out of range");
            g_hy4.ple_head_vocab[i] = (uint32_t)u[i];
            const uint64_t end = (uint64_t)g_hy4.ple_head_offset[i] + u[i];
            if (end > g_hy4.ple_rows) g_hy4.ple_rows = end;
        }
    }
    g_hy4.engram_pad_token = required_u32(m, HY4_KEY("engram.pad_token_id"));
#undef HY4_KEY
}

/* One layer's tensors.  The MTP block (the last block when nextn is 1) is bound like a
 * trunk layer plus its nextn.* projections; the engram tensors exist on the n-gram layers,
 * the indexer tensors on the indexer layers, the dense FFN on the leading dense layers. */
static bool hy4_layer_is_ple(uint32_t il) {
    for (uint32_t i = 0; i < g_hy4.n_ple_layers; i++) if (g_hy4.ple_layer[i] == il) return true;
    return false;
}

static ds4_tensor *hy4_req(const ds4_model *m, const char *fmt, uint32_t il) {
    g_hy4.n_bound++;
    return required_tensorf(m, fmt, il);
}

static void weights_bind_layer_hy4(ds4_layer_weights *l, const ds4_model *m, uint32_t il) {
    const bool trunk = il < g_hy4.n_trunk;
    /* the MTP block carries no hyper-connection tensors: it reads one stream */
    if (trunk) {
        l->hc_attn_fn      = hy4_req(m, "blk.%u.hc_attn_fn.weight", il);
        l->hc_attn_scale   = hy4_req(m, "blk.%u.hc_attn_scale.weight", il);
        l->hc_attn_base    = hy4_req(m, "blk.%u.hc_attn_base.weight", il);
    }
    l->attn_norm           = hy4_req(m, "blk.%u.attn_norm.weight", il);
    l->attn_q_a            = hy4_req(m, "blk.%u.attn_q_a.weight", il);
    l->attn_q_a_norm       = hy4_req(m, "blk.%u.attn_q_a_norm.weight", il);
    l->attn_q_b            = hy4_req(m, "blk.%u.attn_q_b.weight", il);
    l->attn_kv_a_mqa       = hy4_req(m, "blk.%u.attn_kv_a_mqa.weight", il);
    l->attn_kv_a_norm      = hy4_req(m, "blk.%u.attn_kv_a_norm.weight", il);
    l->attn_k_b            = hy4_req(m, "blk.%u.attn_k_b.weight", il);
    l->attn_v_b            = hy4_req(m, "blk.%u.attn_v_b.weight", il);
    l->attn_sinks          = hy4_req(m, "blk.%u.attn_sinks.weight", il);
    l->hy4_attn_gate       = hy4_req(m, "blk.%u.attn_gate.weight", il);
    l->attn_output         = hy4_req(m, "blk.%u.attn_output.weight", il);
    l->hy4_post_attn_norm  = hy4_req(m, "blk.%u.post_attention_norm.weight", il);
    /* indexer layers by attention.indexer.types; the MTP block has one too */
    if (!trunk || g_hy4.indexed[il]) {
        l->indexer_attn_q_b        = hy4_req(m, "blk.%u.indexer.attn_q_b.weight", il);
        l->indexer_attn_k          = hy4_req(m, "blk.%u.indexer.attn_k.weight", il);
        l->indexer_k_norm          = hy4_req(m, "blk.%u.indexer.k_norm.weight", il);
        l->indexer_proj            = hy4_req(m, "blk.%u.indexer.proj.weight", il);
        l->indexer_compressor_ape  = hy4_req(m, "blk.%u.indexer_compressor_ape.weight", il);
        l->indexer_compressor_gate = hy4_req(m, "blk.%u.indexer_compressor_gate.weight", il);
        l->indexer_compressor_norm = hy4_req(m, "blk.%u.indexer_compressor_norm.weight", il);
        l->hy4_indexer_compressor_value = hy4_req(m, "blk.%u.indexer_compressor_value.weight", il);
    }
    if (hy4_layer_is_ple(il)) {
        l->engram_kv             = hy4_req(m, "blk.%u.engram_kv.weight", il);
        l->hy4_engram_kv_b       = hy4_req(m, "blk.%u.engram_kv_b.weight", il);
        l->hy4_engram_gate       = hy4_req(m, "blk.%u.engram_gate.weight", il);
        l->hy4_engram_hc_scale   = hy4_req(m, "blk.%u.engram_hc_scale.weight", il);
        l->hy4_engram_lookup_norm = hy4_req(m, "blk.%u.engram_lookup_norm.weight", il);
        l->hy4_engram_pre_gamma  = hy4_req(m, "blk.%u.engram_pre_gamma.weight", il);
    }
    if (trunk) {
        l->hc_ffn_fn       = hy4_req(m, "blk.%u.hc_ffn_fn.weight", il);
        l->hc_ffn_scale    = hy4_req(m, "blk.%u.hc_ffn_scale.weight", il);
        l->hc_ffn_base     = hy4_req(m, "blk.%u.hc_ffn_base.weight", il);
    }
    l->ffn_norm            = hy4_req(m, "blk.%u.ffn_norm.weight", il);
    l->hy4_post_ffw_norm   = hy4_req(m, "blk.%u.post_ffw_norm.weight", il);
    if (il < g_ds4_shape.n_leading_dense) {
        l->ffn_gate        = hy4_req(m, "blk.%u.ffn_gate.weight", il);
        l->ffn_up          = hy4_req(m, "blk.%u.ffn_up.weight", il);
        l->ffn_down        = hy4_req(m, "blk.%u.ffn_down.weight", il);
    } else {
        l->ffn_gate_inp    = hy4_req(m, "blk.%u.ffn_gate_inp.weight", il);
        l->ffn_exp_probs_b = hy4_req(m, "blk.%u.exp_probs_b.bias", il);
        l->hy4_ffn_routed_down = hy4_req(m, "blk.%u.ffn_routed_down.weight", il);
        l->hy4_ffn_routed_up   = hy4_req(m, "blk.%u.ffn_routed_up.weight", il);
        l->ffn_gate_exps   = hy4_req(m, "blk.%u.ffn_gate_exps.weight", il);
        l->ffn_up_exps     = hy4_req(m, "blk.%u.ffn_up_exps.weight", il);
        l->ffn_down_exps   = hy4_req(m, "blk.%u.ffn_down_exps.weight", il);
        l->ffn_gate_shexp  = hy4_req(m, "blk.%u.ffn_gate_shexp.weight", il);
        l->ffn_up_shexp    = hy4_req(m, "blk.%u.ffn_up_shexp.weight", il);
        l->ffn_down_shexp  = hy4_req(m, "blk.%u.ffn_down_shexp.weight", il);
    }
    if (!trunk) {
        l->nextn_eh_proj          = hy4_req(m, "blk.%u.nextn.eh_proj.weight", il);
        l->nextn_enorm            = hy4_req(m, "blk.%u.nextn.enorm.weight", il);
        l->nextn_hnorm            = hy4_req(m, "blk.%u.nextn.hnorm.weight", il);
        l->nextn_shared_head_norm = hy4_req(m, "blk.%u.nextn.shared_head_norm.weight", il);
    }
}

/* Shapes of every bound tensor, per layer, from the shape read above (the miniature's too). */
static void weights_validate_hy4_layout(const ds4_weights *w, uint32_t start, uint32_t end) {
    const uint64_t E = DS4_N_EMBD, HC = DS4_N_HC;
    for (uint32_t il = start; il <= end; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        const uint64_t H = g_hy4.head_count[il];
        if (il < g_hy4.n_trunk) tensor_expect_layout(l->hc_attn_fn, DS4_TENSOR_F32, 2, E * HC, 2u * HC, 0);
        tensor_expect_layout(l->attn_q_a_norm, DS4_TENSOR_F32, 1, DS4_N_LORA_Q, 0, 0);
        tensor_expect_layout(l->attn_kv_a_norm, DS4_TENSOR_F32, 1, DS4_N_KV_LORA, 0, 0);
        tensor_expect_layout(l->attn_sinks, DS4_TENSOR_F32, 1, H, 0, 0);
        tensor_expect_layout(l->hy4_post_attn_norm, DS4_TENSOR_F32, 1, E, 0, 0);
        tensor_expect_layout(l->hy4_post_ffw_norm, DS4_TENSOR_F32, 1, E, 0, 0);
        if (l->attn_k_b->dim[2] != H || l->attn_v_b->dim[2] != H)
            ds4_die("hy_v4_flash: a layer's k_b / v_b head count differs from attention.head_count");
        if (l->ffn_gate_exps) {
            if (l->ffn_gate_exps->dim[2] != DS4_N_EXPERT || l->ffn_gate_exps->dim[0] != g_hy4.n_latent)
                ds4_die("hy_v4_flash: routed expert tensors do not match expert_count / expert_latent_length");
            tensor_expect_layout(l->ffn_gate_inp, DS4_TENSOR_F32, 2, E, DS4_N_EXPERT, 0);
            tensor_expect_layout(l->ffn_exp_probs_b, DS4_TENSOR_F32, 1, DS4_N_EXPERT, 0, 0);
        }
    }
    (void)w;
}

/* --inspect: the shape read from the file and what was bound, so a load can be checked
 * against the file's tensor count with nothing executed. */
static void hy4_print_summary(const ds4_model *m, const ds4_weights *w) {
    uint32_t window = 0, indexed = 0, globals = 0;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) { window += g_hy4.window[il]; indexed += g_hy4.indexed[il]; }
    const ds4_tensor *gl[] = { w->token_embd, w->output, w->output_norm, w->output_hc_base, w->output_hc_fn, w->output_hc_scale, m->ngram_tensor };
    for (size_t i = 0; i < sizeof gl / sizeof gl[0]; i++) globals += gl[i] != NULL;
    printf("hy4: %u trunk layers + %u MTP, width %u, vocab %u, heads %u..%u (window layers %u, indexer layers %u, window %u, top-k %u, kpool %u)\n",
           g_hy4.n_trunk, DS4_N_NEXTN_PREDICT, DS4_N_EMBD, DS4_N_VOCAB, g_hy4.head_count[0], DS4_N_HEAD, window, indexed, DS4_N_SWA, DS4_N_INDEXER_TOP_K, g_hy4.kpool);
    printf("hy4: experts %u of %u in a %u latent (ff %u, shared %u, scale %.3f), dense FFN %u on %u leading layers, HC %u streams (magnitude %.1f)\n",
           DS4_N_EXPERT_USED, DS4_N_EXPERT, g_hy4.n_latent, DS4_N_FF_EXP, DS4_N_EXPERT_SHARED, DS4_EXPERT_WEIGHT_SCALE, g_ds4_shape.n_ff_dense, g_ds4_shape.n_leading_dense, DS4_N_HC, g_hy4.hc_magnitude);
    printf("hy4: n-gram tables on %u layers, %u heads each, rows %" PRIu64 " of %u bytes, table %s\n",
           g_hy4.n_ple_layers, DS4_N_PLE_HEADS, g_hy4.ple_rows, g_ds4_shape.n_ple_head_dim, m->ngram_tensor ? "mapped" : "MISSING");
    printf("hy4: bound %u layer tensors + %u of 7 global tensors = %u of the file's %" PRIu64 "\n",
           g_hy4.n_bound, globals, g_hy4.n_bound + globals, m->n_tensors);
}

#if defined(__APPLE__) && !defined(DS4_NO_GPU)
/* HY4_ROWS_EXACT=1 (llms 12-08): the small-batch Q8_0 / F32 products on one arithmetic at every row count (ds4_gpu_hy4_set_rows_exact), so the
 * one-row pass and the speculative verify are one numerical model (hy4_dsn1_job). Read once, set on the GPU side before the first product. */
static bool hy4_rows_exact(void) {
    static int v = -1;
    /* default ON since hy4_dsexact_job (12-08 01:3x): chunks of 1, 2, 3 bitwise chunks of 4 on 256 of 256 rows; cap 3 = cap 0 on three prompts; x1.025 a
     * one-row pass. Off: HY4_ROWS_EXACT=0 */
    if (v < 0) { const char *e = getenv("HY4_ROWS_EXACT"); v = e ? atoi(e) != 0 : 1; ds4_gpu_hy4_set_rows_exact(v != 0); }
    return v != 0;
}
/* y = W x for a dense weight of any type the file uses (BF16 through GLM 5.3's kernels). */
/* HY4_Q8U8_LIST=FILE (llms 12-08): the Q8_0 matrices of the loaded file that are in Neon's U8 lane layout (models/hy4parity_u8/q8u8_tensors.txt, written by
 * tmp/20261207_atom/make_parity_u8.py), one tensor name a line; their products run on kernel_hy4_q8u8_mm_* at every row count. A listed name the model lacks, or a
 * listed tensor that is not 2-D Q8_0, stops the run (a U8 tensor read as plain Q8_0 would be garbage). Kept as a sorted list of absolute offsets. */
static uint64_t *hy4_u8_offs;
static uint32_t hy4_u8_n;
static int hy4_u8_state = -1;
static int hy4_u8_cmp(const void *a, const void *b) { const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return x < y ? -1 : x > y; }
static bool hy4_is_u8(const ds4_model *m, uint64_t woff) {
    if (hy4_u8_state < 0) {
        hy4_u8_state = 0;
        const char *path = getenv("HY4_Q8U8_LIST");
        if (path && *path) {
            FILE *f = fopen(path, "r");
            if (!f) { fprintf(stderr, "hy4 u8: cannot open %s\n", path); exit(2); }
            char line[256];
            uint32_t cap = 0;
            while (fgets(line, sizeof line, f)) {
                size_t L = strlen(line);
                while (L && (line[L - 1] == '\n' || line[L - 1] == '\r' || line[L - 1] == ' ')) line[--L] = 0;
                if (!L) continue;
                const ds4_tensor *t = model_find_tensor(m, line);
                if (!t || t->type != DS4_TENSOR_Q8_0) { fprintf(stderr, "hy4 u8: %s is not a Q8_0 tensor of this model\n", line); exit(2); }
                if (hy4_u8_n == cap) { cap = cap ? 2 * cap : 512; hy4_u8_offs = realloc(hy4_u8_offs, (size_t)cap * 8); }
                hy4_u8_offs[hy4_u8_n++] = t->abs_offset;
            }
            fclose(f);
            qsort(hy4_u8_offs, hy4_u8_n, 8, hy4_u8_cmp);
            hy4_u8_state = 1;
            fprintf(stderr, "hy4 u8: %u matrices in the Q8U8 layout (%s)\n", hy4_u8_n, path);
        }
    }
    if (hy4_u8_state != 1) return false;
    return bsearch(&woff, hy4_u8_offs, hy4_u8_n, 8, hy4_u8_cmp) != NULL;
}

/* HY4_Q6U6_LIST=FILE (llms 12-08, apply_q6u6.py; off unless set): the Q8_0-typed tensors of the loaded file whose slots hold the serving default's Q6U6
 * bytes IN PLACE (models/hy4parity_q6, work/20261207_ds4hy4/make_parity_q6.py), one name a line; their products run on the Q6U6 kernels from the model's own
 * views -- no buffer beside the model (the packs mapped beside it pushed ds4 to the GPU's wired limit: hy4_dsq6rs_job). Checked before the U8 list. */
static uint64_t *hy4_q6_offs;
static uint32_t hy4_q6_n;
static int hy4_q6_state = -1;
static uint64_t g_hy4q6i_calls = 0;
static void hy4q6i_report(void) { fprintf(stderr, "hy4 q6u6 in place: %u tensors, %llu products\n", hy4_q6_n, (unsigned long long)g_hy4q6i_calls); }
static bool hy4_is_q6(const ds4_model *m, uint64_t woff) {
    if (hy4_q6_state < 0) {
        hy4_q6_state = 0;
        const char *path = getenv("HY4_Q6U6_LIST");
        if (path && *path) {
            FILE *f = fopen(path, "r");
            if (!f) { fprintf(stderr, "hy4 q6u6: cannot open %s\n", path); exit(2); }
            char line[256];
            uint32_t cap = 0;
            while (fgets(line, sizeof line, f)) {
                size_t L = strlen(line);
                while (L && (line[L - 1] == '\n' || line[L - 1] == '\r' || line[L - 1] == ' ')) line[--L] = 0;
                if (!L) continue;
                const ds4_tensor *t = model_find_tensor(m, line);
                if (!t || t->type != DS4_TENSOR_Q8_0) { fprintf(stderr, "hy4 q6u6: %s is not a Q8_0 slot of this model\n", line); exit(2); }
                if (hy4_q6_n == cap) { cap = cap ? 2 * cap : 512; hy4_q6_offs = realloc(hy4_q6_offs, (size_t)cap * 8); }
                hy4_q6_offs[hy4_q6_n++] = t->abs_offset;
            }
            fclose(f);
            qsort(hy4_q6_offs, hy4_q6_n, 8, hy4_u8_cmp);
            hy4_q6_state = 1;
            atexit(hy4q6i_report);
            fprintf(stderr, "hy4 q6u6: %u matrices in place (%s)\n", hy4_q6_n, path);
        }
    }
    if (hy4_q6_state != 1) return false;
    return bsearch(&woff, hy4_q6_offs, hy4_q6_n, 8, hy4_u8_cmp) != NULL;
}

/* HY4_Q4U4_LIST=FILE (llms 12-11; off unless set): the Q8_0-typed tensors of the loaded file whose slots hold the 4-bit form in place
 * (work/20261211_q4u4/make_q4kx4.py), one name a line; their products run on kernel_hy4_q4u4_mm_* at every row count. Checked before the Q6 and U8 lists. */
static uint64_t *hy4_q4_offs;
static uint32_t hy4_q4_n;
static int hy4_q4_state = -1;
static bool hy4_is_q4(const ds4_model *m, uint64_t woff) {
    if (hy4_q4_state < 0) {
        hy4_q4_state = 0;
        const char *path = getenv("HY4_Q4U4_LIST");
        if (path && *path) {
            FILE *f = fopen(path, "r");
            if (!f) { fprintf(stderr, "hy4 q4u4: cannot open %s\n", path); exit(2); }
            char line[256];
            uint32_t cap = 0;
            while (fgets(line, sizeof line, f)) {
                size_t L = strlen(line);
                while (L && (line[L - 1] == '\n' || line[L - 1] == '\r' || line[L - 1] == ' ')) line[--L] = 0;
                if (!L) continue;
                const ds4_tensor *t = model_find_tensor(m, line);
                if (!t || (t->type != DS4_TENSOR_Q8_0 && t->type != DS4_TENSOR_Q4_0)) { fprintf(stderr, "hy4 q4u4: %s is not a Q8_0 or Q4_0 slot of this model\n", line); exit(2); }
                if (hy4_q4_n == cap) { cap = cap ? 2 * cap : 512; hy4_q4_offs = realloc(hy4_q4_offs, (size_t)cap * 8); }
                hy4_q4_offs[hy4_q4_n++] = t->abs_offset;
            }
            fclose(f);
            qsort(hy4_q4_offs, hy4_q4_n, 8, hy4_u8_cmp);
            hy4_q4_state = 1;
            fprintf(stderr, "hy4 q4u4: %u matrices at 4 bits in place (%s)\n", hy4_q4_n, path);
        }
    }
    if (hy4_q4_state != 1) return false;
    return bsearch(&woff, hy4_q4_offs, hy4_q4_n, 8, hy4_u8_cmp) != NULL;
}

static bool hy4_mm(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w, uint64_t woff,
                   uint32_t in_dim, uint32_t out_dim, const ds4_gpu_tensor *x) {
    /* 12-11: a COMPACT file types these tensors Q4_0 (the same byte count as the 4-bit form, M K 9 / 16), so the freed bytes leave the file and the GPU's wired views */
    if ((w->type == DS4_TENSOR_Q8_0 || w->type == DS4_TENSOR_Q4_0) && hy4_is_q4(m, woff)) return ds4_gpu_hy4_q4u4_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, 1) != 0;
    if (w->type == DS4_TENSOR_Q8_0 && hy4_is_q6(m, woff)) { g_hy4q6i_calls++; return ds4_gpu_hy4_q6u6_model_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, 1) != 0; }
    if (w->type == DS4_TENSOR_Q8_0 && hy4_is_u8(m, woff)) return ds4_gpu_hy4_q8u8_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, 1) != 0;
    switch (w->type) {
    case DS4_TENSOR_BF16: return ds4_gpu_glm53_matmul_bf16(out, m->map, m->size, woff, in_dim, out_dim, x, 1) != 0;
    case DS4_TENSOR_F32: {
        (void)hy4_rows_exact();
        static int f32sk1 = -1;
        if (f32sk1 < 0) { const char *v = getenv("HY4_F32_SPLITK"); f32sk1 = v ? atoi(v) != 0 : 1; }
        if (f32sk1 && out_dim <= 32u && in_dim >= 1024u) return ds4_gpu_hy4_f32_splitk_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, 1) != 0;
        return ds4_gpu_matmul_f32_tensor(out, m->map, m->size, woff, in_dim, out_dim, x, 1) != 0;
    }
    case DS4_TENSOR_F16:  return ds4_gpu_matmul_f16_tensor(out, m->map, m->size, woff, in_dim, out_dim, x, 1) != 0;
    case DS4_TENSOR_Q8_0: {
        static int q8mma1 = -1;
        if (q8mma1 < 0) { const char *v = getenv("HY4_Q8_MMA"); q8mma1 = v && atoi(v) != 0; }
        if (q8mma1 && (in_dim % 32u) == 0) return ds4_gpu_hy4_q8_mma_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, 1) != 0;
        /* HY4_Q8_OWN: 0 ds4's matmul everywhere; 1 Hy4's everywhere; 2 (default) by shape -- Hy4's where it measured faster
         * (hy4_dsbench_job attempt 2: inputs of at most 2,048, q_b 0.29 -> 0.11 ms; the 120,832-row head 1.48 -> 1.24 ms),
         * ds4's on the wide-input / wide-output products (gate, attn_output, q_a, routed down) where it reads at ~350 GB/s */
        static int own = -1;
        if (own < 0) { const char *v = getenv("HY4_Q8_OWN"); own = v ? atoi(v) : 2; }
        if (!hy4_rows_exact() && (own == 1 || (own == 2 && (in_dim <= 2048u || out_dim >= 65536u))))
            return ds4_gpu_hy4_q8_mv_tensor(out, m->map, m->size, woff, in_dim, out_dim, x) != 0;
        return ds4_gpu_matmul_q8_0_tensor(out, m->map, m->size, woff, in_dim, out_dim, x, 1) != 0;
    }
    default:              return ds4_gpu_matmul_quant_tensor(out, m->map, m->size, woff, w->type, in_dim, out_dim, x, 1) != 0;
    }
}


#define HY4_STEP(expr, label) do { if (ok && !(expr)) { ok = false; fprintf(stderr, "hy4 test: step failed: %s\n", label); } } while (0)

static uint32_t hy4_nexp(uint32_t il, uint32_t n) {
    const uint32_t full = DS4_N_EXPERT_USED;
    const uint8_t k = il < DS4_MAX_LAYER ? (n < 16 ? g_hy4.nexp_dec[il] : g_hy4.nexp_pf[il]) : 0;
    return k > 0 && k < full ? k : full;
}

static ds4_gpu_tensor *hy4_lt12_xe, *hy4_lt12_xo, *hy4_lt12_mid, *hy4_lt12_outs;
static bool hy4_routed_k(ds4_model *m, const ds4_layer_weights *l, uint32_t il, ds4_gpu_tensor *acc, ds4_gpu_tensor *part,
                         ds4_gpu_tensor *rin, ds4_gpu_tensor *sel, ds4_gpu_tensor *wts,
                         ds4_gpu_tensor *sg, ds4_gpu_tensor *su, ds4_gpu_tensor *smid, ds4_gpu_tensor *sexp, uint32_t NU) {
    const uint32_t NE = DS4_N_EXPERT, LAT = g_hy4.n_latent, FFX = DS4_N_FF_EXP;
    bool ok = true;
    /* LT12 only where the tensor carries the LT12 bit-planes (tagged IQ2_XXS, GGUF type 16); the MTP block's experts are Q8_0 */
    if (g_hy4.expert_lt12 && l->ffn_gate_exps->type == 16) {
        const uint32_t W = LAT > FFX ? LAT : FFX;
        if (!hy4_lt12_xe) {
            /* sized for every expert of the model's top-k: a layer cut to fewer must not set the size for the rest */
            const uint64_t NF = DS4_N_EXPERT_USED;
            hy4_lt12_xe = ds4_gpu_tensor_alloc(NF * W * 4);
            hy4_lt12_xo = ds4_gpu_tensor_alloc(NF * W * 4);
            hy4_lt12_mid = ds4_gpu_tensor_alloc(NF * FFX * 4);
            hy4_lt12_outs = ds4_gpu_tensor_alloc(NF * LAT * 4);
        }
        HY4_STEP(hy4_lt12_xe && hy4_lt12_xo && hy4_lt12_mid && hy4_lt12_outs, "LT12 scratch");
        HY4_STEP(ds4_gpu_hy4_lt12_moe_tensor(acc, rin, sel, wts, hy4_lt12_xe, hy4_lt12_xo, hy4_lt12_mid, hy4_lt12_outs, m->map, m->size,
                                             l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset, l->ffn_down_exps->abs_offset,
                                             NE, NU, LAT, FFX, g_hy4.swiglu_clamp[il]), "LT12 experts");
        return ok;
    }
    uint64_t gate_row = 0, down_row = 0;
    ok = tensor_nbytes(l->ffn_gate_exps->type, LAT, &gate_row) && tensor_nbytes(l->ffn_down_exps->type, FFX, &down_row);
    for (uint32_t k0 = 0; ok && k0 < NU; k0 += 8) {
        const uint32_t nk = NU - k0 < 8 ? NU - k0 : 8;
        ds4_gpu_tensor *selv = ds4_gpu_tensor_view(sel, (uint64_t)k0 * 4, (uint64_t)nk * 4);
        ds4_gpu_tensor *wtsv = ds4_gpu_tensor_view(wts, (uint64_t)k0 * 4, (uint64_t)nk * 4);
        HY4_STEP(selv && wtsv, "routed views");
        HY4_STEP(ds4_gpu_routed_moe_one_tensor(k0 == 0 ? acc : part, sg, su, smid, sexp, m->map, m->size,
                                               l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset, l->ffn_down_exps->abs_offset,
                                               l->ffn_gate_exps->type, l->ffn_down_exps->type,
                                               gate_row * FFX, gate_row, down_row * LAT, down_row,
                                               LAT, FFX, LAT, selv, wtsv, NE, nk, g_hy4.swiglu_clamp[il], rin, NULL, il, true),
                 "routed experts");
        if (k0 > 0) HY4_STEP(ds4_gpu_add_tensor(acc, acc, part, LAT), "routed sum");
    }
    return ok;
}


static float hy4_e4m3[256];

static void hy4_e4m3_init(void) {
    for (int v = 0; v < 256; v++) {
        const int ex = (v >> 3) & 15, mt = v & 7;
        const float val = ex ? ldexpf((float)(8 + mt), ex - 10) : ldexpf((float)mt, -9);
        hy4_e4m3[v] = v & 128 ? -val : val;
    }
}

static uint64_t hy4_meta_u64_at(const ds4_model *m, const char *key, uint64_t i) {
    ds4_array_ref arr;
    if (!model_get_array(m, key, &arr) || i >= arr.len) ds4_die("hy_v4_flash: an array metadata key is missing or short");
    const uint64_t esz = (arr.type == GGUF_VALUE_UINT64 || arr.type == GGUF_VALUE_INT64) ? 8u : 4u;
    ds4_cursor c = cursor_at(m, arr.data_pos + i * esz);
    if (esz == 8) {
        uint64_t v = 0;
        if (!cursor_read(&c, &v, 8)) ds4_die(c.error);
        return v;
    }
    uint32_t v = 0;
    if (!cursor_u32(&c, &v)) ds4_die(c.error);
    return v;
}

/* the hashed n-gram rows of one token for n-gram layer e, normed per row by engram_lookup_norm (hy4.c engram()) */
/* HY4_NGRAM_PAR's exit line (llms 12-08): the concurrent gathers made (the execution counter) */
static unsigned long long g_ngpar_calls;
static void hy4_ngpar_report(void) { fprintf(stderr, "hy4 ngram: %llu concurrent gathers\n", g_ngpar_calls); }
/* HY4_NGRAM_CACHE (llms 12-10; off unless set): a file of the hot n-gram rows -- 'HY4NGRC1' magic, n, dim (uint64 each), n sorted row ids (uint64), then n x dim
 * row bytes copied from the table at the same offsets -- read into memory once; a row found there is copied instead of pread() from the 59 GiB table (a 96-byte read
 * that pulls a 16 KB page). Exact: the same bytes. Built by work/20261207_ds4hy4/make_ngram_hot.py. Exit line: hits and misses (the execution counter). */
static uint64_t *g_ngc_ids; static uint8_t *g_ngc_rows; static uint64_t g_ngc_n; static unsigned long long g_ngc_hit, g_ngc_miss;
static pthread_once_t g_ngc_once = PTHREAD_ONCE_INIT;
static void hy4_ngc_report(void) { fprintf(stderr, "hy4 ngram cache: %llu hits, %llu misses (%llu rows held)\n", g_ngc_hit, g_ngc_miss, (unsigned long long)g_ngc_n); }
static void hy4_ngc_load(void) {
    const char *p = getenv("HY4_NGRAM_CACHE");
    if (!p || !*p) return;
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "hy4 ngram cache: cannot open %s\n", p); return; }
    uint64_t hdr[3];
    if (fread(hdr, 8, 3, f) != 3 || memcmp(hdr, "HY4NGRC1", 8) != 0 || hdr[2] != DS4_N_PLE_HEAD_DIM) { fprintf(stderr, "hy4 ngram cache: bad header in %s\n", p); fclose(f); return; }
    uint64_t *ids = malloc(hdr[1] * 8); uint8_t *rows = malloc(hdr[1] * hdr[2]);
    if (!ids || !rows || fread(ids, 8, hdr[1], f) != hdr[1] || fread(rows, hdr[2], hdr[1], f) != hdr[1]) { fprintf(stderr, "hy4 ngram cache: short read of %s\n", p); free(ids); free(rows); fclose(f); return; }
    fclose(f);
    g_ngc_ids = ids; g_ngc_rows = rows; g_ngc_n = hdr[1];
    fprintf(stderr, "hy4 ngram cache: %llu rows (%.0f MB) from %s\n", (unsigned long long)g_ngc_n, (double)g_ngc_n * (8 + hdr[2]) / 1e6, p);
    atexit(hy4_ngc_report);
}
/* HY4V_LORA2 + HY4_LORA_SWITCH (llms 12-10; off unless both are set): A SECOND ADAPTER, PICKED PER REQUEST BY THE SERVER -- held beside the first (same rank,
 * same layers) and used while the switch file's first byte is '1', read once a pass at the first adapter layer. hy4m_server.py writes '1' for a request whose
 * session has made no edit and '0' after its first edit (e._stmt_first), so a fit whose close was learned only on pre-edit states (actstop8v) runs only there and the
 * served adapter runs after the first edit -- the gate the in-weights close lacked (hy4_dsstmtfit3_job: both losses began after a failed edit; three fits that put the
 * gate into the weights each lost the close), kept where the state is known for free. Rows fed under one adapter keep their cache rows under the other (no re-feed). */
static uint64_t g_hy4_lora_passes[2];
static void hy4_lora_switch_report(void) { fprintf(stderr, "hy4 lora switch: %llu passes on HY4V_LORA, %llu on HY4V_LORA2\n", (unsigned long long)g_hy4_lora_passes[0], (unsigned long long)g_hy4_lora_passes[1]); }
static int hy4_lora_switch_read(void) {
    static const char *sw = (const char *)-1;
    if (sw == (const char *)-1) sw = getenv("HY4_LORA_SWITCH");
    if (!sw || !*sw) return 0;
    FILE *f = fopen(sw, "rb"); const int c = f ? fgetc(f) : EOF; if (f) fclose(f);
    return c == '1';
}
/* HY4_NGRAM_CACHE_SWITCH (llms 12-10; off unless set): a control file checked once per prefill chunk -- while it exists the cache is bypassed, so one engine reads the
 * cache's effect on identical feeds at one clock (across engine starts the same arm drifted 30-45 %, hy4_dsngabba_job's cut first start) */
static volatile int g_ngc_bypass;
/* HY4_Q8U8_F16_PF / HY4_Q8U8_F16_PF_SWITCH (llms 12-10 23:4x; ds4_metal_hy4.inc says why): the prefill products' kernel choice under the half-matrix flag, polled
 * once per prefill chunk -- the env value, or 1 while the switch file exists */
void ds4_gpu_hy4_set_u8_f16pf(int on);
static void hy4_u8pf_poll_switch(void) {
    static int env = -1; static const char *sw = (const char *)-1;
    if (env < 0) { const char *v = getenv("HY4_Q8U8_F16_PF"); env = v && atoi(v) != 0; ds4_gpu_hy4_set_u8_f16pf(env); if (env) fprintf(stderr, "hy4 u8: the half-matrix flag takes the prefill products (HY4_Q8U8_F16_PF)\n"); }
    if (sw == (const char *)-1) sw = getenv("HY4_Q8U8_F16_PF_SWITCH");
    if (sw && *sw) { struct stat st_; ds4_gpu_hy4_set_u8_f16pf(stat(sw, &st_) == 0 ? 1 : env); }
}
static void hy4_ngc_poll_switch(void) {
    static const char *sw = (const char *)-1;
    if (sw == (const char *)-1) sw = getenv("HY4_NGRAM_CACHE_SWITCH");
    if (!sw || !*sw) return;
    struct stat st_; g_ngc_bypass = stat(sw, &st_) == 0;
}
static inline const uint8_t *hy4_ngc_get(uint64_t rid) {
    uint64_t lo = 0, hi = g_ngc_n;
    while (lo < hi) { const uint64_t mid = (lo + hi) >> 1; if (g_ngc_ids[mid] < rid) lo = mid + 1; else hi = mid; }
    return (lo < g_ngc_n && g_ngc_ids[lo] == rid) ? g_ngc_rows + lo * DS4_N_PLE_HEAD_DIM : NULL;
}
static bool hy4_engram_rows(const ds4_model *m, const ds4_layer_weights *l, uint32_t e, const int32_t *ctx, uint32_t pos, float *r) {
    const uint32_t ng = DS4_N_PLE_NGRAM, hpn = DS4_N_PLE_HEADS_PER_NGRAM, cols = DS4_N_PLE_HEADS, dim = DS4_N_PLE_HEAD_DIM;
    if (!m->ngram_tensor || m->ngram_fd < 0 || dim > 256) return false;
    pthread_once(&g_ngc_once, hy4_ngc_load);
    const uint64_t pad = hy4_meta_u64_at(m, "hy_v4_flash.engram.token_map", g_hy4.engram_pad_token);
    uint64_t id[DS4_MAX_PLE_NGRAM];
    for (uint32_t s = 0; s < ng; s++)
        id[s] = s <= pos ? hy4_meta_u64_at(m, "hy_v4_flash.engram.token_map", (uint64_t)ctx[pos - s]) : pad;
    uint64_t rolling = id[0] * g_hy4.ple_multiplier[e][0];
    uint8_t raw[256];
    for (uint32_t o = 1; o < ng; o++) {
        rolling ^= id[o] * g_hy4.ple_multiplier[e][o];
        for (uint32_t h = 0; h < hpn; h++) {
            const uint32_t col = (o - 1) * hpn + h, k = e * cols + col;
            const uint64_t rid = rolling % g_hy4.ple_head_vocab[k] + g_hy4.ple_head_offset[k];
            if (rid >= g_hy4.ple_rows) return false;
            const uint8_t *src = (g_ngc_n && !g_ngc_bypass) ? hy4_ngc_get(rid) : NULL;
            if (src) __atomic_add_fetch(&g_ngc_hit, 1, __ATOMIC_RELAXED);
            else {
                if (g_ngc_n && !g_ngc_bypass) __atomic_add_fetch(&g_ngc_miss, 1, __ATOMIC_RELAXED);
                if (pread(m->ngram_fd, raw, dim, (off_t)(m->ngram_file_offset + rid * dim)) != (ssize_t)dim) return false;
                src = raw;
            }
            for (uint32_t j = 0; j < dim; j++) r[col * dim + j] = hy4_e4m3[src[j]];
        }
    }
    const float *ln = (const float *)tensor_data(m, l->hy4_engram_lookup_norm);
    for (uint32_t c = 0; c < cols; c++) {
        double s = 0;
        for (uint32_t j = 0; j < dim; j++) s += (double)r[c * dim + j] * r[c * dim + j];
        const float inv = 1.0f / sqrtf((float)(s / dim) + 1.1920929e-07f);
        for (uint32_t j = 0; j < dim; j++) r[c * dim + j] = r[c * dim + j] * inv * ln[c * dim + j];
    }
    return true;
}


static double hy4_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* n rows of a dense product through ds4's matmuls (their rows / prefill kernels); one row through hy4_mm (Q8_0 by shape) */
/* HY4_Q6U6_FILES (llms 12-08, apply_q6u6.py; off unless set): the serving default's 6-bit dense packs mapped beside the model; a product whose weight has
 * a pack tensor of the same name and shape runs on the pack (hy4q6_load fills the table at setup, indexed by the weight's place in the model's tensors) */
typedef struct { int fb; uint64_t off; uint32_t K, M; } hy4q6_ent;
static hy4q6_ent g_hy4q6[1024];
static int g_hy4q6_n = 0, g_hy4q6_files = 0;
static int16_t *g_hy4q6_slot = NULL;
static uint64_t g_hy4q6_slots = 0, g_hy4q6_calls = 0, g_hy4q6_chk = 0;
static double g_hy4q6_sd = 0.0, g_hy4q6_sr = 0.0, g_hy4q6_mrel = 0.0;
static void hy4q6_report(void) {
    fprintf(stderr, "hy4 q6u6: %d tensors from %d files, %llu products; check %llu calls, rms relative to the U8 product %.4g, max |d| / max |ref| %.4g\n",
            g_hy4q6_n, g_hy4q6_files, (unsigned long long)g_hy4q6_calls, (unsigned long long)g_hy4q6_chk,
            g_hy4q6_sr > 0 ? sqrt(g_hy4q6_sd / g_hy4q6_sr) : 0.0, g_hy4q6_mrel);
}

static bool hy4_mm_n(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w, uint64_t woff, uint32_t in_dim, uint32_t out_dim,
                     const ds4_gpu_tensor *x, uint32_t n) {
    if ((w->type == DS4_TENSOR_Q8_0 || w->type == DS4_TENSOR_Q4_0) && hy4_is_q4(m, woff)) return ds4_gpu_hy4_q4u4_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, n) != 0;
    if (w->type == DS4_TENSOR_Q8_0 && hy4_is_q6(m, woff)) { g_hy4q6i_calls++; return ds4_gpu_hy4_q6u6_model_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, n) != 0; }
    if (g_hy4q6_n && g_hy4q6_slot) {
        const uint64_t ti = (uint64_t)(w - m->tensors);
        const int qs = ti < g_hy4q6_slots ? g_hy4q6_slot[ti] : -1;
        if (qs >= 0 && g_hy4q6[qs].K == in_dim && g_hy4q6[qs].M == out_dim) {
            g_hy4q6_calls++;
            const bool r6 = ds4_gpu_hy4_q6u6_tensor(out, x, g_hy4q6[qs].fb, g_hy4q6[qs].off, in_dim, out_dim, n) != 0;
            /* HY4_Q6U6_CHECK=1: the U8 product of the same weight into scratch beside the first 200, both read back and compared */
            static int q6chk = -1;
            if (q6chk < 0) { const char *v = getenv("HY4_Q6U6_CHECK"); q6chk = v && atoi(v) != 0; }
            if (r6 && q6chk && g_hy4q6_chk < 200u && w->type == DS4_TENSOR_Q8_0 && hy4_is_u8(m, woff)) {
                static ds4_gpu_tensor *ck = NULL;
                static uint64_t ckcap = 0;
                const uint64_t cb = (uint64_t)n * out_dim * 4u;
                if (cb > ckcap) { if (ck) ds4_gpu_tensor_free(ck); ck = ds4_gpu_tensor_alloc(cb); ckcap = ck ? cb : 0; }
                if (ck && ds4_gpu_hy4_q8u8_tensor(ck, x, m->map, m->size, woff, in_dim, out_dim, n) && ds4_gpu_end_commands()) {
                    const uint64_t cnt = (uint64_t)n * out_dim;
                    float *pa = malloc(cnt * 4), *pb = malloc(cnt * 4);
                    if (pa && pb && ds4_gpu_tensor_read(out, 0, pa, cnt * 4) && ds4_gpu_tensor_read(ck, 0, pb, cnt * 4)) {
                        double md = 0, mr = 0, sd = 0, sr = 0;
                        for (uint64_t i = 0; i < cnt; i++) {
                            const double d = (double)pa[i] - (double)pb[i], rr = pb[i];
                            if (fabs(d) > md) md = fabs(d);
                            if (fabs(rr) > mr) mr = fabs(rr);
                            sd += d * d; sr += rr * rr;
                        }
                        if (g_hy4q6_chk < 3u) fprintf(stderr, "hy4 q6u6 check %llu: n %u, %u x %u, out %p+%llu, ref %p; packs %.6g %.6g %.6g, U8 %.6g %.6g %.6g; sum d^2 %.6g, sum ref^2 %.6g\n",
                                                     (unsigned long long)g_hy4q6_chk, n, in_dim, out_dim, (void *)out, (unsigned long long)0, (void *)ck,
                                                     pa[0], pa[1], pa[cnt - 1], pb[0], pb[1], pb[cnt - 1], sd, sr);
                        g_hy4q6_chk++; g_hy4q6_sd += sd; g_hy4q6_sr += sr;
                        if (md / (mr > 0 ? mr : 1) > g_hy4q6_mrel) g_hy4q6_mrel = md / (mr > 0 ? mr : 1);
                    }
                    free(pa); free(pb);
                    ds4_gpu_begin_commands();
                }
            }
            return r6;
        }
    }
    (void)hy4_rows_exact();   /* sets the GPU-side flag before any product, whatever its row count */
    /* a matrix in the Q8U8 layout (HY4_Q8U8_LIST): the simdgroup-matrix product at every row count, prefill chunks included */
    if (w->type == DS4_TENSOR_Q8_0 && hy4_is_u8(m, woff)) return ds4_gpu_hy4_q8u8_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, n) != 0;
    /* HY4_Q8_MMA=1 (llms 12-08, off until read): Q8_0 products of 1-8 rows on kernel_hy4_q8_mma8 (simdgroup matrices, the weights dequantized exactly,
     * one arithmetic for every row count) -- the ext family costs ~1.5x its one-row time at 4 rows and ~2.9x at 8 (hy4_dsrowscale_job) */
    static int q8mma = -1;
    if (q8mma < 0) { const char *v = getenv("HY4_Q8_MMA"); q8mma = v && atoi(v) != 0; }
    if (q8mma && w->type == DS4_TENSOR_Q8_0 && n >= 1 && n <= 8 && (in_dim % 32u) == 0)
        return ds4_gpu_hy4_q8_mma_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, n) != 0;
    /* HY4_F32_SPLITK (llms 12-08, default on): F32 products of at most 32 outputs over 1,024+ inputs (the stream mixes) by the split-K pair at
     * every row count, one row included -- the ext kernel runs such a product on one threadgroup (hy4_dsvtimeline_job: 2.3 -> 11.0 ms from 1 to 4 rows) */
    static int f32sk = -1;
    /* default ON since hy4_dsf32sk_job (12-08 01:4x): bitwise across row counts; one-row pass 55.6 -> 53.4 ms, 4-row verify 97.9 -> 94.8 ms. Off: HY4_F32_SPLITK=0 */
    if (f32sk < 0) { const char *v = getenv("HY4_F32_SPLITK"); f32sk = v ? atoi(v) != 0 : 1; }
    if (f32sk && w->type == DS4_TENSOR_F32 && out_dim <= 32u && in_dim >= 1024u)
        return ds4_gpu_hy4_f32_splitk_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, n) != 0;
    /* HY4_Q8_ROWS=1: Q8_0 at 1-8 rows by kernel_hy4_q8_rows (every block read once a pass, batch-shape-exact) -- the rows path's
     * one-row pass too, so a verify row and a one-row pass round alike (hy4_dsvtimeline_job: ds4's mul_mv_ext r1_4 took 34 ms of a
     * 4-row pass's 88) */
    static int q8rows = -1;
    if (q8rows < 0) { const char *v = getenv("HY4_Q8_ROWS"); q8rows = v && atoi(v) != 0; }
    if (q8rows && w->type == DS4_TENSOR_Q8_0 && n >= 1 && n <= 8 && in_dim % 32u == 0)
        return ds4_gpu_hy4_q8_rows_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, n) != 0;
    /* HY4_F32_ROWS (off): F32 products at 1-8 rows (the stream mixes, the router) by kernel_hy4_f32_rows -- ds4's
     * mul_mv_ext_f32 r1_4 took 11 ms of a 4-row pass's 88 (hy4_dsvtimeline_job); the one-row pass too, so its rows round alike */
    static int f32rows = -1;
    /* default OFF since hy4_dsheadsf32_job (12-08 00:2x): 8 threadgroups for the 8-output mixes made the 1-row pass 6.1 ms against 1.8 */
    if (f32rows < 0) { const char *v = getenv("HY4_F32_ROWS"); f32rows = v && atoi(v) != 0; }
    if (f32rows && w->type == DS4_TENSOR_F32 && n >= 1 && n <= 8)
        return ds4_gpu_hy4_f32_rows_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, n) != 0;
    /* HY4_N1_EXT=k (llms 12-08, off): a one-row product padded to k identical rows on the multi-row kernels, row 0 kept -- hy4_dstf_job found chunks of
     * 1 differing from chunks of 4 / 8 / 64 on every row (argmax 26 of 1,024, mean |d log p| 0.053) while 4 = 8 = 64 bitwise; this branch is the one-row
     * special case of the speculative path, so with it the verify and the one-row pass would compute alike */
    static int n1ext = -1;
    static ds4_gpu_tensor *n1x = NULL, *n1o = NULL;
    static uint64_t n1x_cap = 0, n1o_cap = 0;
    if (n1ext < 0) { const char *v = getenv("HY4_N1_EXT"); n1ext = v ? atoi(v) : 0; if (n1ext == 1 || n1ext > 8) n1ext = 0; }
    /* hy4_dsn1_job (01:3x): padded to 4 a one-row chunk is BITWISE a 4-row chunk on 256 of 256 rows; padded to 2 it differs on every row (the multi-row
     * kernels round alike at 4 and 8 rows, not at 2) -- so every product of fewer than n1ext rows is padded (its last row repeated), not only one row:
     * a verify that drafted 1-2 rows then rounds as a full one */
    if (n < (uint32_t)n1ext && n1ext >= 2) {
        const uint64_t xb = (uint64_t)n1ext * in_dim * 4, ob = (uint64_t)n1ext * out_dim * 4;
        if (xb > n1x_cap) { if (n1x) ds4_gpu_tensor_free(n1x); n1x = ds4_gpu_tensor_alloc(xb); n1x_cap = n1x ? xb : 0; }
        if (ob > n1o_cap) { if (n1o) ds4_gpu_tensor_free(n1o); n1o = ds4_gpu_tensor_alloc(ob); n1o_cap = n1o ? ob : 0; }
        if (!n1x || !n1o) return false;
        bool okc = ds4_gpu_tensor_copy_compute(n1x, 0, x, 0, (uint64_t)n * in_dim * 4) != 0;
        for (uint32_t r = n; okc && r < (uint32_t)n1ext; r++) okc = ds4_gpu_tensor_copy_compute(n1x, (uint64_t)r * in_dim * 4, x, (uint64_t)(n - 1) * in_dim * 4, (uint64_t)in_dim * 4) != 0;
        okc = okc && hy4_mm_n(n1o, m, w, woff, in_dim, out_dim, n1x, (uint32_t)n1ext);
        return okc && ds4_gpu_tensor_copy_compute(out, 0, n1o, 0, (uint64_t)n * out_dim * 4) != 0;
    }
    if (n == 1) return hy4_mm(out, m, w, woff, in_dim, out_dim, x);
    /* HY4_MM_SUB8=1: more than 8 rows go as sub-chunks of at most 8 -- ds4's float row kernels -- instead of ds4's wide tiled
     * matmuls, which round the dequantized weights to half (kernel_mul_mm_q8_0_f32; kernel_q8_prefill_unpack + kernel_mul_mm_f16_f32
     * from 32 rows): the exactness arm of hy4_dsrows_job attempt 4 */
    /* default ON since hy4_dsrows_job attempt 4: the wide tiles flipped 257 of 1,886 router decisions on P44 (0 with sub-chunks),
     * the sub-chunks cost x1.15 on that chunk; HY4_MM_SUB8=0 is the half-tile arm */
    /* HY4_MM_WIDE=1 (llms 12-08, off until its read): more than 8 rows of a Q8_0 or F32 product go to ds4's tiled matmul with FLOAT
     * tiles (kernel_mul_mm_q8_0_f32_full / kernel_mul_mm_f32_f32_full) -- each weight read once a 32-row tile, the weights exact in
     * float (not the half tiles that flipped 257 router sets, hy4_dsrows_job attempt 4) */
    static int wide = -1;
    if (wide < 0) { const char *v = getenv("HY4_MM_WIDE"); wide = v ? atoi(v) : 0; }
    /* HY4_MM_WIDE=2: the Q8_0 products only (the F32 router and stream mixes stay on their sub-chunks: hy4_dstf_job attempt 1 flipped 360 of
     * 1,886 router sets with both wide, unattributed) */
    if (wide && n > 8 && (w->type == DS4_TENSOR_Q8_0 || (wide == 1 && w->type == DS4_TENSOR_F32)) && (in_dim % 32u) == 0)
        return ds4_gpu_hy4_mm_full_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, n, w->type == DS4_TENSOR_Q8_0) != 0;
    static int sub8 = -1;
    if (sub8 < 0) { const char *v = getenv("HY4_MM_SUB8"); sub8 = v ? atoi(v) != 0 : 1; }
    if (sub8 && n > 8) {
        bool ok = true;
        for (uint32_t t0 = 0; ok && t0 < n; t0 += 8) {
            const uint32_t k = n - t0 < 8 ? n - t0 : 8;
            ds4_gpu_tensor *xv = ds4_gpu_tensor_view(x, (uint64_t)t0 * in_dim * 4, (uint64_t)k * in_dim * 4);
            ds4_gpu_tensor *ov = ds4_gpu_tensor_view(out, (uint64_t)t0 * out_dim * 4, (uint64_t)k * out_dim * 4);
            ok = xv && ov && hy4_mm_n(ov, m, w, woff, in_dim, out_dim, xv, k);
            if (xv) ds4_gpu_tensor_free(xv);
            if (ov) ds4_gpu_tensor_free(ov);
        }
        return ok;
    }
    switch (w->type) {
    case DS4_TENSOR_BF16: return ds4_gpu_glm53_matmul_bf16(out, m->map, m->size, woff, in_dim, out_dim, x, n) != 0;
    case DS4_TENSOR_F32:  return ds4_gpu_matmul_f32_tensor(out, m->map, m->size, woff, in_dim, out_dim, x, n) != 0;
    case DS4_TENSOR_F16:  return ds4_gpu_matmul_f16_tensor(out, m->map, m->size, woff, in_dim, out_dim, x, n) != 0;
    case DS4_TENSOR_Q8_0: return ds4_gpu_matmul_q8_0_tensor(out, m->map, m->size, woff, in_dim, out_dim, x, n) != 0;
    default:              return ds4_gpu_matmul_quant_tensor(out, m->map, m->size, woff, w->type, in_dim, out_dim, x, n) != 0;
    }
}

typedef struct {
    ds4_model *m;
    const ds4_weights *w;
    uint32_t C, NT, NG;
    int32_t *toks, *rn;
    float *rb;
    bool erows_direct;
    ds4_gpu_tensor *ids, *emb, *x, *x1, *flat, *mix, *spa, *spf, *cur, *nrm, *qa, *qr, *kvc, *kvn, *krow, *qh, *qabs, *lat, *kqv,
                   *gate, *ao, *aout, *gg, *uu, *hm, *dd, *fo, *ekv, *evn, *evnr, *erows, *rlog, *probs, *sel, *wts, *rin, *acc, *part,
                   *sg, *su, *smid, *sexp, *rup, *hg, *hu, *hmx, *sh, *sum, *xe12, *xo12, *mid12, *outs12, *ik, *ikn, *iq, *iw,
                   *iscore, *ichosen, *irows, *irows_n, *iiota, *hnext, *logits, *mx, *mcat, *mhin, *mhout;
    ds4_gpu_tensor *kcache[DS4_MAX_LAYER], *ivals[DS4_MAX_LAYER], *igates[DS4_MAX_LAYER], *ipool[DS4_MAX_LAYER], *ebias[8];
    uint32_t kbase[DS4_MAX_LAYER], kcap[DS4_MAX_LAYER];
    ds4_gpu_tensor *kc16[DS4_MAX_LAYER];   /* llms 12-08 HY4_KV16: a window layer's keys as F16 rows (kcap + 64 rows, the slack zeroed) */   /* llms 12-08 (HY4_KV_RING): a window layer's key cache holds positions kbase .. kbase + kcap - 1 */
    ds4_gpu_tensor **views;   /* llms 12-08 (apply_bigchunk.py): grown on the heap by hy4s_view, freed by hy4s_free_views each chunk */
    uint32_t n_views, cap_views;
    /* the draft shortlist head (HY4_DRAFT_HEAD_BIN, llms 12-08): K Q8_0 rows, their global ids, and the inverse map (-1 outside the shortlist) */
    ds4_gpu_tensor *dh_w;
    ds4_gpu_tensor *logits2, *dh_map, *dp_pick, *irows_n2;   /* HY4_DRAFT_PIPE (apply_draftpipe.py) */
    bool ids_gpu;
    int32_t *dh_ids, *dh_inv;
    uint32_t dh_k;
    bool dh_on;
    /* the act adapter (HY4V_LORA, llms 12-08): per layer A [r][in] and B [E][r] on the GPU (and on the host for HY4_LORA_CHECK), the rank, the scale */
    ds4_gpu_tensor *lora_a[DS4_MAX_LAYER], *lora_b[DS4_MAX_LAYER], *lt;
    /* the serving default's expert cut (llms 12-08): the truncated / thresholded selection, rows of up to 16 */
    ds4_gpu_tensor *selk, *wtsk;
    /* the batched indexer (HY4_IDX_BATCH, llms 12-08): scores [C][NG], chosen groups [C][NG], and the check's per-row lists [C][NT] (HY4_IDX_CHECK only) */
    ds4_gpu_tensor *iscore_n, *ichosen_n, *irows_chk;
    float *lora_ha[DS4_MAX_LAYER], *lora_hb[DS4_MAX_LAYER];
    uint32_t lora_r, lora_in[DS4_MAX_LAYER];
    float lora_scale;
    /* HY4V_LORA2 (llms 12-10): the second adapter, its scale, the first adapter layer (where the switch is read once a pass) and the pick of this pass */
    ds4_gpu_tensor *lora2_a[DS4_MAX_LAYER], *lora2_b[DS4_MAX_LAYER];
    float lora2_scale;
    uint32_t lora_first;
    int lora_pick;
} hy4_spec_ctx;

static hy4_spec_ctx g_hy4_serve_ctx;

static ds4_gpu_tensor *hy4s_view(hy4_spec_ctx *s, const ds4_gpu_tensor *t, uint64_t off, uint64_t bytes) {
    ds4_gpu_tensor *view = ds4_gpu_hy4_view_acquire(t, off, bytes);
    if (view) return view;
    /* Excess views take the ordinary owning path. */
    if (s->n_views == s->cap_views) {
        const uint32_t nc = s->cap_views ? 2u * s->cap_views : 4096u;
        ds4_gpu_tensor **nv = realloc(s->views, (size_t)nc * sizeof *nv);
        if (!nv) return NULL;
        s->views = nv; s->cap_views = nc;
    }
    return s->views[s->n_views++] = ds4_gpu_tensor_view(t, off, bytes);
}
#define HY4S_VIEW(s, t, off, bytes) hy4s_view((s), (t), (off), (bytes))

static uint32_t hy4s_heads(uint32_t il) {
    const uint32_t h = g_hy4.head_count[il];
    return h ? h : 32u;
}

/* the attention block of layer il on rows p0 .. p0 + n - 1: s->nrm (normed input) -> s->aout (post-attention-normed output) */
/* HY4_IDX_BATCH's exit line (llms 12-08): batched calls (the execution counter), and under HY4_IDX_CHECK the passes checked, rows compared and rows whose
 * attended list differs between the batched and the per-row selection */
static unsigned long long g_idxb_calls, g_idxc_calls, g_idxc_rows, g_idxc_diff;
static void hy4_idxb_report(void) { fprintf(stderr, "hy4 idx: %llu batched calls; check %llu calls, %llu rows, %llu differ\n", g_idxb_calls, g_idxc_calls, g_idxc_rows, g_idxc_diff); }
/* HY4_KV_RING (llms 12-08, apply_kvring.py; ON by default since hy4_dskvring_job: dumps, tokens and drafts identical through 60 / 30 forced compactions,
 * the serve's replies identical with a rollback re-fed, the 1,024-row chunk's decode at 32k x0.654; HY4_KV_RING=0 restores the linear caches): a window layer's key cache holds a sliding range of positions, kbase .. kbase + kcap - 1, kbase a
 * multiple of 64 so the FA's 64-key blocks fall where the linear cache puts them (bitwise), instead of every position up to the context (30 of the 43 key caches,
 * ~2.2 GB at a 32k context). A compaction moves the newest cells to the front when a chunk would pass the end, keeping about half the capacity for a request that
 * rolls back; the serve feeds from 0 a request that keeps fewer rows than the sliding range serves. HY4_KV_RING_CAP forces the capacity (a test). */
static unsigned long long g_kvring_moves, g_kvring_refeeds;
static void hy4_kvring_report(void) { fprintf(stderr, "hy4 kv ring: %llu compactions, %llu re-feeds from 0\n", g_kvring_moves, g_kvring_refeeds); }
static bool hy4_kvring_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_KV_RING"); v = e ? atoi(e) != 0 : 1; if (v) { atexit(hy4_kvring_report); fprintf(stderr, "hy4 kv ring: the window layers' key caches slide\n"); } }
    return v != 0;
}
static bool hy4_fa2p_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_FA2P"); v = e && atoi(e) != 0; if (v) fprintf(stderr, "hy4 fa2p: the indexed layers' verify attention on the two-pass kernels\n"); }
    return v != 0;
}
static bool hy4_kv16_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_KV16"); v = e && atoi(e) != 0; if (v) fprintf(stderr, "hy4 kv16: the window layers' keys kept as F16 rows\n"); }
    return v != 0;
}
static uint32_t hy4_kvring_rows(uint32_t C, uint32_t NT, uint32_t requested) {
    uint32_t cap = requested ? requested : 4096u + C;
    const uint32_t need = 2u * (DS4_N_SWA + 128u + C);
    if (cap < need) cap = need;
    cap = (cap + 63u) & ~63u;
    return cap < NT ? cap : NT;
}
static uint32_t hy4_kvring_cap(uint32_t C, uint32_t NT) {
    const char *e = getenv("HY4_KV_RING_CAP");
    return hy4_kvring_rows(C, NT, e && atoi(e) > 0 ? (uint32_t)atoi(e) : 0);
}
static uint32_t hy4s_kvring_base(const hy4_spec_ctx *s) {
    uint32_t b = 0;
    for (uint32_t il = 0; il < g_hy4.n_trunk; il++) if (s->kcap[il] < s->NT && s->kbase[il] > b) b = s->kbase[il];
    return b;
}
static void hy4s_kvring_reset(hy4_spec_ctx *s) { for (uint32_t il = 0; il < g_hy4.n_trunk; il++) s->kbase[il] = 0; }
/* make rows p0 .. p0 + n - 1 storable in layer il's sliding cache; false when the window of row p0 reaches below the base (the serve re-feeds before that) */
static bool hy4s_kvring_fit(hy4_spec_ctx *s, uint32_t il, uint32_t p0, uint32_t n, uint32_t KD) {
    const uint32_t cap = s->kcap[il], base = s->kbase[il];
    const uint32_t need_from = p0 + 1u > DS4_N_SWA ? ((p0 + 1u - DS4_N_SWA) / 64u) * 64u : 0u;
    if (need_from < base) { fprintf(stderr, "hy4 kv ring: layer %u position %u needs cells from %u below the base %u\n", il, p0, need_from, base); return false; }
    if (p0 + n - base <= cap) return true;
    uint32_t nb = p0 + n > cap / 2u ? ((p0 + n - cap / 2u + 63u) / 64u) * 64u : 0u;
    if (nb > need_from) nb = need_from;
    if (nb <= base || p0 + n - nb > cap || nb - base < p0 - nb) { fprintf(stderr, "hy4 kv ring: layer %u no room at %u (base %u cap %u)\n", il, p0, base, cap); return false; }
    if (p0 > nb && !ds4_gpu_tensor_copy_compute(s->kcache[il], 0, s->kcache[il], (uint64_t)(nb - base) * KD * 4, (uint64_t)(p0 - nb) * KD * 4)) return false;
    if (p0 > nb && s->kc16[il] && !ds4_gpu_tensor_copy_compute(s->kc16[il], 0, s->kc16[il], (uint64_t)(nb - base) * KD * 2, (uint64_t)(p0 - nb) * KD * 2)) return false;
    s->kbase[il] = nb;
    g_kvring_moves++;
    return true;
}
/* konly (llms 12-08, HY4_MTP_KONLY): write the layer's caches (key rows; the indexer's values, gates, pools) and return -- no queries, no attention */
/* HY4_FA_VEC (llms 12-08, apply_favec.py): the routing keys of the vec FlashAttention path and its check's totals */
static long g_fvck_calls = 0; static double g_fvck_sd = 0, g_fvck_sr = 0, g_fvck_mrel = 0;
static void hy4_fvck_report(void) {
    if (g_fvck_calls) fprintf(stderr, "hy4 fa vec check: %ld calls, max |d| / max |ref| %.3e, rms relative %.3e\n", g_fvck_calls, g_fvck_mrel,
                              g_fvck_sr > 0 ? sqrt(g_fvck_sd / g_fvck_sr) : 0.0);
}
static int hy4_favec_rows(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_FA_VEC"); v = e ? atoi(e) : 0; if (v > 16) v = 16; if (v < 0) v = 0; }
    return v;
}
static bool hy4_favec_check(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_FA_VEC_CHECK"); v = e && atoi(e) != 0; if (v) { atexit(hy4_fvck_report); fprintf(stderr, "hy4 fa vec: check on\n"); } }
    return v != 0;
}
/* HY4_WIN_DECOMP=1 (llms 12-08, apply_windecomp.py; off unless set; 2 = the check): a window layer's prefill pass of HY4_FA_PREFILL or more rows in the
 * decompressed form -- see apply_windecomp.py; the state below is built lazily (the transposed attn_k_b of each window layer, the scratch) */
static ds4_gpu_tensor *g_wd_kbt[DS4_MAX_LAYER], *g_wd_eye, *g_wd_eyeo, *g_wd_kn, *g_wd_vf, *g_wd_kh, *g_wd_vh, *g_wd_k2;
static uint64_t g_wd_cap, g_wd_calls, g_wd_built, g_wd_chk;
static double g_wd_sd, g_wd_sr, g_wd_mrel;
/* Retain transposed weights across requests. Retire expansion scratch
 * and the one-hot construction buffers after the last prefill fence. */
static void hy4_wd_end_prefill(void) {
    ds4_gpu_tensor **slots[] = {&g_wd_kn, &g_wd_vf, &g_wd_kh, &g_wd_vh,
                                &g_wd_eye, &g_wd_eyeo, &g_wd_k2};
    for (size_t i = 0; i < sizeof slots / sizeof slots[0]; ++i) {
        if (*slots[i]) ds4_gpu_tensor_free(*slots[i]);
        *slots[i] = NULL;
    }
    g_wd_cap = 0;
}

static void hy4_wd_report(void) {
    fprintf(stderr, "hy4 wd: %llu decompressed window passes, %llu key matrices built; check %llu calls, max |d| / max |ref| %.3e, rms relative %.3e\n",
            (unsigned long long)g_wd_calls, (unsigned long long)g_wd_built, (unsigned long long)g_wd_chk, g_wd_mrel, g_wd_sr > 0 ? sqrt(g_wd_sd / g_wd_sr) : 0.0);
}
static int hy4_wd_mode(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("HY4_WIN_DECOMP"); v = e ? atoi(e) : 0; if (v < 0 || v > 2) v = 0;
        if (v) { atexit(hy4_wd_report); fprintf(stderr, "hy4 wd: the window layers' prefill attention decompressed%s\n", v == 2 ? " (check: both forms, the absorbed one kept)" : ""); }
    }
    return v;
}
static int hy4_wd_fapf(void) { static int v = -1; if (v < 0) { const char *e = getenv("HY4_FA_PREFILL"); v = e ? atoi(e) : 0; } return v; }
/* HY4_WIN_DECOMP_MIN (default 512): the fewest rows a pass takes the decompressed form -- a cell's expansion pays only over enough queries (the 11-23
 * steelman: ~400 a cell in multiply-adds; 11-22's form lost on a 495-row append, x0.79) */
static int hy4_wd_min(void) { static int v = -1; if (v < 0) { const char *e = getenv("HY4_WIN_DECOMP_MIN"); v = e ? atoi(e) : 512; if (v < 16) v = 16; } return v; }
static bool hy4_wd_kbt(ds4_model *m, const ds4_layer_weights *l, uint32_t il, uint32_t NH) {
    if (g_wd_kbt[il]) return true;
    const uint32_t KVL = DS4_N_KV_LORA, HK = DS4_N_KEY_MLA, NOPE = HK - DS4_N_ROT;
    bool ok = true;
    HY4_STEP(NH <= 64u, "wd heads over 64");
    if (ok && !g_wd_eye) {
        g_wd_eye = ds4_gpu_tensor_alloc((uint64_t)NOPE * 64u * HK * 4u); g_wd_eyeo = ds4_gpu_tensor_alloc((uint64_t)NOPE * 64u * KVL * 4u);
        float *x = calloc((size_t)NOPE * 64u * HK, 4);
        HY4_STEP(g_wd_eye && g_wd_eyeo && x, "wd one-hot buffers");
        if (ok) {
            for (uint32_t r = 0; r < NOPE; r++) for (uint32_t h = 0; h < 64u; h++) x[((uint64_t)r * 64u + h) * HK + r] = 1.0f;
            HY4_STEP(ds4_gpu_tensor_write(g_wd_eye, 0, x, (uint64_t)NOPE * 64u * HK * 4u), "wd one-hot upload");
        }
        free(x);
    }
    /* row r of head h is the unit vector e_r, so the per-head product returns column r of attn_k_b[h]: the transposed matrix, weight by weight */
    HY4_STEP(ds4_gpu_hy4_q8u8_heads_tensor(g_wd_eyeo, KVL, NH * KVL, g_wd_eye, HK, 64u * HK, m->map, m->size, l->attn_k_b->abs_offset, KVL, NOPE, NH, NOPE),
             "wd attn_k_b columns");
    HY4_STEP(ds4_gpu_end_commands() != 0, "wd attn_k_b end");
    float *o = malloc((size_t)NOPE * NH * KVL * 4); _Float16 *t = malloc((size_t)NH * NOPE * KVL * 2);
    HY4_STEP(o && t && ds4_gpu_tensor_read(g_wd_eyeo, 0, o, (uint64_t)NOPE * NH * KVL * 4), "wd attn_k_b read");
    if (ok) for (uint32_t r = 0; r < NOPE; r++) for (uint32_t h = 0; h < NH; h++) for (uint32_t j = 0; j < KVL; j++)
        t[((uint64_t)h * NOPE + r) * KVL + j] = (_Float16)o[((uint64_t)r * NH + h) * KVL + j];
    if (ok) {
        g_wd_kbt[il] = ds4_gpu_tensor_alloc((uint64_t)NH * NOPE * KVL * 2);
        HY4_STEP(g_wd_kbt[il] && ds4_gpu_tensor_write(g_wd_kbt[il], 0, t, (uint64_t)NH * NOPE * KVL * 2), "wd attn_k_b transposed upload");
    }
    free(o); free(t);
    HY4_STEP(ds4_gpu_begin_commands(), "wd attn_k_b begin");
    if (ok) g_wd_built++;
    return ok;
}
static bool hy4_wd_attn(hy4_spec_ctx *s, const ds4_layer_weights *l, uint32_t il, uint32_t p0, uint32_t n, uint32_t kb, uint32_t NH, ds4_gpu_tensor *out) {
    ds4_model *m = s->m;
    const uint32_t KVL = DS4_N_KV_LORA, KD = DS4_N_KV_LORA + DS4_N_ROT, HK = DS4_N_KEY_MLA, NOPE = HK - DS4_N_ROT, HV = DS4_N_VALUE_MLA, NSWA = DS4_N_SWA;
    bool ok = hy4_wd_kbt(m, l, il, NH);
    const uint32_t pos0 = p0 - kb, k0 = pos0 + 1u > NSWA ? ((pos0 + 1u - NSWA) / 64u) * 64u : 0u, n_keys = pos0 + n - k0, n_pad = (n_keys + 63u) / 64u * 64u;
    const uint64_t need = (uint64_t)n_pad * NH;
    /* k0 rounds down by at most 63. Thus pos0 - k0 <= window + 62.
     * Reserve the whole prefill once. Never replace storage referenced by
     * an in-flight command. No decode row needs this expansion. */
    if (ok && !g_wd_cap) {
        const uint64_t rows = ((uint64_t)s->C + NSWA + 62u + 63u) & ~UINT64_C(63);
        const uint64_t count = rows * DS4_N_HEAD;
        g_wd_kn = ds4_gpu_tensor_alloc(count * NOPE * 4);
        g_wd_vf = ds4_gpu_tensor_alloc(count * HV * 4);
        g_wd_kh = ds4_gpu_tensor_alloc(count * HK * 2);
        g_wd_vh = ds4_gpu_tensor_alloc(count * HV * 2);
        HY4_STEP(g_wd_kn && g_wd_vf && g_wd_kh && g_wd_vh, "wd scratch");
        if (ok) g_wd_cap = count;
    }
    HY4_STEP(need <= g_wd_cap, "window bounds");
    ds4_gpu_tensor *kcv = ok ? HY4S_VIEW(s, s->kcache[il], (uint64_t)k0 * KD * 4, (uint64_t)n_keys * KD * 4) : NULL;
    HY4_STEP(kcv != NULL, "wd cache view");
    HY4_STEP(ds4_gpu_hy4_mm_f16w_tensor(g_wd_kn, kcv, KD, g_wd_kbt[il], KVL, NH * NOPE, n_keys), "wd keys (no-position part)");
    HY4_STEP(ds4_gpu_hy4_q8u8_heads_tensor(g_wd_vf, HV, NH * HV, kcv, 0, KD, m->map, m->size, l->attn_v_b->abs_offset, HV, KVL, NH, n_keys), "wd values");
    HY4_STEP(ds4_gpu_hy4_kv_decomp_tensor(g_wd_kh, g_wd_vh, g_wd_kn, g_wd_vf, kcv, n_keys, n_pad, NH, NOPE, HK, HV, KD, KVL), "wd assemble");
    HY4_STEP(ds4_gpu_hy4_fa_mha_tensor(out, s->qh, g_wd_kh, g_wd_vh, m->map, m->size, l->attn_sinks->abs_offset, NH, HK, pos0, k0, n_pad, NSWA,
                                       1.0f / sqrtf((float)HK), n), "wd attention");
    if (ok) g_wd_calls++;
    return ok;
}
static bool hy4_wd_check(ds4_gpu_tensor *ref, ds4_gpu_tensor *got, uint32_t n, uint32_t NH) {
    const uint32_t HV = DS4_N_VALUE_MLA;
    bool ok = true;
    HY4_STEP(ds4_gpu_end_commands() != 0, "wd check end");
    const uint64_t cnt = (uint64_t)n * NH * HV;
    float *a = malloc(cnt * 4), *b = malloc(cnt * 4);
    HY4_STEP(a && b && ds4_gpu_tensor_read(ref, 0, a, cnt * 4) && ds4_gpu_tensor_read(got, 0, b, cnt * 4), "wd check read");
    if (ok) {
        double md = 0, mr = 0, sd = 0, sr = 0;
        for (uint64_t i = 0; i < cnt; i++) { const double d = (double)b[i] - (double)a[i], r = a[i]; if (fabs(d) > md) md = fabs(d); if (fabs(r) > mr) mr = fabs(r); sd += d * d; sr += r * r; }
        g_wd_chk++; g_wd_sd += sd; g_wd_sr += sr; if (md / (mr > 0 ? mr : 1) > g_wd_mrel) g_wd_mrel = md / (mr > 0 ? mr : 1);
    }
    free(a); free(b);
    HY4_STEP(ds4_gpu_begin_commands(), "wd check begin");
    return ok;
}
/* HY4_NGRAM_ROWS / HY4_KPOOL_ROWS (llms 12-08, apply_ngrows.py; each off unless set): a trunk pass's per-row n-gram bias / value norm / mix and its
 * per-group key pooling / rope in one dispatch each over the pass; every row runs the per-row kernels' arithmetic (bit-identical by construction) */
static uint64_t g_hy4_ngr_blocks, g_hy4_ngr_rows, g_hy4_kpr_batches, g_hy4_kpr_groups;
static void hy4_rowsb_report(void) {
    fprintf(stderr, "hy4 rows batch: %llu n-gram blocks over %llu rows; %llu pool batches over %llu groups\n", (unsigned long long)g_hy4_ngr_blocks,
            (unsigned long long)g_hy4_ngr_rows, (unsigned long long)g_hy4_kpr_batches, (unsigned long long)g_hy4_kpr_groups);
}
static int hy4_rowsb_flag(const char *key, const char *msg) {
    static int reg = 0;
    const char *v = getenv(key);
    const int on = v && atoi(v) != 0;
    if (on) fprintf(stderr, "%s\n", msg);
    if (on && !reg) { reg = 1; atexit(hy4_rowsb_report); }
    return on;
}
static bool hy4_ngrows_on(void) { static int v = -1; if (v < 0) v = hy4_rowsb_flag("HY4_NGRAM_ROWS", "hy4 ngram: the bias, value norm and mix once over a pass's rows"); return v != 0; }
static bool hy4_kprows_on(void) { static int v = -1; if (v < 0) v = hy4_rowsb_flag("HY4_KPOOL_ROWS", "hy4 kpool: a pass's completed groups pooled and roped in one dispatch each"); return v != 0; }
/* HY4_ROWSB_MIN=R (llms 12-08, apply_rowsbmin.py): the two batched forms above only for passes of R or more rows (0 = any) */
static uint32_t hy4_rowsb_min(void) { static int v = -1; if (v < 0) { const char *e = getenv("HY4_ROWSB_MIN"); v = e ? atoi(e) : 0; if (v < 0) v = 0; if (v > 0) fprintf(stderr, "hy4 rows batching: passes of %d rows or more\n", v); } return (uint32_t)v; }

/* HY4_FA2P_GATHER (llms 12-08, apply_fa2pg.py; off unless set): the indexed layers' decode-shaped passes on the two-pass kernels over a gathered F16 scratch */
static bool hy4_fa2pg_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_FA2P_GATHER"); v = e && atoi(e) != 0; if (v) fprintf(stderr, "hy4 fa2p gather: the indexed layers' decode passes on the two-pass kernels over a gathered F16 scratch\n"); }
    return v != 0;
}
/* HY4_GLUE_FUSE (llms 12-10, off unless set): bit 1 the HC pre step in three dispatches at full width (ds4_gpu_hy4_hc_pre3_tensor; a re-association of the flat
 * norm, not bitwise), bit 2 a residual add and its RMS norm in one dispatch (ds4_gpu_hy4_add_rms_norm_weight_rows_tensor; bitwise). The counters print at exit,
 * so a null read is never an arm that did not run. WHY: the verify's glue costs ~7 us a dispatch in situ (hy4_dsdblglue_job); HY4_HC_FUSE2 lost by narrowing. */
static uint64_t g_hy4_glue_pre3 = 0, g_hy4_glue_addnorm = 0, g_hy4_glue_pre4 = 0, g_hy4_glue_normexp = 0, g_hy4_glue_rsc = 0;
static bool g_hy4_defer_post = false;   /* bit 8: the trunk asks hy4s_attention / hy4s_ffn to leave their post norm to the fused norm + expand */
/* HY4_LOOP_FILE (llms 12-10, off unless set): THE GATED SECOND PASS (UpLoop, arXiv 2610.25004; the loop of arXiv 2612.13385) -- after the trunk's last layer, layers
 * a .. NL-1 run again on every row of the pass: the second pass reads the first pass's key cache (no cache row written, so the cache and every later token see pass 1
 * exactly), skips the n-gram mix, multiplies its attention and FFN outputs by per-dimension gates (zero gates = the base model), and puts its own rank-r adapter on
 * attn_output in place of HY4V_LORA's. The file (work/20261210_jit/loop_export.py): "HY4LOOP1", u32 a, b, E, r; per layer a..b: f32 g_attn[E], g_ffn[E], u32 in,
 * f32 read[r][in], f32 write[E][r]. Exit line 'hy4 loop: N second passes over a-b'. */
static bool g_hy4_kshare = false;   /* the second pass: hy4s_attention reads the cache and writes no key row */
/* HY4_HEAD_SKIP (llms 12-10, Astra's item 3; off unless set): the serve's prompt feed skips the vocabulary product of every chunk before the request's last -- the
 * feed reads only the last chunk's logits; each chunk's hnext (the draft block's states) is still made. Exit line 'hy4 head skip: N chunk products skipped'. */
static bool g_hy4_skip_head = false;
static uint64_t g_hy4_head_skips = 0;
static void hy4_head_skip_report(void) { fprintf(stderr, "hy4 head skip: %llu chunk products skipped\n", (unsigned long long)g_hy4_head_skips); }
static int hy4_head_skip_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("HY4_HEAD_SKIP"); v = e && atoi(e) != 0; if (v) atexit(hy4_head_skip_report); } return v; }
static struct { int state; uint32_t a, b, r; ds4_gpu_tensor *ga[DS4_MAX_LAYER], *gf[DS4_MAX_LAYER], *la[DS4_MAX_LAYER], *lb[DS4_MAX_LAYER], *lt; uint32_t in[DS4_MAX_LAYER]; uint64_t passes; } g_loop;
static void hy4_loop_report(void) { if (g_loop.state == 1) fprintf(stderr, "hy4 loop: %llu second passes over %u-%u\n", (unsigned long long)g_loop.passes, g_loop.a, g_loop.b); }
static bool hy4_loop_load(uint32_t C, uint32_t NL) {
    if (g_loop.state) return g_loop.state == 1;
    g_loop.state = 2;
    const char *path = getenv("HY4_LOOP_FILE");
    if (!path || !*path) return false;
    FILE *f = fopen(path, "rb"); char mg[8]; uint32_t hd[4];
    bool good = f && fread(mg, 1, 8, f) == 8 && memcmp(mg, "HY4LOOP1", 8) == 0 && fread(hd, 4, 4, f) == 4 && hd[2] == DS4_N_EMBD && hd[0] <= hd[1] && hd[1] == NL - 1 && hd[3] >= 1 && hd[3] <= 32;
    const uint32_t E = DS4_N_EMBD;
    if (good) { g_loop.a = hd[0]; g_loop.b = hd[1]; g_loop.r = hd[3]; }
    for (uint32_t il = g_loop.a; good && il <= g_loop.b; il++) {
        float *ga = malloc((uint64_t)E * 4), *gf = malloc((uint64_t)E * 4); uint32_t in = 0;
        good = ga && gf && fread(ga, 4, E, f) == E && fread(gf, 4, E, f) == E && fread(&in, 4, 1, f) == 1 && in > 0 && in <= 65536;
        float *ra = good ? malloc((uint64_t)in * g_loop.r * 4) : NULL, *wb = good ? malloc((uint64_t)E * g_loop.r * 4) : NULL;
        good = good && ra && wb && fread(ra, 4, (size_t)in * g_loop.r, f) == (size_t)in * g_loop.r && fread(wb, 4, (size_t)E * g_loop.r, f) == (size_t)E * g_loop.r;
        if (good) {
            g_loop.ga[il] = ds4_gpu_tensor_alloc((uint64_t)E * 4); g_loop.gf[il] = ds4_gpu_tensor_alloc((uint64_t)E * 4);
            g_loop.la[il] = ds4_gpu_tensor_alloc((uint64_t)in * g_loop.r * 4); g_loop.lb[il] = ds4_gpu_tensor_alloc((uint64_t)E * g_loop.r * 4); g_loop.in[il] = in;
            good = g_loop.ga[il] && g_loop.gf[il] && g_loop.la[il] && g_loop.lb[il] && ds4_gpu_tensor_write(g_loop.ga[il], 0, ga, (uint64_t)E * 4) &&
                   ds4_gpu_tensor_write(g_loop.gf[il], 0, gf, (uint64_t)E * 4) && ds4_gpu_tensor_write(g_loop.la[il], 0, ra, (uint64_t)in * g_loop.r * 4) &&
                   ds4_gpu_tensor_write(g_loop.lb[il], 0, wb, (uint64_t)E * g_loop.r * 4);
        }
        free(ga); free(gf); free(ra); free(wb);
    }
    if (f) fclose(f);
    if (good) { g_loop.lt = ds4_gpu_tensor_alloc((uint64_t)C * g_loop.r * 4); good = g_loop.lt != NULL; }
    fprintf(stderr, "hy4 loop: %s %s -- second pass over %u-%u, adapter rank %u\n", good ? "LOADED" : "NOT LOADED", path, g_loop.a, g_loop.b, g_loop.r);
    if (good) { g_loop.state = 1; atexit(hy4_loop_report); }
    return good;
}
static void hy4_glue_report(void) {
    fprintf(stderr, "hy4 glue fuse: %llu HC pre steps in three dispatches, %llu residual adds fused with their norm, %llu HC pre steps in two, %llu post norms fused with the expand, %llu router selects with their cut\n",
            (unsigned long long)g_hy4_glue_pre3, (unsigned long long)g_hy4_glue_addnorm, (unsigned long long)g_hy4_glue_pre4, (unsigned long long)g_hy4_glue_normexp, (unsigned long long)g_hy4_glue_rsc);
}
static uint32_t hy4_glue_fuse(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("HY4_GLUE_FUSE"); v = e ? atoi(e) : 0; if (v < 0) v = 0;
        if (v) { fprintf(stderr, "hy4 glue fuse: bits %d (1: the HC pre step in three dispatches; 2: residual add + RMS norm in one; 4: the HC pre step in two; 8: post norm + expand in one; 16: the router's select + cut in one)\n", v); atexit(hy4_glue_report); }
    }
    return (uint32_t)v;
}
static bool hy4s_attention(hy4_spec_ctx *s, uint32_t il, uint32_t p0, uint32_t n, bool win, bool idx, bool konly) {
    ds4_model *m = s->m;
    const ds4_layer_weights *l = &s->w->layer[il];
    const uint32_t E = DS4_N_EMBD, QR = DS4_N_LORA_Q, KVL = DS4_N_KV_LORA, KD = DS4_N_KV_LORA + DS4_N_ROT, HK = DS4_N_KEY_MLA,
                   NOPE = HK - DS4_N_ROT, HV = DS4_N_VALUE_MLA, NROT = DS4_N_ROT, IH = DS4_N_INDEXER_HEAD, IN = DS4_N_INDEXER_HEAD_DIM,
                   KP = g_hy4.kpool, NSWA = DS4_N_SWA, NT = s->NT, NH = hy4s_heads(il);
    const uint32_t idx_top = DS4_N_INDEXER_TOP_K / KP > 0 ? DS4_N_INDEXER_TOP_K / KP - 1 : 0;
    const float ext0 = 0.0f, fs1 = 1.0f, af1 = 1.0f, base = win ? g_hy4.rope_freq_base_window : g_ds4_shape.rope_freq_base;
    bool ok = true;
    bool sel_any = false;
    uint32_t max_rows = 0;
    for (uint32_t t = 0; t < n; t++) {
        const uint32_t p = p0 + t, g_cur = p / KP;
        if (idx && g_cur > idx_top) { s->rn[t] = (int32_t)(idx_top * KP + (p - g_cur * KP + 1)); sel_any = true; }
        else s->rn[t] = (int32_t)(p + 1);
        if ((uint32_t)s->rn[t] > max_rows) max_rows = (uint32_t)s->rn[t];
    }
    if (sel_any) HY4_STEP(ds4_gpu_tensor_write(s->irows_n, 0, s->rn, (uint64_t)n * 4), "spec row counts");
    if (p0 + n > max_rows) max_rows = p0 + n;
    if (!konly) HY4_STEP(hy4_mm_n(s->qa, m, l->attn_q_a, l->attn_q_a->abs_offset, E, QR, s->nrm, n), "spec q_a");
    if (!konly) HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->qr, s->qa, m->map, m->size, l->attn_q_a_norm->abs_offset, QR, n, DS4_RMS_EPS), "spec q_a norm");
    if (!g_hy4_kshare) HY4_STEP(hy4_mm_n(s->kvc, m, l->attn_kv_a_mqa, l->attn_kv_a_mqa->abs_offset, E, KD, s->nrm, n), "spec kv_a");
    if (!g_hy4_kshare) HY4_STEP(ds4_gpu_glm_kv_lora_rms_norm_tensor(s->kvn, s->kvc, m->map, m->size, l->attn_kv_a_norm->abs_offset, n, KD, KVL, DS4_RMS_EPS), "spec kv norm");
    if (!konly) HY4_STEP(hy4_mm_n(s->qh, m, l->attn_q_b, l->attn_q_b->abs_offset, QR, NH * HK, s->qr, n), "spec q_b");
    /* HY4_WIN_DECOMP (llms 12-08, apply_windecomp.py): this pass in the decompressed form (1), or both forms with the absorbed one kept (2) */
    const int wdm = hy4_wd_mode();
    const bool wd = wdm > 0 && win && !konly && !g_hy4_kshare && hy4_wd_fapf() > 0 && n >= (uint32_t)hy4_wd_fapf() && n >= (uint32_t)hy4_wd_min() && HK == 256u && HV == 256u && NH <= 64u &&
                    l->attn_k_b->type == DS4_TENSOR_Q8_0 && hy4_is_u8(m, l->attn_k_b->abs_offset) && l->attn_v_b->type == DS4_TENSOR_Q8_0 &&
                    hy4_is_u8(m, l->attn_v_b->abs_offset);
    const bool wd_skip = wd && wdm == 1;
    /* the per-head products on the Q8U8 matrix kernel when the file carries them in the U8 layout (HY4_Q8U8_LIST names attn_k_b / attn_v_b) */
    if (konly || wd_skip) { }
    else if (l->attn_k_b->type == DS4_TENSOR_Q8_0 && hy4_is_u8(m, l->attn_k_b->abs_offset))
        HY4_STEP(ds4_gpu_hy4_q8u8_heads_tensor(s->qabs, KD, NH * KD, s->qh, HK, NH * HK, m->map, m->size, l->attn_k_b->abs_offset, KVL, NOPE, NH, n), "spec k_b (u8)");
    else
    HY4_STEP(ds4_gpu_hy4_heads_mv_rows_tensor(s->qabs, KD, NH * KD, s->qh, HK, NH * HK, m->map, m->size, l->attn_k_b->abs_offset, l->attn_k_b->type,
                                              KVL, NOPE, NH, n), "spec k_b");
    if (!konly && !wd_skip) HY4_STEP(ds4_gpu_hy4_qrot_rows_tensor(s->qabs, s->qh, NH, HK, NOPE, KD, KVL, NROT, p0, base, NH * HK, NH * KD, n), "spec q rope");
    if (wd) HY4_STEP(ds4_gpu_hy4_qrot_rows_tensor(s->qh, s->qh, NH, HK, NOPE, HK, NOPE, NROT, p0, base, NH * HK, NH * HK, n), "spec q rope (decompressed form)");
    /* the chunk's cache rows in one dispatch (llms 12-08); HY4_KROW_LOOP=1 is the per-row copies (2 n blits a layer) */
    static int krloop = -1;
    if (krloop < 0) { const char *v = getenv("HY4_KROW_LOOP"); krloop = v && atoi(v) != 0; }
    if (g_hy4_kshare) { }
    else if (!krloop) HY4_STEP(ds4_gpu_hy4_krow_rows_tensor(s->krow, s->kvn, s->kvc, KVL, KD, n) != 0, "spec k rows");
    else for (uint32_t t = 0; ok && t < n; t++) {
        HY4_STEP(ds4_gpu_tensor_copy_compute(s->krow, (uint64_t)t * KD * 4, s->kvn, (uint64_t)t * KVL * 4, (uint64_t)KVL * 4), "spec k lat");
        HY4_STEP(ds4_gpu_tensor_copy_compute(s->krow, ((uint64_t)t * KD + KVL) * 4, s->kvc, ((uint64_t)t * KD + KVL) * 4, (uint64_t)NROT * 4), "spec k rot");
    }
    if (!g_hy4_kshare) HY4_STEP(ds4_gpu_rope_tail_tensor(s->krow, n, 1, KD, NROT, p0, g_ds4_shape.rope_orig_ctx, false, base, fs1, ext0, af1, 32.0f, 1.0f), "spec k rope");
    const bool kring = win && s->kcap[il] < s->NT;
    if (kring && !g_hy4_kshare) HY4_STEP(hy4s_kvring_fit(s, il, p0, n, KD), "spec kv ring fit");
    const uint32_t kb = kring ? s->kbase[il] : 0u;
    if (!g_hy4_kshare) HY4_STEP(ds4_gpu_tensor_copy_compute(s->kcache[il], (uint64_t)(p0 - kb) * KD * 4, s->krow, 0, (uint64_t)n * KD * 4), "spec k store");
    if (s->kc16[il] && !g_hy4_kshare) HY4_STEP(ds4_gpu_hy4_f16_rows_tensor(s->kc16[il], (uint64_t)(p0 - kb) * KD * 2, s->krow, 0, (uint64_t)n * KD), "spec k store f16");
    const ds4_gpu_tensor *rowsT = NULL;
    if (idx) {
        if (!g_hy4_kshare) {   /* HY4_LOOP_FILE: the second pass writes no indexer key, value or pool row */
        ds4_gpu_tensor *vrows = HY4S_VIEW(s, s->ivals[il], (uint64_t)p0 * IN * 4, (uint64_t)n * IN * 4);
        ds4_gpu_tensor *grows = HY4S_VIEW(s, s->igates[il], (uint64_t)p0 * IN * 4, (uint64_t)n * IN * 4);
        HY4_STEP(vrows && grows, "spec indexer views");
        HY4_STEP(hy4_mm_n(s->ik, m, l->indexer_attn_k, l->indexer_attn_k->abs_offset, E, IN, s->nrm, n), "spec indexer k");
        HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->ikn, s->ik, m->map, m->size, l->indexer_k_norm->abs_offset, IN, n, DS4_RMS_EPS), "spec indexer k norm");
        HY4_STEP(hy4_mm_n(vrows, m, l->hy4_indexer_compressor_value, l->hy4_indexer_compressor_value->abs_offset, IN, IN, s->ikn, n), "spec indexer value");
        HY4_STEP(hy4_mm_n(grows, m, l->indexer_compressor_gate, l->indexer_compressor_gate->abs_offset, IN, IN, s->ikn, n), "spec indexer gate");
        const uint32_t kpg0 = p0 / KP, kpng = (p0 + n) / KP - p0 / KP;
        if (kpng >= 2 && hy4_kprows_on() && n >= hy4_rowsb_min()) {
            /* HY4_KPOOL_ROWS (apply_ngrows.py): the groups kpg0 .. kpg0 + kpng - 1 this pass completes, pooled and roped in one dispatch each */
            ds4_gpu_tensor *pall = HY4S_VIEW(s, s->ipool[il], (uint64_t)kpg0 * IN * 4, (uint64_t)kpng * IN * 4);
            HY4_STEP(pall != NULL, "spec pool rows view");
            HY4_STEP(ds4_gpu_hy4_kpool_rows_tensor(pall, s->ivals[il], s->igates[il], m->map, m->size, l->indexer_compressor_ape->abs_offset,
                                                   l->indexer_compressor_norm->abs_offset, IN, KP, kpg0 * KP, kpng, DS4_RMS_EPS), "spec kpool (rows)");
            HY4_STEP(ds4_gpu_hy4_rope_tail_step_tensor(pall, kpng, 1, IN, NROT, kpg0 * KP, KP, g_ds4_shape.rope_orig_ctx, false, base, fs1, ext0, af1,
                                                       32.0f, 1.0f), "spec pool rope (rows)");
            g_hy4_kpr_batches++; g_hy4_kpr_groups += kpng;
        }
        else
        for (uint32_t t = 0; ok && t < n; t++) {
            const uint32_t p = p0 + t;
            if (p % KP != KP - 1) continue;
            const uint32_t g = p / KP;
            ds4_gpu_tensor *prow = HY4S_VIEW(s, s->ipool[il], (uint64_t)g * IN * 4, (uint64_t)IN * 4);
            HY4_STEP(prow != NULL, "spec pool view");
            HY4_STEP(ds4_gpu_hy4_kpool_tensor(prow, s->ivals[il], s->igates[il], m->map, m->size, l->indexer_compressor_ape->abs_offset,
                                              l->indexer_compressor_norm->abs_offset, IN, KP, g * KP, DS4_RMS_EPS), "spec kpool");
            HY4_STEP(ds4_gpu_rope_tail_tensor(prow, 1, 1, IN, NROT, g * KP, g_ds4_shape.rope_orig_ctx, false, base, fs1, ext0, af1, 32.0f, 1.0f), "spec pool rope");
        }
        }
        if (sel_any && !konly) {
            HY4_STEP(hy4_mm_n(s->iq, m, l->indexer_attn_q_b, l->indexer_attn_q_b->abs_offset, QR, IH * IN, s->qr, n), "spec indexer q");
            HY4_STEP(ds4_gpu_rope_tail_tensor(s->iq, n, IH, IN, NROT, p0, g_ds4_shape.rope_orig_ctx, false, base, fs1, ext0, af1, 32.0f, 1.0f), "spec indexer q rope");
            HY4_STEP(hy4_mm_n(s->iw, m, l->indexer_proj, l->indexer_proj->abs_offset, E, IH, s->nrm, n), "spec indexer weights");
            /* HY4_IDX_BATCH (llms 12-08, default 1): every row of the pass selected at once when every row holds more than 512 groups (the causal top-k's
             * floor: positions from 2,052); each step computes a row as the one-row path does, so decode, verify and prefill select alike */
            static int ixb = -1, ixc = 0, ixk = 0;
            if (ixb < 0) {
                const char *v = getenv("HY4_IDX_BATCH");
                ixb = v ? atoi(v) != 0 : 1;
                v = getenv("HY4_IDX_CHECK"); ixc = v && atoi(v) != 0;
                v = getenv("HY4_IDX_CANARY"); ixk = v && atoi(v) != 0;
                atexit(hy4_idxb_report);
                fprintf(stderr, "hy4 idx: batched %d, check %d, canary %d\n", ixb, ixc, ixk);
            }
            const uint32_t g_first = p0 / KP, g_lastb = (p0 + n - 1) / KP;
            /* HY4_IDX_SPLIT=1 (llms 12-08, apply_idxsplit.py; off unless set): a pass whose first row holds 512 or fewer groups (the chunk holding position
             * 2,048) batches its rows from the first one holding 513 (t_b); the rows before it keep the one-row path */
            static int ixs = -1;
            if (ixs < 0) { const char *v = getenv("HY4_IDX_SPLIT"); ixs = v && atoi(v) != 0; if (ixs) fprintf(stderr, "hy4 idx: a pass straddling the selection's start batches its selecting rows\n"); }
            uint32_t t_b = 0;
            bool batched = ixb && g_first > 512u && g_first > idx_top;
            if (!batched && ixb && ixs && g_lastb > 512u) { t_b = 513u * KP > p0 ? 513u * KP - p0 : 0u; batched = t_b < n; }
            if (batched) {
                g_idxb_calls++;
                const uint32_t nb_ = n - t_b, pb_ = p0 + t_b;
                ds4_gpu_tensor *iqb = t_b ? HY4S_VIEW(s, s->iq, (uint64_t)t_b * IH * IN * 4, (uint64_t)nb_ * IH * IN * 4) : s->iq;
                ds4_gpu_tensor *iwb = t_b ? HY4S_VIEW(s, s->iw, (uint64_t)t_b * IH * 4, (uint64_t)nb_ * IH * 4) : s->iw;
                ds4_gpu_tensor *irb = t_b ? HY4S_VIEW(s, s->irows, (uint64_t)t_b * NT * 4, (uint64_t)nb_ * NT * 4) : s->irows;
                HY4_STEP(iqb && iwb && irb, "spec indexer split views");
                HY4_STEP(ds4_gpu_hy4_indexer_scores_rows_tensor(s->iscore_n, iqb, iwb, s->ipool[il], g_lastb, IH, IN, nb_, 1.0f / sqrtf((float)(IN * IH))),
                         "spec indexer scores (n)");
                HY4_STEP(ds4_gpu_hy4_indexer_topk_causal_tensor(s->ichosen_n, s->iscore_n, g_lastb, nb_, idx_top, ixk ? pb_ : pb_ - 1u, KP), "spec indexer top-k (n)");
                HY4_STEP(ds4_gpu_hy4_group_rows_n_tensor(irb, s->ichosen_n, KP, pb_, idx_top, idx_top, NT, nb_), "spec indexer rows (n)");
                HY4_STEP(!ixc || s->irows_chk != NULL, "spec idx check buffer");
            }
            for (uint32_t t = 0; ok && t < n; t++) {
                const bool tb_ = batched && t >= t_b;
                if (tb_ && !ixc) break;
                const uint32_t p = p0 + t, g_cur = p / KP;
                ds4_gpu_tensor *rl = HY4S_VIEW(s, tb_ ? s->irows_chk : s->irows, (uint64_t)t * NT * 4, (uint64_t)NT * 4);
                HY4_STEP(rl != NULL, "spec list view");
                if (g_cur > idx_top) {
                    ds4_gpu_tensor *iqt = HY4S_VIEW(s, s->iq, (uint64_t)t * IH * IN * 4, (uint64_t)IH * IN * 4);
                    ds4_gpu_tensor *iwt = HY4S_VIEW(s, s->iw, (uint64_t)t * IH * 4, (uint64_t)IH * 4);
                    HY4_STEP(iqt && iwt, "spec indexer row views");
                    HY4_STEP(ds4_gpu_indexer_score_one_tensor(s->iscore, iqt, iwt, s->ipool[il], g_cur, IH, IN, 1.0f / sqrtf((float)(IN * IH))), "spec indexer scores");
                    HY4_STEP(ds4_gpu_indexer_topk_tensor(s->ichosen, s->iscore, g_cur, 1, idx_top), "spec indexer top-k");
                    HY4_STEP(ds4_gpu_hy4_group_rows_tensor(rl, s->ichosen, g_cur, KP, p, idx_top), "spec indexer rows");
                } else if (g_cur > 0) {
                    HY4_STEP(ds4_gpu_hy4_group_rows_tensor(rl, s->iiota, g_cur, KP, p, g_cur), "spec indexer all rows");
                } else {
                    HY4_STEP(ds4_gpu_tensor_copy_compute(rl, 0, s->iiota, 0, (uint64_t)(p + 1) * 4), "spec indexer first rows");
                }
            }
            if (ok && batched && ixc) {   /* HY4_IDX_CHECK: both lists of every row, compared over its attended entries; the per-row lists are kept */
                HY4_STEP(ds4_gpu_end_commands() != 0, "spec idx check end");
                int32_t *ra = malloc((uint64_t)NT * 4), *rb = malloc((uint64_t)NT * 4);
                HY4_STEP(ra != NULL && rb != NULL, "spec idx check host");
                for (uint32_t t = t_b; ok && t < n; t++) {
                    const uint64_t cnt = (uint64_t)(uint32_t)s->rn[t];
                    HY4_STEP(ds4_gpu_tensor_read(s->irows, (uint64_t)t * NT * 4, ra, cnt * 4) != 0, "spec idx check read (batched)");
                    HY4_STEP(ds4_gpu_tensor_read(s->irows_chk, (uint64_t)t * NT * 4, rb, cnt * 4) != 0, "spec idx check read (per row)");
                    if (!ok) break;
                    g_idxc_rows++;
                    if (memcmp(ra, rb, cnt * 4) != 0) {
                        if (g_idxc_diff < 5) fprintf(stderr, "hy4 idx check: layer %u position %u differs\n", il, p0 + t);
                        g_idxc_diff++;
                    }
                }
                free(ra); free(rb);
                g_idxc_calls++;
                HY4_STEP(ds4_gpu_begin_commands(), "spec idx check begin");
                HY4_STEP(ds4_gpu_tensor_copy_compute(s->irows, (uint64_t)t_b * NT * 4, s->irows_chk, (uint64_t)t_b * NT * 4, (uint64_t)(n - t_b) * NT * 4), "spec idx check keep");
            }
            rowsT = s->irows;
        }
    }
    if (konly) return ok;
    if (wd_skip) HY4_STEP(hy4_wd_attn(s, l, il, p0, n, kb, NH, s->kqv), "spec attention (decompressed)");
    if (!wd_skip) {
    /* HY4_FA_PREFILL=R (llms 12-08, off unless set): passes of R or more rows take ds4's tiled FlashAttention (F16 keys, a mask from the window, the causal
     * range or the indexer's lists; ds4_gpu_hy4_fa_prefill_tensor) instead of the decode-shaped split kernel -- prefill chunks (a verify has at most 8 rows) */
    static int fapf = -1;
    if (fapf < 0) { const char *v = getenv("HY4_FA_PREFILL"); fapf = v ? atoi(v) : 0; if (fapf > 0) fprintf(stderr, "hy4 fa: prefill FlashAttention from %d rows\n", fapf); }
    static int sphrpf = -1;
    if (sphrpf < 0) { const char *v = getenv("HY4_SPHR_PF"); sphrpf = v && atoi(v) != 0; if (sphrpf) fprintf(stderr, "hy4 sphr: the indexed layers' prefill attention over each row's list\n"); }
    if (sphrpf && fapf > 0 && n >= (uint32_t)fapf && rowsT && (NH % 8u) == 0)
        HY4_STEP(ds4_gpu_hy4_sphr_tensor(s->lat, s->qabs, s->kcache[il], m->map, m->size, l->attn_sinks->abs_offset, NH, rowsT, s->irows_n, NT,
                                         NH * KD, NH * KVL, 1.0f / sqrtf((float)HK), n, kb == 0u ? p0 + n : 0u), "spec attention (sparse)");
    else if (fapf > 0 && n >= (uint32_t)fapf)
        HY4_STEP(ds4_gpu_hy4_fa_prefill16(win ? s->kc16[il] : NULL, s->lat, s->qabs, s->kcache[il], m->map, m->size, l->attn_sinks->abs_offset, NH, KD, KVL, p0 - kb, win ? NSWA : 0,
                                               1.0f / sqrtf((float)HK), rowsT, rowsT ? s->irows_n : NULL, NT, NH * KD, NH * KVL, n), "spec attention (FA)");
    else if (hy4_favec_rows() > 0 && win && !rowsT && n <= (uint32_t)hy4_favec_rows() && !hy4_favec_check())
        HY4_STEP(ds4_gpu_hy4_fa_prefill16(win ? s->kc16[il] : NULL, s->lat, s->qabs, s->kcache[il], m->map, m->size, l->attn_sinks->abs_offset, NH, KD, KVL, p0 - kb, NSWA,
                                               1.0f / sqrtf((float)HK), NULL, NULL, NT, NH * KD, NH * KVL, n), "spec attention (vec FA)");
    else if (hy4_favec_rows() > 0 && win && !rowsT && n <= (uint32_t)hy4_favec_rows()) {   /* HY4_FA_VEC_CHECK: both, the run on the split kernel's */
        static ds4_gpu_tensor *fvl2 = NULL;
        if (!fvl2) fvl2 = ds4_gpu_tensor_alloc((uint64_t)16u * 64u * KVL * 4u);
        HY4_STEP(fvl2 != NULL && NH <= 64u, "spec vec FA check buffer");
        HY4_STEP(ds4_gpu_hy4_fa_prefill_tensor(fvl2, s->qabs, s->kcache[il], m->map, m->size, l->attn_sinks->abs_offset, NH, KD, KVL, p0 - kb, NSWA,
                                               1.0f / sqrtf((float)HK), NULL, NULL, NT, NH * KD, NH * KVL, n), "spec attention (vec FA, check)");
        HY4_STEP(ds4_gpu_hy4_fd_tensor(s->lat, s->qabs, s->kcache[il], m->map, m->size, l->attn_sinks->abs_offset, NH, KD, KVL, p0 - kb,
                                       NSWA, 1.0f / sqrtf((float)HK), NULL, NULL, 0, NT, NH * KD, NH * KVL, n, max_rows - kb), "spec attention (vec check reference)");
        HY4_STEP(ds4_gpu_end_commands() != 0, "spec vec check end");
        const uint64_t cnt = (uint64_t)n * NH * KVL;
        float *fa = malloc(cnt * 4), *fr = malloc(cnt * 4);
        HY4_STEP(fa && fr && ds4_gpu_tensor_read(fvl2, 0, fa, cnt * 4) && ds4_gpu_tensor_read(s->lat, 0, fr, cnt * 4), "spec vec check read");
        if (ok) {
            double md = 0, mr = 0, sd = 0, sr = 0;
            for (uint64_t i = 0; i < cnt; i++) { const double d = (double)fa[i] - (double)fr[i], r = fr[i]; if (fabs(d) > md) md = fabs(d); if (fabs(r) > mr) mr = fabs(r); sd += d * d; sr += r * r; }
            g_fvck_calls++; g_fvck_sd += sd; g_fvck_sr += sr; if (md / (mr > 0 ? mr : 1) > g_fvck_mrel) g_fvck_mrel = md / (mr > 0 ? mr : 1);
        }
        free(fa); free(fr);
        HY4_STEP(ds4_gpu_begin_commands(), "spec vec check begin");
    }
    else if (hy4_fa2pg_on() && rowsT && NH == 32u && n <= 16u)
        HY4_STEP(ds4_gpu_hy4_fa2pg_tensor(s->lat, s->qabs, s->kcache[il], m->map, m->size, l->attn_sinks->abs_offset, NH, rowsT, s->irows_n, NT, NH * KD, NH * KVL,
                                          1.0f / sqrtf((float)HK), DS4_N_INDEXER_TOP_K + 64u, n), "spec attention (two-pass, gathered)");
    else if (hy4_fa2p_on() && rowsT && NH == 32u && s->kc16[il] && n <= 16u)
        HY4_STEP(ds4_gpu_hy4_fa2p_tensor(s->lat, s->qabs, s->kc16[il], m->map, m->size, l->attn_sinks->abs_offset, NH, rowsT, s->irows_n, NT, NH * KD, NH * KVL,
                                         1.0f / sqrtf((float)HK), DS4_N_INDEXER_TOP_K + 64u, n), "spec attention (two-pass)");
    else
    HY4_STEP(ds4_gpu_hy4_fd_tensor(s->lat, s->qabs, s->kcache[il], m->map, m->size, l->attn_sinks->abs_offset, NH, KD, KVL, p0 - kb,
                                   win ? NSWA : 0, 1.0f / sqrtf((float)HK), rowsT, rowsT ? s->irows_n : NULL, 0, NT,
                                   NH * KD, NH * KVL, n, max_rows - kb), "spec attention");
    if (l->attn_v_b->type == DS4_TENSOR_Q8_0 && hy4_is_u8(m, l->attn_v_b->abs_offset))
        HY4_STEP(ds4_gpu_hy4_q8u8_heads_tensor(s->kqv, HV, NH * HV, s->lat, KVL, NH * KVL, m->map, m->size, l->attn_v_b->abs_offset, HV, KVL, NH, n), "spec v_b (u8)");
    else
    HY4_STEP(ds4_gpu_hy4_heads_mv_rows_tensor(s->kqv, HV, NH * HV, s->lat, KVL, NH * KVL, m->map, m->size, l->attn_v_b->abs_offset, l->attn_v_b->type,
                                              HV, KVL, NH, n), "spec v_b");
    }
    if (wd && !wd_skip) {
        if (!g_wd_k2) g_wd_k2 = ds4_gpu_tensor_alloc((uint64_t)1024u * 64u * HV * 4u);
        HY4_STEP(g_wd_k2 != NULL && n <= 1024u, "wd check buffer");
        HY4_STEP(hy4_wd_attn(s, l, il, p0, n, kb, NH, g_wd_k2), "spec attention (decompressed, check)");
        HY4_STEP(hy4_wd_check(s->kqv, g_wd_k2, n, NH), "spec decompressed check");
    }
    HY4_STEP(hy4_mm_n(s->gate, m, l->hy4_attn_gate, l->hy4_attn_gate->abs_offset, E, NH * HV, s->nrm, n), "spec gate");
    HY4_STEP(ds4_gpu_hy4_sigmoid_mul_tensor(s->kqv, s->gate, n * NH * HV), "spec gating");
    HY4_STEP(hy4_mm_n(s->ao, m, l->attn_output, l->attn_output->abs_offset, NH * HV, E, s->kqv, n), "spec attn output");
    /* the act adapter (HY4V_LORA): ao += scale B (A kqv); HY4_LORA_CHECK=1 compares the first call's two products with a host computation in double */
    if (s->lora_a[il]) HY4_STEP(s->lora_in[il] == NH * HV, "the act adapter's input width is not this layer's heads x value width");
    if (ok && s->lora_a[il]) {
        static int lchk = -1;
        if (lchk < 0) { const char *v = getenv("HY4_LORA_CHECK"); lchk = v && atoi(v) != 0; }
        float *xo = NULL, *a0 = NULL;
        if (lchk == 1 && ok) {
            xo = malloc((uint64_t)n * NH * HV * 4); a0 = malloc((uint64_t)n * E * 4);
            HY4_STEP(ds4_gpu_end_commands(), "lora check end 1");
            ok = ok && xo && a0 && ds4_gpu_tensor_read(s->kqv, 0, xo, (uint64_t)n * NH * HV * 4) && ds4_gpu_tensor_read(s->ao, 0, a0, (uint64_t)n * E * 4);
            HY4_STEP(ds4_gpu_begin_commands(), "lora check begin 1");
        }
        ds4_gpu_tensor *la_ = s->lora_a[il], *lb_ = s->lora_b[il]; float ls_ = s->lora_scale;
        if (s->lora2_a[il]) {
            if (il == s->lora_first) { s->lora_pick = hy4_lora_switch_read(); g_hy4_lora_passes[s->lora_pick]++; }
            if (s->lora_pick) { la_ = s->lora2_a[il]; lb_ = s->lora2_b[il]; ls_ = s->lora2_scale; }
        }
        HY4_STEP(ds4_gpu_hy4_f32_splitk_buf_tensor(s->lt, s->kqv, la_, NH * HV, s->lora_r, n), "spec lora A");
        HY4_STEP(ds4_gpu_hy4_lora_up_tensor(s->ao, s->lt, lb_, s->lora_r, E, n, ls_), "spec lora B");
        if (lchk == 1 && ok && xo && a0) {
            const uint32_t r = s->lora_r, in = NH * HV;
            float *tg = malloc((uint64_t)n * r * 4), *a1 = malloc((uint64_t)n * E * 4);
            HY4_STEP(ds4_gpu_end_commands(), "lora check end 2");
            ok = ok && tg && a1 && ds4_gpu_tensor_read(s->lt, 0, tg, (uint64_t)n * r * 4) && ds4_gpu_tensor_read(s->ao, 0, a1, (uint64_t)n * E * 4);
            HY4_STEP(ds4_gpu_begin_commands(), "lora check begin 2");
            double et = 0, mt = 0, ed = 0, md = 0;
            for (uint32_t t = 0; ok && t < n; t++) {
                double tt[32];
                for (uint32_t q = 0; q < r; q++) {
                    double acc = 0;
                    for (uint32_t i = 0; i < in; i++) acc += (double)s->lora_ha[il][(uint64_t)q * in + i] * xo[(uint64_t)t * in + i];
                    tt[q] = acc;
                    et = fmax(et, fabs(acc - tg[t * r + q])); mt = fmax(mt, fabs(acc));
                }
                for (uint32_t o = 0; o < E; o++) {
                    double d = 0;
                    for (uint32_t q = 0; q < r; q++) d += (double)s->lora_hb[il][(uint64_t)o * r + q] * tt[q];
                    d *= s->lora_scale;
                    ed = fmax(ed, fabs(d - ((double)a1[(uint64_t)t * E + o] - a0[(uint64_t)t * E + o]))); md = fmax(md, fabs(d));
                }
            }
            fprintf(stderr, "hy4 lora check: layer %u, %u rows: A x max |err| %.3e of max %.3e; the added delta max |err| %.3e of max %.3e\n", il, n, et, mt, ed, md);
            free(tg); free(a1);
            lchk = 2;
        }
        free(xo); free(a0);
    }
    if (!g_hy4_defer_post) HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->aout, s->ao, m->map, m->size, l->hy4_post_attn_norm->abs_offset, E, n, DS4_RMS_EPS), "spec post-attn norm");
    return ok;
}

/* the FFN of layer il on n rows: s->nrm -> s->fo (post-ffn-normed) */
/* THE SERVING DEFAULT's EXPERT CUT (llms 12-08; work/20261207_libllama's reconstruction of the default library, 128 of 128 rows bit-identical):
 * HY4_NEXP_TRUNC (default 1) -- a trunk layer (il < 42) cut to K < 16 experts selects all 16, normalizes over 16 and keeps the first K with their full-count
 * weights (the draft block renormalizes over its own K); NEON_DEC_EXP_THR_L / NEON_PF_EXP_THR_L ("A-B:tau", the default 1-40:0.030 / 1-40:0.045; passes
 * under / from 16 rows; HY4_THR_MIN_ROWS, default 1, the smallest pass they apply to) -- a kept slot whose weight is not above tau x the weight scale is
 * dropped (id -1, weight 0, no renormalization). ds4's GLM router alone selected K and renormalized over K: another model at every cut layer
 * (hy4_dslora_job: 0.904 argmax agreement with the serving engine at the cut widths against 0.946 at full width). */
static bool hy4_trunc_on(void) {
    static int t = -1;
    if (t < 0) { const char *v = getenv("HY4_NEXP_TRUNC"); t = v && *v ? atoi(v) != 0 : 1; }
    return t != 0;
}
static float hy4_tau(uint32_t il, uint32_t n) {
    static float tl[2][DS4_MAX_LAYER];
    static int parsed = 0, min_rows = 1;
    if (!parsed) {
        parsed = 1;
        { const char *v = getenv("HY4_THR_MIN_ROWS"); if (v && *v) min_rows = atoi(v); }
        for (int which = 0; which < 2; which++) {
            const char *e = getenv(which ? "NEON_PF_EXP_THR_L" : "NEON_DEC_EXP_THR_L");
            for (uint32_t i = 0; i < DS4_MAX_LAYER; i++) tl[which][i] = 0.0f;
            const char *p = e;
            while (p && *p) {
                char *q;
                long a = strtol(p, &q, 10), b = a;
                if (q == p) break;
                p = q;
                if (*p == '-') { p++; b = strtol(p, &q, 10); if (q == p) break; p = q; }
                if (*p != ':') break;
                p++;
                const float t = strtof(p, &q);
                if (q == p) break;
                p = q;
                for (long i = a; i <= b; i++) if (i >= 0 && i < DS4_MAX_LAYER) tl[which][i] = t;
                if (*p == ',') p++;
            }
        }
        fprintf(stderr, "hy4 cut: truncation %s, tau dec at layer 1 %.3f / 40 %.3f, pf %.3f / %.3f, from %d rows\n", hy4_trunc_on() ? "on" : "off",
                (double)tl[0][1], (double)tl[0][40], (double)tl[1][1], (double)tl[1][40], min_rows);
    }
    if ((int)n < min_rows || il >= DS4_MAX_LAYER) return 0.0f;
    return tl[n < 16 ? 0 : 1][il];
}

/* Preserve router IDs, ordering, scale bytes and the GPU reduction. A
 * single fence publishes the IDs and retires the previous reader. The
 * original expert ID is the slot, so duplicates cost one copy per batch. */
static size_t hy4_bank_slot(unsigned b, uint64_t off, size_t stride, size_t page) {
    /* Keep the file offset within each page unchanged. The extra page
     * isolates the two partial edges from the next projection. */
    return b * (HY4_STREAM_NE * stride + page) + off % page;
}

static bool hy4_fill_experts(uint8_t *dst, int fd, const uint64_t src[3], const int32_t *ids,
                             size_t count, size_t stride, size_t page, uint8_t *owners, uint8_t layer) {
    uint64_t seen[HY4_STREAM_NE / 64] = {0};
    if (!dst || !ids || fd < 0) return false;
    for (size_t i=0; i<count; ++i) {
        if (ids[i] == -1) continue;
        const uint32_t id = (uint32_t)ids[i];
        if (id >= HY4_STREAM_NE) return false;
        seen[id >> 6] |= UINT64_C(1) << (id & 63u);
    }
    for (unsigned b=0; b<3; ++b) {
        uint8_t *bank = dst + b * (HY4_STREAM_NE * stride + page);
        const size_t lead = src[b] % page;
        const uint64_t base = src[b] - lead;
        size_t done = 0;
        for (unsigned word=0; word<HY4_STREAM_NE/64; ++word) {
            uint64_t bits = seen[word];
            while (bits) {
                unsigned lo = __builtin_ctzll(bits);
                uint64_t gap = ~(bits >> lo);
                unsigned run = gap ? __builtin_ctzll(gap) : 64u;
                size_t first = lead + (word*64 + lo) * stride;
                size_t pos = first / page * page;
                size_t end = (first + run*stride + page-1) / page * page;
                if (pos < done) pos = done;
                /* A boundary page belongs to both neighbors. Publish only
                 * complete reads, revoking previous owners even on EOF. */
                uint8_t *tag = owners ? owners + b*(HY4_STREAM_NE*stride/page + 1) : NULL;
                while (pos < end) {
                    if (tag && tag[pos/page] == layer) {
                        ++g_hy4_stream.hits;
                        pos += page;
                        continue;
                    }
                    size_t at = pos;
                    do { pos += page; } while (pos < end && (!tag || tag[pos/page] != layer));
                    size_t pages = (pos-at)/page;
                    if (tag) memset(tag+at/page, 0, pages);
                    for (size_t off=at; off<pos;) {
                        ++g_hy4_stream.calls;
                        ssize_t got = pread(fd, bank+off, pos-off, (off_t)(base+off));
                        if (got < 0 && errno == EINTR) continue;
                        if (got <= 0) return false;
                        off += (size_t)got;
                    }
                    if (tag) memset(tag+at/page, layer, pages);
                    g_hy4_stream.misses += pages;
                }
                done = end;
                bits = lo+run < 64 ? bits & (UINT64_MAX << (lo+run)) : 0;
            }
        }
    }
    return true;
}

/* Retain whole expert triples. Each 512-slot pool can serve any layer
 * mapped to it. Publish no slot until all three projections succeeded. */
enum { HY4_RUN=16, HY4_SLOTS=HY4_STREAM_NE };
typedef struct {
    uint16_t key[HY4_SLOTS], prev[HY4_SLOTS], next[HY4_SLOTS], first;
    bool ready;
} hy4_pool;
static struct {
    hy4_pool bank[HY4_STREAM_MAX];
    uint16_t index[HY4_STREAM_MAX*HY4_SLOTS];
    uint8_t *scratch;
    uint64_t hit, miss, bytes;
} g_hy4_lru;

static void hy4_touch(hy4_pool *p, unsigned slot) {
    unsigned a=p->prev[slot], b=p->next[slot];
    if (p->first==slot) { p->first=b; return; }
    p->next[a]=b; p->prev[b]=a;
    a=p->prev[p->first];
    p->next[a]=slot; p->prev[slot]=a;
    p->next[slot]=p->first; p->prev[p->first]=slot;
}

static bool hy4_pool_fill(unsigned idx, unsigned il, uint8_t *dst, int fd,
                          const uint64_t src[3], int32_t *ids, size_t count) {
    const size_t page=vm_kernel_page_size, stride=HY4_STREAM_STRIDE;
    hy4_pool *p=&g_hy4_lru.bank[idx];
    if (!ids || !dst || fd<0 || il>=HY4_STREAM_MAX) return false;
    if (!p->ready) {
        for (unsigned i=0; i<HY4_SLOTS; ++i) {
            p->prev[i]=(i+HY4_SLOTS-1)%HY4_SLOTS;
            p->next[i]=(i+1)%HY4_SLOTS;
        }
        p->ready=true;
    }
    unsigned base=il*HY4_SLOTS;
    uint8_t need[HY4_SLOTS]={0};
    uint16_t slot[HY4_SLOTS];
    /* Pin hits before replacing victims. Each ID occurs at most once
     * in this plan even when many tokens select it. */
    for (size_t i=0; i<count; ++i) {
        if (ids[i]==-1) continue;
        unsigned e=ids[i];
        if (e>=HY4_SLOTS) return false;
        if (need[e]) continue;
        unsigned at=g_hy4_lru.index[base+e];
        if (p->key[at]==base+e+1) {
            slot[e]=at;
            need[e]=1;
            hy4_touch(p,at);
            ++g_hy4_lru.hit;
        } else need[e]=2;
    }
    for (unsigned e=0; e<HY4_SLOTS; ++e) if (need[e]==2) {
        slot[e]=p->first;
        p->key[slot[e]]=0;
        hy4_touch(p,slot[e]);
        ++g_hy4_lru.miss;
    }
    for (unsigned b=0; b<3; ++b) {
        uint8_t *bank=dst+b*(stride*HY4_SLOTS+page);
        for (unsigned e=0; e<HY4_SLOTS;) {
            if (need[e]!=2) { ++e; continue; }
            unsigned start=e++;
            while (e<HY4_SLOTS && e-start<HY4_RUN && need[e]==2) ++e;
            uint64_t off=src[b]+start*stride;
            size_t lead=off%page, len=((e-start)*stride+lead+page-1)/page*page;
            for (size_t n=0; n<len;) {
                ++g_hy4_stream.calls;
                ssize_t got=pread(fd,g_hy4_lru.scratch+n,len-n,(off_t)(off-lead+n));
                if (got<0 && errno==EINTR) continue;
                if (got<=0) return false;
                n+=(size_t)got;
            }
            g_hy4_lru.bytes+=len;
            for (unsigned j=start; j<e; ++j)
                memcpy(bank+slot[j]*stride,g_hy4_lru.scratch+lead+(j-start)*stride,stride);
        }
    }
    for (unsigned e=0; e<HY4_SLOTS; ++e) if (need[e]==2) {
        g_hy4_lru.index[base+e]=slot[e];
        p->key[slot[e]]=base+e+1;
    }
    for (size_t i=0; i<count; ++i) if (ids[i]>=0) ids[i]=slot[ids[i]];
    return true;
}

static uint64_t hy4_bank_bytes(void) {
    return 3ull * (HY4_STREAM_NE * HY4_STREAM_STRIDE + vm_kernel_page_size);
}

static void hy4_drop_bank(unsigned i) {
    if (g_hy4_stream.banks[i]) ds4_gpu_tensor_free(g_hy4_stream.banks[i]);
    g_hy4_stream.banks[i] = NULL;
    memset(&g_hy4_lru.bank[i],0,sizeof g_hy4_lru.bank[i]);
    free(g_hy4_stream.owner[i]);
    g_hy4_stream.owner[i] = NULL;
}

/* Called only after the GPU has retired all readers. If headroom
 * evaporates or allocation fails, the original staging area suffices. */
static unsigned hy4_select_bank(unsigned il) {
    unsigned row = il - g_ds4_shape.n_leading_dense;
    hy4_vm_reading r;
    if (!row && g_hy4_stream.capacity > 1 &&
        (!hy4_vm_sample(&r) || !hy4_physical_fits(r, 2*HY4_GIB))) {
        while (g_hy4_stream.capacity > 1) hy4_drop_bank(--g_hy4_stream.capacity);
    }
    unsigned n = g_hy4_stream.capacity;
    unsigned tail = g_hy4_stream.layers - n;
    unsigned i = g_hy4_stream.striped ? row % n : (row > tail ? row-tail : 0);
    if (!i || g_hy4_stream.banks[i]) return i;
    g_hy4_stream.owner[i] = calloc(hy4_bank_bytes()/vm_kernel_page_size, 1);
    if (g_hy4_stream.owner[i])
        g_hy4_stream.banks[i] = ds4_gpu_tensor_alloc(hy4_bank_bytes());
    if (g_hy4_stream.banks[i]) return i;
    while (g_hy4_stream.capacity > i) hy4_drop_bank(--g_hy4_stream.capacity);
    return 0;
}

static bool hy4_shared_branch(hy4_spec_ctx *s, const ds4_layer_weights *l, uint32_t n) {
    bool ok = true;
    ds4_model *m = s->m;
    const uint32_t E = DS4_N_EMBD, FFX = DS4_N_FF_EXP;
    HY4_STEP(hy4_mm_n(s->hg, m, l->ffn_gate_shexp, l->ffn_gate_shexp->abs_offset, E, FFX, s->nrm, n), "spec shared gate");
    HY4_STEP(hy4_mm_n(s->hu, m, l->ffn_up_shexp, l->ffn_up_shexp->abs_offset, E, FFX, s->nrm, n), "spec shared up");
    HY4_STEP(ds4_gpu_swiglu_tensor(s->hmx, s->hg, s->hu, n * FFX, 0.0f, 1.0f), "spec shared SwiGLU");
    HY4_STEP(hy4_mm_n(s->sh, m, l->ffn_down_shexp, l->ffn_down_shexp->abs_offset, FFX, E, s->hmx, n), "spec shared down");
    return ok;
}

static bool hy4s_ffn(hy4_spec_ctx *s, uint32_t il, uint32_t n) {
    ds4_model *m = s->m;
    const ds4_layer_weights *l = &s->w->layer[il];
    const uint32_t E = DS4_N_EMBD, FF = g_ds4_shape.n_ff_dense, NE = DS4_N_EXPERT, LAT = g_hy4.n_latent, FFX = DS4_N_FF_EXP;
    bool ok = true;
    if (il < g_ds4_shape.n_leading_dense) {
        HY4_STEP(hy4_mm_n(s->gg, m, l->ffn_gate, l->ffn_gate->abs_offset, E, FF, s->nrm, n), "spec dense gate");
        HY4_STEP(hy4_mm_n(s->uu, m, l->ffn_up, l->ffn_up->abs_offset, E, FF, s->nrm, n), "spec dense up");
        HY4_STEP(ds4_gpu_swiglu_tensor(s->hm, s->gg, s->uu, n * FF, 0.0f, 1.0f), "spec dense SwiGLU");
        HY4_STEP(hy4_mm_n(s->dd, m, l->ffn_down, l->ffn_down->abs_offset, FF, E, s->hm, n), "spec dense down");
        if (!g_hy4_defer_post) HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->fo, s->dd, m->map, m->size, l->hy4_post_ffw_norm->abs_offset, E, n, DS4_RMS_EPS), "spec post-ffn norm");
        return ok;
    }
    HY4_STEP(hy4_mm_n(s->rlog, m, l->ffn_gate_inp, l->ffn_gate_inp->abs_offset, E, NE, s->nrm, n), "spec router logits");
    const uint32_t K = hy4_nexp(il, n), NU16 = DS4_N_EXPERT_USED;
    const float tau = il < g_hy4.n_trunk ? hy4_tau(il, n) : 0.0f;
    const bool cut16 = il < g_hy4.n_trunk && K <= NU16 && ((K < NU16 && hy4_trunc_on()) || tau > 0.0f);
    ds4_gpu_tensor *selU = s->sel, *wtsU = s->wts;
    if (cut16) {
        if (hy4_glue_fuse() & 16u) HY4_STEP((g_hy4_glue_rsc++, ds4_gpu_hy4_router_select_cut_tensor(s->sel, s->wts, s->probs, s->selk, s->wtsk, m->map, m->size,
                                            l->ffn_exp_probs_b->abs_offset, s->rlog, NE, NU16, DS4_EXPERT_WEIGHT_SCALE, K, tau * DS4_EXPERT_WEIGHT_SCALE, n) != 0),
                                            "spec router (16) + cut (fused)");
        else {
        HY4_STEP(ds4_gpu_glm_router_select_batch_tensor(s->sel, s->wts, s->probs, m->map, m->size, l->ffn_exp_probs_b->abs_offset, s->rlog,
                                                        NE, NU16, DS4_EXPERT_WEIGHT_SCALE, n), "spec router (16)");
        HY4_STEP(ds4_gpu_hy4_router_trunc_tensor(s->selk, s->wtsk, s->sel, s->wts, NU16, K, tau * DS4_EXPERT_WEIGHT_SCALE, n), "spec router cut");
        }
        selU = s->selk; wtsU = s->wtsk;
    } else {
        HY4_STEP(ds4_gpu_glm_router_select_batch_tensor(s->sel, s->wts, s->probs, m->map, m->size, l->ffn_exp_probs_b->abs_offset, s->rlog,
                                                        NE, K, DS4_EXPERT_WEIGHT_SCALE, n), "spec router");
    }
    /* The independent command buffer never references a staged bank.
     * Its results are consumed on the same ordered Metal queue. */
    const bool overlap = g_hy4_stream.overlap && g_hy4_stream.source[il][0] &&
                         g_hy4.expert_lt12 && l->ffn_gate_exps->type == 16;
    if (!overlap) HY4_STEP(hy4_mm_n(s->rin, m, l->hy4_ffn_routed_down, l->hy4_ffn_routed_down->abs_offset, E, LAT, s->nrm, n), "spec routed down");
    if (g_hy4.expert_lt12 && l->ffn_gate_exps->type == 16) {
        ds4_gpu_tensor *staged = NULL;
        const uint64_t *src = g_hy4_stream.source[il];
        const uint64_t *slots = g_hy4_stream.slot[il];
        if (src[0]) {
            HY4_STEP(ds4_gpu_end_commands(), "publish expert IDs");
            if (overlap) {
                HY4_STEP(ds4_gpu_begin_commands(), "issue independent branch");
                HY4_STEP(hy4_shared_branch(s, l, n), "shared branch");
                HY4_STEP(hy4_mm_n(s->rin, m, l->hy4_ffn_routed_down, l->hy4_ffn_routed_down->abs_offset,
                                  E, LAT, s->nrm, n), "routed down");
                HY4_STEP(ds4_gpu_flush_commands(), "submit before expert reads");
            }
            uint64_t begin = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            unsigned idx = ok ? hy4_select_bank(il) : 0;
            staged = g_hy4_stream.banks[idx];
            if (g_hy4_lru.scratch) {
                HY4_STEP(hy4_pool_fill(idx, il, ds4_gpu_tensor_contents(staged), m->hy4_source-1, src,
                                       ds4_gpu_tensor_contents(selU), (size_t)n*K), "remapped expert triples");
            } else HY4_STEP(hy4_fill_experts(ds4_gpu_tensor_contents(staged), m->hy4_source-1, src, ds4_gpu_tensor_contents(selU),
                                     (size_t)n*K, HY4_STREAM_STRIDE, vm_kernel_page_size,
                                     g_hy4_stream.owner[idx], il+1), "selected expert copies");
            g_hy4_stream.fill_ns += clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-begin;
            if (!overlap) HY4_STEP(ds4_gpu_begin_commands(), "resume after expert copies");
        }
        HY4_STEP(ds4_gpu_hy4_lt12_moe_rows_tensor(s->acc, staged, s->rin, selU, wtsU, s->xe12, s->xo12, s->mid12, s->outs12, m->map, m->size,
                                                  staged ? slots[0] : l->ffn_gate_exps->abs_offset,
                                                  staged ? slots[1] : l->ffn_up_exps->abs_offset,
                                                  staged ? slots[2] : l->ffn_down_exps->abs_offset,
                                                  NE, K, n, LAT, FFX, g_hy4.swiglu_clamp[il]), "spec LT12 experts");
    } else {
        for (uint32_t t = 0; ok && t < n; t++) {
            ds4_gpu_tensor *acct = HY4S_VIEW(s, s->acc, (uint64_t)t * LAT * 4, (uint64_t)LAT * 4);
            ds4_gpu_tensor *rint = HY4S_VIEW(s, s->rin, (uint64_t)t * LAT * 4, (uint64_t)LAT * 4);
            ds4_gpu_tensor *selt = HY4S_VIEW(s, selU, (uint64_t)t * K * 4, (uint64_t)K * 4);
            ds4_gpu_tensor *wtst = HY4S_VIEW(s, wtsU, (uint64_t)t * K * 4, (uint64_t)K * 4);
            HY4_STEP(acct && rint && selt && wtst, "spec routed views");
            HY4_STEP(hy4_routed_k(m, l, il, acct, s->part, rint, selt, wtst, s->sg, s->su, s->smid, s->sexp, K), "spec routed experts");
        }
    }
    HY4_STEP(hy4_mm_n(s->rup, m, l->hy4_ffn_routed_up, l->hy4_ffn_routed_up->abs_offset, LAT, E, s->acc, n), "spec routed up");
    if (!overlap) HY4_STEP(hy4_shared_branch(s, l, n), "shared branch");
    if (g_hy4_defer_post) return ok;   /* bit 8: the trunk's fused norm + expand takes rup + sh */
    if (hy4_glue_fuse() & 2u) HY4_STEP((g_hy4_glue_addnorm++, ds4_gpu_hy4_add_rms_norm_weight_rows_tensor(s->fo, s->sum, s->rup, s->sh, m->map, m->size,
                                                     l->hy4_post_ffw_norm->abs_offset, E, n, DS4_RMS_EPS) != 0), "spec routed + shared, post-ffn norm (fused)");
    else {
    HY4_STEP(ds4_gpu_add_tensor(s->sum, s->rup, s->sh, n * E), "spec routed + shared");
    HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->fo, s->sum, m->map, m->size, l->hy4_post_ffw_norm->abs_offset, E, n, DS4_RMS_EPS), "spec post-ffn norm");
    }
    return ok;
}

/* the trunk on rows p0 .. p0 + n - 1 (tokens s->toks): every row's h_nextn into s->hnext; logits of every row (all) or of the last */
/* HY4_HC_FUSE2 (llms 12-08, off until read): the fused hyper-connection pre step; HY4_FLUSH_LAYERS: commit the trunk every F layers */
static bool hy4_hc_fuse2(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_HC_FUSE2"); v = e && atoi(e) != 0; }
    return v != 0;
}
static uint32_t hy4_flush_layers(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_FLUSH_LAYERS"); v = e ? atoi(e) : 0; if (v < 0) v = 0; }
    return (uint32_t)v;
}
/* the logits buffer's rows (HY4_LOGITS_NEED; the chunk's C unless set) */
static uint32_t g_hy4_logits_rows = 0xffffffffu;
/* HY4_DROP_LAYERS=a,b,... (llms 12-11; off unless set): trunk layers the serve skips whole (the streams pass through; no key or value is written for them). The
 * unhealed layer drop was closed 12-06 on a greedy agreement score and never run in a session; this is its switch. An n-gram layer is refused. Run with
 * HY4_GLUE_FUSE 0: the fused glue carries a sublayer's post step into the next one. */
static bool hy4_drop_layer(uint32_t il) {
    static int init = 0; static bool d[DS4_MAX_LAYER];
    if (!init) {
        init = 1;
        const char *v = getenv("HY4_DROP_LAYERS");
        if (v && *v) {
            char buf[256]; snprintf(buf, sizeof buf, "%s", v); uint32_t nd = 0;
            for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")) {
                const int L = atoi(t);
                if (L <= 0 || L >= (int)g_hy4.n_trunk || hy4_layer_is_ple((uint32_t)L)) { fprintf(stderr, "hy4 drop: layer %d refused (out of range or an n-gram layer)\n", L); continue; }
                d[L] = true; nd++;
            }
            fprintf(stderr, "hy4 drop: %u trunk layers skipped (%s)\n", nd, v);
        }
    }
    return il < DS4_MAX_LAYER && d[il];
}
static bool hy4s_trunk(hy4_spec_ctx *s, uint32_t p0, uint32_t n, bool all_logits) {
    ds4_model *m = s->m;
    const ds4_weights *w = s->w;
    const uint32_t E = DS4_N_EMBD, HC = DS4_N_HC, V = DS4_N_VOCAB, NL = g_hy4.n_trunk, NPLE = g_hy4.n_ple_layers,
                   PLEW = DS4_N_PLE_HEADS * DS4_N_PLE_HEAD_DIM, C = s->C;
    bool ok = true;
    /* HY4_NGRAM_PAR (llms 12-08, default 1): the chunk's n-gram rows gathered concurrently (GCD dispatch_apply over layer x row) -- each row is 16 pread()s
     * of 96 bytes from the 59 GiB table, and new text's rows are cold on disk: serially ~4,000 reads a 64-row chunk held the GPU idle 230-390 ms before each
     * trunk buffer (tmp/20261207_dirs/tl_gaps.py). pread is positional; every task writes its own slot, so the rows are the serial path's bytes. 0 = serial. */
    static int ngpar = -1;
    if (ngpar < 0) { const char *v = getenv("HY4_NGRAM_PAR"); ngpar = v ? atoi(v) != 0 : 1; atexit(hy4_ngpar_report); }
    pthread_once(&g_ngc_once, hy4_ngc_load); hy4_ngc_poll_switch(); hy4_u8pf_poll_switch();
    if (ngpar && n * NPLE > 1) {
        g_ngpar_calls++;
        /* Both gather paths overwrite each slot exactly once and join before return. */
        uint8_t *okv = g_hy4_host.ng_ok;
        HY4_STEP(n <= C, "spec n-gram rows exceed capacity");
        if (ok) {
            /* HY4_NGRAM_ASYNC (llms 12-08, apply_ngasync.py; off unless set): one work item a (module, row) by dispatch_group_async, so GCD can run more
             * blocking preads at once than dispatch_apply's CPU-count width; the same rows into the same slots */
            static int nga = -1;
            if (nga < 0) { const char *v_ = getenv("HY4_NGRAM_ASYNC"); nga = v_ && atoi(v_) != 0; if (nga) fprintf(stderr, "hy4 ngram: the gather as async work items (more reads in flight)\n"); }
            if (nga) {
                dispatch_group_t g_ = g_hy4_host.ng_group;
                dispatch_queue_t q_ = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
                uint8_t *okp_ = okv; const int32_t *tk_ = s->toks; float *rb_ = s->rb;
                for (size_t i = 0; i < (size_t)n * NPLE; i++) {
                    dispatch_group_async(g_, q_, ^{
                        const uint32_t e = (uint32_t)(i / n), t = (uint32_t)(i % n);
                        okp_[i] = hy4_engram_rows(m, &w->layer[g_hy4.ple_layer[e]], e, tk_, p0 + t, rb_ + ((uint64_t)e * C + t) * PLEW) ? 1 : 0;
                    });
                }
                dispatch_group_wait(g_, DISPATCH_TIME_FOREVER);
            } else
            dispatch_apply((size_t)n * NPLE, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
                const uint32_t e = (uint32_t)(i / n), t = (uint32_t)(i % n);
                okv[i] = hy4_engram_rows(m, &w->layer[g_hy4.ple_layer[e]], e, s->toks, p0 + t, s->rb + ((uint64_t)e * C + t) * PLEW) ? 1 : 0;
            });
            for (size_t i = 0; ok && i < (size_t)n * NPLE; i++) HY4_STEP(okv[i] != 0, "spec n-gram rows");
        }
    } else {
        for (uint32_t e = 0; ok && e < NPLE; e++) {
            const ds4_layer_weights *l = &w->layer[g_hy4.ple_layer[e]];
            for (uint32_t t = 0; ok && t < n; t++)
                HY4_STEP(hy4_engram_rows(m, l, e, s->toks, p0 + t, s->rb + ((uint64_t)e * C + t) * PLEW), "spec n-gram rows");
        }
    }
    if (!s->erows_direct) HY4_STEP(ds4_gpu_tensor_write(s->erows, 0, s->rb, (uint64_t)NPLE * C * PLEW * 4), "spec n-gram upload");
    HY4_STEP(ds4_gpu_tensor_write(s->ids, 0, s->toks + p0, (uint64_t)n * 4), "spec tokens");
    HY4_STEP(ds4_gpu_glm53_embedding_bf16(s->emb, m->map, m->size, w->token_embd->abs_offset, s->ids, n, E, V), "spec embedding");
    HY4_STEP(ds4_gpu_repeat_hc_rows_tensor(s->x, s->emb, n, E, HC), "spec repeat");
    for (uint32_t il = 0; ok && il < NL; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        const bool win = g_hy4.window[il], idx = g_hy4.indexed[il] && !win;
        if (hy4_drop_layer(il)) continue;
        if (hy4_layer_is_ple(il)) {
            uint32_t e = 0;
            while (e < NPLE && g_hy4.ple_layer[e] != il) e++;
            /* HY4_NGRAM_BATCH=1 (llms 12-08, apply_ngbatch.py; off unless set): the module's engram_kv product once over the pass's rows (rounding-level) */
            static int ngb = -1;
            if (ngb < 0) { const char *v = getenv("HY4_NGRAM_BATCH"); ngb = v && atoi(v) != 0; if (ngb) fprintf(stderr, "hy4 ngram: the engram products batched over a pass's rows\n"); }
            const bool ngbatch = ngb && n >= 2;
            if (ngbatch) {
                ds4_gpu_tensor *era = HY4S_VIEW(s, s->erows, (uint64_t)e * C * PLEW * 4, (uint64_t)n * PLEW * 4);
                ds4_gpu_tensor *eka = HY4S_VIEW(s, s->ekv, 0, (uint64_t)n * (HC + 1) * E * 4);
                HY4_STEP(era && eka, "spec n-gram batch views");
                HY4_STEP(hy4_mm_n(eka, m, l->engram_kv, l->engram_kv->abs_offset, PLEW, (HC + 1) * E, era, n), "spec n-gram kv (batched)");
            }
            if (ngbatch && hy4_ngrows_on() && n >= hy4_rowsb_min()) {
                /* HY4_NGRAM_ROWS (apply_ngrows.py): the bias, the value norm and the mix once over the pass's rows -- each row's arithmetic as the loop's */
                ds4_gpu_tensor *eka = HY4S_VIEW(s, s->ekv, 0, (uint64_t)n * (HC + 1) * E * 4);
                ds4_gpu_tensor *vsa = HY4S_VIEW(s, s->ekv, (uint64_t)HC * E * 4, ((uint64_t)(n - 1) * (HC + 1) + 1) * E * 4);
                ds4_gpu_tensor *vna = s->evnr ? HY4S_VIEW(s, s->evnr, 0, (uint64_t)n * E * 4) : NULL;
                ds4_gpu_tensor *xa = HY4S_VIEW(s, s->x, 0, (uint64_t)n * HC * E * 4);
                HY4_STEP(eka && vsa && vna && xa, "spec n-gram rows views");
                HY4_STEP(ds4_gpu_hy4_add_bcast_rows_tensor(eka, eka, s->ebias[e], (HC + 1) * E, n), "spec n-gram bias (rows)");
                HY4_STEP(ds4_gpu_hy4_rms_norm_weight_strided_tensor(vna, vsa, m->map, m->size, l->hy4_engram_pre_gamma->abs_offset, E, n, (HC + 1) * E,
                                                                    1.1920929e-07f), "spec n-gram value norm (rows)");
                HY4_STEP(ds4_gpu_hy4_engram_mix_rows_tensor(xa, eka, vna, m->map, m->size, l->hy4_engram_gate->abs_offset,
                                                            l->hy4_engram_hc_scale->abs_offset, HC, E, n, 1.1920929e-07f), "spec n-gram mix (rows)");
                g_hy4_ngr_blocks++; g_hy4_ngr_rows += n;
            }
            else for (uint32_t t = 0; ok && t < n; t++) {
                ds4_gpu_tensor *er = HY4S_VIEW(s, s->erows, ((uint64_t)e * C + t) * PLEW * 4, (uint64_t)PLEW * 4);
                ds4_gpu_tensor *ek = HY4S_VIEW(s, s->ekv, (uint64_t)t * (HC + 1) * E * 4, (uint64_t)(HC + 1) * E * 4);
                ds4_gpu_tensor *vs = HY4S_VIEW(s, s->ekv, ((uint64_t)t * (HC + 1) + HC) * E * 4, (uint64_t)E * 4);
                ds4_gpu_tensor *xt = HY4S_VIEW(s, s->x, (uint64_t)t * HC * E * 4, (uint64_t)HC * E * 4);
                HY4_STEP(er && ek && vs && xt, "spec n-gram views");
                if (!ngbatch) HY4_STEP(hy4_mm(ek, m, l->engram_kv, l->engram_kv->abs_offset, PLEW, (HC + 1) * E, er), "spec n-gram kv");
                HY4_STEP(ds4_gpu_add_tensor(ek, ek, s->ebias[e], (HC + 1) * E), "spec n-gram bias");
                HY4_STEP(ds4_gpu_rms_norm_weight_tensor(s->evn, vs, m->map, m->size, l->hy4_engram_pre_gamma->abs_offset, E, 1.1920929e-07f), "spec n-gram value norm");
                HY4_STEP(ds4_gpu_hy4_engram_mix_tensor(xt, ek, s->evn, m->map, m->size, l->hy4_engram_gate->abs_offset,
                                                       l->hy4_engram_hc_scale->abs_offset, HC, E, 1.1920929e-07f), "spec n-gram mix");
            }
        }
        if (hy4_hc_fuse2()) HY4_STEP(ds4_gpu_hy4_hc_pre2_tensor(s->nrm, s->spa, s->x, m->map, m->size, l->hc_attn_fn->abs_offset, l->hc_attn_scale->abs_offset,
                                                              l->hc_attn_base->abs_offset, l->attn_norm->abs_offset, E, HC, 1, DS4_RMS_EPS, DS4_HC_EPS,
                                                              g_hy4.hc_magnitude, DS4_RMS_EPS, n) != 0, "spec attn HC pre (fused)");
        else if ((hy4_glue_fuse() & 4u) && n <= 8u) HY4_STEP((g_hy4_glue_pre4++, ds4_gpu_hy4_hc_pre4_tensor(s->nrm, s->spa, s->x, m->map, m->size, l->hc_attn_fn->abs_offset,
                                                  l->hc_attn_scale->abs_offset, l->hc_attn_base->abs_offset, l->attn_norm->abs_offset, E, HC, 1, DS4_RMS_EPS, DS4_HC_EPS,
                                                  g_hy4.hc_magnitude, DS4_RMS_EPS, n) != 0), "spec attn HC pre (2)");
        else if ((hy4_glue_fuse() & 1u) && n <= 8u) HY4_STEP((g_hy4_glue_pre3++, ds4_gpu_hy4_hc_pre3_tensor(s->nrm, s->spa, s->cur, s->x, m->map, m->size, l->hc_attn_fn->abs_offset,
                                                  l->hc_attn_scale->abs_offset, l->hc_attn_base->abs_offset, l->attn_norm->abs_offset, E, HC, 1, DS4_RMS_EPS, DS4_HC_EPS,
                                                  g_hy4.hc_magnitude, DS4_RMS_EPS, n) != 0), "spec attn HC pre (3)");
        else {
        HY4_STEP(ds4_gpu_rms_norm_plain_rows_tensor(s->flat, s->x, HC * E, n, DS4_RMS_EPS), "spec attn flat");
        HY4_STEP(hy4_mm_n(s->mix, m, l->hc_attn_fn, l->hc_attn_fn->abs_offset, HC * E, 2u * HC, s->flat, n), "spec attn mix");
        HY4_STEP(ds4_gpu_hy4_hc_split_rows_tensor(s->spa, s->mix, m->map, m->size, l->hc_attn_scale->abs_offset, l->hc_attn_base->abs_offset,
                                                  HC, DS4_HC_EPS, g_hy4.hc_magnitude, 1, 2u * HC, n), "spec attn split");
        HY4_STEP(ds4_gpu_hy4_hc_wsum_rows_tensor(s->cur, s->x, s->spa, E, HC, n), "spec attn sum");
        HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->nrm, s->cur, m->map, m->size, l->attn_norm->abs_offset, E, n, DS4_RMS_EPS), "spec attn norm");
        }
        if (hy4_glue_fuse() & 8u) {
            g_hy4_defer_post = true; HY4_STEP(hy4s_attention(s, il, p0, n, win, idx, false), "spec trunk attention"); g_hy4_defer_post = false;
            HY4_STEP((g_hy4_glue_normexp++, ds4_gpu_hy4_norm_expand_rows_tensor(s->x1, s->ao, NULL, s->x, s->spa, m->map, m->size, l->hy4_post_attn_norm->abs_offset,
                                                                               E, HC, DS4_RMS_EPS, n) != 0), "spec attn post norm + expand (fused)");
        } else {
        HY4_STEP(hy4s_attention(s, il, p0, n, win, idx, false), "spec trunk attention");
        HY4_STEP(ds4_gpu_hy4_hc_expand_rows_tensor(s->x1, s->aout, s->x, s->spa, E, HC, n), "spec attn expand");
        }
        if (hy4_hc_fuse2()) HY4_STEP(ds4_gpu_hy4_hc_pre2_tensor(s->nrm, s->spf, s->x1, m->map, m->size, l->hc_ffn_fn->abs_offset, l->hc_ffn_scale->abs_offset,
                                                              l->hc_ffn_base->abs_offset, l->ffn_norm->abs_offset, E, HC, 1, DS4_RMS_EPS, DS4_HC_EPS,
                                                              g_hy4.hc_magnitude, DS4_RMS_EPS, n) != 0, "spec ffn HC pre (fused)");
        else if ((hy4_glue_fuse() & 4u) && n <= 8u) HY4_STEP((g_hy4_glue_pre4++, ds4_gpu_hy4_hc_pre4_tensor(s->nrm, s->spf, s->x1, m->map, m->size, l->hc_ffn_fn->abs_offset,
                                                  l->hc_ffn_scale->abs_offset, l->hc_ffn_base->abs_offset, l->ffn_norm->abs_offset, E, HC, 1, DS4_RMS_EPS, DS4_HC_EPS,
                                                  g_hy4.hc_magnitude, DS4_RMS_EPS, n) != 0), "spec ffn HC pre (2)");
        else if ((hy4_glue_fuse() & 1u) && n <= 8u) HY4_STEP((g_hy4_glue_pre3++, ds4_gpu_hy4_hc_pre3_tensor(s->nrm, s->spf, s->cur, s->x1, m->map, m->size, l->hc_ffn_fn->abs_offset,
                                                  l->hc_ffn_scale->abs_offset, l->hc_ffn_base->abs_offset, l->ffn_norm->abs_offset, E, HC, 1, DS4_RMS_EPS, DS4_HC_EPS,
                                                  g_hy4.hc_magnitude, DS4_RMS_EPS, n) != 0), "spec ffn HC pre (3)");
        else {
        HY4_STEP(ds4_gpu_rms_norm_plain_rows_tensor(s->flat, s->x1, HC * E, n, DS4_RMS_EPS), "spec ffn flat");
        HY4_STEP(hy4_mm_n(s->mix, m, l->hc_ffn_fn, l->hc_ffn_fn->abs_offset, HC * E, 2u * HC, s->flat, n), "spec ffn mix");
        HY4_STEP(ds4_gpu_hy4_hc_split_rows_tensor(s->spf, s->mix, m->map, m->size, l->hc_ffn_scale->abs_offset, l->hc_ffn_base->abs_offset,
                                                  HC, DS4_HC_EPS, g_hy4.hc_magnitude, 1, 2u * HC, n), "spec ffn split");
        HY4_STEP(ds4_gpu_hy4_hc_wsum_rows_tensor(s->cur, s->x1, s->spf, E, HC, n), "spec ffn sum");
        HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->nrm, s->cur, m->map, m->size, l->ffn_norm->abs_offset, E, n, DS4_RMS_EPS), "spec ffn norm");
        }
        if (hy4_glue_fuse() & 8u) {
            g_hy4_defer_post = true; HY4_STEP(hy4s_ffn(s, il, n), "spec trunk ffn"); g_hy4_defer_post = false;
            const bool dense_ = il < g_ds4_shape.n_leading_dense;
            HY4_STEP((g_hy4_glue_normexp++, ds4_gpu_hy4_norm_expand_rows_tensor(s->x, dense_ ? s->dd : s->rup, dense_ ? NULL : s->sh, s->x1, s->spf, m->map, m->size,
                                                                               l->hy4_post_ffw_norm->abs_offset, E, HC, DS4_RMS_EPS, n) != 0), "spec ffn post norm + expand (fused)");
        } else {
        HY4_STEP(hy4s_ffn(s, il, n), "spec trunk ffn");
        HY4_STEP(ds4_gpu_hy4_hc_expand_rows_tensor(s->x, s->fo, s->x1, s->spf, E, HC, n), "spec ffn expand");
        }
        /* HY4_FLUSH_LAYERS=F (llms 12-08, off): commit the pass every F layers (ds4_gpu_flush_commands: no wait) so the GPU runs while the CPU encodes the rest */
        if (hy4_flush_layers() && (il + 1u) % hy4_flush_layers() == 0 && il + 1u < NL) HY4_STEP(ds4_gpu_flush_commands() != 0, "spec flush");
    }
    /* HY4_LOOP_FILE: the gated second pass over a .. NL-1 (above g_loop); the non-fused glue path, the first pass's cache */
    if (ok && hy4_loop_load(C, NL)) {
        g_loop.passes++;
        for (uint32_t il = g_loop.a; ok && il <= g_loop.b; il++) {
            const ds4_layer_weights *l = &w->layer[il];
            const bool win = g_hy4.window[il], idx = g_hy4.indexed[il] && !win;
            HY4_STEP(ds4_gpu_rms_norm_plain_rows_tensor(s->flat, s->x, HC * E, n, DS4_RMS_EPS), "loop attn flat");
            HY4_STEP(hy4_mm_n(s->mix, m, l->hc_attn_fn, l->hc_attn_fn->abs_offset, HC * E, 2u * HC, s->flat, n), "loop attn mix");
            HY4_STEP(ds4_gpu_hy4_hc_split_rows_tensor(s->spa, s->mix, m->map, m->size, l->hc_attn_scale->abs_offset, l->hc_attn_base->abs_offset,
                                                      HC, DS4_HC_EPS, g_hy4.hc_magnitude, 1, 2u * HC, n), "loop attn split");
            HY4_STEP(ds4_gpu_hy4_hc_wsum_rows_tensor(s->cur, s->x, s->spa, E, HC, n), "loop attn sum");
            HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->nrm, s->cur, m->map, m->size, l->attn_norm->abs_offset, E, n, DS4_RMS_EPS), "loop attn norm");
            ds4_gpu_tensor *la0 = s->lora_a[il], *lb0 = s->lora_b[il], *l2a0 = s->lora2_a[il], *lt0 = s->lt; const float ls0 = s->lora_scale; const uint32_t lr0 = s->lora_r, lin0 = s->lora_in[il];
            s->lora_a[il] = g_loop.la[il]; s->lora_b[il] = g_loop.lb[il]; s->lora2_a[il] = NULL; s->lt = g_loop.lt; s->lora_scale = 1.0f; s->lora_r = g_loop.r; s->lora_in[il] = g_loop.in[il];
            g_hy4_kshare = true; g_hy4_defer_post = false;
            HY4_STEP(hy4s_attention(s, il, p0, n, win, idx, false), "loop attention");
            g_hy4_kshare = false;
            s->lora_a[il] = la0; s->lora_b[il] = lb0; s->lora2_a[il] = l2a0; s->lt = lt0; s->lora_scale = ls0; s->lora_r = lr0; s->lora_in[il] = lin0;
            HY4_STEP(ds4_gpu_hy4_mul_bcast_rows_tensor(s->aout, s->aout, g_loop.ga[il], E, n), "loop attn gate");
            HY4_STEP(ds4_gpu_hy4_hc_expand_rows_tensor(s->x1, s->aout, s->x, s->spa, E, HC, n), "loop attn expand");
            HY4_STEP(ds4_gpu_rms_norm_plain_rows_tensor(s->flat, s->x1, HC * E, n, DS4_RMS_EPS), "loop ffn flat");
            HY4_STEP(hy4_mm_n(s->mix, m, l->hc_ffn_fn, l->hc_ffn_fn->abs_offset, HC * E, 2u * HC, s->flat, n), "loop ffn mix");
            HY4_STEP(ds4_gpu_hy4_hc_split_rows_tensor(s->spf, s->mix, m->map, m->size, l->hc_ffn_scale->abs_offset, l->hc_ffn_base->abs_offset,
                                                      HC, DS4_HC_EPS, g_hy4.hc_magnitude, 1, 2u * HC, n), "loop ffn split");
            HY4_STEP(ds4_gpu_hy4_hc_wsum_rows_tensor(s->cur, s->x1, s->spf, E, HC, n), "loop ffn sum");
            HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->nrm, s->cur, m->map, m->size, l->ffn_norm->abs_offset, E, n, DS4_RMS_EPS), "loop ffn norm");
            HY4_STEP(hy4s_ffn(s, il, n), "loop ffn");
            HY4_STEP(ds4_gpu_hy4_mul_bcast_rows_tensor(s->fo, s->fo, g_loop.gf[il], E, n), "loop ffn gate");
            HY4_STEP(ds4_gpu_hy4_hc_expand_rows_tensor(s->x, s->fo, s->x1, s->spf, E, HC, n), "loop ffn expand");
        }
    }
    /* the head's state of every row, and the logits */
    if (hy4_hc_fuse2()) HY4_STEP(ds4_gpu_hy4_hc_pre2_tensor(s->hnext, s->spa, s->x, m->map, m->size, w->output_hc_fn->abs_offset, w->output_hc_scale->abs_offset,
                                                          w->output_hc_base->abs_offset, w->output_norm->abs_offset, E, HC, 0, DS4_RMS_EPS, DS4_HC_EPS,
                                                          g_hy4.hc_magnitude, DS4_RMS_EPS, n) != 0, "spec head HC pre (fused)");
    else if ((hy4_glue_fuse() & 4u) && n <= 8u) HY4_STEP((g_hy4_glue_pre4++, ds4_gpu_hy4_hc_pre4_tensor(s->hnext, s->spa, s->x, m->map, m->size, w->output_hc_fn->abs_offset,
                                              w->output_hc_scale->abs_offset, w->output_hc_base->abs_offset, w->output_norm->abs_offset, E, HC, 0, DS4_RMS_EPS, DS4_HC_EPS,
                                              g_hy4.hc_magnitude, DS4_RMS_EPS, n) != 0), "spec head HC pre (2)");
    else if ((hy4_glue_fuse() & 1u) && n <= 8u) HY4_STEP((g_hy4_glue_pre3++, ds4_gpu_hy4_hc_pre3_tensor(s->hnext, s->spa, s->cur, s->x, m->map, m->size, w->output_hc_fn->abs_offset,
                                              w->output_hc_scale->abs_offset, w->output_hc_base->abs_offset, w->output_norm->abs_offset, E, HC, 0, DS4_RMS_EPS, DS4_HC_EPS,
                                              g_hy4.hc_magnitude, DS4_RMS_EPS, n) != 0), "spec head HC pre (3)");
    else {
    HY4_STEP(ds4_gpu_rms_norm_plain_rows_tensor(s->flat, s->x, HC * E, n, DS4_RMS_EPS), "spec head flat");
    HY4_STEP(hy4_mm_n(s->mix, m, w->output_hc_fn, w->output_hc_fn->abs_offset, HC * E, HC, s->flat, n), "spec head mix");
    HY4_STEP(ds4_gpu_hy4_hc_split_rows_tensor(s->spa, s->mix, m->map, m->size, w->output_hc_scale->abs_offset, w->output_hc_base->abs_offset,
                                              HC, DS4_HC_EPS, g_hy4.hc_magnitude, 0, HC, n), "spec head split");
    HY4_STEP(ds4_gpu_hy4_hc_wsum_rows_tensor(s->cur, s->x, s->spa, E, HC, n), "spec head sum");
    HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->hnext, s->cur, m->map, m->size, w->output_norm->abs_offset, E, n, DS4_RMS_EPS), "spec head norm");
    }
    if (all_logits) {
        HY4_STEP(n <= g_hy4_logits_rows, "spec head product: more rows than the logits buffer holds (HY4_LOGITS_NEED)");
        HY4_STEP(hy4_mm_n(s->logits, m, w->output, w->output->abs_offset, E, V, s->hnext, n), "spec head product");
    } else if (g_hy4_skip_head) {
        g_hy4_head_skips++;   /* HY4_HEAD_SKIP: a prompt chunk before the request's last; its logits are never read (hnext above is kept) */
    } else {
        ds4_gpu_tensor *hl = HY4S_VIEW(s, s->hnext, (uint64_t)(n - 1) * E * 4, (uint64_t)E * 4);
        HY4_STEP(hl != NULL, "spec head row view");
        HY4_STEP(hy4_mm(s->logits, m, w->output, w->output->abs_offset, E, V, hl), "spec head product (last row)");
    }
    return ok;
}

/* the draft block on rows p0 .. p0 + n - 1 (tokens s->toks), the previous states in s->mhin [n][E]: the states out into s->mhout,
 * the logits of every row into s->logits when asked */
static bool hy4s_mtp(hy4_spec_ctx *s, uint32_t p0, uint32_t n, bool want_logits) {
    ds4_model *m = s->m;
    const ds4_weights *w = s->w;
    const uint32_t E = DS4_N_EMBD, V = DS4_N_VOCAB, NL = g_hy4.n_trunk;
    const ds4_layer_weights *l = &w->layer[NL];
    bool ok = true;
    if (!s->ids_gpu) HY4_STEP(ds4_gpu_tensor_write(s->ids, 0, s->toks + p0, (uint64_t)n * 4), "mtp tokens");
    HY4_STEP(ds4_gpu_glm53_embedding_bf16(s->emb, m->map, m->size, w->token_embd->abs_offset, s->ids, n, E, V), "mtp embedding");
    HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->cur, s->emb, m->map, m->size, l->nextn_enorm->abs_offset, E, n, DS4_RMS_EPS), "mtp enorm");
    HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->nrm, s->mhin, m->map, m->size, l->nextn_hnorm->abs_offset, E, n, DS4_RMS_EPS), "mtp hnorm");
    for (uint32_t t = 0; ok && t < n; t++) {
        HY4_STEP(ds4_gpu_tensor_copy_compute(s->mcat, (uint64_t)t * 2u * E * 4, s->cur, (uint64_t)t * E * 4, (uint64_t)E * 4), "mtp concat e");
        HY4_STEP(ds4_gpu_tensor_copy_compute(s->mcat, ((uint64_t)t * 2u * E + E) * 4, s->nrm, (uint64_t)t * E * 4, (uint64_t)E * 4), "mtp concat h");
    }
    HY4_STEP(hy4_mm_n(s->mx, m, l->nextn_eh_proj, l->nextn_eh_proj->abs_offset, 2u * E, E, s->mcat, n), "mtp eh_proj");
    HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->nrm, s->mx, m->map, m->size, l->attn_norm->abs_offset, E, n, DS4_RMS_EPS), "mtp attn norm");
    /* HY4_MTP_KONLY (llms 12-08, apply_mtpkonly.py; ON by default since hy4_dsmtpk_job: tokens, drafts and acceptances identical on two prompts, the prompt
     * x0.882, the catch-up x0.302; HY4_MTP_KONLY=0 restores the whole block): a pass that wants no logits (prompt feeds, catch-ups) writes only the draft
     * block's caches and returns; no later step reads its rows' outputs (the next draft's state is the trunk's), so the drafts are unchanged */
    static int konly_env = -1;
    if (konly_env < 0) { const char *v = getenv("HY4_MTP_KONLY"); konly_env = v ? atoi(v) != 0 : 1; if (konly_env) fprintf(stderr, "hy4 mtp: cache-only passes where no logits are wanted\n"); }
    const bool konly = konly_env != 0 && !want_logits;
    HY4_STEP(hy4s_attention(s, NL, p0, n, false, true, konly), "mtp attention");
    if (konly) return ok;
    if (hy4_glue_fuse() & 2u) HY4_STEP((g_hy4_glue_addnorm++, ds4_gpu_hy4_add_rms_norm_weight_rows_tensor(s->nrm, s->mx, s->mx, s->aout, m->map, m->size,
                                                     l->ffn_norm->abs_offset, E, n, DS4_RMS_EPS) != 0), "mtp attn residual, ffn norm (fused)");
    else {
    HY4_STEP(ds4_gpu_add_tensor(s->mx, s->mx, s->aout, n * E), "mtp attn residual");
    HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->nrm, s->mx, m->map, m->size, l->ffn_norm->abs_offset, E, n, DS4_RMS_EPS), "mtp ffn norm");
    }
    HY4_STEP(hy4s_ffn(s, NL, n), "mtp ffn");
    if (hy4_glue_fuse() & 2u) HY4_STEP((g_hy4_glue_addnorm++, ds4_gpu_hy4_add_rms_norm_weight_rows_tensor(s->mhout, s->mx, s->mx, s->fo, m->map, m->size,
                                                     l->nextn_shared_head_norm->abs_offset, E, n, DS4_RMS_EPS) != 0), "mtp ffn residual, head norm (fused)");
    else {
    HY4_STEP(ds4_gpu_add_tensor(s->mx, s->mx, s->fo, n * E), "mtp ffn residual");
    HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->mhout, s->mx, m->map, m->size, l->nextn_shared_head_norm->abs_offset, E, n, DS4_RMS_EPS), "mtp head norm");
    }
    if (want_logits) HY4_STEP(n <= g_hy4_logits_rows, "mtp head: more rows than the logits buffer holds (HY4_LOGITS_NEED)");
    if (want_logits && s->dh_on) HY4_STEP(ds4_gpu_hy4_q8_buf_rows_tensor(s->logits, s->mhout, s->dh_w, E, s->dh_k, n) != 0, "mtp draft head (shortlist)");
    else if (want_logits) HY4_STEP(hy4_mm_n(s->logits, m, w->output, w->output->abs_offset, E, V, s->mhout, n), "mtp head product");
    return ok;
}

static void hy4s_free_views(hy4_spec_ctx *s) {
    for (uint32_t i = 0; i < s->n_views; i++) if (s->views[i]) ds4_gpu_tensor_free(s->views[i]);
    s->n_views = 0;
    ds4_gpu_hy4_view_reset();
}

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
/* HY4_ARGMAX_SCALAR / HY4_ARGMAX_CHECK (llms 12-09, apply_argmax.py): the argmax of a logits row with NEON -- the maximum by vmaxnmq over 16 floats a step,
 * then the first index holding it, found 16 at a time: the scalar loop's answer (the lowest index of the maximum) at ~10x its speed. WHY: the verify's
 * read-back and acceptance cost 2.7 ms a pass (hy4_dsdouble_job's pass log), ~2.1 of it this loop over 120,832 ids a row (argmax_bench.c: 0.42 ms a row).
 * HY4_ARGMAX_SCALAR=1 restores the loop; HY4_ARGMAX_CHECK=1 runs both and counts the calls that differ (printed at exit). */
static unsigned long long g_hy4_am_calls = 0, g_hy4_am_diff = 0;
static void hy4_am_report(void) { fprintf(stderr, "hy4 argmax: %llu checked calls, %llu differ\n", g_hy4_am_calls, g_hy4_am_diff); }
static uint32_t hy4s_argmax_scalar(const float *v, uint32_t n) {
    uint32_t b = 0;
    for (uint32_t i = 1; i < n; i++) if (v[i] > v[b]) b = i;
    return b;
}
/* HY4_SEED + the serve's sampling (llms 12-10): a request whose temp is above 0 is SAMPLED -- its token drawn from softmax((logits - max) / temp) over the tokens
 * that pass the min-p cut on the unscaled distribution (p_i >= minp x p_max, as llama.cpp's chain cuts before its temperature), by one xorshift64 generator that
 * advances across requests (seeded by HY4_SEED; a fixed seed otherwise), drafting off for that request (each pass verifies its one bonus row, so the draw is exact).
 * Until this the serve parsed temp and minp and dropped them: every request was greedy, the thinking default HY4_THINK_TEMP 0.9 included (hy4_dssweep_job's samples
 * were identical, JOURNAL 12-10 07:2x). Exit line 'hy4 serve: N requests sampled'. */
static uint64_t g_hy4_rng = 0, g_hy4_sampled = 0;
static void hy4_sample_report(void) { fprintf(stderr, "hy4 serve: %llu requests sampled (temperature above 0; drafting off for them)\n", (unsigned long long)g_hy4_sampled); }
static uint32_t hy4s_sample(const float *l, uint32_t n, double temp, double minp) {
    if (!g_hy4_rng) { const char *v_ = getenv("HY4_SEED"); g_hy4_rng = ((v_ && *v_ ? strtoull(v_, NULL, 10) : 1ull) * 0x9E3779B97F4A7C15ull) | 1ull; }
    uint32_t am = 0;
    for (uint32_t i = 1; i < n; i++) if (l[i] > l[am]) am = i;
    const double mx = l[am], inv = 1.0 / temp, cut = minp > 0.0 ? log(minp) : -1e300;
    double sum = 0.0;
    for (uint32_t i = 0; i < n; i++) { const double d = (double)l[i] - mx; if (d >= cut) sum += exp(d * inv); }
    g_hy4_rng ^= g_hy4_rng << 13; g_hy4_rng ^= g_hy4_rng >> 7; g_hy4_rng ^= g_hy4_rng << 17;
    const double u = (double)(g_hy4_rng >> 11) * (1.0 / 9007199254740992.0) * sum;
    double acc = 0.0;
    for (uint32_t i = 0; i < n; i++) { const double d = (double)l[i] - mx; if (d >= cut) { acc += exp(d * inv); if (acc >= u) return i; } }
    return am;
}
/* HY4_SPEC_SAMPLE (llms 12-10; on unless 0): EXACT SPECULATIVE SAMPLING WITH THE GREEDY DRAFT -- a draft token d is a point mass, so speculative sampling's
 * acceptance rule needs only the target's p at the verify row: accept d with probability p(d); on a rejection draw from p with d removed (renormalized) and stop;
 * after every draft accepted draw the bonus row from p. The tokens are distributed exactly as sampling the target one token a pass (Leviathan et al. 2023's rule
 * with q = delta_d), at the drafting's speed. 0: drafting off for a sampled request (353a198's form, the canary's control). */
static int hy4_spec_sample_on(void) { static int on = -1; if (on < 0) { const char *v_ = getenv("HY4_SPEC_SAMPLE"); on = !(v_ && *v_ && atoi(v_) == 0); } return on; }
static double hy4s_uniform(void) {
    if (!g_hy4_rng) { const char *v_ = getenv("HY4_SEED"); g_hy4_rng = ((v_ && *v_ ? strtoull(v_, NULL, 10) : 1ull) * 0x9E3779B97F4A7C15ull) | 1ull; }
    g_hy4_rng ^= g_hy4_rng << 13; g_hy4_rng ^= g_hy4_rng >> 7; g_hy4_rng ^= g_hy4_rng << 17;
    return (double)(g_hy4_rng >> 11) * (1.0 / 9007199254740992.0);
}
static double hy4s_prob(const float *l, uint32_t n, double temp, double minp, uint32_t d) {
    if (d >= n) return 0.0;
    float mxf = l[0];
    for (uint32_t i = 1; i < n; i++) if (l[i] > mxf) mxf = l[i];
    const double mx = mxf, inv = 1.0 / temp, cut = minp > 0.0 ? log(minp) : -1e300;
    if ((double)l[d] - mx < cut) return 0.0;
    double sum = 0.0;
    for (uint32_t i = 0; i < n; i++) { const double x = (double)l[i] - mx; if (x >= cut) sum += exp(x * inv); }
    return exp(((double)l[d] - mx) * inv) / sum;
}
static uint32_t hy4s_sample_excl(const float *l, uint32_t n, double temp, double minp, uint32_t d) {
    float mxf = l[0]; uint32_t am = 0;
    for (uint32_t i = 1; i < n; i++) if (l[i] > mxf) { mxf = l[i]; am = i; }
    const double mx = mxf, inv = 1.0 / temp, cut = minp > 0.0 ? log(minp) : -1e300;
    double sum = 0.0;
    for (uint32_t i = 0; i < n; i++) { if (i == d) continue; const double x = (double)l[i] - mx; if (x >= cut) sum += exp(x * inv); }
    if (!(sum > 0.0)) return am;
    const double u = hy4s_uniform() * sum;
    double acc = 0.0;
    for (uint32_t i = 0; i < n; i++) { if (i == d) continue; const double x = (double)l[i] - mx; if (x >= cut) { acc += exp(x * inv); if (acc >= u) return i; } }
    return am;
}
/* HY4_SPEC_QLOG=1 (llms 12-10 17:1x, work/20261210_jit/hy4_dsqlog_job.py; off unless set; changes no token): THE PRICE OF A STOCHASTIC DRAFT UNDER SAMPLING.
 * At the default (0.9) a pass yields 2.99 tokens against greedy's 4.36: the greedy draft d is a point mass, so a drafted row is accepted with p_T(d), and no
 * lossless rule does better with a point mass. A draft drawn from the draft head's own law q is accepted with 1 - TV(p_T, q) (Leviathan / Chen). This log keeps
 * each draft step's shortlist logits and, at every drafted row the sampled verify reads, computes p_T(d) and 1 - TV(p_T, q_tau) for tau 0.6 / 0.8 / 1.0 / 1.2,
 * with q over the whole shortlist ('full') and with q cut at 0.05 of its top ('cut'); p_T is the serve's sampler law (min-p cut, then temperature). Per pass it
 * sums the expected accepted run sum_i prod_{j<=i} a_j for each law -- for p_T(d) that is EXACTLY the expectation of today's rule on the rows verified, so its
 * mean must meet the realized accepted run (the log's canary); for q it is an estimate on the greedy draft's states. One line at exit: 'hy4 qlog: ...'. */
static int hy4_ql_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("HY4_SPEC_QLOG"); v = e && atoi(e) != 0; } return v; }
static float *g_ql_q = NULL; static uint32_t g_ql_qcap = 0;
static double g_ql_rows, g_ql_rows0, g_ql_pd, g_ql_pd0, g_ql_al[8], g_ql_al0[8], g_ql_passes, g_ql_ehot, g_ql_eq[8], g_ql_real;
static const double g_ql_tau[4] = { 0.6, 0.8, 1.0, 1.2 };
static void hy4_ql_report(void) {
    if (!(g_ql_passes > 0)) { fprintf(stderr, "hy4 qlog: 0 sampled passes with drafts\n"); return; }
    fprintf(stderr, "hy4 qlog: passes %.0f rows %.0f (first rows %.0f); realized accepted a pass %.4f, today's rule expected %.4f; p_T(d) all %.4f first %.4f", g_ql_passes, g_ql_rows, g_ql_rows0,
            g_ql_real / g_ql_passes, g_ql_ehot / g_ql_passes, g_ql_pd / g_ql_rows, g_ql_pd0 / g_ql_rows0);
    for (int v = 0; v < 8; v++) fprintf(stderr, "; %s tau %.1f: 1-TV all %.4f first %.4f, run %.4f", v < 4 ? "full" : "cut", g_ql_tau[v & 3], g_ql_al[v] / g_ql_rows, g_ql_al0[v] / g_ql_rows0, g_ql_eq[v] / g_ql_passes);
    fprintf(stderr, "\n");
}
static void hy4_ql_keep(const float *hb, uint32_t VV, uint32_t k, uint32_t cap) {
    if (!g_ql_q || g_ql_qcap < (cap + 1) * VV) { free(g_ql_q); g_ql_qcap = (cap + 1) * VV; g_ql_q = malloc((uint64_t)g_ql_qcap * 4); static int ax = 0; if (!ax) { ax = 1; atexit(hy4_ql_report); } }
    if (g_ql_q && k <= cap) memcpy(g_ql_q + (uint64_t)k * VV, hb, (uint64_t)VV * 4);
}
static uint32_t g_ql_P[131072]; static double g_ql_p[131072];
static void hy4_ql_pass(const hy4_spec_ctx *s, const float *hb, uint32_t V, uint32_t k, uint32_t q, double temp, double minp, uint32_t real_j) {
    if (!g_ql_q || k == 0) return;
    const uint32_t VV = s->dh_on ? s->dh_k : V;
    const double cut = minp > 0.0 ? log(minp) : -1e300, qcut = log(0.05);
    double chot = 1.0, ehot = 0.0, cq[8], eq[8];
    for (int v = 0; v < 8; v++) { cq[v] = 1.0; eq[v] = 0.0; }
    for (uint32_t j = 0; j < k; j++) {
        const float *r = hb + (uint64_t)j * V; const float *qr = g_ql_q + (uint64_t)j * VV; const int32_t d = s->toks[q + j + 1];
        float mxf = r[0]; for (uint32_t i = 1; i < V; i++) if (r[i] > mxf) mxf = r[i];
        const double mx = mxf; uint32_t np = 0; double Z = 0.0;
        for (uint32_t i = 0; i < V && np < 131072; i++) { const double x = (double)r[i] - mx; if (x >= cut) { g_ql_P[np] = i; g_ql_p[np] = exp(x / temp); Z += g_ql_p[np]; np++; } }
        double pd = 0.0;
        for (uint32_t m = 0; m < np; m++) { g_ql_p[m] /= Z; if ((int32_t)g_ql_P[m] == d) pd = g_ql_p[m]; }
        float qmf = qr[0]; for (uint32_t i = 1; i < VV; i++) if (qr[i] > qmf) qmf = qr[i];
        double al[8];
        for (int t = 0; t < 4; t++) {
            const double tau = g_ql_tau[t]; double Zf = 0.0, Zc = 0.0;
            for (uint32_t i = 0; i < VV; i++) { const double x = (double)qr[i] - qmf; const double e = exp(x / tau); Zf += e; if (x >= qcut) Zc += e; }
            double dF = 0.0, dC = 0.0, sF = 0.0, sC = 0.0;
            for (uint32_t m = 0; m < np; m++) {
                const uint32_t x = g_ql_P[m]; const int32_t ki = s->dh_on ? s->dh_inv[x] : (int32_t)x;
                double qf = 0.0, qc = 0.0;
                if (ki >= 0) { const double xx = (double)qr[ki] - qmf; const double e = exp(xx / tau); qf = e / Zf; qc = xx >= qcut ? e / Zc : 0.0; }
                dF += fabs(g_ql_p[m] - qf); dC += fabs(g_ql_p[m] - qc); sF += qf; sC += qc;
            }
            al[t] = 1.0 - 0.5 * (dF + (1.0 - sF)); al[4 + t] = 1.0 - 0.5 * (dC + (1.0 - sC));
        }
        g_ql_rows += 1; g_ql_pd += pd; if (j == 0) { g_ql_rows0 += 1; g_ql_pd0 += pd; }
        chot *= pd; ehot += chot;
        for (int v = 0; v < 8; v++) { g_ql_al[v] += al[v]; if (j == 0) g_ql_al0[v] += al[v]; cq[v] *= al[v]; eq[v] += cq[v]; }
    }
    g_ql_passes += 1; g_ql_ehot += ehot; g_ql_real += real_j;
    for (int v = 0; v < 8; v++) g_ql_eq[v] += eq[v];
}
/* HY4_SPEC_QDRAFT=tau (llms 12-10 17:2x, read by work/20261210_jit/hy4_dsqdraft_job.py; off unless set; sampled requests only): THE STOCHASTIC DRAFT. A draft
 * token is DRAWN from the draft head's shortlist law q_tau (HY4_SPEC_QDRAFT_CUT=1: q cut at 0.05 of its top first) instead of taken as its argmax; the verify
 * accepts it with min(1, p_T(d) / q_tau(d)) and on a rejection draws from max(0, p_T - q_tau) renormalized (Leviathan et al. 2023, Chen et al. 2023): the
 * tokens are distributed exactly as the target's sampler, and a drafted row is accepted with 1 - TV(p_T, q_tau) instead of p_T(argmax q) (HY4_SPEC_QLOG prices
 * the difference). The chain stop still multiplies the drawn token's probability under the head (HY4_SPEC_THR). */
static double hy4_qd_tau(void) { static double t = -1.0; if (t < 0) { const char *e = getenv("HY4_SPEC_QDRAFT"); t = e && *e ? atof(e) : 0.0; if (t > 0) fprintf(stderr, "hy4 qdraft: drafts drawn from the head's law at tau %.3f%s\n", t, getenv("HY4_SPEC_QDRAFT_CUT") && atoi(getenv("HY4_SPEC_QDRAFT_CUT")) ? ", cut at 0.05" : ""); } return t; }
static int hy4_qd_cut(void) { static int c = -1; if (c < 0) { const char *e = getenv("HY4_SPEC_QDRAFT_CUT"); c = e && atoi(e) != 0; } return c; }
/* HY4_SEG_GREEDY=1 (llms 12-10 21:5x, work/20261210_jit/hy4_dsseggreedy_job.py; off unless set; sampled requests only): THE TEMPERATURE BY SEGMENT -- a row generated
 * while the reasoning is closed (calls, arguments, answer text) is the target's argmax, accepted by the exact greedy test, and its draft is the head's argmax; a row
 * inside the reasoning keeps the request's sampler and the stochastic draft. WHY: calls and arguments agree with the full-precision model 0.98-0.99 a token and the
 * hosted model's calls repeat 12 of 12 at temperature 0 (hy4_dshostlp_job, hy4_hostedmeter*_cpujob) while sampling them costs the drafter's acceptance; 0.9 was
 * adopted against greedy loops in the reasoning. Exit line: rows decided greedily. */
static unsigned long long g_sg_rows;
static void hy4_sg_report(void) { fprintf(stderr, "hy4 seg greedy: %llu sampled-request rows decided greedily (reasoning closed)\n", g_sg_rows); }
static int hy4_seg_greedy(void) { static int v = -1; if (v < 0) { const char *e = getenv("HY4_SEG_GREEDY"); v = e && atoi(e) != 0; if (v) { fprintf(stderr, "hy4 seg greedy: on\n"); atexit(hy4_sg_report); } } return v; }
static float *g_qd_row = NULL; static uint32_t g_qd_cap = 0; static double g_qd_mx[64], g_qd_Z[64], g_qd_qd[64];
static uint32_t hy4_qd_draw(const float *hb, uint32_t VV, uint32_t k, uint32_t cap) {
    if (!g_qd_row || g_qd_cap < (cap + 1) * VV) { free(g_qd_row); g_qd_cap = (cap + 1) * VV; g_qd_row = malloc((uint64_t)g_qd_cap * 4); }
    float mxf = hb[0]; uint32_t am = 0;
    for (uint32_t i = 1; i < VV; i++) if (hb[i] > mxf) { mxf = hb[i]; am = i; }
    if (k >= 64 || !g_qd_row) return am;
    memcpy(g_qd_row + (uint64_t)k * VV, hb, (uint64_t)VV * 4);
    const double tau = hy4_qd_tau(), qcut = hy4_qd_cut() ? log(0.05) : -1e300;
    const double mx = mxf; double Z = 0.0;
    for (uint32_t i = 0; i < VV; i++) { const double x = (double)hb[i] - mx; if (x >= qcut) Z += exp(x / tau); }
    const double u = hy4s_uniform() * Z; double acc = 0.0; uint32_t pick = am;
    for (uint32_t i = 0; i < VV; i++) { const double x = (double)hb[i] - mx; if (x >= qcut) { acc += exp(x / tau); if (acc >= u) { pick = i; break; } } }
    g_qd_mx[k] = mx; g_qd_Z[k] = Z; g_qd_qd[k] = exp(((double)hb[pick] - mx) / tau) / Z;
    return pick;
}
static double hy4_qd_q(const hy4_spec_ctx *s, uint32_t j, uint32_t VV, uint32_t x) {
    const int32_t ki = s->dh_on ? s->dh_inv[x] : (int32_t)x;
    if (ki < 0 || j >= 64) return 0.0;
    const double xx = (double)g_qd_row[(uint64_t)j * VV + (uint32_t)ki] - g_qd_mx[j];
    if (hy4_qd_cut() && xx < log(0.05)) return 0.0;
    return exp(xx / hy4_qd_tau()) / g_qd_Z[j];
}
/* HY4_SPEC_ROWLOG_ALPHA=1 (llms 12-10 22:5x, work/20261210_jit/hy4_dsalpha_job.py; with HY4_SPEC_ROWLOG and the stochastic draft; off unless set; changes no token):
 * each drafted row's acceptance probability alpha = sum_x min(p_T(x), q(x)) = 1 - TV(p_T, q) along the drafted path, so the stop rule's true ceiling -- a rule that knows
 * each row's EXPECTED acceptance, not its coin (stop_exact.py's oracle knew the coins: +12 %) -- is computed offline; the R line gains ' @ alpha_1 .. alpha_k' after its phases */
static double hy4_qd_overlap(const hy4_spec_ctx *s, const float *l, uint32_t V, double temp, double minp, uint32_t j, uint32_t VV) {
    float mxf = l[0];
    for (uint32_t i = 1; i < V; i++) if (l[i] > mxf) mxf = l[i];
    const double mx = mxf, cut = minp > 0.0 ? log(minp) : -1e300;
    double Z = 0.0;
    for (uint32_t i = 0; i < V; i++) { const double x = (double)l[i] - mx; if (x >= cut) Z += exp(x / temp); }
    double R = 0.0;
    for (uint32_t i = 0; i < V; i++) { const double x = (double)l[i] - mx; if (x >= cut) { const double r = exp(x / temp) / Z - hy4_qd_q(s, j, VV, i); if (r > 0.0) R += r; } }
    return 1.0 - R;
}
/* HY4_SPEC_ATAB="v_0 .. v_35" (llms 12-10 23:3x, work/20261210_jit/stop_feat.py; off unless set; sampled requests only; the output's law is exact under any stop): THE CALIBRATED
 * STOP -- the chain multiplies, for each drafted row, the expected acceptance alpha = sum min(p_T, q) read from a table on the head's probability h of the drafted token (9 bins:
 * 0 .05 .15 .3 .5 .7 .85 .95 .99) and the depth (4 bins: 0, 1, 2-3, 4-6), index hbin * 4 + dbin, and stops below HY4_SPEC_ATAB_THETA (default 0.3) -- where today's chain multiplies h,
 * which is miscalibrated against alpha (below 0.05 alpha averages ~0.1). Held out by program (stop_feat.py) x1.034 tokens a ms against the h-chain at 0.15. HY4_SPEC_ATAB_ALT=1: odd
 * sampled passes use the table, even ones the h-chain (a paired read in one session); the row log marks each pass ' ! rule'. */
static int g_at_on = -1, g_at_alt = 0; static double g_at_tab[36], g_at_theta = 0.3;
static int hy4_atab(void) {
    if (g_at_on >= 0) return g_at_on;
    g_at_on = 0; const char *v = getenv("HY4_SPEC_ATAB");
    if (v && *v) {
        int n = 0; const char *p = v; char *e_;
        while (n < 36) { const double x = strtod(p, &e_); if (e_ == p) break; g_at_tab[n++] = x; p = e_; while (*p == ',' || *p == ' ') p++; }
        if (n == 36) { g_at_on = 1; const char *t = getenv("HY4_SPEC_ATAB_THETA"); if (t && *t) g_at_theta = atof(t); const char *a = getenv("HY4_SPEC_ATAB_ALT"); g_at_alt = a && atoi(a) != 0;
                       fprintf(stderr, "hy4 atab: the calibrated stop, theta %.3f%s\n", g_at_theta, g_at_alt ? ", alternating with the h-chain by pass" : ""); }
        else fprintf(stderr, "hy4 atab: HY4_SPEC_ATAB holds %d values, not 36: off\n", n);
    }
    return g_at_on;
}
static double hy4_atab_val(double h, uint32_t d) {
    static const double E[10] = { 0, .05, .15, .3, .5, .7, .85, .95, .99, 1.01 };
    int hb_ = 0; while (hb_ < 8 && h >= E[hb_ + 1]) hb_++;
    const int db_ = d == 0 ? 0 : d == 1 ? 1 : d < 4 ? 2 : 3;
    return g_at_tab[hb_ * 4 + db_];
}
static uint32_t hy4_qd_resid(const hy4_spec_ctx *s, const float *l, uint32_t V, double temp, double minp, uint32_t j, uint32_t VV) {
    float mxf = l[0];
    for (uint32_t i = 1; i < V; i++) if (l[i] > mxf) mxf = l[i];
    const double mx = mxf, cut = minp > 0.0 ? log(minp) : -1e300;
    double Z = 0.0;
    for (uint32_t i = 0; i < V; i++) { const double x = (double)l[i] - mx; if (x >= cut) Z += exp(x / temp); }
    double R = 0.0;
    for (uint32_t i = 0; i < V; i++) { const double x = (double)l[i] - mx; if (x >= cut) { const double r = exp(x / temp) / Z - hy4_qd_q(s, j, VV, i); if (r > 0.0) R += r; } }
    if (!(R > 0.0)) return hy4s_sample(l, V, temp, minp);
    const double u = hy4s_uniform() * R; double acc = 0.0; uint32_t last = 0;
    for (uint32_t i = 0; i < V; i++) { const double x = (double)l[i] - mx; if (x >= cut) { const double r = exp(x / temp) / Z - hy4_qd_q(s, j, VV, i); if (r > 0.0) { acc += r; last = i; if (acc >= u) return i; } } }
    return last;
}
static uint32_t hy4s_argmax(const float *v, uint32_t n) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("HY4_ARGMAX_SCALAR"), *c = getenv("HY4_ARGMAX_CHECK");
        mode = (e && atoi(e) != 0) ? 1 : (c && atoi(c) != 0) ? 2 : 0;
        if (mode == 2) atexit(hy4_am_report);
    }
#if defined(__ARM_NEON)
    if (mode != 1 && n >= 32) {
        float32x4_t m0 = vld1q_f32(v), m1 = vld1q_f32(v + 4), m2 = vld1q_f32(v + 8), m3 = vld1q_f32(v + 12);
        uint32_t i = 16;
        for (; i + 16 <= n; i += 16) {
            m0 = vmaxnmq_f32(m0, vld1q_f32(v + i)); m1 = vmaxnmq_f32(m1, vld1q_f32(v + i + 4));
            m2 = vmaxnmq_f32(m2, vld1q_f32(v + i + 8)); m3 = vmaxnmq_f32(m3, vld1q_f32(v + i + 12));
        }
        float mx = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m0, m1), vmaxnmq_f32(m2, m3)));
        for (; i < n; i++) if (v[i] > mx) mx = v[i];
        const float32x4_t vm = vdupq_n_f32(mx);
        uint32_t j = 0, r = 0;
        for (; j + 16 <= n; j += 16) {
            const uint32x4_t c = vorrq_u32(vorrq_u32(vceqq_f32(vld1q_f32(v + j), vm), vceqq_f32(vld1q_f32(v + j + 4), vm)),
                                           vorrq_u32(vceqq_f32(vld1q_f32(v + j + 8), vm), vceqq_f32(vld1q_f32(v + j + 12), vm)));
            if (vmaxvq_u32(c)) break;
        }
        for (; j < n; j++) if (v[j] == mx) { r = j; break; }
        if (mode == 2) { g_hy4_am_calls++; if (r != hy4s_argmax_scalar(v, n)) g_hy4_am_diff++; }
        return r;
    }
#endif
    return hy4s_argmax_scalar(v, n);
}

/* HY4_DRAFT_PIPE=1 (llms 12-08, apply_draftpipe.py; off unless set): the draft chain with step k+1 encoded and committed while step k runs -- the next token
 * picked on the GPU (kernel_hy4_argmax_map, the CPU's rule), the logits double-buffered so the CPU still takes every step's argmax and chain probability
 * (the stop is the CPU's) and checks the GPU's pick; a step encoded past the chain's stop is waited for and dropped. Writes toks[q + 1 .. q + k + 1] as the
 * plain loop does and returns k, the drafted count; lim bounds q + k + 2 as the serve's context does. */
static uint64_t g_dp_passes, g_dp_steps, g_dp_wasted, g_dp_mismatch;
static void hy4_dp_report(void) {
    fprintf(stderr, "hy4 draft pipe: %llu passes, %llu steps, %llu encoded past the stop, %llu GPU picks that differed\n", (unsigned long long)g_dp_passes,
            (unsigned long long)g_dp_steps, (unsigned long long)g_dp_wasted, (unsigned long long)g_dp_mismatch);
}
static bool hy4_dp_on(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("HY4_DRAFT_PIPE");
        v = e && atoi(e) != 0;
        if (v) { fprintf(stderr, "hy4 draft pipe: the next draft step encoded while the current runs\n"); atexit(hy4_dp_report); }
    }
    return v != 0;
}
static bool hy4s_draft_pipe(hy4_spec_ctx *s, uint32_t q, uint32_t cap, uint32_t lim, double sthr, float *hb, uint32_t *k_out) {
    const uint32_t E = DS4_N_EMBD, V = DS4_N_VOCAB, VV = s->dh_on ? s->dh_k : V;
    /* the per-step buffers the CPU writes while encoding a step are double-buffered: the logits, and the indexer's row counts (hy4s_attention writes
     * s->irows_n from the CPU once the selection runs, past 2,048 cells -- hy4_dsdpipe7_job: a step encoded early rewrote the counts the running step read) */
    ds4_gpu_tensor *L0 = s->logits, *L[2] = { s->logits, s->logits2 }, *RN[2] = { s->irows_n, s->irows_n2 };
    void *h[2] = { NULL, NULL };
    bool ok = s->logits2 != NULL && s->dp_pick != NULL && s->irows_n2 != NULL && (!s->dh_on || s->dh_map != NULL) && cap <= 16;
    uint32_t k = 0;
    double chain_p = 1.0;
    *k_out = 0;
    if (!ok) { fprintf(stderr, "hy4 draft pipe: buffers missing\n"); return false; }
    if (!(cap > 0 && q + 2 < lim)) return true;
    g_dp_passes++;
    s->ids_gpu = false; s->logits = L[0]; s->irows_n = RN[0];
    HY4_STEP(ds4_gpu_begin_commands(), "pipe draft begin");
    HY4_STEP(hy4s_mtp(s, q, 1, true), "pipe draft step");
    HY4_STEP(ds4_gpu_hy4_argmax_map_tensor(s->ids, s->logits, VV, s->dh_on ? s->dh_map : NULL, s->dp_pick, 0) != 0, "pipe draft pick");
    HY4_STEP(ds4_gpu_tensor_copy_compute(s->mhin, 0, s->mhout, 0, (uint64_t)E * 4), "pipe draft state");
    if (ok) { h[0] = ds4_gpu_hy4_commit_async(); ok = h[0] != NULL; }
    hy4s_free_views(s);
    while (ok) {
        const bool more = k + 1 < cap && q + k + 3 < lim;
        if (more) {
            s->ids_gpu = true; s->logits = L[(k + 1) & 1]; s->irows_n = RN[(k + 1) & 1];
            HY4_STEP(ds4_gpu_begin_commands(), "pipe draft begin");
            HY4_STEP(hy4s_mtp(s, q + k + 1, 1, true), "pipe draft step");
            HY4_STEP(ds4_gpu_hy4_argmax_map_tensor(s->ids, s->logits, VV, s->dh_on ? s->dh_map : NULL, s->dp_pick, k + 1) != 0, "pipe draft pick");
            HY4_STEP(ds4_gpu_tensor_copy_compute(s->mhin, 0, s->mhout, 0, (uint64_t)E * 4), "pipe draft state");
            if (ok) { h[(k + 1) & 1] = ds4_gpu_hy4_commit_async(); ok = h[(k + 1) & 1] != NULL; }
            hy4s_free_views(s);
            if (!ok) break;
        }
        ok = ds4_gpu_hy4_wait_async(h[k & 1]) != 0; h[k & 1] = NULL;
        if (!ok) break;
        int32_t gp = -1;
        ok = ds4_gpu_tensor_read(L[k & 1], 0, hb, (uint64_t)VV * 4) && ds4_gpu_tensor_read(s->dp_pick, (uint64_t)k * 4, &gp, 4);
        if (!ok) break;
        const uint32_t ai = hy4s_argmax(hb, VV);
        s->toks[q + k + 1] = s->dh_on ? s->dh_ids[ai] : (int32_t)ai;
        g_dp_steps++;
        bool stop = false;
        if (sthr > 0) {
            float se = 0.f;
            for (uint32_t i = 0; i < VV; i++) se += expf(hb[i] - hb[ai]);
            chain_p *= 1.0 / (double)se;
            if (chain_p < sthr) stop = true;
        }
        if (stop) { if (more) g_dp_wasted++; break; }
        k++;
        if (!more) break;
        if ((uint32_t)gp != ai) { g_dp_mismatch++; g_dp_wasted++; break; }
    }
    for (int i = 0; i < 2; i++) if (h[i]) { if (!ds4_gpu_hy4_wait_async(h[i])) ok = false; h[i] = NULL; }
    s->ids_gpu = false; s->logits = L0; s->irows_n = RN[0];
    *k_out = k;
    return ok;
}

/* HY4V_LORA (llms 12-08): THE ACT ADAPTER ON attn_output, as the serving engine applies it at run time -- y = W x + (alpha / rank) B (A x), from a
 * LoRA GGUF of F32 'blk.L.attn_output.weight.lora_a' (ne (in, r): r rows of in) and '.lora_b' (ne (r, E): E rows of r) and adapter.lora.alpha
 * (actstop8e: layers 38-41, rank 8, alpha 8). HY4_LORA_SCALE multiplies the scale (default 1). Unset or empty: no adapter. */
static bool hy4_gguf_skip(FILE *f, uint32_t t) {
    static const uint8_t sz[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (t == 8) { uint64_t n; if (fread(&n, 8, 1, f) != 1) return false; return fseeko(f, (off_t)n, SEEK_CUR) == 0; }
    if (t == 9) {
        uint32_t et; uint64_t n;
        if (fread(&et, 4, 1, f) != 1 || fread(&n, 8, 1, f) != 1) return false;
        if (et == 8) { for (uint64_t i = 0; i < n; i++) if (!hy4_gguf_skip(f, 8)) return false; return true; }
        if (et > 12 || !sz[et]) return false;
        return fseeko(f, (off_t)(n * sz[et]), SEEK_CUR) == 0;
    }
    if (t > 12 || !sz[t]) return false;
    return fseeko(f, sz[t], SEEK_CUR) == 0;
}
static bool hy4s_load_lora_path(hy4_spec_ctx *s, const char *path) {
    if (!path || !*path) return true;
    const uint32_t E = DS4_N_EMBD;
    FILE *f = fopen(path, "rb");
    char magic[4];
    uint32_t ver = 0, align = 32;
    uint64_t nt = 0, nkv = 0;
    float alpha = 0.0f;
    bool good = f && fread(magic, 1, 4, f) == 4 && memcmp(magic, "GGUF", 4) == 0 && fread(&ver, 4, 1, f) == 1 && fread(&nt, 8, 1, f) == 1 && fread(&nkv, 8, 1, f) == 1 && nt <= 256;
    char key[256];
    for (uint64_t i = 0; good && i < nkv; i++) {
        uint64_t kl = 0; uint32_t t = 0;
        good = fread(&kl, 8, 1, f) == 1 && kl < sizeof key && fread(key, 1, kl, f) == kl && fread(&t, 4, 1, f) == 1;
        if (!good) break;
        key[kl] = 0;
        if (strcmp(key, "adapter.lora.alpha") == 0 && t == 6) good = fread(&alpha, 4, 1, f) == 1;
        else if (strcmp(key, "general.alignment") == 0 && t == 4) good = fread(&align, 4, 1, f) == 1 && align > 0;
        else good = hy4_gguf_skip(f, t);
    }
    char names[256][96];
    uint64_t dims[256][2], offs[256];
    uint32_t types[256], nds[256];
    for (uint64_t i = 0; good && i < nt; i++) {
        uint64_t nl = 0;
        good = fread(&nl, 8, 1, f) == 1 && nl < 96 && fread(names[i], 1, nl, f) == nl && fread(&nds[i], 4, 1, f) == 1 && nds[i] >= 1 && nds[i] <= 4;
        if (!good) break;
        names[i][nl] = 0;
        uint64_t d[4] = { 1, 1, 1, 1 };
        good = fread(d, 8, nds[i], f) == nds[i] && fread(&types[i], 4, 1, f) == 1 && fread(&offs[i], 8, 1, f) == 1;
        dims[i][0] = d[0]; dims[i][1] = d[1];
    }
    const off_t hdr = good ? ftello(f) : 0, data0 = (hdr + align - 1) / align * align;
    uint32_t n_layers = 0, rank = 0;
    for (uint64_t i = 0; good && i < nt; i++) {
        unsigned L = 0; char which = 0;
        if (sscanf(names[i], "blk.%u.attn_output.weight.lora_%c", &L, &which) != 2 || which != 'a' || L >= DS4_MAX_LAYER) continue;
        char bname[96];
        snprintf(bname, sizeof bname, "blk.%u.attn_output.weight.lora_b", L);
        uint64_t j = 0;
        while (j < nt && strcmp(names[j], bname) != 0) j++;
        const uint32_t in = (uint32_t)dims[i][0], r = (uint32_t)dims[i][1];
        good = j < nt && types[i] == 0 && types[j] == 0 && nds[i] == 2 && nds[j] == 2 && dims[j][0] == r && dims[j][1] == E && r >= 1 && r <= 32 && (rank == 0 || rank == r);
        if (!good) { fprintf(stderr, "hy4 lora: %s / %s shapes or types are not (in, r) / (r, %u) F32\n", names[i], bname, E); break; }
        rank = r;
        float *ha = malloc((uint64_t)in * r * 4), *hbm = malloc((uint64_t)E * r * 4);
        good = ha && hbm && fseeko(f, data0 + (off_t)offs[i], SEEK_SET) == 0 && fread(ha, 4, (size_t)in * r, f) == (size_t)in * r &&
               fseeko(f, data0 + (off_t)offs[j], SEEK_SET) == 0 && fread(hbm, 4, (size_t)E * r, f) == (size_t)E * r;
        if (good) {
            s->lora_a[L] = ds4_gpu_tensor_alloc((uint64_t)in * r * 4);
            s->lora_b[L] = ds4_gpu_tensor_alloc((uint64_t)E * r * 4);
            good = s->lora_a[L] && s->lora_b[L] && ds4_gpu_tensor_write(s->lora_a[L], 0, ha, (uint64_t)in * r * 4) && ds4_gpu_tensor_write(s->lora_b[L], 0, hbm, (uint64_t)E * r * 4);
            s->lora_ha[L] = ha; s->lora_hb[L] = hbm; s->lora_in[L] = in;
            n_layers++;
        }
    }
    if (f) fclose(f);
    if (good && n_layers) {
        float mul = 1.0f;
        { const char *v = getenv("HY4_LORA_SCALE"); if (v && *v) mul = (float)atof(v); }
        s->lora_r = rank;
        s->lora_scale = (alpha > 0.0f ? alpha / (float)rank : 1.0f) * mul;
        s->lt = ds4_gpu_tensor_alloc((uint64_t)s->C * rank * 4);
        good = s->lt != NULL;
    }
    fprintf(stderr, "hy4 lora: %s %s -- %u layers, rank %u, alpha %.2f, scale %.4f\n", good && n_layers ? "LOADED" : "NOT LOADED", path, n_layers, rank, alpha, s->lora_scale);
    return good && n_layers > 0;
}
static bool hy4s_load_lora(hy4_spec_ctx *s) {
    const char *p2 = getenv("HY4V_LORA2");
    if (!p2 || !*p2) return hy4s_load_lora_path(s, getenv("HY4V_LORA"));
    if (!hy4s_load_lora_path(s, p2)) return false;
    const uint32_t r2 = s->lora_r; const float sc2 = s->lora_scale;
    for (uint32_t L = 0; L < DS4_MAX_LAYER; L++) {
        s->lora2_a[L] = s->lora_a[L]; s->lora2_b[L] = s->lora_b[L]; s->lora_a[L] = NULL; s->lora_b[L] = NULL;
        free(s->lora_ha[L]); free(s->lora_hb[L]); s->lora_ha[L] = NULL; s->lora_hb[L] = NULL;
    }
    if (!hy4s_load_lora_path(s, getenv("HY4V_LORA"))) return false;
    s->lora2_scale = sc2; s->lora_first = DS4_MAX_LAYER;
    for (uint32_t L = 0; L < DS4_MAX_LAYER; L++) {
        if ((s->lora_a[L] != NULL) != (s->lora2_a[L] != NULL)) { fprintf(stderr, "hy4 lora: the two adapters cover different layers (%u)\n", L); return false; }
        if (s->lora_a[L] && L < s->lora_first) s->lora_first = L;
    }
    if (s->lora_r != r2) { fprintf(stderr, "hy4 lora: the two adapters' ranks differ (%u, %u)\n", s->lora_r, r2); return false; }
    atexit(hy4_lora_switch_report);
    fprintf(stderr, "hy4 lora switch: HY4V_LORA2 %s beside HY4V_LORA (scales %.4f / %.4f), first layer %u, switch file %s\n", p2, s->lora_scale, s->lora2_scale, s->lora_first, getenv("HY4_LORA_SWITCH") ? getenv("HY4_LORA_SWITCH") : "(none)");
    return true;
}

/* the spec context's GPU buffers for chunks of s->C rows over s->NT positions, and the draft shortlist head (HY4_DRAFT_HEAD_BIN) --
 * llms 12-08: one setup for hy4_spec_seq and hy4_serve; messages to stderr (the serve protocol owns stdout) */
/* the packs named by HY4_Q6U6_FILES (a comma list): each mapped read-only and wrapped as one Metal buffer; every Q6_K tensor [K, M] whose name a model
 * tensor carries enters the table. A named file that does not load stops the setup (a session must not run the U8 weights unawares). */
static bool hy4q6_load(ds4_model *m) {
    const char *list = getenv("HY4_Q6U6_FILES");
    if (!list || !*list) return true;
    g_hy4q6_slots = m->n_tensors;
    g_hy4q6_slot = malloc(g_hy4q6_slots * sizeof(int16_t));
    if (!g_hy4q6_slot) return false;
    for (uint64_t i = 0; i < g_hy4q6_slots; i++) g_hy4q6_slot[i] = -1;
    char *dup = strdup(list), *save = NULL;
    bool good = dup != NULL;
    static char names[1024][96];
    static uint64_t dims[1024][2], offs[1024];
    static uint32_t types[1024], nds[1024];
    for (char *path = good ? strtok_r(dup, ",", &save) : NULL; good && path; path = strtok_r(NULL, ",", &save)) {
        FILE *f = fopen(path, "rb");
        char magic[4];
        uint32_t ver = 0, align = 32;
        uint64_t nt = 0, nkv = 0;
        good = f && fread(magic, 1, 4, f) == 4 && memcmp(magic, "GGUF", 4) == 0 && fread(&ver, 4, 1, f) == 1 && fread(&nt, 8, 1, f) == 1 &&
               fread(&nkv, 8, 1, f) == 1 && nt <= 1024;
        char key[256];
        for (uint64_t i = 0; good && i < nkv; i++) {
            uint64_t kl = 0; uint32_t t = 0;
            good = fread(&kl, 8, 1, f) == 1 && kl < sizeof key && fread(key, 1, kl, f) == kl && fread(&t, 4, 1, f) == 1;
            if (!good) break;
            key[kl] = 0;
            if (strcmp(key, "general.alignment") == 0 && t == 4) good = fread(&align, 4, 1, f) == 1 && align > 0;
            else good = hy4_gguf_skip(f, t);
        }
        for (uint64_t i = 0; good && i < nt; i++) {
            uint64_t nl = 0;
            good = fread(&nl, 8, 1, f) == 1 && nl < 96 && fread(names[i], 1, nl, f) == nl && fread(&nds[i], 4, 1, f) == 1 && nds[i] >= 1 && nds[i] <= 4;
            if (!good) break;
            names[i][nl] = 0;
            uint64_t d[4] = { 1, 1, 1, 1 };
            good = fread(d, 8, nds[i], f) == nds[i] && fread(&types[i], 4, 1, f) == 1 && fread(&offs[i], 8, 1, f) == 1;
            dims[i][0] = d[0]; dims[i][1] = d[1];
        }
        const off_t hdr = good ? ftello(f) : 0, data0 = (hdr + align - 1) / align * align;
        struct stat st;
        good = good && fstat(fileno(f), &st) == 0;
        void *map = good ? mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fileno(f), 0) : MAP_FAILED;
        if (f) fclose(f);
        good = good && map != MAP_FAILED;
        const int fb = good ? ds4_gpu_hy4_q6_attach(map, (uint64_t)st.st_size) : -1;
        good = good && fb >= 0;
        int used = 0;
        for (uint64_t i = 0; good && i < nt; i++) {
            if (types[i] != 14 || nds[i] != 2) continue;
            const uint64_t K = dims[i][0], M = dims[i][1], off = (uint64_t)data0 + offs[i];
            if ((K % 32u) || (M % 32u) || off + M * K * 13u / 16u > (uint64_t)st.st_size) {
                fprintf(stderr, "hy4 q6u6: %s: a shape or extent outside the file\n", names[i]); good = false; break;
            }
            ds4_tensor *t = model_find_tensor(m, names[i]);
            if (!t) continue;
            const uint64_t ti = (uint64_t)(t - m->tensors);
            if (ti >= g_hy4q6_slots || g_hy4q6_n >= 1024) { good = false; break; }
            g_hy4q6[g_hy4q6_n] = (hy4q6_ent){ fb, off, (uint32_t)K, (uint32_t)M };
            g_hy4q6_slot[ti] = (int16_t)g_hy4q6_n++;
            used++;
        }
        if (good) g_hy4q6_files++;
        fprintf(stderr, "hy4 q6u6: %s %s -- %d of %llu tensors\n", good ? "LOADED" : "NOT LOADED", path, used, (unsigned long long)nt);
    }
    free(dup);
    if (good && g_hy4q6_n) atexit(hy4q6_report);
    return good && g_hy4q6_n > 0;
}

/* HY4_VIEW_CUT (llms 12-08, apply_viewcut.py; off unless set): the model as two spans cut at the tensor start nearest the middle of its tensor data, one
 * Metal view a span, instead of two views overlapping by the 4 GiB fallback (the serve passed no largest-tensor size) -- the overlap counts against the
 * GPU's wired limit (hy4_dsview_job). Exact: the same bytes reach the same kernels. */
static int hy4_name_layer(ds4_str s) {
    if (s.len < 6 || memcmp(s.ptr, "blk.", 4) != 0) return -1;
    int v = 0; uint64_t i = 4;
    for (; i < s.len && s.ptr[i] >= '0' && s.ptr[i] <= '9'; i++) v = v * 10 + (s.ptr[i] - '0');
    return (i > 4 && i < s.len && s.ptr[i] == '.') ? v : -1;
}
/* Use the very same spans for memory admission and Metal. Only complete
 * LT12 tensors are omitted, never any part of the MTP or the dense path. */
static void hy4_plan_stream(const ds4_model *m) {
    memset(&g_hy4_stream, 0, sizeof g_hy4_stream);
    const char *opt = getenv("DS4_M1_STREAM_LAYERS");
    if (!opt || !*opt || !strcmp(opt, "0")) return;
    const uint32_t first = g_ds4_shape.n_leading_dense;
    unsigned long layers = g_hy4.n_trunk - first;
    if (strcmp(opt, "all")) {
        char *end;
        layers = strtoul(opt, &end, 10);
        if (*end) ds4_die("Hy4: expected a layer count or all");
    }
    if (!layers || layers > HY4_STREAM_MAX || first + layers > g_hy4.n_trunk ||
        !g_hy4.expert_lt12 || DS4_N_EXPERT != HY4_STREAM_NE || g_hy4.n_latent != 1536 || DS4_N_FF_EXP != 1536)
        ds4_die("Hy4: unsupported stream plan");
    /* This directory also drives reads at inference. A layer cannot be
     * excluded from residency and then take the resident kernel path. */
    const char *names[] = {"blk.%u.ffn_gate_exps.weight", "blk.%u.ffn_up_exps.weight", "blk.%u.ffn_down_exps.weight"};
    const uint64_t bank = (uint64_t)HY4_STREAM_STRIDE * HY4_STREAM_NE;
    uint64_t omitted[3*HY4_STREAM_MAX];
    uint32_t n = 0;
    for (uint32_t il=first; il<first+layers; ++il) {
        for (unsigned b=0; b<3; ++b) {
            const ds4_tensor *t = required_tensorf(m, names[b], il);
            if (t->type != 16 || t->bytes != bank || t->abs_offset > m->size || bank > m->size - t->abs_offset)
                ds4_die("Hy4: invalid LT12 extent");
            g_hy4_stream.source[il][b] = t->abs_offset;
            g_hy4_stream.slot[il][b] = hy4_bank_slot(b, g_hy4_lru.scratch ? 0 : t->abs_offset, HY4_STREAM_STRIDE, vm_kernel_page_size);
            uint32_t k=n++;
            while (k && omitted[k-1] > t->abs_offset) { omitted[k] = omitted[k-1]; --k; }
            omitted[k] = t->abs_offset;
        }
    }
    uint64_t pos = m->tensor_data_pos;
    for (uint32_t i=0; i<=n; ++i) {
        uint64_t hi = i==n ? m->size : omitted[i];
        if (hi < pos) ds4_die("Hy4: overlapping expert extents");
        if (hi > pos) {
            uint32_t j=g_hy4_stream.count++;
            g_hy4_stream.offsets[j]=pos;
            g_hy4_stream.sizes[j]=hi-pos;
        }
        if (i<n) pos=hi+bank;
    }
    for (uint64_t i=0; i<m->n_tensors; ++i) {
        const ds4_tensor *t = &m->tensors[i];
        if (t->abs_offset < m->size && t->bytes <= m->size - t->abs_offset &&
            t->bytes > g_hy4_stream.max_tensor) g_hy4_stream.max_tensor=t->bytes;
    }
    /* Charge one reusable triple, both rounded ends of every span and
     * headroom for the Metal view split at maxBufferLength. */
    uint64_t credit = (n-3)*bank;
    uint64_t debit = (2ull*g_hy4_stream.count + 3)*vm_kernel_page_size + 2*g_hy4_stream.max_tensor;
    g_hy4_stream.overlap = getenv("DS4_M1_IO_OVERLAP") != NULL;
    g_hy4_stream.layers = (unsigned)layers;
    g_hy4_stream.saved = credit > debit ? credit - debit : 0;
    fprintf(stderr,"hy4: %lu streamed layers, %u spans, %.3f GiB less planned RAM\n",
            layers, g_hy4_stream.count, g_hy4_stream.saved / 1073741824.0);
}

static int hy4_map_model(ds4_model *m) {
    if (g_hy4_stream.count) {
        g_hy4_stream.banks[0] = ds4_gpu_tensor_alloc(hy4_bank_bytes());
        if (g_hy4_stream.capacity > 1)
            g_hy4_stream.owner[0] = calloc(hy4_bank_bytes()/vm_kernel_page_size, 1);
        return g_hy4_stream.banks[0] && ds4_gpu_set_model_map_spans(m->map, m->size,
            g_hy4_stream.offsets, g_hy4_stream.sizes, g_hy4_stream.count, g_hy4_stream.max_tensor);
    }
    const char *e = getenv("HY4_VIEW_CUT");
    if (!e || atoi(e) == 0) return ds4_gpu_set_model_map(m->map, m->size);
    const uint64_t lo = m->tensor_data_pos, hi = m->size, mid = lo + (hi - lo) / 2;
    uint64_t cut = hi, any = hi, maxb = 0;
    /* the cut: the first tensor at or past the middle that opens a new layer (its predecessor in the file belongs to another blk.N), so no range bound
     * across a layer's tensors can straddle it; any tensor start past the middle if no layer boundary is found */
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        const ds4_tensor *t = &m->tensors[i];
        if (t->bytes == 0 || t->abs_offset < lo || t->abs_offset >= hi || t->bytes > hi - t->abs_offset) continue;   /* only tensors inside the mapped range: the n-gram table of the second shard is not */
        if (t->bytes > maxb) maxb = t->bytes;
        if (t->abs_offset < mid) continue;
        if (t->abs_offset < any) any = t->abs_offset;
        if (t->abs_offset >= cut) continue;
        const ds4_tensor *prev = NULL;
        for (uint64_t j = 0; j < m->n_tensors; j++) {
            const ds4_tensor *u = &m->tensors[j];
            if (u->bytes == 0 || u->abs_offset < lo || u->abs_offset >= hi || u->bytes > hi - u->abs_offset) continue;
            if (u->abs_offset < t->abs_offset && (!prev || u->abs_offset > prev->abs_offset)) prev = u;
        }
        if (prev && hy4_name_layer(prev->name) != hy4_name_layer(t->name)) cut = t->abs_offset;
    }
    if (cut >= hi) cut = any;
    if (cut <= lo || cut >= hi || maxb == 0) return ds4_gpu_set_model_map(m->map, m->size);
    const uint64_t offs[2] = { lo, cut }, sizes[2] = { cut - lo, hi - cut };
    fprintf(stderr, "hy4 views: the model as two spans cut at %.3f GiB (%.3f + %.3f GiB; largest tensor %.3f GiB)\n",
            cut / 1073741824.0, sizes[0] / 1073741824.0, sizes[1] / 1073741824.0, maxb / 1073741824.0);
    /* HY4_VIEW_GAPS=1 (llms 12-09, apply_viewgaps.py; off unless set): split the two spans at every stretch of 16 MiB or more no tensor occupies */
    static int vg = -1;
    if (vg < 0) { const char *v_ = getenv("HY4_VIEW_GAPS"); vg = v_ && atoi(v_) != 0; }
    if (vg) {
        uint64_t ne_ = 0;
        uint64_t *st_ = malloc(m->n_tensors * 16u);
        if (st_) {
            for (uint64_t i = 0; i < m->n_tensors; i++) {
                const ds4_tensor *t = &m->tensors[i];
                if (t->bytes == 0 || t->abs_offset < lo || t->abs_offset >= hi || t->bytes > hi - t->abs_offset) continue;
                st_[2 * ne_] = t->abs_offset; st_[2 * ne_ + 1] = t->abs_offset + t->bytes; ne_++;
            }
            for (uint64_t i = 1; i < ne_; i++) {   /* insertion sort by start (~1,700 extents) */
                const uint64_t a_ = st_[2 * i], b_ = st_[2 * i + 1]; uint64_t j = i;
                while (j > 0 && st_[2 * (j - 1)] > a_) { st_[2 * j] = st_[2 * (j - 1)]; st_[2 * j + 1] = st_[2 * (j - 1) + 1]; j--; }
                st_[2 * j] = a_; st_[2 * j + 1] = b_;
            }
            uint64_t go_[64], ge_[64]; uint32_t ng_ = 0, gaps_ = 0; uint64_t gapb_ = 0, endmax_ = ne_ ? st_[1] : lo;
            for (uint64_t i = 1; i < ne_ && ng_ < 64; i++) {
                if (st_[2 * i] > endmax_ && st_[2 * i] - endmax_ >= (16ull << 20)) { go_[ng_] = endmax_; ge_[ng_] = st_[2 * i]; gapb_ += st_[2 * i] - endmax_; ng_++; }
                if (st_[2 * i + 1] > endmax_) endmax_ = st_[2 * i + 1];
            }
            free(st_);
            uint64_t so_[72], ss_[72]; uint32_t ns_ = 0;
            const uint64_t ba_[2] = { lo, cut }, bb_[2] = { cut, hi };
            for (int k = 0; k < 2; k++) {
                uint64_t a_ = ba_[k];
                for (uint32_t g = 0; g < ng_; g++) {
                    if (go_[g] >= bb_[k] || ge_[g] <= a_) continue;
                    if (go_[g] > a_) { so_[ns_] = a_; ss_[ns_] = go_[g] - a_; ns_++; }
                    a_ = ge_[g]; gaps_++;
                }
                if (bb_[k] > a_) { so_[ns_] = a_; ss_[ns_] = bb_[k] - a_; ns_++; }
            }
            uint64_t tot_ = 0;
            for (uint32_t i = 0; i < ns_; i++) tot_ += ss_[i];
            fprintf(stderr, "hy4 views: %u gaps of 16 MiB or more skipped (%.3f GiB): the model as %u spans, %.3f GiB mapped\n", gaps_, gapb_ / 1073741824.0, ns_, tot_ / 1073741824.0);
            if (ng_ > 0) return ds4_gpu_set_model_map_spans(m->map, m->size, so_, ss_, ns_, maxb);
        }
    }
    return ds4_gpu_set_model_map_spans(m->map, m->size, offs, sizes, 2, maxb);
}

static bool hy4s_setup(hy4_spec_ctx *s) {
    ds4_model *m = s->m;
    const ds4_weights *w = s->w;
    const uint32_t E = DS4_N_EMBD, HC = DS4_N_HC, NS = 2 * HC + HC * HC, QR = DS4_N_LORA_Q, KVL = DS4_N_KV_LORA,
                   KD = DS4_N_KV_LORA + DS4_N_ROT, HK = DS4_N_KEY_MLA, HV = DS4_N_VALUE_MLA, NHMAX = DS4_N_HEAD,
                   FF = g_ds4_shape.n_ff_dense, V = DS4_N_VOCAB, IH = DS4_N_INDEXER_HEAD, IN = DS4_N_INDEXER_HEAD_DIM,
                   NL = g_hy4.n_trunk, NE = DS4_N_EXPERT, NU = DS4_N_EXPERT_USED, LAT = g_hy4.n_latent, FFX = DS4_N_FF_EXP,
                   NPLE = g_hy4.n_ple_layers, PLEW = DS4_N_PLE_HEADS * DS4_N_PLE_HEAD_DIM, W12 = LAT > FFX ? LAT : FFX,
                   C = s->C, NT = s->NT, NG = s->NG;
    (void)NE;
    bool ok = true;
    int32_t *iota = malloc((uint64_t)NG * 4);
    if (!iota) return false;
    for (uint32_t i = 0; i < NG; i++) iota[i] = (int32_t)i;
#define HY4_A(n) ds4_gpu_tensor_alloc((uint64_t)(n) * 4)
    s->ids = HY4_A(C); s->emb = HY4_A(C * E); s->x = HY4_A(C * HC * E); s->x1 = HY4_A(C * HC * E); s->flat = HY4_A(C * HC * E);
    s->mix = HY4_A(C * 2 * HC); s->spa = HY4_A(C * NS); s->spf = HY4_A(C * NS); s->cur = HY4_A(C * E); s->nrm = HY4_A(C * E);
    s->qa = HY4_A(C * QR); s->qr = HY4_A(C * QR); s->kvc = HY4_A(C * KD); s->kvn = HY4_A(C * KVL); s->krow = HY4_A(C * KD);
    s->qh = HY4_A(C * NHMAX * HK); s->qabs = HY4_A(C * NHMAX * KD); s->lat = HY4_A(C * NHMAX * KVL); s->kqv = HY4_A(C * NHMAX * HV);
    s->gate = HY4_A(C * NHMAX * HV); s->ao = HY4_A(C * E); s->aout = HY4_A(C * E); s->gg = HY4_A(C * FF); s->uu = HY4_A(C * FF);
    s->hm = HY4_A(C * FF); s->dd = HY4_A(C * E); s->fo = HY4_A(C * E);
    /* HY4_LOGITS_NEED=1 (llms 12-08, apply_logitsneed.py; off unless set): the logits buffer sized to the rows a pass reads (16) instead of the chunk's C,
     * unless the teacher-forced dump wants every prompt row; exact (the rows beyond were never read), 0.47 MB a chunk row freed */
    { const char *ln_ = getenv("HY4_LOGITS_NEED"), *td_ = getenv("HY4_TF_DUMP");
      g_hy4_logits_rows = (ln_ && atoi(ln_) != 0 && !(td_ && *td_)) ? (C < 16u ? C : 16u) : C;
      if (g_hy4_logits_rows != C) fprintf(stderr, "hy4 logits: %u rows a pass (the chunk %u)\n", g_hy4_logits_rows, C);
      s->logits = HY4_A((uint64_t)g_hy4_logits_rows * V); }
    s->logits2 = HY4_A(V); s->dp_pick = HY4_A(16); s->irows_n2 = HY4_A(16);
    s->ekv = HY4_A(C * (HC + 1) * E); s->evn = HY4_A(E); s->evnr = HY4_A(C * E); s->erows = HY4_A(NPLE * C * PLEW);
    s->rlog = HY4_A(C * NE); s->probs = HY4_A(C * NE); s->sel = HY4_A(C * NU); s->wts = HY4_A(C * NU); s->rin = HY4_A(C * LAT);
    s->acc = HY4_A(C * LAT); s->part = HY4_A(LAT); s->sg = HY4_A(NU * FFX); s->su = HY4_A(NU * FFX); s->smid = HY4_A(NU * FFX);
    s->sexp = HY4_A(NU * LAT); s->rup = HY4_A(C * E); s->hg = HY4_A(C * FFX); s->hu = HY4_A(C * FFX); s->hmx = HY4_A(C * FFX);
    s->sh = HY4_A(C * E); s->sum = HY4_A(C * E);
    /* HY4_FOOTPRINT=1 (llms 12-08, apply_footprint.py; off unless set): under the T-MAC expert form (HY4_LT12_FORM 4, the default) xe12 / xo12 are never
     * bound (ds4_gpu_hy4_lt12_moe_rows_tensor's form-4 branch): 16 floats each instead of C x NU x W12 (192 MiB at C 1,024) */
    { const char *fp_ = getenv("HY4_FOOTPRINT"), *lf_ = getenv("HY4_LT12_FORM"); const bool fp4_ = fp_ && atoi(fp_) != 0 && (!(lf_ && *lf_) || atoi(lf_) == 4);
      s->xe12 = HY4_A(fp4_ ? 16u : C * NU * W12); s->xo12 = HY4_A(fp4_ ? 16u : C * NU * W12);
      if (fp4_) fprintf(stderr, "hy4 footprint: the forms-1-3 expert scratch at 16 floats\n"); }
    s->mid12 = HY4_A(C * NU * FFX); s->outs12 = HY4_A(C * NU * LAT); s->selk = HY4_A(C * NU); s->wtsk = HY4_A(C * NU);
    s->iscore_n = HY4_A((uint64_t)C * NG); s->ichosen_n = HY4_A((uint64_t)C * NG); s->irows_chk = getenv("HY4_IDX_CHECK") && atoi(getenv("HY4_IDX_CHECK")) ? HY4_A((uint64_t)C * NT) : NULL;
    s->ik = HY4_A(C * IN); s->ikn = HY4_A(C * IN); s->iq = HY4_A(C * IH * IN); s->iw = HY4_A(C * IH); s->iscore = HY4_A(NG);
    s->ichosen = HY4_A(NG); s->irows = HY4_A((uint64_t)C * NT); s->irows_n = HY4_A(C); s->iiota = HY4_A(NG);
    s->hnext = HY4_A(C * E); s->mx = HY4_A(C * E); s->mcat = HY4_A(C * 2 * E); s->mhin = HY4_A(C * E); s->mhout = HY4_A(C * E);
#undef HY4_A
    ok = s->ids && s->x && s->logits && s->mcat && s->mhout && s->outs12 && s->irows && s->iiota && s->iscore_n && s->ichosen_n &&
         ds4_gpu_tensor_write(s->iiota, 0, iota, (uint64_t)NG * 4);
    for (uint32_t il = 0; ok && il <= NL; il++) {
        const bool idx = il == NL || (g_hy4.indexed[il] && !g_hy4.window[il]);
        s->kbase[il] = 0;
        s->kcap[il] = hy4_kvring_on() && il < NL && g_hy4.window[il] ? hy4_kvring_cap(C, NT) : NT;
        s->kcache[il] = ds4_gpu_tensor_alloc((uint64_t)s->kcap[il] * KD * 4);
        ok = s->kcache[il] != NULL;
        s->kc16[il] = NULL;
        if (ok && ((hy4_kv16_on() && il < NL && g_hy4.window[il]) || ((hy4_fa2p_on() || getenv("HY4_KV16_IDX") != NULL) && idx))) {
            s->kc16[il] = ds4_gpu_tensor_alloc((uint64_t)(s->kcap[il] + 64u) * KD * 2);
            ok = s->kc16[il] != NULL && ds4_gpu_tensor_fill_f32(s->kc16[il], 0.0f, (uint64_t)(s->kcap[il] + 64u) * KD / 2) != 0;
        }
        if (ok && idx) {
            s->ivals[il] = ds4_gpu_tensor_alloc((uint64_t)NT * IN * 4);
            s->igates[il] = ds4_gpu_tensor_alloc((uint64_t)NT * IN * 4);
            s->ipool[il] = ds4_gpu_tensor_alloc((uint64_t)NG * IN * 4);
            ok = s->ivals[il] && s->igates[il] && s->ipool[il];
        }
    }
    for (uint32_t e = 0; ok && e < NPLE; e++) {
        const ds4_layer_weights *l = &w->layer[g_hy4.ple_layer[e]];
        s->ebias[e] = ds4_gpu_tensor_alloc((uint64_t)(HC + 1) * E * 4);
        ok = s->ebias[e] && ds4_gpu_tensor_write(s->ebias[e], 0, tensor_data(m, l->hy4_engram_kv_b), (uint64_t)(HC + 1) * E * 4);
    }
    if (!ok) { fprintf(stderr, "hy4 spec: GPU buffers not allocated\n"); free(iota); return false; }
    {   /* HY4_SESS_RESIDENCY (llms 12-08, apply_sessres.py; off unless set): the session's caches in one Metal residency set (see the patch's text) */
        const char *v_ = getenv("HY4_SESS_RESIDENCY");
        if (v_ && atoi(v_) != 0) {
            static ds4_gpu_tensor *rs_[6 * (DS4_MAX_LAYER + 1)];
            uint32_t nr_ = 0;
            for (uint32_t il = 0; il <= NL && nr_ + 5 <= 6 * (DS4_MAX_LAYER + 1); il++) {
                if (s->kcache[il]) rs_[nr_++] = s->kcache[il];
                if (s->kc16[il]) rs_[nr_++] = s->kc16[il];
                if (s->ivals[il]) rs_[nr_++] = s->ivals[il];
                if (s->igates[il]) rs_[nr_++] = s->igates[il];
                if (s->ipool[il]) rs_[nr_++] = s->ipool[il];
            }
            const int okr_ = ds4_gpu_weight_residency(rs_, nr_);
            fprintf(stderr, "hy4 residency: %u session caches in a residency set (%s)\n", nr_, okr_ ? "ok" : "FAILED");
        }
    }
    {   /* HY4_DRAFT_HEAD_BIN (llms 12-08): Neon's draft shortlist head -- header {0x48593444, K, n_embd, type 2 Q4_0 / 8 Q8_0}, K int32 ids, K rows;
         * Q4_0 rows widened to Q8_0 exactly (codes - 8 as int8, the same scale) so the per-head kernel runs them */
        const char *dp = getenv("HY4_DRAFT_HEAD_BIN");
        if (dp && *dp) {
            FILE *df = fopen(dp, "rb");
            uint32_t hdr[4] = { 0, 0, 0, 0 };
            bool good = df && fread(hdr, 4, 4, df) == 4 && hdr[0] == 0x48593444u && hdr[1] > 0 && hdr[1] < V && hdr[2] == E && (hdr[3] == 2u || hdr[3] == 8u);
            const uint32_t K = good ? hdr[1] : 0, nbl = E / 32u;
            int32_t *ids = good ? malloc((uint64_t)K * 4) : NULL, *inv = good ? malloc((uint64_t)V * 4) : NULL;
            uint8_t *raw = good ? malloc((uint64_t)K * nbl * (hdr[3] == 2u ? 18u : 34u)) : NULL, *q8 = good ? malloc((uint64_t)K * nbl * 34u) : NULL;
            good = good && ids && inv && raw && q8 && fread(ids, 4, K, df) == K && fread(raw, hdr[3] == 2u ? 18u : 34u, (uint64_t)K * nbl, df) == (uint64_t)K * nbl;
            if (good) {
                for (uint32_t i = 0; i < V; i++) inv[i] = -1;
                for (uint32_t j = 0; good && j < K; j++) { if (ids[j] < 0 || (uint32_t)ids[j] >= V || inv[ids[j]] >= 0) good = false; else inv[ids[j]] = (int32_t)j; }
            }
            if (good && hdr[3] == 2u) {
                for (uint64_t bI = 0; bI < (uint64_t)K * nbl; bI++) {
                    const uint8_t *src = raw + bI * 18u; uint8_t *dst = q8 + bI * 34u;
                    dst[0] = src[0]; dst[1] = src[1];
                    for (int j = 0; j < 16; j++) { dst[2 + j] = (uint8_t)(int8_t)((src[2 + j] & 15) - 8); dst[18 + j] = (uint8_t)(int8_t)((src[2 + j] >> 4) - 8); }
                }
            } else if (good) memcpy(q8, raw, (uint64_t)K * nbl * 34u);
            if (good) {
                s->dh_w = ds4_gpu_tensor_alloc((uint64_t)K * nbl * 34u);
                good = s->dh_w && ds4_gpu_tensor_write(s->dh_w, 0, q8, (uint64_t)K * nbl * 34u);
            }
            if (df) fclose(df);
            free(raw); free(q8);
            if (good) { s->dh_ids = ids; s->dh_inv = inv; s->dh_k = K; s->dh_on = true; s->dh_map = ds4_gpu_tensor_alloc((uint64_t)K * 4); if (s->dh_map) ds4_gpu_tensor_write(s->dh_map, 0, ids, (uint64_t)K * 4); fprintf(stderr, "hy4 spec: draft shortlist head %u rows (%s, %s)\n", K, hdr[3] == 2u ? "Q4_0 widened to Q8_0" : "Q8_0", dp); }
            else { free(ids); free(inv); fprintf(stderr, "hy4 spec: draft shortlist head NOT loaded from %s (bad file)\n", dp); free(iota); return false; }
        }
    }
    free(iota);
    /* the act adapter, when HY4V_LORA names one: a named file that does not load stops the setup (a session must not run the base model unawares) */
    /* the 6-bit packs, when HY4_Q6U6_FILES names them (apply_q6u6.py) */
    if (!hy4q6_load(m)) return false;
    if (!hy4s_load_lora(s)) return false;
    return true;
}

/* HY4_SPEC_DELTA "d_think,d_out" + HY4_SAFE_TOKENS FILE (llms 12-08, apply_neartie.py; off unless both are set): the serving default's near-tie acceptance
 * (the vendor driver's NEON_SPEC_DELTA, hy4s_922 lines ~1960-2000): a verify row whose argmax is not the draft still accepts the draft when the draft's logit
 * is within d of the top -- d_think inside a think block, d_out outside -- and both tokens are safe (one byte an id: no special token, no digit or operator) */
static float g_nt_dthink = 0.f, g_nt_dout = 0.f;
static uint8_t *g_nt_safe = NULL;
static uint32_t g_nt_nsafe = 0;
static uint64_t g_nt_exact = 0, g_nt_relaxed = 0;
static double g_nt_gap = 0.0;
static int g_nt_init = 0;
static void hy4_nt_report(void) { fprintf(stderr, "hy4 near-tie: exact %llu relaxed %llu gap sum %.4f\n", (unsigned long long)g_nt_exact, (unsigned long long)g_nt_relaxed, g_nt_gap); }
static void hy4_nt_setup(void) {
    if (g_nt_init) return;
    g_nt_init = 1;
    const char *d = getenv("HY4_SPEC_DELTA"), *f = getenv("HY4_SAFE_TOKENS");
    if (!d || !*d || !f || !*f) return;
    float a = 0.f, b = 0.f;
    if (sscanf(d, "%f,%f", &a, &b) < 1) return;
    FILE *fp = fopen(f, "rb");
    if (!fp) { fprintf(stderr, "hy4 near-tie: %s not readable -- off\n", f); return; }
    fseek(fp, 0, SEEK_END); const long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    uint8_t *t = sz > 0 ? malloc((size_t)sz) : NULL;
    if (!t || fread(t, 1, (size_t)sz, fp) != (size_t)sz) { fprintf(stderr, "hy4 near-tie: %s not read -- off\n", f); free(t); fclose(fp); return; }
    fclose(fp);
    g_nt_safe = t; g_nt_nsafe = (uint32_t)sz; g_nt_dthink = a > 0.f ? a : 0.f; g_nt_dout = b > 0.f ? b : 0.f;
    atexit(hy4_nt_report);
    fprintf(stderr, "hy4 near-tie: think %.3f, outside %.3f, %u ids in the safe table\n", g_nt_dthink, g_nt_dout, g_nt_nsafe);
}
static bool hy4_nt_think_of(const int32_t *t, uint32_t n) {
    for (uint32_t i = n; i > 0; i--) { if (t[i - 1] == 120029) return true; if (t[i - 1] == 120030) return false; }
    return false;
}
static void hy4_nt_track(int32_t tok, bool *th) { if (tok == 120029) *th = true; else if (tok == 120030) *th = false; }
static bool hy4_nt_accept(const float *row, uint32_t V, uint32_t a, int32_t dt, bool *th) {
    if ((int32_t)a == dt) { g_nt_exact++; hy4_nt_track(dt, th); return true; }
    const float lim = *th ? g_nt_dthink : g_nt_dout;
    if (!(lim > 0.f) || !g_nt_safe || dt < 0 || (uint32_t)dt >= V || (uint32_t)dt >= g_nt_nsafe || a >= g_nt_nsafe) return false;
    const float gap = row[a] - row[dt];
    if (gap > lim || !g_nt_safe[dt] || !g_nt_safe[a]) return false;
    g_nt_relaxed++; g_nt_gap += gap;
    return true;
}

/* HY4_GPU_ARGMAX (llms 12-10): the switch, its buffers and its exit line ('hy4 gpu argmax: P passes, R rows; checked C, differ D') */
static ds4_gpu_tensor *g_ga_out = NULL; static uint32_t g_ga_host[128]; static uint64_t g_ga_passes, g_ga_rows, g_ga_chk, g_ga_bad;
static void hy4_ga_report(void) { fprintf(stderr, "hy4 gpu argmax: %llu passes, %llu rows read as argmax; checked %llu rows against hy4s_argmax, %llu differ\n", (unsigned long long)g_ga_passes, (unsigned long long)g_ga_rows, (unsigned long long)g_ga_chk, (unsigned long long)g_ga_bad); }
static int hy4_ga_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("HY4_GPU_ARGMAX"); v = e && atoi(e) != 0; if (v) { fprintf(stderr, "hy4 gpu argmax: on (greedy rows with near-tie off read back as their argmax)\n"); atexit(hy4_ga_report); } } return v; }
static int hy4_ga_check(void) { static int v = -1; if (v < 0) { const char *e = getenv("HY4_GPU_ARGMAX_CHECK"); v = e && atoi(e) != 0; } return v; }

typedef struct { uint32_t ctx, chunk, draft; } hy4_serve_shape;

static hy4_serve_shape hy4_serve_dimensions(void) {
    uint32_t ctx = 32768, C = 64, cap = 7;
    { const char *v = getenv("HY4V_CTX"); if (v && atoi(v) >= 1024) ctx = (uint32_t)atoi(v); }
    { const char *v = getenv("HY4_SERVE_CHUNK"); if (v && atoi(v) >= 1) C = (uint32_t)atoi(v); }
    { const char *v = getenv("HY4_DRAFT_CAP"); if (v && *v) cap = (uint32_t)atoi(v); }
    if (cap > 15) cap = 15;
    if (C < cap + 1) C = cap + 1;
    if (C > 1024) C = 1024;   /* llms 12-08 (apply_bigchunk.py): every buffer is sized by C */
    return (hy4_serve_shape){ctx, C, cap};
}

#if defined(__APPLE__)
/* Price changes to the context-dependent caches against the measured 32k
 * preview. Only the requested resident n-gram payload counts toward the plan. */
static uint64_t hy4_context_storage(hy4_serve_shape shape, bool reference) {
    const uint64_t nt = (uint64_t)shape.ctx + shape.draft + 2, c = shape.chunk;
    const uint64_t groups = nt / g_hy4.kpool + 1;
    const uint64_t kd = DS4_N_KV_LORA + DS4_N_ROT, in = DS4_N_INDEXER_HEAD_DIM;
    const char *check = getenv("HY4_IDX_CHECK");
    const bool idx_check = !reference && check && atoi(check) != 0;
    uint64_t bytes = 4 * (nt * (1 + DS4_N_EMBD + c * (1 + idx_check)) + groups * (4 + 2*c));
    for (uint32_t il = 0; il <= g_hy4.n_trunk; ++il) {
        const bool window = il < g_hy4.n_trunk && g_hy4.window[il];
        const bool indexed = il == g_hy4.n_trunk || (!window && g_hy4.indexed[il]);
        uint64_t rows = nt;
        if (window && (reference || hy4_kvring_on())) {
            rows = reference ? hy4_kvring_rows(shape.chunk, (uint32_t)nt, 0)
                             : hy4_kvring_cap(shape.chunk, (uint32_t)nt);
        }
        bytes += 4 * kd * rows;
        if (reference ? window : ((window && hy4_kv16_on()) ||
            (indexed && (hy4_fa2p_on() || getenv("HY4_KV16_IDX")))))
            bytes += 2 * kd * (rows + 64);
        if (indexed) bytes += 4 * in * (2*nt + groups);
    }
    return bytes;
}

static uint64_t hy4_memory_plan(const ds4_model *m, bool resident_ngrams) {
    const hy4_serve_shape shape = hy4_serve_dimensions();
    /* The public 47,328,035,904-byte first shard requires 47.5 GiB at
     * admission on the workstation. m->size covers the mapped network and
     * final shard header. The 63 GB file-backed table is streamed by default. */
    const uint64_t reference_scratch = 47 * HY4_GIB + HY4_GIB / 2 - UINT64_C(47328035904);
    uint64_t planned = ds4_add_sat_u64(m->size, reference_scratch);
    const uint64_t actual = hy4_context_storage(shape, false);
    const uint64_t base = hy4_context_storage((hy4_serve_shape){32768, 1024, 7}, true);
    if (actual > base) planned = ds4_add_sat_u64(planned, actual - base);
    if (resident_ngrams && m->ngram_tensor)
        planned = ds4_add_sat_u64(planned, m->ngram_tensor->bytes);
    /* VERDICT 12-13 (JOURNAL 04:38): 3.09x and 6.01x on paired warm
     * requests. Cold sign differs. For persistent workers. */
    if (getenv("DS4_M1_POOL") && getenv("DS4_M1_STREAM_LAYERS")) {
        size_t n=HY4_RUN*HY4_STREAM_STRIDE+2*vm_kernel_page_size;
        if (posix_memalign((void **)&g_hy4_lru.scratch,vm_kernel_page_size,n))
            ds4_die("Hy4: cannot allocate staging scratch");
        planned=ds4_add_sat_u64(planned,n+sizeof g_hy4_lru);
    }
    hy4_plan_stream(m);
    if (g_hy4_stream.saved > planned) ds4_die("Hy4: invalid streaming budget");
    planned -= g_hy4_stream.saved;
    g_hy4_stream.capacity = 1;
    /* VERDICT 12-13 (JOURNAL 04:21): cold win vs 20 resident layers,
     * warm time tied. Keep opt-in. */
    const char *opt = getenv("DS4_M1_EXPERT_CACHE_MIB");
    if (!opt || !*opt || !g_hy4_stream.layers) return planned;
    char *end;
    unsigned long mib = strtoul(opt, &end, 10);
    if (*end || mib > 65536 || (HY4_STREAM_NE * HY4_STREAM_STRIDE) % vm_kernel_page_size ||
        HY4_STREAM_MAX > UINT8_MAX) ds4_die("Hy4: invalid expert cache");
    g_hy4_stream.striped = getenv("DS4_M1_CACHE_STRIPE") != NULL;
    uint64_t page = vm_kernel_page_size;
    uint64_t tags = ((hy4_bank_bytes()/page + page-1)/page)*page;
    hy4_vm_reading r;
    if (hy4_vm_sample(&r)) {
        for (unsigned n=g_hy4_stream.layers; n>1; --n) {
            uint64_t cost = (n-1)*hy4_bank_bytes() + n*tags;
            if (cost <= (mib<<20) && hy4_physical_fits(r, ds4_add_sat_u64(planned,cost+2*HY4_GIB))) {
                g_hy4_stream.capacity = n;
                return planned + cost;
            }
        }
    }
    return planned;
}
#endif

static int hy4_serve(ds4_model *m, const ds4_weights *w) {
    const uint32_t E = DS4_N_EMBD, V = DS4_N_VOCAB, KP = g_hy4.kpool, NPLE = g_hy4.n_ple_layers, PLEW = DS4_N_PLE_HEADS * DS4_N_PLE_HEAD_DIM;
    if (!ds4_gpu_init() || !hy4_map_model(m)) { fprintf(stderr, "hy4 serve: GPU setup failed\n"); return 1; }
    const hy4_serve_shape shape = hy4_serve_dimensions();
    const uint32_t ctx = shape.ctx, C = shape.chunk, cap = shape.draft;
    double sthr = 0.15;
    { const char *v = getenv("HY4_SPEC_THR"); if (v && *v) sthr = atof(v); }
    int32_t eog[8]; uint32_t n_eog = 0;
    {
        const char *v = getenv("HY4_SERVE_EOG");
        if (!v || !*v) v = "120025";
        const char *p = v;
        while (*p && n_eog < 8) { char *q; long t = strtol(p, &q, 10); if (q == p) break; eog[n_eog++] = (int32_t)t; p = *q == ',' ? q + 1 : q; }
    }
    hy4_e4m3_init();
    hy4_spec_ctx *s = &g_hy4_serve_ctx;
    memset(s, 0, sizeof *s);
    s->m = m; s->w = w; s->C = C; s->NT = ctx + cap + 2; s->NG = s->NT / KP + 1;
    s->toks = calloc(s->NT, 4);
    s->rn = malloc((uint64_t)C * 4);
    /* Prefill returns one row, draft one, verify at most cap + 1. */
    g_hy4_host.logits = malloc((uint64_t)(cap + 1) * V * sizeof(float));
    g_hy4_host.zero = calloc(E, sizeof(float));
    g_hy4_host.request = malloc((uint64_t)ctx * sizeof(int32_t));
    g_hy4_host.ng_ok = malloc((size_t)C * NPLE);
    g_hy4_host.ng_group = dispatch_group_create();
    float *hb = g_hy4_host.logits, *zero = g_hy4_host.zero;
    int32_t *req = g_hy4_host.request;
    if (!s->toks || !s->rn || !hb || !zero || !req || !g_hy4_host.ng_ok || !g_hy4_host.ng_group) { fprintf(stderr, "hy4 serve: host buffers not allocated\n"); return 1; }
    if (!hy4s_setup(s)) { fprintf(stderr, "hy4 serve: GPU buffers or the draft head not set up\n"); return 1; }
    /* The previous trunk has completed before the next gather starts. The
     * workers fill disjoint [module, row] slots and join before GPU encoding. */
    const char *ng_direct = getenv("HY4_NGRAM_DIRECT");
    if (ng_direct && atoi(ng_direct)) {
        s->rb = ds4_gpu_tensor_contents(s->erows);
        s->erows_direct = s->rb != NULL;
    }
    if (!s->erows_direct) s->rb = malloc((uint64_t)NPLE * C * PLEW * sizeof(*s->rb));
    if (!s->rb) { fprintf(stderr, "hy4 serve: n-gram row storage unavailable\n"); return 1; }
    if (s->erows_direct) fprintf(stderr, "hy4 n-gram direct: %u modules, %u capacity rows, %u floats per row\n", NPLE, C, PLEW);
    /* HY4_FOOTPRINT=1 (apply_footprint.py): the trunk states of every position (NT x E floats, 384 MiB at 32k) in host memory, outside the GPU's wired
     * budget; written by memcpy from hnext after the batch that computed them has been waited for, read by memcpy into mhin before GPU work reads it */
    static int fph = -1;
    if (fph < 0) { const char *v_ = getenv("HY4_FOOTPRINT"); fph = v_ && atoi(v_) != 0; if (fph) fprintf(stderr, "hy4 footprint: the state store in host memory\n"); }
    float *hcpu = fph ? malloc((size_t)s->NT * E * 4) : NULL;
    ds4_gpu_tensor *hstore = fph ? NULL : ds4_gpu_tensor_alloc((uint64_t)s->NT * E * 4);
    if (!hstore && !hcpu) { fprintf(stderr, "hy4 serve: the state store not allocated\n"); return 1; }
    fprintf(stderr, "hy4 serve: context %u, chunks of %u, draft cap %u, chain stop %.3f, %u end token(s) from %d, draft head %s\n",
            ctx, C, cap, sthr, n_eog, n_eog ? eog[0] : -1, s->dh_on ? "shortlist" : "full");
    /* the vendor driver's start line, which hy4_sessionlib.lora_loaded reads as the adapter witness (a session whose engine loaded another adapter is VOID) */
    {
        const char *mp = getenv("HY4_DS4_MODEL"), *lp = getenv("HY4V_LORA");
        fprintf(stderr, "hy4s: model %s, context %u, draft n_max %u, overrides '', lora '%s'\n", mp && *mp ? mp : "(ds4 -m)", ctx, cap, s->lora_r && lp ? lp : "");
    }
    uint32_t fed = 0;   /* positions 0 .. fed - 1 are in the trunk's and the draft block's caches; s->toks holds their tokens */
    char *line = NULL;
    size_t lcap = 0;
    for (;;) {
        if (getline(&line, &lcap, stdin) <= 0) break;
        if (strcmp(line, "CLEAR\n") == 0) { fed = 0; printf("end clear\n"); fflush(stdout); continue; }
        char *p = line;
        const long max_new_l = strtol(p, &p, 10);
        const double temp = strtod(p, &p), minp = strtod(p, &p);
        const bool samp_ = temp > 0.0;
        if (samp_) { if (!g_hy4_sampled++) atexit(hy4_sample_report); }
        uint32_t n_req = 0;
        bool too_long = false, bad = false;
        for (;;) {
            char *q;
            const long v = strtol(p, &q, 10);
            if (q == p) break;
            p = q;
            if (n_req >= ctx) { too_long = true; continue; }
            if (v < 0 || v >= (long)V) bad = true;
            req[n_req++] = (int32_t)v;
        }
        if (too_long) { fprintf(stderr, "hy4 serve: REFUSED a request longer than the context %u\n", ctx); printf("end context\n"); fflush(stdout); continue; }
        if (!n_req || bad) { if (bad) fprintf(stderr, "hy4 serve: a token id is outside the vocabulary\n"); printf("end empty\n"); fflush(stdout); continue; }
        const uint32_t max_new = max_new_l > 0 ? (uint32_t)max_new_l : 0;
        uint32_t keep = 0;
        while (keep < fed && keep + 1 < n_req && s->toks[keep] == req[keep]) keep++;
        /* HY4_KV_RING (llms 12-08): a request that keeps fewer rows than the window layers' sliding caches serve is fed from 0 */
        if (keep > 0 && hy4s_kvring_base(s) > (keep + 1u > DS4_N_SWA ? ((keep + 1u - DS4_N_SWA) / 64u) * 64u : 0u)) { g_kvring_refeeds++; keep = 0; }
        if (keep == 0) hy4s_kvring_reset(s);
        memcpy(s->toks + keep, req + keep, (uint64_t)(n_req - keep) * 4);
        bool ok = true;
        const double t1 = hy4_now_ms();
        /* feed rows keep .. n_req - 1: the trunk, the trunk states into hstore, then the draft block over the same rows (row p takes the
         * trunk state of row p - 1: hstore, or zero at row 0) */
        for (uint32_t p0 = keep; ok && p0 < n_req;) {
            const uint32_t n = n_req - p0 < C ? n_req - p0 : C;
            HY4_STEP(ds4_gpu_begin_commands(), "serve feed begin");
            g_hy4_skip_head = hy4_head_skip_on() && p0 + n < n_req;
            HY4_STEP(hy4s_trunk(s, p0, n, false), "serve feed trunk");
            g_hy4_skip_head = false;
            if (p0 == 0) HY4_STEP(ds4_gpu_tensor_write(s->mhin, 0, zero, (uint64_t)E * 4), "serve zero state");
            else if (hcpu) HY4_STEP(ds4_gpu_tensor_write(s->mhin, 0, hcpu + (uint64_t)(p0 - 1) * E, (uint64_t)E * 4), "serve carried state (host)");
            else HY4_STEP(ds4_gpu_tensor_copy_compute(s->mhin, 0, hstore, (uint64_t)(p0 - 1) * E * 4, (uint64_t)E * 4), "serve carried state");
            /* HY4_STATE_ROWS1 (llms 12-08, apply_staterows.py; off unless set): rows 1 .. n-1 of mhin from rows 0 .. n-2 of hnext in one copy (the same bytes) */
            static int sr1 = -1;
            if (sr1 < 0) { const char *v_ = getenv("HY4_STATE_ROWS1"); sr1 = v_ && atoi(v_) != 0; if (sr1) fprintf(stderr, "hy4 serve: the carried state rows in one copy\n"); }
            if (sr1) { if (n > 1) HY4_STEP(ds4_gpu_tensor_copy_compute(s->mhin, (uint64_t)E * 4, s->hnext, 0, (uint64_t)(n - 1) * E * 4), "serve state rows (one copy)"); }
            else
            for (uint32_t t = 1; ok && t < n; t++)
                HY4_STEP(ds4_gpu_tensor_copy_compute(s->mhin, (uint64_t)t * E * 4, s->hnext, (uint64_t)(t - 1) * E * 4, (uint64_t)E * 4), "serve state rows");
            if (!hcpu) HY4_STEP(ds4_gpu_tensor_copy_compute(hstore, (uint64_t)p0 * E * 4, s->hnext, 0, (uint64_t)n * E * 4), "serve keep states");
            HY4_STEP(ds4_gpu_end_commands(), "serve feed end 1");
            if (hcpu) HY4_STEP(ds4_gpu_tensor_read(s->hnext, 0, hcpu + (uint64_t)p0 * E, (uint64_t)n * E * 4), "serve keep states (host)");
            HY4_STEP(ds4_gpu_begin_commands(), "serve feed mtp begin");
            HY4_STEP(hy4s_mtp(s, p0, n, false), "serve feed mtp");
            HY4_STEP(ds4_gpu_end_commands(), "serve feed end 2");
            hy4s_free_views(s);
            p0 += n;
        }
        if (ok) hy4_wd_end_prefill();
        /* the first generated token: the last fed row's argmax (hy4s_trunk without all_logits leaves the last row's logits first) */
        if (ok) ok = ds4_gpu_tensor_read(s->logits, 0, hb, (uint64_t)V * 4);
        const double t2 = hy4_now_ms();
        if (!ok) {
            fed = 0;
            fprintf(stderr, "hy4 serve: the feed failed\n");
            printf("end error phase prefill rc 1 made 0\n"); fflush(stdout);
            return 1;
        }
        uint32_t q = n_req, made = 0, passes = 0, drafted = 0, accepted = 0;
        const char *why = "length";
        s->toks[q] = (int32_t)(samp_ ? hy4s_sample(hb, V, temp, minp) : hy4s_argmax(hb, V));
        /* r: the position of the next token to emit; emitting stops at an end token (not printed), at max_new, or at the context's end */
        bool done = false;
        uint32_t stop_at = q;
#define HY4_SERVE_EMIT(pos) do { \
            const int32_t tk_ = s->toks[(pos)]; bool e_ = false; \
            for (uint32_t z_ = 0; z_ < n_eog; z_++) if (tk_ == eog[z_]) e_ = true; \
            if (e_) { why = "stop"; done = true; stop_at = (pos); } \
            else if (made >= max_new) { why = "length"; done = true; stop_at = (pos); } \
            else { printf("t %d\n", tk_); made++; } \
        } while (0)
        HY4_SERVE_EMIT(q);
        fflush(stdout);
        if (!done) {
            HY4_STEP(ds4_gpu_begin_commands(), "serve first state begin");
            if (hcpu) HY4_STEP(ds4_gpu_tensor_write(s->mhin, 0, hcpu + (uint64_t)(q - 1) * E, (uint64_t)E * 4), "serve first state (host)");
            else HY4_STEP(ds4_gpu_tensor_copy_compute(s->mhin, 0, hstore, (uint64_t)(q - 1) * E * 4, (uint64_t)E * 4), "serve first state");
            HY4_STEP(ds4_gpu_end_commands(), "serve first state end");
        }
        hy4_nt_setup();
        bool nt_think = hy4_nt_think_of(s->toks, q + 1);
        /* HY4_PASSLOG (llms 12-08, apply_passlog.py; off unless set): the decode's phases on the host clock, summed over the request's passes */
        static int plg = -1;
        if (plg < 0) { const char *v_ = getenv("HY4_PASSLOG"); plg = v_ && atoi(v_) != 0; }
        double pl_draft = 0, pl_venc = 0, pl_vwait = 0, pl_acc = 0, pl_cu = 0, pl_emit = 0, pl_t = 0;
        while (ok && !done) {
            /* the token at q was emitted and is pending (its row not fed): stop here when the budget or the context is spent */
            if (made >= max_new || q + cap + 2 >= s->NT || q + 1 >= ctx) { why = "length"; stop_at = q; break; }
            uint32_t k = 0;
            double chain_p = 1.0;
            if (plg) pl_t = hy4_now_ms();
            /* HY4_SPEC_ROWLOG=PATH (llms 12-10 21:1x, work/20261210_jit/hy4_dsrowlog_job.py; off unless set; sampled passes; changes no token): a line a pass -- drafted
             * rows k, accepted j, the draft loop's ms, the pass's ms (the log's own work excluded), the log's ms, and for each drafted row the target's p_T(d) at the
             * request's temperature, the draft's q(d) under the stochastic draft's tau, and the head's probability of d at tau 1 (the chain stop's factor) -- so the
             * stop rule (HY4_SPEC_THR, HY4_DRAFT_CAP) is optimized offline: rows past today's stop are logged when the job sets HY4_SPEC_THR 0 */
            static int rl_on = -1; static FILE *rl_f = NULL; static double rl_h[64], rl_p[64], rl_al[64], rl_ent[64], rl_mg[64]; static int rl_alpha = -1, rl_feat = -1;
            /* HY4_SPEC_ROWLOG_FEAT=1 (llms 12-10 23:0x, work/20261210_jit/hy4_dsfeat_job.py; with HY4_SPEC_ROWLOG; off unless set; changes no token): each drafted row's
             * draft-time features -- the head's entropy at tau 1 (nats) and its top-1 minus top-2 probability -- after the alpha section as ' % ent_1 mg_1 .. ent_k mg_k',
             * so a predictor of alpha from what the drafter knows is fitted offline (stop_alpha.py: the alpha rule x1.089, the h table x1.013) */
            if (rl_feat < 0) { const char *e_ = getenv("HY4_SPEC_ROWLOG_FEAT"); rl_feat = e_ && atoi(e_) != 0; }
            if (rl_alpha < 0) { const char *e_ = getenv("HY4_SPEC_ROWLOG_ALPHA"); rl_alpha = e_ && atoi(e_) != 0; }
            if (rl_on < 0) { const char *e_ = getenv("HY4_SPEC_ROWLOG"); rl_on = e_ && *e_ ? ((rl_f = fopen(e_, "w")) != NULL) : 0; }
            const double rl_t0 = hy4_now_ms(); double rl_td = 0.0, rl_lg = 0.0;
            static int fix_stop = -1;
            if (fix_stop < 0) {
                const char *val = getenv("HY4_VERIFY_STOP_DRAW");
                fix_stop = val && atoi(val) != 0;
            }
            bool terminal_draw = false;
            bool sg_th = nt_think;   /* HY4_SEG_GREEDY: the reasoning state carried through this pass's drafted tokens */
            const int rl_th0 = nt_think ? 1 : 0;
            /* with HY4_PASSLOG too, the R line ends with the pass's own phase ms (draft, verify encode, verify wait, read-back and accept, catch-up, emit) */
            const double rl_pv[6] = { pl_draft, pl_venc, pl_vwait, pl_acc, pl_cu, pl_emit };
            /* HY4_SPEC_ROWLOG_ALTCAP=c (llms 12-10 21:1x, with HY4_SPEC_ROWLOG; off unless set): every other sampled pass drafts at most c rows, so the pass's ms regress
             * on its drafted rows inside one session and one context (the verify row's price, which a log at one cap cannot identify); the output's law is exact under any cap */
            static int rl_alt = -1; if (rl_alt < 0) { const char *e_ = getenv("HY4_SPEC_ROWLOG_ALTCAP"); rl_alt = e_ && *e_ ? atoi(e_) : 0; }
            const bool use_at_ = hy4_atab() > 0 && samp_ && (!g_at_alt || (passes & 1u));
            const uint32_t cap_ = (samp_ && !hy4_spec_sample_on()) ? 0u : (rl_on > 0 && rl_alt > 0 && (uint32_t)rl_alt < cap && samp_ && (passes & 1u)) ? (uint32_t)rl_alt : cap;
            if (hy4_dp_on() && !samp_) { HY4_STEP(hy4s_draft_pipe(s, q, cap, ctx, sthr, hb, &k), "serve draft pipe"); }
            else
            for (; ok && k < cap_ && q + k + 2 < ctx; k++) {
                HY4_STEP(ds4_gpu_begin_commands(), "serve draft begin");
                HY4_STEP(hy4s_mtp(s, q + k, 1, true), "serve draft step");
                HY4_STEP(ds4_gpu_tensor_copy_compute(s->mhin, 0, s->mhout, 0, (uint64_t)E * 4), "serve draft state");
                HY4_STEP(ds4_gpu_end_commands(), "serve draft end");
                hy4s_free_views(s);
                if (!ok) break;
                const uint32_t VV = s->dh_on ? s->dh_k : V;
                ok = ds4_gpu_tensor_read(s->logits, 0, hb, (uint64_t)VV * 4);
                if (samp_ && hy4_ql_on()) hy4_ql_keep(hb, VV, k, cap);
                const bool stochastic_draw = samp_ && hy4_qd_tau() > 0 && !(hy4_seg_greedy() && !sg_th);
                const uint32_t ai = stochastic_draw ? hy4_qd_draw(hb, VV, k, cap) : hy4s_argmax(hb, VV);
                s->toks[q + k + 1] = s->dh_on ? s->dh_ids[ai] : (int32_t)ai;
                if (hy4_seg_greedy()) hy4_nt_track(s->toks[q + k + 1], &sg_th);
                if (rl_on > 0 && samp_ && k < 64) { const double t_ = hy4_now_ms(); float se_ = 0.f; for (uint32_t i = 0; i < VV; i++) se_ += expf(hb[i] - hb[ai]); rl_h[k] = 1.0 / (double)se_;
                    if (rl_feat > 0) { float m1 = hb[0], m2 = -1e30f; for (uint32_t i = 1; i < VV; i++) { if (hb[i] > m1) { m2 = m1; m1 = hb[i]; } else if (hb[i] > m2) m2 = hb[i]; }
                        double Z_ = 0.0, S_ = 0.0; for (uint32_t i = 0; i < VV; i++) { const double x_ = (double)hb[i] - m1; const double e2_ = exp(x_); Z_ += e2_; S_ += x_ * e2_; }
                        rl_ent[k] = log(Z_) - S_ / Z_; rl_mg[k] = (1.0 - exp((double)m2 - m1)) / Z_; }
                    rl_lg += hy4_now_ms() - t_; }
                if (sthr > 0 || use_at_) {
                    float se = 0.f;
                    for (uint32_t i = 0; i < VV; i++) se += expf(hb[i] - hb[ai]);
                    const double h = 1.0 / (double)se;
                    chain_p *= use_at_ ? hy4_atab_val(h, k) : h;
                    if (chain_p < (use_at_ ? g_at_theta : sthr)) {
                        /* The stop saw this draw. Verify it with the bonus row. */
                        terminal_draw = fix_stop && stochastic_draw;
                        break;
                    }
                }
            }
            if (!ok) break;
            const uint32_t n = k + 1;
            rl_td = hy4_now_ms() - rl_t0;
            if (plg) { const double t_ = hy4_now_ms(); pl_draft += t_ - pl_t; pl_t = t_; }
            HY4_STEP(ds4_gpu_begin_commands(), "serve verify begin");
            HY4_STEP(hy4s_trunk(s, q, n, true), "serve verify");
            /* HY4_GPU_ARGMAX (llms 12-10, PATHWAY EVENT_LOOP item 8; off unless set): a greedy request with near-tie acceptance off needs only each row's argmax
             * (acceptance is argmax == draft); the GPU writes it and the pass reads back 8 bytes a row, not n x 120,832 logits. HY4_GPU_ARGMAX_CHECK=1 also reads the
             * rows and compares with hy4s_argmax (a line at exit). */
            const int ga_ = !samp_ && hy4_ga_on() && !(g_nt_safe && (g_nt_dthink > 0.f || g_nt_dout > 0.f)) && !hy4_ql_on() && n <= 64;
            if (ga_) {
                if (!g_ga_out) g_ga_out = ds4_gpu_tensor_alloc((uint64_t)64 * 2 * 4);
                HY4_STEP(g_ga_out != NULL && ds4_gpu_hy4_row_argmax_tensor(g_ga_out, s->logits, n, V), "serve verify argmax");
            }
            if (plg) { const double t_ = hy4_now_ms(); pl_venc += t_ - pl_t; pl_t = t_; }
            HY4_STEP(ds4_gpu_end_commands(), "serve verify end");
            if (plg) { const double t_ = hy4_now_ms(); pl_vwait += t_ - pl_t; pl_t = t_; }
            hy4s_free_views(s);
            if (!ok) break;
            const float *verify_logits = hb;
#ifdef __APPLE__
            static int borrow_logits = -1;
            if (borrow_logits < 0) {
                const char *v = getenv("HY4_BORROW_LOGITS");
                borrow_logits = v && atoi(v) != 0;
            }
            if (samp_ && borrow_logits) {
                /* end_commands completed the writer. s->logits is owned by the
                 * serve until the next pass; every consumer below is read-only. */
                verify_logits = ds4_gpu_tensor_contents(s->logits);
                ok = verify_logits != NULL && (uint64_t)n * V * sizeof(float) <= ds4_gpu_tensor_bytes(s->logits);
                static int logged = 0;
                if (ok && !logged) {
                    fprintf(stderr, "hy4 verify: borrowing completed sampled logits\n");
                    logged = 1;
                }
            } else
#endif
            if (ga_) {
                ok = ds4_gpu_tensor_read(g_ga_out, 0, g_ga_host, (uint64_t)n * 2 * 4); g_ga_passes++; g_ga_rows += n;
                if (ok && hy4_ga_check()) {
                    ok = ds4_gpu_tensor_read(s->logits, 0, hb, (uint64_t)n * V * 4);
                    for (uint32_t r_ = 0; ok && r_ < n; r_++) { g_ga_chk++; if (hy4s_argmax(hb + (uint64_t)r_ * V, V) != g_ga_host[2 * r_]) g_ga_bad++; }
                }
            } else ok = ds4_gpu_tensor_read(s->logits, 0, hb, (uint64_t)n * V * 4);
            if (!ok) break;
            uint32_t j = 0, a = 0;
            /* the reasoning state before this pass's first emitted row: the hard close below walks the emitted rows in order from it (Astra 12-10 15:57: the
             * state after the whole accepted run misplaced the close when a row of the run changed it -- 2,181 of 16,848 small-grid cases) */
            const bool th0_ = nt_think;
            for (;;) {
                if (samp_) {
                    const float *r_ = verify_logits + (uint64_t)j * V;
                    if (hy4_seg_greedy() && !nt_think) {
                        a = hy4s_argmax(r_, V); g_sg_rows++;
                        if (j < k && (int32_t)a == s->toks[q + j + 1]) { hy4_nt_track((int32_t)a, &nt_think); j++; continue; }
                        break;
                    }
                    if (j < k || terminal_draw) {
                        const int32_t d_ = s->toks[q + j + 1];
                        if (hy4_qd_tau() > 0) {
                            const uint32_t VVq = s->dh_on ? s->dh_k : V;
                            const double pd_ = d_ >= 0 ? hy4s_prob(r_, V, temp, minp, (uint32_t)d_) : 0.0;
                            if (d_ >= 0 && j < 64 && hy4s_uniform() * g_qd_qd[j] < pd_) {
                                if (j == k) { a = (uint32_t)d_; break; }
                                hy4_nt_track(d_, &nt_think); j++; continue;
                            }
                            a = hy4_qd_resid(s, r_, V, temp, minp, j, VVq);
                        } else {
                            if (d_ >= 0 && hy4s_uniform() < hy4s_prob(r_, V, temp, minp, (uint32_t)d_)) { hy4_nt_track(d_, &nt_think); j++; continue; }
                            a = hy4s_sample_excl(r_, V, temp, minp, d_ >= 0 ? (uint32_t)d_ : V);
                        }
                    } else a = hy4s_sample(r_, V, temp, minp);
                    break;
                }
                if (ga_) {
                    a = g_ga_host[2 * j];
                    if (j < k && (int32_t)a == s->toks[q + j + 1]) { g_nt_exact++; hy4_nt_track((int32_t)a, &nt_think); j++; continue; }
                    break;
                }
                a = hy4s_argmax(verify_logits + (uint64_t)j * V, V);
                if (j < k && hy4_nt_accept(verify_logits + (uint64_t)j * V, V, a, s->toks[q + j + 1], &nt_think)) { j++; continue; }
                break;
            }
            if (samp_ && hy4_ql_on()) hy4_ql_pass(s, verify_logits, V, k, q, temp, minp, j);
            if (rl_on > 0 && samp_) { const double t_ = hy4_now_ms(); for (uint32_t i = 0; i < k && i < 64; i++) { const int32_t d_ = s->toks[q + i + 1]; rl_p[i] = d_ >= 0 ? hy4s_prob(verify_logits + (uint64_t)i * V, V, temp, minp, (uint32_t)d_) : 0.0; if (rl_alpha > 0 && hy4_qd_tau() > 0) rl_al[i] = hy4_qd_overlap(s, verify_logits + (uint64_t)i * V, V, temp, minp, i, s->dh_on ? s->dh_k : V); } rl_lg += hy4_now_ms() - t_; }
            /* HY4_THINK_HARD N (llms 12-09, apply_thinkhard.py; off unless set): antirez's hard reply-budget close in the serve -- inside the reasoning, the
             * first row emitted with N or fewer of the request's max_new tokens left is the close token 120030; the accepted run is cut before it */
            {
                static int thh = -1;
                if (thh < 0) { const char *v_ = getenv("HY4_THINK_HARD"); thh = v_ && *v_ ? atoi(v_) : 0; if (thh > 0) fprintf(stderr, "hy4 think: the reasoning closed with %d of the reply's tokens left\n", thh); }
                /* 12-10 21:3x: row by row -- each emitted row is checked against the budget with the reasoning state it had (th_, from th0_ through the
                 * rows before it), not the state after the accepted run; a row past the limit inside open reasoning becomes the close */
                if (thh > 0 && max_new > (uint32_t)thh) {
                    const uint32_t lim_ = max_new - (uint32_t)thh;
                    bool th_ = th0_;
                    for (uint32_t i_ = 1; i_ <= j + 1; i_++) {
                        if (th_ && made + i_ - 1 >= lim_) {
                            if (i_ <= j) j = i_ - 1;
                            a = 120030;
                            fprintf(stderr, "hy4 think: forced close at reply token %u of %u\n", made + i_, max_new);
                            break;
                        }
                        hy4_nt_track(i_ <= j ? s->toks[q + i_] : (int32_t)a, &th_);
                    }
                }
            }
            hy4_nt_track((int32_t)a, &nt_think);
            passes++;
            drafted += k;
            accepted += j;
            s->toks[q + j + 1] = (int32_t)a;
            if (plg) { const double t_ = hy4_now_ms(); pl_acc += t_ - pl_t; pl_t = t_; }
            /* the trunk states of rows q .. q + j into hstore; the draft block caught up on rows q + 1 .. q + j; the next state */
            HY4_STEP(ds4_gpu_begin_commands(), "serve catch-up begin");
            if (hcpu) HY4_STEP(ds4_gpu_tensor_read(s->hnext, 0, hcpu + (uint64_t)q * E, (uint64_t)(j + 1) * E * 4), "serve keep pass states (host)");
            else HY4_STEP(ds4_gpu_tensor_copy_compute(hstore, (uint64_t)q * E * 4, s->hnext, 0, (uint64_t)(j + 1) * E * 4), "serve keep pass states");
            if (j > 0) {
                HY4_STEP(ds4_gpu_tensor_copy_compute(s->mhin, 0, s->hnext, 0, (uint64_t)j * E * 4), "serve catch-up states");
                HY4_STEP(hy4s_mtp(s, q + 1, j, false), "serve catch-up");
            }
            HY4_STEP(ds4_gpu_tensor_copy_compute(s->mhin, 0, s->hnext, (uint64_t)j * E * 4, (uint64_t)E * 4), "serve next state");
            HY4_STEP(ds4_gpu_end_commands(), "serve catch-up end");
            hy4s_free_views(s);
            if (plg) { const double t_ = hy4_now_ms(); pl_cu += t_ - pl_t; pl_t = t_; }
            for (uint32_t i = 1; i <= j + 1 && !done; i++) HY4_SERVE_EMIT(q + i);
            fflush(stdout);
            if (plg) { const double t_ = hy4_now_ms(); pl_emit += t_ - pl_t; pl_t = t_; }
            if (!done) q += j + 1;
            if (rl_on > 0 && samp_) {
                fprintf(rl_f, "R %u %u %.3f %.3f %.3f", k, j, rl_td, hy4_now_ms() - rl_t0 - rl_lg, rl_lg);
                for (uint32_t i = 0; i < k && i < 64; i++) fprintf(rl_f, " %.5f %.5f %.5f", rl_p[i], hy4_qd_tau() > 0 ? g_qd_qd[i] : rl_h[i], rl_h[i]);
                if (hy4_atab() > 0) fprintf(rl_f, " ! %d", use_at_ ? 1 : 0);
                if (plg) fprintf(rl_f, " | %.3f %.3f %.3f %.3f %.3f %.3f", pl_draft - rl_pv[0], pl_venc - rl_pv[1], pl_vwait - rl_pv[2], pl_acc - rl_pv[3], pl_cu - rl_pv[4], pl_emit - rl_pv[5]);
                if (rl_alpha > 0 && hy4_qd_tau() > 0) { fprintf(rl_f, " @"); for (uint32_t i = 0; i < k && i < 64; i++) fprintf(rl_f, " %.5f", rl_al[i]); }
                if (rl_feat > 0) { fprintf(rl_f, " %%"); for (uint32_t i = 0; i < k && i < 64; i++) fprintf(rl_f, " %.4f %.5f", rl_ent[i], rl_mg[i]); }
                fprintf(rl_f, " # %d\n", rl_th0); fflush(rl_f);
            }
        }
        if (plg && passes) fprintf(stderr, "hy4 passlog: %u passes, ms a pass: draft %.2f, verify encode %.2f, verify wait %.2f, read-back and accept %.2f, catch-up %.2f, emit %.2f, sum %.2f\n",
                                   passes, pl_draft / passes, pl_venc / passes, pl_vwait / passes, pl_acc / passes, pl_cu / passes, pl_emit / passes,
                                   (pl_draft + pl_venc + pl_vwait + pl_acc + pl_cu + pl_emit) / passes);
#undef HY4_SERVE_EMIT
        const double t3 = hy4_now_ms();
        if (!ok) {
            fed = 0;
            fprintf(stderr, "hy4 serve: a decode step failed\n");
            printf("end error phase verify rc 1 made %u\n", made); fflush(stdout);
            continue;
        }
        /* rows before stop_at are fed (the trunk's and the draft block's caches hold them); the token at stop_at is the pending one */
        fed = stop_at;
        if (g_hy4_lru.scratch) fprintf(stderr,"pool hits %llu misses %llu bytes %llu\n",g_hy4_lru.hit,g_hy4_lru.miss,g_hy4_lru.bytes);
        if (g_hy4_stream.layers)
            fprintf(stderr, "hy4 cache: banks %u hit %llu miss %llu reads %llu fill_ns %llu\n",
                    g_hy4_stream.capacity, g_hy4_stream.hits, g_hy4_stream.misses,
                    g_hy4_stream.calls, g_hy4_stream.fill_ns);
        const double tg = (t3 - t2) / 1000.0;
        fprintf(stderr, "hy4 serve: kept %u fed %u in %.2f s, made %u in %.2f s, %u passes, %u drafted, %u accepted\n",
                keep, n_req - keep, (t2 - t1) / 1000.0, made, tg, passes, drafted, accepted);
        printf("end %s kept %u fed %u (%.2fs) made %u (%.2fs, %.2f tok/s) experts hit 0 miss 0 read 0.00s dense 0.00s math 0.00s distinct-a-layer min 0 median 0 max 0 pageins 0 0 faults 0 0 us 0 0 drafted %u accepted %u bound 0 0.00 0.000\n",
               why, keep, n_req - keep, (t2 - t1) / 1000.0, made, tg, tg > 0 ? made / tg : 0.0, drafted, accepted);
        fflush(stdout);
    }
    free(line);
    free(g_hy4_host.logits);
    free(g_hy4_host.zero);
    free(g_hy4_host.request);
    free(g_hy4_host.ng_ok);
    dispatch_release(g_hy4_host.ng_group);
    free(s->views);
    for (unsigned i=0; i<g_hy4_stream.capacity; ++i) hy4_drop_bank(i);
    free(g_hy4_lru.scratch);
    memset(&g_hy4_lru,0,sizeof g_hy4_lru);
    memset(&g_hy4_host, 0, sizeof g_hy4_host);
    if (!feof(stdin) || ferror(stdin)) {
        fprintf(stderr, "hy4 serve: input stream failed\n");
        return 1;
    }
    return 0;
}

#undef HY4S_VIEW
#undef HY4_STEP
#endif
