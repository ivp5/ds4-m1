#include <sys/stat.h>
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
    uint8_t ple_at[DS4_MAX_LAYER];
    uint64_t ple_multiplier[8][DS4_MAX_PLE_NGRAM];  /* per n-gram layer, one per n-gram position */
    uint32_t ple_head_offset[DS4_MAX_PLE_HEADS];    /* all n-gram layers' heads, in order */
    uint32_t ple_head_vocab[DS4_MAX_PLE_HEADS];
    uint64_t ple_rows;
    uint32_t engram_pad_token;
    const ds4_tensor *ngram_table;                  /* per_layer_token_embd.weight, F8_E4M3 [head_dim x rows] */
    uint32_t n_bound;                               /* layer tensors bound by weights_bind_layer_hy4 */
    bool     expert_lt12;                           /* HY4_EXPERTS_LT12=1: the routed experts hold Neon's LT12 bit-planes under the
                                                     * IQ2_XXS tag (the serving file models/Hy4-flash-LT12-ALL41-d2q8) */
    uint8_t  nexp_dec[DS4_MAX_LAYER];               /* experts a row by layer for passes under 16 rows (HY4_DEC_NEXP_L "A-B:K,C:K"; 0 = all) */
    uint8_t  nexp_pf[DS4_MAX_LAYER];                /* the same for passes of 16 rows or more (HY4_PF_NEXP_L) -- the cut of the llama.cpp
                                                     * path's graph (hy4_pf_nexp: the top K of the router's own order, renormalized over K) */
} ds4_hy4_config;

static ds4_hy4_config g_hy4;

#if defined(__APPLE__) && !defined(DS4_NO_GPU)
/* One Metal worker. Allocate once on startup. Each request overwrites its
 * token prefix. Only the current verify rows of logits are ever read. */
typedef struct { uint8_t mask, q6_file; uint64_t offset; } hy4_layout;
static struct {
    const uint16_t *embedding; /* CPU gathers only the rows used by this pass. */
    uint64_t off[66], size[66], largest;
    unsigned views;
    uint64_t score_bytes, mtp_rows;
    int32_t *request;
    hy4_layout *layout;
    unsigned q6_count;
    uint64_t q6_calls;
    unsigned q4; /* bit 1 fuses the gate. Packed products share one kernel. */
    unsigned group;
    uint64_t gated_rows, saved_dispatch;
} g_hy4_host;

#include <mach/mach_vm.h>
#include "hy4/tiles.h"
int ds4_gpu_hy4_unpack_reads(ds4_gpu_tensor *,uint64_t,ds4_gpu_tensor *,const void *,unsigned);
int ds4_gpu_hy4_settle(ds4_gpu_tensor *,uint64_t,const hy4_moves *,unsigned);
enum { HY4_STREAM_MAX = DS4_MAX_LAYER, HY4_STREAM_NE = 512, HY4_STREAM_STRIDE = 1536*1536/256*66 };
static struct {
    uint32_t count;
    uint64_t slot[HY4_STREAM_MAX][3];
    uint64_t source[HY4_STREAM_MAX][3]; /* zero denotes a resident layer */
    uint64_t offsets[3 * HY4_STREAM_MAX + 66], sizes[3 * HY4_STREAM_MAX + 66];
    uint64_t max_tensor, skipped;
    ds4_gpu_tensor *banks[HY4_STREAM_MAX];
    uint8_t *owner[HY4_STREAM_MAX];
    uint32_t capacity, layers, ceiling, peak_banks;
    uint8_t stream_row[HY4_STREAM_MAX]; /* physical rank of a selected layer */
    unsigned target_slots;
    bool trace_routes;
    uint64_t protected_file, max_slack;
    bool striped, overlap, signal;
    bool resident_core, preserve_rms;
    bool retain, feed, repair, flex;
    unsigned router; /* 1 RMS option, 2 raw, 3 substitute, 4 rolling, 5 fixed blocks */
    unsigned think_loss; /* active approximation for just one verification */
    unsigned cold_route; /* one proposed action, before its first check */
    uint64_t think_resident,think_device,think_host;
    uint64_t feed_resident; /* fixed by layer before any prompt arrives */
    ds4_gpu_tensor *trail;
    uint32_t since_start;
    uint8_t initialized[HY4_STREAM_MAX];
    uint64_t live_bytes, evicted_bytes, repeated, cap_bytes;
    /* Physical policy only. The router and the reduction do not read this. */
    bool promote;
    unsigned pending;
    uint8_t visit[512];
    uint32_t prior[HY4_STREAM_MAX][512], age[HY4_STREAM_MAX][512];
    uint64_t commits, writes, copy_ns;
    int32_t read[HY4_TILE_MAX];
    uint64_t cold,live,pruned;
    uint64_t copied, extra, reads_at_decode;
    uint32_t prepared;
    uint16_t slot_of[HY4_STREAM_MAX][HY4_STREAM_NE], width[HY4_STREAM_MAX];
    uint64_t hits, misses, calls, fill_ns, publish_ns, publishes;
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

/* One parser for A-B:value,C:value. Clamp before iteration. Even a
 * saturated strtol endpoint cannot take more than MAX_LAYER steps. */
static void hy4_layer_values(const char *p, uint8_t *slots, float *thresholds) {
    while (p && *p) {
        char *q;
        long first=strtol(p,&q,10), last=first;
        if (q==p) return;
        p=q;
        if (*p=='-') {
            ++p;
            last=strtol(p,&q,10);
            if (q==p) return;
            p=q;
        }
        if (*p++!=':') return;
        long k=0;
        float value=0;
        if (slots) k=strtol(p,&q,10);
        else value=strtof(p,&q);
        if (q==p) return;
        if (slots && first<0) first=DS4_MAX_LAYER;
        for (long i=first<0 ? 0 : first; i<=last && i<DS4_MAX_LAYER; ++i) {
            if (slots) slots[i]=k>0 && k<255 ? (uint8_t)k : 0;
            else thresholds[i]=value;
        }
        p=q+(*q==',');
    }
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
    hy4_layer_values(getenv("HY4_DEC_NEXP_L"),g_hy4.nexp_dec,NULL);
    hy4_layer_values(getenv("HY4_PF_NEXP_L"),g_hy4.nexp_pf,NULL);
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
    if (!n || !heads_per_layer || heads_per_layer > DS4_MAX_PLE_HEADS / n) ds4_die("hy_v4_flash: unsupported ple.layers");
    g_hy4.n_ple_layers = n;
    for (uint32_t i = 0; i < n; i++) {
        if (v[i] < 0 || v[i] >= g_hy4.n_trunk || v[i] != (uint32_t)v[i] || g_hy4.ple_at[(uint32_t)v[i]])
            ds4_die("hy_v4_flash: invalid or repeated n-gram layer");
        g_hy4.ple_layer[i]=(uint32_t)v[i];
        g_hy4.ple_at[(uint32_t)v[i]]=i+1;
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
    if (g_hy4.ple_at[il]) {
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
           g_hy4.n_ple_layers, DS4_N_PLE_HEADS, g_hy4.ple_rows, g_ds4_shape.n_ple_head_dim, m->ngram_tensor ? "disk" : "MISSING");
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
/* A tensor has one address and one layout mask for the worker's lifetime.
 * Keep the precedence Q4, in-place Q6, side pack, U8. */
enum { HY4_PACK4=1, HY4_PACK6=2, HY4_PACK8=4 };
static unsigned hy4_format(const ds4_model *m,const ds4_tensor *t) {
    return g_hy4_host.layout[t-m->tensors].mask;
}

static bool hy4_formats(const ds4_model *m) {
    const char *names[]={"HY4_Q4U4_LIST","HY4_Q6U6_LIST","HY4_Q8U8_LIST"};
    g_hy4_host.layout=calloc(m->n_tensors,sizeof(hy4_layout));
    if (!g_hy4_host.layout) return false;
    for (unsigned i=0;i<3;i++) {
        const char *path=getenv(names[i]);
        if (!path || !*path) continue;
        FILE *f=fopen(path,"r");
        if (!f) { perror(path); return false; }
        char line[256];
        unsigned n=0;
        while (fgets(line,sizeof line,f)) {
            size_t end=strlen(line);
            while (end && strchr(" \r\n",line[end-1])) line[--end]=0;
            if (!end) continue;
            const ds4_tensor *t=model_find_tensor(m,line);
            if (!t || (t->type!=DS4_TENSOR_Q8_0 && (i || t->type!=DS4_TENSOR_Q4_0))) {
                fprintf(stderr,"hy4: incompatible tensor '%s' in %s\n",line,path);
                fclose(f);
                return false;
            }
            g_hy4_host.layout[t-m->tensors].mask|=1u<<i;
            ++n;
        }
        bool ok=!ferror(f);
        fclose(f);
        if (!ok) return false;
        if (i==1) g_hy4_host.q6_count=n;
        HY4_DETAIL("hy4 %s: %u matrices (%s)\n",names[i],n,path);
    }
    return true;
}

#define HY4_STEP(expr, label) do { if (ok && !(expr)) { ok = false; fprintf(stderr, "hy4: %s\n", label); } } while (0)

static uint32_t hy4_nexp(uint32_t il, uint32_t n) {
    const uint32_t full = DS4_N_EXPERT_USED;
    const uint8_t k = il < DS4_MAX_LAYER ? (n < 16 ? g_hy4.nexp_dec[il] : g_hy4.nexp_pf[il]) : 0;
    return k > 0 && k < full ? k : full;
}

/* Session construction records its owners once. Aliases, short views,
 * growable scratch and independently evictable banks never join this list. */
static struct {
    ds4_gpu_tensor *owned[160 + 16 * DS4_MAX_LAYER];
    unsigned count;
    bool failed;
    float *states;
    ds4_gpu_tensor *shift;
    ds4_gpu_tensor **alias[48];
    unsigned aliases, first, rows, base;
} g_hy4_lifetime;
static ds4_gpu_tensor *hy4_own(ds4_gpu_tensor *t) {
    if (t && g_hy4_lifetime.count<sizeof g_hy4_lifetime.owned/sizeof *g_hy4_lifetime.owned)
        return g_hy4_lifetime.owned[g_hy4_lifetime.count++]=t;
    if (t) ds4_gpu_tensor_free(t);
    g_hy4_lifetime.failed=true;
    return NULL;
}
static ds4_gpu_tensor *hy4_worker_alloc(uint64_t bytes) {
    return hy4_own(ds4_gpu_tensor_alloc(bytes));
}

static ds4_gpu_tensor *n1x,*n1o;
static uint64_t n1x_cap,n1o_cap;
static bool hy4_routed_k(ds4_model *m, const ds4_layer_weights *l, uint32_t il, ds4_gpu_tensor *acc, ds4_gpu_tensor *part,
                         ds4_gpu_tensor *rin, ds4_gpu_tensor *sel, ds4_gpu_tensor *wts,
                         ds4_gpu_tensor *sg, ds4_gpu_tensor *su, ds4_gpu_tensor *smid, ds4_gpu_tensor *sexp, uint32_t NU) {
    const uint32_t NE = DS4_N_EXPERT, LAT = g_hy4.n_latent, FFX = DS4_N_FF_EXP;
    bool ok = true;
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
        /* Both parents live until the worker fence. Only the two offsets
         * belong to this call. Release them on the failed encode path too. */
        if (selv) ds4_gpu_tensor_free(selv);
        if (wtsv) ds4_gpu_tensor_free(wtsv);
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

enum { HY4_RUN=16, HY4_SLOTS=HY4_STREAM_NE };
#include "hy4/refill.h"

/* HY4_NGRAM_CACHE (llms 12-10; off unless set): a file of the hot n-gram rows -- 'HY4NGRC1' magic, n, dim (uint64 each), n sorted row ids (uint64), then n x dim
 * row bytes copied from the table at the same offsets -- read into memory once; a row found there is copied instead of pread() from the 59 GiB table (a 96-byte read
 * that pulls a 16 KB page). Exact: the same bytes. Built by work/20261207_ds4hy4/make_ngram_hot.py. Exit line: hits and misses (the execution counter). */
static uint64_t *g_ngc_ids; static uint8_t *g_ngc_rows; static uint64_t g_ngc_n; static unsigned long long g_ngc_hit, g_ngc_miss;
static void hy4_ngc_report(void) { fprintf(stderr, "hy4 ngram cache: %llu hits, %llu misses (%llu rows held)\n", g_ngc_hit, g_ngc_miss, (unsigned long long)g_ngc_n); }
static void hy4_ngc_load(void) {
    const char *p = getenv("HY4_NGRAM_CACHE");
    if (!p || !*p) return;
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "hy4 ngram cache: cannot open %s\n", p); return; }
    uint64_t hdr[3];
    if (fread(hdr, 8, 3, f) != 3 || memcmp(hdr, "HY4NGRC1", 8) != 0 || hdr[2] != DS4_N_PLE_HEAD_DIM || hdr[1]>g_hy4.ple_rows) { fprintf(stderr, "hy4 ngram cache: bad header in %s\n", p); fclose(f); return; }
    uint64_t *ids = malloc(hdr[1] * 8); uint8_t *rows = malloc(hdr[1] * hdr[2]);
    if (!ids || !rows || fread(ids, 8, hdr[1], f) != hdr[1] || fread(rows, hdr[2], hdr[1], f) != hdr[1]) { fprintf(stderr, "hy4 ngram cache: short read of %s\n", p); free(ids); free(rows); fclose(f); return; }
    fclose(f);
    g_ngc_ids = ids; g_ngc_rows = rows; g_ngc_n = hdr[1];
    fprintf(stderr, "hy4 ngram cache: %llu rows (%.0f MB) from %s\n", (unsigned long long)g_ngc_n, (double)g_ngc_n * (8 + hdr[2]) / 1e6, p);
}
/* HY4V_LORA2 + HY4_LORA_SWITCH (llms 12-10; off unless both are set): A SECOND ADAPTER, PICKED PER REQUEST BY THE SERVER -- held beside the first (same layers) and used while the switch file's first byte is '1', read once a pass at the first adapter layer. hy4m_server.py writes '1' for a request whose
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
static int g_ngc_bypass;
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
/* One gather owns its output rows through the drain. Repeated rows hit
 * a short tag-checked cache of immutable F8 bytes. Never cache a prediction
 * or a normalized vector (the norm belongs to its particular column). */
enum { HY4_NGC=65536, HY4_NG_WIDTH=256 };
static struct hy4_ngrams {
    hy4_reader io;
    uint64_t *tokens;
    uint64_t size, hit, concurrent, gather_ns, residual_ns, delayed, late_ns;
    unsigned entries, ways, shift, tick;
    bool overlap, late;
    const float *norm[8];
    struct { uint64_t rid; float *row; const float *ln; uint8_t raw[HY4_NG_WIDTH]; } lane[HY4_EVENTS];
    uint64_t key[HY4_NGC*(1 + HY4_NG_WIDTH/8)];
} g_hy4_ng;

static inline void hy4_ng_decode(float *r,const float *ln,const uint8_t *raw) {
    unsigned dim=DS4_N_PLE_HEAD_DIM;
    for (unsigned j=0;j<dim;++j) r[j]=hy4_e4m3[raw[j]];
    double s=0;
    for (unsigned j=0;j<dim;++j) s+=(double)r[j]*r[j];
    const float inv=1.0f/sqrtf((float)(s/dim)+1.1920929e-07f);
    for (unsigned j=0;j<dim;++j) r[j]=r[j]*inv*ln[j];
}

/* Partition the same storage into tags then immutable bytes. Start with
 * the original sets. Each extra bit splits one set in half, keeping at
 * least eight ways in each child. 96-byte rows give 16384 sets of ten. */
static void hy4_ng_layout(unsigned mode) {
    unsigned n=(mode&2) ? HY4_NGC : 4096;
    g_hy4_ng.ways=0;
    if (mode&8) {
        unsigned groups=n/8;
        if ((mode&16) && n==HY4_NGC) n=sizeof g_hy4_ng.key/(8+DS4_N_PLE_HEAD_DIM);
        while (groups*16<=n) groups*=2;
        g_hy4_ng.shift=64-__builtin_ctz(groups);
        g_hy4_ng.ways=n/groups;
        n=groups*g_hy4_ng.ways;
    }
    g_hy4_ng.entries=n;
    memset(g_hy4_ng.key,0,n*sizeof(uint64_t));
}
static inline uint8_t *hy4_ng_bytes(unsigned j) {
    return (uint8_t *)(g_hy4_ng.key+g_hy4_ng.entries)+j*DS4_N_PLE_HEAD_DIM;
}

/* Offset and cardinality are uint32_t. Keep all 33 bits of rid+1.
 * The other 31 bits form a replacement clock. Wrap only ages a row. */
#define HY4_TAG ((UINT64_C(1)<<33)-1)
static inline unsigned hy4_ng_find(uint64_t rid) {
    const unsigned ways=g_hy4_ng.ways;
    if (!ways) return rid&(g_hy4_ng.entries-1);
    const unsigned start=((rid*UINT64_C(0x9e3779b97f4a7c15))>>g_hy4_ng.shift)*ways;
    unsigned oldest=start;
    for (unsigned j=start;j<start+ways;j++) {
        const uint64_t key=g_hy4_ng.key[j];
        if (!key || (key&HY4_TAG)==rid+1) return j;
        if (key<g_hy4_ng.key[oldest]) oldest=j;
    }
    return oldest;
}
static inline void hy4_ng_touch(unsigned j,uint64_t rid) {
    g_hy4_ng.key[j]=(rid+1) | ((uint64_t)++g_hy4_ng.tick<<33);
}

static void hy4_ng_done(unsigned i) {
    const uint64_t rid=g_hy4_ng.lane[i].rid;
    if (!g_ngc_bypass) {
        unsigned j=hy4_ng_find(rid);
        memcpy(hy4_ng_bytes(j),g_hy4_ng.lane[i].raw,DS4_N_PLE_HEAD_DIM);
        hy4_ng_touch(j,rid);
    }
    hy4_ng_decode(g_hy4_ng.lane[i].row,g_hy4_ng.lane[i].ln,g_hy4_ng.lane[i].raw);
}

static bool hy4_ng_setup(const ds4_model *m,const ds4_weights *w) {
    ds4_array_ref a;
    if (!m->ngram_tensor || m->ngram_fd<0 || !DS4_N_PLE_HEAD_DIM || DS4_N_PLE_HEAD_DIM>HY4_NG_WIDTH ||
        !model_get_array(m,"hy_v4_flash.engram.token_map",&a) || g_hy4.engram_pad_token>=a.len) return false;
    bool wide=a.type==GGUF_VALUE_UINT64 || a.type==GGUF_VALUE_INT64;
    if (!wide && a.type!=GGUF_VALUE_UINT32 && a.type!=GGUF_VALUE_INT32) return false;
    ds4_cursor c=cursor_at(m,a.data_pos);
    g_hy4_ng.size=a.len;
    g_hy4_ng.tokens=calloc(a.len,sizeof(uint64_t));
    if (!g_hy4_ng.tokens) return false;
    /* Both the file and the device are little endian. Preserve the raw
     * unsigned bit pattern of signed metadata, as in the hash function. */
    for (uint64_t i=0;i<a.len;i++)
        if (!cursor_read(&c,g_hy4_ng.tokens+i,wide ? 8 : 4)) return false;
    for (unsigned e=0;e<g_hy4.n_ple_layers;e++)
        g_hy4_ng.norm[e]=(const float *)tensor_data(m,w->layer[g_hy4.ple_layer[e]].hy4_engram_lookup_norm);
    const char *par=getenv("HY4_NGRAM_PAR");
    g_hy4_ng.io.width=par && !atoi(par) ? 1 : HY4_EVENTS;
    g_hy4_ng.io.complete=hy4_ng_done;
    hy4_events(&g_hy4_ng.io,getenv("DS4_M1_NGRAM_EVENTS"));
    /* VERDICT 12-15 (JOURNAL 07:23, 07:25) 3,566 identical output IDs
     * over two exact replays. 93,488 fewer n-gram reads. */
    const char *v=getenv("DS4_M1_NGRAM_PIPE");
    const int mode=v ? atoi(v) : 0;
    hy4_ng_layout(mode);
    g_hy4_ng.overlap=(mode&1)!=0;
    g_hy4_ng.late=(mode&4)!=0;
    hy4_e4m3_init();
    hy4_ngc_load();
    return true;
}

static bool hy4_ng_read(const ds4_model *m,uint64_t rid,float *row,const float *ln) {
    unsigned j=hy4_ng_find(rid);
    if (!g_ngc_bypass && (g_hy4_ng.key[j]&HY4_TAG)==rid+1) {
        if (g_hy4_ng.ways) hy4_ng_touch(j,rid);
        ++g_hy4_ng.hit;
        hy4_ng_decode(row,ln,hy4_ng_bytes(j));
        return true;
    }
    if (!g_ngc_bypass && g_ngc_n) {
        const uint8_t *src=hy4_ngc_get(rid);
        if (src) { ++g_ngc_hit; hy4_ng_decode(row,ln,src); return true; }
        ++g_ngc_miss;
    }
    int i=hy4_reserve(&g_hy4_ng.io);
    if (i<0) return false;
    g_hy4_ng.lane[i].rid=rid;
    g_hy4_ng.lane[i].row=row;
    g_hy4_ng.lane[i].ln=ln;
    return hy4_submit(&g_hy4_ng.io,i,m->ngram_fd,m->ngram_file_offset+rid*DS4_N_PLE_HEAD_DIM,
                      g_hy4_ng.lane[i].raw,DS4_N_PLE_HEAD_DIM);
}

#undef HY4_TAG

static bool hy4_ng_gather(const ds4_model *m,const int32_t *ctx,unsigned p0,unsigned n,float *r,unsigned capacity,
                          unsigned first,unsigned limit) {
    const unsigned ng=DS4_N_PLE_NGRAM, hpn=DS4_N_PLE_HEADS_PER_NGRAM, cols=DS4_N_PLE_HEADS, dim=DS4_N_PLE_HEAD_DIM;
    bool ok=n<=capacity;
    for (unsigned t=0;ok && t<n;t++) {
        unsigned pos=p0+t;
        uint64_t id[DS4_MAX_PLE_NGRAM];
        for (unsigned a=0;a<ng;a++) {
            unsigned token=a<=pos ? (unsigned)ctx[pos-a] : g_hy4.engram_pad_token;
            if (token>=g_hy4_ng.size) return hy4_drain(&g_hy4_ng.io,false);
            id[a]=g_hy4_ng.tokens[token];
        }
        for (unsigned e=first;ok && e<limit;e++) {
            uint64_t hash=id[0]*g_hy4.ple_multiplier[e][0];
            for (unsigned o=1;ok && o<ng;o++) {
                hash^=id[o]*g_hy4.ple_multiplier[e][o];
                for (unsigned h=0;ok && h<hpn;h++) {
                    unsigned col=(o-1)*hpn+h, k=e*cols+col;
                    uint64_t rid=hash%g_hy4.ple_head_vocab[k]+g_hy4.ple_head_offset[k];
                    ok=hy4_ng_read(m,rid,r+(((uint64_t)e*capacity+t)*cols+col)*dim,g_hy4_ng.norm[e]+col*dim);
                }
            }
        }
    }
    return hy4_drain(&g_hy4_ng.io,ok);
}

static void hy4_ng_end(void) {
    hy4_close_reader(&g_hy4_ng.io);
    if (g_ngc_n) hy4_ngc_report();
    if (g_hy4_ng.io.width) HY4_DETAIL("hy4 ngram: %llu cached, %llu reads, %llu submitted, %llu completed\n",
        g_hy4_ng.hit,g_hy4_ng.io.attempts,g_hy4_ng.io.submitted,g_hy4_ng.io.done);
    free(g_ngc_ids); free(g_ngc_rows); free(g_hy4_ng.tokens);
    g_ngc_ids=NULL; g_ngc_rows=NULL; g_ngc_n=g_ngc_hit=g_ngc_miss=g_ngc_bypass=0;
    HY4_DETAIL("hy4 ngram overlap: %llu rows, %.2f ms alongside draft, %.2f ms exposed, %u entries\n",
            g_hy4_ng.concurrent,g_hy4_ng.gather_ns/1e6,g_hy4_ng.residual_ns/1e6,g_hy4_ng.entries);
    if (g_hy4_ng.late) HY4_DETAIL("hy4 ngram deferred: %llu module rows, %.2f ms host\n",
        g_hy4_ng.delayed,g_hy4_ng.late_ns/1e6);
    /* The next setup clears just the new set of tags. */
    memset(&g_hy4_ng,0,offsetof(struct hy4_ngrams,key));
}

static double hy4_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* HY4_Q6U6_FILES (llms 12-08, apply_q6u6.py; off unless set): the serving default's 6-bit dense packs mapped beside the model; a product whose weight has
 * a pack tensor of the same name and shape runs on the pack (hy4q6_load fills the table at setup, indexed by the weight's place in the model's tensors) */
static int g_hy4q6_n, g_hy4q6_files;
static uint64_t g_hy4q6_calls;
static void hy4q6_report(void) {
    fprintf(stderr,"hy4 q6u6: %d tensors from %d files, %llu products\n",
            g_hy4q6_n,g_hy4q6_files,(unsigned long long)g_hy4q6_calls);
}

static bool hy4_mm_n(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w, uint32_t in_dim, uint32_t out_dim,
                     const ds4_gpu_tensor *x, uint32_t n) {
    const uint64_t woff=w->abs_offset;
    const hy4_layout *layout=&g_hy4_host.layout[w-m->tensors];
    const unsigned format=layout->mask;
    if (format & HY4_PACK4) return ds4_gpu_hy4_q4u4_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, n, 0, 0, NULL) != 0;
    if (format & HY4_PACK6) { g_hy4_host.q6_calls++; return ds4_gpu_hy4_q6u6_model_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, n) != 0; }
    if (layout->q6_file) {
        ++g_hy4q6_calls;
        return ds4_gpu_hy4_q6u6_tensor(out,x,layout->q6_file-1,layout->offset,in_dim,out_dim,n);
    }
    (void)hy4_rows_exact();   /* sets the GPU-side flag before any product, whatever its row count */
    /* a matrix in the Q8U8 layout (HY4_Q8U8_LIST): the simdgroup-matrix product at every row count, prefill chunks included */
    if ((format & HY4_PACK8)) return ds4_gpu_hy4_q8u8_tensor(out, x, m->map, m->size, woff, in_dim, out_dim, n) != 0;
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
        okc = okc && hy4_mm_n(n1o, m, w, in_dim, out_dim, n1x, (uint32_t)n1ext);
        return okc && ds4_gpu_tensor_copy_compute(out, 0, n1o, 0, (uint64_t)n * out_dim * 4) != 0;
    }
    if (n==1 && w->type==DS4_TENSOR_Q8_0 && !hy4_rows_exact()) {
        static int own=-1;
        if (own<0) { const char *v=getenv("HY4_Q8_OWN"); own=v ? atoi(v) : 2; }
        if (own==1 || (own==2 && (in_dim<=2048u || out_dim>=65536u)))
            return ds4_gpu_hy4_q8_mv_tensor(out,m->map,m->size,woff,in_dim,out_dim,x)!=0;
    }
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
            ok = xv && ov && hy4_mm_n(ov, m, w, in_dim, out_dim, xv, k);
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
    ds4_gpu_tensor *a[DS4_MAX_LAYER], *b[DS4_MAX_LAYER];
    uint32_t rank;
    float scale;
} hy4_adapter;

typedef struct {
    ds4_model *m;
    const ds4_weights *w;
    uint32_t C, NT, NG, verify;
    int32_t *toks;
    float *rb;
    bool erows_direct, direct_state;
    uint32_t next_row;
    ds4_gpu_tensor *ids, *emb, *x, *x1, *flat, *mix, *sp, *cur, *nrm, *qa, *qr, *kvc, *kvn, *krow, *qh, *qabs, *lat, *kqv,
                   *gate, *ao, *aout, *gg, *uu, *hm, *dd, *fo, *ekv, *evnr, *erows, *rlog, *probs, *sel, *wts, *rin, *acc, *part,
                   *sg, *su, *smid, *sexp, *rup, *hg, *hu, *hmx, *sh, *sum, *xe12, *xo12, *mid12, *outs12, *ik, *ikn, *iq, *iw,
                   *irows, *irows_n, *hnext, *logits, *mx, *mcat, *mhin, *mhout;
    ds4_gpu_tensor *kcache[DS4_MAX_LAYER], *ivals[DS4_MAX_LAYER], *igates[DS4_MAX_LAYER], *ipool[DS4_MAX_LAYER], *ebias[8];
    uint32_t kbase[DS4_MAX_LAYER], kcap[DS4_MAX_LAYER];
    ds4_gpu_tensor *kc16[DS4_MAX_LAYER];   /* llms 12-08 HY4_KV16: a window layer's keys as F16 rows (kcap + 64 rows, the slack zeroed) */   /* llms 12-08 (HY4_KV_RING): a window layer's key cache holds positions kbase .. kbase + kcap - 1 */
    ds4_gpu_tensor **views;   /* llms 12-08 (apply_bigchunk.py): grown on the heap by hy4s_view, freed by hy4s_free_views each chunk */
    uint32_t n_views, cap_views;
    /* the draft shortlist head (HY4_DRAFT_HEAD_BIN, llms 12-08): K Q8_0 rows, their global ids, and the inverse map (-1 outside the shortlist) */
    ds4_gpu_tensor *dh_w,*dh_q4;
    uint32_t dh_base,dh_limit;
    ds4_gpu_tensor *logits2, *dh_map, *dp_pick;   /* HY4_DRAFT_PIPE (apply_draftpipe.py) */
    bool ids_gpu;
    int32_t *dh_ids, *dh_inv;
    uint32_t dh_k;
    hy4_adapter adapter[2];
    ds4_gpu_tensor *lt;
    /* the serving default's expert cut (llms 12-08): the truncated / thresholded selection, rows of up to 16 */
    ds4_gpu_tensor *raw_ids, *raw_w; /* two-step router only */
    ds4_gpu_tensor *iscore_n;
    uint32_t index_period;
    uint32_t lora_first;
    int lora_pick;
} hy4_spec_ctx;

/* Single pass rank-16 correction. Export transposes X @ A @ B into
 * contiguous output rows for both Metal products. No host loop over tokens. */
enum { ONCE_FIRST=24, ONCE_LAYERS=14, ONCE_ROLES=8, ONCE_R=16 };
typedef struct {
    ds4_gpu_tensor *a, *b;
    uint64_t rows;
} hy4_patch;
static struct {
    hy4_patch maps[ONCE_LAYERS][ONCE_ROLES];
    ds4_gpu_tensor *scratch;
} g_once;

/* A virtual layer reuses weights but owns every mutable attention buffer.
 * Each range is bound and unbound as a unit, including on early exit.
 * 0,1 are the two optional repeats. Slot 2 belongs to the adapted path. */
enum { RECUR_END=36, RECUR_EXIT=42, RECUR_LANES=3, RECUR_HEAD=2 };
typedef struct {
    ds4_gpu_tensor *kcache,*kc16,*ivals,*igates,*ipool;
    uint32_t kbase;
} hy4_virtual_kv;
static struct {
    ds4_gpu_tensor *anchor,*pair,*scale,*mid,*weights,*base;
    hy4_virtual_kv mem[RECUR_LANES][RECUR_EXIT-ONCE_FIRST];
    uint32_t depth,erase;
    bool blend,skip_maps;
    float gain;
    uint64_t chunks,entered,rows,heads;
} g_recur;

static unsigned hy4_recur_end(unsigned lane,unsigned depth,bool blend) {
    if(lane==RECUR_HEAD)return blend ? RECUR_EXIT : ONCE_FIRST;
    if(lane+1>=depth)return ONCE_FIRST;
    return blend && lane==0 ? RECUR_EXIT : RECUR_END;
}
static void hy4_recur_bind(hy4_spec_ctx *s,unsigned lane,unsigned start,unsigned end) {
    for(unsigned il=start;il<end;il++) {
        hy4_virtual_kv *v=&g_recur.mem[lane][il-ONCE_FIRST];
#define HY4_BIND(field) do { ds4_gpu_tensor *p=s->field[il]; s->field[il]=v->field; v->field=p; } while(0)
        HY4_BIND(kcache); HY4_BIND(kc16); HY4_BIND(ivals); HY4_BIND(igates); HY4_BIND(ipool);
#undef HY4_BIND
        uint32_t b=s->kbase[il];s->kbase[il]=v->kbase;v->kbase=b;
    }
}
static void hy4_recur_reset(void) {
    if(g_recur.depth) fprintf(stderr,
        "hy4 recur: depth %u erase %u blend %g chunks %llu entries %llu rows %llu heads %llu\n",
        g_recur.depth,g_recur.erase,g_recur.gain,(unsigned long long)g_recur.chunks,
        (unsigned long long)g_recur.entered,(unsigned long long)g_recur.rows,(unsigned long long)g_recur.heads);
#define HY4_RELEASE(x) do { if(x) ds4_gpu_tensor_free(x); } while(0)
    for(unsigned i=0;i<RECUR_LANES;i++)for(unsigned j=0;j<RECUR_EXIT-ONCE_FIRST;j++){
        hy4_virtual_kv *v=&g_recur.mem[i][j];
        HY4_RELEASE(v->kcache);HY4_RELEASE(v->kc16);HY4_RELEASE(v->ivals);HY4_RELEASE(v->igates);HY4_RELEASE(v->ipool);
    }
    HY4_RELEASE(g_recur.anchor);HY4_RELEASE(g_recur.pair);
    HY4_RELEASE(g_recur.scale);HY4_RELEASE(g_recur.mid);HY4_RELEASE(g_recur.weights);
    HY4_RELEASE(g_recur.base);
#undef HY4_RELEASE
    memset(&g_recur,0,sizeof(g_recur));
}
static unsigned hy4_recur_depth(void) {
    if(!getenv("DS4_M1_RECUR"))return 0;
    const char *p=getenv("DS4_M1_DEPTH");
    if(!p || !strcmp(p,"2"))return 2;
    if(!strcmp(p,"3"))return 3;
    ds4_die("Hy4: DS4_M1_DEPTH must be 2 or 3 with DS4_M1_RECUR");
    return 0;
}
static bool hy4_recur_load(hy4_spec_ctx *s) {
    unsigned d=hy4_recur_depth();
    if(!d)return true;
    if(DS4_N_EMBD!=3072 || DS4_N_HC!=4 || g_hy4.n_trunk!=RECUR_EXIT || getenv("HY4_LOOP_FILE"))
        return false;
    g_recur.depth=d;
    g_recur.erase=getenv("DS4_M1_ERASE")!=NULL;
    const char *mix=getenv("DS4_M1_MIX");
    if(mix){
        if(!g_once.scratch)return false;
        char *end;
        double k=strtod(mix,&end);
        if(end==mix || *end || !(k>=-4 && k<=4))return false;
        g_recur.gain=(float)k;
        g_recur.blend=true;
    }
    const uint64_t rows=s->C;
#define HY4_NEW(t,bytes) do { if(!((t)=ds4_gpu_tensor_alloc(bytes)))goto fail; } while(0)
    HY4_NEW(g_recur.weights,4816896);
    FILE *f=fopen(getenv("DS4_M1_RECUR"),"rb");
    if(!f)goto fail;
    char h[8];
    void *ptr=ds4_gpu_tensor_contents(g_recur.weights);
    bool good=ptr && fread(h,1,8,f)==8 && !memcmp(h,"HY4E128A",8) &&
              fread(ptr,1,4816896,f)==4816896 && fgetc(f)==EOF && !ferror(f);
    fclose(f);
    if(!good)goto fail;
    HY4_NEW(g_recur.anchor,rows*49152);
    HY4_NEW(g_recur.pair,rows*98304);
    HY4_NEW(g_recur.mid,rows*2048);
    HY4_NEW(g_recur.scale,rows*32);
    if(g_recur.blend) HY4_NEW(g_recur.base,rows*12288);
    for(unsigned i=0;i<RECUR_LANES;i++){
        const unsigned last=hy4_recur_end(i,d,g_recur.blend);
        for(unsigned il=ONCE_FIRST;il<last;il++){
            hy4_virtual_kv *v=&g_recur.mem[i][il-ONCE_FIRST];
#define HY4_CLONE(field) do { if(s->field[il]) HY4_NEW(v->field,ds4_gpu_tensor_bytes(s->field[il])); } while(0)
            HY4_CLONE(kcache);HY4_CLONE(kc16);HY4_CLONE(ivals);HY4_CLONE(igates);HY4_CLONE(ipool);
#undef HY4_CLONE
            if(v->kc16 && !ds4_gpu_tensor_fill_f32(v->kc16,0,ds4_gpu_tensor_bytes(v->kc16)/4))goto fail;
        }
    }
#undef HY4_NEW
    return true;
fail:
    hy4_recur_reset();
    return false;
}


static void hy4_once_reset(void) {
    unsigned used=0;
    for(unsigned i=0;i<ONCE_LAYERS;i++) for(unsigned j=0;j<ONCE_ROLES;j++){
        hy4_patch *p=&g_once.maps[i][j];
        used+=p->rows!=0;
        if(p->a) ds4_gpu_tensor_free(p->a);
        if(p->b) ds4_gpu_tensor_free(p->b);
    }
    if(g_once.scratch){
        fprintf(stderr,"hy4 once: %u active maps\n",used);
        ds4_gpu_tensor_free(g_once.scratch);
    }
    memset(&g_once,0,sizeof g_once);
}

/* VERDICT 12-13 (JOURNAL 07:07) 112 map products checked on Metal.
 * The paired file task tied. Keep this opt-in and separate from stock. */
static bool hy4_once_load(hy4_spec_ctx *s) {
    const char *path=getenv("DS4_M1_ONCE");
    if(!path || !*path) return true;
    FILE *f=fopen(path,"rb");
    char hdr[8];
    bool ok=f && fread(hdr,1,8,f)==8 && !memcmp(hdr,"HY4R16V1",8);
    for(unsigned i=0;ok && i<ONCE_LAYERS;i++){
        const ds4_layer_weights *l=&s->w->layer[i+ONCE_FIRST];
        const ds4_tensor *weights[]={l->attn_q_a,l->attn_q_b,l->attn_kv_a_mqa,
            l->hy4_attn_gate,l->attn_output,l->ffn_gate_shexp,l->ffn_up_shexp,l->ffn_down_shexp};
        for(unsigned j=0;ok && j<ONCE_ROLES;j++){
            uint32_t h[4];
            const ds4_tensor *w=weights[j];
            ok=w && fread(h,4,4,f)==4 && h[0]==i+ONCE_FIRST && h[1]==j &&
               h[2]==w->dim[0] && h[3]==w->dim[1];
            hy4_patch *p=&g_once.maps[i][j];
            for(unsigned side=0;ok && side<2;side++){
                uint64_t bytes=(uint64_t)h[2+side]*ONCE_R*sizeof(float);
                ds4_gpu_tensor *t=ds4_gpu_tensor_alloc(bytes);
                if(side) p->b=t; else p->a=t;
                void *dst=t ? ds4_gpu_tensor_contents(t) : NULL;
                ok=dst && fread(dst,1,bytes,f)==bytes;
            }
            if(!ok) fprintf(stderr,"hy4 once: invalid map at layer %u role %u\n",i+ONCE_FIRST,j);
        }
    }
    if(f){ok=ok && fgetc(f)==EOF && !ferror(f); fclose(f);}
    if(ok) g_once.scratch=ds4_gpu_tensor_alloc((uint64_t)s->C*ONCE_R*sizeof(float));
    if(!g_once.scratch){hy4_once_reset();return false;}
    fprintf(stderr,"hy4 once: loaded 112 maps\n");
    return true;
}

static bool hy4_project(unsigned il, unsigned role, ds4_gpu_tensor *y, const ds4_model *m,
                        const ds4_tensor *w, uint32_t d, uint32_t width,
                        const ds4_gpu_tensor *x, uint32_t n) {
    if(!hy4_mm_n(y,m,w,d,width,x,n)) return false;
    if(g_recur.skip_maps || !g_once.scratch || il<ONCE_FIRST || il>=ONCE_FIRST+ONCE_LAYERS) return true;
    if(d!=w->dim[0] || width!=w->dim[1]) return false;
    hy4_patch *p=&g_once.maps[il-ONCE_FIRST][role];
    if(!ds4_gpu_hy4_f32_splitk_buf_tensor(g_once.scratch,x,p->a,d,ONCE_R,n) ||
       !ds4_gpu_hy4_lora_up_tensor(y,g_once.scratch,p->b,ONCE_R,width,n,1.0f)) return false;
    p->rows+=n;
    return true;
}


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

/* HY4_KV_RING (llms 12-08, apply_kvring.py; ON by default since hy4_dskvring_job: dumps, tokens and drafts identical through 60 / 30 forced compactions,
 * the serve's replies identical with a rollback re-fed, the 1,024-row chunk's decode at 32k x0.654; HY4_KV_RING=0 restores the linear caches): a window layer's key cache holds a sliding range of positions, kbase .. kbase + kcap - 1, kbase a
 * multiple of 64 so the FA's 64-key blocks fall where the linear cache puts them (bitwise), instead of every position up to the context (30 of the 43 key caches,
 * ~2.2 GB at a 32k context). A compaction moves the newest cells to the front when a chunk would pass the end, keeping about half the capacity for a request that
 * rolls back; the serve feeds from 0 a request that keeps fewer rows than the sliding range serves. HY4_KV_RING_CAP forces the capacity (a test). */
static unsigned long long g_kvring_moves, g_kvring_refeeds;
static void hy4_kvring_report(void) { HY4_DETAIL("hy4 kv ring: %llu compactions, %llu re-feeds from 0\n", g_kvring_moves, g_kvring_refeeds); }
static bool hy4_kvring_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_KV_RING"); v = e ? atoi(e) != 0 : 1; if (v) { atexit(hy4_kvring_report); HY4_DETAIL("hy4 kv ring: the window layers' key caches slide\n"); } }
    return v != 0;
}
static bool hy4_fa2p_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_FA2P"); v = e && atoi(e) != 0; if (v) HY4_DETAIL("hy4 fa2p: the indexed layers' verify attention on the two-pass kernels\n"); }
    return v != 0;
}
static bool hy4_kv16_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_KV16"); v = e && atoi(e) != 0; if (v) HY4_DETAIL("hy4 kv16: the window layers' keys kept as F16 rows\n"); }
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
/* A restart at p needs state p-1, which a window of at least two
 * also needs as a key. A sliding capacity is a multiple of 64 so
 * wrapping never splits either kind of routing credit block. */
static uint32_t hy4_history_rows(uint32_t C,uint32_t NT) {
    if (DS4_N_SWA>=2 && hy4_kvring_on())
        for (unsigned l=0;l<g_hy4.n_trunk;l++)
            if (g_hy4.window[l]) return hy4_kvring_cap(C,NT);
    return NT;
}
/* Only an incomplete group can contribute to a future pooled key. Preserve
 * every possible rollback point in the sliding KV horizon, including the
 * draft's unverified lead (at most 15) and the previous group boundary.
 * A chunk crosses the end by at most C-1 rows. Keep pooled keys linear. */
static uint32_t hy4_pool_period(uint32_t C, uint32_t NT) {
    const char *opt=getenv("DS4_M1_KPOOL_RING");
    if (!opt || !atoi(opt)) return 0;
    const uint64_t kp=g_hy4.kpool, cap=hy4_history_rows(C,NT);
    const uint64_t period=((cap+16+kp-1)/kp+1)*kp;
    return period+C-1 < NT ? (uint32_t)period : 0;
}
static uint32_t hy4s_kvring_base(const hy4_spec_ctx *s) {
    uint32_t b = 0;
    for (uint32_t il = 0; il < g_hy4.n_trunk; il++) if (s->kcap[il] < s->NT && s->kbase[il] > b) b = s->kbase[il];
    if(g_recur.depth)for(unsigned i=0;i<RECUR_LANES;i++)
        for(unsigned j=0;j<RECUR_EXIT-ONCE_FIRST;j++)if(g_recur.mem[i][j].kbase>b)b=g_recur.mem[i][j].kbase;
    return b;
}
static void hy4s_kvring_reset(hy4_spec_ctx *s) { for (uint32_t il = 0; il < g_hy4.n_trunk; il++) s->kbase[il] = 0;
    if(g_recur.depth)for(unsigned i=0;i<RECUR_LANES;i++)
        for(unsigned j=0;j<RECUR_EXIT-ONCE_FIRST;j++)g_recur.mem[i][j].kbase=0;
}
/* make rows p0 .. p0 + n - 1 storable in layer il's sliding cache; false when the window of row p0 reaches below the base (the serve re-feeds before that) */
static bool hy4s_kvring_fit(hy4_spec_ctx *s, uint32_t il, uint32_t p0, uint32_t n, uint32_t KD) {
    const uint32_t cap = s->kcap[il], base = s->kbase[il];
    const uint32_t need_from = p0 + 1u > DS4_N_SWA ? ((p0 + 1u - DS4_N_SWA) / 64u) * 64u : 0u;
    if (need_from < base) { fprintf(stderr, "hy4 kv ring: layer %u position %u needs cells from %u below the base %u\n", il, p0, need_from, base); return false; }
    if (p0 + n - base <= cap) return true;
    uint32_t nb = p0 + n > cap / 2u ? ((p0 + n - cap / 2u + 63u) / 64u) * 64u : 0u;
    if (nb > need_from) nb = need_from;
    if (nb <= base || p0 + n - nb > cap || nb - base < p0 - nb) { fprintf(stderr, "hy4 kv ring: layer %u no room at %u (base %u cap %u)\n", il, p0, base, cap); return false; }
    if (p0 > nb && s->kcache[il] && !ds4_gpu_tensor_copy_compute(s->kcache[il], 0, s->kcache[il], (uint64_t)(nb - base) * KD * 4, (uint64_t)(p0 - nb) * KD * 4)) return false;
    if (p0 > nb && s->kc16[il] && !ds4_gpu_tensor_copy_compute(s->kc16[il], 0, s->kc16[il], (uint64_t)(nb - base) * KD * 2, (uint64_t)(p0 - nb) * KD * 2)) return false;
    s->kbase[il] = nb;
    g_kvring_moves++;
    return true;
}
static int hy4_favec_rows(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_FA_VEC"); v = e ? atoi(e) : 0; if (v > 16) v = 16; if (v < 0) v = 0; }
    return v;
}
/* Window decompression uses half-precision K and V on long prompts. */
static ds4_gpu_tensor *g_wd_kbt[DS4_MAX_LAYER], *g_wd_eye, *g_wd_eyeo, *g_wd_kn, *g_wd_vf, *g_wd_kh, *g_wd_vh;
static uint64_t g_wd_cap, g_wd_calls, g_wd_built, g_wd_packed_calls;
static unsigned g_wd_packed;
/* Retain transposed weights across requests. Retire expansion scratch
 * and the one-hot construction buffers after the last prefill fence. */
static void hy4_wd_end_prefill(void) {
    ds4_gpu_tensor **slots[] = {&g_wd_kn, &g_wd_vf, &g_wd_kh, &g_wd_vh,
                                &g_wd_eye, &g_wd_eyeo};
    for (size_t i = 0; i < sizeof slots / sizeof slots[0]; ++i) {
        if (*slots[i]) ds4_gpu_tensor_free(*slots[i]);
        *slots[i] = NULL;
    }
    g_wd_cap = 0;
}

static void hy4_wd_report(void) {
    if (g_wd_packed) HY4_DETAIL("packed KV calls %llu mode %u\n",g_wd_packed_calls,g_wd_packed);
    HY4_DETAIL("hy4 wd: %llu decompressed window passes, %llu key matrices built\n",
            (unsigned long long)g_wd_calls,(unsigned long long)g_wd_built);
}
static int hy4_wd_mode(void) {
    static int v = -1;
    if (v < 0) {
        /* VERDICT 12-13 (JOURNAL 21:28): kvperm matched 2,013,265,920
         * FP16 words. kvuse matched 63 IDs and 6,144 private checks. */
        const char *p=getenv("DS4_M1_WAVE_KV");
        g_wd_packed=!p ? 0 : !strcmp(p,"1") ? 1 : !strcmp(p,"2") ? 2 : 0;
        const char *e=getenv("HY4_WIN_DECOMP");
        v=e && atoi(e)==1;
        if (v) atexit(hy4_wd_report);
    }
    return v;
}
static int hy4_wd_fapf(void) { static int v = -1; if (v < 0) { const char *e = getenv("HY4_FA_PREFILL"); v = e ? atoi(e) : 0; } return v; }
/* HY4_WIN_DECOMP_MIN (default 512): the fewest rows a pass takes the decompressed form -- a cell's expansion pays only over enough queries (the 11-23
 * steelman: ~400 a cell in multiply-adds; 11-22's form lost on a 495-row append, x0.79) */
static int hy4_wd_min(void) { static int v = -1; if (v < 0) { const char *e = getenv("HY4_WIN_DECOMP_MIN"); v = e ? atoi(e) : 512; if (v < 16) v = 16; } return v; }

/* VERDICT 12-15 (JOURNAL 01:54) ringmix. Equal token IDs across 24
 * requests with the same kernels, including eviction and rewind.
 * OP28, specialized to the real consumers. The decode and prefill
 * intervals must cover every width, including a short final chunk.
 * Packed K and V round every input to half before use. */
static bool hy4_half_windows(uint32_t capacity) {
    const char *only=getenv("HY4_WIN_KC16_ONLY");
    if (!only || strcmp(only,"1") || !hy4_kv16_on()) return false;
    const int first=hy4_wd_fapf(), last=hy4_favec_rows();
    if (last < (int)capacity && (first<=0 || last+1<first)) return false;
    if (!hy4_wd_mode() || first<=0 || first>(int)capacity || hy4_wd_min()>(int)capacity) return true;
    return g_wd_packed==1 && DS4_N_KV_LORA==512 && DS4_N_ROT==64 &&
           DS4_N_KEY_MLA==256 && DS4_N_VALUE_MLA==256;
}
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
        g_wd_kbt[il] = hy4_worker_alloc((uint64_t)NH * NOPE * KVL * 2);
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
    const unsigned fused=KVL==512 && KD==576 && NOPE==192 && HK==256 && HV==256 ? g_wd_packed : 0;
    bool ok = fused==1 || hy4_wd_kbt(m, l, il, NH);
    const uint32_t pos0 = p0 - kb, k0 = pos0 + 1u > NSWA ? ((pos0 + 1u - NSWA) / 64u) * 64u : 0u, n_keys = pos0 + n - k0, n_pad = (n_keys + 63u) / 64u * 64u;
    const uint64_t need = (uint64_t)n_pad * NH;
    /* k0 rounds down by at most 63. Thus pos0 - k0 <= window + 62.
     * Reserve the whole prefill once. Never replace storage referenced by
     * an in-flight command. No decode row needs this expansion. */
    if (ok && !g_wd_cap) {
        const uint64_t rows = ((uint64_t)s->C + NSWA + 62u + 63u) & ~UINT64_C(63);
        const uint64_t count = rows * DS4_N_HEAD;
        if (fused!=1) {
            g_wd_kn = ds4_gpu_tensor_alloc(count * NOPE * 4);
            g_wd_vf = ds4_gpu_tensor_alloc(count * HV * 4);
        }
        g_wd_kh = ds4_gpu_tensor_alloc(count * HK * 2);
        g_wd_vh = ds4_gpu_tensor_alloc(count * HV * 2);
        HY4_STEP((fused==1 || (g_wd_kn && g_wd_vf)) && g_wd_kh && g_wd_vh, "wd scratch");
        if (ok) g_wd_cap = count;
    }
    HY4_STEP(need <= g_wd_cap, "window bounds");
    /* The exact view size specifies the element width to the packed kernel. */
    const uint64_t step=(uint64_t)KD*(s->kcache[il] ? 4 : 2);
    ds4_gpu_tensor *cache=s->kcache[il] ? s->kcache[il] : s->kc16[il];
    ds4_gpu_tensor *kcv=ok ? HY4S_VIEW(s,cache,k0*step,n_keys*step) : NULL;
    HY4_STEP(kcv != NULL, "wd cache view");
    if (fused!=1) {
        HY4_STEP(ds4_gpu_hy4_mm_f16w_tensor(g_wd_kn, kcv, KD, g_wd_kbt[il], KVL, NH * NOPE, n_keys), "wd keys (no-position part)");
        HY4_STEP(ds4_gpu_hy4_q8u8_heads_tensor(g_wd_vf, HV, NH * HV, kcv, 0, KD, m->map, m->size, l->attn_v_b->abs_offset, HV, KVL, NH, n_keys), "wd values");
        HY4_STEP(ds4_gpu_hy4_kv_decomp_tensor(g_wd_kh, g_wd_vh, g_wd_kn, g_wd_vf, kcv, n_keys, n_pad, NH, NOPE, HK, HV, KD, KVL), "wd assemble");
    }
    if (ok && fused) {
        /* In audit mode, both FP32 intermediates have retired after assembly.
         * Reuse them to hold the new FP16 outputs for bytewise comparison. */
        ds4_gpu_tensor *kh=fused==2 ? g_wd_kn : g_wd_kh;
        ds4_gpu_tensor *vh=fused==2 ? g_wd_vf : g_wd_vh;
        HY4_STEP(ds4_gpu_hy4_window_kv_tensor(kh,vh,kcv,m->map,m->size,
                l->attn_k_b->abs_offset,l->attn_v_b->abs_offset,n_keys,n_pad,NH),"wd packed KV");
        if (ok && fused==2) {
            HY4_STEP(ds4_gpu_end_commands()!=0,"wd audit fence");
            if (!ok) return false;
            const size_t words=need*HK;
            const uint16_t *a=ds4_gpu_tensor_contents(kh), *b=ds4_gpu_tensor_contents(g_wd_kh),
                           *c=ds4_gpu_tensor_contents(vh), *d=ds4_gpu_tensor_contents(g_wd_vh);
            if (!a || !b || !c || !d) return false;
            unsigned long long diff[2]={0};
            uint16_t first[4]={0};
            for (size_t i=0;i<words;i++) {
                if (a[i]!=b[i] && !diff[0]++) {first[0]=a[i];first[1]=b[i];}
                if (c[i]!=d[i] && !diff[1]++) {first[2]=c[i];first[3]=d[i];}
            }
            fprintf(stderr,"packed KV layer %u rows %u padded %u words %zu differences %llu %llu first %04x/%04x %04x/%04x\n",
                    il,n_keys,n_pad,words,diff[0],diff[1],first[0],first[1],first[2],first[3]);
            HY4_STEP(ds4_gpu_begin_commands(),"wd audit begin");
            HY4_STEP(!diff[0] && !diff[1],"wd packed data differ");
        }
        ++g_wd_packed_calls;
    }
    HY4_STEP(ds4_gpu_hy4_fa_mha_tensor(out, s->qh, g_wd_kh, g_wd_vh, m->map, m->size, l->attn_sinks->abs_offset, NH, HK, pos0, k0, n_pad, NSWA,
                                       1.0f / sqrtf((float)HK), n), "wd attention");
    if (ok) g_wd_calls++;
    return ok;
}
/* HY4_FA2P_GATHER converts F32 to F16 in the consuming tile. */
static bool hy4_fa2pg_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("HY4_FA2P_GATHER"); v = e && atoi(e) != 0; if (v) HY4_DETAIL("hy4 indexed attention: convert F32 keys in the tile\n"); }
    return v != 0;
}
/* HY4_GLUE_FUSE (llms 12-10, off unless set): bit 1 the HC pre step in three dispatches at full width (ds4_gpu_hy4_hc_pre3_tensor; a re-association of the flat
 * norm, not bitwise), bit 2 a residual add and its RMS norm in one dispatch (ds4_gpu_hy4_add_rms_norm_weight_rows_tensor; bitwise). The counters print at exit,
 * so a null read is never an arm that did not run. WHY: the verify's glue costs ~7 us a dispatch in situ (hy4_dsdblglue_job); HY4_HC_FUSE2 lost by narrowing. */
static uint64_t g_hy4_glue_pre3 = 0, g_hy4_glue_addnorm = 0, g_hy4_glue_pre4 = 0, g_hy4_glue_normexp = 0, g_hy4_glue_rsc = 0, g_hy4_key_saved = 0;
/* HY4_LOOP_FILE (llms 12-10, off unless set): THE GATED SECOND PASS (UpLoop, arXiv 2610.25004; the loop of arXiv 2612.13385) -- after the trunk's last layer, layers
 * a .. NL-1 run again on every row of the pass: the second pass reads the first pass's key cache (no cache row written, so the cache and every later token see pass 1
 * exactly), skips the n-gram mix, multiplies its attention and FFN outputs by per-dimension gates (zero gates = the base model), and puts its own rank-r adapter on
 * attn_output in place of HY4V_LORA's. The file (work/20261210_jit/loop_export.py): "HY4LOOP1", u32 a, b, E, r; per layer a..b: f32 g_attn[E], g_ffn[E], u32 in,
 * f32 read[r][in], f32 write[E][r]. Exit line 'hy4 loop: N second passes over a-b'. */
/* HY4_HEAD_SKIP (llms 12-10, Astra's item 3; off unless set): the serve's prompt feed skips the vocabulary product of every chunk before the request's last -- the
 * feed reads only the last chunk's logits; each chunk's hnext (the draft block's states) is still made. Exit line 'hy4 head skip: N chunk products skipped'. */
static bool g_hy4_skip_head = false;
static uint64_t g_hy4_head_skips = 0;
static void hy4_head_skip_report(void) { HY4_DETAIL("hy4 head skip: %llu chunk products skipped\n", (unsigned long long)g_hy4_head_skips); }
static int hy4_head_skip_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("HY4_HEAD_SKIP"); v = e && atoi(e) != 0; if (v) atexit(hy4_head_skip_report); } return v; }
static struct {
    int state;
    uint32_t a,b;
    ds4_gpu_tensor *ga[DS4_MAX_LAYER], *gf[DS4_MAX_LAYER], *lt;
    hy4_adapter adapter;
    uint64_t passes;
} g_loop;
static bool hy4_load_f32(FILE *f, ds4_gpu_tensor **dst, size_t count) {
    *dst=hy4_worker_alloc(count*sizeof(float));
    void *data=*dst ? ds4_gpu_tensor_contents(*dst) : NULL;
    return data && fread(data,sizeof(float),count,f)==count;
}
static void hy4_loop_report(void) {
    if (g_loop.state==1) fprintf(stderr,"hy4 loop: %llu second passes over %u-%u\n",
             (unsigned long long)g_loop.passes,g_loop.a,g_loop.b);
}
static bool hy4_loop_load(uint32_t C,uint32_t NL) {
    const char *path=getenv("HY4_LOOP_FILE");
    if (!path || !*path) return true;
    FILE *f=fopen(path,"rb");
    char magic[8];
    uint32_t h[4];
    hy4_adapter *p=&g_loop.adapter;
    const uint32_t E=DS4_N_EMBD;
    bool good=f && fread(magic,1,8,f)==8 && !memcmp(magic,"HY4LOOP1",8)
        && fread(h,4,4,f)==4 && h[2]==E && h[0]<=h[1] && h[1]==NL-1 && h[3] && h[3]<=32;
    if (good) { g_loop.a=h[0]; g_loop.b=h[1]; p->rank=h[3]; p->scale=1; }
    for (uint32_t i=g_loop.a;good && i<=g_loop.b;i++) {
        uint32_t in;
        good=hy4_load_f32(f,&g_loop.ga[i],E) && hy4_load_f32(f,&g_loop.gf[i],E) &&
            fread(&in,4,1,f) && in==hy4s_heads(i)*DS4_N_VALUE_MLA &&
            hy4_load_f32(f,&p->a[i],(size_t)in*p->rank) && hy4_load_f32(f,&p->b[i],(size_t)E*p->rank);
    }
    if (f) fclose(f);
    if (good) g_loop.lt=hy4_worker_alloc((uint64_t)C*p->rank*4);
    g_loop.state=good && g_loop.lt;
    fprintf(stderr,"hy4 loop: %s %s -- second pass over %u-%u, adapter rank %u\n",
            g_loop.state ? "LOADED" : "NOT LOADED",path,g_loop.a,g_loop.b,p->rank);
    return g_loop.state;
}
static void hy4_glue_report(void) {
    if (g_hy4_key_saved) HY4_DETAIL("hy4 joint key: %llu dispatches saved\n",(unsigned long long)g_hy4_key_saved);
    HY4_DETAIL("hy4 glue fuse: %llu HC pre steps in three dispatches, %llu residual adds fused with their norm, %llu HC pre steps in two, %llu post norms fused with the expand, %llu compact router selects\n",
            (unsigned long long)g_hy4_glue_pre3, (unsigned long long)g_hy4_glue_addnorm, (unsigned long long)g_hy4_glue_pre4, (unsigned long long)g_hy4_glue_normexp, (unsigned long long)g_hy4_glue_rsc);
}
static uint32_t hy4_glue_fuse(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("HY4_GLUE_FUSE"); v = e ? atoi(e) : 0; if (v < 0) v = 0;
        if (v) { HY4_DETAIL("hy4 glue fuse: bits %d (1: the HC pre step in three dispatches; 2: residual add + RMS norm in one; 4: the HC pre step in two; 8: post norm + expand in one; 16: the router's select + cut in one; 32: direct key store; 64: include query rotation)\n", v); atexit(hy4_glue_report); }
    }
    return (uint32_t)v;
}
static bool hy4_joint_key(void) {
    return (hy4_glue_fuse()&32u) && DS4_N_KV_LORA==512 && DS4_N_ROT==64;
}
/* At p, attend to at most top-1 complete groups and p%kp+1 new
 * keys. The position alone determines both the count and its maximum.
 * Overlapping draft commands borrow immutable slices, even after rollback. */
static uint32_t hy4_index_span(void) {
    uint32_t kp=g_hy4.kpool, groups=DS4_N_INDEXER_TOP_K/kp;
    return (groups ? groups : 1)*kp;
}
static uint32_t hy4_index_count(uint32_t p, uint32_t span, uint32_t kp) {
    return p<span ? p+1 : span-kp+p%kp+1;
}

// These independent projections share the complete input. The chosen
// outputs still own their ordinary buffers. Corrections run on the old path.
static bool hy4_groups(unsigned which, unsigned n, const ds4_model *m,
                        const ds4_tensor *a, const ds4_tensor *b, const ds4_tensor *c) {
    return (g_hy4_host.group&which) && n<=8 && !g_once.scratch &&
           (hy4_format(m,a)&hy4_format(m,b)&HY4_PACK4) && (!c || (hy4_format(m,c)&HY4_PACK4));
}

static bool hy4_group(const ds4_model *m, const ds4_gpu_tensor *x, unsigned n,
                       const ds4_tensor *a, ds4_gpu_tensor *u,
                       const ds4_tensor *b, ds4_gpu_tensor *v,
                       const ds4_tensor *c, ds4_gpu_tensor *w) {
    const uint32_t cols[]={a->dim[1],b->dim[1],c ? c->dim[1] : 0};
    const uint64_t offset[]={a->abs_offset,b->abs_offset,c ? c->abs_offset : 0};
    ds4_gpu_tensor *out[]={u,v,w};
    if (a->dim[0]!=b->dim[0] || (c && c->dim[0]!=a->dim[0]) ||
        !ds4_gpu_hy4_q4_group(m->map,m->size,x,n,a->dim[0],cols,offset,out)) return false;
    g_hy4_host.saved_dispatch+=1+(c!=NULL);
    return true;
}

typedef enum { HY4_FULL, HY4_FUSE_POST, HY4_WRITE_KV, HY4_REUSE_KV } hy4_pass;
static bool hy4s_attention(hy4_spec_ctx *s, uint32_t il, uint32_t p0, uint32_t n, bool win, bool idx, hy4_pass pass) {
    const bool kshare=pass==HY4_REUSE_KV, konly=pass==HY4_WRITE_KV;
    ds4_model *m = s->m;
    const ds4_layer_weights *l = &s->w->layer[il];
    const uint32_t E = DS4_N_EMBD, QR = DS4_N_LORA_Q, KVL = DS4_N_KV_LORA, KD = DS4_N_KV_LORA + DS4_N_ROT, HK = DS4_N_KEY_MLA,
                   NOPE = HK - DS4_N_ROT, HV = DS4_N_VALUE_MLA, NROT = DS4_N_ROT, IH = DS4_N_INDEXER_HEAD, IN = DS4_N_INDEXER_HEAD_DIM,
                   KP=g_hy4.kpool, NSWA=DS4_N_SWA, span=hy4_index_span(), NH=hy4s_heads(il);
    const float ext0 = 0.0f, fs1 = 1.0f, af1 = 1.0f, base = win ? g_hy4.rope_freq_base_window : g_ds4_shape.rope_freq_base;
    bool ok = true;
    const bool sel_any=idx && !konly && p0+n>span;
    const uint32_t max_rows=sel_any ? span : p0+n;
    const ds4_gpu_tensor *counts=sel_any ? HY4S_VIEW(s,s->irows_n,(uint64_t)p0*4,(uint64_t)n*4) : NULL;
    HY4_STEP(!sel_any || counts,"index counts");
    const ds4_tensor *ik=idx && s->NT>span ? l->indexer_attn_k : NULL;
    const bool qkv=!konly && !kshare && hy4_groups(1,n,m,l->attn_q_a,l->attn_kv_a_mqa,ik);
    if (qkv) HY4_STEP(hy4_group(m,s->nrm,n,l->attn_q_a,s->qa,l->attn_kv_a_mqa,s->kvc,ik,s->ik),"query and keys");
    else if (!konly) HY4_STEP(hy4_project(il, 0, s->qa, m, l->attn_q_a, E, QR, s->nrm, n), "spec q_a");
    if (!konly) HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->qr, s->qa, m->map, m->size, l->attn_q_a_norm->abs_offset, QR, n, DS4_RMS_EPS), "spec q_a norm");
    if (!qkv && !kshare) HY4_STEP(hy4_project(il, 2, s->kvc, m, l->attn_kv_a_mqa, E, KD, s->nrm, n), "spec kv_a");
    const bool direct_key=hy4_joint_key();
    if (!kshare && !direct_key) HY4_STEP(ds4_gpu_glm_kv_lora_rms_norm_tensor(s->kvn, s->kvc, m->map, m->size, l->attn_kv_a_norm->abs_offset, n, KD, KVL, DS4_RMS_EPS), "spec kv norm");
    if (!konly) HY4_STEP(hy4_project(il, 1, s->qh, m, l->attn_q_b, QR, NH * HK, s->qr, n), "spec q_b");
    const bool wd = hy4_wd_mode() && win && !konly && !kshare && hy4_wd_fapf() > 0 && n >= (uint32_t)hy4_wd_fapf() && n >= (uint32_t)hy4_wd_min() && HK == 256u && HV == 256u && NH <= 64u &&
                    (hy4_format(m,l->attn_k_b) & HY4_PACK8) && (hy4_format(m,l->attn_v_b) & HY4_PACK8);
    /* the per-head products on the Q8U8 matrix kernel when the file carries them in the U8 layout (HY4_Q8U8_LIST names attn_k_b / attn_v_b) */
    if (konly || wd) { }
    else if ((hy4_format(m,l->attn_k_b) & HY4_PACK8))
        HY4_STEP(ds4_gpu_hy4_q8u8_heads_tensor(s->qabs, KD, NH * KD, s->qh, HK, NH * HK, m->map, m->size, l->attn_k_b->abs_offset, KVL, NOPE, NH, n), "spec k_b (u8)");
    else
    HY4_STEP(ds4_gpu_hy4_heads_mv_rows_tensor(s->qabs, KD, NH * KD, s->qh, HK, NH * HK, m->map, m->size, l->attn_k_b->abs_offset, l->attn_k_b->type,
                                              KVL, NOPE, NH, n), "spec k_b");
    const bool qjoin=direct_key && !kshare && !konly && HK==256 && NH<=64 && (hy4_glue_fuse()&64);
    const uint32_t pitch=wd ? HK : KD;
    ds4_gpu_tensor *rot=wd ? s->qh : s->qabs;
    if (!konly && !qjoin) HY4_STEP(ds4_gpu_hy4_qrot_rows_tensor(rot,s->qh,NH,HK,NOPE,
        pitch,pitch-NROT,NROT,p0,base,NH*HK,NH*pitch,n),"spec q rope");
    /* Fit before borrowing a slice. RoPE now writes in its final slot.
     * A half-only window borrows the unoccupied value output instead. */
    const bool kring=win && s->kcap[il]<s->NT;
    if (kring && !kshare) HY4_STEP(hy4s_kvring_fit(s,il,p0,n,KD),"spec kv ring fit");
    const uint32_t kb=kring ? s->kbase[il] : 0;
    if (ok && !kshare && direct_key) {
        HY4_STEP(ds4_gpu_hy4_key(s->kcache[il],s->kc16[il],p0-kb,s->kvc,m->map,m->size,
            l->attn_kv_a_norm->abs_offset,n,p0,base,DS4_RMS_EPS,s->qh,rot,qjoin ? NH : 0,pitch),"spec key store");
        if (ok) g_hy4_key_saved+=2+(s->kc16[il]!=NULL)+qjoin;
    } else if (ok && !kshare) {
        const uint64_t off=(uint64_t)(p0-kb)*KD, words=(uint64_t)n*KD;
        ds4_gpu_tensor *keys=s->kcache[il] ? HY4S_VIEW(s,s->kcache[il],off*4,words*4) : s->krow;
        HY4_STEP(keys && ds4_gpu_hy4_krow_rows_tensor(keys,s->kvn,s->kvc,KVL,KD,n),"spec k rows");
        HY4_STEP(ds4_gpu_rope_tail_tensor(keys,n,1,KD,NROT,p0,g_ds4_shape.rope_orig_ctx,
            false,base,fs1,ext0,af1,32.0f,1.0f),"spec k rope");
        if (s->kc16[il]) HY4_STEP(ds4_gpu_hy4_f16_rows_tensor(s->kc16[il],off*2,keys,0,words),"spec k store f16");
    }
    const ds4_gpu_tensor *rowsT = NULL;
    if (idx && s->NT>span) {
        if (!kshare) {   /* HY4_LOOP_FILE: the second pass writes no indexer key, value or pool row */
        const uint32_t period=s->index_period, at=period ? p0%period : p0;
        const uint64_t pitch=(uint64_t)IN*4;
        ds4_gpu_tensor *vrows = HY4S_VIEW(s, s->ivals[il], at*pitch, n*pitch);
        ds4_gpu_tensor *grows = HY4S_VIEW(s, s->igates[il], at*pitch, n*pitch);
        HY4_STEP(vrows && grows, "spec indexer views");
        if (!qkv) HY4_STEP(hy4_mm_n(s->ik, m, l->indexer_attn_k, E, IN, s->nrm, n), "spec indexer k");
        HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->ikn, s->ik, m->map, m->size, l->indexer_k_norm->abs_offset, IN, n, DS4_RMS_EPS), "spec indexer k norm");
        HY4_STEP(hy4_mm_n(vrows, m, l->hy4_indexer_compressor_value, IN, IN, s->ikn, n), "spec indexer value");
        HY4_STEP(hy4_mm_n(grows, m, l->indexer_compressor_gate, IN, IN, s->ikn, n), "spec indexer gate");
        const uint32_t kpg0 = p0 / KP, kpng = (p0 + n) / KP - p0 / KP;
        if (kpng) {
            ds4_gpu_tensor *pall = HY4S_VIEW(s, s->ipool[il], (uint64_t)kpg0 * IN * 4, (uint64_t)kpng * IN * 4);
            HY4_STEP(pall != NULL, "spec pool rows view");
            HY4_STEP(ds4_gpu_hy4_kpool_rows_tensor(pall, s->ivals[il], s->igates[il], m->map, m->size, l->indexer_compressor_ape->abs_offset,
                                                   l->indexer_compressor_norm->abs_offset, IN, KP, at - p0%KP, kpng, DS4_RMS_EPS), "spec kpool (rows)");
            HY4_STEP(ds4_gpu_hy4_rope_tail_step_tensor(pall, kpng, 1, IN, NROT, kpg0 * KP, KP, g_ds4_shape.rope_orig_ctx, false, base, fs1, ext0, af1,
                                                       32.0f, 1.0f), "spec pool rope (rows)");
        }
        if (period && at+n>period) {
            const uint64_t bytes=(at+n-period)*pitch;
            HY4_STEP(ds4_gpu_tensor_copy_compute(s->ivals[il],0,s->ivals[il],period*pitch,bytes),"index value wrap");
            HY4_STEP(ds4_gpu_tensor_copy_compute(s->igates[il],0,s->igates[il],period*pitch,bytes),"index gate wrap");
        }
        }
        if (sel_any) {
            HY4_STEP(hy4_mm_n(s->iq, m, l->indexer_attn_q_b, QR, IH * IN, s->qr, n), "spec indexer q");
            HY4_STEP(ds4_gpu_rope_tail_tensor(s->iq, n, IH, IN, NROT, p0, g_ds4_shape.rope_orig_ctx, false, base, fs1, ext0, af1, 32.0f, 1.0f), "spec indexer q rope");
            HY4_STEP(hy4_mm_n(s->iw, m, l->indexer_proj, E, IH, s->nrm, n), "spec indexer weights");
            /* HY4_IDX_BATCH (llms 12-08, default 1): every row of the pass selected at once when every row holds more than 512 groups (the causal top-k's
             * floor: positions from 2,052); each step computes a row as the one-row path does, so decode, verify and prefill select alike */
            static int ixb=-1;
            if (ixb<0) { const char *e=getenv("HY4_IDX_BATCH"); ixb=!e || atoi(e); }
            const uint32_t g_lastb = (p0 + n - 1) / KP;
            /* HY4_IDX_SPLIT=1 (llms 12-08, apply_idxsplit.py; off unless set): a pass whose first row holds 512 or fewer groups (the chunk holding position
             * 2,048) batches its rows from the first one holding 513 (t_b); the rows before it keep the one-row path */
            static int ixs = -1;
            if (ixs < 0) { const char *v = getenv("HY4_IDX_SPLIT"); ixs = v && atoi(v) != 0; if (ixs) HY4_DETAIL("hy4 idx: a pass straddling the selection's start batches its selecting rows\n"); }
            const uint32_t prefix=p0<span ? span-p0 : 0;
            if (prefix) HY4_STEP(ds4_gpu_hy4_index_rows(s->irows,NULL,0,prefix,p0,KP,span),
                                "spec contiguous prefix");
            const uint32_t start=span/KP<=512 ? 513u*KP : span;
            uint32_t t_b=p0<start ? start-p0 : 0;
            bool batched=ixb && t_b<n && (!t_b || ixs);
            if (batched) {
                const uint32_t nb_ = n - t_b, pb_ = p0 + t_b;
                ds4_gpu_tensor *iqb = t_b ? HY4S_VIEW(s, s->iq, (uint64_t)t_b * IH * IN * 4, (uint64_t)nb_ * IH * IN * 4) : s->iq;
                ds4_gpu_tensor *iwb = t_b ? HY4S_VIEW(s, s->iw, (uint64_t)t_b * IH * 4, (uint64_t)nb_ * IH * 4) : s->iw;
                ds4_gpu_tensor *irb = t_b ? HY4S_VIEW(s, s->irows, (uint64_t)t_b * span * 4, (uint64_t)nb_ * span * 4) : s->irows;
                HY4_STEP(iqb && iwb && irb, "spec indexer split views");
                HY4_STEP(ds4_gpu_hy4_indexer_scores_rows_tensor(s->iscore_n, iqb, iwb, s->ipool[il], g_lastb, IH, IN, nb_, 1.0f / sqrtf((float)(IN * IH)), pb_, KP),
                         "spec indexer scores (n)");
                HY4_STEP(ds4_gpu_hy4_index_rows(irb,s->iscore_n,g_lastb,nb_,pb_,KP,span),"spec ranked key rows");
            }
            for (uint32_t t=prefix, end=batched ? t_b : n; ok && t<end; ++t) {
                const uint32_t p = p0 + t, g_cur = p / KP;
                ds4_gpu_tensor *rl = HY4S_VIEW(s, s->irows, (uint64_t)t * span * 4, (uint64_t)span * 4);
                HY4_STEP(rl != NULL, "spec list view");
                ds4_gpu_tensor *iqt = HY4S_VIEW(s, s->iq, (uint64_t)t * IH * IN * 4, (uint64_t)IH * IN * 4);
                ds4_gpu_tensor *iwt = HY4S_VIEW(s, s->iw, (uint64_t)t * IH * 4, (uint64_t)IH * 4);
                HY4_STEP(iqt && iwt, "spec indexer row views");
                HY4_STEP(ds4_gpu_indexer_score_one_tensor(s->iscore_n, iqt, iwt, s->ipool[il], g_cur, IH, IN, 1.0f / sqrtf((float)(IN * IH))), "spec indexer scores");
                HY4_STEP(ds4_gpu_hy4_index_rows(rl,s->iscore_n,g_cur,1,p,KP,span),"spec ranked key row");
            }
            rowsT = s->irows;
        }
    }
    if (konly) return ok;
    if (wd) HY4_STEP(hy4_wd_attn(s, l, il, p0, n, kb, NH, s->kqv), "spec attention (decompressed)");
    if (!wd) {
    /* HY4_FA_PREFILL=R (llms 12-08, off unless set): passes of R or more rows take ds4's tiled FlashAttention (F16 keys, a mask from the window, the causal
     * range or the indexer's lists; ds4_gpu_hy4_fa_prefill_tensor) instead of the decode-shaped split kernel -- prefill chunks (a verify has at most 8 rows) */
    static int fapf = -1;
    if (fapf < 0) { const char *v = getenv("HY4_FA_PREFILL"); fapf = v ? atoi(v) : 0; if (fapf > 0) HY4_DETAIL("hy4 fa: prefill FlashAttention from %d rows\n", fapf); }
    static int sphrpf = -1;
    if (sphrpf < 0) { const char *v = getenv("HY4_SPHR_PF"); sphrpf = v && atoi(v) != 0; if (sphrpf) HY4_DETAIL("hy4 sphr: the indexed layers' prefill attention over each row's list\n"); }
    if (sphrpf && fapf > 0 && n >= (uint32_t)fapf && rowsT && (NH % 8u) == 0)
        HY4_STEP(ds4_gpu_hy4_sphr_tensor(s->lat, s->qabs, s->kc16[il] ? s->kc16[il] : s->kcache[il], m->map, m->size, l->attn_sinks->abs_offset, NH, rowsT, counts, span,
                                         NH * KD, NH * KVL, 1.0f / sqrtf((float)HK), n, s->kc16[il] != NULL), "spec attention (sparse)");
    else if (fapf > 0 && n >= (uint32_t)fapf)
        HY4_STEP(ds4_gpu_hy4_fa_prefill16(win ? s->kc16[il] : NULL, s->lat, s->qabs, s->kcache[il], m->map, m->size, l->attn_sinks->abs_offset, NH, KD, KVL, p0 - kb, win ? NSWA : 0,
                                               1.0f / sqrtf((float)HK), rowsT, counts, span, NH * KD, NH * KVL, n), "spec attention (FA)");
    else if (hy4_favec_rows() > 0 && win && !rowsT && n <= (uint32_t)hy4_favec_rows())
        HY4_STEP(ds4_gpu_hy4_fa_prefill16(win ? s->kc16[il] : NULL, s->lat, s->qabs, s->kcache[il], m->map, m->size, l->attn_sinks->abs_offset, NH, KD, KVL, p0 - kb, NSWA,
                                               1.0f / sqrtf((float)HK), NULL, NULL, span, NH * KD, NH * KVL, n), "spec attention (vec FA)");
    else if (hy4_fa2pg_on() && rowsT && NH == 32u && n <= 16u)
        HY4_STEP(ds4_gpu_hy4_fa2pg_tensor(s->lat, s->qabs, s->kcache[il], m->map, m->size, l->attn_sinks->abs_offset, NH, rowsT, counts, span, NH * KD, NH * KVL,
                                          1.0f / sqrtf((float)HK), DS4_N_INDEXER_TOP_K + 64u, n), "spec attention (two-pass, F32)");
    else if (hy4_fa2p_on() && rowsT && NH == 32u && s->kc16[il] && n <= 16u)
        HY4_STEP(ds4_gpu_hy4_fa2p_tensor(s->lat, s->qabs, s->kc16[il], m->map, m->size, l->attn_sinks->abs_offset, NH, rowsT, counts, span, NH * KD, NH * KVL,
                                         1.0f / sqrtf((float)HK), DS4_N_INDEXER_TOP_K + 64u, n), "spec attention (two-pass)");
    else
    HY4_STEP(ds4_gpu_hy4_fd_tensor(s->lat, s->qabs, s->kcache[il], m->map, m->size, l->attn_sinks->abs_offset, NH, KD, KVL, p0 - kb,
                                   win ? NSWA : 0, 1.0f / sqrtf((float)HK), rowsT, counts, 0, span,
                                   NH * KD, NH * KVL, n, max_rows - kb), "spec attention");
    if ((hy4_format(m,l->attn_v_b) & HY4_PACK8))
        HY4_STEP(ds4_gpu_hy4_q8u8_heads_tensor(s->kqv, HV, NH * HV, s->lat, KVL, NH * KVL, m->map, m->size, l->attn_v_b->abs_offset, HV, KVL, NH, n), "spec v_b (u8)");
    else
    HY4_STEP(ds4_gpu_hy4_heads_mv_rows_tensor(s->kqv, HV, NH * HV, s->lat, KVL, NH * KVL, m->map, m->size, l->attn_v_b->abs_offset, l->attn_v_b->type,
                                              HV, KVL, NH, n), "spec v_b");
    }
    /* The attention value is live here. Each projection output owns its
     * multiplier, so the final store can replace the separate gate pass.
     * A learned correction must still run on the logits before the sigmoid. */
    if ((g_hy4_host.q4 & 2u) && !g_once.scratch && (hy4_format(m,l->hy4_attn_gate) & HY4_PACK4)) {
        HY4_STEP(ds4_gpu_hy4_q4u4_tensor(s->kqv, s->nrm, m->map, m->size,
                 l->hy4_attn_gate->abs_offset, E, NH * HV, n, g_hy4_host.q4, 0, NULL), "spec gated value");
        g_hy4_host.gated_rows += n;
    } else {
        HY4_STEP(hy4_project(il, 3, s->gate, m, l->hy4_attn_gate, E, NH * HV, s->nrm, n), "spec gate");
        HY4_STEP(ds4_gpu_hy4_sigmoid_mul_tensor(s->kqv, s->gate, n * NH * HV), "spec gating");
    }
    HY4_STEP(hy4_project(il, 4, s->ao, m, l->attn_output, NH * HV, E, s->kqv, n), "spec attn output");
    /* One immutable bank per pass. A loop never overwrites the trunk adapter. */
    if (ok && !kshare && il==s->lora_first) {
        s->lora_pick=hy4_lora_switch_read();
        g_hy4_lora_passes[s->lora_pick]++;
    }
    hy4_adapter *p=kshare ? &g_loop.adapter : &s->adapter[s->lora_pick];
    if (ok && p->a[il]) {
        ds4_gpu_tensor *lt=kshare ? g_loop.lt : s->lt;
        const uint32_t r=p->rank, in=NH*HV;
        HY4_STEP(ds4_gpu_hy4_f32_splitk_buf_tensor(lt,s->kqv,p->a[il],in,r,n),"spec lora A");
        HY4_STEP(ds4_gpu_hy4_lora_up_tensor(s->ao,lt,p->b[il],r,E,n,p->scale),"spec lora B");
    }
    if (pass!=HY4_FUSE_POST) HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->aout, s->ao, m->map, m->size, l->hy4_post_attn_norm->abs_offset, E, n, DS4_RMS_EPS), "spec post-attn norm");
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
        hy4_layer_values(getenv("NEON_DEC_EXP_THR_L"),NULL,tl[0]);
        hy4_layer_values(getenv("NEON_PF_EXP_THR_L"),NULL,tl[1]);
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
enum { HY4_MAX_SLOTS=HY4_STREAM_MAX*HY4_SLOTS };
_Static_assert(HY4_MAX_SLOTS<UINT16_MAX,"expert slot index");
typedef struct {
    uint16_t heap[HY4_MAX_SLOTS+1], position[HY4_MAX_SLOTS];
    double rank[HY4_MAX_SLOTS];
    uint8_t *data[HY4_STREAM_MAX];
    unsigned size, banks;
    uint64_t tick, moved;
    bool enabled;
} hy4_cohort;
typedef struct {
    double value;
    uint64_t tick;
    unsigned bank;
} hy4_demand;
typedef struct {
    double value;
    unsigned age, slot;
} hy4_victim;
typedef struct {
    uint16_t key[HY4_SLOTS], prev[HY4_SLOTS], next[HY4_SLOTS], first;
    uint8_t reused[HY4_SLOTS];
    uint64_t tick;
    bool ready, mapped;
    uint16_t deck[HY4_SLOTS];
} hy4_pool;
typedef struct {
    unsigned per_mille;
    uint64_t offered, skipped, rows;
    double total, removed;
} hy4_read_budget;
static struct {
    hy4_pool bank[HY4_STREAM_MAX];
    hy4_bank_span span[HY4_STREAM_MAX], layout[HY4_STREAM_MAX];
    uint16_t moving[HY4_STREAM_MAX][HY4_SLOTS];
    unsigned slabs, whole;
    uint64_t reframes, kept_tags, remap_ns, reframe_failed;
    uint64_t closed, installed, install_ns;
    bool hold, fold, fine, lent;
    uint16_t index[HY4_STREAM_MAX*HY4_SLOTS];
    hy4_demand demand[HY4_STREAM_MAX*HY4_SLOTS];
    hy4_victim victims[HY4_SLOTS];
    hy4_cohort shared;
    bool flat;
    uint16_t address[HY4_SLOTS];
    unsigned weighted;
    uint32_t counts[HY4_SLOTS];
    float heat[HY4_MAX_SLOTS], fast[HY4_MAX_SLOTS], slow[HY4_MAX_SLOTS];
    hy4_selection selection;
    bool pages;
    hy4_read_budget budget;
    uint8_t *scratch;
    uint64_t hit, miss, bytes;
    /* Published at a router fence, consumed until the next router fence. */
    uint8_t need[HY4_SLOTS], ready[HY4_SLOTS];
    uint16_t slot[HY4_SLOTS];
    unsigned tile_mode;
    uint8_t mask[HY4_STREAM_MAX][HY4_SLOTS];
    unsigned mask_mode, spill_per_mille;
    /* Optional generic calibration. These entries are squared router-weight
     * cutoffs. One lookup and compare per off-core assignment. */
    float threshold[HY4_STREAM_MAX][HY4_SLOTS];
    uint64_t considered, omitted, empty, rescues;
    uint64_t packed, early, scheduled, splits, advanced, early_down;
    unsigned split;
    bool prime;
    unsigned pipeline, flow;
    unsigned keep_tiles;
    unsigned coalesce;
    unsigned left, live;
    uint16_t place[HY4_SLOTS], id[HY4_SLOTS];
    uint64_t saved, waves;
    unsigned chains;
    hy4_moves compact;
    uint16_t expert[512];
    bool sectors;
    ds4_gpu_tensor *stage;
    uint64_t ordered,moved;
    uint64_t primed,issued,streams,under,flow_layers;
    unsigned period, rotate;
    bool core, energy;
    float mass[HY4_SLOTS];
    bool head_start;
    uint64_t mapped,all_hot,started,finished;
} g_hy4_lru;

/* A compact residual dictionary trained on disjoint generic prompts.
 * With P the omitted route weights, x normalized routed input, A, B
 * normalized training rows and Q fitted coefficients, the correction is
 *     ((P B') .* ((x A') + (x A').^2)/2) Q .
 * Fuse normalization and the sparse product with the score update. The
 * router fence retires qabs, qh and kqv. No extra per-token storage. */
enum { HY4_RANK_N=1952, HY4_RANK_D=1536, HY4_RANK_E=512 };
typedef struct { uint32_t expert; float mass; } hy4_response_edge;
typedef struct { ds4_gpu_tensor *key, *route, *coeff; } hy4_response_layer;
static struct {
    const char *file;
    hy4_response_layer layer[42];
    uint64_t rows, passes;
} g_hy4_response;

static void hy4_response_free(void) {
    if (!g_hy4_response.file) return;
    fprintf(stderr,"hy4 response: %llu batches, %llu rows\n",
            (unsigned long long)g_hy4_response.passes,(unsigned long long)g_hy4_response.rows);
    for (unsigned l=1;l<=41;++l) {
        hy4_response_layer *p=&g_hy4_response.layer[l];
        if (p->key) ds4_gpu_tensor_free(p->key);
        if (p->route) ds4_gpu_tensor_free(p->route);
        if (p->coeff) ds4_gpu_tensor_free(p->coeff);
    }
    memset(&g_hy4_response,0,sizeof g_hy4_response);
}

static bool hy4_response_in(FILE *f,ds4_gpu_tensor **out,unsigned dim) {
    const size_t n=(size_t)dim*HY4_RANK_N*2;
    *out=ds4_gpu_tensor_alloc(n);
    void *v=*out ? ds4_gpu_tensor_contents(*out) : NULL;
    return v && fread(v,1,n,f)==n;
}

static bool hy4_response_run(hy4_spec_ctx *s,unsigned il,unsigned k,unsigned n) {
    const hy4_response_layer *p=&g_hy4_response.layer[il];
    return ds4_gpu_hy4_mm_f16w_tensor(s->qh,s->rin,HY4_RANK_D,p->key,HY4_RANK_D,HY4_RANK_N,n) &&
           ds4_gpu_hy4_response_gate(s->qh,s->rin,s->qabs,p->route,n,k) &&
           ds4_gpu_hy4_mm_f16w_tensor(s->kqv,s->qh,HY4_RANK_N,p->coeff,HY4_RANK_N,HY4_RANK_D,n);
}

static bool hy4_response_load(void) {
    if (!g_hy4_response.file) return true;
    FILE *in=fopen(g_hy4_response.file,"rb");
    if (!in) return false;
    bool ok=true;
    for (unsigned l=1;ok && l<=41;l++) {
        hy4_response_layer *p=&g_hy4_response.layer[l];
        ok=hy4_response_in(in,&p->key,HY4_RANK_D) &&
           hy4_response_in(in,&p->route,HY4_RANK_E) &&
           hy4_response_in(in,&p->coeff,HY4_RANK_D);
    }
    ok=ok && fgetc(in)==EOF && !ferror(in);
    fclose(in);
    return ok;
}
static int hy4_colder(const void *left, const void *right) {
    const hy4_victim *a=left, *b=right;
    if (a->value != b->value) return a->value < b->value ? -1 : 1;
    return (int)a->age - (int)b->age;
}

#include "hy4/row_mask.h"
static struct {
    hy4_seen *cells;
    unsigned rows, nt, lane;
    int limit[42];
    bool carry;
    uint64_t bypass;
} g_causal;

/* VERDICT 12-14 (JOURNAL 00:38): changing just the last unverified token
 * flipped an earlier target in the old pooled budget. Logical expert
 * selection precedes I/O planning. Cache state only prices the reads. */
static bool hy4_budget_routes(unsigned idx, unsigned il, unsigned p0, int32_t *ids,
                              float *weights, unsigned n, unsigned k,hy4_response_edge *edges) {
    if (g_hy4_stream.retain && g_hy4_stream.feed &&
        (!g_hy4_stream.flex || !g_hy4_stream.initialized[il])) return true;
    if (g_hy4_lru.mask_mode) {
        if (!ids || !weights || !k || k>16 || il>=HY4_STREAM_MAX) return false;
        const uint8_t *mask=g_hy4_lru.mask[il];
        if (g_hy4_stream.repair) {
            if (n>HY4_TILE_MAX/k) return false;
            for (unsigned a=0;a<n*k;a+=k) {
                unsigned live=0;
                for (unsigned i=a;i<a+k;i++) live+=weights[i]>0;
                unsigned loss=g_hy4_stream.think_loss ? g_hy4_stream.think_loss : g_hy4_lru.spill_per_mille;
                int count=hy4_keep_mass(ids+a,weights+a,k,mask,loss,
                                        g_hy4_stream.preserve_rms,g_hy4_stream.read+a);
                if (count<0) return false;
                unsigned kept=0;
                for (unsigned i=a;i<a+k;i++) kept+=weights[i]>0;
                g_hy4_stream.cold+=count;
                g_hy4_stream.live+=live;
                g_hy4_stream.pruned+=live-kept;
            }
            return true;
        }
        if (g_hy4_lru.mask_mode==6) {
            const float *threshold=g_hy4_lru.threshold[il];
            if (edges) memset(edges,0,(size_t)n*k*sizeof(*edges));
            for (unsigned t=0;t<n;t++) {
                unsigned retained=0;
                for (unsigned j=t*k;j<(t+1)*k;j++) {
                    int e=ids[j];
                    float w=weights[j];
                    uint32_t bits;
                    memcpy(&bits,&w,sizeof bits);
                    if (e==-1 && !w) continue;
                    if ((unsigned)e>=HY4_SLOTS || (bits&0x7f800000u)==0x7f800000u || w<0) return false;
                    ++g_hy4_lru.considered;
                    if (mask[e] || w*w>=threshold[e]) {
                        retained+=w>0;
                        g_hy4_lru.rescues+=!mask[e] && w>0;
                    } else {
                        if (edges) edges[j]=(hy4_response_edge){(unsigned)e,w};
                        ++g_hy4_lru.omitted;
                        ids[j]=-1;
                        weights[j]=0;
                    }
                }
                g_hy4_lru.empty+=!retained;
            }
            return true;
        }
        for (unsigned t=0; t<n; ++t) {
            int best=-1;
            unsigned selected=0, missing=0, order[16];
            double full=0, lost=0;
            for (unsigned j=t*k;j<(t+1)*k;j++) {
                int e=ids[j];
                uint32_t bits;
                memcpy(&bits,weights+j,sizeof bits);
                if ((bits&0x7f800000u)==0x7f800000u || weights[j]<0) return false;
                if (e==-1 && weights[j]==0) continue;
                if ((unsigned)e>=HY4_SLOTS) return false;
                if (best<0 || weights[j]>weights[best]) best=(int)j;
                if (mask[e] && weights[j]>0) ++selected;
                if (g_hy4_lru.mask_mode>=4) {
                    double energy=(double)weights[j]*weights[j];
                    full+=energy;
                    if (!mask[e] && energy>0) {
                        lost+=energy;
                        unsigned at=missing++;
                        while (at && weights[order[at-1]]<weights[j]) {
                            order[at]=order[at-1];
                            --at;
                        }
                        order[at]=j;
                    }
                }
            }
            if (!selected) ++g_hy4_lru.empty;
            uint32_t rescue=0;
            if (best>=0 && (g_hy4_lru.mask_mode==2 || (g_hy4_lru.mask_mode==3 && !selected)))
                rescue=1u<<((unsigned)best-t*k);
            /* A global winner can be resident already. Order only the missing
             * terms. Descending order minimizes the extra terms per row for
             * a cap on omitted squared router weights, with no model claim. */
            for (unsigned a=0;a<missing;a++) {
                if (g_hy4_lru.mask_mode==4 ? a>0 :
                    (g_hy4_lru.spill_per_mille && lost*1000<=full*g_hy4_lru.spill_per_mille)) break;
                unsigned j=order[a];
                rescue|=1u<<(j-t*k);
                lost-=(double)weights[j]*weights[j];
            }
            for (unsigned j=t*k;j<(t+1)*k;j++) if (ids[j]>=0) {
                ++g_hy4_lru.considered;
                if (mask[ids[j]]) continue;
                if (rescue & (1u<<(j-t*k))) { ++g_hy4_lru.rescues; continue; }
                ++g_hy4_lru.omitted;
                ids[j]=-1;
                weights[j]=0;
            }
        }
        return true;
    }
    hy4_read_budget *q=&g_hy4_lru.budget;
    if (!q->per_mille && !g_causal.rows) return true;
    hy4_seen *hist=NULL;
    unsigned budget=q->per_mille;
    if (g_causal.rows) {
        if (!il || il>41 || p0>g_causal.nt || n>g_causal.nt-p0) return false;
        budget=(unsigned)g_causal.limit[il];
        if (!budget) return true;
        size_t group=(size_t)g_causal.lane*41+il-1;
        hist=g_causal.cells+group*g_causal.rows;
    }
    if (!ids || !weights || idx>=HY4_STREAM_MAX || il>=HY4_STREAM_MAX ||
        !k || k>16 || n>HY4_PREFILL_MAX || g_hy4_lru.shared.enabled) return false;
    const hy4_pool *p=&g_hy4_lru.bank[idx];
    const unsigned base=il*HY4_SLOTS;
    uint64_t offered[HY4_SLOTS/64]={0}, kept[HY4_SLOTS/64]={0};
    for (unsigned t=0;t<n;t++) {
        int32_t *row=ids+t*k;
        for (unsigned j=0;j<k;j++) {
            unsigned e=(unsigned)row[j];
            if (e<HY4_SLOTS && p->key[g_hy4_lru.index[base+e]]!=base+e+1)
                offered[e/64]|=UINT64_C(1)<<(e%64);
        }
        unsigned removed;
        double total,lost;
        unsigned pos=hist ? (p0+t)%g_causal.rows : 0;
        if (!hy4_mask_policy(g_causal.carry,hist,pos,row,weights+t*k,k,budget,&removed,&total,&lost)) return false;
        for (unsigned j=0;j<k;j++) {
            unsigned e=(unsigned)row[j];
            if (e<HY4_SLOTS) kept[e/64]|=UINT64_C(1)<<(e%64);
        }
        q->total+=total;
        q->removed+=lost;
    }
    for (unsigned i=0;i<HY4_SLOTS/64;i++) {
        q->offered+=__builtin_popcountll(offered[i]);
        q->skipped+=__builtin_popcountll(offered[i]&~kept[i]);
    }
    q->rows+=n;
    return true;
}

/* Count row selections, including duplicates. Keep the history on a miss
 * so an evicted expert can earn its place again. Each bank has its own
 * clock. Shrinking the bank count can move a key to a different clock. */
static double hy4_demand_at(unsigned key, unsigned idx, uint64_t now) {
    const hy4_demand *d=&g_hy4_lru.demand[key];
    if (!d->tick || d->bank!=idx || now<d->tick) return 0;
    return d->value * exp2(-(double)(now-d->tick)/16.0);
}

static void hy4_touch(hy4_pool *p, unsigned slot) {
    unsigned a=p->prev[slot], b=p->next[slot];
    if (p->first==slot) { p->first=b; return; }
    p->next[a]=b; p->prev[b]=a;
    a=p->prev[p->first];
    p->next[a]=slot; p->prev[slot]=a;
    p->next[slot]=p->first; p->prev[p->first]=slot;
}

/* A physical slot is in the heap exactly when it can be evicted. Only
 * selected experts leave it. One time coordinate orders all decayed
 * frequencies: log2(score at t) + t/half_life. No sweep to age entries. */
static uint16_t *hy4_slot_key(unsigned slot) {
    return &g_hy4_lru.bank[slot/HY4_SLOTS].key[slot%HY4_SLOTS];
}
static bool hy4_lower(const hy4_cohort *c,unsigned x,unsigned y) {
    unsigned a=*hy4_slot_key(x), b=*hy4_slot_key(y);
    if (!a || !b) return a!=b ? !a : x<y;
    if (c->rank[a-1]!=c->rank[b-1]) return c->rank[a-1]<c->rank[b-1];
    uint64_t ta=g_hy4_lru.demand[a-1].tick, tb=g_hy4_lru.demand[b-1].tick;
    return ta!=tb ? ta<tb : a<b;
}
static void hy4_heap_at(hy4_cohort *c,unsigned i,unsigned slot) {
    c->heap[i]=slot;
    c->position[slot]=i;
}
static void hy4_heap_replace(hy4_cohort *c,unsigned i,unsigned slot) {
    while (i>1 && hy4_lower(c,slot,c->heap[i/2])) {
        hy4_heap_at(c,i,c->heap[i/2]);
        i/=2;
    }
    while (2*i<=c->size) {
        unsigned j=2*i;
        if (j<c->size && hy4_lower(c,c->heap[j+1],c->heap[j])) ++j;
        if (!hy4_lower(c,c->heap[j],slot)) break;
        hy4_heap_at(c,i,c->heap[j]);
        i=j;
    }
    hy4_heap_at(c,i,slot);
}
static void hy4_heap_pin(hy4_cohort *c,unsigned slot) {
    unsigned i=c->position[slot], last=c->heap[c->size--];
    c->position[slot]=0;
    if (i<=c->size) hy4_heap_replace(c,i,last);
}

/* No new buffers or Metal addressing. Each layer still submits one
 * contiguous bank. On a remote hit exchange just the demanded triple
 * with an unpinned local slot. On a miss preserve the displaced local
 * triple in the global victim's space. All previous readers have retired. */
static void hy4_exchange(hy4_cohort *c,unsigned local,unsigned remote,bool hit) {
    const size_t stride=HY4_STREAM_STRIDE, pitch=HY4_SLOTS*stride+vm_kernel_page_size;
    uint16_t *home=hy4_slot_key(local), *away=hy4_slot_key(remote);
    for (unsigned b=0;b<3;++b) {
        uint8_t *x=c->data[local/HY4_SLOTS]+b*pitch+local%HY4_SLOTS*stride;
        uint8_t *y=c->data[remote/HY4_SLOTS]+b*pitch+remote%HY4_SLOTS*stride;
        if (hit && *home) memcpy(g_hy4_lru.scratch,y,stride);
        if (*home) memcpy(y,x,stride);
        if (hit) memcpy(x,*home ? g_hy4_lru.scratch : y,stride);
        c->moved+=stride*((hit && *home)+(*home!=0)+hit);
    }
    if (*home) g_hy4_lru.index[*home-1]=remote;
    if (hit) g_hy4_lru.index[*away-1]=local;
    unsigned old=*home;
    *home=hit ? *away : 0;
    *away=old;
    unsigned pos=c->position[local];
    c->position[local]=0;
    hy4_heap_replace(c,pos,remote);
}

static bool hy4_shared_plan(unsigned idx,unsigned base,uint8_t *dst,
                            uint8_t *need,uint16_t *slot,const uint32_t *mult) {
    hy4_cohort *c=&g_hy4_lru.shared;
    if (!c->data[idx]) {
        c->data[idx]=dst;
        ++c->banks;
        for (unsigned e=0;e<HY4_SLOTS;++e)
            hy4_heap_replace(c,++c->size,idx*HY4_SLOTS+e);
    }
    if (c->data[idx]!=dst || c->size!=c->banks*HY4_SLOTS) return false;
    const double half=16.0*g_hy4_stream.capacity;
    ++c->tick;
    for (unsigned e=0;e<HY4_SLOTS;++e) if (mult[e]) {
        unsigned key=base+e, at=g_hy4_lru.index[key];
        if (*hy4_slot_key(at)==key+1) {
            if (!c->position[at]) return false;
            hy4_heap_pin(c,at);
            need[e]=1; slot[e]=at;
            ++g_hy4_lru.hit;
        } else {
            need[e]=2;
            ++g_hy4_lru.miss;
        }
        hy4_demand *d=&g_hy4_lru.demand[key];
        d->value=d->value*exp2(-(double)(c->tick-d->tick)/half)+mult[e];
        d->tick=c->tick;
        c->rank[key]=log2(d->value)+c->tick/half;
    }
    for (unsigned e=0;e<HY4_SLOTS;++e) if (need[e]==2) {
        if (!c->size) return false;
        slot[e]=c->heap[1];
        hy4_heap_pin(c,slot[e]);
        *hy4_slot_key(slot[e])=0;
    }
    /* With a shared address space, the heap slot IS the Metal slot. */
    if (g_hy4_lru.flat) return true;
    unsigned at=idx*HY4_SLOTS, end=at+HY4_SLOTS;
    for (unsigned e=0;e<HY4_SLOTS;++e) if (need[e]) {
        if (slot[e]/HY4_SLOTS!=idx) {
            while (at<end && !c->position[at]) ++at;
            if (at==end) return false;
            hy4_exchange(c,at,slot[e],need[e]==1);
            slot[e]=at++;
        }
        slot[e]%=HY4_SLOTS;
    }
    return true;
}

static bool hy4_has_pool(void) {
    return g_hy4_stream.layers && (g_hy4_lru.scratch || g_hy4_lru.pages);
}

/* The spill interval first runs right, then wraps to the left edge
 * of the same 512-slot view. Intersect only the overwritten interval
 * with each neighbouring owner. Revoke tags before any read starts. */
static void hy4_borrow(unsigned idx,unsigned count) {
    const hy4_bank_span a=g_hy4_lru.span[idx];
    unsigned right=a.start+a.keep;
    unsigned left=a.start-hy4_bias(a);
    /* The views partition a slab. Only the first interval can wrap. */
    for (unsigned j=idx+1;count && right<a.extent;j++) {
        unsigned n=g_hy4_lru.span[j].keep;
        if (n>count) n=count;
        g_hy4_lru.bank[j].mapped=false;
        memset(g_hy4_lru.bank[j].key,0,n*sizeof(uint16_t));
        right+=n;
        count-=n;
    }
    for (unsigned j=idx;count;) {
        hy4_bank_span b=g_hy4_lru.span[--j];
        if (b.start>=left+count) continue;
        unsigned off=b.start>left ? b.start-left : 0;
        g_hy4_lru.bank[j].mapped=false;
        memset(g_hy4_lru.bank[j].key+(left+off-b.start),0,(count-off)*sizeof(uint16_t));
        count=off;
    }
}

/* All tiles at this layer see the same 512 immutable expert triples.
 * Until the layer changes, borrowed slots are just as live as permanent
 * ones. Store each requested ID once, then keep the hottest permanent
 * subset. Only winners outside the permanent interval need moving. */
static void hy4_tile_retain(unsigned idx, unsigned width, const float *heat,
                            uint8_t *need, uint16_t *slot, unsigned held) {
    uint16_t *place=g_hy4_lru.place, *key=g_hy4_lru.id;
    unsigned old=g_hy4_lru.live, n=old, saved=0, hole=0;
    const bool siblings=old || g_hy4_lru.left>1;
    hy4_pool *p=&g_hy4_lru.bank[idx];
    if (!old) {
        memset(p->key,0,width*sizeof *p->key);
        if (siblings) {
            if (!held) memset(place,0xff,sizeof g_hy4_lru.place);
            ++g_hy4_lru.waves;
        }
    }
    for (unsigned e=0;e<HY4_SLOTS;e++) if (need[e]) {
        if (old && place[e]!=UINT16_MAX) { ++saved; need[e]=1; }
        else if (need[e]==2) {
            while (held && hole<width && key[hole]) ++hole;
            place[e]=held ? hole++ : n++;
            key[place[e]]=e+1;
        }
        slot[e]=place[e];
    }
    if (held) n=hole; /* resident count + misses exceeds width */
    if (n>old) hy4_borrow(idx,n-width);
    if (siblings) g_hy4_lru.live=n;
    g_hy4_lru.hit+=saved;
    g_hy4_lru.miss+=n-old-held;
    g_hy4_lru.saved+=saved;
    if (g_hy4_lru.left>1) return;

    /* A later layer in this slab can wrap only into its final 512
     * slots. Preserve file rank in that exposed suffix. The rest may
     * stay in place. The last layer has no successor in this slab. */
    hy4_bank_span a=g_hy4_lru.span[idx];
    unsigned tail=a.extent-a.start, free_prefix=width;
    if (!siblings) {
        if (g_hy4_lru.coalesce!=2) free_prefix=0;
        else if (tail>width && tail<width+HY4_SLOTS)
            free_prefix=tail>HY4_SLOTS ? tail-HY4_SLOTS : 0;
    }
    uint16_t next[HY4_SLOTS];
    for (unsigned j=0;j<n;j++) next[j]=j+1;
    hy4_selection *s=&g_hy4_lru.selection;
    hy4_choose_slots(s,heat,key,next,0,n,n-width,NULL);
    hy4_moves *m=&g_hy4_lru.compact;
    m->bias=hy4_bias(a);
    m->keep=width;
    unsigned rank=0, roots=0, used=0;
    for (unsigned j=0;j<n;j++) {
        if (s->bits[j/64]>>(j%64)&1) {
            if (j<width) m->root[roots++]=j;
            continue;
        }
        /* rank <= j. Every survivor that overflows the free prefix
         * has an earlier hole. Keep ties in logical order even when
         * that order no longer coincides with physical addresses. */
        unsigned dest=rank>=free_prefix ? rank : j<free_prefix ? j : m->root[used++];
        m->src[dest]=j;
        g_hy4_lru.expert[dest]=key[j]-1;
        if (!siblings) hy4_touch(p,dest);
        g_hy4_lru.moved+=j!=dest;
        ++rank;
    }
    g_hy4_lru.chains=roots;
    ++g_hy4_lru.ordered;
}

static bool hy4_pool_plan(unsigned idx, unsigned il, uint8_t *dst, int fd,
                          int32_t *ids, size_t count, const float *weight, bool *refill) {
    hy4_pool *p=&g_hy4_lru.bank[idx];
    if (!ids || !dst || fd<0 || il>=HY4_STREAM_MAX) return false;
    g_hy4_lru.chains=0;
    /* Trace original order before remapping. Replay needs within-batch
     * recency and the actual bank assignment, not just a union mask. */
    if (g_hy4_stream.trace_routes) {
        static char line[4096];
        size_t n=snprintf(line,sizeof line,"route %u %u %zu",idx,il,count);
        for (size_t i=0;i<count;i++) {
            if (n+13>sizeof line) { fwrite(line,1,n,stderr); n=0; }
            n+=(size_t)snprintf(line+n,sizeof line-n," %d",ids[i]);
        }
        line[n++]='\n';
        fwrite(line,1,n,stderr);
    }
    if (g_hy4_lru.pages) {
        /* With one LRU bank, 32 intervening full top-16 layers evict
         * every entry. Keep the original IDs as addresses. No live
         * record can straddle a page being filled for a later layer. */
        uint8_t *need=g_hy4_lru.need;
        memset(need,0,sizeof g_hy4_lru.need);
        for (size_t i=0;i<count;++i) {
            if (ids[i]==-1) continue;
            unsigned e=ids[i];
            if (e>=HY4_SLOTS) return false;
            if (!need[e]) ++g_hy4_lru.miss;
            need[e]=2;
        }
        return true;
    }
    const unsigned width=g_hy4_lru.slabs ? g_hy4_lru.span[idx].keep : HY4_SLOTS;
    if (!p->ready) {
        for (unsigned i=0; i<width; ++i) {
            p->prev[i]=(i+width-1)%width;
            p->next[i]=(i+1)%width;
        }
        p->ready=true;
    }
    unsigned base=il*HY4_SLOTS;
    uint8_t *need=g_hy4_lru.need;
    uint16_t *slot=g_hy4_lru.slot;
    memset(need,0,sizeof g_hy4_lru.need);
    /* VERDICT 12-13 (JOURNAL 06:54) 46,235 vs 48,563 misses on one
     * identical trace. A saved miss alone establishes no wall-time gain. */
    const char *policy=g_hy4_lru.weighted ? NULL : getenv("DS4_M1_PROTECT_REUSE");
    const bool protect=policy && !strcmp(policy,"1");
    const unsigned weighted=g_hy4_lru.weighted;
    if (g_hy4_lru.slabs) memset(slot,0xff,sizeof g_hy4_lru.slot);
    uint32_t *count_by_id=g_hy4_lru.counts;
    float total=0;
    if (weight) memset(g_hy4_lru.mass,0,sizeof g_hy4_lru.mass);
    else if (weighted || g_hy4_lru.shared.enabled) memset(count_by_id,0,sizeof g_hy4_lru.counts);
    unsigned nhit=0, nmiss=0;
    if (g_hy4_lru.shared.enabled) {
        for (size_t i=0;i<count;++i) if (ids[i]!=-1) {
            if ((unsigned)ids[i]>=HY4_SLOTS) return false;
            ++count_by_id[ids[i]];
        }
        if (!hy4_shared_plan(idx,base,dst,need,slot,count_by_id)) return false;
    } else {
    /* Pin hits before replacing victims. Each ID occurs at most once
     * in this plan even when many tokens select it. */
    for (size_t i=0; i<count; ++i) {
        if (ids[i]==-1) continue;
        unsigned e=ids[i];
        if (e>=HY4_SLOTS) return false;
        if (weight) {
            float m=weight[i]*weight[i];
            g_hy4_lru.mass[e]+=m;
            total+=m;
        } else if (weighted) ++count_by_id[e];
        if (need[e]) continue;
        unsigned at=g_hy4_lru.index[base+e];
        if (p->key[at]==base+e+1) {
            slot[e]=at;
            need[e]=1;
            hy4_touch(p,at);
            ++g_hy4_lru.hit;
            ++nhit;
            p->reused[at]=1;
        } else { need[e]=2; ++nmiss; }
    }
    /* The last nhit slots are pinned. Walk the remaining prefix once
     * before moving any victims. If cold slots run out, the ring head
     * is now the oldest unpinned hot slot. Never retain a partial triple. */
    uint16_t cold[HY4_SLOTS];
    unsigned ncold=0, taken=0;
    if (nmiss) p->mapped=false;
    if (weighted>=2) {
        float *heat=g_hy4_lru.heat+base;
        if (weight) {
            /* For orthogonal, equal-norm expert contributions the exact
             * energy retained by this set is the sum of squared weights.
             * Accumulate before IDs become transient physical addresses. */
            float norm=total>0 ? 1.f/total : 0;
            for (unsigned e=0;e<HY4_SLOTS;e++)
                heat[e]=.5f*heat[e]+norm*g_hy4_lru.mass[e];
        } else if (weighted==4) {
            /* VERDICT 12-15 recency. Fast repeats and persistent demand.
             * Every incoming slot counts once, even on a cache hit. */
            float norm=count ? 1.f/count : 0;
            for (unsigned j=0;j<HY4_SLOTS;j++) {
                float q=count_by_id[j]*norm;
                float f=.5f*g_hy4_lru.fast[base+j]+.5f*q;
                float l=(31.f/32)*g_hy4_lru.slow[base+j]+(1.f/32)*q;
                g_hy4_lru.fast[base+j]=f;
                g_hy4_lru.slow[base+j]=l;
                heat[j]=f+3.f*l;
            }
        } else hy4_observe(heat,count_by_id,weighted==3 ? 63.f/64.f : .5f);
        /* Within a group of prompt tiles there are only 512 possible
         * IDs. Keep a warm triple at its current address, append only
         * new IDs, and retire the entire union at the last consumer. */
        unsigned held=0;
        if (!g_hy4_lru.live && g_hy4_lru.left>1 && g_hy4_lru.keep_tiles>=2 &&
            g_hy4_lru.slabs && width<HY4_SLOTS && nmiss) {
            memset(g_hy4_lru.place,0xff,sizeof g_hy4_lru.place);
            for (unsigned j=0;j<width;j++) {
                unsigned e=p->key[j]-base-1;
                g_hy4_lru.id[j]=e<HY4_SLOTS ? e+1 : 0;
                if (e<HY4_SLOTS) { g_hy4_lru.place[e]=j; ++held; }
            }
        }
        if (g_hy4_lru.live || (held && held+nmiss>width) ||
            (!nhit && nmiss>width && g_hy4_lru.slabs && g_hy4_lru.coalesce &&
             (g_hy4_lru.left>1 || (g_hy4_stream.feed && !g_hy4_stream.resident_core)))) {
            hy4_tile_retain(idx,width,heat,need,slot,held);
            goto planned;
        }
        /* The router is retired and every requested triple is pinned.
         * Recency and demand above still change on a fully resident visit.
         * No victim, split, I/O run or tag publication can follow it. */
        if (!nmiss && refill) {
            unsigned bias=hy4_bias(g_hy4_lru.span[idx]);
            for (size_t i=0;i<count;i++) if (ids[i]>=0)
                ids[i]=(slot[ids[i]]+bias)%HY4_SLOTS;
            if (g_hy4_stream.trace_routes) fprintf(stderr,"cold %u 0\n",il);
            ++g_hy4_lru.all_hot;
            *refill=false;
            return true;
        }
        if (nhit+nmiss>width) {
            unsigned excess=nhit+nmiss-width;
            hy4_spill(&g_hy4_lru.selection,g_hy4_lru.heat+base,need,slot,width,excess);
            nmiss-=excess;
            g_hy4_lru.miss+=excess;
            hy4_borrow(idx,excess);
        }
        hy4_choose_slots(&g_hy4_lru.selection,g_hy4_lru.heat,p->key,p->next,
                         p->first,width-nhit,nmiss,cold);
        ncold=nmiss;
    } else if (weighted) {
        ++p->tick;
        for (unsigned e=0; e<HY4_SLOTS; ++e) if (need[e]) {
            double value=hy4_demand_at(base+e,idx,p->tick)+count_by_id[e];
            g_hy4_lru.demand[base+e]=(hy4_demand){value,p->tick,idx};
        }
        if (nmiss) {
            unsigned at=p->first;
            for (unsigned j=0; j<HY4_SLOTS-nhit; ++j) {
                unsigned key=p->key[at];
                double value=key ? hy4_demand_at(key-1,idx,p->tick) : -1;
                g_hy4_lru.victims[j]=(hy4_victim){value,j,at};
                at=p->next[at];
            }
            qsort(g_hy4_lru.victims,HY4_SLOTS-nhit,sizeof(hy4_victim),hy4_colder);
            for (; ncold<nmiss; ++ncold) cold[ncold]=g_hy4_lru.victims[ncold].slot;
        }
    } else if (protect && nmiss) {
        unsigned at=p->first;
        for (unsigned j=0; j<HY4_SLOTS-nhit && ncold<nmiss; ++j) {
            if (!p->reused[at]) cold[ncold++]=at;
            at=p->next[at];
        }
    }
    for (unsigned e=0; e<HY4_SLOTS; ++e) if (need[e]==2) {
        if (g_hy4_lru.slabs && slot[e]!=UINT16_MAX) continue; /* borrowed */
        slot[e]=taken<ncold ? cold[taken++] : p->first;
        p->reused[slot[e]]=0;
        p->key[slot[e]]=0;
        hy4_touch(p,slot[e]);
        ++g_hy4_lru.miss;
    }
planned:
    if (g_hy4_stream.trace_routes) {
        char line[16+4*HY4_SLOTS];
        unsigned loads=0;
        for (unsigned e=0;e<HY4_SLOTS;e++) loads+=need[e]==2;
        size_t z=snprintf(line,sizeof line,"cold %u %u",il,loads);
        for (unsigned e=0;e<HY4_SLOTS;e++) if (need[e]==2)
            z+=(size_t)snprintf(line+z,sizeof line-z," %u",e);
        line[z++]='\n';
        fwrite(line,1,z,stderr);
    }
    }
    if (!g_hy4_lru.flat) {
        unsigned bias=g_hy4_lru.slabs ? hy4_bias(g_hy4_lru.span[idx]) : 0;
        if (bias) for (unsigned e=0;e<HY4_SLOTS;e++) if (need[e])
            slot[e]=(slot[e]+bias)%HY4_SLOTS;
        if (g_hy4_lru.tile_mode)
            for (unsigned e=0;e<HY4_SLOTS;++e) if (need[e])
                g_hy4_lru.ready[slot[e]]=(need[e]==1);
        for (size_t i=0; i<count; ++i) if (ids[i]>=0) ids[i]=slot[ids[i]];
    }
    return true;
}

/* Pinned resident slots are immutable until this layer's reduction ends.
 * Only missing slots may receive CPU writes while Metal runs. */
static unsigned hy4_deck_copy(uint8_t *dst,size_t pitch,const uint16_t *slot,
                              const uint8_t *stage,size_t step,const uint16_t *at,
                              const uint8_t *used,uint8_t *rest,size_t stride) {
    unsigned copied=0;
    for (unsigned e=0;e<512;++e) {
        if (slot[e]==UINT16_MAX) continue;
        if (!used[e]) { rest[e]=2; continue; }
        for (unsigned b=0;b<3;b++)
            memcpy(dst+b*pitch+slot[e]*stride,stage+b*step+at[e]*stride,stride);
        ++copied;
    }
    return copied;
}

/* The refill is complete, so every requested slot belongs to this layer.
 * Fill unrequested members separately. Neither order nor membership of
 * the decode bank depends on the request, or on preceding conversations. */
static bool hy4_retain_layer(int fd,unsigned il,const uint8_t *stage,size_t step,
                             const uint64_t src[3]) {
    g_hy4_stream.initialized[il]=1;
    if (g_hy4_stream.flex) {
        const uint64_t stride=3ull*HY4_STREAM_STRIDE;
        unsigned room=(unsigned)((g_hy4_stream.cap_bytes-g_hy4_stream.live_bytes)/stride);
        unsigned count;
        if (g_hy4_stream.promote) {
            count=g_hy4_stream.width[il];
            if (count>room) count=room;
            memset(g_hy4_lru.mask[il],0,512);
            memset(g_hy4_stream.slot_of[il],0xff,512*sizeof(uint16_t));
        } else count=hy4_intersect(g_hy4_lru.mask[il],g_hy4_lru.need,
                                   g_hy4_stream.slot_of[il],room);
        g_hy4_stream.width[il]=count;
        if (!count) {++g_hy4_stream.prepared;return true;}
        g_hy4_stream.live_bytes+=count*stride;
    }
    const size_t pitch=(size_t)g_hy4_stream.width[il]*HY4_STREAM_STRIDE;
    ds4_gpu_tensor *hold=g_hy4_stream.banks[il];
    if (!hold) hold=g_hy4_stream.banks[il]=ds4_gpu_tensor_alloc_weights(3*pitch);
    if (!hold) return false;
    uint8_t *dst=ds4_gpu_tensor_contents(hold), rest[512]={0};
    if (!dst) return false;
    if (g_hy4_stream.promote) { ++g_hy4_stream.prepared; return true; }
    const uint16_t *slot=g_hy4_stream.slot_of[il];
    if (stage) {
        g_hy4_stream.copied+=hy4_deck_copy(dst,pitch,slot,stage,step,g_hy4_lru.slot,
                                        g_hy4_lru.need,rest,HY4_STREAM_STRIDE);
    } else {
        for (unsigned i=0;i<512;++i) rest[i]=slot[i]==UINT16_MAX ? 0 : 2;
    }
    if (!g_hy4_stream.flex && !hy4_io_fill(fd,dst,pitch,src,HY4_STREAM_STRIDE,vm_kernel_page_size,
                    rest,slot,g_hy4_lru.scratch,&g_hy4_stream.extra)) return false;
    ++g_hy4_stream.prepared;
    return true;
}

/* VERDICT 12-15 (JOURNAL 16:44, latep). Keep the early route handoff.
 * Waiting until submission displaced early reads on 817 cold visits.
 * A streamed router always publishes before it can overwrite the
 * previous plan. Remap selectors now, publish cache tags only on I/O
 * completion, and let Metal encode the dependent work in between. */
static struct {
    bool enabled;
    unsigned idx,il;
    uint64_t count,requests,encoded_ns,blocked_ns,start;
} g_hy4_deferred;

static void hy4_tag_fill(unsigned idx,unsigned il) {
    const unsigned base=il*HY4_SLOTS;
    const uint8_t *need=g_hy4_lru.need;
    const uint16_t *slot=g_hy4_lru.slot;
    hy4_cohort *c=&g_hy4_lru.shared;
    for (unsigned e=0;e<HY4_SLOTS;++e) if (need[e]) {
        unsigned local=slot[e];
        if (g_hy4_lru.slabs) local=(local+HY4_SLOTS-hy4_bias(g_hy4_lru.span[idx]))%HY4_SLOTS;
        unsigned physical=local+(g_hy4_lru.flat ? 0 : idx*HY4_SLOTS);
        if (need[e]==2) {
            if (g_hy4_lru.slabs && local>=g_hy4_lru.span[idx].keep) continue;
            g_hy4_lru.index[base+e]=c->enabled ? physical : local;
            *hy4_slot_key(physical)=base+e+1;
        }
        if (c->enabled) hy4_heap_replace(c,++c->size,physical);
        if (g_hy4_lru.flat) g_hy4_lru.address[e]=physical;
    }
}

static int hy4_finish_batch_reads(void) {
    uint64_t now=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    g_hy4_deferred.encoded_ns+=now-g_hy4_deferred.start;
    bool ok=hy4_drain(&g_hy4_io,true);
    if (ok) hy4_tag_fill(g_hy4_deferred.idx,g_hy4_deferred.il);
    g_hy4_deferred.il=0;
    g_hy4_deferred.blocked_ns+=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-now;
    return ok;
}

static bool hy4_pool_fill(unsigned idx, unsigned il, uint8_t *dst, int fd, const uint64_t src[3],
                            hy4_refill_cursor *cursor,bool prime) {
    const size_t page=vm_kernel_page_size, stride=HY4_STREAM_STRIDE;
    const uint8_t *need=g_hy4_lru.need;
    const uint16_t *slot=g_hy4_lru.slot;
    size_t pitch=stride*HY4_SLOTS*(g_hy4_lru.flat ? g_hy4_stream.capacity : 1)+page;
    if (g_hy4_lru.slabs) {
        const hy4_bank_span a=g_hy4_lru.span[idx];
        pitch=a.extent*stride+page;
        dst+=(a.start-hy4_bias(a))*stride;
    }
    uint64_t before=g_hy4_io.attempts;
    bool filled=cursor->wave ?
        hy4_flow_until(cursor->wave-1,fd,dst,pitch,src,stride,slot,&g_hy4_lru.bytes) :
        hy4_io_advance(fd,dst,pitch,src,stride,page,need,
            g_hy4_lru.pages ? NULL : slot,g_hy4_lru.scratch,&g_hy4_lru.bytes,cursor,prime);
    g_hy4_stream.calls+=g_hy4_io.attempts-before;
    if (prime) {
        g_hy4_lru.primed+=g_hy4_io.used!=0;
        g_hy4_lru.issued+=__builtin_popcount(g_hy4_io.used);
        return filled;
    }
    if (!filled || cursor->split || (cursor->wave && cursor->wave<4) ||
        g_hy4_lru.pages || g_hy4_lru.chains) return filled;
    if (g_hy4_lru.live) return true; /* publish only after the last sibling */
    if (g_hy4_stream.retain && !g_hy4_stream.initialized[il] &&
        !hy4_retain_layer(fd,il,dst,pitch,src)) return false;
    if (g_hy4_stream.promote && g_hy4_stream.width[il]) g_hy4_stream.pending=il;
    if (cursor->defer && g_hy4_io.used) {
        if (!ds4_gpu_on_submit(hy4_finish_batch_reads)) return hy4_drain(&g_hy4_io,false);
        g_hy4_deferred.idx=idx;
        g_hy4_deferred.il=il;
        ++g_hy4_deferred.count;
        g_hy4_deferred.requests+=__builtin_popcount(g_hy4_io.used);
        g_hy4_deferred.start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    } else hy4_tag_fill(idx,il);
    return true;
}

static uint64_t hy4_bank_bytes(void) {
    return 3ull * (HY4_STREAM_NE * HY4_STREAM_STRIDE + vm_kernel_page_size);
}

static void hy4_drop_bank(unsigned i) {
    hy4_cohort *c=&g_hy4_lru.shared;
    if (c->enabled && c->banks) {
        uint64_t moved=c->moved;
        memset(c,0,sizeof *c);
        c->enabled=true; c->moved=moved;
        memset(g_hy4_lru.bank,0,sizeof g_hy4_lru.bank);
        memset(g_hy4_lru.demand,0,sizeof g_hy4_lru.demand);
    }
    if (g_hy4_stream.banks[i]) ds4_gpu_tensor_free(g_hy4_stream.banks[i]);
    g_hy4_stream.banks[i] = NULL;
    /* A packed slab owns several rows. Its slab number is not a row index. */
    if (!g_hy4_lru.slabs) memset(&g_hy4_lru.bank[i],0,sizeof g_hy4_lru.bank[i]);
    free(g_hy4_stream.owner[i]);
    g_hy4_stream.owner[i] = NULL;
}

/* Only the last retired layer can own the single staging area. Nothing
 * reassigns or writes a weight while it participates in a Metal command. */
static inline bool hy4_commit_visits(void) {
    unsigned il=g_hy4_stream.pending;
    if (!il) return true;
    g_hy4_stream.pending=0;
    uint64_t t=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uint16_t keys[512],*slot=g_hy4_stream.slot_of[il];
    unsigned width=g_hy4_stream.width[il];
    unsigned n=hy4_admit(width,g_hy4_lru.mask[il],slot,g_hy4_stream.visit,
                          g_hy4_stream.age[il],g_hy4_stream.prior[il],keys);
    const size_t stride=HY4_STREAM_STRIDE,pitch=width*stride,step=512*stride+vm_kernel_page_size;
    uint8_t *to=ds4_gpu_tensor_contents(g_hy4_stream.banks[il]);
    const uint8_t *from=ds4_gpu_tensor_contents(g_hy4_stream.banks[0]);
    if (!to || !from) return false;
    for (unsigned i=0;i<n;i++) {
        unsigned e=keys[i];
        if (!g_hy4_lru.need[e] || slot[e]>=width) return false;
        for (unsigned b=0;b<3;b++) memcpy(to+b*pitch+slot[e]*stride,
                                          from+b*step+g_hy4_lru.slot[e]*stride,stride);
    }
    g_hy4_stream.writes+=n;
    g_hy4_stream.commits++;
    g_hy4_stream.copy_ns+=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-t;
    return true;
}

/* Called only after end_commands. Every old consumer has retired.
 * Budget the dense mapped weights in addition to the normal VM reserve.
 * Eviction is one way. The next row still runs every selected expert. */
static void hy4_trim_deck(unsigned il) {
    if (!g_hy4_stream.flex || (!g_hy4_stream.feed && il!=1)) return;
    hy4_vm_reading r;
    if (!hy4_vm_sample(&r)) return;
    uint64_t payload=g_hy4_stream.live_bytes;
    uint64_t release=0;
    const uint64_t dense=8*HY4_GIB;
    if (!hy4_physical_fits(r,dense)) {
        uint64_t need=r.wired+r.anonymous+r.compressed+4*HY4_GIB+dense;
        release=need>r.physical ? need-r.physical : payload;
    }
    if (!release) return;
    if (release>=payload) release=payload;
    g_hy4_stream.cap_bytes=payload-release;
    for (unsigned i=1;i<=41 && g_hy4_stream.live_bytes>g_hy4_stream.cap_bytes;i++) {
        if (!g_hy4_stream.banks[i]) continue;
        uint64_t bytes=3ull*HY4_STREAM_STRIDE*g_hy4_stream.width[i];
        hy4_drop_bank(i);
        memset(g_hy4_lru.mask[i],0,512);
        g_hy4_stream.width[i]=0;
        g_hy4_stream.live_bytes-=bytes;
        g_hy4_stream.evicted_bytes+=bytes;
    }
}

/* New geometry invalidates both the replacement ring and the GPU map.
 * Publish tags only after their three corresponding planes are ready. */
static void hy4_install_row(unsigned row, hy4_bank_span b) {
    hy4_pool *p=&g_hy4_lru.bank[row];
    const uint16_t *key=g_hy4_lru.moving[row];
    /* A full resident row that survived intact needs no refill pass.
     * The slot order can rotate, so rebuild the inverse from its tags. */
    bool full=p->mapped && b.keep==HY4_SLOTS && g_hy4_lru.span[row].keep==HY4_SLOTS;
    memset(p,0,sizeof *p);
    for (unsigned j=0;j<b.keep;j++) if (key[j]) {
        p->key[j]=key[j];
        g_hy4_lru.index[key[j]-1]=j;
        if (full) p->deck[(key[j]-1)%HY4_SLOTS]=j;
    } else full=false;
    p->mapped=full;
    g_hy4_lru.span[row]=b;
}

/* A left shift touches only earlier rows, so one ordered blit submission
 * can move all planes of all rows. No second copy of the weight set. */
static bool hy4_move_row(unsigned row, hy4_bank_span a, hy4_bank_span b,
                         ds4_gpu_tensor *from, ds4_gpu_tensor *to) {
    hy4_pool *p=&g_hy4_lru.bank[row];
    hy4_slide t=hy4_slide_plan(a,b,from!=to);
    uint16_t *next=g_hy4_lru.moving[row];
    memset(next,0,b.keep*sizeof *next);
    if (t.keep) memcpy(next+t.shift,p->key,t.keep*sizeof *next);
    if (!t.move) return true;
    const uint64_t stride=HY4_STREAM_STRIDE;
    for (unsigned k=0;k<3;k++)
        if (!ds4_gpu_tensor_copy(to,b.start*stride+k*(b.extent*stride+vm_kernel_page_size),
                    from,(a.start+t.keep)*stride+k*(a.extent*stride+vm_kernel_page_size),
                    t.move*stride)) return false;
    memcpy(next,p->key+t.keep,t.move*sizeof *next);
    return true;
}

static void hy4_one_bank(void) {
    if (g_hy4_lru.hold) {
        ds4_gpu_weight_update(g_hy4_stream.banks,
                              g_hy4_lru.slabs ? g_hy4_lru.slabs : g_hy4_stream.capacity,false);
        g_hy4_lru.hold=false;
    }
    if (g_hy4_lru.slabs || g_hy4_lru.flat) {
        for (unsigned i=0;i<(g_hy4_lru.slabs ? g_hy4_lru.slabs : 1);i++) hy4_drop_bank(i);
        /* The new single buffer contains none of the old slab's tags. */
        memset(g_hy4_lru.bank,0,sizeof g_hy4_lru.bank);
        g_hy4_lru.slabs=0;
        g_hy4_stream.capacity=1;
        g_hy4_stream.banks[0]=ds4_gpu_tensor_alloc(hy4_bank_bytes());
    } else while (g_hy4_stream.capacity > 1) hy4_drop_bank(--g_hy4_stream.capacity);
    g_hy4_lru.flat=false;
    g_hy4_stream.target_slots=0;
}

/* A group of eight 608256-byte projections spans exactly 297 Apple
 * pages. Round cumulative endpoints, so each slab keeps its last byte.
 * On expansion cumulative gains are nondecreasing. Rounding cannot
 * take a group from any previously aligned row. */
static void hy4_page_rows(hy4_bank_span *v,unsigned n) {
    if (g_hy4_lru.whole<5) return;
    for (unsigned i=0;i<n;i++) {
        unsigned end=v[i].start+v[i].keep;
        v[i].start&=~7u;
        v[i].keep=(end&~7u)-v[i].start;
    }
}

/* Cut at the first complete borrowing window. This leaves the
 * longest possible suffix for each subsequent window. Fold a final
 * short suffix into its predecessor. Keep every layer quota and
 * touch fewer pages on the next change of pitch. */
static void hy4_windows(void) {
    hy4_bank_span *v=g_hy4_lru.span;
    const unsigned n=g_hy4_stream.layers;
    unsigned slabs=0, left=0;
    for (unsigned i=0;i<n;i++) left+=v[i].keep;
    for (unsigned i=0;i<n;) {
        unsigned j=i, extent=0;
        do {
            left-=v[j].keep;
            extent+=v[j++].keep;
        } while (j<n && (extent<HY4_SLOTS || left<HY4_SLOTS));
        for (unsigned start=0;i<j;i++) {
            v[i].start=start;
            v[i].extent=extent;
            v[i].slab=slabs;
            start+=v[i].keep;
        }
        ++slabs;
    }
    g_hy4_lru.slabs=slabs;
}

/* Sharing one range of a large anonymous object can keep its discarded
 * siblings alive. Reserve a contiguous Metal address range but give
 * each independently returnable eight-slot range its own VM object. */
static bool hy4_back_groups(uint8_t *a,size_t bytes) {
    const size_t group=8ull*HY4_STREAM_STRIDE;
    for (size_t off=0;off+group<=bytes;off+=group)
        if (mmap(a+off,group,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON|MAP_FIXED,-1,0)==MAP_FAILED)
            return false;
    return true;
}

static uint8_t *hy4_new_pages(uint64_t bytes,bool fresh) {
    uint8_t *a=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    if (a==MAP_FAILED) return NULL;
    if (fresh) for (unsigned k=0;k<3;k++)
        if (!hy4_back_groups(a+k*(bytes/3),bytes/3)) { munmap(a,bytes); return NULL; }
    return a;
}

static ds4_gpu_tensor *hy4_alloc_slab(uint64_t bytes,void *pages) {
    if (g_hy4_lru.whole<5) return ds4_gpu_tensor_alloc_weights(bytes);
    if (!pages) pages=hy4_new_pages(bytes,true);
    return pages ? ds4_gpu_tensor_take_weights(pages,bytes) : NULL;
}

/* Reserve virtual addresses only. Give each surviving row a view of
 * its own prefix on the new pitch. Aliases last until the retired
 * Metal buffers are released, before the new buffer is registered. */
static void *hy4_reframe(unsigned lo,unsigned hi,unsigned dest,unsigned extent,unsigned one) {
    const uint64_t stride=HY4_STREAM_STRIDE, pitch=extent*stride+vm_kernel_page_size;
    /* Each remap installs the old VM objects directly. Only new
     * suffixes need independent backing. Shrink has none. */
    uint8_t *base=hy4_new_pages(3*pitch,false);
    if (!base) return NULL;
    hy4_bank_span *v=g_hy4_lru.span, *next=g_hy4_lru.layout;
    /* A row needs eight slots to own a range. Each unbroken route
     * costs another 504. Lock the maximum affordable number of existing
     * full rows, then cut only the unprotected surplus proportionally.
     * Rounding cumulative cuts never increases a donor's width. */
    unsigned kept=0,locked=0,room=extent-8*(hi-lo);
    const unsigned extra=HY4_SLOTS-8;
    for (unsigned i=lo;i<hi;i++) {
        kept+=v[i].keep-8;
        locked+=v[i].keep==HY4_SLOTS;
    }
    if (g_hy4_lru.whole<7) locked=0;
    if (locked>room/extra) locked=room/extra;
    kept-=locked*extra;
    room-=locked*extra;
    unsigned start=0,sum=0,paid=0;
    for (unsigned i=lo;i<hi;i++) {
        const hy4_bank_span a=v[i];
        unsigned end;
        if (one) end=start+(i+1==one ? HY4_SLOTS : a.keep);
        else if (extent==(hi-lo)*HY4_SLOTS) end=start+HY4_SLOTS;
        else {
            if (paid<locked && a.keep==HY4_SLOTS) ++paid;
            else sum+=a.keep-8;
            end=8*(i-lo+1+sum*(room/8)/kept)+paid*extra;
        }
        unsigned width=end-start;
        unsigned common=width<a.keep ? width : a.keep;
        next[i]=(hy4_bank_span){dest,start,width,extent};
        const uint8_t *src=ds4_gpu_tensor_contents(g_hy4_stream.banks[a.slab]);
        for (unsigned k=0;k<3;k++) {
            mach_vm_address_t to=(mach_vm_address_t)(base+k*pitch+start*stride);
            mach_vm_address_t from=(mach_vm_address_t)(src+k*(a.extent*stride+vm_kernel_page_size)+a.start*stride);
            vm_prot_t cur,max;
            if (mach_vm_remap(mach_task_self(),&to,common*stride,0,VM_FLAGS_FIXED|VM_FLAGS_OVERWRITE,
                             mach_task_self(),from,FALSE,&cur,&max,VM_INHERIT_NONE)!=KERN_SUCCESS ||
                !hy4_back_groups(base+k*pitch+(start+common)*stride,(width-common)*stride)) {
                munmap(base,3*pitch);
                return NULL;
            }
        }
        uint16_t *out=g_hy4_lru.moving[i];
        memcpy(out,g_hy4_lru.bank[i].key,common*sizeof *out);
        memset(out+common,0,(width-common)*sizeof *out);
        start=end;
    }
    return base;
}

/* All but the first slab stay on whole boundaries. One fractional
 * owner is enough to use every paid group. Put its surplus in the
 * existing pitch before any allocation. Its last step changes pitch
 * once, in place of abandoning the last fraction of several slabs. */
static unsigned hy4_topoff(unsigned slots) {
    const unsigned banks=g_hy4_stream.capacity,layers=g_hy4_stream.layers;
    slots-=slots%8;
    if (!slots || banks<2 || banks>=layers) return 0;
    if (slots>=HY4_SLOTS) slots=HY4_SLOTS-8;
    const unsigned cap=HY4_SLOTS+slots;
    const unsigned total=banks*HY4_SLOTS+slots;
    unsigned lead=(layers*cap+total/2)/total;
    if (lead<2) lead=2;
    if (lead>layers-banks+1) lead=layers-banks+1;
    hy4_bank_span *v=g_hy4_lru.span;
    hy4_slab_rows(v,lead,0,cap,true);
    if (banks==2) {
        hy4_slab_rows(v+lead,layers-lead,1,HY4_SLOTS,true);
        g_hy4_lru.slabs=2;
    } else {
        g_hy4_lru.slabs=1+hy4_bank_spans(v+lead,layers-lead,banks-1,true);
        for (unsigned i=lead;i<layers;i++) ++v[i].slab;
    }
    return slots;
}
/* A full 4-bank buffer has no legal room at its upper boundary.
 * Re-cut that layout before the first allocation if the paid fraction
 * does not fit. A cap of four banks also bounds every final round-up. */
static unsigned hy4_budget_slots(unsigned slots) {
    unsigned mode=g_hy4_lru.whole;
    if (mode!=3) {
        unsigned n=hy4_fill_room(g_hy4_lru.span,g_hy4_stream.layers,slots,
                                 mode>=4 ? HY4_SLOTS*4 : HY4_SLOTS*9/2);
        if (mode<4 || n/8==slots/8) return n;
    }
    return hy4_topoff(slots);
}
static bool hy4_resize_slab(uint64_t release,unsigned top,unsigned one);

/* The file cache was already budgeted at startup. Grow only from pages
 * now free, one bank at a retired boundary, without a second copy of
 * the prompt's working set. Reprice next time the GPU retires. */
static bool hy4_expand_banks(hy4_vm_reading r) {
    const uint64_t unit=hy4_bank_bytes();
    hy4_bank_span *v=g_hy4_lru.span;
    const unsigned rows=g_hy4_stream.layers;
    unsigned lo=0,hi=0,c=1,total=0,tail=rows,price=HY4_SLOTS;
    unsigned row=0,group=0,cost=HY4_SLOTS;
    for (unsigned i=0,j;i<rows;i=j) {
        for (j=i+1;j<rows && v[j].slab==v[i].slab;j++) {}
        unsigned slots=v[i].extent;
        total+=slots;
        const unsigned gap=(j-i)*HY4_SLOTS-slots;
        if (gap && gap<price) { price=gap; tail=i; }
        /* At fixed pitch limit a row can go GPU-only for its missing
         * slots alone. A complete slab still wins if it fits. */
        if (g_hy4_lru.whole>=6 && gap) for (unsigned k=i;k<j;k++) {
            unsigned d=HY4_SLOTS-v[k].keep;
            if (!d || slots+d>4*HY4_SLOTS) continue;
            if (d<cost || (d==cost && slots<v[group].extent)) {
                row=k+1; group=i; cost=d;
            }
        }
        if (gap>=HY4_SLOTS && (j-i)*c>(hi-lo)*slots) {
            lo=i; hi=j; c=slots;
        }
    }
    /* Each slab has its own deficit. Peel a whole row while possible.
     * Any positive remainder below 512 can close its own slab, even
     * when the sum of the remainders exceeds 512. No second bank is
     * needed for replacement. Charge just the net payload increase
     * after retiring the old pitch, with the same reserve and swap rules. */
    const bool full=hy4_can_grow(r,unit);
    if (!full || lo==hi || total+HY4_SLOTS>g_hy4_stream.target_slots) {
        if (g_hy4_lru.whole<3 || g_hy4_stream.target_slots!=rows*HY4_SLOTS) return false;
        if (tail<rows && (full || (g_hy4_lru.whole>=4 && hy4_can_grow(r,3ull*price*HY4_STREAM_STRIDE)))) {
            row=0;
        } else if (row && hy4_can_grow(r,3ull*cost*HY4_STREAM_STRIDE)) {
            tail=group;
        } else return false;
        if (!hy4_resize_slab(0,tail+1,row)) hy4_one_bank();
        return true;
    }
    ds4_gpu_tensor *fresh=hy4_alloc_slab(unit,NULL);
    if (!fresh) return false;
    if (g_hy4_lru.hold) ds4_gpu_weight_update(&fresh,1,true);
    ds4_gpu_tensor **banks=g_hy4_stream.banks;
    unsigned a=v[lo].slab, n=g_hy4_lru.slabs;
    hy4_bank_span *next=g_hy4_lru.layout;
    unsigned take=1;
    if (g_hy4_lru.whole) {
        /* H>=512 unassigned slots. Move one row of width w<=512
         * onto its own bank. The remaining rows gain exactly w slots. */
        next[lo]=(hy4_bank_span){a,0,HY4_SLOTS,HY4_SLOTS};
        if (g_hy4_lru.whole>=6) {
            /* Leftmost feasible cut. Spend the vacated slots at the
             * first holes. If lo was already full the first other
             * partial row must close. No end can cross its source end.
             * Once the cuts coincide the rest require zero copies. */
            for (unsigned i=lo+1,start=0;i<hi;i++) {
                unsigned end=v[i].start+v[i].keep;
                if (end>start+HY4_SLOTS) end=start+HY4_SLOTS;
                next[i]=(hy4_bank_span){a+1,start,end-start,c};
                start=end;
            }
        } else hy4_spread(v+lo+1,next+lo+1,hi-lo-1,a+1,v[lo].extent);
    } else take=hy4_split_rows(v+lo,next+lo,hi-lo);
    hy4_page_rows(next+lo,hi-lo);
    bool ok=ds4_gpu_begin_commands();
    if (ok) {
        for (unsigned i=lo;ok && i<hi;i++)
            ok=hy4_move_row(i,v[i],next[i],banks[a],i<lo+take ? fresh : banks[a]);
        ok=ds4_gpu_end_commands() && ok;
    }
    if (!ok) {
        /* Some reads can have retired before a failed copy. Forget only
         * the touched rows. The previous layout remains valid and cold. */
        memset(g_hy4_lru.bank+lo,0,(hi-lo)*sizeof *g_hy4_lru.bank);
        if (g_hy4_lru.hold) ds4_gpu_weight_update(&fresh,1,false);
        ds4_gpu_tensor_free(fresh);
        return false;
    }
    for (unsigned i=lo;i<hi;i++) hy4_install_row(i,next[i]);
    memmove(banks+a+1,banks+a,(n-a)*sizeof *banks);
    banks[a]=fresh;
    for (unsigned j=hi;j<rows;j++) ++v[j].slab;
    ++g_hy4_lru.slabs;
    ++g_hy4_stream.capacity;
    fprintf(stderr,"hy4 grow: %u streamed layers, %u banks in %u buffers\n",
            rows,g_hy4_stream.capacity,n+1);
    return true;
}

static void hy4_lazy_banks(hy4_vm_reading r, uint64_t unit) {
    uint64_t space=r.available;
    if (g_hy4_stream.protected_file) {
        uint64_t slack=hy4_file_slack(r.inactive,r.anonymous,r.file,g_hy4_stream.protected_file);
        if (slack>g_hy4_stream.max_slack) g_hy4_stream.max_slack=slack;
        space=ds4_add_sat_u64(space,slack);
    }
    if (g_hy4_stream.capacity>1 && space<unit) {
        hy4_drop_bank(--g_hy4_stream.capacity);
    } else if (g_hy4_stream.capacity<g_hy4_stream.ceiling &&
               r.swap<HY4_SWAP_HIGH && space>=3*unit && hy4_physical_fits(r,unit+2*HY4_GIB)) {
        ++g_hy4_stream.capacity;
        if (g_hy4_stream.peak_banks<g_hy4_stream.capacity)
            g_hy4_stream.peak_banks=g_hy4_stream.capacity;
    }
}

/* When one buffer can donate the whole deficit, take it from the
 * widest remaining rows. All other rows retain both storage and tags.
 * Compare fractions exactly. On a tie disturb the fewest rows. */
static bool hy4_resize_slab(uint64_t release,unsigned top,unsigned one) {
    const unsigned slabs=g_hy4_lru.slabs, layers=g_hy4_stream.layers;
    if (!g_hy4_lru.fold || !slabs) return false;
    /* Allocate and return the same aligned 3-plane quanta. Count slots
     * from physical extents, since a slab may already have gained or
     * returned part of a bank. The pitch padding stays on every plane. */
    const unsigned q=g_hy4_lru.fine ? 8 : HY4_SLOTS;
    const uint64_t unit=3ull*q*HY4_STREAM_STRIDE;
    const uint64_t groups=release ? 1+(release-1)/unit : 1;
    if (groups>layers*HY4_SLOTS/q) return false;
    const unsigned owed=(unsigned)groups*q;
    hy4_bank_span *v=g_hy4_lru.span, *next=g_hy4_lru.layout;
    unsigned lo=0, width=0, span=1, total=0, whole=layers, loss=layers;
    for (unsigned i=0,j;i<layers;i=j) {
        for (j=i+1;j<layers && v[j].slab==v[i].slab;j++) {}
        unsigned c=v[i].extent;
        total+=c;
        if (c==owed) whole=i;
        if (c<owed+HY4_SLOTS) continue;
        unsigned broken=0;
        if (g_hy4_lru.whole>=7) {
            unsigned full=0;
            for (unsigned k=i;k<j;k++) full+=v[k].keep==HY4_SLOTS;
            unsigned can=(c-owed-8*(j-i))/(HY4_SLOTS-8);
            if (full>can) broken=full-can;
        }
        unsigned x=(c-owed)*span, y=width*(j-i);
        if (broken<loss || (broken==loss && (x>y || (x==y && j-i<span)))) {
            lo=i; width=c-owed; span=j-i; loss=broken;
        }
    }
    if (!top && total<owed+HY4_SLOTS) return false;
    /* Reverse a whole-bank expansion in place. Replacing a larger
     * slab here can fault in more pages just as swap begins to rise. */
    if (whole<layers && (g_hy4_lru.whole<7 || loss)) lo=whole;
    if (top) lo=top-1;
    const unsigned first=v[lo].slab;
    unsigned hi=lo, drop=0, freed=0;
    do {
        freed+=v[hi].extent;
        ++drop;
        while (hi<layers && v[hi].slab<first+drop) ++hi;
    } while (!top && (freed<owed || (hi<layers && freed>owed && freed-owed<HY4_SLOTS &&
             freed-owed+v[hi].extent<=HY4_SLOTS*9/2)));
    ds4_gpu_tensor **b=g_hy4_stream.banks;
    unsigned extent=one ? freed+HY4_SLOTS-v[one-1].keep :
                    top ? (hi-lo)*HY4_SLOTS : freed-owed, dest=first, live=slabs;
    /* Under the calibrated plan a donor can merge two buffers.
     * Leave room for every partial buffer to round UP to a legal
     * whole extent later, including a donation of just eight slots. */
    if (g_hy4_lru.whole>=4 && extent>4*HY4_SLOTS) extent=4*HY4_SLOTS;
    unsigned retained=total-freed;
    const uint64_t bytes=3ull*(extent*HY4_STREAM_STRIDE+vm_kernel_page_size);
    if (g_hy4_lru.hold) ds4_gpu_weight_update(b+first,drop,false);
    const bool rebind=g_hy4_lru.whole>=5 && extent>=HY4_SLOTS;
    uint64_t start=rebind ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
    void *pages=rebind ? hy4_reframe(lo,hi,dest,extent,one) : NULL;
    for (unsigned i=first;i<first+drop;i++) hy4_drop_bank(i);
    if (extent>=HY4_SLOTS && (b[first+drop-1]=hy4_alloc_slab(bytes,pages))) {
        if (g_hy4_lru.hold) ds4_gpu_weight_update(b+first+drop-1,1,true);
        --drop;
        retained+=extent;
        if (rebind) {
            g_hy4_lru.remap_ns+=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
            if (pages) ++g_hy4_lru.reframes;
            else ++g_hy4_lru.reframe_failed;
        }
    } else {
        /* No replacement. Share a surviving neighbour, including the
         * left neighbour when the donor was last in physical order. */
        pages=NULL;
        if (drop==slabs) { g_hy4_lru.hold=false; return false; }
        if (hi<layers) {
            live=v[hi].slab;
            while (hi<layers && v[hi].slab==live) ++hi;
        } else {
            live=--dest;
            while (lo && v[lo-1].slab==live) --lo;
        }
        extent=v[lo].slab==live ? v[lo].extent : v[hi-1].extent;
    }
    unsigned n=slabs-drop;
    if (drop) {
        memmove(b+first,b+first+drop,(n-first)*sizeof *b);
        memset(b+n,0,drop*sizeof *b);
        for (unsigned i=hi;i<layers;i++) v[i].slab-=drop;
        g_hy4_lru.slabs=n;
    }
    if (!pages) {
        hy4_slab_rows(next+lo,hi-lo,dest,extent,true);
        hy4_page_rows(next+lo,hi-lo);
    }
    for (unsigned i=lo;i<hi;i++) {
        if (pages) {
            for (unsigned j=0;j<next[i].keep;j++) g_hy4_lru.kept_tags+=!!g_hy4_lru.moving[i][j];
            hy4_install_row(i,next[i]);
            continue;
        }
        /* Only unchanged physical slots of the surviving buffer are live. */
        if (v[i].slab!=live) {
            memset(g_hy4_lru.bank+i,0,sizeof g_hy4_lru.bank[i]);
            v[i]=next[i];
            continue;
        }
        for (unsigned j=0;j<next[i].keep;j++) {
            unsigned slot=next[i].start+j-v[i].start;
            g_hy4_lru.moving[i][j]=slot<v[i].keep ? g_hy4_lru.bank[i].key[slot] : 0;
        }
        hy4_install_row(i,next[i]);
    }
    g_hy4_stream.capacity=retained/HY4_SLOTS;
    if (retained>total) fprintf(stderr,"hy4 grow: %u streamed layers, %u banks in %u buffers (last %u slots)\n",
            layers,g_hy4_stream.capacity,n,retained-total);
    else fprintf(stderr,"hy4 resize: deficit %llu MiB, freed %u slots, kept %u, remapped %u layers\n",
            (unsigned long long)(release>>20),total-retained,retained,hi-lo);
    return true;
}

static bool hy4_fold_cache(uint64_t release) {
    return hy4_resize_slab(release,0,0);
}

/* Only the consumer of a retired GPU submission can change residency.
 * Darwin can report the same page counts over many such submissions.
 * Never spend or release that same headroom twice. Check swap every time. */
static void hy4_retire_memory(bool grow) {
    hy4_memory_state *w=&g_hy4_memory;
    if (w->m1_lock<0) return;
    hy4_vm_reading r;
    if (!hy4_vm_sample(&r))
        hy4_memory_exit("hy4 memory: cannot read runtime VM counters\n",76);
    const char *stop=hy4_vm_violation(w,r);
    if (r.swap>=HY4_SWAP_STOP || hy4_swap_grew(w->initial_swap,r.swap))
        hy4_memory_exit(stop,76);
    uint64_t used=hy4_used(r),unit=hy4_bank_bytes();
    /* When swap rises past the existing high-water mark, return one
     * recoverable bank before the physical reserve is consumed. No timer,
     * no second donation until the growth path has returned a bank. */
    bool lend=!g_hy4_lru.lent && g_hy4_lru.fold && g_hy4_lru.slabs && g_hy4_stream.capacity>1 &&
              r.swap>=HY4_SWAP_HIGH && r.swap>w->initial_swap && !hy4_physical_fits(r,unit);
    if (!lend && used==w->resized_at) return;
    w->resized_at=0;
    if ((stop || lend) && !g_hy4_stream.resident_core && (g_hy4_stream.capacity>1 ||
        (g_hy4_lru.fold && g_hy4_lru.slabs && g_hy4_lru.span[0].extent>HY4_SLOTS))) {
        uint64_t give=stop ? used+4*HY4_GIB-r.physical : 0;
        const uint64_t payload=3ull*HY4_SLOTS*HY4_STREAM_STRIDE;
        if (lend && give<payload) give=payload;
        g_hy4_lru.live=0; /* slab ownership may change */
        if (hy4_fold_cache(give)) {
            if (lend) g_hy4_lru.lent=true;
            w->resized_at=used;
            return;
        }
        hy4_one_bank();
        w->resized_at=used;
        return;
    }
    if (stop) hy4_memory_exit(stop,76);
    if (!grow) return;
    unsigned before=g_hy4_stream.capacity;
    if (g_hy4_lru.slabs && g_hy4_stream.target_slots>=(before+1)*HY4_SLOTS) {
        if (hy4_expand_banks(r)) w->resized_at=used;
    } else if (g_hy4_stream.ceiling) {
        hy4_lazy_banks(r,unit);
        if (before!=g_hy4_stream.capacity) w->resized_at=used;
    }
    if (g_hy4_stream.capacity>before) g_hy4_lru.lent=false;
}

static unsigned hy4_select_bank(unsigned il) {
    const unsigned row=g_hy4_stream.stream_row[il];
    if (g_hy4_lru.slabs) return row;
    unsigned n = g_hy4_stream.capacity;
    unsigned tail = g_hy4_stream.layers - n;
    unsigned i = g_hy4_stream.ceiling ? hy4_stripe(row,n) :
                 g_hy4_stream.striped ? row % n : (row > tail ? row-tail : 0);
    if (g_hy4_lru.flat || !i || g_hy4_stream.banks[i]) return i;
    g_hy4_stream.owner[i] = calloc(hy4_bank_bytes()/vm_kernel_page_size, 1);
    if (g_hy4_stream.owner[i])
        g_hy4_stream.banks[i] = ds4_gpu_tensor_alloc(hy4_bank_bytes());
    if (g_hy4_stream.banks[i]) return i;
    while (g_hy4_stream.capacity > i) hy4_drop_bank(--g_hy4_stream.capacity);
    if (g_hy4_stream.ceiling) g_hy4_stream.ceiling=g_hy4_stream.capacity;
    return 0;
}

static bool hy4_shared_branch(hy4_spec_ctx *s, const ds4_layer_weights *l, uint32_t il, uint32_t n, bool routed) {
    bool ok = true;
    ds4_model *m = s->m;
    const uint32_t E = DS4_N_EMBD, FFX = DS4_N_FF_EXP;
    const ds4_tensor *gate=l->ffn_gate_shexp,*up=l->ffn_up_shexp;
    const ds4_tensor *proj=routed ? l->hy4_ffn_routed_down : NULL;
    if (hy4_groups(2,n,m,gate,up,proj)) {
        HY4_STEP(hy4_group(m,s->nrm,n,gate,s->hg,up,s->hu,proj,s->rin),"shared projections");
        routed=false;
    } else {
        HY4_STEP(hy4_project(il,5,s->hg,m,gate,E,FFX,s->nrm,n),"spec shared gate");
        HY4_STEP(hy4_project(il,6,s->hu,m,up,E,FFX,s->nrm,n),"spec shared up");
    }
    HY4_STEP(ds4_gpu_swiglu_tensor(s->hmx, s->hg, s->hu, n * FFX, 0.0f, 1.0f), "spec shared SwiGLU");
    HY4_STEP(hy4_project(il, 7, s->sh, m, l->ffn_down_shexp, FFX, E, s->hmx, n), "spec shared down");
    if (routed) HY4_STEP(hy4_mm_n(s->rin,m,proj,E,g_hy4.n_latent,s->nrm,n),"routed down");
    return ok;
}

/* One address calculation for streamed and device-only layers. A
 * partially filled slab can have a 512-slot window starting before
 * the owner's first slot. Only permanent tags survive one pass. */
static ds4_gpu_tensor *hy4_slab_view(unsigned row, uint64_t offsets[3]) {
    const hy4_bank_span a=g_hy4_lru.span[row];
    const uint64_t stride=HY4_STREAM_STRIDE;
    for (unsigned b=0;b<3;++b)
        offsets[b]=(a.start-hy4_bias(a))*stride+b*(a.extent*stride+vm_kernel_page_size);
    return g_hy4_stream.banks[a.slab];
}

/* The map belongs to the layer, not the command. A fill, a borrowed
 * slot or a change in layout invalidates it. Metal copies the 512
 * indices at encoding. An incomplete map needs a second pass over the
 * complement unless the caller explicitly requested a lossy draft. */
static const uint16_t *hy4_cached_route(unsigned il, bool partial) {
    if (!g_hy4_lru.slabs || !g_hy4_stream.source[il][0]) return NULL;
    unsigned row=g_hy4_stream.stream_row[il];
    hy4_bank_span a=g_hy4_lru.span[row];
    if (a.keep<HY4_SLOTS && !partial) {
        if (!g_hy4_lru.rotate || (g_hy4_lru.core && il>=24 && il<=31)) return NULL;
        if (g_hy4_lru.period>1 && (row+g_hy4_lru.rotate-1)%g_hy4_lru.period==0) return NULL;
    }
    hy4_pool *p=&g_hy4_lru.bank[row];
    if (!p->mapped) {
        if (!p->ready) return NULL;
        unsigned bias=hy4_bias(a);
        memset(p->deck,0xff,sizeof p->deck);
        for (unsigned j=0;j<a.keep;j++) {
            unsigned id=p->key[j]-(il*HY4_SLOTS+1u);
            if (id>=HY4_SLOTS) return NULL;
            p->deck[id]=j+bias;
        }
        p->mapped=true;
    }
    if (!partial) ++g_hy4_lru.mapped;
    return p->deck;
}

/* Convert a committed 512-slot row to device routing. Only the missing
 * complement is read, directly into empty positions. A short read leaves
 * all old tags and all old addresses intact. No speculative row may
 * publish a tag before every projection has finished. */
static bool hy4_close_row(int fd,unsigned il,unsigned row) {
    const hy4_bank_span a=g_hy4_lru.span[row];
    hy4_pool *p=&g_hy4_lru.bank[row];
    uint16_t *slot=g_hy4_lru.slot;
    uint8_t *need=g_hy4_lru.need;
    const unsigned base=il*HY4_SLOTS;
    memset(need,2,HY4_SLOTS);
    unsigned missing=HY4_SLOTS;
    for (unsigned j=0;j<HY4_SLOTS;j++) if (p->key[j]) {
        unsigned e=p->key[j]-base-1;
        if (e>=HY4_SLOTS || need[e]!=2) return false;
        need[e]=0;
        slot[e]=j;
        --missing;
    }
    if (missing) {
        for (unsigned e=0,j=0;e<HY4_SLOTS;e++) if (need[e]) {
            while (p->key[j]) ++j;
            slot[e]=j++;
        }
        const size_t stride=HY4_STREAM_STRIDE;
        const size_t pitch=stride*a.extent+vm_kernel_page_size;
        uint8_t *dst=ds4_gpu_tensor_contents(g_hy4_stream.banks[a.slab]);
        uint64_t before=g_hy4_io.attempts;
        bool ok=dst && hy4_io_fill(fd,dst+stride*a.start,pitch,g_hy4_stream.source[il],
                    stride,vm_kernel_page_size,need,slot,g_hy4_lru.scratch,&g_hy4_lru.bytes);
        g_hy4_stream.calls+=g_hy4_io.attempts-before;
        if (!ok) return false;
        hy4_tag_fill(row,il);
        g_hy4_lru.installed+=missing;
    }
    memcpy(p->deck,slot,sizeof p->deck);
    p->mapped=true;
    ++g_hy4_lru.closed;
    return true;
}

static bool hy4_close_banks(int fd) {
    if (g_hy4_lru.whole<2 || !g_hy4_lru.slabs) return true;
    for (unsigned il=1;il<=41;il++) {
        if (!g_hy4_stream.source[il][0]) continue;
        unsigned row=g_hy4_stream.stream_row[il];
        if (g_hy4_lru.span[row].keep!=HY4_SLOTS || g_hy4_lru.bank[row].mapped) continue;
        uint64_t now=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        bool ok=!g_hy4_io.used && !g_hy4_deferred.il && hy4_close_row(fd,il,row);
        g_hy4_lru.install_ns+=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-now;
        return ok;  /* at most one complete layer per draft */
    }
    return true;
}

static bool hy4s_ffn(hy4_spec_ctx *s, uint32_t il, uint32_t p0, uint32_t n, bool defer) {
    ds4_model *m = s->m;
    const ds4_layer_weights *l = &s->w->layer[il];
    const uint32_t E = DS4_N_EMBD, FF = g_ds4_shape.n_ff_dense, NE = DS4_N_EXPERT, LAT = g_hy4.n_latent, FFX = DS4_N_FF_EXP;
    bool ok = true;
    if (il < g_ds4_shape.n_leading_dense) {
        if (hy4_groups(4,n,m,l->ffn_gate,l->ffn_up,NULL))
            HY4_STEP(hy4_group(m,s->nrm,n,l->ffn_gate,s->gg,l->ffn_up,s->uu,NULL,NULL),"dense projections");
        else {
            HY4_STEP(hy4_mm_n(s->gg, m, l->ffn_gate, E, FF, s->nrm, n), "spec dense gate");
            HY4_STEP(hy4_mm_n(s->uu, m, l->ffn_up, E, FF, s->nrm, n), "spec dense up");
        }
        HY4_STEP(ds4_gpu_swiglu_tensor(s->hm, s->gg, s->uu, n * FF, 0.0f, 1.0f), "spec dense SwiGLU");
        HY4_STEP(hy4_mm_n(s->dd, m, l->ffn_down, FF, E, s->hm, n), "spec dense down");
        if (!defer) HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->fo, s->dd, m->map, m->size, l->hy4_post_ffw_norm->abs_offset, E, n, DS4_RMS_EPS), "spec post-ffn norm");
        return ok;
    }
    if (il<=41 && g_causal.limit[il]<0) {
        g_causal.bypass+=n;
        HY4_STEP(hy4_shared_branch(s,l,il,n,false),"shared-only FFN");
        if (!defer)
            HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->fo,s->sh,m->map,m->size,
                    l->hy4_post_ffw_norm->abs_offset,E,n,DS4_RMS_EPS),"post shared-only norm");
        return ok;
    }
    HY4_STEP(hy4_mm_n(s->rlog, m, l->ffn_gate_inp, E, NE, s->nrm, n), "spec router logits");
    const uint32_t K = hy4_nexp(il, n), NU16 = DS4_N_EXPERT_USED;
    const float tau = il < g_hy4.n_trunk ? hy4_tau(il, n) : 0.0f;
    const bool cut16 = il < g_hy4.n_trunk && K <= NU16 && ((K < NU16 && hy4_trunc_on()) || tau > 0.0f);
    ds4_gpu_tensor *selU = s->sel, *wtsU = s->wts;
    const bool routed=il>=1 && il<=41;
    const bool resident=routed && (g_hy4_stream.feed
        ? ((g_hy4_stream.feed_resident>>(il-1))&1)
        : hy4_device_layer(il,g_hy4_stream.think_loss,g_hy4_stream.think_resident));
    const bool paid=routed && g_hy4_stream.cold_route;
    const bool direct=(resident || paid) && g_hy4_stream.router && NE==512 && NU16==16 && (cut16 || K==NU16);
    if (direct) {
        const unsigned mode=g_hy4_stream.router;
        unsigned flags=mode>=3 ? 1 : (mode==1 && g_hy4_stream.preserve_rms ? 2 : 0);
        if (paid) flags=1u|g_hy4_stream.cold_route;
        else if (mode>=4 && !g_hy4_stream.feed) {
            const uint32_t pos=g_hy4_stream.since_start;
            flags |= 4u | (mode==5 ? 8u : 0u) | ((pos<16 ? pos : 16+(pos&15u))<<8);
        }
        HY4_STEP(ds4_gpu_hy4_resident_router(selU,wtsU,s->rlog,m->map,m->size,
            l->ffn_exp_probs_b->abs_offset,DS4_EXPERT_WEIGHT_SCALE,tau*DS4_EXPERT_WEIGHT_SCALE,
            K,n,g_hy4_stream.slot_of[il],flags,g_hy4_stream.trail,il), "rank and map resident experts");
    } else if (!s->probs) {
        /* Normalize all 16 before truncation. An explicit short top-k
         * without truncation instead divides by just those k weights. */
        ++g_hy4_glue_rsc;
        HY4_STEP(ds4_gpu_hy4_router_select_cut_tensor(selU,wtsU,m->map,m->size,
                     l->ffn_exp_probs_b->abs_offset,s->rlog,DS4_EXPERT_WEIGHT_SCALE,
                     K,cut16 ? NU16 : K,cut16 ? tau*DS4_EXPERT_WEIGHT_SCALE : 0,n),
                 "spec router rank and select");
    } else {
        ds4_gpu_tensor *ids=cut16 ? s->raw_ids : selU, *wt=cut16 ? s->raw_w : wtsU;
        HY4_STEP(ds4_gpu_glm_router_select_batch_tensor(ids,wt,s->probs,m->map,m->size,
                     l->ffn_exp_probs_b->abs_offset,s->rlog,NE,cut16 ? NU16 : K,
                     DS4_EXPERT_WEIGHT_SCALE,n), "spec router");
        if (cut16) HY4_STEP(ds4_gpu_hy4_router_trunc_tensor(selU,wtsU,ids,wt,NU16,K,
                                tau*DS4_EXPERT_WEIGHT_SCALE,n), "spec router cut");
    }
    /* The independent command buffer never references a staged bank.
     * Its results are consumed on the same ordered Metal queue. */
    /* A whole resident layer never publishes routes back to the host.
     * The mask is fixed before verification. The row contents, siblings
     * and cache hits cannot override it. Only the internal span uses it. */
    const bool repair=g_hy4_stream.repair && !resident && routed &&
        (!g_hy4_stream.feed || (g_hy4_stream.flex && g_hy4_stream.initialized[il]));
    if (routed && g_hy4_stream.think_loss) {
        g_hy4_stream.think_host+=repair;
        g_hy4_stream.think_device+=resident;
    }
    if (repair && g_hy4_stream.feed) ++g_hy4_stream.repeated;
    const bool through=g_hy4_stream.retain && !resident && (g_hy4_stream.feed || repair);
    const bool lookup=routed && n<=8 && !g_hy4_lru.mask_mode && !g_hy4_lru.budget.per_mille &&
                      !g_causal.rows && !g_hy4_stream.resident_core;
    const uint16_t *cached=lookup ? hy4_cached_route(il,false) : NULL;
    const bool overlap = !cached && (!g_hy4_stream.resident_core || through) &&
                         g_hy4_stream.overlap && g_hy4_stream.source[il][0] &&
                         g_hy4.expert_lt12 && l->ffn_gate_exps->type == 16;
    if (!overlap) HY4_STEP(hy4_mm_n(s->rin, m, l->hy4_ffn_routed_down, E, LAT, s->nrm, n), "spec routed down");
    if (g_hy4.expert_lt12 && l->ffn_gate_exps->type == 16) {
        ds4_gpu_tensor *staged = NULL;
        const uint64_t *src = g_hy4_stream.source[il];
        const uint64_t *slots = g_hy4_stream.slot[il];
        uint64_t offsets[3];
        uint32_t count=NE;
        const uint16_t *address=NULL;
        uint64_t begin=0;
        unsigned idx=0, phase=0;
        hy4_refill_cursor cursor={0};
        bool correct=false;
        bool streaming=!cached && src[0] && (!g_hy4_stream.resident_core || through);
        unsigned part=0;
        if (cached) {
            staged=hy4_slab_view(g_hy4_stream.stream_row[il],offsets);
            slots=offsets;
            HY4_STEP(staged && ds4_gpu_hy4_deck_tensor(selU,wtsU,cached,K,n,0),
                     "GPU-only cached routes");
        } else if (src[0] && !streaming) {
            count=g_hy4_stream.width[il];
            staged=g_hy4_stream.banks[il];
            for (unsigned b=0;b<3;++b) offsets[b]=(uint64_t)b*count*HY4_STREAM_STRIDE;
            slots=offsets;
            HY4_STEP(staged && (direct || ds4_gpu_hy4_deck_tensor(selU,wtsU,g_hy4_stream.slot_of[il],K,n,g_hy4_stream.preserve_rms)),
                     "resident expert slots");
        }
        if (streaming) {
            begin=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            /* The router writes selU and wtsU. No bank or selector is read
             * by the shared branch or the routed input projection. Signal
             * after the last previous consumer and submit those projections
             * in the same buffer. Only the next expert kernel needs to wait
             * for both the projection and the host fill. */
            const bool signal=overlap && g_hy4_stream.signal && !through;
            /* Copy physical hits before publishing the logical IDs. The
             * router logits are dead until the reduction reuses cur.
             * With at least n*K permanent slots the planner can pin every
             * hit without relocating it, even when all IDs are distinct. */
            const unsigned row=g_hy4_stream.stream_row[il];
            const uint16_t *hits=signal && lookup && g_hy4_lru.head_start &&
                !g_hy4_stream.feed && !g_hy4_stream.flex && !g_hy4_stream.retain &&
                !g_hy4_lru.flat && !(g_hy4_lru.pipeline&1) && !g_hy4_lru.live &&
                g_hy4_lru.split==2 && g_hy4_lru.span[row].keep>=n*K &&
                !hy4_grouped(n) && hy4_grouped_form()==4 ? hy4_cached_route(il,true) : NULL;
            if (hits) HY4_STEP(ds4_gpu_hy4_hit_ids(s->rlog,selU,hits,n*K),"snapshot cached routes");
            uint64_t event=0;
            if (signal) HY4_STEP(ds4_gpu_signal_selected_readback_ready(&event), "mark expert IDs");
            else HY4_STEP(ds4_gpu_end_commands(), "publish expert IDs");
            if (overlap) {
                if (!signal) HY4_STEP(ds4_gpu_begin_commands(), "issue independent branch");
                HY4_STEP(hy4_shared_branch(s,l,il,n,true),"shared branch and routed input");
                if (hits) {
                    staged=hy4_slab_view(row,offsets);
                    HY4_STEP(staged && ds4_gpu_hy4_lt12_moe_rows_tensor(s->acc,staged,NULL,HY4_HIT_PASS,
                        s->rin,s->rlog,wtsU,NULL,NULL,s->mid12,s->outs12,m->map,m->size,
                        offsets[0],offsets[1],offsets[2],NE,K,n,LAT,FFX,g_hy4.swiglu_clamp[il]),
                        "project cached ranks before readback");
                    ++g_hy4_lru.started;
                }
                if (signal) HY4_STEP(ds4_gpu_commit_and_wait_selected_readback(event, "Hy4 routes"), "acquire expert IDs");
                else HY4_STEP(ds4_gpu_flush_commands(), "submit before expert reads");
            }
            g_hy4_stream.publish_ns+=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-begin;
            ++g_hy4_stream.publishes;
            if (g_hy4_stream.promote) {
                HY4_STEP(hy4_commit_visits(),"retire staged visits");
                if (ok) {
                    const int32_t *key=ds4_gpu_tensor_contents(selU);
                    const float *weight=ds4_gpu_tensor_contents(wtsU);
                    memset(g_hy4_stream.visit,0,512);
                    for (unsigned j=0;j<n*K;j++)
                        if ((unsigned)key[j]<512 && weight[j]>0) g_hy4_stream.visit[key[j]]=1;
                }
            }
            if (ok && g_hy4_stream.feed && !through) hy4_retire_memory(false);
            if (ok) hy4_trim_deck(il);
            begin = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            idx = ok && !through ? hy4_select_bank(il) : 0;
            if (g_hy4_lru.slabs) {
                staged=hy4_slab_view(idx,offsets);
                slots=offsets;
            } else staged = g_hy4_stream.banks[g_hy4_lru.flat ? 0 : idx];
            HY4_STEP(staged, "expert storage");
            if (g_hy4_lru.flat) {
                count=HY4_SLOTS*g_hy4_stream.capacity;
                const uint64_t pitch=(uint64_t)count*HY4_STREAM_STRIDE+vm_kernel_page_size;
                for (unsigned b=0;b<3;++b) offsets[b]=b*pitch;
                slots=offsets;
                address=g_hy4_lru.address;
            }
            if (hy4_has_pool()) {
                hy4_response_edge *edges=NULL;
                if (g_hy4_response.file && il>=1 && il<=41) {
                    edges=ds4_gpu_tensor_contents(s->qabs);
                    HY4_STEP(edges!=NULL,"response routes");
                }
                uint64_t omitted=g_hy4_lru.omitted;
                HY4_STEP(hy4_budget_routes(idx,il,p0,ds4_gpu_tensor_contents(selU),
                                         ds4_gpu_tensor_contents(wtsU),n,K,edges), "expert read budget");
                correct=edges && g_hy4_lru.omitted!=omitted;
                if (correct && overlap) {
                    HY4_STEP(hy4_response_run(s,il,K,n),"priced correction");
                    HY4_STEP(ds4_gpu_flush_commands(),"submit before misses");
                }
                const bool narrow=overlap && g_hy4_lru.slabs && !g_hy4_lru.flat &&
                    !g_hy4_stream.retain && !g_hy4_stream.feed && !repair && n<=8 && !hy4_grouped(n);
                HY4_STEP(hy4_pool_plan(idx, il, ds4_gpu_tensor_contents(staged), m->hy4_source-1,
                                       repair ? g_hy4_stream.read : ds4_gpu_tensor_contents(selU),
                                       (size_t)n*K, g_hy4_lru.energy ? ds4_gpu_tensor_contents(wtsU) : NULL,
                                       narrow ? &streaming : NULL), "remap expert triples");
                if (ok && !streaming) {
                    if (hits) {
                        part=n>=8 && getenv("DS4_M1_DOWN_REDUCE") ? HY4_DOWN_ONLY : HY4_SUM_ONLY;
                        ++g_hy4_lru.finished;
                    }
                    g_hy4_stream.fill_ns+=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-begin;
                } else if (ok && repair) {
                    /* Logical IDs stay unchanged. Only the cold request
                     * list was remapped. Both phases use the same tiles. */
                    int hot=ds4_gpu_hy4_pack_rows(selU,n,K,g_hy4_lru.mask[il]);
                    HY4_STEP(hot>=0 && overlap && (!hot || g_hy4_stream.banks[il]), "resident and repair tiles");
                    phase=hot ? 1 : 2;
                } else if (ok && hy4_grouped(n)) {
                    const uint8_t *hits=overlap && g_hy4_lru.tile_mode==1 &&
                        !g_hy4_lru.shared.enabled && !g_hy4_lru.flat ? g_hy4_lru.ready : NULL;
                    if (hits && !through && g_hy4_lru.flow && hy4_grouped_form()==4) {
                        cursor.wave=hy4_flow_plan(g_hy4_lru.need,g_hy4_lru.slot,
                            ds4_gpu_tensor_contents(selU),n*K,g_hy4_lru.ready);
                        g_hy4_lru.flow_layers+=cursor.wave;
                    }
                    int hot=ok ? ds4_gpu_hy4_pack_rows(selU,n,K,hits) : -2;
                    HY4_STEP(hot>=-1, "pack expert tiles");
                    if (hot>=0) {
                        phase=hot ? 1 : 2;
                        g_hy4_lru.packed++;
                        g_hy4_lru.scheduled+=(uint64_t)n*K;
                        g_hy4_lru.early+=hot;
                    }
                } else if (ok && overlap && n<=8 && g_hy4_lru.split &&
                           !g_hy4_lru.shared.enabled) {
                    unsigned hot=ds4_gpu_hy4_split_gates(ds4_gpu_tensor_contents(selU),g_hy4_lru.ready,n*K);
                    if (hot) {
                        /* Fused down at eight rows needs every rank in the
                         * same dispatch. Those batches advance just the gates. */
                        phase=g_hy4_lru.split==2 && (n<8 || !getenv("DS4_M1_DOWN_REDUCE")) ? 5 : 3;
                        if (phase==5) g_hy4_lru.early_down+=hot;
                        if (hits) ++phase; /* run just the complement */
                        ++g_hy4_lru.splits;
                        g_hy4_lru.advanced+=hot;
                    }
                }
            } else {
                HY4_STEP(hy4_fill_experts(ds4_gpu_tensor_contents(staged), m->hy4_source-1, src, ds4_gpu_tensor_contents(selU),
                                         (size_t)n*K, HY4_STREAM_STRIDE, vm_kernel_page_size,
                                         g_hy4_stream.owner[idx], il+1), "selected expert copies");
                if (ok && hy4_grouped(n)) {
                    int hot=ds4_gpu_hy4_pack_rows(selU,n,K,NULL);
                    HY4_STEP(hot>=-1, "group published IDs");
                    if (hot==0) phase=2;
                }
            }
        }
        /* Phase 0 is ordinary execution. Phase 1 only writes the resident
         * outputs. Phase 2 finishes the rest and reduces in router order.
         * Phases 3/4 split just gate and up. Phases 5/6 also advance
         * the independent down products. Only the final sum waits. */
        /* Physical reads are gate, up, down. Direct writes never touch
         * neighbouring slots. An immutable rank list spans both consumers. */
        cursor.split=!cursor.wave && streaming && overlap && !through && !address &&
            (g_hy4_lru.pipeline & (n<=8 ? 1u : 2u)) &&
            (phase || (!hy4_grouped(n) && hy4_grouped_form()==4));
        if (streaming && n<=8 && overlap && !through && !cursor.wave && !cursor.split && g_hy4_lru.stage &&
            !g_hy4_stream.retain && !((src[0]|src[1]|src[2])&15u))
            cursor.stage=ds4_gpu_tensor_contents(g_hy4_lru.stage);
        cursor.defer=g_hy4_deferred.enabled && streaming && overlap && !through &&
            il && g_hy4_lru.slabs && !g_hy4_stream.feed && n<=8 && !cursor.wave && !cursor.split &&
            !g_hy4_lru.chains && !g_hy4_stream.retain && !cursor.stage;
        for (;;) {
            if (cursor.wave) {
                phase=2-(cursor.wave&1);
                part=cursor.wave<3 ? HY4_GATES_ONLY : HY4_DOWN_ONLY;
            }
            if (streaming && (cursor.wave || !(phase&1))) {
                if (hy4_has_pool())
                    HY4_STEP(hy4_pool_fill(idx,il,ds4_gpu_tensor_contents(staged),m->hy4_source-1,
                                            src,&cursor,false),"load missing expert triples");
                if (ok && cursor.packed) {
                    HY4_STEP(ds4_gpu_hy4_unpack_reads(staged,slots[0],g_hy4_lru.stage,
                             g_hy4_refill.move,cursor.packed),"place aligned expert reads");
                    g_hy4_refill.sectors+=cursor.packed;
                }
                if (ok && cursor.split) {
                    part=HY4_GATES_ONLY;
                    ++g_hy4_lru.streams;
                    g_hy4_lru.under+=3*cursor.runs-cursor.issued+__builtin_popcount(g_hy4_io.used);
                }
                g_hy4_stream.fill_ns += clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-begin;
                if (!overlap) HY4_STEP(ds4_gpu_begin_commands(), "resume after expert copies");
            }
            if (!cursor.wave && part!=HY4_GATES_ONLY && (phase&1) && streaming && g_hy4_lru.prime)
                HY4_STEP(hy4_pool_fill(idx,il,ds4_gpu_tensor_contents(staged),m->hy4_source-1,
                                       src,&cursor,true),"start expert reads");
            ds4_gpu_tensor *operand=staged;
            if (repair) {
                const bool warm=phase==1;
                count=warm ? g_hy4_stream.width[il] : NE;
                address=warm ? g_hy4_stream.slot_of[il] : g_hy4_lru.slot;
                slots=g_hy4_stream.slot[il];
                if (warm) {
                    operand=g_hy4_stream.banks[il];
                    for (unsigned b=0;b<3;b++) offsets[b]=(uint64_t)b*count*HY4_STREAM_STRIDE;
                    slots=offsets;
                }
            }
            HY4_STEP(ds4_gpu_hy4_lt12_moe_rows_tensor(s->acc, operand, address, phase|part, s->rin, selU, wtsU, s->xe12, s->xo12, s->mid12, s->outs12, m->map, m->size,
                                                      staged ? slots[0] : l->ffn_gate_exps->abs_offset,
                                                      staged ? slots[1] : l->ffn_up_exps->abs_offset,
                                                      staged ? slots[2] : l->ffn_down_exps->abs_offset,
                                                      count, K, n, LAT, FFX, g_hy4.swiglu_clamp[il]), "spec LT12 experts");
            if (!ok || (!(phase&1) && part!=HY4_GATES_ONLY)) break;
            HY4_STEP(ds4_gpu_flush_commands(), "issue independent expert projections");
            if (cursor.wave) ++cursor.wave;
            else if (part==HY4_GATES_ONLY) {
                cursor.split=false;
                part=HY4_DOWN_ONLY;
            } else {
                ++phase;
                part=0;
                continue;
            }
            begin=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        }
        if (streaming && (g_hy4_lru.chains || (g_hy4_lru.live && g_hy4_lru.left==1))) {
            hy4_moves *v=&g_hy4_lru.compact;
            v->pitch4=(slots[1]-slots[0])/16;
            if (g_hy4_lru.chains)
                HY4_STEP(ds4_gpu_hy4_settle(staged,slots[0],v,g_hy4_lru.chains),"retain cold experts");
            if (ok) for (unsigned j=0;j<v->keep;j++) {
                unsigned key=il*HY4_SLOTS+g_hy4_lru.expert[j];
                g_hy4_lru.bank[idx].key[j]=key+1;
                g_hy4_lru.index[key]=j;
            }
            g_hy4_lru.chains=0;
        }
        /* Even a failed or aborted Metal submission owns its outstanding
         * reads until the slot has retired. No cache tag was published. */
        if (!ok && g_hy4_io.used && !g_hy4_deferred.il) hy4_drain(&g_hy4_io,false);
        if (correct) {
            if (!overlap) HY4_STEP(hy4_response_run(s,il,K,n),"priced correction");
            HY4_STEP(ds4_gpu_add_tensor(s->acc,s->acc,s->kqv,n*LAT),"add correction");
            g_hy4_response.rows+=n;
            ++g_hy4_response.passes;
        }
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
    HY4_STEP(hy4_mm_n(s->rup, m, l->hy4_ffn_routed_up, LAT, E, s->acc, n), "spec routed up");
    if (!overlap) HY4_STEP(hy4_shared_branch(s,l,il,n,false), "shared branch");
    if (defer) return ok;   /* bit 8: the trunk's fused norm + expand takes rup + sh */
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
                if (L <= 0 || L >= (int)g_hy4.n_trunk || g_hy4.ple_at[(uint32_t)L]) { fprintf(stderr, "hy4 drop: layer %d refused (out of range or an n-gram layer)\n", L); continue; }
                d[L] = true; nd++;
            }
            fprintf(stderr, "hy4 drop: %u trunk layers skipped (%s)\n", nd, v);
        }
    }
    return il < DS4_MAX_LAYER && d[il];
}
/* The second pass reuses the same primitive, with unfused arithmetic.
 * The output head takes HC coefficients instead of the two HC banks. */
static bool hy4_hc(hy4_spec_ctx *s, uint32_t n, ds4_gpu_tensor *dst,
                   ds4_gpu_tensor *split, const ds4_gpu_tensor *src,
                   const ds4_tensor *fn, const ds4_tensor *scale, const ds4_tensor *base,
                   const ds4_tensor *gamma, bool post, bool fuse) {
    const ds4_model *m=s->m;
    const uint32_t E=DS4_N_EMBD, HC=DS4_N_HC, width=post ? 2*HC : HC;
    const uint32_t flags=fuse && n<=8 ? hy4_glue_fuse() : 0;
    if (fuse && hy4_hc_fuse2())
        return ds4_gpu_hy4_hc_pre2_tensor(dst,split,src,m->map,m->size,fn->abs_offset,scale->abs_offset,
                base->abs_offset,gamma->abs_offset,E,HC,post,DS4_RMS_EPS,DS4_HC_EPS,g_hy4.hc_magnitude,DS4_RMS_EPS,n);
    if (flags & 4u) {
        g_hy4_glue_pre4++;
        return ds4_gpu_hy4_hc_pre4_tensor(dst,split,src,m->map,m->size,fn->abs_offset,scale->abs_offset,
                base->abs_offset,gamma->abs_offset,E,HC,post,DS4_RMS_EPS,DS4_HC_EPS,g_hy4.hc_magnitude,DS4_RMS_EPS,n);
    }
    if (flags & 1u) {
        g_hy4_glue_pre3++;
        return ds4_gpu_hy4_hc_pre3_tensor(dst,split,s->cur,src,m->map,m->size,fn->abs_offset,scale->abs_offset,
                base->abs_offset,gamma->abs_offset,E,HC,post,DS4_RMS_EPS,DS4_HC_EPS,g_hy4.hc_magnitude,DS4_RMS_EPS,n);
    }
    return ds4_gpu_rms_norm_plain_rows_tensor(s->flat,src,HC*E,n,DS4_RMS_EPS)
        && hy4_mm_n(s->mix,m,fn,HC*E,width,s->flat,n)
        && ds4_gpu_hy4_hc_split_rows_tensor(split,s->mix,m->map,m->size,scale->abs_offset,base->abs_offset,
                                           HC,DS4_HC_EPS,g_hy4.hc_magnitude,post,width,n)
        && ds4_gpu_hy4_hc_wsum_rows_tensor(s->cur,src,split,E,HC,n)
        && ds4_gpu_rms_norm_weight_rows_tensor(dst,s->cur,m->map,m->size,gamma->abs_offset,E,n,DS4_RMS_EPS);
}
/* Optional prefix-only FFN ablation. All queries write the ordinary KV.
 * Decode never skips rows. Within a conversation the boundary does not
 * advance across a cached row, including already generated tokens. */
static struct {
    uint32_t layers, cut;
    uint64_t skipped;
} g_hy4_prefix;

/* The GPU consumes one disjoint engram slab at each PLE layer. Submit
 * preceding work without waiting and fill just that slab before binding it. */
static bool hy4_late_inputs(const hy4_spec_ctx *s) {
    return g_hy4_ng.late && g_hy4_stream.feed && s->erows_direct && !g_recur.depth && !g_loop.state;
}

static bool hy4s_layers(hy4_spec_ctx *s, uint32_t p0, uint32_t n, uint32_t first, uint32_t last) {
    ds4_model *m = s->m;
    const ds4_weights *w = s->w;
    const uint32_t E = DS4_N_EMBD, HC = DS4_N_HC, NL = g_hy4.n_trunk,
                   PLEW = DS4_N_PLE_HEADS * DS4_N_PLE_HEAD_DIM, C = s->C;
    bool ok = true;
    for (uint32_t il = first; ok && il < last; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        const bool win = g_hy4.window[il], idx = g_hy4.indexed[il] && !win;
        if (hy4_drop_layer(il)) continue;
        if (g_hy4.ple_at[il]) {
            const unsigned e=g_hy4.ple_at[il]-1;
            if (hy4_late_inputs(s)) {
                if (il>first) HY4_STEP(ds4_gpu_flush_commands(),"issue trunk before n-gram gather");
                uint64_t start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                HY4_STEP(hy4_ng_gather(m,s->toks,p0,n,s->rb,C,e,e+1),"deferred n-gram rows");
                g_hy4_ng.late_ns+=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
                g_hy4_ng.delayed+=n;
            }
            const uint32_t width=(HC+1)*E;
            ds4_gpu_tensor *era=HY4S_VIEW(s,s->erows,(uint64_t)e*C*PLEW*4,(uint64_t)n*PLEW*4);
            ds4_gpu_tensor *vs=HY4S_VIEW(s,s->ekv,(uint64_t)HC*E*4,((uint64_t)(n-1)*width+E)*4);
            HY4_STEP(era && vs,"spec n-gram views");
            HY4_STEP(hy4_mm_n(s->ekv,m,l->engram_kv,PLEW,width,era,n),"spec n-gram kv");
            HY4_STEP(ds4_gpu_hy4_add_bcast_rows_tensor(s->ekv,s->ekv,s->ebias[e],width,n),"spec n-gram bias");
            HY4_STEP(ds4_gpu_hy4_rms_norm_weight_strided_tensor(s->evnr,vs,m->map,m->size,
                l->hy4_engram_pre_gamma->abs_offset,E,n,width,E,0,1.1920929e-07f),"spec n-gram value norm");
            HY4_STEP(ds4_gpu_hy4_engram_mix_rows_tensor(s->x,s->ekv,s->evnr,m->map,m->size,
                l->hy4_engram_gate->abs_offset,l->hy4_engram_hc_scale->abs_offset,HC,E,n,1.1920929e-07f),"spec n-gram mix");
        }
        HY4_STEP(hy4_hc(s,n,s->nrm,s->sp,s->x,l->hc_attn_fn,l->hc_attn_scale,
                        l->hc_attn_base,l->attn_norm,true,true), "spec attn HC pre");
        const bool fuse=(hy4_glue_fuse()&8u)!=0;
        HY4_STEP(hy4s_attention(s,il,p0,n,win,idx,fuse ? HY4_FUSE_POST : HY4_FULL),"spec trunk attention");
        if (fuse) {
            HY4_STEP((g_hy4_glue_normexp++, ds4_gpu_hy4_norm_expand_rows_tensor(s->x1, s->ao, NULL, s->x, s->sp, m->map, m->size, l->hy4_post_attn_norm->abs_offset,
                                                                               E, HC, DS4_RMS_EPS, n) != 0), "spec attn post norm + expand (fused)");
        } else HY4_STEP(ds4_gpu_hy4_hc_expand_rows_tensor(s->x1, s->aout, s->x, s->sp, E, HC, n), "spec attn expand");
        uint32_t skip=0;
        ds4_gpu_tensor *src=s->x1,*dst=s->x;
        if (g_hy4_stream.feed && il+g_hy4_prefix.layers>=NL && p0<g_hy4_prefix.cut) {
            const uint64_t pitch=(uint64_t)E*HC*sizeof(float);
            skip=g_hy4_prefix.cut-p0;
            if (skip>n) skip=n;
            HY4_STEP(ds4_gpu_tensor_copy_compute(dst,0,src,0,skip*pitch),"prefix residual");
            g_hy4_prefix.skipped+=skip;
            if (skip<n) {
                src=HY4S_VIEW(s,src,skip*pitch,(n-skip)*pitch);
                dst=HY4S_VIEW(s,dst,skip*pitch,(n-skip)*pitch);
                HY4_STEP(src && dst,"prefix FFN suffix");
            }
        }
        const uint32_t rows=n-skip;
        if (rows) {
            HY4_STEP(hy4_hc(s,rows,s->nrm,s->sp,src,l->hc_ffn_fn,l->hc_ffn_scale,
                            l->hc_ffn_base,l->ffn_norm,true,true),"spec ffn HC pre");
            HY4_STEP(hy4s_ffn(s,il,p0+skip,rows,fuse),"spec trunk ffn");
            if (fuse) {
                const bool dense=il<g_ds4_shape.n_leading_dense;
                const bool shared=il<=41 && g_causal.limit[il]<0;
                HY4_STEP((g_hy4_glue_normexp++, ds4_gpu_hy4_norm_expand_rows_tensor(
                    dst,dense ? s->dd : shared ? s->sh : s->rup,dense || shared ? NULL : s->sh,
                    src,s->sp,m->map,m->size,l->hy4_post_ffw_norm->abs_offset,E,HC,DS4_RMS_EPS,rows)!=0),
                    "spec ffn post norm + expand (fused)");
            } else HY4_STEP(ds4_gpu_hy4_hc_expand_rows_tensor(dst,s->fo,src,s->sp,E,HC,rows),"spec ffn expand");
        }
        /* HY4_FLUSH_LAYERS=F (llms 12-08, off): commit the pass every F layers (ds4_gpu_flush_commands: no wait) so the GPU runs while the CPU encodes the rest */
        if (hy4_flush_layers() && (il + 1u) % hy4_flush_layers() == 0 && il + 1u < NL) HY4_STEP(ds4_gpu_flush_commands() != 0, "spec flush");
    }
    return ok;
}

static bool hy4s_head_state(hy4_spec_ctx *s,uint32_t n,ds4_gpu_tensor *dst) {
    const ds4_weights *w=s->w;
    return hy4_hc(s,n,dst,s->sp,s->x,w->output_hc_fn,w->output_hc_scale,
                  w->output_hc_base,w->output_norm,false,true);
}

/* Each committed, drafted or rolled-back row traverses the same virtual
 * layers. In blend mode stock and recurrent share the first 36 layers.
 * Keep hnext of the one-pass adapter for MTP. Only the target projection
 * sees the contrast. */
static bool hy4s_recur_pass(hy4_spec_ctx *s,uint32_t p0,uint32_t n,
                            unsigned first,unsigned last,unsigned lane,bool maps) {
    if(lane<RECUR_LANES) hy4_recur_bind(s,lane,first,last);
    g_recur.skip_maps=!maps;
    g_causal.lane=lane<RECUR_LANES ? lane+1 : 0;
    bool ok=hy4s_layers(s,p0,n,first,last);
    g_causal.lane=0;
    g_recur.skip_maps=false;
    if(lane<RECUR_LANES) hy4_recur_bind(s,lane,first,last);
    return ok;
}
static bool hy4s_recur(hy4_spec_ctx *s,uint32_t p0,uint32_t n,bool need) {
    const uint64_t raw=(uint64_t)n*49152;
    ds4_gpu_tensor *core=s->x;
    const bool mix=g_recur.blend;
    bool ok=true;
    g_recur.chunks++;
    HY4_STEP(hy4s_layers(s,p0,n,0,ONCE_FIRST),"recur prefix");
    HY4_STEP(ds4_gpu_tensor_copy_compute(g_recur.anchor,0,s->x,0,raw),"recur anchor");
    HY4_STEP(hy4s_recur_pass(s,p0,n,ONCE_FIRST,RECUR_END,RECUR_LANES,false),"recur stock core");
    if(mix) {
        /* The join buffer is dead before the first recurrent entry.
         * Run the stock exit in it, leaving the core in place. */
        s->x=g_recur.pair;
        HY4_STEP(ds4_gpu_tensor_copy_compute(s->x,0,core,0,raw),"stock exit input");
        HY4_STEP(hy4s_recur_pass(s,p0,n,RECUR_END,RECUR_EXIT,RECUR_LANES,false),"stock exit");
        if(need) HY4_STEP(hy4s_head_state(s,n,g_recur.base),"stock norm");
        s->x=core;
    }
    for(unsigned pass=1;ok && pass<g_recur.depth;pass++){
        HY4_STEP(ds4_gpu_hy4_recur_entry(s->x,g_recur.anchor,g_recur.weights,g_recur.pair,
                 g_recur.scale,g_recur.mid,n,g_recur.erase),"recurrent entry");
        HY4_STEP(hy4s_recur_pass(s,p0,n,ONCE_FIRST,RECUR_END,pass-1,!mix),"repeat core");
        if(ok){g_recur.entered++;g_recur.rows+=n;}
    }
    HY4_STEP(hy4s_recur_pass(s,p0,n,RECUR_END,RECUR_EXIT,mix?0:RECUR_LANES,!mix),"repeat exit");
    if(mix){
        /* After the last join, keep the loop head in pair. The adapted
         * path can now consume the anchor in place. Always restore x.
         * Only hnext survives into MTP. The mixed logits use dead core. */
        if(need) HY4_STEP(hy4s_head_state(s,n,g_recur.pair),"recurrent norm");
        s->x=g_recur.anchor;
        HY4_STEP(hy4s_recur_pass(s,p0,n,ONCE_FIRST,RECUR_EXIT,RECUR_HEAD,true),"adapted path");
    }
    if (need || s->verify>1) HY4_STEP(hy4s_head_state(s,n,s->hnext),"target norm");
    s->x=core;
    if(mix && need){
        HY4_STEP(ds4_gpu_hy4_recur_mix(core,g_recur.base,g_recur.pair,s->hnext,n,g_recur.gain),
                 "combine before projection");
        if(ok)g_recur.heads++;
    }
    return ok;
}

/* Input IDs already live in the host token ring unless the next draft
 * was launched ahead. The latter path keeps the GPU table. Host writes
 * happen at the same boundaries as the old token-ID uploads. */
static bool hy4_embedding(hy4_spec_ctx *s, uint32_t p, uint32_t n, unsigned row) {
    if (!n) return true;
    const unsigned width=DS4_N_EMBD, vocab=DS4_N_VOCAB;
    if (!g_hy4_host.embedding)
        return (s->ids_gpu || ds4_gpu_tensor_write(s->ids,0,s->toks+p,(uint64_t)n*4)) &&
            ds4_gpu_glm53_embedding_bf16(s->emb,s->m->map,s->m->size,s->w->token_embd->abs_offset,
                                        s->ids,n,width,vocab);
    uint32_t *out=ds4_gpu_tensor_contents(s->emb);
    if (!out || s->ids_gpu) return false;
    out+=(uint64_t)row*width;
    for (uint32_t j=0;j<n;j++,out+=width) {
        const uint32_t id=(uint32_t)s->toks[p+j];
        if (id>=vocab) return false;
        const uint16_t *in=g_hy4_host.embedding+(uint64_t)id*width;
        for (unsigned k=0;k<width;k++) out[k]=(uint32_t)in[k]<<16;
    }
    return true;
}

/* The draft sees row q+i before it can predict q+i+1. The verifier
 * always consumes q+i, including a draw rejected by the chain rule.
 * This is independent storage from every MTP input and output. */
static bool hy4_input_rows(hy4_spec_ctx *s,unsigned p,unsigned begin,unsigned end,bool parallel) {
    if (begin>end || end>s->C) return false;
    if (begin==end) return true;
    uint64_t start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    float *dest=s->rb+(uint64_t)begin*DS4_N_PLE_HEADS*DS4_N_PLE_HEAD_DIM;
    bool ok=hy4_ng_gather(s->m,s->toks,p+begin,end-begin,dest,s->C,0,g_hy4.n_ple_layers);
    uint64_t ns=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
    if (parallel) {
        g_hy4_ng.concurrent+=end-begin;
        g_hy4_ng.gather_ns+=ns;
    } else g_hy4_ng.residual_ns+=ns;
    return ok;
}

static bool hy4s_inputs(hy4_spec_ctx *s, uint32_t p0, uint32_t n,unsigned ready) {
    const uint32_t E = DS4_N_EMBD, HC = DS4_N_HC, NPLE = g_hy4.n_ple_layers,
                   PLEW = DS4_N_PLE_HEADS * DS4_N_PLE_HEAD_DIM, C = s->C;
    bool ok = true;
    if (!ready) hy4_ngc_poll_switch();
    hy4_u8pf_poll_switch();
    if (!hy4_late_inputs(s)) HY4_STEP(hy4_input_rows(s,p0,ready,n,false),"spec n-gram rows");
    if (!s->erows_direct) for (unsigned e=0;ok && e<NPLE;e++) {
        uint64_t off=(uint64_t)e*C*PLEW;
        HY4_STEP(ds4_gpu_tensor_write(s->erows,off*4,s->rb+off,(uint64_t)n*PLEW*4), "spec n-gram upload");
    }
    /* Each completed serial step expanded its input in the final slot.
     * The GPU-only path and prefill still own the whole span here. */
    const unsigned have=g_hy4_host.embedding ? ready : 0;
    HY4_STEP(hy4_embedding(s,p0+have,n-have,have),"spec embedding");
    HY4_STEP(ds4_gpu_repeat_hc_rows_tensor(s->x, s->emb, n, E, HC), "spec repeat");
    return ok;
}

static bool hy4s_trunk(hy4_spec_ctx *s, uint32_t p0, uint32_t n, bool all_logits, uint32_t first, unsigned ready) {
    ds4_model *m=s->m;
    const ds4_weights *w=s->w;
    const uint32_t E=DS4_N_EMBD,HC=DS4_N_HC,V=DS4_N_VOCAB,NL=g_hy4.n_trunk;
    bool ok=first || hy4s_inputs(s,p0,n,ready);
    const bool need=all_logits || !g_hy4_skip_head;
    if(g_recur.depth) {
        HY4_STEP(hy4s_recur(s,p0,n,need),"recurrent stack");
    } else {
        HY4_STEP(hy4s_layers(s,p0,n,first,NL),"trunk stack");
    }
    /* HY4_LOOP_FILE: the gated second pass over a .. NL-1 (above g_loop); the non-fused glue path, the first pass's cache */
    if (ok && !g_recur.depth && g_loop.state) {
        g_loop.passes++;
        for (uint32_t il = g_loop.a; ok && il <= g_loop.b; il++) {
            const ds4_layer_weights *l = &w->layer[il];
            const bool win = g_hy4.window[il], idx = g_hy4.indexed[il] && !win;
            HY4_STEP(hy4_hc(s,n,s->nrm,s->sp,s->x,l->hc_attn_fn,l->hc_attn_scale,
                            l->hc_attn_base,l->attn_norm,true,false), "loop attn HC pre");
            HY4_STEP(hy4s_attention(s,il,p0,n,win,idx,HY4_REUSE_KV),"loop attention");
            HY4_STEP(ds4_gpu_hy4_mul_bcast_rows_tensor(s->aout, s->aout, g_loop.ga[il], E, n), "loop attn gate");
            HY4_STEP(ds4_gpu_hy4_hc_expand_rows_tensor(s->x1, s->aout, s->x, s->sp, E, HC, n), "loop attn expand");
            HY4_STEP(hy4_hc(s,n,s->nrm,s->sp,s->x1,l->hc_ffn_fn,l->hc_ffn_scale,
                            l->hc_ffn_base,l->ffn_norm,true,false), "loop ffn HC pre");
            g_causal.lane=1;
            HY4_STEP(hy4s_ffn(s, il, p0, n, false), "loop ffn");
            g_causal.lane=0;
            HY4_STEP(ds4_gpu_hy4_mul_bcast_rows_tensor(s->fo, s->fo, g_loop.gf[il], E, n), "loop ffn gate");
            HY4_STEP(ds4_gpu_hy4_hc_expand_rows_tensor(s->x, s->fo, s->x1, s->sp, E, HC, n), "loop ffn expand");
        }
    }
    if (!g_recur.depth && (need || s->verify>1)) HY4_STEP(hy4s_head_state(s,n,s->hnext),"head norm");
    ds4_gpu_tensor *head=g_recur.blend && need ? s->x : s->hnext;
    if (all_logits) {
        HY4_STEP(hy4_mm_n(s->logits, m, w->output, E, V, head, n), "spec head product");
    } else if (g_hy4_skip_head) {
        g_hy4_head_skips++;
    } else {
        ds4_gpu_tensor *hl = HY4S_VIEW(s, head, (uint64_t)(n - 1) * E * 4, (uint64_t)E * 4);
        HY4_STEP(hl != NULL, "spec head row view");
        HY4_STEP(hy4_mm_n(s->logits, m, w->output, E, V, hl, 1), "spec head product (last row)");
    }
    return ok;
}

/* Input to hnorm is consumed before the draft writes its next state.
 * All causal choices are explicit, including catch-up after rejection. */
typedef enum { DRAFT_FEED, DRAFT_FEED_SHARED, DRAFT_CATCHUP, DRAFT_FIRST, DRAFT_MORE } hy4_draft_source;
static bool hy4s_mtp(hy4_spec_ctx *s, uint32_t p0, uint32_t n, hy4_draft_source src, unsigned row) {
    const bool want_logits=src==DRAFT_FIRST || src==DRAFT_MORE;
    ds4_model *m = s->m;
    const ds4_weights *w = s->w;
    const uint32_t E = DS4_N_EMBD, V = DS4_N_VOCAB, NL = g_hy4.n_trunk;
    const ds4_layer_weights *l = &w->layer[NL];
    g_hy4_host.mtp_rows += n;
    bool ok = true;
    ds4_gpu_tensor *state=s->mhin;
    if (s->direct_state) {
        if (src==DRAFT_MORE) state=s->mhout;
        if (src==DRAFT_CATCHUP) state=s->hnext;
        if (src==DRAFT_FIRST && s->next_row)
            state=HY4S_VIEW(s,s->mhin,(uint64_t)s->next_row*E*4,(uint64_t)E*4);
        HY4_STEP(state!=NULL,"mtp predecessor");
    }
    /* Catch-up reads 1..j. The joined first step writes only row 0,
     * and its completion precedes the first overwrite of row 1. */
    if (src!=DRAFT_CATCHUP && src!=DRAFT_FEED_SHARED)
        HY4_STEP(hy4_embedding(s,p0,n,row),"mtp embedding");
    ds4_gpu_tensor *input=row ? HY4S_VIEW(s,s->emb,(uint64_t)row*E*4,(uint64_t)n*E*4) : s->emb;
    HY4_STEP(input!=NULL,"mtp input row");
    /* eh_proj consumes [embedding | carried state] per row. Normalize
     * directly into its two slices, including the one-row draft. */
    HY4_STEP(ds4_gpu_hy4_mtp_norm_tensor(s->mcat,input,state,m->map,m->size,
        l->nextn_enorm->abs_offset,l->nextn_hnorm->abs_offset,E,n,DS4_RMS_EPS), "mtp input norms");
    HY4_STEP(hy4_mm_n(s->mx, m, l->nextn_eh_proj, 2u * E, E, s->mcat, n), "mtp eh_proj");
    HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->nrm, s->mx, m->map, m->size, l->attn_norm->abs_offset, E, n, DS4_RMS_EPS), "mtp attn norm");
    /* HY4_MTP_KONLY (llms 12-08, apply_mtpkonly.py; ON by default since hy4_dsmtpk_job: tokens, drafts and acceptances identical on two prompts, the prompt
     * x0.882, the catch-up x0.302; HY4_MTP_KONLY=0 restores the whole block): a pass that wants no logits (prompt feeds, catch-ups) writes only the draft
     * block's caches and returns; no later step reads its rows' outputs (the next draft's state is the trunk's), so the drafts are unchanged */
    static int konly_env = -1;
    if (konly_env < 0) { const char *v = getenv("HY4_MTP_KONLY"); konly_env = v ? atoi(v) != 0 : 1; if (konly_env) HY4_DETAIL("hy4 mtp: cache-only passes where no logits are wanted\n"); }
    const bool konly = konly_env != 0 && !want_logits;
    HY4_STEP(hy4s_attention(s, NL, p0, n, false, true, konly ? HY4_WRITE_KV : HY4_FULL), "mtp attention");
    if (konly) return ok;
    if (hy4_glue_fuse() & 2u) HY4_STEP((g_hy4_glue_addnorm++, ds4_gpu_hy4_add_rms_norm_weight_rows_tensor(s->nrm, s->mx, s->mx, s->aout, m->map, m->size,
                                                     l->ffn_norm->abs_offset, E, n, DS4_RMS_EPS) != 0), "mtp attn residual, ffn norm (fused)");
    else {
    HY4_STEP(ds4_gpu_add_tensor(s->mx, s->mx, s->aout, n * E), "mtp attn residual");
    HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->nrm, s->mx, m->map, m->size, l->ffn_norm->abs_offset, E, n, DS4_RMS_EPS), "mtp ffn norm");
    }
    HY4_STEP(hy4s_ffn(s, NL, p0, n, false), "mtp ffn");
    if (hy4_glue_fuse() & 2u) HY4_STEP((g_hy4_glue_addnorm++, ds4_gpu_hy4_add_rms_norm_weight_rows_tensor(s->mhout, s->mx, s->mx, s->fo, m->map, m->size,
                                                     l->nextn_shared_head_norm->abs_offset, E, n, DS4_RMS_EPS) != 0), "mtp ffn residual, head norm (fused)");
    else {
    HY4_STEP(ds4_gpu_add_tensor(s->mx, s->mx, s->fo, n * E), "mtp ffn residual");
    HY4_STEP(ds4_gpu_rms_norm_weight_rows_tensor(s->mhout, s->mx, m->map, m->size, l->nextn_shared_head_norm->abs_offset, E, n, DS4_RMS_EPS), "mtp head norm");
    }
    if (want_logits && s->dh_map && !s->dh_w) {
        HY4_STEP(ds4_gpu_hy4_q4u4_tensor(s->logits, s->mhout, m->map, m->size, w->output->abs_offset,
                 E, V, n, 0, s->dh_k, s->dh_q4), "mtp short head");
    } else if (want_logits && s->dh_map) HY4_STEP(ds4_gpu_hy4_q8_buf_rows_tensor(s->logits, s->mhout, s->dh_w, E, s->dh_k, n) != 0, "mtp draft head (shortlist)");
    else if (want_logits) HY4_STEP(hy4_mm_n(s->logits, m, w->output, E, V, s->mhout, n), "mtp head product");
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
/* Both paths select the first index in a tie. */
static uint32_t hy4s_argmax_scalar(const float *v, uint32_t n) {
    uint32_t b = 0;
    for (uint32_t i = 1; i < n; i++) if (v[i] > v[b]) b = i;
    return b;
}
/* The support belongs to one worker and is consumed before the next
 * distribution is formed. Both point drafts and stochastic drafts use
 * exactly the same target cut, normalization and residual sampler. */
static uint64_t g_hy4_rng, g_hy4_sampled;
static uint32_t hy4s_argmax(const float *,uint32_t);
static double hy4s_uniform(void) {
    if (!g_hy4_rng) {
        const char *v=getenv("HY4_SEED");
        g_hy4_rng=((v && *v ? strtoull(v,NULL,10) : 1ull)*0x9E3779B97F4A7C15ull)|1ull;
    }
    g_hy4_rng^=g_hy4_rng<<13; g_hy4_rng^=g_hy4_rng>>7; g_hy4_rng^=g_hy4_rng<<17;
    return (double)(g_hy4_rng>>11)*0x1p-53;
}
static bool hy4_spec_sample_on(void) {
    const char *v=getenv("HY4_SPEC_SAMPLE");
    return !v || !*v || atoi(v)!=0;
}
static struct {
    uint32_t *id;
    double *p;
    float *logits;
    uint32_t n;
    double top, peak;
    bool drawn[16];
    double mx[16], z[16], q[16];
} g_draw;

static double hy4_target(const float *l,uint32_t n,double temp,double minp,uint32_t d) {
    const uint32_t am=hy4s_argmax(l,n);
    const double mx=l[am], cut=minp>0 ? log(minp) : -1e300;
    double sum=0.0,pd=0.0;
    unsigned k=0;
    for (unsigned i=0;i<n;i++) {
        double x=l[i]-mx;
        if (x<cut) continue;
        double p=exp(x/temp);
        if (!p) continue;
        if (i==d) pd=p;
        g_draw.id[k]=i; g_draw.p[k++]=p;
        sum+=p;
    }
    if (!k) {
        g_draw.id[0]=am; g_draw.p[0]=1;
        sum=1; pd=d==am; k=1;
    }
    g_draw.n=k;
    g_draw.top=sum; g_draw.peak=mx;
    return pd/sum;
}

static uint32_t hy4_draw(void) {
    double u=hy4s_uniform()*g_draw.top, acc=0;
    for (unsigned i=0;i<g_draw.n;i++) {
        acc+=g_draw.p[i];
        if (u<acc) return g_draw.id[i];
    }
    return g_draw.id[g_draw.n-1];
}

static uint32_t hy4s_sample(const float *l,uint32_t n,double temp,double minp) {
    hy4_target(l,n,temp,minp,n);
    return hy4_draw();
}

/* HY4_SPEC_QLOG=1 (llms 12-10 17:1x, work/20261210_jit/hy4_dsqlog_job.py; off unless set; changes no token): THE PRICE OF A STOCHASTIC DRAFT UNDER SAMPLING.
 * At the default (0.9) a pass yields 2.99 tokens against greedy's 4.36: the greedy draft d is a point mass, so a drafted row is accepted with p_T(d), and no
 * lossless rule does better with a point mass. A draft drawn from the draft head's own law q is accepted with 1 - TV(p_T, q) (Leviathan / Chen). This log keeps
 * each draft step's shortlist logits and, at every drafted row the sampled verify reads, computes p_T(d) and 1 - TV(p_T, q_tau) for tau 0.6 / 0.8 / 1.0 / 1.2,
 * with q over the whole shortlist ('full') and with q cut at 0.05 of its top ('cut'); p_T is the serve's sampler law (min-p cut, then temperature). Per pass it
 * sums the expected accepted run sum_i prod_{j<=i} a_j for each law -- for p_T(d) that is EXACTLY the expectation of today's rule on the rows verified, so its
 * mean must meet the realized accepted run (the log's canary); for q it is an estimate on the greedy draft's states. One line at exit: 'hy4 qlog: ...'. */
static int hy4_ql_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("HY4_SPEC_QLOG"); v = e && atoi(e) != 0; } return v; }
static double g_ql_rows, g_ql_rows0, g_ql_pd, g_ql_pd0, g_ql_al[8], g_ql_al0[8], g_ql_passes, g_ql_ehot, g_ql_eq[8], g_ql_real;
static const double g_ql_tau[4] = { 0.6, 0.8, 1.0, 1.2 };
static void hy4_ql_report(void) {
    if (!(g_ql_passes > 0)) { fprintf(stderr, "hy4 qlog: 0 sampled passes with drafts\n"); return; }
    fprintf(stderr, "hy4 qlog: passes %.0f rows %.0f (first rows %.0f); realized accepted a pass %.4f, today's rule expected %.4f; p_T(d) all %.4f first %.4f", g_ql_passes, g_ql_rows, g_ql_rows0,
            g_ql_real / g_ql_passes, g_ql_ehot / g_ql_passes, g_ql_pd / g_ql_rows, g_ql_pd0 / g_ql_rows0);
    for (int v = 0; v < 8; v++) fprintf(stderr, "; %s tau %.1f: 1-TV all %.4f first %.4f, run %.4f", v < 4 ? "full" : "cut", g_ql_tau[v & 3], g_ql_al[v] / g_ql_rows, g_ql_al0[v] / g_ql_rows0, g_ql_eq[v] / g_ql_passes);
    fprintf(stderr, "\n");
}
static void hy4_ql_pass(const hy4_spec_ctx *s, const float *hb, uint32_t V, uint32_t k, uint32_t q, double temp, double minp, uint32_t real_j) {
    if (!k) return;
    const uint32_t VV = s->dh_map ? s->dh_k : V;
    const double qcut=log(0.05);
    double chot = 1.0, ehot = 0.0, cq[8], eq[8];
    for (int v = 0; v < 8; v++) { cq[v] = 1.0; eq[v] = 0.0; }
    for (uint32_t j = 0; j < k; j++) {
        const float *r = hb + (uint64_t)j * V; const float *qr = g_draw.logits + (uint64_t)j * VV; const int32_t d = s->toks[q + j + 1];
        const double pd=hy4_target(r,V,temp,minp,(unsigned)d);
        const unsigned np=g_draw.n;
        float qmf = qr[0]; for (uint32_t i = 1; i < VV; i++) if (qr[i] > qmf) qmf = qr[i];
        double al[8];
        for (int t = 0; t < 4; t++) {
            const double tau = g_ql_tau[t]; double Zf = 0.0, Zc = 0.0;
            for (uint32_t i = 0; i < VV; i++) { const double x = (double)qr[i] - qmf; const double e = exp(x / tau); Zf += e; if (x >= qcut) Zc += e; }
            double dF = 0.0, dC = 0.0, sF = 0.0, sC = 0.0;
            for (uint32_t m = 0; m < np; m++) {
                const uint32_t x = g_draw.id[m]; const int32_t ki = s->dh_map ? s->dh_inv[x] : (int32_t)x;
                double qf = 0.0, qc = 0.0;
                if (ki >= 0) { const double xx = (double)qr[ki] - qmf; const double e = exp(xx / tau); qf = e / Zf; qc = xx >= qcut ? e / Zc : 0.0; }
                double p=g_draw.p[m]/g_draw.top;
                dF+=fabs(p-qf); dC+=fabs(p-qc); sF+=qf; sC+=qc;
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
/* Commit space before the first draw. Falling back to argmax after a
 * failed allocation would give the verifier the wrong proposal law. */
static bool hy4_sample_setup(unsigned V,unsigned cap) {
    if (!g_draw.p) {
        g_draw.id=malloc((size_t)V*sizeof(*g_draw.id));
        g_draw.p=malloc((size_t)V*sizeof(*g_draw.p));
        if (cap && (hy4_qd_tau()>0 || hy4_ql_on())) {
            g_draw.logits=malloc((size_t)V*cap*sizeof(float));
            if (!g_draw.logits) return false;
        }
    }
    ++g_hy4_sampled;
    return g_draw.id && g_draw.p;
}

static uint32_t hy4_qd_draw(const float *hb,uint32_t n,unsigned k) {
    const double tau=hy4_qd_tau();
    hy4_target(hb,n,tau,hy4_qd_cut()?0.05:0,n);
    const double mx=g_draw.peak, sum=g_draw.top;
    unsigned pick=hy4_draw();
    g_draw.mx[k]=mx; g_draw.z[k]=sum;
    g_draw.q[k]=exp((hb[pick]-mx)/tau)/sum;
    return pick;
}

/* The positive residual has total mass TV(p,q). Only target support
 * can contribute. A point draft is the same rule with q(d)=1. */
static double hy4_residual(const hy4_spec_ctx *s,unsigned k,unsigned d) {
    const unsigned stride=s->dh_map ? s->dh_k : DS4_N_VOCAB;
    const bool continuous=g_draw.drawn[k];
    const float *row=continuous ? g_draw.logits+(uint64_t)k*stride : NULL;
    const double tau=continuous ? hy4_qd_tau() : 1, cut=hy4_qd_cut()?log(0.05):-1e300;
    double total=0;
    unsigned n=0;
    for (unsigned j=0;j<g_draw.n;j++) {
        unsigned id=g_draw.id[j];
        double q=id==d;
        if (continuous) {
            int32_t i=s->dh_map ? s->dh_inv[id] : (int32_t)id;
            double x=i>=0 ? row[i]-g_draw.mx[k] : -1e301;
            q=x>=cut ? exp(x/tau)/g_draw.z[k] : 0;
        }
        double delta=g_draw.p[j]/g_draw.top-q;
        if (delta>0) {
            g_draw.id[n]=id; g_draw.p[n++]=delta;
            total+=delta;
        }
    }
    if (n) { g_draw.n=n; g_draw.top=total; }
    return total;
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
static uint32_t hy4s_argmax(const float *v, uint32_t n) {
#if defined(__ARM_NEON)
    if (n >= 32) {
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
/* Read the completed Metal allocation in place. A view expires at
 * the next write to that slot. The stochastic drafter still owns a
 * separate copy of each proposal law needed by rejection sampling. */
static const float *hy4_scores(ds4_gpu_tensor *slot, uint64_t count) {
    if (count > ds4_gpu_tensor_bytes(slot) / sizeof(float)) return NULL;
    g_hy4_host.score_bytes += count * sizeof(float);
    return ds4_gpu_tensor_contents(slot);
}
static bool hy4s_draft_pipe(hy4_spec_ctx *s, uint32_t q, uint32_t cap, uint32_t lim, double sthr, uint32_t *k_out) {
    const uint32_t E = DS4_N_EMBD, V = DS4_N_VOCAB, VV = s->dh_map ? s->dh_k : V;
    /* Only logits alternate. The index lists use immutable counts. */
    ds4_gpu_tensor *L0 = s->logits, *L[2] = { s->logits, s->logits2 };
    void *h[2] = { NULL, NULL };
    bool ok = s->logits2 != NULL && s->dp_pick != NULL && cap <= 16;
    uint32_t k = 0;
    double chain_p = 1.0;
    *k_out = 0;
    if (!ok) { fprintf(stderr, "hy4 draft pipe: buffers missing\n"); return false; }
    if (!(cap > 0 && q + 2 < lim)) return true;
    g_dp_passes++;
    s->ids_gpu = false; s->logits = L[0];
    HY4_STEP(ds4_gpu_begin_commands(), "pipe draft begin");
    HY4_STEP(hy4s_mtp(s, q, 1, DRAFT_FIRST, 0), "pipe draft step");
    HY4_STEP(ds4_gpu_hy4_argmax_map_tensor(s->ids, s->logits, VV, s->dh_map, s->dp_pick, 0) != 0, "pipe draft pick");
    if (!s->direct_state) HY4_STEP(ds4_gpu_tensor_copy_compute(s->mhin, 0, s->mhout, 0, (uint64_t)E * 4), "pipe draft state");
    if (ok) { h[0] = ds4_gpu_hy4_commit_async(); ok = h[0] != NULL; }
    hy4s_free_views(s);
    while (ok) {
        const bool more = k + 1 < cap && q + k + 3 < lim;
        if (more) {
            s->ids_gpu = true; s->logits = L[(k + 1) & 1];
            HY4_STEP(ds4_gpu_begin_commands(), "pipe draft begin");
            HY4_STEP(hy4s_mtp(s, q + k + 1, 1, DRAFT_MORE, 0), "pipe draft step");
            HY4_STEP(ds4_gpu_hy4_argmax_map_tensor(s->ids, s->logits, VV, s->dh_map, s->dp_pick, k + 1) != 0, "pipe draft pick");
            if (!s->direct_state) HY4_STEP(ds4_gpu_tensor_copy_compute(s->mhin, 0, s->mhout, 0, (uint64_t)E * 4), "pipe draft state");
            if (ok) { h[(k + 1) & 1] = ds4_gpu_hy4_commit_async(); ok = h[(k + 1) & 1] != NULL; }
            hy4s_free_views(s);
            if (!ok) break;
        }
        ok = ds4_gpu_hy4_wait_async(h[k & 1]) != 0; h[k & 1] = NULL;
        if (!ok) break;
        int32_t gp = -1;
        const float *hb = hy4_scores(L[k & 1], VV);
        ok = hb && ds4_gpu_tensor_read(s->dp_pick, (uint64_t)k * 4, &gp, 4);
        if (!ok) break;
        const uint32_t ai = hy4s_argmax(hb, VV);
        s->toks[q + k + 1] = s->dh_map ? s->dh_ids[ai] : (int32_t)ai;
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
    s->ids_gpu = false; s->logits = L0;
    *k_out = k;
    return ok;
}

/* HY4V_LORA (llms 12-08): THE ACT ADAPTER ON attn_output, as the serving engine applies it at run time -- y = W x + (alpha / rank) B (A x), from a
 * LoRA GGUF of F32 'blk.L.attn_output.weight.lora_a' (ne (in, r): r rows of in) and '.lora_b' (ne (r, E): E rows of r) and adapter.lora.alpha
 * (actstop8e: layers 38-41, rank 8, alpha 8). HY4_LORA_SCALE multiplies the scale (default 1). Unset or empty: no adapter. */
static bool hy4_gguf_skip(FILE *f, uint32_t t) {
    static const uint8_t sz[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (t == 8) { uint64_t n; if (fread(&n, 8, 1, f) != 1) return false; return n<=INT64_MAX && fseeko(f, (off_t)n, SEEK_CUR) == 0; }
    if (t == 9) {
        uint32_t et; uint64_t n;
        if (fread(&et, 4, 1, f) != 1 || fread(&n, 8, 1, f) != 1) return false;
        if (et == 8) { for (uint64_t i = 0; i < n; i++) if (!hy4_gguf_skip(f, 8)) return false; return true; }
        if (et > 12 || !sz[et] || n>INT64_MAX/sz[et]) return false;
        return fseeko(f, (off_t)(n * sz[et]), SEEK_CUR) == 0;
    }
    if (t > 12 || !sz[t]) return false;
    return fseeko(f, sz[t], SEEK_CUR) == 0;
}
/* One metadata pass per side pack. Offsets leave this pass absolute,
 * bounded by the file length even after adding the GGUF padding. */
typedef struct {
    char name[96];
    uint64_t dim[4], off;
    uint32_t type, nd;
} hy4_record;
static struct {
    uint64_t size, count;
    float alpha;
    hy4_record rec[1024];
} g_pack;
static bool hy4_read_pack(FILE *f) {
    struct stat st;
    uint32_t magic, ver, align=32;
    uint64_t nk;
    if (!f || fstat(fileno(f),&st) || st.st_size<=0 ||
        !fread(&magic,4,1,f) || magic!=0x46554747 || !fread(&ver,4,1,f) || (ver!=2 && ver!=3) ||
        !fread(&g_pack.count,8,1,f) || g_pack.count>1024 || !fread(&nk,8,1,f)) return false;
    g_pack.alpha=0;
    g_pack.size=(uint64_t)st.st_size;
    for (uint64_t i=0;i<nk;i++) {
        char key[256];
        uint64_t len;
        uint32_t type;
        if (!fread(&len,8,1,f) || len>=sizeof key || fread(key,1,len,f)!=len || !fread(&type,4,1,f)) return false;
        key[len]=0;
        if (!strcmp(key,"general.alignment")) {
            if (type!=4 || !fread(&align,4,1,f) || !align) return false;
        } else if (type==6 && !strcmp(key,"adapter.lora.alpha")) {
            if (!fread(&g_pack.alpha,4,1,f)) return false;
        } else if (!hy4_gguf_skip(f,type)) return false;
    }
    for (uint64_t i=0;i<g_pack.count;i++) {
        hy4_record *r=g_pack.rec+i;
        uint64_t len;
        if (!fread(&len,8,1,f) || !len || len>=sizeof r->name || fread(r->name,1,len,f)!=len ||
            !fread(&r->nd,4,1,f) || !r->nd || r->nd>4 || fread(r->dim,8,r->nd,f)!=r->nd ||
            !fread(&r->type,4,1,f) || !fread(&r->off,8,1,f)) return false;
        r->name[len]=0;
    }
    uint64_t end=(uint64_t)ftello(f);
    if (end>g_pack.size) return false;
    end=(end+align-1)/align*align;
    if (end>g_pack.size) return false;
    for (uint64_t i=0;i<g_pack.count;i++) {
        hy4_record *r=g_pack.rec+i;
        if (r->off>g_pack.size-end) return false;
        r->off+=end;
    }
    return true;
}
static bool hy4_load_adapter(hy4_adapter *p,const char *path) {
    if (!path || !*path) return true;
    FILE *f=fopen(path,"rb");
    bool good=hy4_read_pack(f);
    const hy4_record *side[DS4_MAX_LAYER][2]={{0}};
    for (uint64_t i=0;good && i<g_pack.count;i++) {
        const hy4_record *r=g_pack.rec+i;
        unsigned L;
        char which, extra;
        if (sscanf(r->name,"blk.%u.attn_output.weight.lora_%c%c",&L,&which,&extra)!=2 ||
            (which!='a' && which!='b')) continue;
        if (L>g_hy4.n_trunk || L>=DS4_MAX_LAYER || side[L][which-'a']) { good=false; break; }
        side[L][which-'a']=r;
    }
    unsigned layers=0;
    for (uint32_t L=0;good && L<DS4_MAX_LAYER;L++) {
        const hy4_record *a=side[L][0], *b=side[L][1];
        if (!a && !b) continue;
        const uint32_t in=hy4s_heads(L)*DS4_N_VALUE_MLA;
        if (!a || !b || a->type || b->type || a->nd!=2 || b->nd!=2 ||
            a->dim[0]!=in || !a->dim[1] || a->dim[1]>32 || b->dim[0]!=a->dim[1] ||
            b->dim[1]!=DS4_N_EMBD || (layers && p->rank!=a->dim[1])) {
            fprintf(stderr,"hy4 lora: invalid pair at layer %u\n",L);
            good=false;
            break;
        }
        p->rank=(uint32_t)a->dim[1];
        good=!fseeko(f,(off_t)a->off,SEEK_SET) && hy4_load_f32(f,&p->a[L],(size_t)in*p->rank)
          && !fseeko(f,(off_t)b->off,SEEK_SET) && hy4_load_f32(f,&p->b[L],(size_t)DS4_N_EMBD*p->rank);
        layers+=good;
    }
    if (f) fclose(f);
    const char *v=getenv("HY4_LORA_SCALE");
    const float scale=v && *v ? (float)atof(v) : 1.0f;
    good=good && layers;
    if (good) p->scale=scale*(g_pack.alpha>0 ? g_pack.alpha/p->rank : 1.0f);
    fprintf(stderr,"hy4 lora: %s %s -- %u layers, rank %u, alpha %.2f, scale %.4f\n",
            good ? "LOADED" : "NOT LOADED",path,layers,p->rank,g_pack.alpha,p->scale);
    return good;
}
static bool hy4s_load_lora(hy4_spec_ctx *s) {
    hy4_adapter *a=s->adapter,*b=a+1;
    if (!hy4_load_adapter(a,getenv("HY4V_LORA")) || !hy4_load_adapter(b,getenv("HY4V_LORA2"))) return false;
    s->lora_first=DS4_MAX_LAYER;
    if (b->rank) {
        for (uint32_t l=0;l<DS4_MAX_LAYER;l++) {
            if (!!a->a[l]!=!!b->a[l]) { fprintf(stderr,"hy4 lora: different coverage at layer %u\n",l); return false; }
            if (a->a[l] && l<s->lora_first) s->lora_first=l;
        }
        atexit(hy4_lora_switch_report);
    }
    const uint32_t rank=a->rank>b->rank ? a->rank : b->rank;
    return !rank || (s->lt=hy4_worker_alloc((uint64_t)s->C*rank*4))!=NULL;
}

/* the spec context's GPU buffers for chunks of s->C rows over s->NT positions, and the draft shortlist head (HY4_DRAFT_HEAD_BIN) --
 * llms 12-08: one setup for hy4_spec_seq and hy4_serve; messages to stderr (the serve protocol owns stdout) */
/* the packs named by HY4_Q6U6_FILES (a comma list): each mapped read-only and wrapped as one Metal buffer; every Q6_K tensor [K, M] whose name a model
 * tensor carries enters the table. A named file that does not load stops the setup (a session must not run the U8 weights unawares). */
static bool hy4q6_load(ds4_model *m) {
    const char *list = getenv("HY4_Q6U6_FILES");
    if (!list || !*list) return true;
    char *dup = strdup(list), *save = NULL;
    bool good = dup != NULL;
    for (char *path = good ? strtok_r(dup, ",", &save) : NULL; good && path; path = strtok_r(NULL, ",", &save)) {
        FILE *f = fopen(path, "rb");
        good=hy4_read_pack(f);
        int fb=-1, used=0;
        for (uint64_t i=0;good && i<g_pack.count;i++) {
            const hy4_record *r=&g_pack.rec[i];
            if (r->type!=14 || r->nd!=2) continue;
            ds4_tensor *t=model_find_tensor(m,r->name);
            if (!t) continue;
            const uint64_t K=r->dim[0], M=r->dim[1];
            if (K!=t->dim[0] || M!=t->dim[1] || !K || !M || (K|M)&31u ||
                K>UINT32_MAX || M>UINT32_MAX || K/16*13>(g_pack.size-r->off)/M) {
                fprintf(stderr,"hy4 q6u6: incompatible tensor %s\n",r->name);
                good=false;
                break;
            }
            if (fb<0) {
                void *map=mmap(NULL,g_pack.size,PROT_READ,MAP_SHARED,fileno(f),0);
                if (map!=MAP_FAILED) {
                    fb=ds4_gpu_hy4_q6_attach(map,g_pack.size);
                    if (fb<0) munmap(map,g_pack.size);
                }
                if (fb<0) { good=false; break; }
            }
            hy4_layout *layout=&g_hy4_host.layout[t-m->tensors];
            g_hy4q6_n+=!layout->q6_file;
            layout->q6_file=(uint8_t)(fb+1);
            layout->offset=r->off;
            ++used;
        }
        if (f) fclose(f);
        good=good && used;
        g_hy4q6_files+=good;
        fprintf(stderr,"hy4 q6u6: %s %s -- %d tensors\n",good ? "LOADED" : "NOT LOADED",path,used);
    }
    free(dup);
    return good && g_hy4q6_n;
}

/* HY4_VIEW_CUT (llms 12-08, apply_viewcut.py; off unless set): the model as two spans cut at the tensor start nearest the middle of its tensor data, one
 * Metal view a span, instead of two views overlapping by the 4 GiB fallback (the serve passed no largest-tensor size) -- the overlap counts against the
 * GPU's wired limit (hy4_dsview_job). Exact: the same bytes reach the same kernels. */
static int hy4_name_layer(ds4_str s) {
    if (s.len < 6 || memcmp(s.ptr, "blk.", 4) != 0) return -1;
    int v = 0; uint64_t i = 4;
    for (;i<s.len && s.ptr[i]>='0' && s.ptr[i]<='9';++i) {
        if (v>=DS4_MAX_LAYER) return -1;
        v=v*10+s.ptr[i]-'0';
    }
    return i>4 && i<s.len && s.ptr[i]=='.' && v<DS4_MAX_LAYER ? v : -1;
}
static int hy4_offset_order(const void *a, const void *b) {
    uint64_t x=*(const uint64_t *)a, y=*(const uint64_t *)b;
    return (x>y)-(x<y);
}
static int hy4_by_offset(const void *a, const void *b) {
    const ds4_tensor *x=*(const ds4_tensor *const *)a, *y=*(const ds4_tensor *const *)b;
    int d=hy4_offset_order(&x->abs_offset,&y->abs_offset);
    return d ? d : (x>y)-(x<y);
}
/* Construct the physical layout once. Streaming then subtracts routed
 * tensors from this layout, so dead padding never reappears in a bank. */
static uint64_t hy4_plan_views(const ds4_model *m, bool draft) {
    g_hy4_host.views=0;
    g_hy4_host.largest=0;
    g_hy4_host.embedding=NULL;
    const char *e = getenv("HY4_VIEW_CUT");
    if (!e || atoi(e) == 0) return m->size;
    const uint64_t lo = m->tensor_data_pos, hi = m->size, mid = lo + (hi - lo) / 2;
    /* Keep physical file order when available. Ignore the other shard.
     * An extent that aliases a preceding interval cannot start a span. */
    const ds4_tensor **list=calloc(m->n_tensors,sizeof *list);
    if (!list) ds4_die("Hy4: allocating view directory");
    const char *cpu=getenv("DS4_M1_EMBED_ROWS");
    const ds4_tensor *table=cpu && !strcmp(cpu,"1") && (!draft || !hy4_dp_on()) ? required_tensor(m,"token_embd.weight") : NULL;
    if (table) {
        if (table->type!=DS4_TENSOR_BF16 || table->bytes!=(uint64_t)DS4_N_EMBD*DS4_N_VOCAB*2)
            ds4_die("Hy4: expected BF16 token rows");
        g_hy4_host.embedding=tensor_data(m,table);
    }
    size_t n=0;
    uint64_t maxb=0, cut=hi, any=hi, end=lo;
    bool ordered=true;
    for (uint64_t i=0;i<m->n_tensors;++i) {
        const ds4_tensor *t=&m->tensors[i];
        if (t==table || !t->bytes || t->abs_offset<lo || t->abs_offset>=hi || t->bytes>hi-t->abs_offset) continue;
        if (!draft && hy4_name_layer(t->name)==(int)g_hy4.n_trunk) continue;
        if (t->bytes>maxb) maxb=t->bytes;
        if (n && list[n-1]->abs_offset>t->abs_offset) ordered=false;
        list[n++]=t;
    }
    if (!n) ds4_die("Hy4: no tensor extents in worker shard");
    if (!ordered) qsort(list,n,sizeof *list,hy4_by_offset);
    for (size_t i=0;i<n;i++) {
        const uint64_t a=list[i]->abs_offset, b=a+list[i]->bytes;
        if (a>=mid && a>=end) {
            if (any==hi) any=a;
            if (i && hy4_name_layer(list[i-1]->name)!=hy4_name_layer(list[i]->name)) {
                cut=a; break;
            }
        }
        if (b>end) end=b;
    }
    if (cut==hi) cut=any;
    const char *v=getenv("HY4_VIEW_GAPS");
    const bool gaps=!draft || table || (v && atoi(v));
    uint64_t *off=g_hy4_host.off, *size=g_hy4_host.size;
    off[0]=list[0]->abs_offset;
    uint32_t last=0;
    end=lo;
    for (size_t i=0;i<n;i++) {
        const uint64_t a=list[i]->abs_offset, b=a+list[i]->bytes;
        const bool gap=gaps && i && a>=end && a-end>=(16ull<<20) && last<64;
        if (gap || (a==cut && a>off[last])) {
            size[last]=(gap ? end : a)-off[last];
            off[++last]=a;
        }
        if (b>end) end=b;
    }
    free(list);
    size[last]=end-off[last];
    g_hy4_host.views=last+1;
    g_hy4_host.largest=maxb;
    /* Charge both partial pages, even where two views share a page. */
    const uint64_t mask=vm_kernel_page_size-1;
    uint64_t bill=lo;
    for (unsigned i=0;i<=last;i++)
        bill+=((off[i]+size[i]+mask)&~mask)-(off[i]&~mask);
    uint64_t omitted=hi>bill ? hi-bill : 0;
    HY4_DETAIL("hy4 views: %u spans, %.3f GiB mapped, %.3f GiB omitted, embedding %s\n",
        last+1,(bill-lo)/1073741824.0,omitted/1073741824.0,table ? "rows" : "GPU");
    return bill;
}

static uint64_t hy4_stream_bits(const char *opt) {
    if (!opt || !*opt || !strcmp(opt, "0")) return 0;
    const uint32_t first = g_ds4_shape.n_leading_dense;
    const unsigned total=g_hy4.n_trunk-first;
    if (total>63 || g_hy4.n_trunk>HY4_STREAM_MAX) ds4_die("Hy4: invalid routing shape");
    char *end;
    if (!strncmp(opt,"mask:",5)) {
        uint64_t bits=strtoull(opt+5,&end,16);
        if (!bits || *end || bits>>total) ds4_die("Hy4: invalid streamed layer set");
        return bits;
    }
    unsigned long layers=total;
    if (strcmp(opt,"all")) {
        layers=strtoul(opt,&end,10);
        if (*end || !layers || layers>total) ds4_die("Hy4: expected a layer count, mask:HEX, or all");
    }
    return (UINT64_C(1)<<layers)-1;
}

/* Both placement and Metal consume the same set of complete LT12 tensors. */
static void hy4_plan_stream(const ds4_model *m, uint64_t bits) {
    memset(&g_hy4_stream,0,sizeof g_hy4_stream);
    if (!bits) return;
    const uint32_t first=g_ds4_shape.n_leading_dense;
    const unsigned layers=__builtin_popcountll(bits);
    g_hy4_stream.trace_routes=getenv("DS4_M1_ROUTE_TRACE")!=NULL;
    if (first>=g_hy4.n_trunk || g_hy4.n_trunk>HY4_STREAM_MAX ||
        !g_hy4.expert_lt12 || DS4_N_EXPERT != HY4_STREAM_NE || g_hy4.n_latent != 1536 || DS4_N_FF_EXP != 1536)
        ds4_die("Hy4: unsupported stream plan");
    /* This directory also drives reads at inference. A layer cannot be
     * excluded from residency and then take the resident kernel path. */
    const char *names[] = {"blk.%u.ffn_gate_exps.weight", "blk.%u.ffn_up_exps.weight", "blk.%u.ffn_down_exps.weight"};
    const uint64_t bank = (uint64_t)HY4_STREAM_STRIDE * HY4_STREAM_NE;
    uint64_t omitted[3*HY4_STREAM_MAX];
    uint32_t n = 0;
    while (bits) {
        const unsigned il=first+__builtin_ctzll(bits);
        bits&=bits-1;
        g_hy4_stream.stream_row[il]=(uint8_t)(n/3);
        for (unsigned b=0; b<3; ++b) {
            const ds4_tensor *t = required_tensorf(m, names[b], il);
            if (t->type != 16 || t->bytes != bank || t->abs_offset > m->size || bank > m->size - t->abs_offset)
                ds4_die("Hy4: invalid LT12 extent");
            g_hy4_stream.source[il][b] = t->abs_offset;
            g_hy4_stream.slot[il][b] = hy4_bank_slot(b, g_hy4_lru.scratch ? 0 : t->abs_offset, HY4_STREAM_STRIDE, vm_kernel_page_size);
            omitted[n++]=t->abs_offset;
        }
    }
    qsort(omitted,n,sizeof *omitted,hy4_offset_order);
    /* The two partitions are sorted. Walk each boundary at most once.
     * An expert is a complete tensor, never cut by a view boundary. */
    unsigned k=0;
    for (unsigned v=0;v<(g_hy4_host.views ? g_hy4_host.views : 1);v++) {
        uint64_t pos=g_hy4_host.views ? g_hy4_host.off[v] : m->tensor_data_pos;
        const uint64_t end=g_hy4_host.views ? pos+g_hy4_host.size[v] : m->size;
        while (pos<end) {
            uint64_t hi=k<n && omitted[k]<end ? omitted[k] : end;
            if (hi<pos || (hi<end && bank>end-hi)) ds4_die("Hy4: crossed expert extent");
            if (hi>pos) {
                uint32_t j=g_hy4_stream.count++;
                g_hy4_stream.offsets[j]=pos;
                g_hy4_stream.sizes[j]=hi-pos;
            }
            if (hi==end) break;
            /* A Metal no-copy view shares its backing pages with every
             * overlap. Only credit pages wholly inside a removed tensor.
             * The two edge pages remain billed even for adjacent holes. */
            const uint64_t mask=vm_kernel_page_size-1;
            pos=hi+bank;
            g_hy4_stream.skipped+=(pos&~mask)-((hi+mask)&~mask);
            ++k;
        }
    }
    if (k!=n) ds4_die("Hy4: missing streamed expert extent");
    /* A host-only embedding cannot straddle a Metal buffer boundary.
     * Removing complete experts never enlarges a visible tensor. */
    g_hy4_stream.max_tensor=g_hy4_host.largest;
    if (!g_hy4_host.views) for (uint64_t i=0;i<m->n_tensors;i++) {
        const ds4_tensor *t=&m->tensors[i];
        if (t->abs_offset<m->size && t->bytes<=m->size-t->abs_offset &&
            t->bytes>g_hy4_stream.max_tensor) g_hy4_stream.max_tensor=t->bytes;
    }
    g_hy4_stream.overlap = getenv("DS4_M1_IO_OVERLAP") != NULL;
    const char *v=getenv("DS4_M1_ROUTE_EVENT");
    g_hy4_stream.signal=v && !strcmp(v,"1");
    g_hy4_stream.layers = (unsigned)layers;
}

static uint64_t hy4_stream_bill(uint64_t tiled) {
    if (!g_hy4_stream.layers) return tiled;
    return ds4_add_sat_u64(tiled-g_hy4_stream.skipped,hy4_bank_bytes());
}

static void hy4_report_stream(void) {
    if (!g_hy4_stream.layers) return;
    fprintf(stderr,"hy4: %u streamed layers, %u spans, %.3f GiB less planned RAM\n",
            g_hy4_stream.layers, g_hy4_stream.count, ((double)g_hy4_stream.skipped-hy4_bank_bytes()) / 1073741824.0);
    if (g_hy4_stream.signal) HY4_DETAIL("hy4: route event before shared branch\n");
}

static uint16_t hy4_deck_index(uint16_t *slot, const uint8_t *keep) {
    uint16_t n=0;
    for (unsigned i=0;i<HY4_STREAM_NE;i++)
        slot[i]=keep[i] ? n++ : UINT16_MAX;
    return n;
}

/* Fixed decks know their full byte bill before the first prompt tile.
 * Register every buffer once. The initialized flag records copied data,
 * independently of whether its destination has already been allocated. */
static bool hy4_allocate_deck(void) {
    for (unsigned l=1;l<=41;++l) {
        const uint64_t pitch=(uint64_t)g_hy4_stream.width[l]*HY4_STREAM_STRIDE;
        ds4_gpu_tensor *buf=ds4_gpu_tensor_alloc_weights(3*pitch);
        if (!buf) return false;
        g_hy4_stream.banks[l]=buf;
    }
    if (!ds4_gpu_weight_residency(g_hy4_stream.banks+1,41)) return false;
    fprintf(stderr,"hy4 resident: setup 41 layers, rms %u, requested %u\n",
            g_hy4_stream.preserve_rms,getenv("DS4_METAL_NO_RESIDENCY")==NULL);
    return true;
}

/* Read contiguous runs directly into their final shared buffers. */
static bool hy4_load_deck(int fd) {
    const uint64_t t0=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uint64_t bytes=0,reads=0;
    if (!hy4_allocate_deck()) return false;
    for (unsigned l=1;l<=41;++l) {
        const uint16_t *slot=g_hy4_stream.slot_of[l];
        const uint64_t pitch=(uint64_t)g_hy4_stream.width[l]*HY4_STREAM_STRIDE;
        uint8_t *data=ds4_gpu_tensor_contents(g_hy4_stream.banks[l]);
        if (!data) return false;
        for (unsigned b=0;b<3;++b) {
            for (unsigned i=0;i<HY4_STREAM_NE;) {
                if (slot[i]==UINT16_MAX) { ++i; continue; }
                unsigned end=i+1;
                while (end<HY4_STREAM_NE && slot[end]!=UINT16_MAX) ++end;
                size_t n=(end-i)*HY4_STREAM_STRIDE;
                uint8_t *out=data+b*pitch+(size_t)slot[i]*HY4_STREAM_STRIDE;
                off_t pos=(off_t)(g_hy4_stream.source[l][b]+(uint64_t)i*HY4_STREAM_STRIDE);
                while (n) {
                    ssize_t got=pread(fd,out,n,pos);
                    if (got<0 && errno==EINTR) continue;
                    if (got<=0) return false;
                    out+=got; n-=(size_t)got; pos+=got; bytes+=(uint64_t)got; ++reads;
                }
                i=end;
            }
        }
    }
    fprintf(stderr,"hy4 resident: %llu bytes, %llu reads, %.3f s load\n",
            (unsigned long long)bytes,(unsigned long long)reads,
            (clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-t0)*1e-9);
    return true;
}

static int hy4_map_model(ds4_model *m) {
    hy4_report_stream();
    if (g_hy4_stream.retain) {
        g_hy4_stream.banks[0]=ds4_gpu_tensor_alloc(hy4_bank_bytes());
        if (!g_hy4_stream.banks[0]) return false;
        const char *pin=getenv("DS4_M1_HOLD_BANKS");
        if (pin && !strcmp(pin,"1") && !g_hy4_stream.flex && !hy4_allocate_deck()) return false;
        if (g_hy4_stream.feed_resident) {
            const uint64_t start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            for (unsigned l=1;l<=41;++l)
                if ((g_hy4_stream.feed_resident>>(l-1))&1)
                    if (!hy4_retain_layer(m->hy4_source-1,l,NULL,0,g_hy4_stream.source[l])) return false;
            fprintf(stderr,"hy4 prompt core: %u layers %llu bytes %.3f s cold\n",g_hy4_stream.prepared,
                (unsigned long long)g_hy4_stream.extra,(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start)*1e-9);
        }
        return ds4_gpu_set_model_map_spans(m->map,m->size,
            g_hy4_stream.offsets,g_hy4_stream.sizes,g_hy4_stream.count,g_hy4_stream.max_tensor);
    }
    if (g_hy4_stream.resident_core) {
        return hy4_load_deck(m->hy4_source-1) &&
            ds4_gpu_set_model_map_spans(m->map,m->size,g_hy4_stream.offsets,
                g_hy4_stream.sizes,g_hy4_stream.count,g_hy4_stream.max_tensor);
    }
    if (g_hy4_stream.count) {
        if (!g_hy4_lru.hold && !g_hy4_lru.slabs) {
            const unsigned banks=g_hy4_lru.flat ? g_hy4_stream.capacity : 1;
            g_hy4_stream.banks[0]=ds4_gpu_tensor_alloc(banks*hy4_bank_bytes());
            if (!g_hy4_stream.banks[0]) return false;
            if (!g_hy4_lru.flat && g_hy4_stream.capacity>1)
                g_hy4_stream.owner[0]=calloc(hy4_bank_bytes()/vm_kernel_page_size,1);
        }
        return ds4_gpu_set_model_map_spans(m->map,m->size,
            g_hy4_stream.offsets,g_hy4_stream.sizes,g_hy4_stream.count,g_hy4_stream.max_tensor);
    }
    if (!g_hy4_host.views) return ds4_gpu_set_model_map(m->map,m->size);
    return ds4_gpu_set_model_map_spans(m->map,m->size,g_hy4_host.off,g_hy4_host.size,
                                        g_hy4_host.views,g_hy4_host.largest);
}

/* Proposal IDs are shared between host and Metal. A turn rebuilds only
 * the request suffix. Neither the verifier nor the next request uses it. */
static bool hy4_draft_map(hy4_spec_ctx *s,uint32_t rows) {
    s->dh_map=hy4_worker_alloc(4ull*rows);
    s->dh_ids=s->dh_map ? ds4_gpu_tensor_contents(s->dh_map) : NULL;
    return s->dh_ids!=NULL;
}

static bool hy4_index_draft(hy4_spec_ctx *s,uint32_t n,bool sorted) {
    s->dh_inv=malloc(4ull*DS4_N_VOCAB);
    if (!s->dh_inv) return false;
    memset(s->dh_inv,0xff,4ull*DS4_N_VOCAB);
    for (uint32_t i=0;i<n;++i) {
        int32_t id=s->dh_ids[i];
        if ((uint32_t)id>=DS4_N_VOCAB || s->dh_inv[id]>=0 ||
            (sorted && i && s->dh_ids[i-1]>id)) return false;
        s->dh_inv[id]=i;
    }
    return true;
}

static bool hy4_draft_ids(hy4_spec_ctx *s,const char *path) {
    const uint32_t V=DS4_N_VOCAB;
    FILE *f=fopen(path,"rb");
    if (!f) return false;
    const char *copy=getenv("DS4_M1_DRAFT_COPY");
    uint32_t extra=copy && !strcmp(copy,"1") ? 1024 : 0;
    long bytes=fseek(f,0,SEEK_END)==0 ? ftell(f) : -1;
    rewind(f);
    bool ok=bytes>0 && bytes%128==0 && bytes/4+extra<=V;
    if (ok) {
        uint32_t n=(uint32_t)(bytes/4);
        s->dh_base=n; s->dh_limit=n+extra;
        ok=hy4_draft_map(s,s->dh_limit) && fread(s->dh_ids,4,n,f)==n && hy4_index_draft(s,n,true);
    }
    fclose(f);
    if (!ok) return false;
    s->dh_q4=hy4_worker_alloc((uint64_t)s->dh_limit*DS4_N_EMBD/32*18);
    return s->dh_q4!=NULL;
}

static bool hy4_draft_refresh(hy4_spec_ctx *s,const int32_t *req,uint32_t n) {
    if (!s->dh_q4 || (s->dh_k && s->dh_base==s->dh_limit)) return true;
    for (uint32_t i=s->dh_base;i<s->dh_k;i++) s->dh_inv[s->dh_ids[i]]=-1;
    uint32_t k=s->dh_base;
    while (n && k<s->dh_limit) {
        const int32_t id=req[--n];
        if ((uint32_t)id>=DS4_N_VOCAB) return false;
        if (s->dh_inv[id]<0) {
            s->dh_inv[id]=(int32_t)k;
            s->dh_ids[k++]=id;
        }
    }
    /* Finish the last 32-row tile with distinct IDs. */
    for (uint32_t id=0;k%32;id++) if (s->dh_inv[id]<0) {
        s->dh_inv[id]=(int32_t)k;
        s->dh_ids[k++]=(int32_t)id;
    }
    /* The two output planes have different row sizes. Keep their
     * origins fixed even when the last tile vanishes or comes back. */
    uint32_t first=s->dh_k ? s->dh_base : 0;
    s->dh_k=k;
    HY4_DETAIL("hy4 draft: %u fixed + %u request Q4U4 rows, verifier %u\n",s->dh_base,k-s->dh_base,DS4_N_VOCAB);
    return first==k || ds4_gpu_hy4_gather_q4(s->dh_q4,s->dh_map,s->m->map,s->m->size,
                              s->w->output->abs_offset,DS4_N_EMBD,DS4_N_VOCAB,first,k-first);
}

/* External Q8 rows go straight into their final storage. Widen Q4 in
 * reverse so no output can overwrite a later read. */
static bool hy4_draft_file(hy4_spec_ctx *s,FILE *file) {
    uint32_t h[4];
    if (!file || fread(h,4,4,file)!=4 || h[0]!=0x48593444u || !h[1] || h[1]>=DS4_N_VOCAB ||
        h[2]!=DS4_N_EMBD || (h[3]!=2 && h[3]!=8)) return false;
    const uint32_t k=h[1], width=h[3]==2 ? 18 : 34;
    const size_t blocks=(size_t)k*(DS4_N_EMBD/32);
    if (!hy4_draft_map(s,k) || fread(s->dh_ids,4,k,file)!=k || !hy4_index_draft(s,k,false)) return false;
    s->dh_w=hy4_worker_alloc(blocks*34);
    uint8_t *w=s->dh_w ? ds4_gpu_tensor_contents(s->dh_w) : NULL;
    if (!w || fread(w,width,blocks,file)!=blocks) return false;
    if (width==18) for (size_t i=blocks;i--;) {
        // Blocks 0 and 1 overlap themselves. Snapshot one before widening.
        uint8_t src[18], *dst=w+34*i;
        memcpy(src,w+18*i,sizeof src);
        dst[0]=src[0]; dst[1]=src[1];
        for (int j=2;j<18;j++) {
            uint8_t c=src[j];
            dst[j]=(c&15)-8;
            dst[j+16]=(c>>4)-8;
        }
    }
    s->dh_k=k;
    return true;
}

/* Every prompt and verification batch overwrites these three planes.
 * KV, draft history, embeddings and the final logits have separate owners.
 * Change storage only after the last command and its views have retired.
 * Lenders register their field addresses, including indirect loans (dd).
 * Match the actual allocation, so a separately allocated fallback stays put. */
static bool hy4_work_rows(hy4_spec_ctx *s, uint32_t need) {
    const uint32_t prev=g_hy4_lifetime.rows, base=g_hy4_lifetime.base;
    const uint32_t rows=need<base ? base : need>s->C ? s->C : need;
    if (!prev || prev==rows) return true;
    ds4_gpu_tensor *old[]={s->qh,s->qabs,s->lat}, *next[3];
    for (unsigned i=0;i<3;i++) {
        ds4_gpu_tensor *home=g_hy4_lifetime.owned[g_hy4_lifetime.first+i];
        next[i]=rows==base ? home : ds4_gpu_tensor_alloc(ds4_gpu_tensor_bytes(home)/base*rows);
        if (!next[i]) {
            while (i) ds4_gpu_tensor_free(next[--i]);
            return rows<prev;
        }
    }
    for (unsigned j=0;j<g_hy4_lifetime.aliases;j++) {
        ds4_gpu_tensor **link=g_hy4_lifetime.alias[j];
        for (unsigned i=0;i<3;i++) if (*link==old[i]) *link=next[i];
    }
    if (prev!=base) for (unsigned i=0;i<3;i++) ds4_gpu_tensor_free(old[i]);
    g_hy4_lifetime.rows=rows;
    return true;
}

static bool hy4s_setup(hy4_spec_ctx *s) {
    ds4_model *m = s->m;
    const ds4_weights *w = s->w;
    const uint32_t E = DS4_N_EMBD, HC = DS4_N_HC, NS = 2 * HC, QR = DS4_N_LORA_Q, KVL = DS4_N_KV_LORA,
                   KD = DS4_N_KV_LORA + DS4_N_ROT, HK = DS4_N_KEY_MLA, HV = DS4_N_VALUE_MLA, NHMAX = DS4_N_HEAD,
                   FF = g_ds4_shape.n_ff_dense, V = DS4_N_VOCAB, IH = DS4_N_INDEXER_HEAD, IN = DS4_N_INDEXER_HEAD_DIM,
                   NL = g_hy4.n_trunk, NE = DS4_N_EXPERT, NU = DS4_N_EXPERT_USED, LAT = g_hy4.n_latent, FFX = DS4_N_FF_EXP,
                   NPLE = g_hy4.n_ple_layers, PLEW = DS4_N_PLE_HEADS * DS4_N_PLE_HEAD_DIM, W12 = LAT > FFX ? LAT : FFX,
                   C = s->C, NT = s->NT, NG = s->NG;
    const bool half_windows=hy4_half_windows(C);
    bool ok = true;
    const uint32_t span=hy4_index_span();
#define HY4_A(n) hy4_worker_alloc((uint64_t)(n) * 4)
    s->ids = HY4_A(C); s->emb = HY4_A(C * E); s->x = HY4_A(C * HC * E); s->x1 = HY4_A(C * HC * E);
    s->mix = HY4_A(C * 2 * HC); s->sp = HY4_A(C * NS); s->cur = HY4_A(C * E); s->nrm = HY4_A(C * E);
    const char *elastic=getenv("DS4_M1_WORK_ROWS");
    const bool draft=s->verify>1;
    /* x1 is tile-local. Only its first n HC rows are live. On Flash,
     * Q + absorbed Q + latent = 64*(256+576+512) = 7 HC rows.
     * A batch of C/8 or less fits entirely in that one allocation. */
    const bool tail=elastic && !strcmp(elastic,"2");
    const bool resize=elastic && (tail || !strcmp(elastic,"1")) && C>s->verify;
    const uint32_t fit=C*HC*E/(HC*E+NHMAX*(HK+KD+KVL));
    const bool lend=tail && fit>=s->verify;
    const uint32_t rows=lend ? fit : resize ? s->verify : C;
    g_hy4_lifetime.first=g_hy4_lifetime.count;
    g_hy4_lifetime.base=rows;
    g_hy4_lifetime.rows=rows;
    g_hy4_lifetime.aliases=0;
#define HY4_LINK(field) (g_hy4_lifetime.alias[g_hy4_lifetime.aliases++]=&s->field)
    ds4_gpu_tensor **plane[]={&s->qh,&s->qabs,&s->lat};
    const uint32_t width[]={HK,KD,KVL};
    uint64_t at=(uint64_t)rows*HC*E*4;
    if (!s->x1) return false;
    for (unsigned i=0;i<3;i++) {
        const uint64_t len=(uint64_t)rows*NHMAX*width[i]*4;
        *plane[i]=lend ? hy4_own(ds4_gpu_tensor_view(s->x1,at,len)) : hy4_worker_alloc(len);
        g_hy4_lifetime.alias[g_hy4_lifetime.aliases++]=plane[i];
        at+=len;
    }
    if (g_hy4_lifetime.failed) return false;
    /* A PLE pass finishes before attention. The indexer finishes
     * before the value projection, then the gate consumes that value.
     * Dense and routed FFNs are disjoint. The optional correction
     * alone needs the CPU's qabs routes across the routed kernel. */
    const char *pool=getenv("DS4_M1_REUSE_WORKSPACE");
    const bool share=pool && !strcmp(pool,"1");
    uint64_t saved=0;
#define HY4_LEND(field, owner, width, capacity) do {                        \
        uint64_t words=(uint64_t)C*(width);                                \
        if (share && (width)<=(capacity)) { s->field=s->owner; HY4_LINK(field); saved+=4*words; } \
        else s->field=HY4_A(words);                                         \
    } while (0)
    /* No E-wide attention result survives into the shared FFN. The
     * FFN norm consumes shared down only after SwiGLU has retired. */
    s->ao=HY4_A(C*E); s->aout=HY4_A(C*E); s->fo=HY4_A(C*E);
    /* Read left to right through a layer. A full query is dead when
     * projecting values. The decompressed window reads qh instead.
     * Keep correction routes separate until the two FFN passes join. */
    /* Draft calls start after the trunk has written hnext. x1 is
     * tile-local scratch, unlike x, which can belong to a sibling.
     * The draft reads its previous mhout before computing any Q. */
    if (draft) {
        HY4_LEND(mx,x1,E,HC*E);
        HY4_LEND(mhout,ao,E,E);
        HY4_LEND(mcat,qabs,2*E,NHMAX*KD);
    }
    HY4_LEND(kvc,lat,KD,NHMAX*KVL);
    if (!hy4_joint_key()) HY4_LEND(kvn,fo,KVL,E);
    HY4_LEND(qa,ao,QR,E);
    HY4_LEND(qr,aout,QR,E);
    if (half_windows && !hy4_joint_key()) HY4_LEND(krow,ao,KD,E);
    HY4_LEND(kqv,qabs,NHMAX*HV,g_hy4_response.file ? 0 : NHMAX*KD);
    HY4_LEND(flat,qh,HC*E,NHMAX*HK);
    HY4_LEND(dd,kqv,E,NHMAX*HV);
    HY4_LEND(hg,ao,FFX,E);
    HY4_LEND(hu,aout,FFX,E);
    HY4_LEND(hmx,fo,FFX,E);
    HY4_LEND(sum,ao,E,E);
    /* cur -> router -> reduced latent. rin is consumed by every
     * expert before rup is written. hu retires before shared down. */
    HY4_LEND(rlog,cur,NE,E);
    HY4_LEND(acc,cur,LAT,E);
    HY4_LEND(rin,qh,LAT,g_hy4_response.file ? 0 : NHMAX*HK);
    HY4_LEND(rup,qh,E,NHMAX*HK);
    HY4_LEND(sh,aout,E,E);
    HY4_LEND(ekv,qh,(HC+1)*E,NHMAX*HK);
    HY4_LEND(evnr,qabs,E,NHMAX*KD);
    if (NT>span) {
        /* krow retires kvc/kvn before indexing. Indexed attention
         * reads qabs. Only non-indexed windows still need qh. */
        HY4_LEND(iq,lat,IH*IN,NHMAX*KVL);
        HY4_LEND(ik,cur,IN,E);
        HY4_LEND(ikn,ao,IN,E);
        HY4_LEND(iw,fo,IH,E);
        HY4_LEND(iscore_n,ao,NG,E);
        HY4_LEND(irows,qh,span,NHMAX*HK);
    }
    HY4_LEND(gate,lat,NHMAX*HV,NHMAX*KVL);
    HY4_LEND(gg,qh,FF,NHMAX*HK);
    HY4_LEND(uu,qabs,FF,NHMAX*KD);
    HY4_LEND(hm,lat,FF,NHMAX*KVL);
    HY4_LEND(mid12,lat,NU*FFX,NHMAX*KVL);
    HY4_LEND(outs12,qabs,NU*LAT,g_hy4_response.file ? 0 : NHMAX*KD);
#undef HY4_LEND
#undef HY4_LINK
    if (share) HY4_DETAIL("hy4 scratch: %llu bytes reused across %u rows\n",saved,C);
    /* Feed needs only the last row. Verify adds one bonus to the draft. */
    s->logits=HY4_A((uint64_t)s->verify * V);
    if (draft && hy4_dp_on()) { s->logits2=HY4_A(V); s->dp_pick=HY4_A(16); }
    s->erows=HY4_A(NPLE*C*PLEW);
    s->sel = HY4_A(C * NU); s->wts = HY4_A(C * NU);
    for (unsigned il=0;il<NL+draft;il++) {
        const ds4_tensor *gate=w->layer[il].ffn_gate_exps;
        if (!gate || (g_hy4.expert_lt12 && gate->type==16)) continue;
        s->part=HY4_A(LAT); s->sg=HY4_A(NU*FFX); s->su=HY4_A(NU*FFX);
        s->smid=HY4_A(NU*FFX); s->sexp=HY4_A(NU*LAT);
        break;
    }
    const char *form=getenv("HY4_LT12_FORM");
    if (form && *form && atoi(form)!=4) {
        s->xe12=HY4_A(C*NU*W12);
        s->xo12=HY4_A(C*NU*W12);
    }
    if (NE!=512 || NU!=16 || !(hy4_glue_fuse()&16u)) {
        s->probs=HY4_A(C*NE);
        s->raw_ids=HY4_A(C*NU);
        s->raw_w=HY4_A(C*NU);
    }
    if (NT>span) {
        s->irows_n=HY4_A(NT);
        if (!s->irows || !s->irows_n || !s->iscore_n) return false;
        int32_t *counts=ds4_gpu_tensor_contents(s->irows_n);
        if (!counts) return false;
        for (uint32_t p=0;p<NT;++p) counts[p]=hy4_index_count(p,span,g_hy4.kpool);
    }
    /* The trunk writes states 1..n. The draft prefix reads 0..n-1
     * with the checked predecessor in row 0. This view lives as long
     * as the session, including across pooled-view resets. */
    const char *direct=getenv("DS4_M1_DIRECT_STATE");
    s->direct_state=draft && direct && !strcmp(direct,"1");
    if (draft) s->mhin=HY4_A((C+s->direct_state)*E);
    /* Without MTP the final norm can reuse the retired attention output. */
    s->hnext=!draft ? s->ao : s->direct_state ?
        (g_hy4_lifetime.shift=s->mhin ? ds4_gpu_tensor_view(s->mhin,(uint64_t)E*4,(uint64_t)C*E*4) : NULL) :
        HY4_A(C*E);
#undef HY4_A
    ok = !g_hy4_lifetime.failed && s->hnext;
    s->index_period=hy4_pool_period(C,NT);
    const uint32_t index_rows=s->index_period ? s->index_period+C-1u : NT;
    if (s->index_period) HY4_DETAIL("hy4 index: %u live rows including wrap vs %u linear\n",index_rows,NT);
    uint64_t saved_keys=0;
    for (uint32_t il = 0; ok && il < NL+draft; il++) {
        const bool idx = il == NL || (g_hy4.indexed[il] && !g_hy4.window[il]);
        s->kbase[il] = 0;
        s->kcap[il] = hy4_kvring_on() && il < NL && g_hy4.window[il] ? hy4_kvring_cap(C, NT) : NT;
        const bool half=half_windows && il<NL && g_hy4.window[il];
        const uint64_t bytes=(uint64_t)s->kcap[il]*KD*4;
        if (half) saved_keys+=bytes;
        s->kcache[il] = half ? NULL : hy4_worker_alloc(bytes);
        ok = half || s->kcache[il] != NULL;
        s->kc16[il] = NULL;
        if (ok && ((hy4_kv16_on() && il < NL && g_hy4.window[il]) || ((hy4_fa2p_on() || getenv("HY4_KV16_IDX") != NULL) && idx))) {
            s->kc16[il] = hy4_worker_alloc((uint64_t)(s->kcap[il] + 64u) * KD * 2);
            ok = s->kc16[il] != NULL && ds4_gpu_tensor_fill_f32(s->kc16[il], 0.0f, (uint64_t)(s->kcap[il] + 64u) * KD / 2) != 0;
        }
        if (ok && idx && NT>span) {
            s->ivals[il] = hy4_worker_alloc((uint64_t)index_rows * IN * 4);
            s->igates[il] = hy4_worker_alloc((uint64_t)index_rows * IN * 4);
            s->ipool[il] = hy4_worker_alloc((uint64_t)NG * IN * 4);
            ok = s->ivals[il] && s->igates[il] && s->ipool[il];
        }
    }
    if (getenv("HY4_WIN_KC16_ONLY"))
        HY4_DETAIL("hy4 window: omitted %llu duplicate key bytes\n",(unsigned long long)saved_keys);
    for (uint32_t e = 0; ok && e < NPLE; e++) {
        const ds4_layer_weights *l = &w->layer[g_hy4.ple_layer[e]];
        s->ebias[e] = hy4_worker_alloc((uint64_t)(HC + 1) * E * 4);
        ok = s->ebias[e] && ds4_gpu_tensor_write(s->ebias[e], 0, tensor_data(m, l->hy4_engram_kv_b), (uint64_t)(HC + 1) * E * 4);
    }
    if (!ok) { fprintf(stderr, "hy4 spec: GPU buffers not allocated\n"); return false; }
    if (draft) { /* HY4_DRAFT_HEAD_BIN (llms 12-08): Neon's draft shortlist head -- header {0x48593444, K, n_embd, type 2 Q4_0 / 8 Q8_0}, K int32 ids, K rows;
         * Q4_0 rows widened to Q8_0 exactly (codes - 8 as int8, the same scale) so the per-head kernel runs them */
        const char *dp = getenv("HY4_DRAFT_HEAD_BIN");
        const char *prefix = getenv("DS4_M1_DRAFT_PREFIX");
        const char *ids=getenv("DS4_M1_DRAFT_IDS");
        if (ids && *ids) {
            if ((dp && *dp) || (prefix && *prefix) || !(hy4_format(m,w->output) & HY4_PACK4) ||
                !hy4_draft_ids(s,ids)) {
                fprintf(stderr,"hy4 draft: expected one sorted list of 32-aligned Q4U4 token IDs\n");
                return false;
            }
        } else if (prefix && *prefix) {
            char *end;
            unsigned long k = strtoul(prefix, &end, 10);
            if (*end || !k || k % 32 || k >= V-1024 || (dp && *dp) ||
                !(hy4_format(m,w->output) & HY4_PACK4)) {
                fprintf(stderr,"hy4 draft: use a 32-aligned prefix and the original Q4U4 head alone\n");
                return false;
            }
            s->dh_k=(uint32_t)k+1024;
            if (!hy4_draft_map(s,s->dh_k)) return false;
            for (uint32_t i=0; i<s->dh_k; ++i) s->dh_ids[i]=(int32_t)(i<k ? i : V-s->dh_k+i);
            fprintf(stderr,"hy4 draft: %lu + 1024 Q4U4 rows, verifier %u\n",k,V);
        } else if (dp && *dp) {
            FILE *df=fopen(dp,"rb");
            bool good=hy4_draft_file(s,df);
            if (df) fclose(df);
            if (!good) { fprintf(stderr,"hy4 spec: bad draft shortlist file %s\n",dp); return false; }
            fprintf(stderr,"hy4 spec: draft shortlist head %u rows (%s)\n",s->dh_k,dp);
        }
    }
    /* the act adapter, when HY4V_LORA names one: a named file that does not load stops the setup (a session must not run the base model unawares) */
    /* the 6-bit packs, when HY4_Q6U6_FILES names them (apply_q6u6.py) */
    if (!hy4q6_load(m)) return false;
    if (!hy4s_load_lora(s) || !hy4_once_load(s) || !hy4_recur_load(s)) return false;
    if (!g_recur.depth && !hy4_loop_load(C,NL)) return false;
    return !g_hy4_lifetime.failed;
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

/* An eight-token suffix through a real first draft can replace serial
 * proposals. Only index committed positions with at least one successor.
 * Every hit is checked against the current transcript and then verified
 * in the ordinary greedy target pass. */
static struct {
    uint32_t end[16384], next, hits, rows, accepted;
} g_echo;

static uint32_t hy4_echo_key(const int32_t *end) {
    uint32_t h=0;
    for (int i=-8;i<0;i++) h=(h^(uint32_t)end[i])*0x9e3779b1u;
    return h>>18;
}
static unsigned hy4_echo(int32_t *t, unsigned q, unsigned cap, bool action,
                         const int32_t *stop, unsigned nstop) {
    if (q<8 || cap<2 || t[q+1]>=120000 ||
        hy4_reply_ends(t[q+1],action,1,stop,nstop)) return 0;
    while (g_echo.next<=q) {
        unsigned i=g_echo.next++;
        g_echo.end[hy4_echo_key(t+i)]=i;
    }
    int32_t *end=t+q+2;
    unsigned from=g_echo.end[hy4_echo_key(end)];
    if (!from || memcmp(t+from-8,end-8,8*sizeof *t)) return 0;
    unsigned n=1;
    while (n<cap && from<=q) {
        int32_t tok=t[from++];
        if (tok>=120000 || hy4_reply_ends(tok,action,1,stop,nstop)) break;
        t[q+(++n)]=tok;
    }
    if (n==1) return 0;
    ++g_echo.hits;
    g_echo.rows+=n-1;
    return n;
}

static ds4_gpu_tensor *g_ga_out;
static uint32_t g_ga_host[128];

typedef struct { uint32_t ctx, chunk, draft; } hy4_serve_shape;
/* Only the first two tiles need guaranteed space for automatic
 * placement. Additional siblings can use the remainder of a bank. */
static unsigned g_hy4_tile_limit;
/* A tile and a triple compete for physical bytes, but only triples
 * count towards the user's incremental expert limit. */
static uint64_t g_hy4_spare, g_hy4_spare_experts;
static unsigned hy4_tile_cap(uint32_t nt,uint32_t c,bool streamed) {
    const char *p=getenv("DS4_M1_PREFILL_TILES");
    if(!p || getenv("DS4_M1_RECUR") || getenv("HY4_LOOP_FILE"))return 1;
    unsigned long k=streamed ? 8 : 1;
    if (strcmp(p,"auto")) {
        char *end;
        k=strtoul(p,&end,10);
        if (*end || k<1 || k>HY4_TILES) ds4_die("Hy4: expected auto or 1..16 prefill tiles");
    }
    const uint32_t possible=1+(nt-1)/c;
    return k<possible ? (unsigned)k : possible;
}
static uint64_t hy4_tile_x(uint64_t n) {
    return n*DS4_N_HC*DS4_N_EMBD*4;
}
static uint64_t hy4_tile_eg(uint64_t n) {
    return n*g_hy4.n_ple_layers*DS4_N_PLE_HEADS*DS4_N_PLE_HEAD_DIM*4;
}

static hy4_serve_shape hy4_serve_dimensions(void) {
    uint32_t ctx = 32768, C = 64, cap = 7;
    { const char *v = getenv("HY4V_CTX"); if (v && atoi(v) >= 1024) ctx = (uint32_t)atoi(v); }
    { const char *v = getenv("HY4_SERVE_CHUNK"); if (v && atoi(v) >= 1) C = (uint32_t)atoi(v); }
    { const char *v = getenv("HY4_DRAFT_CAP"); if (v && *v) cap = (uint32_t)atoi(v); }
    if (!DS4_N_NEXTN_PREDICT) cap = 0;
    if (cap > 15) cap = 15;
    if (C < cap + 1) C = cap + 1;
    if (C > HY4_PREFILL_MAX) C = HY4_PREFILL_MAX;
    if (C > ctx) C = ctx;
    return (hy4_serve_shape){ctx, C, cap};
}

#if defined(__APPLE__)
/* Price changes to the context-dependent caches against the measured 32k
 * preview. Only the requested resident n-gram payload counts toward the plan. */
static uint64_t hy4_context_storage(hy4_serve_shape shape, bool reference, bool extra) {
    const uint64_t nt = (uint64_t)shape.ctx + shape.draft + 2, c = shape.chunk;
    const uint64_t groups = nt / g_hy4.kpool + 1;
    const uint64_t kd = DS4_N_KV_LORA + DS4_N_ROT, in = DS4_N_INDEXER_HEAD_DIM;
    const bool half_windows=!reference && hy4_half_windows(shape.chunk);
    const uint64_t span=hy4_index_span();
    const uint32_t period=reference ? 0 : hy4_pool_period(shape.chunk,(uint32_t)nt);
    const uint64_t index_rows=period ? period+c-1 : nt;
    uint64_t lists=reference ? nt*c+groups*(3+2*c) :
        nt>span ? span*c+nt+groups*c : 0;
    uint64_t bytes=extra ? 0 : 4*(nt*(1+DS4_N_EMBD)+groups+lists);
    for (uint32_t il = 0; il < g_hy4.n_trunk + (shape.draft!=0); ++il) {
        const bool window = il < g_hy4.n_trunk && g_hy4.window[il];
        const bool indexed = il == g_hy4.n_trunk || (!window && g_hy4.indexed[il]);
        uint64_t rows = nt;
        if (window && (reference || hy4_kvring_on())) {
            rows = reference ? hy4_kvring_rows(shape.chunk, (uint32_t)nt, 0)
                             : hy4_kvring_cap(shape.chunk, (uint32_t)nt);
        }
        uint64_t before=bytes;
        if (!window || !half_windows) bytes += 4 * kd * rows;
        if (reference ? window : ((window && hy4_kv16_on()) ||
            (indexed && (hy4_fa2p_on() || getenv("HY4_KV16_IDX")))))
            bytes += 2 * kd * (rows + 64);
        if (indexed && (reference || nt>span)) bytes += 4 * in * (2*index_rows + groups);
        if(extra){
            const uint64_t delta=bytes-before;
            bytes=before;
            if(il>=ONCE_FIRST)for(unsigned k=0;k<RECUR_LANES;k++)
                if(il<hy4_recur_end(k,hy4_recur_depth(),getenv("DS4_M1_MIX")!=NULL))bytes+=delta;
        }
    }
    return bytes;
}

/* Admit the minimum under the original engine lock. At the first actual
 * allocation Darwin can have retired the previous worker's wired pages.
 * No bank may spend the difference until it appears in an actual sample. */
typedef struct {
    uint64_t base,tiled,full,wired,tile;
    unsigned optional;
    bool automatic;
} hy4_placement;
static hy4_placement g_hy4_placement;

/* One byte per layer. Zero maps the whole layer. Otherwise the
 * low six bits count groups of eight expert triples and bit six
 * closes a Metal buffer. Counts include every permanent slot once.
 * Fit on a generic binary-search trace with the previous number of
 * streamed layers. The mapped set and buffer boundaries can change. */
static const uint8_t hy4_equal_slots[24][41]={
    { 0,44,39,36,33,96,30,31,31,33,99,25,29,32,27,16,21,17,28,23,99,25,25,16,26,27,21,16,17,23,87,17,17,17,20,18,28,23,23,22,87}, /* 17 */
    { 0, 0,39,36,35,32,30,99,32,36,35,25,93,32,28,16,26,17,31,24,99,27,25,18,28,29,22,16,19,23,23,81,18,20,25,18,28,23,25,22,89}, /* 18 */
    { 0, 0, 0,39,35,34,33,101,32,36,39,25,32,100,28,17,26,17,32,24,35,27,91,18,28,29,22,16,19,23,90,17,20,20,27,19,30,24,25,24,90}, /* 19 */
    { 0, 0, 0, 0,39,34,33,101,34,36,43,29,32,101,34,17,26,19,32,27,102,27,28,18,28,29,22,16,19,26,90,17,20,20,27,19,32,28,25,24,90}, /* 20 */
    { 0, 0, 0, 0,42,34,101,38,35,37,43,29,34, 0,99,19,26,20,35,27,102,32,28,18,29,29,22,16,19,26,91,19,21,20,27,20,33,28,28,27,90}, /* 21 */
    { 0, 0, 0, 0,42,41,38,41,35,101, 0,29,34, 0,35,19,30,20,99,27,42,33,28,20,34,30,88,16,19,28,30,20,22,21,27,21,100,29,28,27,90}, /* 22 */
    { 0, 0, 0, 0,42,41,38, 0,104,38, 0,30,36, 0,36,19,30,20,99,29,42,35,28,20,34,30,90,16,22,28,30,21,22,23,27,23,100,32,31,32,96}, /* 23 */
    { 0, 0, 0, 0,46,45,41,111,41,42,49,37,108,47,40,19,33,22,105,33,42,38,34,23,37,99,29,16,24,28,33,24,25,29,99,29,38,33,32,32,101}, /* 24 */
    { 0, 0, 0, 0,46,45,43,111,47,43,49,37,108, 0,41,19,33,23,44,35,112,38,34,23,37,103,29,16,25,30,33,27,27,29,101,29,40,36,32,34,105}, /* 25 */
    { 0, 0, 0, 0, 0,45,42, 0,43,42, 0,37,108, 0, 0,19,33,22,44,35, 0,38,98,23,37,102,29,16,24,28,33,24,25,29,99,29,38,33,32,32,105}, /* 26 */
    { 0, 0, 0, 0,52,45,45,116,47,51, 0,40,112, 0, 0,26,33,24,44,35,115,38,101,27,37,39,30,16,29,32,105,28,29,29,39,35,106,38,42,38,105}, /* 27 */
    { 0, 0, 0, 0,52,45,45, 0,113,52, 0,45,114, 0, 0,27,34,26,45,36,116,39,37,29,38,42,98,16,29,36,42,30,29,31,105,37,45,40,42,43,106}, /* 28 */
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,19,30,20, 0,29, 0, 0,28,20,98, 0,26,16,22,28,94,21,22,26,27,21, 0,30,31,96, 0}, /* 29 */
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,19,30,22, 0,31, 0, 0,98,23, 0, 0,27,16,22,28,94,24,25,26,30,29, 0,33,31,96, 0}, /* 30 */
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,26,33,24, 0,35, 0, 0,101,27,37, 0,30,16,28,32,38,92,29,29,39,34, 0,38,42,102, 0}, /* 31 */
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,27,34,26, 0,36, 0, 0,107,29, 0, 0,36,16,29,36,107,30,29,31,42,39, 0,108,44,43,111}, /* 32 */
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,28,35,30, 0,102, 0, 0, 0,29, 0, 0,36,16,33,39,111,32,33,36,110,39, 0,44,48,48,111}, /* 33 */
    { 0, 0, 0, 0, 0,52, 0, 0, 0, 0, 0, 0, 0, 0, 0,28,45,34, 0,116, 0, 0, 0,30, 0, 0,37,17,39,39, 0,102,38,39,49,46,117,48,48,48,116}, /* 34 */
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,28, 0,33, 0, 0, 0, 0, 0,30, 0, 0,37,17,39,103, 0,38,38,47,113,44, 0,48,53,48,116}, /* 35 */
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,41, 0,34, 0, 0, 0, 0, 0,33, 0, 0,38,20,105,51, 0,38,42,47,114,49, 0,52,53,115, 0}, /* 36 */
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,41, 0,34, 0, 0, 0, 0, 0,38, 0, 0,45,20,105, 0, 0,38,45,47,50,113, 0, 0, 0, 0, 0}, /* 37 */
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,53, 0,44, 0, 0, 0, 0, 0,46, 0, 0, 0,20,111, 0, 0,38,45,53,53,113, 0, 0, 0, 0, 0}, /* 38 */
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,47, 0, 0, 0, 0, 0, 0, 0, 0, 0,20, 0, 0, 0,42,45,53, 0,113, 0, 0, 0, 0, 0}, /* 39 */
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,55, 0, 0, 0, 0, 0, 0, 0, 0, 0,33, 0, 0, 0,51,117, 0, 0, 0, 0, 0, 0, 0, 0}, /* 40 */
};

static unsigned hy4_unpack_slots(hy4_bank_span *v,const uint8_t *layout) {
    unsigned slab=0,row=0,first=0,start=0;
    for (unsigned il=0;il<41;++il) {
        unsigned c=layout[il];
        if (!c) continue;
        unsigned width=(c&63)*8;
        v[row++]=(hy4_bank_span){slab,start,width,0};
        start+=width;
        if (c&64) {
            while (first<row) v[first++].extent=start;
            ++slab;
            start=0;
        }
    }
    return slab;
}

static uint64_t hy4_place_experts(const ds4_model *m,hy4_vm_reading r,hy4_placement plan) {
    uint64_t planned=plan.base;
    const uint64_t full=plan.full,tiled=plan.tiled;
    const bool automatic=plan.automatic;
    g_hy4_stream.capacity = 1;
    /* The first bank is already included. Only the legacy page
     * owner path allocates external byte-per-page tags. */
    const char *opt=getenv("DS4_M1_EXPERT_CACHE_MIB");
    const uint64_t page=vm_kernel_page_size, unit=hy4_bank_bytes();
    const char *depth=getenv("DS4_M1_DEPTH_SLOTS");
    const bool packed_cache=g_hy4_lru.scratch && depth && (!strcmp(depth,"1") || !strcmp(depth,"2"));
    const uint64_t tags=packed_cache ? 0 : ((unit/page+page-1)/page)*page;
    const uint64_t stride=unit+tags;
    unsigned limit=0;
    uint64_t remainder=0;
    if (opt && *opt && !g_hy4_lru.pages && g_hy4_stream.layers) {
        char *end;
        unsigned long mib=strtoul(opt,&end,10);
        if (*end || mib>65536 || (HY4_STREAM_NE*HY4_STREAM_STRIDE)%page ||
            HY4_STREAM_MAX>UINT8_MAX) ds4_die("Hy4: invalid expert cache");
        g_hy4_stream.striped=getenv("DS4_M1_CACHE_STRIPE")!=NULL;
        limit=(unsigned)(((mib<<20)+unit)/stride);
        if (limit<g_hy4_stream.layers) remainder=((mib<<20)+unit)%stride;
        if (limit>g_hy4_stream.layers) limit=g_hy4_stream.layers;
        if (g_hy4_lru.flat && limit>4) limit=4;
    }
    const bool place=automatic && g_hy4_stream.layers==41 && !g_hy4_lru.shared.enabled &&
        !g_hy4_lru.mask_mode && !g_hy4_lru.budget.per_mille && !g_causal.rows;
    const bool direct=place && limit==41;
    if (direct && hy4_physical_fits(r,full)) {
        hy4_plan_stream(m,0);
        free(g_hy4_lru.scratch);
        g_hy4_lru.scratch=NULL;
        return full;
    }
    if (limit<2 || !hy4_physical_fits(r,planned)) return planned;
    uint64_t room=r.physical-4*HY4_GIB-hy4_used(r)-planned;
    unsigned n=(unsigned)((room+unit)/stride);
    if (n>limit) n=limit;
    unsigned target=limit;
    if (n<2) return planned;
    const char *wire=getenv("DS4_M1_HOLD_BANKS");
    /* Each directly mapped layer replaces
     * one cache bank, saving its tags and padding. Bit zero is layer 1.
     * These layouts change placement only, never which experts run. */
    const char *tier=getenv("DS4_M1_TIER");
    const bool sized=tier && atoi(tier) && packed_cache;
    const char *split=NULL;
    const uint8_t *joint=NULL;
    if (place && n>=(sized ? 17 : 29) && n<41) {
        /* Each digit gives a streamed layer's share in groups of 64.
         * The shares sum to the original capacity in every buffer. */
        static const struct { uint64_t mask; const char *shares; } layouts[]={
            {0x1fffffffffeull, "4433333333344323233543244322442333343344"},
            {0x1fffffffffcull, "444333344344323233543244322442333343344"},
            {0x1ffffdffffcull, "44433334434432323354345323442333343344"},
            {0x1fffffffff0ull, "4434444235423243544345323442333343344"},
            {0x1fffffffbf0ull, "443444234424243544355323443333344444"},
            {0x1efffdfdff8ull, "44444444354242435434532344333434444"},
            {0x1effffffbe0ull, "4444534442424354435542445333434444"},
            {0x1ffffeffff8ull, "5544545645652435444345525564534354445"},
            {0x1ffffffdff0ull, "544545556534364654355525564534354445"},
            {0x1ffffebbb60ull, "5455445343455355424454434354445"},
            {0x1ffffefdfe0ull, "5565565653436555355425564465454455"},
            {0x1fffffff960ull, "555557634364666465525564465454455"},
            {0x1effccb8000ull, "24344332344233333344"},
            {0x10fbfcb8800ull, "4243443443234333434"},
            {0x1affc9b8800ull, "43434644244634354445"},
            {0x12ffcdb8800ull, "43434664524564445456"},
            {0x12ffcdb8000ull, "3545764524564445456"},
            {0x10ffe83a920ull, "66574544752557455657"},
            {0x10ffe838000ull, "4544752557455657"},
            {0x10fdc878000ull, "575745357455657"},
            {0x10bb8828000ull, "65436545567"},
            {0xb9c828000ull, "7656365666"},
            {0x988820000ull, "663566"},
            {0x988000000ull, "4677"},
        };
        unsigned index=sized ? n-17 : 34-17;
        const char *mode=getenv("DS4_M1_REPARTITION");
        int policy=sized && mode ? atoi(mode) : 0;
        uint64_t mask=layouts[index].mask;
        if (policy==2) {
            joint=hy4_equal_slots[index];
            mask=0;
            for (unsigned i=0;i<41;i++) if (joint[i]) mask|=UINT64_C(1)<<i;
        } else if (policy) split=layouts[index].shares;
        hy4_plan_stream(m,mask);
        const unsigned mapped=41-g_hy4_stream.layers;
        n-=mapped;
        target-=mapped;
        planned=hy4_stream_bill(tiled);
        g_hy4_stream.capacity=1;
        g_hy4_stream.striped=getenv("DS4_M1_CACHE_STRIPE")!=NULL;
    }
    const uint64_t cost=n*stride-unit;
    const char *lazy=getenv("DS4_M1_LAZY_BANKS");
    if (g_hy4_lru.scratch && !g_hy4_lru.shared.enabled) {
        if (packed_cache) {
            g_hy4_lru.fold=depth[0]=='2';
            const char *fine=getenv("DS4_M1_TRIM_GROUPS");
            g_hy4_lru.fine=fine && atoi(fine);
            const char *even=getenv("DS4_M1_BALANCE");
            /* Only the full target can close every row. Mode 4 keeps
             * unequal slot widths and settles each remainder separately.
             * Mode 5 keeps warm pages. 6 finishes one layer at a time.
             * 7 minimizes completed layers lost on a local donation. */
            const char *whole=getenv("DS4_M1_WHOLE_GROW");
            if (whole && place && g_hy4_lru.fold && target==g_hy4_stream.layers &&
                !g_hy4_lru.flat && n<target && g_hy4_refill.direct &&
                (whole[0]>='1' && whole[0]<='8' && !whole[1])) {
                g_hy4_lru.whole=whole[0]-'0';
                if (g_hy4_lru.whole<4) {
                    joint=NULL;
                    split=NULL;
                    g_hy4_lru.fine=false;
                }
            }
            g_hy4_lru.slabs=joint ? hy4_unpack_slots(g_hy4_lru.span,joint) :
                hy4_bank_spans(g_hy4_lru.span,g_hy4_stream.layers,n,even && atoi(even));
            if (joint) HY4_DETAIL("hy4 joint slots: %u buffers for %u banks\n",g_hy4_lru.slabs,n);
            if (split) {
                hy4_bank_span *v=g_hy4_lru.span;
                for (unsigned i=0,start=0;i<g_hy4_stream.layers;i++) {
                    if (i && v[i-1].slab!=v[i].slab) start=0;
                    v[i].start=start;
                    v[i].keep=64*(split[i]-'0');
                    start+=v[i].keep;
                }
                fprintf(stderr,"hy4 shares: %s\n",split);
            }
            const char *v=getenv("DS4_M1_WEIGHT_REUSE");
            /* The sparse decode union is a noisy measurement. Give one
             * normalized prompt or verify batch an effective life of 64
             * observations. All actual hits stay pinned through reduction. */
            g_hy4_lru.energy=v && !strcmp(v,"energy");
            g_hy4_lru.weighted=v && !strcmp(v,"blend") ? 4 : v && !strcmp(v,"long") ? 3 : 2;
            if (g_hy4_lru.weighted==4) HY4_DETAIL("hy4 cache: blended demand\n");
            if (g_hy4_lru.weighted==3) HY4_DETAIL("hy4 cache: decay 63/64\n");
        }
        if (g_hy4_lru.slabs && place && g_hy4_lru.fold && n<target)
            g_hy4_stream.target_slots=target*HY4_SLOTS+(unsigned)(remainder/(3ull*HY4_STREAM_STRIDE));
        g_hy4_lru.hold=wire && !strcmp(wire,"1");
    }
    if (g_hy4_lru.hold || g_hy4_lru.slabs) g_hy4_stream.capacity=n;
    else if (lazy && !strcmp(lazy,"1") && g_hy4_lru.scratch && !g_hy4_lru.shared.enabled) {
        g_hy4_stream.ceiling=n;
        g_hy4_stream.peak_banks=1;
        const char *reclaim=getenv("DS4_M1_RECLAIM_BANKS");
        if (reclaim && !strcmp(reclaim,"1")) g_hy4_stream.protected_file=planned;
    } else g_hy4_stream.capacity=n;
    uint64_t bytes=planned+cost;
    if (!hy4_physical_fits(r,bytes)) return bytes;
    /* Reserve once. Decide how much goes to sibling tiles when the
     * first request is known, before any slab can own a live tag. */
    const uint64_t left=r.physical-4*HY4_GIB-hy4_used(r)-bytes;
    /* VERDICT 12-15 (JOURNAL 15:13, 15:18). Two identical-placement
     * replays saved 4801 and 4479 decode triples. The three-tile
     * challenge preserved the entire first group. */
    const char *fill=getenv("DS4_M1_FILL_ROOM");
    if (place && (!g_hy4_lru.whole || g_hy4_lru.whole>=3) && g_hy4_lru.slabs && fill && atoi(fill) &&
        (n<target || (atoi(fill)==2 && remainder>=8*3ull*HY4_STREAM_STRIDE))) {
        g_hy4_spare_experts=3ull*HY4_STREAM_STRIDE*(HY4_SLOTS-8);
        if (n==target && remainder<g_hy4_spare_experts) g_hy4_spare_experts=remainder;
        const uint64_t bound=plan.optional*plan.tile+g_hy4_spare_experts;
        g_hy4_spare=left<bound ? left : bound;
        bytes+=g_hy4_spare;
    }
    if (plan.optional) {
        unsigned slots=left/plan.tile<plan.optional ? (unsigned)(left/plan.tile) : plan.optional;
        g_hy4_tile_limit+=slots;
        if (!g_hy4_spare) bytes+=slots*plan.tile;
    }
    return bytes;
}

static hy4_memory_state *hy4_memory_plan(const ds4_model *m, bool resident_ngrams) {
    g_hy4_placement=(hy4_placement){0};
    g_hy4_tile_limit=0;
    g_hy4_spare=g_hy4_spare_experts=0;
    memset(&g_hy4_deferred,0,sizeof g_hy4_deferred);
    const char *on_submit=getenv("DS4_M1_FILL_SUBMIT");
    g_hy4_deferred.enabled=on_submit && atoi(on_submit);
    const hy4_serve_shape shape = hy4_serve_dimensions();
    /* The public 47,328,035,904-byte first shard requires 47.5 GiB at
     * admission on the workstation. m->size covers only the network,
     * rounded to a page. The 63 GB file-backed table is streamed by default. */
    const uint64_t reference_scratch = 47 * HY4_GIB + HY4_GIB / 2 - UINT64_C(47328035904);
    uint64_t planned=ds4_add_sat_u64(hy4_plan_views(m,shape.draft!=0),reference_scratch);
    if (getenv("DS4_M1_ONCE")) planned=ds4_add_sat_u64(planned,72ull<<20);
    ds4_array_ref a;
    if (model_get_array(m,"hy_v4_flash.engram.token_map",&a))
        planned=ds4_add_sat_u64(planned,ds4_add_sat_u64(sizeof g_hy4_ng,a.len*8));
    const uint64_t actual = hy4_context_storage(shape, false, false);
    if(hy4_recur_depth()){
        planned=ds4_add_sat_u64(planned,hy4_context_storage(shape,false,true));
        planned=ds4_add_sat_u64(planned,(12ull<<20)+shape.chunk*(uint64_t)(149536+(getenv("DS4_M1_MIX")?12288:0)));
    }
    const uint64_t base = hy4_context_storage((hy4_serve_shape){32768, 1024, 7}, true, false);
    if (actual > base) planned = ds4_add_sat_u64(planned, actual - base);
    /* The reference includes separate projection buffers and the 30 saved
     * key transposes. Debit an allocation only if its producer is gone.
     * Keep the 32K budget for larger contexts and experimental layouts. */
    const char *workspace=getenv("DS4_M1_REUSE_WORKSPACE");
    if (g_hy4_host.embedding && shape.ctx<=8192 && shape.chunk<=1024 &&
        !hy4_recur_depth() && !getenv("DS4_M1_RESPONSE") && !getenv("HY4_LOOP_FILE") &&
        workspace && !strcmp(workspace,"1") && hy4_wd_mode()==1 && g_wd_packed==1 &&
        DS4_N_EMBD==3072 && DS4_N_HEAD==64 && DS4_N_KEY_MLA==256 && DS4_N_VALUE_MLA==256 &&
        DS4_N_KV_LORA==512 && DS4_N_ROT==64 && g_hy4.n_latent==1536 &&
        g_ds4_shape.n_ff_dense==13824 && DS4_N_FF_EXP==1536 && DS4_N_EXPERT_USED==16) {
        const uint64_t C=shape.chunk;
        /* HY4_LEND, excluding the optional indexer. */
        const uint64_t freed=C*4*(6*3072+64*256+3*13824+2*16*1536);
        const uint64_t rows=(C+DS4_N_SWA+62u+63u)&~UINT64_C(63);
        uint64_t kv=rows*64*4*(192+256);
        for (unsigned l=0;l<g_hy4.n_trunk;l++) if (g_hy4.window[l])
            kv+=2ull*g_hy4.head_count[l]*192*512;
        /* Even the short-context configuration retains the greater of
         * 2.25 GiB and 1.5 GiB beyond every KV, state and index buffer. */
        uint64_t floor=ds4_add_sat_u64(actual,1536ull<<20);
        if (floor<(2304ull<<20)) floor=2304ull<<20;
        uint64_t savings=freed+kv;
        if (base>actual) savings+=base-actual;
        if (floor<reference_scratch) {
            if (savings>reference_scratch-floor) savings=reference_scratch-floor;
            planned-=savings;
            HY4_DETAIL("hy4 workspace: %llu MiB removed from 32K reference, %llu MiB priced\n",
                    (unsigned long long)(savings>>20),(unsigned long long)((reference_scratch-savings)>>20));
        }
    }
    /* The reference scratch includes 1024 rows. Larger explicit chunks
     * pay separately for transient activations, expert and attention work.
     * This allowance is independent of the KV and index prices above. */
    if (shape.chunk>1024u)
        planned=ds4_add_sat_u64(planned,(shape.chunk-1024u)*(UINT64_C(3)<<20));
    if (resident_ngrams && m->ngram_tensor)
        planned = ds4_add_sat_u64(planned, m->ngram_tensor->bytes);
    /* VERDICT 12-13 (JOURNAL 04:38): 3.09x and 6.01x on paired warm
     * requests. Cold sign differs. For persistent workers. */
    const char *stream = getenv("DS4_M1_STREAM_LAYERS");
    if (getenv("DS4_M1_POOL") && stream) {
        /* VERDICT 12-13 (JOURNAL 08:50) Two live four-bank repairs
         * preserved routes and tokens. Fewer bytes, opt-in only. */
        const char *weighted=getenv("DS4_M1_WEIGHT_REUSE");
        g_hy4_lru.weighted=weighted && !strcmp(weighted,"1") ? 1u :
                            weighted && !strcmp(weighted,"2") ? 2u : 0u;
        if (g_hy4_lru.weighted==2) fprintf(stderr,"hy4 reuse: normalized per-layer demand\n");
        /* VERDICT 12-13 (JOURNAL 10:08) At four banks the two traces saved
         * 4.49/3.99 GB of reads but exchanged 165/180 GB. Both fills slowed. */
        const char *global=getenv("DS4_M1_GLOBAL_REUSE");
        /* VERDICT 12-13 (JOURNAL 10:40) Direct lookup kept both route
         * streams and removed 344 GB of exchanges. The simpler banked
         * path was quicker overall. Experimental only. */
        g_hy4_lru.flat=global && !strcmp(global,"2");
        g_hy4_lru.shared.enabled=g_hy4_lru.flat || (global && !strcmp(global,"1"));
        /* VERDICT 12-13 (JOURNAL 18:49,18:52): both applications matched
         * all 589 generated IDs and expert bytes at chunks 256 and 512.
         * 506050 selected positions issued early. No isolated speed claim. */
        const char *mode=getenv("DS4_M1_HIT_FIRST");
        g_hy4_lru.tile_mode=!mode ? 0 : !strcmp(mode,"1") ? 1 : !strcmp(mode,"2") ? 2 : 0;
        const char *split=getenv("DS4_M1_HIT_GATES");
        g_hy4_lru.split=g_hy4_lru.tile_mode==1 && split ? atoi(split) : 0;
        /* VERDICT 12-16 (JOURNAL 22:01 leadlock). All 2960 route
         * and miss records matched. Both timings lost, leave opt-in. */
        const char *start=getenv("DS4_M1_HEAD_START");
        g_hy4_lru.head_start=start && atoi(start);
        const char *rotate=getenv("DS4_M1_REUSE_CYCLE");
        if (rotate) {
            g_hy4_lru.core=strstr(rotate,"core")!=NULL;
            if (!strcmp(rotate,"core")) g_hy4_lru.period=1;
            else if (atoi(rotate)>1) g_hy4_lru.period=(unsigned)atoi(rotate);
        }
        const char *budget=getenv("DS4_M1_DROP_PER_MILLE");
        if (budget && *budget) {
            char *end;
            unsigned long value=strtoul(budget,&end,10);
            if (*end || value>1000 || (value && g_hy4_lru.shared.enabled))
                ds4_die("Hy4: expected 0..1000 in banked mode for DS4_M1_DROP_PER_MILLE");
            g_hy4_lru.budget.per_mille=(unsigned)value;
        }
        /* VERDICT 12-13 (JOURNAL 20:24): loss=35 transferred to the
         * colour repair. The bound applies to routing mass only. */
        const char *map=getenv("DS4_M1_CORE");
        const char *caps=getenv("DS4_M1_PREFIX_LIMITS");
        const char *carry=getenv("DS4_M1_CARRY_PER_MILLE");
        if (caps || (carry && *carry)) {
            if (carry && *carry) {
                char *end;
                unsigned long r=strtoul(carry,&end,10);
                if (caps || *end || !r || r>80) ds4_die("Hy4: carry requires 1..80, without prefix limits");
                for (unsigned l=1;l<=41;l++) g_causal.limit[l]=(int)r;
                g_causal.carry=true;
            }
            if ((caps && !hy4_limits(caps,g_causal.limit)) || g_hy4_lru.budget.per_mille ||
                (map && *map) || g_hy4_lru.shared.enabled || g_hy4.n_trunk!=42)
                ds4_die("Hy4: expected 41 prefix limits and banked routing alone");
            g_causal.nt=shape.ctx+shape.draft+2;
            g_causal.rows=hy4_history_rows(shape.chunk,g_causal.nt);
            size_t copies=getenv("DS4_M1_RECUR") ? RECUR_LANES+1 : getenv("HY4_LOOP_FILE") ? 2 : 1;
            size_t records=41*copies*g_causal.rows;
            planned=ds4_add_sat_u64(planned,records*sizeof(hy4_seen));
            g_causal.cells=calloc(records,sizeof(hy4_seen));
            if (!g_causal.cells) ds4_die("Hy4: prefix memory");
        }
        if (map && *map) {
            if (g_hy4_lru.budget.per_mille || g_ds4_shape.n_leading_dense!=1 || HY4_STREAM_MAX<=41)
                ds4_die("Hy4: the core requires one dense layer and no read budget");
            FILE *fp=fopen(map,"rb");
            if (!fp || fread(g_hy4_lru.mask+1,HY4_SLOTS,41,fp)!=41 ||
                fgetc(fp)!=EOF || ferror(fp)) ds4_die("Hy4: expected 41 x 512 byte mask");
            fclose(fp);
            const char *p=getenv("DS4_M1_CORE_KEEP");
            g_hy4_lru.mask_mode=!p ? 1 : !strcmp(p,"top") ? 2 : !strcmp(p,"empty") ? 3 :
                !strcmp(p,"missing") ? 4 : !strncmp(p,"loss=",5) ? 5 : !strncmp(p,"price=",6) ? 6 : 0;
            if (!g_hy4_lru.mask_mode) ds4_die("Hy4: expected top, empty, missing, loss=0..999 or price=PATH for DS4_M1_CORE_KEEP");
            if (g_hy4_lru.mask_mode==6) {
                fp=fopen(p+6,"rb");
                if (!fp || fread(g_hy4_lru.threshold+1,sizeof(float)*HY4_SLOTS,41,fp)!=41 ||
                    fgetc(fp)!=EOF || ferror(fp)) ds4_die("Hy4: expected 41 x 512 float thresholds");
                fclose(fp);
                for (unsigned l=1;l<=41;l++) for (unsigned j=0;j<HY4_SLOTS;j++) {
                    uint32_t bits;
                    memcpy(&bits,&g_hy4_lru.threshold[l][j],sizeof bits);
                    if (bits>=0x7f800000u) ds4_die("Hy4: invalid threshold");
                }
            }
            if (g_hy4_lru.mask_mode==5) {
                char *end;
                unsigned long loss=strtoul(p+5,&end,10);
                if (end==p+5 || *end || loss>=1000) ds4_die("Hy4: expected loss=0..999");
                g_hy4_lru.spill_per_mille=(unsigned)loss;
            }
            unsigned live=0;
            for (unsigned l=1;l<=41;++l) {
                unsigned used=0;
                for (unsigned j=0;j<HY4_SLOTS;++j) {
                    if (g_hy4_lru.mask[l][j]>1) ds4_die("Hy4: expected binary expert membership");
                    used+=g_hy4_lru.mask[l][j];
                }
                if (!used) ds4_die("Hy4: empty expert layer");
                live+=used;
            }
            fprintf(stderr,"hy4 core: %u resident candidates, mode %u\n",live,g_hy4_lru.mask_mode);
        }
        const char *window=getenv("DS4_M1_READ_WINDOW");
        char *end=NULL;
        unsigned long width=window ? strtoul(window,&end,10) : 1;
        if ((end && *end) || !width || width>HY4_EVENTS)
            ds4_die("Hy4: expected 1..32 simultaneous expert reads");
        size_t n=hy4_io_setup((unsigned)width,HY4_STREAM_STRIDE,vm_kernel_page_size);
        const char *pages=getenv("DS4_M1_PAGE_STREAM");
        g_hy4_lru.pages=pages && !strcmp(pages,"1") && !g_hy4_lru.shared.enabled && !getenv("DS4_M1_RESIDENT_CORE");
        if (!*stream || !strcmp(stream,"0")) {
            g_hy4_lru.pages=false;
            n=0;
        } else if (g_hy4_lru.pages) {
            /* A single live bank owns all three page ranges. Metal
             * consumes its file-relative offsets without remapping. */
            n=0;
            fprintf(stderr,"hy4 single bank: page-aligned reads into final Metal storage\n");
        } else {
            const char *slots=getenv("DS4_M1_DIRECT_SLOTS");
            if (slots && !strcmp(slots,"1")) {
                /* Shared-bank exchanges can still require one record. */
                g_hy4_refill.direct=true;
                const char *order=getenv("DS4_M1_FILE_ORDER");
                g_hy4_lru.coalesce=order ? atoi(order) : 0;
                const char *hold=getenv("DS4_M1_TILE_KEEP");
                g_hy4_lru.keep_tiles=g_hy4_lru.coalesce && hold ? atoi(hold) : 0;
                /* VERDICT 12-15 (JOURNAL 07:36) pumpfixed, same 320 tokens
                 * and 2560 routed rows. Earlier submission, no speed claim. */
                const char *prime=getenv("DS4_M1_READ_FIRST");
                g_hy4_lru.prime=width>1 && prime && atoi(prime);
                const char *pipe=getenv("DS4_M1_STREAM_DOWN");
                if (width>1 && pipe) g_hy4_lru.pipeline=atoi(pipe)&3;
                const char *flow=getenv("DS4_M1_PROMPT_FLOW");
                g_hy4_lru.flow=(g_hy4_lru.pipeline&2) && flow && atoi(flow);
                const char *pad=getenv("DS4_M1_SECTOR_READ");
                g_hy4_lru.sectors=pad && atoi(pad) && !g_hy4_lru.shared.enabled && !g_hy4_lru.flat;
                n=HY4_STREAM_STRIDE;
                if (g_hy4_lru.sectors) planned=ds4_add_sat_u64(planned,HY4_SECTOR_MAX*HY4_SECTOR_PITCH);
                HY4_DETAIL("hy4 slots: direct expert reads into pinned slots\n");
            }
            if (posix_memalign((void **)&g_hy4_lru.scratch,vm_kernel_page_size,n))
                ds4_die("Hy4: cannot allocate staging scratch");
        }
        planned=ds4_add_sat_u64(planned,n+sizeof g_hy4_lru+sizeof g_hy4_io+sizeof g_hy4_refill);
    }
    const bool automatic=stream && !strcmp(stream,"auto");
    hy4_plan_stream(m,hy4_stream_bits(automatic ? "all" : stream));
    /* VERDICT 12-13 (JOURNAL 21:45): three AMD replay controls agree,
     * but priced routing with response solved 0/2 repairs. Keep off. */
    g_hy4_response.file=getenv("DS4_M1_RESPONSE");
    if (g_hy4_response.file) {
        if (g_hy4_lru.mask_mode!=6 || g_hy4.n_latent!=HY4_RANK_D || DS4_N_EXPERT!=HY4_RANK_E)
            ds4_die("Hy4: response requires 1536 latent, 512 experts and price routing");
        planned=ds4_add_sat_u64(planned,41ull*2*HY4_RANK_N*(2*HY4_RANK_D+HY4_RANK_E));
    }
    if ((g_hy4_lru.mask_mode || g_causal.rows) && g_hy4_stream.layers!=41)
        ds4_die("Hy4: the core requires all 41 streamed layers");
    /* Across-chunk grouping buys fewer SSD refills. A mapped model
     * needs just its primary tile. Price the same choice we allocate. */
    const uint64_t tile=hy4_tile_x(shape.chunk)+hy4_tile_eg(shape.chunk);
    const uint32_t nt=shape.ctx+shape.draft+2;
    const uint64_t full=ds4_add_sat_u64(planned,tile*(hy4_tile_cap(nt,shape.chunk,false)-1));
    const char *resident=getenv("DS4_M1_RESIDENT_CORE");
    const char *fit=getenv("DS4_M1_FIT_TILES");
    unsigned tiles=hy4_tile_cap(nt,shape.chunk,true), optional=0;
    if (tiles>2 && automatic && !resident && fit && atoi(fit) &&
        !strcmp(getenv("DS4_M1_PREFILL_TILES"),"auto")) {
        optional=tiles-2;
        g_hy4_tile_limit=tiles=2;
    }
    const uint64_t tiled=g_hy4_stream.layers ?
        ds4_add_sat_u64(planned,tile*(tiles-1)) : full;
    planned=hy4_stream_bill(tiled);
    if (resident && (!strcmp(resident,"1") || !strcmp(resident,"2"))) {
        g_hy4_stream.repair=resident[0]=='2' && g_hy4_lru.mask_mode==5;
        const char *flex=getenv("DS4_M1_DEMAND_CORE");
        if (flex && !strcmp(flex,"1")) {
            if (!g_hy4_stream.repair || g_hy4_lru.spill_per_mille)
                ds4_die("Hy4: live retention requires full correction");
            g_hy4_stream.flex=true;
            g_hy4_stream.cap_bytes=41ull*512*3*HY4_STREAM_STRIDE;
            const char *path=getenv("DS4_M1_VISIT_PRIOR");
            if (path && *path) {
                FILE *f=fopen(path,"rb");
                if (!f || fread(&g_hy4_stream.prior[1],sizeof(g_hy4_stream.prior[0]),41,f)!=41 ||
                    fgetc(f)!=EOF || ferror(f)) ds4_die("Hy4: expected a complete 41x512 visit prior");
                fclose(f);
                for (unsigned i=1;i<=41;i++) for (unsigned j=0;j<512;j++)
                    if (g_hy4_stream.prior[i][j]>(8u<<24)) ds4_die("Hy4: bad visit prior");
                g_hy4_stream.promote=true;
            }
        }
        if (g_hy4_stream.repair && (!g_hy4_lru.scratch || !g_hy4_stream.overlap || g_hy4_lru.flat))
            ds4_die("Hy4: resident correction needs one independent streaming bank");
        if ((!g_hy4_stream.repair && g_hy4_lru.mask_mode!=1) || g_hy4_stream.layers!=41 ||
            g_causal.rows || g_hy4_lru.shared.enabled)
            ds4_die("Hy4: resident core requires a static 41-layer mask");
        g_hy4_stream.resident_core=true;
        const char *routes=getenv("DS4_M1_ROUTES");
        if (routes && routes[0] && !routes[1] && routes[0]>='1' && routes[0]<='5') {
            g_hy4_stream.router=(unsigned)(routes[0]-'0');
            g_hy4_stream.trail=hy4_worker_alloc(41*128);
            if (!g_hy4_stream.trail) ds4_die("Hy4: router history allocation failed");
            fprintf(stderr,"hy4 resident router: %u\n",g_hy4_stream.router);
        }
        const char *feed=getenv("DS4_M1_FEED_REFILL");
        if (feed && *feed) {
            char *end;
            unsigned long long bits=strtoull(feed,&end,16);
            if (*end || bits>>41 || !g_hy4_stream.repair || !g_hy4_stream.router || g_hy4_stream.flex)
                ds4_die("Hy4: FEED_REFILL needs a fixed resident router and 41-bit hex set, layer 1 in bit 0");
            g_hy4_stream.feed_resident=((UINT64_C(1)<<41)-1)^bits;
        }
        const char *scale=getenv("DS4_M1_CORE_RMS");
        g_hy4_stream.preserve_rms=scale && !strcmp(scale,"1");
        g_hy4_stream.retain=resident[0]=='2';
        if (!g_hy4_stream.retain) g_hy4_stream.overlap=false;
        g_hy4_stream.capacity=42; /* slot zero unused */
        /* The streaming charge already includes one full reusable bank.
         * Replace exactly that payload and charge the rounded ends. */
        uint64_t bytes=sizeof g_hy4_stream;
        for (unsigned l=1;l<=41;++l) {
            uint16_t n=hy4_deck_index(g_hy4_stream.slot_of[l],g_hy4_lru.mask[l]);
            g_hy4_stream.width[l]=n;
            bytes+=3ull*n*HY4_STREAM_STRIDE+vm_kernel_page_size;
        }
        const uint64_t one=3ull*HY4_STREAM_NE*HY4_STREAM_STRIDE;
        if (planned<one) ds4_die("Hy4: resident budget underflow");
        planned=ds4_add_sat_u64(g_hy4_stream.retain ? planned : planned-one,bytes);
    }
    hy4_vm_reading r;
    const int lock=hy4_memory_claim(&r,planned);
    if (g_hy4_stream.resident_core || !g_hy4_stream.layers)
        return hy4_memory_start(lock,r,planned);
    hy4_placement plan={planned,tiled,full,r.wired,tile,optional,automatic};
    const char *late=getenv("DS4_M1_PLACE_LATE");
    if (automatic && late && !strcmp(late,"1")) g_hy4_placement=plan;
    else planned=hy4_place_experts(m,r,plan);
    return hy4_memory_start(lock,r,planned);
}
#endif

/* A tile owns just its live residual streams and its gathered n-grams.
 * Other scratch lives for one dispatch sequence. Slot zero borrows the
 * existing buffers. Each layer processes its own KV rows in time order. */
typedef struct { ds4_gpu_tensor *x,*eg; float *host; } hy4_tile;
static struct {
    hy4_tile bank[HY4_TILES];
    hy4_span span[HY4_TILES];
    unsigned cap,count,index,allocated;
    unsigned long long groups,tiles,joined;
    bool queue;
} g_tiles;
static void hy4_bind(hy4_spec_ctx *s,unsigned i) {
    hy4_tile *b=&g_tiles.bank[i];
    s->x=b->x; s->erows=b->eg; s->rb=b->host;
}
static void hy4_tiles_free(void) {
    for (unsigned i=1;i<g_tiles.allocated;i++) {
        ds4_gpu_tensor_free(g_tiles.bank[i].x);
        ds4_gpu_tensor_free(g_tiles.bank[i].eg);
    }
    memset(&g_tiles,0,sizeof g_tiles);
}
static void hy4_tiles_init(hy4_spec_ctx *s) {
    g_tiles.cap=hy4_tile_cap(s->NT,s->C,g_hy4_stream.layers!=0);
    if (g_hy4_tile_limit && g_tiles.cap>g_hy4_tile_limit) g_tiles.cap=g_hy4_tile_limit;
    const char *queue=getenv("DS4_M1_TILE_QUEUE");
    g_tiles.queue=queue && atoi(queue);
    g_tiles.bank[0]=(hy4_tile){s->x,s->erows,s->rb};
    g_tiles.allocated=1;
}
/* Delay just the slabs until the first request. All sibling tiles
 * needed for that wave have precedence over incremental slots. The
 * same space is reused for later turns, always in causal order. */
static bool hy4_open_cache(hy4_spec_ctx *s, uint32_t rows, uint32_t split) {
    if (g_hy4_spare) {
        uint64_t left=g_hy4_spare;
        if (g_hy4_tile_limit && g_tiles.cap>2) {
            unsigned wanted=hy4_spans(g_tiles.span,g_tiles.cap,0,rows,s->C,split);
            if (wanted<2) wanted=2;
            const uint64_t tile=hy4_tile_x(s->C)+hy4_tile_eg(s->C);
            left-=tile*(wanted-2);
            g_tiles.cap=wanted;
        }
        const uint64_t triple=3ull*HY4_STREAM_STRIDE;
        if (left>g_hy4_spare_experts) left=g_hy4_spare_experts;
        unsigned slots=(unsigned)(left/triple);
        unsigned add=hy4_budget_slots(slots);
        HY4_DETAIL("hy4 spare: %u extra experts, %llu bytes from %llu\n",add,
                (unsigned long long)(add*triple),(unsigned long long)left);
        g_hy4_spare=0;
    }
    if (g_hy4_tile_limit && g_tiles.cap>=2) HY4_DETAIL("hy4 placement: %u prompt tiles, %llu MiB priced after expert placement\n",
            g_tiles.cap,(unsigned long long)((g_tiles.cap-2)*(hy4_tile_x(s->C)+hy4_tile_eg(s->C))>>20));
    if (g_hy4_stream.count && !g_hy4_stream.resident_core && !g_hy4_stream.retain &&
        (g_hy4_lru.hold || g_hy4_lru.slabs)) {
        hy4_page_rows(g_hy4_lru.span,g_hy4_stream.layers);
        if (g_hy4_lru.whole>=8) hy4_windows();
        const unsigned n=g_hy4_lru.slabs ? g_hy4_lru.slabs : g_hy4_stream.capacity;
        for (unsigned i=0,row=0;i<n;i++) {
            unsigned extent=HY4_SLOTS;
            if (g_hy4_lru.slabs) {
                while (g_hy4_lru.span[row].slab!=i) ++row;
                extent=g_hy4_lru.span[row].extent;
            }
            const uint64_t bytes=3ull*(extent*HY4_STREAM_STRIDE+vm_kernel_page_size);
            g_hy4_stream.banks[i]=hy4_alloc_slab(bytes,NULL);
            if (!g_hy4_stream.banks[i]) return false;
        }
        HY4_DETAIL("hy4 cache: %u buffers over %u layers, %u bank equivalents, depth %u\n",
                n,g_hy4_stream.layers,g_hy4_stream.capacity,g_hy4_lru.slabs);
    }
    const char *pin=getenv("HY4_SESS_RESIDENCY");
    if ((pin && atoi(pin)) || g_hy4_lru.hold) {
        static ds4_gpu_tensor *set[6*(DS4_MAX_LAYER+1)];
        unsigned n=0;
        if (pin && atoi(pin)) for (unsigned l=0;l<g_hy4.n_trunk+(s->verify>1);l++) {
            if (s->kcache[l]) set[n++]=s->kcache[l];
            if (s->kc16[l]) set[n++]=s->kc16[l];
            if (s->ivals[l]) set[n++]=s->ivals[l];
            if (s->igates[l]) set[n++]=s->igates[l];
            if (s->ipool[l]) set[n++]=s->ipool[l];
        }
        if (g_hy4_stream.resident_core)
            for (unsigned l=1;l<=41;l++) set[n++]=g_hy4_stream.banks[l];
        else if (g_hy4_lru.hold) {
            unsigned banks=g_hy4_lru.slabs ? g_hy4_lru.slabs : g_hy4_stream.capacity;
            for (unsigned i=0;i<banks;i++) set[n++]=g_hy4_stream.banks[i];
        }
        const int ok=ds4_gpu_weight_residency(set,n);
        fprintf(stderr,"hy4 residency: %u session caches in a residency set (%s)\n",n,ok ? "ok" : "FAILED");
    }
    return true;
}
static uint64_t hy4_cache_bytes(void) {
    unsigned banks=g_hy4_lru.slabs ? g_hy4_lru.slabs : g_hy4_stream.capacity;
    uint64_t bytes=0;
    for (unsigned i=0;i<banks;i++) if (g_hy4_stream.banks[i])
        bytes+=ds4_gpu_tensor_bytes(g_hy4_stream.banks[i]);
    return bytes;
}

/* A set of sibling tiles borrows slots once per layer. The final
 * layer runs around the head and draft, which use no streamed slots.
 * Dropping or resizing the slab revokes the entire borrowed view. */
static void hy4_begin_tile(hy4_spec_ctx *s,unsigned i,bool final) {
    if (!i) g_hy4_lru.live=0;
    g_hy4_lru.left=g_tiles.count>1 && !g_hy4_stream.resident_core &&
        g_hy4_lru.keep_tiles>=(final ? 3u:1u) ? g_tiles.count-i : 0;
    hy4_bind(s,i);
}

/* Run through the penultimate layer. The final layer, head, and draft
 * consume the resulting tiles in order inside the normal feed loop. */
static bool hy4_across(hy4_spec_ctx *s,uint32_t p,uint32_t end,uint32_t split) {
    g_tiles.count=hy4_spans(g_tiles.span,g_tiles.cap,p,end,s->C,split);
    g_tiles.index=0;
    /* Retain only the high water mark of actual prompt groups. On a
     * failed optional allocation the next span starts a new group. */
    while (g_tiles.allocated<g_tiles.count) {
        hy4_tile *b=&g_tiles.bank[g_tiles.allocated];
        b->x=ds4_gpu_tensor_alloc(hy4_tile_x(s->C));
        b->eg=ds4_gpu_tensor_alloc(hy4_tile_eg(s->C));
        b->host=s->erows_direct && b->eg ? ds4_gpu_tensor_contents(b->eg) : s->rb;
        if (!b->x || !b->eg || !b->host) {
            ds4_gpu_tensor_free(b->x);
            ds4_gpu_tensor_free(b->eg);
            *b=(hy4_tile){0};
            g_tiles.count=g_tiles.cap=g_tiles.allocated;
            break;
        }
        ++g_tiles.allocated;
    }
    if(g_tiles.count<2)return true;
    g_tiles.groups++;
    g_tiles.tiles+=g_tiles.count;
    bool ok=true;
    for(unsigned il=0;ok && il+1<g_hy4.n_trunk;il++) {
        for(unsigned i=0;ok && i<g_tiles.count;i++) {
            const hy4_span span=g_tiles.span[i];
            hy4_begin_tile(s,i,false);
            /* Tile zero's embedding storage is reused by each new tile.
             * After layer zero, all scratch reuse is in Metal order. The
             * streamed router still fences every host-written expert plan. */
            bool chain=g_tiles.queue && il;
            if (!chain || (il==1 && !i))
                HY4_STEP(ds4_gpu_begin_commands(),"prefill layer begin");
            if(!il) HY4_STEP(hy4s_inputs(s,span.pos,span.n,0),"prefill inputs");
            HY4_STEP(hy4s_layers(s,span.pos,span.n,il,il+1),"prefill tile");
            if (!chain || (il+2==g_hy4.n_trunk && i+1==g_tiles.count))
                HY4_STEP(ds4_gpu_end_commands(),"prefill layer end");
            else {
                ++g_tiles.joined;
                if (i+1==g_tiles.count && (!hy4_flush_layers() || (il+1)%hy4_flush_layers()))
                    HY4_STEP(ds4_gpu_flush_commands(),"issue prefill layer");
            }
            hy4s_free_views(s);
        }
        g_hy4_lru.live=g_hy4_lru.left=0;
    }
    hy4_bind(s,0);
    return ok;
}

/* The serialized state ends at the built-in tool prompt. There is no
 * task, logits, sampled token, physical cache or draft proposal here.
 * Both cold and restored runs start the task at the same tile boundary. */
#include <CommonCrypto/CommonDigest.h>
#include <crt_externs.h>
#include <sys/uio.h>
static void hy4_identity(CC_SHA256_CTX *h,const struct stat *st) {
    const uint64_t id[]={st->st_dev,st->st_ino,st->st_size,
                         st->st_mtimespec.tv_sec,st->st_mtimespec.tv_nsec};
    CC_SHA256_Update(h,id,sizeof id);
}
static bool hy4_startup_image(hy4_spec_ctx *s,hy4_state_ring states,
                              const char *path,uint32_t n,bool save) {
    /* A complete pool consumes its values and gates. A partial pool
     * still needs its inputs. The draft has just one predecessor. */
    struct iovec span[6*DS4_MAX_LAYER+2];
    const size_t q=DS4_N_INDEXER_HEAD_DIM*4, k=n*(DS4_N_KV_LORA+DS4_N_ROT);
    const unsigned groups=n/g_hy4.kpool, tail=n%g_hy4.kpool;
    int count=0;
    for (unsigned i=0;i<=g_hy4.n_trunk;i++) {
        if (s->kcache[i]) span[count++]=(struct iovec){ds4_gpu_tensor_contents(s->kcache[i]),k*4};
        if (s->kc16[i]) span[count++]=(struct iovec){ds4_gpu_tensor_contents(s->kc16[i]),k*2};
        if (s->ipool[i]) {
            if (groups) span[count++]=(struct iovec){ds4_gpu_tensor_contents(s->ipool[i]),groups*q};
            if (tail) {
                const size_t at=(n-tail)*q;
                span[count++]=(struct iovec){(char *)ds4_gpu_tensor_contents(s->ivals[i])+at,tail*q};
                span[count++]=(struct iovec){(char *)ds4_gpu_tensor_contents(s->igates[i])+at,tail*q};
            }
        }
    }
    span[count++]=(struct iovec){hy4_state_at(states,n-1),states.width*4};
    /* First task row n inherits exactly one logical predecessor per
     * active layer unless it starts a new block. Boot has no loop lane. */
    if (g_causal.rows && hy4_continues(g_causal.carry,n))
        for (unsigned l=1;l<=41;l++) if (g_causal.limit[l]>0)
            span[count++]=(struct iovec){g_causal.cells+(size_t)(l-1)*g_causal.rows+n-1,sizeof(hy4_seen)};
    size_t bytes=0;
    CC_SHA256_CTX hash;
    CC_SHA256_Init(&hash);
    for (int i=0;i<count;i++) {
        bytes+=span[i].iov_len;
        CC_SHA256_Update(&hash,&span[i].iov_len,sizeof(size_t));
    }
    /* Bind the image to the executable, Metal compiler input, two
     * mapped files, switches, sidecar identities and exact system IDs. */
    char exe[PROC_PIDPATHINFO_MAXSIZE];
    struct stat st;
    if (proc_pidpath(getpid(),exe,sizeof exe)<=0 || stat(exe,&st)) return false;
    hy4_identity(&hash,&st);
    const int fd[]={s->m->hy4_source-1,s->m->ngram_fd};
    for(unsigned i=0;i<2;i++) {
        if (fstat(fd[i],&st)) return false;
        hy4_identity(&hash,&st);
    }
    CC_SHA256_Update(&hash,ds4_gpu_source_id(),CC_SHA256_DIGEST_LENGTH);
    CC_SHA256_Update(&hash,s->toks,n*sizeof(*s->toks));
    for (char **e=*_NSGetEnviron();*e;e++) {
        if (strncmp(*e,"DS4_",4) && strncmp(*e,"HY4",3) && strncmp(*e,"LLMS_DS4",8) && strncmp(*e,"NEON_",5)) continue;
        if (!strncmp(*e,"DS4_M1_BOOT=",12)) continue;
        CC_SHA256_Update(&hash,*e,strlen(*e)+1);
        const char *p=strchr(*e,'=');
        if (p && p[1]=='/' && !stat(p+1,&st) && S_ISREG(st.st_mode)) hy4_identity(&hash,&st);
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    const size_t total=bytes+sizeof digest;
    int f=open(path,O_CLOEXEC|O_NOFOLLOW|(save ? O_CREAT|O_WRONLY|O_EXCL : O_RDONLY|O_NONBLOCK),0600);
    if (f<0) return false;
    bool ok=false;
    if (save) {
        for (int i=0;i<count;i++) CC_SHA256_Update(&hash,span[i].iov_base,span[i].iov_len);
        CC_SHA256_Final(digest,&hash);
        span[count++]=(struct iovec){digest,sizeof digest};
        ok=writev(f,span,count)==(ssize_t)total;
    } else if (!fstat(f,&st) && S_ISREG(st.st_mode) && st.st_size==(off_t)total) {
        uint8_t *map=mmap(NULL,total,PROT_READ,MAP_PRIVATE,f,0);
        if (map!=MAP_FAILED) {
            CC_SHA256_Update(&hash,map,bytes);
            CC_SHA256_Final(digest,&hash);
            ok=!memcmp(map+bytes,digest,sizeof digest);
            size_t at=0;
            for (int i=0;ok && i<count;i++) {
                memcpy(span[i].iov_base,map+at,span[i].iov_len);
                at+=span[i].iov_len;
            }
            munmap(map,total);
        }
    }
    close(f);
    if (ok) fprintf(stderr,"hy4 startup: %s %u rows, %zu bytes\n",save ? "saved" : "restored",n,total);
    else fprintf(stderr,"hy4 startup: %s\n",save ? "incomplete image" : "different or incomplete image, computing");
    return ok;
}

static int hy4_serve_run(ds4_model *m, const ds4_weights *w, hy4_turn_fn turn, void *user, const int *limit) {
    const uint32_t E = DS4_N_EMBD, V = DS4_N_VOCAB, KP = g_hy4.kpool, NPLE = g_hy4.n_ple_layers, PLEW = DS4_N_PLE_HEADS * DS4_N_PLE_HEAD_DIM;
    if (!ds4_gpu_init()) return 1;
    if (g_hy4_placement.automatic) {
        hy4_vm_reading r;
        if (!hy4_vm_sample(&r)) hy4_memory_exit("hy4 memory: no placement counters\n",77);
        const char *stop=hy4_vm_violation(&g_hy4_memory,r);
        if (stop) hy4_memory_exit(stop,77);
        uint64_t bytes=hy4_place_experts(m,r,g_hy4_placement);
        if (!hy4_physical_fits(r,bytes)) hy4_plan_refused(r,bytes,"insufficient RAM at mapping,");
        fprintf(stderr,"hy4 placement: wired %.2f -> %.2f GiB, admitted %.2f GiB, %u mapped + %u banks\n",
            g_hy4_placement.wired/(double)HY4_GIB,r.wired/(double)HY4_GIB,bytes/(double)HY4_GIB,
            41-g_hy4_stream.layers,g_hy4_stream.capacity);
        g_hy4_placement=(hy4_placement){0};
    }
    if (!hy4_map_model(m)) { fprintf(stderr,"hy4 serve: GPU setup failed\n"); return 1; }
    const hy4_serve_shape shape = hy4_serve_dimensions();
    const uint32_t ctx = shape.ctx, C = shape.chunk, cap = shape.draft;
    double sthr = 0.15;
    { const char *v = getenv("HY4_SPEC_THR"); if (v && *v) sthr = atof(v); }
    const char *action_mode=turn ? getenv("DS4_M1_TOOL_TURN") : NULL;
    const bool action_end=action_mode && !strcmp(action_mode,"1");
    int32_t eog[8]; uint32_t n_eog = 0;
    {
        const char *v = getenv("HY4_SERVE_EOG");
        if (!v || !*v) v = "120025";
        const char *p = v;
        while (*p && n_eog < 8) { char *q; long t = strtol(p, &q, 10); if (q == p) break; eog[n_eog++] = (int32_t)t; p = *q == ',' ? q + 1 : q; }
    }
    hy4_spec_ctx *s = &g_hy4_serve_ctx;
    memset(s, 0, sizeof *s);
    s->m = m; s->w = w; s->C = C; s->verify = cap + 1; s->NT = ctx + cap + 2; s->NG = s->NT / KP + 1;
    s->toks = calloc(s->NT, 4);
    /* Prefill returns one row, draft one, verify at most cap + 1. */
    const char *argmax=getenv("HY4_GPU_ARGMAX");
    const bool gpu_pick=argmax && atoi(argmax);
    const char *packed = getenv("DS4_M1_PACKED");
    g_hy4_host.q4 = packed ? (unsigned)atoi(packed) & 2u : 0;
    const char *group=getenv("DS4_M1_GROUP_Q4");
    const char *fp16=getenv("HY4_Q8U8_F16");
    const char *mv=getenv("DS4_M1_DOT4");
    const char *tile=getenv("HY4_U8_PF64");
    g_hy4_host.group=group && fp16 && atoi(fp16) && !(mv && atoi(mv)) &&
        !(tile && atoi(tile)>0 && atoi(tile)<=8) ? (unsigned)atoi(group)&7u : 0;
    g_hy4_host.gated_rows = g_hy4_host.saved_dispatch = 0;
    if (!turn) g_hy4_host.request = malloc((uint64_t)ctx * sizeof(int32_t));
    if (!s->toks || (!turn && !g_hy4_host.request) || !hy4_ng_setup(m,w)) { fprintf(stderr, "hy4 serve: host buffers not allocated\n"); return 1; }
    if (g_hy4_lru.sectors && g_hy4_lru.slabs)
        g_hy4_lru.stage=hy4_worker_alloc(HY4_SECTOR_MAX*HY4_SECTOR_PITCH);
    if (!hy4_formats(m) || !hy4s_setup(s)) { fprintf(stderr, "hy4 serve: GPU buffers or the draft head not set up\n"); return 1; }
    if (!hy4_response_load()) { fprintf(stderr,"hy4 response: load failed\n"); return 1; }
    /* The previous trunk completes before a gather reuses its rows. */
    const char *ng_direct = getenv("HY4_NGRAM_DIRECT");
    if (ng_direct && atoi(ng_direct)) {
        s->rb = ds4_gpu_tensor_contents(s->erows);
        s->erows_direct = s->rb != NULL;
    }
    if (!s->erows_direct) s->rb = malloc((uint64_t)NPLE * C * PLEW * sizeof(*s->rb));
    if (!s->rb) { fprintf(stderr, "hy4 serve: n-gram row storage unavailable\n"); return 1; }
    if (s->erows_direct) HY4_DETAIL("hy4 n-gram direct: %u modules, %u capacity rows, %u floats per row\n", NPLE, C, PLEW);
    uint32_t rows = cap ? hy4_history_rows(C,s->NT) : 0;
    g_hy4_lifetime.states = rows ? malloc((size_t)rows * E * sizeof(float)) : NULL;
    const hy4_state_ring states = {g_hy4_lifetime.states, rows, E};
    if (rows && !states.data) { fprintf(stderr, "hy4 serve: state store allocation failed\n"); return 1; }
    HY4_DETAIL("hy4 state: %u of %u rows, %u floats per row\n", rows, s->NT, E);
    fprintf(stderr, "hy4 serve: context %u, chunks of %u, draft cap %u, chain stop %.3f, %u end token(s) from %d, draft head %s\n",
            ctx, C, cap, sthr, n_eog, n_eog ? eog[0] : -1, !cap ? "off" : s->dh_map ? "shortlist" : "full");
    /* the vendor driver's start line, which hy4_sessionlib.lora_loaded reads as the adapter witness (a session whose engine loaded another adapter is VOID) */
    {
        const char *mp = getenv("HY4_DS4_MODEL"), *lp = getenv("HY4V_LORA");
        HY4_DETAIL("hy4s: model %s, context %u, draft n_max %u, overrides '', lora '%s'\n", mp && *mp ? mp : "(ds4 -m)", ctx, cap, s->adapter[0].rank && lp ? lp : "");
    }
    uint32_t fed=0, draft_fed=0; /* independently valid KV prefixes */
    char *line = NULL;
    size_t lcap = 0;
    ds4_tokens reply = {0};
    const char *finish = NULL;
    /* VERDICT 12-13 (JOURNAL 10:32): two resets reused 451 startup rows,
       same edits and IDs on one replay. Extra cold wave, opt in. */
    const char *hard=getenv("HY4_THINK_HARD");
    /* Split verification by turn and by reasoning boundary. Prompt KV
     * always uses the original feed policy. */
    const char *speed=getenv("DS4_M1_THINK_LOSS");
    unsigned base_loss=0,trial_flags=0;
    const char *trial=getenv("DS4_M1_TRIAL_FAST");
    if (trial && *trial) {
        if (!turn || trial[1] || *trial<'0' || *trial>'7') ds4_die("Hy4: trial flags require agent mode and 0..7");
        trial_flags=(unsigned)(*trial-'0');
    }
    if (speed && *speed) {
        char *end;
        unsigned long loss=strtoul(speed,&end,10);
        if (*end || loss>1000 || (loss && (!g_hy4_stream.repair || g_hy4_stream.flex)))
            ds4_die("Hy4: DS4_M1_THINK_LOSS needs 0..1000 and fixed resident correction");
        base_loss=(unsigned)loss;
    }
    if (g_hy4_stream.router>=4 && (base_loss!=1000 || cap>7))
        ds4_die("Hy4: recent experts need fully resident proposals of up to eight rows");
    /* Full route for the first N pending rows of each response. An
     * optional stride makes the same price recur at exact row boundaries.
     * A rejected draft never advances this clock. */
    const char *head=getenv("DS4_M1_FULL_HEAD");
    unsigned front=0,period=0;
    if (head && *head) {
        char *end;
        unsigned long width=strtoul(head,&end,10),step=0;
        if (*end=='/' && end[1]>='1' && end[1]<='9') step=strtoul(end+1,&end,10);
        if (*end || !width || width>ctx || (step && (step<=width || step>ctx)) ||
            !base_loss || hy4_dp_on())
            ds4_die("Hy4: expected active split and FULL_HEAD rows[/stride], no draft pipe");
        front=(unsigned)width;
        period=(unsigned)step;
    }
    /* A reasoning handoff and the edit are one assistant turn. The trunk
     * already saved states for every committed position. Bit 0 keeps those
     * rows, bit 1 resolves the remaining bridge rows in resident memory. */
    memset(&g_hy4_prefix,0,sizeof g_hy4_prefix);
    const char *end_layers=getenv("DS4_M1_PREFIX_FFN_SKIP");
    if (end_layers && *end_layers) {
        char *end;
        unsigned long depth=strtoul(end_layers,&end,10);
        if (*end || depth>=g_hy4.n_trunk || g_recur.depth || g_loop.state || g_hy4_stream.retain)
            ds4_die("Hy4: prefix FFN depth needs a plain trunk and ordinary placement");
        g_hy4_prefix.layers=(uint32_t)depth;
    }
    const char *relay=getenv("DS4_M1_HANDOFF");
    unsigned bridge=0;
    uint32_t stable_rows=0;
    if (relay && *relay) {
        if (relay[1] || *relay<'0' || *relay>'3' || !turn || !base_loss ||
            !g_hy4_stream.router || !g_hy4_stream.retain || hy4_dp_on())
            ds4_die("Hy4: HANDOFF needs 0..3 and retained routed split agent");
        bridge=(unsigned)(*relay-'0');
    }
    const char *cold=getenv("DS4_M1_ACTION_COLD");
    unsigned action_cold=0;
    if (cold && *cold) {
        action_cold=!strcmp(cold,"first") ? 16 : !strcmp(cold,"two") ? 32 :
                    !strcmp(cold,"mass") ? 80 : 0;
        if (!action_cold || !turn || !base_loss || !g_hy4_stream.router ||
            g_hy4_lru.spill_per_mille || (trial_flags&1))
            ds4_die("Hy4: ACTION_COLD first, two or mass needs greedy staged repair, split, router, loss=0 and paid action");
    }
    const char *layers=getenv("DS4_M1_THINK_REFILL");
    if (layers && *layers) {
        char *end;
        unsigned long long bits=strtoull(layers,&end,16);
        if (*end || bits>>41 || !base_loss || base_loss>=1000)
            ds4_die("Hy4: DS4_M1_THINK_REFILL expects a 41-bit hex set, layer 1 in bit 0, and loss 1..999");
        g_hy4_stream.think_resident=((UINT64_C(1)<<41)-1)^bits;
    }
    const long budget=hard ? strtol(hard,NULL,10) : 0;
    const uint32_t reserve=budget<=0 ? 0 : budget>UINT32_MAX ? UINT32_MAX : (uint32_t)budget;
    const char *split_opt = turn ? getenv("DS4_M1_SPLIT_PREFIX") : NULL;
    const char *boot=turn && cap && m->hy4_source && !g_hy4_stream.retain &&
        !g_hy4_prefix.layers && !g_recur.depth && !g_loop.state && !s->adapter[0].rank &&
        !s->adapter[1].rank ? getenv("DS4_M1_BOOT") : NULL;
    if (boot && boot[0]!='/') boot=NULL;
    uint32_t split = 0;
    int rc = 0;
    for (;;) {
        uint32_t n_req = 0, height = 0;
        const int32_t *req=g_hy4_host.request;
        hy4_feedback feedback={0};
        long max_new_l;
        double temp = 0, minp = 0;
        if (turn) {
            uint32_t reset = UINT32_MAX;
            const ds4_tokens *next = turn(user, &reply, finish, &reset, &feedback);
            height=feedback.height;
            if (feedback.client) {
                temp=feedback.client->temperature;
                minp=feedback.client->min_p;
                if (feedback.client->seed)
                    g_hy4_rng=(feedback.client->seed*0x9E3779B97F4A7C15ull)|1ull;
            }
            max_new_l = *limit;
            if (!finish && reset!=UINT32_MAX) {
                if (reset>C || !reset || reset>states.cap) boot=NULL;
                if (boot || (split_opt && !strcmp(split_opt,"1"))) split=reset;
            }
            fed = split && reset == split && fed >= split ? split : hy4_reusable_rows(fed,reset,C);
            if (!next) break;
            if (next->len <= 0 || (uint32_t)next->len >= ctx) {
                fprintf(stderr, "ds4-agent: prompt needs %d tokens, context %u\n", next->len, ctx);
                rc = 1;
                break;
            }
            n_req = next->len;
            req=next->v;
            reply.len = 0;
        } else {
            if (getline(&line, &lcap, stdin) <= 0) break;
            if (strcmp(line, "CLEAR\n") == 0) { fed = 0; printf("end clear\n"); fflush(stdout); continue; }
            char *p = line;
            max_new_l = strtol(p, &p, 10);
            temp = strtod(p, &p); minp = strtod(p, &p);
            bool too_long = false, bad = false;
            for (;;) {
                char *q;
                const long v = strtol(p, &q, 10);
                if (q == p) break;
                p = q;
                if (n_req >= ctx) { too_long = true; continue; }
                if (v < 0 || v >= (long)V) bad = true;
                g_hy4_host.request[n_req++] = (int32_t)v;
            }
            if (too_long || (n_req==ctx && max_new_l>0)) { fprintf(stderr, "hy4 serve: REFUSED a request longer than the context %u\n", ctx); printf("end context\n"); fflush(stdout); continue; }
            if (!n_req || bad) { if (bad) fprintf(stderr, "hy4 serve: a token id is outside the vocabulary\n"); printf("end empty\n"); fflush(stdout); continue; }
        }
        if (!g_tiles.allocated) {
            hy4_tiles_init(s);
            if (!hy4_open_cache(s,n_req,split)) {
                fprintf(stderr,"hy4 serve: expert cache allocation failed\n");
                rc=1; break;
            }
        }
        const unsigned policy=hy4_trial_policy(feedback,trial_flags);
        const unsigned think_loss=(policy & 2u) ? 0 : base_loss;
        const unsigned action_loss=(policy & 1u) ? base_loss : 0;
        const bool samp_ = temp > 0.0;
        const bool draft=cap && (!samp_ || hy4_spec_sample_on());
        if (draft && fed>draft_fed) fed=draft_fed;
        if (draft && samp_ && s->dh_map && !s->dh_w) ds4_die("Hy4: Q4U4 shortlist requires greedy decoding");
        if (think_loss && samp_) ds4_die("Hy4: split reasoning requires greedy decoding");
        const char *handoff=turn && !finish && req[n_req-1]==120029 ? getenv("DS4_M1_THINK_EDIT") : NULL;
        const bool yield_thought=handoff && !strcmp(handoff,"1");
        const char *span_mode=turn && !samp_ ? getenv("DS4_M1_SPAN") : NULL;
        if (samp_) height=0;
        const bool span=height || (span_mode && !strcmp(span_mode,"1"));
        if (samp_ && !hy4_sample_setup(V,cap)) { rc=1; break; }
        const uint32_t room=ctx-n_req;
        const uint32_t max_new=max_new_l<=0 ? 0 : max_new_l>room ? room : (uint32_t)max_new_l;
        uint32_t keep = 0;
        while (keep < fed && keep + 1 < n_req && s->toks[keep] == req[keep]) keep++;
        if (boot && keep<split) keep=0; /* The image has no earlier predecessors. */
        const uint32_t before_tail=n_req>32 ? n_req-32 : 0;
        if (g_hy4_prefix.cut>before_tail) {
            g_hy4_prefix.cut=before_tail;
            if (keep>before_tail) keep=before_tail;
        }
        /* HY4_KV_RING (llms 12-08): a request that keeps fewer rows than the window layers' sliding caches serve is fed from 0 */
        if (keep > 0 && hy4s_kvring_base(s) > (keep + 1u > DS4_N_SWA ? ((keep + 1u - DS4_N_SWA) / 64u) * 64u : 0u)) { g_kvring_refeeds++; keep = 0; }
        if (g_hy4_prefix.layers && !keep) g_hy4_prefix.cut=before_tail;
        g_hy4_prefix.skipped=0;
        if (keep == 0) hy4s_kvring_reset(s);
        if (draft_fed>keep) draft_fed=keep;
        memcpy(s->toks + keep, req + keep, (uint64_t)(n_req - keep) * 4);
        bool ok = true;
        const bool joining=bridge && finish && !strcmp(finish,"thought") && keep>=stable_rows;
        const uint64_t prompt_layers=g_hy4_stream.feed_resident;
        if (joining && (bridge&2u)) g_hy4_stream.feed_resident=(UINT64_C(1)<<41)-1;
        if (joining) fprintf(stderr,"hy4 handoff: base %u kept %u feed %u resident %u\n",
                stable_rows,keep,n_req-keep,(bridge>>1)&1);
        g_hy4_stream.feed=true;
        const double t1 = hy4_now_ms();
        const bool startup=boot && draft && !keep && split && split<n_req;
        if (startup && hy4_startup_image(s,states,boot,split,false)) keep=split;
        HY4_STEP(hy4_work_rows(s,n_req-keep),"prompt workspace");
        if (draft) HY4_STEP(hy4_draft_refresh(s,req,n_req),"select draft rows");
        /* Copy the predecessor before retiring any state it may alias. */
        for (uint32_t p0 = keep; ok && p0 < n_req;) {
            if (p0==keep || g_tiles.index==g_tiles.count)
                HY4_STEP(hy4_across(s,p0,startup && !p0 ? split : n_req,split),"prefill group");
            if (!ok) break;
            const uint32_t n=g_tiles.span[g_tiles.index].n;
            hy4_begin_tile(s,g_tiles.index++,true);
            HY4_STEP(ds4_gpu_begin_commands(), "serve feed begin");
            g_hy4_skip_head = hy4_head_skip_on() && p0 + n < n_req;
            HY4_STEP(hy4s_trunk(s,p0,n,false,g_tiles.count>1 ? g_hy4.n_trunk-1 : 0,0), "serve feed trunk");
            if (!ok || g_tiles.index==g_tiles.count) g_hy4_lru.live=g_hy4_lru.left=0;
            g_hy4_skip_head = false;
            if (draft) {
                if (p0) HY4_STEP(ds4_gpu_tensor_write(s->mhin,0,hy4_state_at(states,p0-1),(uint64_t)E*4),"serve carried state");
                else memset(ds4_gpu_tensor_contents(s->mhin),0,(uint64_t)E*4);
                /* With one tile the original token embedding is still live.
                 * With siblings it belongs to the last tile, so reload it. */
                const bool shared=g_tiles.count==1;
                if (!s->direct_state && n>1)
                    HY4_STEP(ds4_gpu_tensor_copy_compute(s->mhin, (uint64_t)E * 4,
                        s->hnext, 0, (uint64_t)(n-1) * E * 4), "serve state rows");
                /* In a group the last trunk layer never uses emb or ids.
                 * The preceding tile has already retired at feed end. */
                HY4_STEP(hy4s_mtp(s, p0, n, shared ? DRAFT_FEED_SHARED : DRAFT_FEED, 0), "serve feed mtp");
            }
            HY4_STEP(ds4_gpu_end_commands(), "serve feed end");
            if (ok) hy4_retire_memory(false);
            if (draft) HY4_STEP(hy4_state_save(states,p0,n,ds4_gpu_tensor_contents(s->hnext)), "serve keep states");
            if (ok && startup && !p0 && n==split) hy4_startup_image(s,states,boot,n,true);
            hy4s_free_views(s);
            hy4_bind(s,0);
            p0 += n;
        }
        if(g_tiles.cap>1)HY4_DETAIL("hy4 across: %u slots %llu groups %llu tiles, %u allocated\n",
            g_tiles.cap,g_tiles.groups,g_tiles.tiles,g_tiles.allocated);
        if (g_tiles.joined) HY4_DETAIL("hy4 across: %llu host joins removed\n",g_tiles.joined);
        if (ok) hy4_wd_end_prefill();
        HY4_STEP(hy4_work_rows(s,0),"decode workspace");
        if (g_hy4_prefix.layers) fprintf(stderr,"hy4 prefix: %u layers before %u, %llu FFN rows omitted\n",
            g_hy4_prefix.layers,g_hy4_prefix.cut,(unsigned long long)g_hy4_prefix.skipped);
        g_hy4_stream.feed=false;
        g_hy4_stream.feed_resident=prompt_layers;
        if (g_hy4_stream.retain) {
            if (g_hy4_stream.prepared!=41) ok=false;
            g_hy4_stream.reads_at_decode=g_hy4_lru.bytes;
            fprintf(stderr,"hy4 retained: %u layers, %llu copied, %llu extra bytes, %llu prompt bytes\n",
                    g_hy4_stream.prepared,(unsigned long long)g_hy4_stream.copied,
                    (unsigned long long)g_hy4_stream.extra,(unsigned long long)g_hy4_lru.bytes);
        }
        /* the first generated token: the last fed row's argmax (hy4s_trunk without all_logits leaves the last row's logits first) */
        const float *first = ok ? hy4_scores(s->logits, V) : NULL;
        ok = first != NULL;
        const double t2 = hy4_now_ms();
        if (!ok) {
            fed = 0;
            fprintf(stderr, "hy4 serve: the feed failed\n");
            if (turn) { rc = 1; break; }
            printf("end error phase prefill rc 1 made 0\n"); fflush(stdout);
            rc = 1; break;
        }
        uint32_t q = n_req, made = 0, passes = 0, drafted = 0, accepted = 0;
        uint32_t trail_start=q,full_rows=0,full_calls=0,cold_rows=0;
        const char *why = "length";
        const uint32_t hold=hy4_action_reserve(feedback,policy,max_new,hard!=NULL,reserve);
        const uint32_t deadline=hy4_thought_limit(max_new,room,hold,turn!=NULL);
        if (trial_flags || feedback.thinking_proposal) fprintf(stderr,"hy4 trial: policy %u think %u action %u hold %u limit %u\n",
                policy,think_loss,action_loss,hold,deadline);
        bool nt_think=hy4_nt_think_of(s->toks,q);
        if (!deadline && max_new && nt_think) {
            s->toks[q]=120030;
            fprintf(stderr,"hy4 think: forced close at reply token 1 of %u\n",max_new);
        } else {
            bool sample_first=samp_ && (!hy4_seg_greedy() || nt_think);
            s->toks[q]=(int32_t)(sample_first ? hy4s_sample(first,V,temp,minp) : hy4s_argmax(first,V));
            if (span) s->toks[q]=(int32_t)hy4_span_pick(first,V,(uint32_t)s->toks[q],nt_think);
            uint32_t mask=hy4_address(s->toks,q,height);
            if (mask) s->toks[q]=(int32_t)hy4_address_pick(first,mask);
        }
        /* r: the position of the next token to emit; emitting stops at an end token (not printed), at max_new, or at the context's end */
        bool done = false;
        uint32_t stop_at = q;
#define HY4_SERVE_EMIT(pos) do { \
            const int32_t tk_ = s->toks[(pos)]; \
            if (hy4_stop_token(tk_,eog,n_eog)) { why = "stop"; done = true; stop_at = (pos); } \
            else if (made >= max_new) { why = "length"; done = true; stop_at = (pos); } \
            else { \
                if (turn) ds4_tokens_push(&reply, tk_); else printf("t %d\n", tk_); \
                made++; \
                if (feedback.client && !feedback.client->emit(user,tk_)) { why="stop"; done=true; stop_at=(pos); } \
                else if (yield_thought && tk_==120030) { why="thought"; done=true; stop_at=(pos); } \
                else if (action_end && hy4_end_action(tk_)) { why="stop"; done=true; stop_at=(pos); } \
            } \
        } while (0)
        HY4_SERVE_EMIT(q);
        fflush(stdout);
        /* The prompt MTP command has completed. The host write needs no
         * command buffer of its own. */
        s->next_row=0;
        if (draft && !done) HY4_STEP(ds4_gpu_tensor_write(s->mhin, 0, hy4_state_at(states,q-1),
                                                (uint64_t)E * 4), "serve first state");
        if (draft) hy4_nt_setup();
        hy4_nt_track(s->toks[q],&nt_think);
        const char *copy_mode=getenv("DS4_M1_ECHO");
        const bool echo=draft && !samp_ && copy_mode && atoi(copy_mode);
        if (echo) {
            memset(&g_echo,0,sizeof g_echo);
            g_echo.next=8;
        }
        unsigned reason_rows=0, reason_passes=0;
        uint64_t reason_bytes=0;
        /* HY4_PASSLOG (llms 12-08, apply_passlog.py; off unless set): the decode's phases on the host clock, summed over the request's passes */
        static int plg = -1;
        if (plg < 0) { const char *v_ = getenv("HY4_PASSLOG"); plg = v_ && atoi(v_) != 0; }
        const uint64_t pub0=g_hy4_stream.publish_ns, fill0=g_hy4_stream.fill_ns,
                       count0=g_hy4_stream.publishes, bytes0=g_hy4_lru.bytes;
        bool carry=false;
        unsigned joined=0, borrowed=0, shared_rows=0;
        double pl_draft = 0, pl_venc = 0, pl_vwait = 0, pl_acc = 0, pl_cu = 0, pl_emit = 0, pl_t = 0;
        while (ok && !done) {
            /* the token at q was emitted and is pending (its row not fed): stop here when the budget or the context is spent */
            if (made >= max_new || q + cap + 2 >= s->NT || q + 1 >= ctx) { why = "length"; stop_at = q; break; }
            uint32_t k = 0;
            const uint32_t at=period ? (q-n_req)%period : q-n_req;
            const bool priced=(nt_think ? think_loss : action_loss)!=0;
            const bool full=priced && at<front;
            const uint32_t until=full ? front-at : (priced && period ? period-at : UINT32_MAX);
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
            bool terminal_draw = false;
            bool sg_th = nt_think;   /* HY4_SEG_GREEDY: the reasoning state carried through this pass's drafted tokens */
            const int rl_th0 = nt_think ? 1 : 0;
            /* with HY4_PASSLOG too, the R line ends with the pass's own phase ms (draft, verify encode, verify wait, read-back and accept, catch-up, emit) */
            const double rl_pv[6] = { pl_draft, pl_venc, pl_vwait, pl_acc, pl_cu, pl_emit };
            /* HY4_SPEC_ROWLOG_ALTCAP=c (llms 12-10 21:1x, with HY4_SPEC_ROWLOG; off unless set): every other sampled pass drafts at most c rows, so the pass's ms regress
             * on its drafted rows inside one session and one context (the verify row's price, which a log at one cap cannot identify); the output's law is exact under any cap */
            static int rl_alt = -1; if (rl_alt < 0) { const char *e_ = getenv("HY4_SPEC_ROWLOG_ALTCAP"); rl_alt = e_ && *e_ ? atoi(e_) : 0; }
            const bool use_at_ = hy4_atab() > 0 && samp_ && (!g_at_alt || (passes & 1u));
            const uint32_t cap_ = !draft ? 0u : (rl_on > 0 && rl_alt > 0 && (uint32_t)rl_alt < cap && samp_ && (passes & 1u)) ? (uint32_t)rl_alt : cap;
            unsigned ready=0, copied=0;
            if (draft && hy4_dp_on() && !samp_ && !think_loss && !action_loss) { HY4_STEP(hy4s_draft_pipe(s, q, cap, ctx, sthr, &k), "serve draft pipe"); }
            else
            for (; ok && k < cap_ && q + k + 2 < ctx; k++) {
                if (carry) { carry=false; ++joined; }
                else HY4_STEP(ds4_gpu_begin_commands(), "serve draft begin");
                HY4_STEP(hy4s_mtp(s, q + k, 1, k ? DRAFT_MORE : DRAFT_FIRST, g_hy4_host.embedding ? ready : 0), "serve draft step");
                if (!s->direct_state) HY4_STEP(ds4_gpu_tensor_copy_compute(s->mhin, 0, s->mhout, 0, (uint64_t)E * 4), "serve draft state");
                if (ok && g_hy4_ng.overlap) {
                    void *cb=ds4_gpu_hy4_commit_async();
                    if (!k) hy4_ngc_poll_switch();
                    const bool rows=cb && hy4_input_rows(s,q,k,k+1,true);
                    HY4_STEP(cb && ds4_gpu_hy4_wait_async(cb) && rows,"draft with verifier inputs");
                    ready=k+1;
                } else HY4_STEP(ds4_gpu_end_commands(), "serve draft end");
                hy4s_free_views(s);
                if (!ok) break;
                const uint32_t VV = s->dh_map ? s->dh_k : V;
                const float *hb = hy4_scores(s->logits, VV);
                if (!hb) { ok = false; break; }
                const bool stochastic_draw = samp_ && hy4_qd_tau() > 0 && !(hy4_seg_greedy() && !sg_th);
                g_draw.drawn[k]=stochastic_draw;
                if (stochastic_draw || (samp_ && hy4_ql_on()))
                    memcpy(g_draw.logits+(uint64_t)k*VV,hb,(uint64_t)VV*sizeof(float));
                const uint32_t ai=stochastic_draw ? hy4_qd_draw(hb,VV,k) : hy4s_argmax(hb,VV);
                s->toks[q + k + 1] = s->dh_map ? s->dh_ids[ai] : (int32_t)ai;
                /* A tentative boundary cannot choose the regime of its
                 * own verification. Let the target emit it as the bonus. */
                /* Row q was drafted, including when just one row is
                 * left. The verifier supplies the boundary bonus token. */
                if (k+1==until || (think_loss && (s->toks[q+k+1]==120029 || s->toks[q+k+1]==120030))) break;
                if (hy4_seg_greedy()) hy4_nt_track(s->toks[q + k + 1], &sg_th);
                const bool log_row=rl_on>0 && samp_;
                double h=0;
                if (sthr>0 || use_at_ || log_row) {
                    if (stochastic_draw && hy4_qd_tau()==1 && !hy4_qd_cut()) h=g_draw.q[k];
                    else {
                        float se=0;
                        for (uint32_t i=0;i<VV;i++) se+=expf(hb[i]-hb[ai]);
                        h=1.0/(double)se;
                    }
                }
                if (log_row) {
                    const double t_=hy4_now_ms();
                    rl_h[k]=h;
                    if (rl_feat > 0) { float m1 = hb[0], m2 = -1e30f; for (uint32_t i = 1; i < VV; i++) { if (hb[i] > m1) { m2 = m1; m1 = hb[i]; } else if (hb[i] > m2) m2 = hb[i]; }
                        double Z_ = 0.0, S_ = 0.0; for (uint32_t i = 0; i < VV; i++) { const double x_ = (double)hb[i] - m1; const double e2_ = exp(x_); Z_ += e2_; S_ += x_ * e2_; }
                        rl_ent[k] = log(Z_) - S_ / Z_; rl_mg[k] = (1.0 - exp((double)m2 - m1)) / Z_; }
                    rl_lg += hy4_now_ms() - t_; }
                if (sthr > 0 || use_at_) {
                    chain_p *= use_at_ ? hy4_atab_val(h, k) : h;
                    if (chain_p < (use_at_ ? g_at_theta : sthr)) {
                        /* The stop depends on the proposal. Dropping it and
                         * resampling p would condition q on survival. */
                        terminal_draw = stochastic_draw;
                        break;
                    }
                }
                if (!k && echo && !(nt_think ? g_nt_dthink : g_nt_dout)) {
                    unsigned bound=cap_;
                    if (bound>=max_new-made) bound=max_new-made-1;
                    if (bound>=until) bound=until-1;
                    if (bound>ctx-q-2) bound=ctx-q-2;
                    copied=hy4_echo(s->toks,q,bound,action_end,eog,n_eog);
                    if (copied) { k=copied; break; }
                }
            }
            if (!ok) break;
            const uint32_t n = k + 1;
            rl_td = hy4_now_ms() - rl_t0;
            if (plg) { const double t_ = hy4_now_ms(); pl_draft += t_ - pl_t; pl_t = t_; }
            hy4_retire_memory(true);
            const uint64_t bytes_before=g_hy4_lru.bytes;
            HY4_STEP(hy4_close_banks(m->hy4_source-1),"install resident expert bank");
            HY4_STEP(ds4_gpu_begin_commands(), "serve verify begin");
            g_hy4_stream.think_loss=full ? 0 : nt_think ? think_loss : action_loss;
            if (full) { full_rows+=n; ++full_calls; }
            if (!g_hy4_stream.think_loss) trail_start=UINT32_MAX;
            else {
                if (trail_start>q) trail_start=q;
                g_hy4_stream.since_start=q-trail_start;
            }
            if (!nt_think && feedback.staged && !feedback.failed && action_cold) {
                g_hy4_stream.cold_route=action_cold;
                cold_rows+=n;
            }
            if (g_hy4_lru.period && nt_think && !samp_ && !g_hy4_stream.resident_core &&
                !g_hy4_lru.mask_mode && !g_hy4_lru.budget.per_mille && !g_causal.rows) {
                bool inside=true;
                for (unsigned j=0;j<n;j++) inside &= s->toks[q+j]!=120030;
                if (inside) g_hy4_lru.rotate=1+passes%g_hy4_lru.period;
            }
            HY4_STEP(hy4s_trunk(s, q, n, true, 0, ready), "serve verify");
            if (g_hy4_host.embedding) shared_rows+=ready;
            g_hy4_lru.rotate=0;
            g_hy4_stream.cold_route=0;
            g_hy4_stream.think_loss=0;
            if (nt_think && think_loss) {
                ++reason_passes;
                reason_rows+=n;
                reason_bytes+=g_hy4_lru.bytes-bytes_before;
            }
            /* Greedy rows with no probability consumer need just the GPU winner. */
            const int ga_ = !span && !samp_ && gpu_pick && !(g_nt_safe && (g_nt_dthink > 0.f || g_nt_dout > 0.f)) && !hy4_ql_on() && n <= 64;
            if (ga_) {
                if (!g_ga_out) g_ga_out = hy4_worker_alloc((uint64_t)64 * 2 * 4);
                HY4_STEP(g_ga_out != NULL && ds4_gpu_hy4_row_argmax_tensor(g_ga_out, s->logits, n, V), "serve verify argmax");
            }
            if (plg) { const double t_ = hy4_now_ms(); pl_venc += t_ - pl_t; pl_t = t_; }
            HY4_STEP(ds4_gpu_end_commands(), "serve verify end");
            if (plg) { const double t_ = hy4_now_ms(); pl_vwait += t_ - pl_t; pl_t = t_; }
            hy4s_free_views(s);
            if (!ok) break;
            const float *verify_logits = NULL;
            if (ga_) ok=ds4_gpu_tensor_read(g_ga_out,0,g_ga_host,(uint64_t)n*2*4);
            else {
                verify_logits=hy4_scores(s->logits,(uint64_t)n*V);
                ok=verify_logits!=NULL;
            }
            if (!ok) break;
            uint32_t j = 0, a = 0;
            /* the reasoning state before this pass's first emitted row: the hard close below walks the emitted rows in order from it (Astra 12-10 15:57: the
             * state after the whole accepted run misplaced the close when a row of the run changed it -- 2,181 of 16,848 small-grid cases) */
            const bool th0_ = nt_think;
            /* No successor to a terminal greedy draft. Keep the last
             * accepted token pending. Sampling consumes its usual draws. */
            bool pending_match=false;
            for (;;) {
                if (!samp_ && j && ((yield_thought && s->toks[q+j]==120030) ||
                        hy4_reply_ends(s->toks[q+j],action_end,max_new-made-j,eog,n_eog))) {
                    a=(uint32_t)s->toks[q+j];
                    --j;
                    pending_match=true;
                    break;
                }
                if (samp_) {
                    const float *r_ = verify_logits + (uint64_t)j * V;
                    if (hy4_seg_greedy() && !nt_think) {
                        a = hy4s_argmax(r_, V); g_sg_rows++;
                        if (j < k && (int32_t)a == s->toks[q + j + 1]) { hy4_nt_track((int32_t)a, &nt_think); j++; continue; }
                        break;
                    }
                    if (j<k || terminal_draw) {
                        unsigned d=s->toks[q+j+1];
                        double pd=hy4_target(r_,V,temp,minp,d);
                        if (hy4s_uniform()*(g_draw.drawn[j]?g_draw.q[j]:1.0)<pd) {
                            if (j==k) { a=d; break; }
                            hy4_nt_track((int32_t)d,&nt_think);
                            ++j;
                            continue;
                        }
                        hy4_residual(s,j,d);
                        a=hy4_draw();
                    } else a=hy4s_sample(r_,V,temp,minp);
                    break;
                }
                if (ga_) {
                    a = g_ga_host[2 * j];
                    if (j < k && (int32_t)a == s->toks[q + j + 1]) { g_nt_exact++; hy4_nt_track((int32_t)a, &nt_think); j++; continue; }
                    break;
                }
                a = hy4s_argmax(verify_logits + (uint64_t)j * V, V);
                if (span) {
                    uint32_t raw=a,mask=hy4_address(s->toks,q+j+1,height);
                    if (mask) {
                        a=hy4_address_pick(verify_logits+(uint64_t)j*V,mask);
                        if (raw!=a) fprintf(stderr,"hy4 address: at %u of %u lines, %u -> %u\n",made+j,height,raw,a);
                        if (j==k || (int32_t)a!=s->toks[q+j+1]) break;
                        j++;
                        continue;
                    }
                    a=hy4_span_pick(verify_logits+(uint64_t)j*V,V,raw,nt_think);
                    if (raw!=a && !(nt_think && made+j>=deadline))
                        fprintf(stderr,"hy4 span: at %u, %u -> %u\n",made+j,raw,a);
                    if (j<k && !hy4_legal_span((uint32_t)s->toks[q+j+1],nt_think)) break;
                }
                if (j < k && hy4_nt_accept(verify_logits + (uint64_t)j * V, V, a, s->toks[q + j + 1], &nt_think)) { j++; continue; }
                break;
            }
            if (samp_ && hy4_ql_on()) hy4_ql_pass(s, verify_logits, V, k, q, temp, minp, j);
            if (rl_on>0 && samp_) {
                const double start=hy4_now_ms();
                for (unsigned i=0;i<k;i++) {
                    unsigned d=s->toks[q+i+1];
                    const float *row=verify_logits+(uint64_t)i*V;
                    rl_p[i]=hy4_target(row,V,temp,minp,d);
                    if (rl_alpha>0 && hy4_qd_tau()>0)
                        rl_al[i]=g_draw.drawn[i] ? 1.0-hy4_residual(s,i,d) : (hy4s_argmax(row,V)==d);
                }
                rl_lg+=hy4_now_ms()-start;
            }
            uint32_t cut=hy4_close_at(deadline,made,th0_,s->toks+q+1,j);
            if (cut!=UINT32_MAX) {
                j=cut;
                pending_match=false;
                a=120030;
                fprintf(stderr,"hy4 think: forced close at reply token %u of %u\n",made+j+1,max_new);
            }
            hy4_nt_track((int32_t)a, &nt_think);
            passes++;
            drafted += k;
            const uint32_t before=made;
            s->toks[q + j + 1] = (int32_t)a;
            if (plg) { const double t_ = hy4_now_ms(); pl_acc += t_ - pl_t; pl_t = t_; }
            /* Only verified rows belong to the next prefix. */
            if (draft) HY4_STEP(hy4_state_save(states,q,j+1,ds4_gpu_tensor_contents(s->hnext)), "serve keep pass states");
            s->next_row=j+1;
            if (draft && (j || !s->direct_state)) {
                HY4_STEP(ds4_gpu_begin_commands(), "serve catch-up begin");
                if (j>0) {
                    if (!s->direct_state) HY4_STEP(ds4_gpu_tensor_copy_compute(s->mhin, 0, s->hnext, 0, (uint64_t)j * E * 4), "serve catch-up states");
                    HY4_STEP(hy4s_mtp(s, q+1, j, DRAFT_CATCHUP, 1), "serve catch-up");
                    borrowed+=j;
                }
                if (!s->direct_state) HY4_STEP(ds4_gpu_tensor_copy_compute(s->mhin, 0, s->hnext, (uint64_t)j * E * 4, (uint64_t)E * 4), "serve next state");
                /* A serial draft can append directly. Drain at any turn
                 * boundary, even a length stop before the next draft. */
                carry=ok && s->direct_state && !hy4_dp_on() && q+j+3u<ctx;
                if (!carry) {
                    HY4_STEP(ds4_gpu_end_commands(), "serve catch-up end");
                    hy4s_free_views(s);
                }
            }
            if (plg) { const double t_ = hy4_now_ms(); pl_cu += t_ - pl_t; pl_t = t_; }
            for (uint32_t i = 1; i <= j + 1 && !done; i++) HY4_SERVE_EMIT(q + i);
            const unsigned emitted=hy4_emitted_drafts(j+pending_match,made-before);
            if (g_hy4_stream.trace_routes)
                fprintf(stderr,"commit %u %u %u %u %llu\n",q,n,j+1,emitted,
                        (unsigned long long)(g_hy4_lru.bytes-bytes_before));
            accepted+=emitted;
            if (copied && emitted>1) g_echo.accepted+=emitted-1;
            fflush(stdout);
            if (plg) { const double t_ = hy4_now_ms(); pl_emit += t_ - pl_t; pl_t = t_; }
            if (!done) q += j + 1;
            if (rl_on > 0 && samp_) {
                fprintf(rl_f, "R %u %u %.3f %.3f %.3f", k, j, rl_td, hy4_now_ms() - rl_t0 - rl_lg, rl_lg);
                for (uint32_t i = 0; i < k && i < 64; i++) fprintf(rl_f, " %.5f %.5f %.5f", rl_p[i], g_draw.drawn[i] ? g_draw.q[i] : 1.0, rl_h[i]);
                if (hy4_atab() > 0) fprintf(rl_f, " ! %d", use_at_ ? 1 : 0);
                if (plg) fprintf(rl_f, " | %.3f %.3f %.3f %.3f %.3f %.3f", pl_draft - rl_pv[0], pl_venc - rl_pv[1], pl_vwait - rl_pv[2], pl_acc - rl_pv[3], pl_cu - rl_pv[4], pl_emit - rl_pv[5]);
                if (rl_alpha > 0 && hy4_qd_tau() > 0) { fprintf(rl_f, " @"); for (uint32_t i = 0; i < k && i < 64; i++) fprintf(rl_f, " %.5f", rl_al[i]); }
                if (rl_feat > 0) { fprintf(rl_f, " %%"); for (uint32_t i = 0; i < k && i < 64; i++) fprintf(rl_f, " %.4f %.5f", rl_ent[i], rl_mg[i]); }
                fprintf(rl_f, " # %d\n", rl_th0); fflush(rl_f);
            }
        }
        if (carry) {
            HY4_STEP(ds4_gpu_end_commands(),"serve final catch-up");
            hy4s_free_views(s);
        }
        if (plg) fprintf(stderr,"hy4 shared embeddings: %u rows\n",shared_rows);
        if (plg) fprintf(stderr,"hy4 catch-up: %u embeddings reused, %u waits joined, %u drained\n",
                         borrowed,joined,(unsigned)carry);
        if (echo) fprintf(stderr,"hy4 echo: %u hits, %u copied, %u accepted\n",
                g_echo.hits,g_echo.rows,g_echo.accepted);
        if (plg && passes) fprintf(stderr, "hy4 streaming: %llu publishes in %.2f ms, pool %.2f ms, %llu bytes over %u passes\n",
            (unsigned long long)(g_hy4_stream.publishes-count0),
            (g_hy4_stream.publish_ns-pub0)*1e-6, (g_hy4_stream.fill_ns-fill0)*1e-6,
            (unsigned long long)(g_hy4_lru.bytes-bytes0),passes);
        if (plg && passes) fprintf(stderr, "hy4 passlog: %u passes, ms a pass: draft %.2f, verify encode %.2f, verify wait %.2f, read-back and accept %.2f, catch-up %.2f, emit %.2f, sum %.2f\n",
                                   passes, pl_draft / passes, pl_venc / passes, pl_vwait / passes, pl_acc / passes, pl_cu / passes, pl_emit / passes,
                                   (pl_draft + pl_venc + pl_vwait + pl_acc + pl_cu + pl_emit) / passes);
#undef HY4_SERVE_EMIT
        const double t3 = hy4_now_ms();
        if (!ok) {
            fed = 0;
            fprintf(stderr, "hy4 serve: a decode step failed\n");
            if (turn) { rc = 1; break; }
            printf("end error phase verify rc 1 made %u\n", made); fflush(stdout);
            continue;
        }
        /* A target-only reply cannot extend the draft cache. The final
         * possible target step has no room for a proposal at ctx-2. */
        fed=stop_at;
        if (draft) draft_fed=fed<ctx-2 ? fed : ctx-2;
        if (g_hy4_host.group) HY4_DETAIL("hy4 Q4 group: %llu dispatches saved\n",
             (unsigned long long)g_hy4_host.saved_dispatch);
        if (g_hy4_host.q4) HY4_DETAIL("hy4 packed: flags %u, %llu gate rows cumulative\n",
             g_hy4_host.q4,(unsigned long long)g_hy4_host.gated_rows);
        if (action_cold) fprintf(stderr,"hy4 paid action: %s %u rows\n",cold,cold_rows);
        if (front) fprintf(stderr,"hy4 full head: %u/%u, %u passes %u rows\n",
            front,period,full_calls,full_rows);
        if (think_loss) fprintf(stderr,"hy4 islands: %llu device, %llu host routed layers cumulative\n",
                    (unsigned long long)g_hy4_stream.think_device,(unsigned long long)g_hy4_stream.think_host);
        if (base_loss) fprintf(stderr,"hy4 split: %u loss %u passes %u rows %llu bytes\n",
            think_loss,reason_passes,reason_rows,(unsigned long long)reason_bytes);
        if (g_hy4_stream.retain) {
            /* Lend compressed reasoning rows to the immediate continuation.
             * A tool return or a new request may only use the old prompt. */
            if (!joining) stable_rows=n_req;
            if ((bridge&1u) && !strcmp(why,"thought")) {
                fprintf(stderr,"hy4 handoff: carry %u to %u\n",stable_rows,fed);
            } else if (fed>stable_rows) fed=stable_rows;
            fprintf(stderr,"hy4 retained decode: %llu expert bytes, %u full rows reusable\n",
                    (unsigned long long)(g_hy4_lru.bytes-g_hy4_stream.reads_at_decode),fed);
        }
        if (hy4_verbose()) {
            if (g_hy4_lru.stage) fprintf(stderr,"hy4 sectors: %llu packed, %llu extra bytes\n",
                    g_hy4_refill.sectors,g_hy4_refill.extra);
            if (g_hy4_lru.waves) fprintf(stderr,"hy4 siblings: %llu layers, %llu repeated demands hit\n",
                (unsigned long long)g_hy4_lru.waves,(unsigned long long)g_hy4_lru.saved);
            if (g_hy4_lru.coalesce) fprintf(stderr,"hy4 file order: %llu layers, %llu moves\n",
                    g_hy4_lru.ordered,g_hy4_lru.moved);
            if (g_hy4_lru.flow) fprintf(stderr,"hy4 prompt flow: %llu layers\n",(unsigned long long)g_hy4_lru.flow_layers);
            if (g_hy4_lru.pipeline) fprintf(stderr,"hy4 split down: %llu dispatches, %llu reads\n",
                    g_hy4_lru.streams,g_hy4_lru.under);
            if (g_hy4_lru.prime) fprintf(stderr,"hy4 earlier reads: %llu layers, %llu requests\n",
                    g_hy4_lru.primed,g_hy4_lru.issued);
            if (g_hy4_deferred.count) fprintf(stderr,
                "hy4 deferred: %llu batches, %llu in flight, %.2f ms encoding, %.2f ms residual wait (can be inside publish)\n",
                g_hy4_deferred.count,g_hy4_deferred.requests,g_hy4_deferred.encoded_ns/1e6,g_hy4_deferred.blocked_ns/1e6);
            if (g_hy4_io.width>1) fprintf(stderr,
                    "refill window %u submitted %llu done %llu fallback %llu scatter %llu\n",
                    g_hy4_io.width,g_hy4_io.submitted,g_hy4_io.done,g_hy4_io.fallback,g_hy4_refill.scatter);
            if (g_hy4_stream.promote) fprintf(stderr,"hy4 visits: %llu commits %llu writes %llu ns\n",
                    (unsigned long long)g_hy4_stream.commits,(unsigned long long)g_hy4_stream.writes,
                    (unsigned long long)g_hy4_stream.copy_ns);
            if (g_hy4_stream.flex) fprintf(stderr,"hy4 demand: %llu held %llu dropped %llu replay layers\n",
                (unsigned long long)g_hy4_stream.live_bytes,(unsigned long long)g_hy4_stream.evicted_bytes,
                (unsigned long long)g_hy4_stream.repeated);
            if (g_hy4_stream.repair) fprintf(stderr,"hy4 repair: %llu live %llu cold %llu pruned\n",
                (unsigned long long)g_hy4_stream.live,(unsigned long long)g_hy4_stream.cold,
                (unsigned long long)g_hy4_stream.pruned);
            if (hy4_has_pool()) fprintf(stderr,"pool hits %llu misses %llu bytes %llu\n",g_hy4_lru.hit,g_hy4_lru.miss,g_hy4_lru.bytes);
            if (g_hy4_lru.mask_mode && !g_hy4_stream.resident_core)
                fprintf(stderr,"hy4 core: omitted %llu of %llu empty %llu restored %llu\n",
                        g_hy4_lru.omitted,g_hy4_lru.considered,g_hy4_lru.empty,g_hy4_lru.rescues);
            if (g_causal.rows) fprintf(stderr,"hy4 causal: %u records per layer, %llu bypassed rows\n",g_causal.rows,g_causal.bypass);
            if (g_hy4_lru.budget.per_mille || g_causal.rows) {
                const hy4_read_budget *q=&g_hy4_lru.budget;
                fprintf(stderr,"hy4 read budget: rows %llu avoided %llu of %llu mass %.12g of %.12g\n",
                        q->rows,q->skipped,q->offered,q->removed,q->total);
            }
            if (g_hy4_lru.shared.enabled) fprintf(stderr,"pool exchanged %llu bytes\n",g_hy4_lru.shared.moved);
            if (g_hy4_stream.protected_file)
                fprintf(stderr,"hy4 file slack: reserve %llu peak %llu\n",
                        g_hy4_stream.protected_file,g_hy4_stream.max_slack);
            if (g_hy4_stream.ceiling)
                fprintf(stderr,"hy4 retention: limit %u peak %u live %u\n",
                        g_hy4_stream.ceiling,g_hy4_stream.peak_banks,g_hy4_stream.capacity);
            if (g_hy4_stream.layers)
                fprintf(stderr, "hy4 cache: banks %u hit %llu miss %llu reads %llu fill_ns %llu\n",
                        g_hy4_stream.capacity, hy4_has_pool() ? g_hy4_lru.hit : g_hy4_stream.hits,
                        hy4_has_pool() ? g_hy4_lru.miss : g_hy4_stream.misses,
                        g_hy4_stream.calls, g_hy4_stream.fill_ns);
            if (g_hy4_lru.started)
                fprintf(stderr,"hy4 preissued: %llu layers, %llu complete hits\n",
                        g_hy4_lru.started,g_hy4_lru.finished);
            if (g_hy4_lru.all_hot)
                fprintf(stderr,"hy4 resident hits: %llu batches skipped refill\n",
                        (unsigned long long)g_hy4_lru.all_hot);
            if (g_hy4_lru.whole>=5)
                fprintf(stderr,"hy4 pages: %llu resizes, %llu warm triples, %llu cold fallbacks, %.2f ms\n",
                        g_hy4_lru.reframes,g_hy4_lru.kept_tags,g_hy4_lru.reframe_failed,g_hy4_lru.remap_ns/1e6);
            if (g_hy4_lru.whole)
                fprintf(stderr,"hy4 whole: mode %u promoted %llu rows extra %llu triples in %.2f ms\n",
                        g_hy4_lru.whole,g_hy4_lru.closed,g_hy4_lru.installed,g_hy4_lru.install_ns/1e6);
            if (g_hy4_lru.period || g_hy4_lru.mapped)
                fprintf(stderr,"hy4 cached routing: %llu GPU-only layers cumulative\n",
                        (unsigned long long)g_hy4_lru.mapped);
            if (g_hy4_lru.split)
                fprintf(stderr,"hy4 early gates: %llu batches, %llu rows, %llu down rows\n",
                        g_hy4_lru.splits,g_hy4_lru.advanced,g_hy4_lru.early_down);
            if (g_hy4_lru.tile_mode)
                fprintf(stderr,"hy4 tiles: packed %llu early %llu of %llu\n",
                        g_hy4_lru.packed,g_hy4_lru.early,g_hy4_lru.scheduled);
            if (plg) fprintf(stderr, "hy4 direct: %llu score bytes, %llu projection input rows cumulative\n",
                            (unsigned long long)g_hy4_host.score_bytes, (unsigned long long)g_hy4_host.mtp_rows);
        }
        const double tg = (t3 - t2) / 1000.0;
        fprintf(stderr, "hy4 serve: kept %u fed %u in %.2f s, made %u in %.2f s, %u passes, %u drafted, %u accepted\n",
                keep, n_req - keep, (t2 - t1) / 1000.0, made, tg, passes, drafted, accepted);
        if (turn && hy4_has_pool() && g_hy4_stream.layers)
            fprintf(stderr,"hy4 storage: %u of 41 expert layers streamed through %.2f GiB, %.2f GiB of expert reads during generation\n",
                    g_hy4_stream.layers, hy4_cache_bytes()/1073741824.,
                    (g_hy4_lru.bytes-bytes0)/1073741824.);
        if (turn) { finish = why; continue; }
        printf("end %s kept %u fed %u (%.2fs) made %u (%.2fs, %.2f tok/s) drafted %u accepted %u\n",
               why, keep, n_req - keep, (t2 - t1) / 1000.0, made, tg, tg > 0 ? made / tg : 0.0, drafted, accepted);
        fflush(stdout);
    }
    free(line);
    ds4_tokens_free(&reply);
    if (turn || rc) return rc;
    if (!feof(stdin) || ferror(stdin)) {
        fprintf(stderr, "hy4 serve: input stream failed\n");
        return 1;
    }
    return 0;
}

/* One return boundary for setup failure, interrupted prefill and clean exit.
 * A turn keeps its buffers. Only retiring the serving worker reaches here. */
static int hy4_serve(ds4_model *m, const ds4_weights *w, hy4_turn_fn turn, void *user, const int *limit) {
    hy4_spec_ctx *s=&g_hy4_serve_ctx;
    int rc=hy4_serve_run(m,w,turn,user,limit);
    hy4_ng_end();
    if (s->m && !ds4_gpu_synchronize()) rc=1;
    hy4_close_reader(&g_hy4_io);
    hy4s_free_views(s);
    ds4_gpu_weight_residency(NULL,0);
    hy4_tiles_free();
    for (unsigned i=0; i<g_hy4_stream.capacity; ++i) hy4_drop_bank(i);
    hy4_recur_reset();
    hy4_once_reset();
    hy4_response_free();
    hy4_wd_end_prefill();
    ds4_gpu_hy4_release_scratch();
    if (n1x) ds4_gpu_tensor_free(n1x);
    if (n1o) ds4_gpu_tensor_free(n1o);
    n1x=n1o=NULL;
    n1x_cap=n1o_cap=0;
    /* A failed prefill can still own a wide set. Restore the permanent
     * views before their backing allocation leaves the lifetime stack. */
    if (g_hy4_lifetime.rows>g_hy4_lifetime.base) hy4_work_rows(s,0);
    g_hy4_lifetime.rows=0;
    if (g_hy4_lifetime.shift) ds4_gpu_tensor_free(g_hy4_lifetime.shift);
    g_hy4_lifetime.shift=NULL;
    while (g_hy4_lifetime.count) {
        ds4_gpu_tensor_free(g_hy4_lifetime.owned[--g_hy4_lifetime.count]);
        g_hy4_lifetime.owned[g_hy4_lifetime.count]=NULL;
    }
    free(g_hy4_lifetime.states);
    g_hy4_lifetime.states=NULL;
    g_hy4_lifetime.failed=false;
    g_ga_out=NULL;
    memset(g_wd_kbt,0,sizeof g_wd_kbt);
    hy4_loop_report();
    memset(&g_loop,0,sizeof g_loop);
    if (!s->erows_direct) free(s->rb);
    free(s->dh_inv);
    free(s->views);
    free(s->toks);
    memset(s,0,sizeof *s);
    if (g_hy4_host.q6_count) fprintf(stderr,"hy4 q6u6 in place: %u tensors, %llu products\n",
        g_hy4_host.q6_count,(unsigned long long)g_hy4_host.q6_calls);
    free(g_hy4_host.layout);
    free(g_hy4_host.request);
    memset(&g_hy4_host,0,sizeof g_hy4_host);
    free(g_causal.cells);
    memset(&g_causal,0,sizeof g_causal);
    free(g_hy4_lru.scratch);
    memset(&g_hy4_lru,0,sizeof g_hy4_lru);
    if (g_hy4_sampled) fprintf(stderr,"hy4 serve: %llu requests sampled\n",g_hy4_sampled);
    if (hy4_ql_on()) hy4_ql_report();
    free(g_draw.id); free(g_draw.p); free(g_draw.logits);
    memset(&g_draw,0,sizeof g_draw);
    g_hy4_sampled=g_hy4_rng=0;
    if (g_hy4q6_n) hy4q6_report();
    g_hy4q6_files=g_hy4q6_n=0;
    g_hy4q6_calls=0;
    return rc;
}

#undef HY4S_VIEW
#undef HY4_STEP
#endif
