
//

//

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>
#include <aio.h>
#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "ds4.h"
#include "cache_plan.h"
#include "cache_pressure.h"
#include "ds4_image.h"
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <pwd.h>
#include <sys/sysctl.h>
#include <mach/mach_time.h>
#include <poll.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <mach-o/dyld.h>
#include "ds4_distributed.h"
#include "ds4_tp.h"
#include "ds4_tool_text.h"

enum { LAYERS = 40, WIDE = 5120, STREAMS = 4, STATE = WIDE * STREAMS, WORDS = 129280,
       HEADS = 64, HEAD = 512, TURNED = 64, QUERY = 1280, GROUPS = 8, OUT = 1024, KEYVALUE = 512, WINDOW = 128,
       OWNERS = 4, CHOSEN = 512, INDEX_HEADS = 32, INDEX = 128,
       NAMES = 384, PICKS = 6, INNER = 2304, GATE_UP = 2971648, DOWN = 2969600, EXPERT = 2 * GATE_UP + DOWN,
       NGRAMS = 2, NGRAM_COLUMNS = 24, NGRAM_WIDE = 256, NGRAM_ROW = 144,
       ROWS = 6 };

enum { MERGES = 127741, SLOTS_WORD = 1 << 19, PIECE = 1 << 20 };
static const char *word_at[WORDS];
static uint32_t word_len[WORDS];
static int32_t word_slot[SLOTS_WORD];
static uint64_t pair_slot[SLOTS_WORD];
static int32_t pair_rank[SLOTS_WORD], pair_word[SLOTS_WORD];
static uint16_t byte_letter[256];
static int16_t letter_byte[512];
static int32_t byte_word[256];
static uint8_t kind_of[256];
static uint8_t wide_kind[0x10000];
enum { DIGIT = 1, ALPHA = 2, PUNCT = 4, SPACE = 8, LINE = 16, LETTER = 32, HAN = 64 };
static const char wide_kinds[] =
    "O80-84 S85 O86-9f Sa0 Pa1-a9 Pab-ac Oad Pae-b1 Nb2-b3 Pb4 Pb6-b8 Nb9 Pbb Nbc-be Pbf Pd7 Pf7 P2c2-2c5 P2d2-2df P2e5-2eb P2ed P2ef-2ff P375 P37e P384-385 P387 P3f6 P482 P55a-55f P589-58f P5be P5c0 P5c3 P5c6 "
    "P5f3-5f4 O600-605 P606-60f P61b O61c P61d-61f N660-669 P66a-66d P6d4 O6dd P6de P6e9 N6f0-6f9 P6fd-6fe P700-70d O70f N7c0-7c9 P7f6-7f9 P7fe-7ff P830-83e P85e P888 O890-891 O8e2 P964-965 N966-96f P970 N9e6-9ef "
    "P9f2-9f3 N9f4-9f9 P9fa-9fb P9fd Na66-a6f Pa76 Nae6-aef Paf0-af1 Nb66-b6f Pb70 Nb72-b77 Nbe6-bf2 Pbf3-bfa Nc66-c6f Pc77 Nc78-c7e Pc7f Pc84 Nce6-cef Pd4f Nd58-d5e Nd66-d78 Pd79 Nde6-def Pdf4 Pe3f Pe4f Ne50-e59 "
    "Pe5a-e5b Ned0-ed9 Pf01-f17 Pf1a-f1f Nf20-f33 Pf34 Pf36 Pf38 Pf3a-f3d Pf85 Pfbe-fc5 Pfc7-fda N1040-1049 P104a-104f N1090-1099 P109e-109f P10fb P1360-1368 N1369-137c P1390-1399 P1400 P166d-166e S1680 P169b-169c "
    "P16eb-16ed N16ee-16f0 P1735-1736 P17d4-17d6 P17d8-17db N17e0-17f9 P1800-180a O180e N1810-1819 P1940-1945 N1946-194f N19d0-19da P19de-19ff P1a1e-1a1f N1a80-1a99 P1aa0-1aa6 P1aa8-1aad P1b4e-1b4f N1b50-1b59 "
    "P1b5a-1b6a P1b74-1b7f N1bb0-1bb9 P1bfc-1bff P1c3b-1c3f N1c40-1c49 N1c50-1c59 P1c7e-1c7f P1cc0-1cc7 P1cd3 P1fbd P1fbf-1fc1 P1fcd-1fcf P1fdd-1fdf P1fed-1fef P1ffd-1ffe S2000-200a O200b-200f P2010-2027 S2028-2029 "
    "O202a-202e S202f P2030-205e S205f O2060-206f N2070 N2074-2079 P207a-207e N2080-2089 P208a-208e P20a0-20c0 P2100-2101 P2103-2106 P2108-2109 P2114 P2116-2118 P211e-2123 P2125 P2127 P2129 P212e P213a-213b "
    "P2140-2144 P214a-214d P214f N2150-2182 N2185-2189 P218a-244a N2460-249b P249c-24e9 N24ea-24ff P2500-2775 N2776-2793 P2794-2bff P2ce5-2cea P2cf9-2cfc N2cfd P2cfe-2cff P2d70 P2e00-2e2e P2e30-2fff S3000 "
    "P3001-3004 N3007 P3008-3020 N3021-3029 P3030 P3036-3037 N3038-303a P303d-303f P309b-309c P30a0 P30fb P3190-3191 N3192-3195 P3196-319f P31c0-31ef P3200-321e N3220-3229 P322a-3247 N3248-324f P3250 N3251-325f "
    "P3260-327f N3280-3289 P328a-32b0 N32b1-32bf P32c0-33ff P4dc0-4dff Pa490-a4c6 Pa4fe-a4ff Pa60d-a60f Na620-a629 Pa673 Pa67e Na6e6-a6ef Pa6f2-a716 Pa720-a721 Pa789-a78a Pa828-a82b Na830-a835 Pa836-a839 Pa874-a877 "
    "Pa8ce-a8cf Na8d0-a8d9 Pa8f8-a8fa Pa8fc Na900-a909 Pa92e-a92f Pa95f Pa9c1-a9cd Na9d0-a9d9 Pa9de-a9df Na9f0-a9f9 Naa50-aa59 Paa5c-aa5f Paa77-aa79 Paade-aadf Paaf0-aaf1 Pab5b Pab6a-ab6b Pabeb Nabf0-abf9 Pfb29 "
    "Pfbb2-fbc2 Pfd3e-fd4f Pfdcf Pfdfc-fdff Pfe10-fe19 Pfe30-fe6b Ofeff Pff01-ff0f Nff10-ff19 Pff1a-ff20 Pff3b-ff40 Pff5b-ff65 Pffe0-ffee Offf9-fffb Pfffc-fffd";
static int32_t sym_word[PIECE], sym_next[PIECE], sym_prev[PIECE], sym_n;
static uint64_t sym_heap[2 * PIECE]; static uint32_t sym_heaped;
static int BOS, EOS, SYSTEM, USER, ASSISTANT, THINK, THOUGHT, DSML;
static struct { const char *text; int *word; size_t n; } special[] = {
    {"<｜begin▁of▁sentence｜>", &BOS}, {"<｜end▁of▁sentence｜>", &EOS}, {"[gMASK]", &BOS}, {"<|system|>", &SYSTEM}, {"<｜System｜>", &SYSTEM},
    {"<｜User｜>", &USER}, {"<｜Assistant｜>", &ASSISTANT}, {"<|user|>", &USER}, {"<|assistant|>", &ASSISTANT}, {"<think>", &THINK}, {"</think>", &THOUGHT}, {"｜DSML｜", &DSML} };
enum { SPECIALS = sizeof special / sizeof *special };

typedef struct { __unsafe_unretained id<MTLBuffer> b; uint64_t at; } place;
enum { CORE, SPARK, PAIRS, FOLLOWERS, TAUGHT, DENSE, DRAFT, FIRST_LOOK, FILES };
static struct { const char *name; uint8_t *at; uint64_t bytes; id<MTLBuffer> b; } file[FILES] = {
    [CORE] = {"DeepSeek-V4.1-Flash-1214.core"}, [SPARK] = {"DeepSeek-V4.1-Flash-1214-DSpark.core"}, [PAIRS] = {"draft/q8.span"}, [FOLLOWERS] = {"draft/next256.dat"}, [TAUGHT] = {"taught/taught2.bin"},
    [DENSE] = {"dense/dense6_q4s8e.bin"}, [DRAFT] = {"dense/draft9_q4s8e.bin"}, [FIRST_LOOK] = {"dense/joint_q2s.bin"} };
static const __fp16 *embedding; static const uint16_t *ngram_kv[2];
static char pack[1024], fault[512];
static int expert_file[LAYERS], ngram_file;

static place last_norm, output,
    attn_mix[LAYERS], attn_mix_base[LAYERS], attn_mix_scale[LAYERS], attn_norm[LAYERS], ffn_mix[LAYERS], ffn_mix_base[LAYERS], ffn_mix_scale[LAYERS], ffn_norm[LAYERS],
    sinks[LAYERS], query_a[LAYERS], query_b[LAYERS], query_norm[LAYERS], keyval[LAYERS], keyval_norm[LAYERS], out_a[LAYERS], out_b[LAYERS],
    router[LAYERS], router_bias[LAYERS], router_bias_vl[LAYERS], shared_gate[LAYERS], shared_up[LAYERS], shared_down[LAYERS],
    ngram_q_norm[LAYERS], ngram_k_norm[LAYERS], pool_kv[LAYERS], pool_norm[LAYERS], pool_gate[LAYERS], index_k[LAYERS], index_norm[LAYERS], index_q[LAYERS], index_radius[LAYERS],

    d_attn_mix[3], d_attn_mix_base[3], d_attn_mix_scale[3], d_attn_norm[3], d_ffn_mix[3], d_ffn_mix_base[3], d_ffn_mix_scale[3], d_ffn_norm[3], d_sinks[3], d_query_a[3], d_query_b[3], d_query_norm[3],
    d_keyval[3], d_keyval_norm[3], d_out_a[3], d_out_b[3], d_router[3], d_router_bias[3], d_shared_gate[3], d_shared_up[3], d_shared_down[3], d_main, d_main_norm, d_last_norm, d_sure;
static const struct { const char *name; place *to; } weight[] = {
    {"output_norm", &last_norm}, {"output", &output},
    {"blk.%.hc_attn_fn", attn_mix}, {"blk.%.hc_attn_base", attn_mix_base}, {"blk.%.hc_attn_scale", attn_mix_scale}, {"blk.%.attn_norm", attn_norm},
    {"blk.%.hc_ffn_fn", ffn_mix}, {"blk.%.hc_ffn_base", ffn_mix_base}, {"blk.%.hc_ffn_scale", ffn_mix_scale}, {"blk.%.ffn_norm", ffn_norm}, {"blk.%.attn_sinks", sinks},
    {"blk.%.attn_q_a", query_a}, {"blk.%.attn_q_b", query_b}, {"blk.%.attn_q_a_norm", query_norm}, {"blk.%.attn_kv", keyval}, {"blk.%.attn_kv_a_norm", keyval_norm}, {"blk.%.attn_output_a", out_a}, {"blk.%.attn_output_b", out_b},
    {"blk.%.ffn_gate_inp", router}, {"blk.%.exp_probs_b", router_bias}, {"blk.%.exp_probs_b_vl", router_bias_vl}, {"blk.%.ffn_gate_shexp", shared_gate}, {"blk.%.ffn_up_shexp", shared_up}, {"blk.%.ffn_down_shexp", shared_down},
    {"blk.%.engram_q_norm", ngram_q_norm}, {"blk.%.engram_k_norm", ngram_k_norm}, {"blk.%.attn_compressor_kv", pool_kv}, {"blk.%.attn_compressor_norm", pool_norm},
    {"blk.%.attn_compressor_gate", pool_gate}, {"blk.%.indexer.attn_k", index_k}, {"blk.%.indexer.k_norm", index_norm}, {"blk.%.indexer.attn_q_b", index_q}, {"blk.%.indexer.proj", index_radius},
    {"mtp.%.hc_attn_fn", d_attn_mix}, {"mtp.%.hc_attn_base", d_attn_mix_base}, {"mtp.%.hc_attn_scale", d_attn_mix_scale}, {"mtp.%.attn_norm", d_attn_norm},
    {"mtp.%.hc_ffn_fn", d_ffn_mix}, {"mtp.%.hc_ffn_base", d_ffn_mix_base}, {"mtp.%.hc_ffn_scale", d_ffn_mix_scale}, {"mtp.%.ffn_norm", d_ffn_norm}, {"mtp.%.attn_sinks", d_sinks},
    {"mtp.%.attn_q_a", d_query_a}, {"mtp.%.attn_q_b", d_query_b}, {"mtp.%.attn_q_a_norm", d_query_norm}, {"mtp.%.attn_kv", d_keyval}, {"mtp.%.attn_kv_a_norm", d_keyval_norm}, {"mtp.%.attn_output_a", d_out_a}, {"mtp.%.attn_output_b", d_out_b},
    {"mtp.%.ffn_gate_inp", d_router}, {"mtp.%.exp_probs_b", d_router_bias}, {"mtp.%.ffn_gate_shexp", d_shared_gate}, {"mtp.%.ffn_up_shexp", d_shared_up}, {"mtp.%.ffn_down_shexp", d_shared_down},
    {"mtp.0.main_proj", &d_main}, {"mtp.0.main_norm", &d_main_norm}, {"mtp.2.norm", &d_last_norm}, {"mtp.2.confidence_head.proj", &d_sure} };

static uint64_t ngram_rows[NGRAMS], ngram_prime[NGRAMS][NGRAM_COLUMNS], ngram_mult[NGRAMS][4];
static uint32_t ngram_word[WORDS], ngram_words, ngram_blank;
static const uint8_t *head_at, *head_end;
static const uint8_t *words_at, *merges_at;

static id<MTLDevice> gpu;
static id<MTLCommandQueue> line_up;
static id<MTLBuffer> work; static uint64_t work_used;
static const uint64_t WORK_MOST = 16ull << 30;

enum { FIRST_MIX, SPREAD, MIX_DOWN, PLAIN_NORM, SINKHORN, NORM, NORM_HALF, MATRIX_F16_1, TURN, TURN_TABLE, ANGLES, ROUND, COPY, COPY_HALF, HALVES, POOL_TWO, SCORE_FEW, TOP_FEW, TOP, OCTETS, BLOCK_PEAKS, BLOCK_ROWS, BLOCK_SCORES, BLOCKS_GONE,
       BACK, BACK_ALL, BACK_ALL_SUM, NGRAM_ADD, ROUTER, GATE, WAIT, PLANES, BUILD, JOIN, SUM_SIX,
       K2_FIRST, K3_FIRST, K4_FIRST, K5_ONE, K6_ONE, K2_TWO, K3_TWO, K3_GATE_UP, K4_TWO, K5_TWO, K6_TWO, K2_QUERY, K3_QUERY, K4_QUERY, K5_QUERY, K6_QUERY,
       K2_OUT_A, K3_OUT_A, K4_OUT_A, K5_OUT_A, K6_OUT_A, K2_OUT_B, K3_OUT_B, K4_OUT_B, K5_OUT_B, K6_OUT_B, K2_ROUTE, K3_ROUTE, K4_ROUTE, K5_ROUTE, K6_ROUTE, K2_DOWN, K3_DOWN, K4_DOWN, K5_DOWN, K6_DOWN,
       K2_NGRAM, K3_NGRAM, K4_NGRAM, K5_NGRAM, K6_NGRAM, K2_F16, K3_F16, K4_F16, K5_F16, K6_F16, K2_F16_4, K3_F16_4, K4_F16_4, K5_F16_4, K6_F16_4, K2_WORDS, K3_WORDS, K4_WORDS, K5_WORDS, K6_WORDS,
       FIR_UP_2, FIR_UP_4,
       MATRIX_F32, RING_MIX, K2_ONE, K3_ONE, K4_ONE, D_BACK, D_BACK_SUM, D_ROUTER, D_UP, D_PLANES, D_DOWN_, D_WORDS, D_WORDS3,
       T_MIX, T_MIX_SUM, T_TURNED, T_SPLIT, T_SPLIT_SUM, T_WHOLE, T_BACK, T_OUT_X, T_OUT_A, T_OUT_B, T_OUT_SUM, T_ROUTE, T_UP_1, T_UP_2, T_UP_4, T_PLANES, T_DOWN, T_NGRAM, T_HIDE, T_PACK, T_SCORES, T_F16_2, T_F16_4, T_ROPE, LEAN, LEAN_FAR, LEAN_ADD, NGRAM_OPEN, ONCE_OUT, MIX_NEXT, SUM_READY, SIZED, LOW_READY, KEYS_READY, QUERY_READY, HEADS_READY, GATE_READY, QUERY_HALVES,
       V_MATRIX, V_ROUND, V_ADD_BIAS, V_NORM, V_THREE, V_LOOK, V_BIAS_ADD, V_SWIGLU, V_ADD, V_THREE_BY_THREE, V_GELU, CURVED_B, FEW_S16, FEW_S32, FEW_W16, FEW_W32, SUM_ALL, KERNELS };
static id<MTLComputePipelineState> kernel[KERNELS];
static const struct { const char *name; short groups; } kernel_is[KERNELS] = {
    [SUM_ALL] = {"sum_all"},
    [FEW_S16] = {"thin_16_0_1"}, [FEW_S32] = {"thin_32_0_1"}, [FEW_W16] = {"thin_16_0_0"}, [FEW_W32] = {"thin_32_0_0"},
    [FIRST_MIX] = {"kernel_llms_hc_pre_fused_rows"}, [SPREAD] = {"kernel_llms_hc_expand4_v4b"}, [MIX_DOWN] = {"kernel_llms_hc_weighted_sum_v4b"},
    [PLAIN_NORM] = {"kernel_rms_norm_f32_4"}, [SINKHORN] = {"kernel_dsv4_hc_split_sinkhorn"}, [NORM] = {"kernel_rms_norm_mul_f32_4_b"}, [NORM_HALF] = {"kernel_rms_norm_mul_f32_4_hx"}, [MATRIX_F16_1] = {"kernel_mul_mv_f16_f32_4", 8},
    [TURN] = {"kernel_llms_dsv41_rope_rows"}, [TURN_TABLE] = {"kernel_llms_dsv41_rope_tab"}, [ANGLES] = {"kernel_llms_rope_table"}, [ROUND] = {"kernel_dsv41_quantize"}, [COPY] = {"kernel_cpy_contig_f16_f16_bits_4"}, [COPY_HALF] = {"kernel_cpy_contig_f32_f16_4"},
    [HALVES] = {"kernel_llms_f32_to_f16_rows", 1}, [POOL_TWO] = {"kernel_dsv41_pool2"}, [SCORE_FEW] = {"kernel_glm_indexer_score_one_direct"}, [TOP_FEW] = {"kernel_argsort_f32_i32_desc_shuffle"}, [TOP] = {"kernel_llms_topk_radix"}, [OCTETS] = {"score_octets"}, [BLOCK_PEAKS] = {"block_peaks"}, [BLOCK_ROWS] = {"block_rows"}, [BLOCK_SCORES] = {"block_scores"}, [BLOCKS_GONE] = {"blocks_gone"},
    [BACK] = {"llms_mqa7_partial"}, [BACK_ALL] = {"kernel_llms_att2_r16qjh16"}, [BACK_ALL_SUM] = {"kernel_llms_att_reduce_v3"}, [NGRAM_ADD] = {"kernel_llms_engram_add_par"},
    [ROUTER] = {"llms_router41"}, [GATE] = {"kernel_swiglu_flat_f32_hx"}, [WAIT] = {"llms_db_wait"}, [PLANES] = {"kernel_llms_bs64_xplanes_par"}, [BUILD] = {"kernel_build749"}, [JOIN] = {"llms_join713"}, [SUM_SIX] = {"llms_sum6_add"},
    [K2_FIRST] = {"kernel_llms_q4l_mv_k2_r4_bxh_d2s", 258}, [K3_FIRST] = {"kernel_llms_q4l_mv_k3_d2s_a8b4", 258}, [K4_FIRST] = {"kernel_llms_q4l_mv_k4_d2s_a4b4", 258}, [K5_ONE] = {"kernel_llms_q4l_mv_k5_r4_bxh", 258}, [K6_ONE] = {"kernel_llms_q4l_mv_k6_r4_bxh", 258},
    [K2_TWO] = {"kernel_llms_q4l_mv_k2_d2m_a8b8", 258}, [K3_TWO] = {"kernel_llms_q4l_mv_k3_d2m_a8b4", 258}, [K3_GATE_UP] = {"kernel_llms_q4l_mv_k3_d2m_a8b8", 258}, [K4_TWO] = {"kernel_llms_q4l_mv_k4_d2m_a4b4", 258}, [K5_TWO] = {"kernel_llms_q4l_mv_k5_d2m_rsg4", 4}, [K6_TWO] = {"kernel_llms_q4l_mv_k6_d2m_rsg4", 4},
    [K2_QUERY] = {"query_wide_2"}, [K3_QUERY] = {"query_wide_3"}, [K4_QUERY] = {"query_wide_4"}, [K5_QUERY] = {"kernel_m1_fixed_qb5"}, [K6_QUERY] = {"kernel_m1_fixed_qb6"},
    [K2_OUT_A] = {"kernel_duplex2_a"}, [K3_OUT_A] = {"kernel_duplex3_a"}, [K4_OUT_A] = {"kernel_duplex_a"}, [K5_OUT_A] = {"kernel_duplex5_a"}, [K6_OUT_A] = {"kernel_duplex6_a"},
    [K2_OUT_B] = {"kernel_duplex2_b"}, [K3_OUT_B] = {"kernel_duplex3_b"}, [K4_OUT_B] = {"kernel_duplex_b"}, [K5_OUT_B] = {"kernel_duplex5_b"}, [K6_OUT_B] = {"kernel_duplex6_b"},
    [K2_ROUTE] = {"kernel_llms_mx8_mv_k2_r4", 4}, [K3_ROUTE] = {"kernel_llms_mx8_mv_k3_r2", 4}, [K4_ROUTE] = {"kernel_llms_mx8_mv_k4_r2", 4}, [K5_ROUTE] = {"kernel_llms_mx8_mv_k5_r2", 4}, [K6_ROUTE] = {"kernel_llms_mx8_mv_k6_r2", 4},
    [K2_DOWN] = {"kernel_llms_q4l_mv_k2_r8_bxh_rsg4", 4}, [K3_DOWN] = {"kernel_llms_q4l_mv_k3_r4_bxh_rsg4", 4}, [K4_DOWN] = {"kernel_llms_q4l_mv_k4_r4_bxh_rsg4", 4}, [K5_DOWN] = {"kernel_llms_q4l_mv_k5_r4_bxh_rsg4", 4}, [K6_DOWN] = {"kernel_llms_q4l_mv_k6_r4_bxh_rsg4", 4},
    [K2_NGRAM] = {"m1_x8_c2r4"}, [K3_NGRAM] = {"m1_x8_c4r4"}, [K4_NGRAM] = {"m1_x8_f4r4"}, [K5_NGRAM] = {"m1_x8_f5r4"}, [K6_NGRAM] = {"m1_x8_f6r4"},
    [K2_F16] = {"kernel_llms_f16_mv_k2_r4", 2}, [K3_F16] = {"kernel_llms_f16_mv_k3_r2", 2}, [K4_F16] = {"kernel_llms_f16_mv_k4_r2", 2}, [K5_F16] = {"kernel_llms_f16_mv_k5_r2", 2}, [K6_F16] = {"kernel_llms_f16_mv_k6_r2", 2},
    [K2_F16_4] = {"kernel_llms_f16_mv_k2_r4", 4}, [K3_F16_4] = {"kernel_llms_f16_mv_k3_r2", 4}, [K4_F16_4] = {"kernel_llms_f16_mv_k4_r2", 4}, [K5_F16_4] = {"kernel_llms_f16_mv_k5_r2", 4}, [K6_F16_4] = {"kernel_llms_f16_mv_k6_r2", 4},
    [K2_WORDS] = {"kernel_llms_q4l_mv_k2_r8_fxh", 258}, [K3_WORDS] = {"kernel_llms_q4l_mv_k3_r8_fxh", 258}, [K4_WORDS] = {"kernel_llms_q4l_mv_k4_r4_fxh", 258}, [K5_WORDS] = {"kernel_llms_q4l_mv_k5_r4_fxh", 258}, [K6_WORDS] = {"kernel_llms_q4l_mv_k6_r4_fxh", 258},
    [FIR_UP_2] = {"kernel_fir725_two"}, [FIR_UP_4] = {"kernel_fir739_post"},
    [MATRIX_F32] = {"kernel_mul_mv_f32_f32_4", 8}, [RING_MIX] = {"kernel_ds4_ring_mix"}, [K2_ONE] = {"kernel_llms_q4l_mv_k2_r4_bxh", 258}, [K3_ONE] = {"kernel_llms_q4l_mv_k3_r4_bxh", 258}, [K4_ONE] = {"kernel_llms_q4l_mv_k4_r4_bxh", 258},
    [D_BACK] = {"llms_mqa_partial"}, [D_BACK_SUM] = {"llms_mqa_reduce"}, [D_ROUTER] = {"llms_draft_route"}, [D_UP] = {"kernel_llms_bs64_k1_p5_f32"}, [D_PLANES] = {"kernel_llms_g32d_xplanes"}, [D_DOWN_] = {"kernel_llms_g32d_down1_p5_f32"}, [D_WORDS] = {"llms_q2s_k5_ix"}, [D_WORDS3] = {"llms_q2s_k3_ix"},
    [T_MIX] = {"llms_mix24"}, [T_MIX_SUM] = {"llms_mix24_sum"}, [T_TURNED] = {"packed_columns"}, [T_SPLIT] = {"split_columns"}, [T_SPLIT_SUM] = {"fold_columns"}, [T_WHOLE] = {"whole_columns"}, [T_BACK] = {"kernel_llms_att2_h32pv2"},
    [T_OUT_X] = {"kernel_llms_duo933_x"}, [T_OUT_A] = {"kernel_llms_duo933_a2"}, [T_OUT_B] = {"kernel_llms_duo933_s2"}, [T_OUT_SUM] = {"kernel_llms_duo933_end"}, [T_ROUTE] = {"kernel_llms_router_bf16_tile32"}, [T_UP_1] = {"kernel_fir739_k1_p4_f32_prompt6"}, [T_UP_2] = {"kernel_fir739_k2_p4_f32_prompt6"}, [T_UP_4] = {"kernel_fir739_k4_p4_f32_prompt6"},
    [T_PLANES] = {"kernel_llms_g32d_xplanes"}, [T_DOWN] = {"kernel_fir739_packet"}, [T_NGRAM] = {"m1_x8_g64"}, [T_HIDE] = {"llms_minus_inf_tails"}, [T_PACK] = {"m1_ix_pack"}, [T_SCORES] = {"m1_ix_scores"},
    [T_F16_2] = {"kernel_llms_mul_mv_f16_f32_sgmt32a_k4r2"}, [T_F16_4] = {"kernel_llms_mul_mv_f16_f32_sgmt32a_k4r4"}, [T_ROPE] = {"kernel_dsv41_rope"}, [CURVED_B] = {"kernel_ds41_curved_b"}, [LEAN] = {"lean"}, [LEAN_FAR] = {"lean_far"}, [LEAN_ADD] = {"lean_add"}, [NGRAM_OPEN] = {"ngram_open"}, [ONCE_OUT] = {"once_out"}, [MIX_NEXT] = {"mix_next"}, [SUM_READY] = {"sum_ready"}, [SIZED] = {"sized"}, [LOW_READY] = {"low_ready"}, [KEYS_READY] = {"keys_ready"}, [QUERY_READY] = {"query_ready"}, [HEADS_READY] = {"heads_ready"}, [QUERY_HALVES] = {"query_halves"}, [GATE_READY] = {"gate_ready"},
    [V_MATRIX] = {"kernel_glm53_mul_mm_bf16_f32"}, [V_ROUND] = {"kernel_deepseek4_vision_round_bf16"}, [V_ADD_BIAS] = {"kernel_glm53_vision_add_bias"}, [V_NORM] = {"kernel_glm53_vision_rms_bf16"}, [V_THREE] = {"kernel_deepseek4_vision_qkv_rope"}, [V_LOOK] = {"kernel_glm53_vision_attention"},
    [V_BIAS_ADD] = {"kernel_deepseek41_vision_bias_residual"}, [V_SWIGLU] = {"kernel_deepseek41_vision_swiglu_split"}, [V_ADD] = {"kernel_deepseek4_vision_add_residual"}, [V_THREE_BY_THREE] = {"kernel_deepseek4_vision_aligner_reorder"}, [V_GELU] = {"kernel_deepseek4_vision_gelu_bias"} };
static id<MTLCommandBuffer> run; static id<MTLComputeCommandEncoder> now;
static float speed_near[32], speed_far[32];

enum { SLAB = 64, PLACES = LAYERS * NAMES, SLABS = PLACES / SLAB, FLYING = 96, BOOK = 2048, PLAN = 512 };
static id<MTLBuffer> slab[SLABS]; static uint8_t *slab_at[SLABS]; static uint64_t slab_gpu[SLABS];
static int backing_id[SLABS]; static bool backing_live[SLABS], backing_present[SLABS], backing_starting;
static bool keep_wanted; static void persist_slot(int p, int expert); static struct { uint64_t pack; uint32_t runs; int32_t lies[PLACES]; } *kept;
static int places, places_most = PLACES;
static int32_t place_of[LAYERS * NAMES], holds[PLACES];
static uint32_t used_at[PLACES], clock_of_layers = 1024;
enum { URGENT, SOON, LATE, ON_ITS_WAY = 0x40000000, PIECE_LATE = 1 << 20, PIECE_DUE = 3 << 20 };
static struct { struct aiocb io; int32_t expert, place, kind, due; uint32_t got, asked, turn; } flying[FLYING]; static int lines_of[3]; static uint32_t lines_opened;
static uint32_t box_ticket, flag_said; static int open_layer, open_rows, open_missing;
static id stay;
static place gate_table, up_table, down_table;
static place plans, flag, flag_marks, box, words_of_rows;
static uint64_t reads, read_bytes, asked, asked_here;

enum { TILE = 256, RING = 256, LONGEST = 1 << 20 };
static place streams[2], next_x, normed, half, mixes, split_attn, split_ffn, split_first, scratch_a, scratch_b, scratch_c, half_low, draft_sees, tails_b,
    query, query_low, kv, heads, partial, low, block, scores, odds, picked, picked_weight, chosen, index_query, index_radius_of, index_scores, index_key, pooled, pool_rows, turn_table,
    planes_a, planes_b, middle, tails, ngram_in, out_odds,
    router8[LAYERS], ngram8[NGRAMS], sight8[2][LAYERS], ahead[2];
static place d_state, d_flat, d_three, d_quarter, d_split_a, d_split_b, d_streams[2], d_bias, d_mid[3], d_order, d_odds, d_gate_bank[3], d_up_bank[3], d_down_bank[3];
static id<MTLBuffer> d_experts; static bool d_on;
static float counted[2][5][10][2];

enum { PICTURES = 64, BARE = 1 << 19, HEADS_B = 1 << 18, EIGHT = 8, MARKS = 12, MARK_KV = LAYERS + 3, TALKS = 64 };
typedef struct { float t, p, m, penalty; int k; } draw_rule;
struct ds4_session { int ctx, seen, row; bool live; };
typedef struct {
    struct ds4_session the_session; bool open, laid;
    place window_kv[LAYERS], d_window[3], pool_ring, long_kv[OWNERS], long_index[OWNERS];
    uint64_t logical_rows;
    place gone_list[2]; int gone_n[2], window_now;
    int history[LONGEST], history_n; ds4_tokens said;
    struct { int at, n; const float *rows; uint8_t sign[32]; } picture[PICTURES]; int pictures;

    int source[LONGEST], chain[LONGEST], last16[1 << 18], word_last[WORDS], gone_by[2][LONGEST], own_from;
    float nats[LONGEST]; double nats_before[LONGEST + 1], saved_leave[LONGEST], pending_leave; uint8_t copy_kind[LONGEST]; uint32_t evidence[LONGEST]; int own_since, new_until[LONGEST + 1];
    int lag_held, list_go; double list_hold;
    struct { int start, last; double leave; } small[4]; int small_n, pending_at, pending_start;
    int recent_pos[64][5];
    int word_was[64], last_was[64]; bool plain_word[64];
    float shy; bool shown[WORDS]; int shown_all[WORDS], shown_n;
    int bare[BARE], bare_before[BARE], bare_last[HEADS_B], bare_n;
    int odds_at, odds_n, last_row, oldest;
    struct { int at; union { uint16_t kv[MARK_KV][WINDOW][KEYVALUE]; uint32_t span[20][WINDOW][KEYVALUE]; }; float pool[6][KEYVALUE]; } mark[MARKS]; int interior, last_tile, stopped_at, last_offset, branched_at;
    int first_cut, next_sure; draw_rule extra_rule; int short_to, *short_word, short_n; place d_short; uint32_t in_short[WORDS]; double wrote_at; float odds_kept[ROWS][WORDS];
    ds4_session_progress_fn tell_read; void *tell_read_to; bool (*stop_asked)(void *); void *stop_from; void (*tell_shown)(void *, const char *, int, int); void *tell_shown_to;
} talk;
static talk first_talk, *talk_of[TALKS] = {&first_talk}, *now_talk = &first_talk;
#define the_session now_talk->the_session
#define short_word now_talk->short_word
#define short_n now_talk->short_n
#define in_short now_talk->in_short
#define d_short now_talk->d_short
#define window_kv now_talk->window_kv
#define d_window now_talk->d_window
#define pool_ring now_talk->pool_ring
#define long_kv now_talk->long_kv
#define long_index now_talk->long_index
#define gone_list now_talk->gone_list
#define gone_n now_talk->gone_n
#define window_now now_talk->window_now
#define history now_talk->history
#define history_n now_talk->history_n
#define said now_talk->said
#define picture now_talk->picture
#define pictures now_talk->pictures
#define source now_talk->source
#define chain now_talk->chain
#define last16 now_talk->last16
#define word_last now_talk->word_last
#define gone_by now_talk->gone_by
#define own_from now_talk->own_from
#define nats now_talk->nats
#define nats_before now_talk->nats_before
#define saved_leave now_talk->saved_leave
#define pending_leave now_talk->pending_leave
#define copy_kind now_talk->copy_kind
#define evidence now_talk->evidence
#define own_since now_talk->own_since
#define new_until now_talk->new_until
#define lag_held now_talk->lag_held
#define list_go now_talk->list_go
#define list_hold now_talk->list_hold
#define small now_talk->small
#define small_n now_talk->small_n
#define pending_at now_talk->pending_at
#define pending_start now_talk->pending_start
#define word_was now_talk->word_was
#define last_was now_talk->last_was
#define plain_word now_talk->plain_word
#define shy now_talk->shy
#define shown now_talk->shown
#define shown_all now_talk->shown_all
#define shown_n now_talk->shown_n
#define bare now_talk->bare
#define bare_before now_talk->bare_before
#define bare_last now_talk->bare_last
#define bare_n now_talk->bare_n
#define odds_at now_talk->odds_at
#define odds_n now_talk->odds_n
#define last_row now_talk->last_row
#define oldest now_talk->oldest
#define mark now_talk->mark
#define first_cut now_talk->first_cut
#define next_sure now_talk->next_sure
#define extra_rule now_talk->extra_rule
#define tell_read now_talk->tell_read
#define tell_read_to now_talk->tell_read_to
#define stop_asked now_talk->stop_asked
#define stop_from now_talk->stop_from
#define tell_shown now_talk->tell_shown
#define tell_shown_to now_talk->tell_shown_to

static struct { talk *t; int at, k, row; } whose[ROWS]; static int whose_n;
static talk *row_talk[ROWS]; static int row_at[ROWS], row_whose[ROWS];
#define EACH for (int j_ = 0; j_ < whose_n; j_++) if ((now_talk = whose[j_].t) != NULL)
#define ITS_AT whose[j_].at
#define ITS_K whose[j_].k
#define ITS_ROW ((uint64_t)whose[j_].row)
static void rows_of(int at, int k) {
    const int row = whose_n ? whose[whose_n - 1].row + whose[whose_n - 1].k : 0; for (int r = 0; r < k; r++) row_talk[row + r] = now_talk, row_at[row + r] = at + r, row_whose[row + r] = whose_n;
    whose[whose_n].t = now_talk; whose[whose_n].at = at; whose[whose_n].k = k; whose[whose_n++].row = row;
}

static int picture_of(int p) { for (int i = 0; i < pictures; i++) if (p >= picture[i].at && p < picture[i].at + picture[i].n) return i; return -1; }
static int until_border(int p, int k) { for (int i = 0; i < pictures; i++) for (int e = 0, b = picture[i].at; e < 2; e++, b += picture[i].n) if (p < b && p + k > b) k = b - p; return k; }
static bool tile_sees;

enum { L_QUERY_A, L_KEYS, L_QUERY_B, L_OUT, L_GATE, L_UP, L_DOWN, LEANS };
static const uint32_t lean_is[LEANS][4] = {{WIDE, QUERY, 1, 0}, {WIDE, KEYVALUE, 1, 6400}, {QUERY, HEADS * HEAD, 1, 12032}, {4096, WIDE, 16, 46080}, {WIDE, INNER, 1, 193536}, {WIDE, INNER, 1, 200960}, {INNER, WIDE, 1, 208384}};
static place directions[LAYERS], sizes[LAYERS], lean_far; static bool taught;

static uint64_t mix(const void *p, uint64_t n) { const uint8_t *s = p; uint64_t h = 1469598103934665603ull; for (uint64_t i = 0; i < n; i++) h = (h ^ s[i]) * 1099511628211ull; return h ^ h >> 29; }
static int word_of(const char *s, uint64_t n) {
    for (uint64_t h = mix(s, n) & (SLOTS_WORD - 1);; h = (h + 1) & (SLOTS_WORD - 1)) { const int w = word_slot[h] - 1; if (w < 0 || (word_len[w] == n && !memcmp(word_at[w], s, n))) return w; }
}
static int64_t pair_of(int a, int b) {
    const uint64_t key = (uint64_t)(uint32_t)a << 32 | (uint32_t)(b + 1);
    for (uint64_t h = key * 0x9E3779B97F4A7C15ull >> 45;; h = (h + 1) & (SLOTS_WORD - 1)) if (pair_slot[h] == key || !pair_slot[h]) return pair_slot[h] ? (int64_t)h : -1 - (int64_t)h;
}
static uint32_t letter(uint32_t c, char *o) {
    if (c < 0x80) { o[0] = (char)c; return 1; }
    o[0] = (char)(0xc0 | c >> 6); o[1] = (char)(0x80 | (c & 63)); return 2;
}
static bool words_ready;
static const char *words_open(const char *(*text)(int kind, uint32_t i, uint64_t *n)) {
    uint32_t extra = 256; char o[2];
    memset(letter_byte, -1, sizeof letter_byte);
    for (int b = 0; b < 256; b++) {
        const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        letter_byte[byte_letter[b] = plain ? (uint16_t)b : (uint16_t)extra++] = (int16_t)b;
        const bool alpha = (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z');
        kind_of[b] = (b >= '0' && b <= '9' ? DIGIT : 0) | (alpha ? ALPHA | LETTER : 0) | (b > 32 && b < 127 && !alpha && !(b >= '0' && b <= '9') ? PUNCT : 0)
                   | (b == ' ' || (b >= 9 && b <= 13) ? SPACE : 0) | (b == '\n' || b == '\r' ? LINE : 0) | (b >= 128 ? LETTER : 0);
    }
    memset(wide_kind, LETTER, sizeof wide_kind);
    for (const char *w = wide_kinds; *w;) {
        const uint8_t k = *w == 'N' ? DIGIT : *w == 'P' ? PUNCT : *w == 'S' ? SPACE : 0; char *end; uint32_t a = (uint32_t)strtoul(w + 1, &end, 16), b = *end == '-' ? (uint32_t)strtoul(end + 1, &end, 16) : a;
        memset(wide_kind + a, k, b - a + 1); w = end + (*end == ' ');
    }
    memset(wide_kind + 0x3040, HAN, 0xc0); memset(wide_kind + 0x4e00, HAN, 0x9fa6 - 0x4e00);
    for (uint32_t i = 0; i < WORDS; i++) {
        uint64_t n; const char *s = text(0, i, &n); if (!s) return "the words of the model are cut short";
        word_at[i] = s; word_len[i] = (uint32_t)n;
        uint64_t h = mix(s, n) & (SLOTS_WORD - 1); while (word_slot[h]) h = (h + 1) & (SLOTS_WORD - 1);
        word_slot[h] = (int32_t)i + 1;
    }
    for (int b = 0; b < 256; b++) if ((byte_word[b] = word_of(o, letter(byte_letter[b], o))) < 0) return "a byte has no word";
    for (uint32_t i = 0; i < MERGES; i++) {
        uint64_t n; const char *s = text(1, i, &n), *gap = s ? memchr(s + 1, ' ', n - 1) : NULL; char both[1024];
        if (!gap || n >= sizeof both) return "the merges of the model are cut short";
        const uint64_t l = (uint64_t)(gap - s); memcpy(both, s, l); memcpy(both + l, gap + 1, n - l - 1);
        const int a = word_of(s, l), b = word_of(gap + 1, n - l - 1), c = word_of(both, n - 1);
        if (a < 0 || b < 0 || c < 0) return "a merge makes no word";
        const int64_t h = pair_of(a, b); if (h >= 0) continue;
        pair_slot[-1 - h] = (uint64_t)(uint32_t)a << 32 | (uint32_t)(b + 1); pair_rank[-1 - h] = (int32_t)i; pair_word[-1 - h] = c;
    }
    for (int i = 0; i < SPECIALS; i++) if ((*special[i].word = word_of(special[i < 2 ? i : i].text, special[i].n = strlen(special[i].text))) < 0 && i != 2 && i != 3 && i != 7 && i != 8) return "a mark of the conversation has no word";
    for (int i = 0; i < SPECIALS; i++) { const int w = word_of(special[i].text, special[i].n); if (w >= 0) *special[i].word = w; }
    words_ready = true; return NULL;
}
static void sym_offer(int i) {
    const int j = sym_next[i]; if (j < 0) return;
    const int64_t h = pair_of(sym_word[i], sym_word[j]); if (h < 0) return;
    const uint64_t v = (uint64_t)pair_rank[h] << 32 | (uint32_t)i;
    uint32_t k = sym_heaped++; for (; k && sym_heap[(k - 1) >> 1] > v; k = (k - 1) >> 1) sym_heap[k] = sym_heap[(k - 1) >> 1];
    sym_heap[k] = v;
}
static void piece(const uint8_t *s, uint32_t n, ds4_tokens *out) {
    for (uint32_t i = 0; i < n; i++) { sym_word[i] = byte_word[s[i]]; sym_prev[i] = (int)i - 1; sym_next[i] = i + 1 < n ? (int)i + 1 : -1; }
    sym_heaped = 0; for (uint32_t i = 0; i + 1 < n; i++) sym_offer((int)i);
    while (sym_heaped) {
        const uint64_t top = sym_heap[0], v = sym_heap[--sym_heaped];
        for (uint32_t k = 0, c;; k = c) { c = 2 * k + 1; if (c + 1 < sym_heaped && sym_heap[c + 1] < sym_heap[c]) c++; if (c >= sym_heaped || sym_heap[c] >= v) { sym_heap[k] = v; break; } sym_heap[k] = sym_heap[c]; }
        const int i = (int)(uint32_t)top, j = sym_word[i] < 0 ? -1 : sym_next[i]; if (j < 0) continue;
        const int64_t h = pair_of(sym_word[i], sym_word[j]); if (h < 0 || pair_rank[h] != (int32_t)(top >> 32)) continue;
        sym_word[i] = pair_word[h]; sym_word[j] = -1; sym_next[i] = sym_next[j]; if (sym_next[i] >= 0) sym_prev[sym_next[i]] = i;
        sym_offer(i); if (sym_prev[i] >= 0) sym_offer(sym_prev[i]);
    }
    for (int i = 0; i >= 0 && n; i = sym_next[i]) ds4_tokens_push(out, sym_word[i]);
}
static uint32_t letter_at(const uint8_t *s, uint64_t left, uint32_t *c) {
    const uint32_t a = s[0], n = a < 0x80 ? 1 : (a & 0xe0) == 0xc0 ? 2 : (a & 0xf0) == 0xe0 ? 3 : (a & 0xf8) == 0xf0 ? 4 : 1;
    if (n == 1 || n > left) { *c = a; return 1; }
    *c = n == 2 ? (a & 31) << 6 | (s[1] & 63) : n == 3 ? (a & 15) << 12 | (s[1] & 63u) << 6 | (s[2] & 63) : (a & 7) << 18 | (s[1] & 63u) << 12 | (s[2] & 63u) << 6 | (s[3] & 63);
    return n;
}
static uint8_t kind_at(const uint8_t *s, uint64_t left, uint32_t *step) {
    uint32_t c; if (*s < 128) { *step = 1; return kind_of[*s]; }
    *step = letter_at(s, left, &c); return *step == 1 || c >= 0x10000 ? c - 0x1f000 < 0xb00 ? PUNCT : LETTER : wide_kind[c];
}
static void words(const char *text, uint64_t n, ds4_tokens *out) {
    const uint8_t *s = (const uint8_t *)text; uint32_t step, m; uint8_t k, next;
    #define KIND(at) ((at) < n ? kind_at(s + (at), n - (at), &m) : 0)
    #define RUN(kinds) while (KIND(q) & (kinds)) q += m
    for (uint64_t p = 0, q; p < n; p = q) {
        k = kind_at(s + p, n - p, &step); next = KIND(p + step); q = p + step;
        if (k & DIGIT) for (int i = 1; i < 3 && KIND(q) & DIGIT; i++) q += m;
        else if (k & HAN) RUN(HAN);
        else if (s[p] < 128 && k & PUNCT && next & ALPHA) RUN(ALPHA);
        else if (k & LETTER || (!(k & (LINE | PUNCT)) && next & LETTER)) RUN(LETTER);
        else if (k & PUNCT || (s[p] == ' ' && next & PUNCT)) { RUN(PUNCT); RUN(LINE); }
        else if (k & SPACE) {
            uint64_t line = k & LINE ? q : 0, last = p; while (KIND(q) & SPACE) { last = q; q += m; if (kind_of[s[last]] & LINE) line = q; }
            if (line) q = line; else if (last > p && q < n && !(KIND(q) & (DIGIT | HAN))) q = last;
        }
        for (uint64_t a = p; a < q; a += PIECE) piece(s + a, (uint32_t)(q - a < PIECE ? q - a : PIECE), out);
    }
}
void ds4_tokens_push(ds4_tokens *t, int w) { if (t->len == t->cap) t->v = realloc(t->v, sizeof(int) * (size_t)(t->cap = t->cap ? 2 * t->cap : 64)); t->v[t->len++] = w; }
void ds4_tokens_free(ds4_tokens *t) { free(t->v); *t = (ds4_tokens){0}; }
void ds4_tokens_copy(ds4_tokens *to, const ds4_tokens *from) { to->len = 0; for (int i = 0; i < from->len; i++) ds4_tokens_push(to, from->v[i]); }
bool ds4_tokens_starts_with(const ds4_tokens *t, const ds4_tokens *with) { return t->len >= with->len && !memcmp(t->v, with->v, sizeof(int) * (size_t)with->len); }
void ds4_tokenize_text(ds4_engine *e, const char *text, ds4_tokens *out) { if (text) words(text, strlen(text), out); }
bool ds4_text_is_mark(const char *p) { if (*p != '<' && *p != '[' && *(const uint8_t *)p != 0xef) return false; for (int i = 0; i < SPECIALS; i++) if (!strncmp(p, special[i].text, special[i].n ? special[i].n : strlen(special[i].text))) return true; return false; }
static char *plain; static size_t plain_room;
void ds4_tokenize_rendered_chat(ds4_engine *e, const char *text, ds4_tokens *out) {
    if (!text) return; if (plain_room <= strlen(text)) plain = realloc(plain, plain_room = 2 * strlen(text) + 1); char *o = plain;
    for (const char *p = text; *p;) {
        if (*p == DS4_AS_TEXT && ds4_text_is_mark(p + 1)) { *o++ = p[1]; p += 2; continue; }
        int i = SPECIALS; if (*p == '<' || *p == '[' || *(const uint8_t *)p == 0xef) for (i = 0; i < SPECIALS && strncmp(p, special[i].text, special[i].n); i++);
        if (i == SPECIALS) { *o++ = *p++; continue; }
        words(plain, (uint64_t)(o - plain), out); o = plain; ds4_tokens_push(out, *special[i].word); p += special[i].n;
    }
    words(plain, (uint64_t)(o - plain), out);
}
char *ds4_token_text(ds4_engine *e, int w, size_t *len) {
    const uint32_t n = w >= 0 && w < WORDS ? word_len[w] : 0; const uint8_t *s = n ? (const uint8_t *)word_at[w] : NULL; char *o = malloc(n + 1); size_t k = 0; uint32_t c;
    if (n >= 3 && memmem(s, n, "｜", 3)) { memcpy(o, s, n); k = n; }
    else for (uint32_t i = 0; i < n;) { i += letter_at(s + i, n - i, &c); if (c < 512 && letter_byte[c] >= 0) o[k++] = (char)letter_byte[c]; }
    o[k] = 0; if (len) *len = k; return o;
}

int ds4_think_mode_level(ds4_think_mode m) { return (unsigned)m < DS4_THINK_LEVEL_BASE || (unsigned)m > DS4_THINK_LEVEL_BASE + 100u ? -1 : (int)m - DS4_THINK_LEVEL_BASE; }

static int effort_1214(ds4_think_mode m) {
    switch (m) {
        case DS4_THINK_LOW: return 50;
        case DS4_THINK_MEDIUM:
        case DS4_THINK_HIGH: return 75;
        case DS4_THINK_MAX: return 100;
        default: return ds4_think_mode_level(m);
    }
}
bool ds4_think_mode_enabled(ds4_think_mode m) { return effort_1214(m) > 0; }
const char *ds4_deepseek41_reasoning_effort_text(ds4_think_mode m) {
    static char t[128]; const int level = effort_1214(m); if (level <= 0) return NULL;
    snprintf(t, sizeof t, "Reasoning Effort: %d (range 1-100, the higher the value, the more thorough the reasoning)\n\n", level); return t;
}
int ds4_token_eos(ds4_engine *e) { return EOS; }
int ds4_token_user(ds4_engine *e) { return USER; }
int ds4_token_assistant(ds4_engine *e) { return ASSISTANT; }
int ds4_token_think_end(ds4_engine *e) { return THOUGHT; }
bool ds4_token_is_stop(ds4_engine *e, int w) { return w == EOS; }
bool ds4_token_is_thinking_control(ds4_engine *e, int w) { return w >= 0 && (w == THINK || w == THOUGHT); }
bool ds4_token_is_stop_for_think_mode(ds4_engine *e, int w, ds4_think_mode m) { return w == EOS || (!ds4_think_mode_enabled(m) && ds4_token_is_thinking_control(e, w)); }
void ds4_chat_begin(ds4_engine *e, ds4_tokens *t) { ds4_tokens_push(t, BOS); }
void ds4_chat_append_think_prefix(ds4_engine *e, ds4_tokens *t, ds4_think_mode m) { const char *s = ds4_deepseek41_reasoning_effort_text(m); if (s) { ds4_tokens_push(t, SYSTEM); words(s, strlen(s), t); } }
void ds4_chat_append_assistant_prefix(ds4_engine *e, ds4_tokens *t, ds4_think_mode m) { ds4_tokens_push(t, ASSISTANT); ds4_tokens_push(t, ds4_think_mode_enabled(m) ? THINK : THOUGHT); }
void ds4_encode_chat_prompt(ds4_engine *e, const char *system, const char *prompt, ds4_think_mode m, ds4_tokens *t) {
    ds4_chat_begin(e, t); ds4_chat_append_think_prefix(e, t, m);
    if (system && *system) { if (!ds4_think_mode_enabled(m)) ds4_tokens_push(t, SYSTEM); words(system, strlen(system), t); }
    ds4_tokens_push(t, USER); if (prompt) words(prompt, strlen(prompt), t); ds4_chat_append_assistant_prefix(e, t, m);
}
static void tool_words(const char *text, ds4_tokens *t) {
    const char *from = text; for (const char *p = text; *p;) if (ds4_tool_text_needs_escape(p, "</tool_result>")) { words(from, (uint64_t)(p - from), t); if (*p == '<') words("&lt;", 4, t); else words("&amp;", 5, t); from = ++p; } else p++;
    words(from, strlen(from), t);
}
void ds4_chat_append_message(ds4_engine *e, ds4_tokens *t, const char *role, const char *text) {
    if (!role) role = "user"; if (!text) text = "";
    if (!strcmp(role, "system") || !strcmp(role, "developer")) {
        bool there = false, later = false; for (int i = 0; i < t->len && !later; i++) { later = t->v[i] == USER || t->v[i] == ASSISTANT; there |= t->v[i] == SYSTEM; }
        if (later || !there) ds4_tokens_push(t, SYSTEM); words(text, strlen(text), t);
    } else if (!strcmp(role, "assistant")) {
        ds4_tokens_push(t, ASSISTANT); if (strncmp(text, "<think>", 7) && strncmp(text, "</think>", 8)) ds4_tokens_push(t, THOUGHT); words(text, strlen(text), t);
    } else if (!strcmp(role, "tool") || !strcmp(role, "function")) {
        ds4_tokens_push(t, USER); words("<tool_result>", 13, t); tool_words(text, t); words("</tool_result>", 14, t);
    } else { ds4_tokens_push(t, USER); words(text, strlen(text), t); }
}

static void die(const char *f, ...) { va_list v; va_start(v, f); fprintf(stderr, "ds4: "); vfprintf(stderr, f, v); fprintf(stderr, "\n"); va_end(v); exit(1); }
static int say_error(char *err, size_t n, const char *f, ...) { va_list v; va_start(v, f); if (err && n) vsnprintf(err, n, f, v); va_end(v); return 1; }
static uint8_t *work_at;
static uint32_t *at_(place p) { if (!p.b) return (uint32_t *)(work_at + p.at); @autoreleasepool { return (uint32_t *)((uint8_t *)p.b.contents + p.at); } }
static place room(uint64_t bytes) { const place p = {nil, work_used}; work_used += (bytes + 255) / 256 * 256; if (work_used > WORK_MOST) die("the work memory is laid out too small: %.2f GB with %.1f MB more", (double)work_used / 1e9, (double)bytes / 1e6); return p; }
static const char *bad(const char *f, ...) { va_list v; va_start(v, f); vsnprintf(fault, sizeof fault, f, v); va_end(v); return fault; }
static uint64_t head_n(int bytes) { uint64_t v = 0; if (head_at + bytes > head_end) { head_at = head_end; return 0; } memcpy(&v, head_at, (size_t)bytes); head_at += bytes; return v; }
static const char *head_text(uint64_t *n) { *n = head_n(8); const char *s = (const char *)head_at; if (*n > (uint64_t)(head_end - head_at)) { head_at = head_end; *n = 0; return NULL; } head_at += *n; return s; }
static void head_skip(uint32_t type) {
    static const uint8_t size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8}; uint64_t n;
    if (type == 8) head_text(&n);
    else if (type == 9) { const uint32_t t = (uint32_t)head_n(4); n = head_n(8); if (t == 8) for (uint64_t k; n--;) head_text(&k); else head_at += n * size[t < 13 ? t : 0]; }
    else head_at += size[type < 13 ? type : 0];
}
static const char *word_text(int kind, uint32_t i, uint64_t *n) { const uint8_t **at = kind ? &merges_at : &words_at; head_at = *at; const char *s = head_text(n); *at = head_at; return s; }
static place *weight_named(const char *s, uint64_t n) {
    n -= n > 7 && !memcmp(s + n - 7, ".weight", 7) ? 7 : n > 5 && !memcmp(s + n - 5, ".bias", 5) ? 5 : 0;
    for (size_t w = 0; w < sizeof weight / sizeof *weight; w++) {
        uint64_t i = 0; int layer = 0; const char *f = weight[w].name;
        for (; *f && i < n; f++) if (*f == '%') { if (s[i] < '0' || s[i] > '9') break; while (i < n && s[i] >= '0' && s[i] <= '9') layer = 10 * layer + s[i++] - '0'; } else if (*f != s[i++]) break;
        if (!*f && i == n) return weight[w].to + layer;
    }
    return NULL;
}
static const uint32_t *router_from[LAYERS];
static const char *header(int which) {
    const uint8_t *base = file[which].at; const uint64_t *run = (const uint64_t *)base; uint64_t n, at = 16384;
    if (memcmp(base, "DS4PAGES", 8) || run[2] > 1022) return bad("%s is not a file of this pack", file[which].name);
    head_at = base + 16384; head_end = head_at + run[4];
    if (head_n(4) != 0x46554747 || head_n(4) != 3) return bad("%s has no model header", file[which].name);
    const uint64_t tensors = head_n(8), facts = head_n(8);
    for (uint64_t k = 0; k < facts; k++) {
        const char *s = head_text(&n); const uint32_t type = (uint32_t)head_n(4); const uint8_t *value = head_at;
        #define IS(t) (s && n == sizeof(t) - 1 && !memcmp(s, t, n))
        if (IS("tokenizer.ggml.tokens")) words_at = value + 12;
        else if (IS("tokenizer.ggml.merges")) merges_at = value + 12;
        else if (IS("deepseek41.engram.token_map")) for (head_at += 12, n = 0; n < WORDS; n++) ngram_word[n] = (uint32_t)head_n(4);
        else if (IS("deepseek41.engram.compressed_vocab_size")) ngram_words = (uint32_t)head_n(4);
        else if (IS("deepseek41.engram.pad_id")) ngram_blank = (uint32_t)head_n(4);
        else if (IS("deepseek41.engram.rows") || IS("deepseek41.engram.primes") || IS("deepseek41.engram.multipliers")) {
            uint64_t *to = s[18] == 'r' ? ngram_rows : s[18] == 'p' ? ngram_prime[0] : ngram_mult[0]; const uint32_t t = (uint32_t)head_n(4); const uint64_t m = head_n(8);
            for (uint64_t i = 0; i < m; i++) to[i] = head_n(t == 4 || t == 5 ? 4 : 8);
        }
        head_at = value; head_skip(type);
    }
    const uint8_t *list = head_at; uint64_t start = 0;
    for (int pass = 0; pass < 2; pass++) {
        head_at = list;
        for (uint64_t k = 0; k < tensors; k++) {
            const char *s = head_text(&n); uint64_t bytes = 1; for (uint32_t d = (uint32_t)head_n(4); d; d--) bytes *= head_n(8);
            const uint32_t type = (uint32_t)head_n(4); const uint64_t off = head_n(8) + start; if (!pass) continue;
            bytes *= type == 0 ? 4 : 2; at = 16384; uint64_t r = 0; for (; r < run[2] && !(off >= run[3 + 2 * r] && off < run[3 + 2 * r] + run[4 + 2 * r]); at += run[4 + 2 * r++]); if (r == run[2]) continue;
            const uint8_t *from = base + at + off - run[3 + 2 * r]; place *to;
            if (IS("token_embd.weight")) embedding = (const __fp16 *)from; else if (IS("blk.1.engram_kv.weight") || IS("blk.14.engram_kv.weight")) ngram_kv[n > 22] = (const uint16_t *)from;
            else if ((to = weight_named(s, n)) >= router && to < router + LAYERS) { *to = room(NAMES * WIDE * 2); router_from[to - router] = (const uint32_t *)from; }
            else if (to) { *to = room(bytes); memcpy(at_(*to), from, bytes); }
        }
        start = ((uint64_t)(head_at - base - 16384) + 16383) / 16384 * 16384;
    }
    if (head_at >= head_end) return bad("the header of %s is cut short", file[which].name);
    return NULL;
}
static const char *matrices(int which, const char *list) {
    char path[1200], line[256], name[128]; unsigned long long from, at; int a, b; snprintf(path, sizeof path, "%s/%s", pack, list);
    FILE *f = fopen(path, "r"); if (!f) return bad("%s is missing", path);
    while (fgets(line, sizeof line, f)) if (sscanf(line, "%llu %llu %d %d %127s", &from, &at, &a, &b, name) == 5) { place *to = weight_named(name, strlen(name)); if (to) *to = (place){file[which].b, at}; }
    fclose(f); return NULL;
}
static const char *files_open(const char *model) {
    char path[1200]; const char *slash = strrchr(model, '/'), *wrong; struct stat st;
    snprintf(pack, sizeof pack, "%.*s", slash ? (int)(slash - model) : 1, slash ? model : ".");
    gpu = MTLCreateSystemDefaultDevice(); line_up = [gpu newCommandQueue]; if (!line_up) return bad("this Mac has no GPU for Metal");
    work_at = mmap(NULL, WORK_MOST, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_NORESERVE, -1, 0); if (work_at == MAP_FAILED) return bad("no memory for the work of the GPU");
    for (int i = 0; i < FILES; i++) {
        snprintf(path, sizeof path, "%s/%s", pack, file[i].name); int fd = open(path, O_RDONLY); if (i == TAUGHT && fd < 0) snprintf(path, sizeof path, "%s/taught/taught1.bin", pack), fd = open(path, O_RDONLY);
        if (i == TAUGHT && !(taught = fd >= 0)) { if (fd >= 0) close(fd); continue; }
        if (fd < 0 || fstat(fd, &st)) return bad("%s is missing: make deepseek-setup fetches it", path);
        file[i].bytes = (uint64_t)st.st_size; file[i].at = mmap(NULL, file[i].bytes, PROT_READ, MAP_SHARED, fd, 0); close(fd);
        if (file[i].at == MAP_FAILED) return bad("%s: %s", path, strerror(errno));
        if (i < DENSE) continue;
        file[i].b = [gpu newBufferWithBytesNoCopy:file[i].at length:(file[i].bytes + 16383) / 16384 * 16384 options:MTLResourceStorageModeShared deallocator:nil];
        if (!file[i].b) return bad("the GPU does not take %s", path);
    }
    if ((wrong = header(CORE)) || (wrong = header(SPARK)) || (wrong = matrices(DENSE, "dense/dense6_q4s8e.idx")) || (wrong = matrices(DRAFT, "dense/draft9_q4s8e.idx"))) return wrong;
    head_end = file[CORE].at + file[CORE].bytes; if ((wrong = words_open(word_text))) return wrong;
    for (int l = 0; l <= LAYERS; l++) {
        if (l < LAYERS) snprintf(path, sizeof path, "%s/FIRwide/%02d.fir", pack, l); else snprintf(path, sizeof path, "%s/engram_iq4nl.bin", pack);
        const int fd = open(path, O_RDONLY); if (fd < 0) return bad("%s is missing: make deepseek-setup fetches it", path);
        fcntl(fd, l < LAYERS ? F_NOCACHE : F_RDAHEAD, l < LAYERS); if (l < LAYERS) expert_file[l] = fd; else ngram_file = fd;
    }
    return NULL;
}

static bool beside;
static void K(int k) { [now setComputePipelineState:kernel[k]]; }
static void B(int slot, place p, uint64_t more) { [now setBuffer:p.b ?: work offset:p.at + more atIndex:(NSUInteger)slot]; }
static void C(int slot, const void *v, size_t n) { [now setBytes:v length:n atIndex:(NSUInteger)slot]; }
static void T(uint32_t bytes) { [now setThreadgroupMemoryLength:bytes atIndex:0]; }
static void order(void) {
    if (!beside) [now memoryBarrierWithScope:MTLBarrierScopeBuffers]; beside = false;
}
static void G(uint64_t x, uint64_t y, uint64_t z, uint64_t tx, uint64_t ty, uint64_t tz) { order();
    [now dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)]; }
static void E(uint64_t x, uint64_t y, uint64_t z, uint64_t tx) { order(); [now dispatchThreads:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)]; }
static void I(place p, uint64_t more, uint64_t tx, uint64_t ty) { order(); [now dispatchThreadgroupsWithIndirectBuffer:p.b ?: work indirectBufferOffset:p.at + more threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)]; }
static const float NOTHING = 9.999999682655225e-21f, HARDLY = 9.999999974752427e-07f;
static uint32_t bits_of(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static uint32_t say[64];

static int block_is;
static void finish_run(void);
static void lean(place x, uint32_t in, place v, place u, uint64_t at, place y, uint32_t out, int rows, uint32_t groups, uint32_t share, float scale) {
    const struct { uint32_t in, out, rows, groups, share; float scale; } a = {in, out, (uint32_t)rows, groups, share, scale}; K(LEAN); C(0, &a, 24); B(1, x, 0); B(2, v, at * in * groups * 4); B(3, u, at * out * groups * 4); B(4, y, 0); T(128); G((uint64_t)rows, 1, 1, 1024, 1, 1);
}
static void lean_look(int l, int which, place x, int rows) {
    if (!taught || l < 6) return; const uint32_t *d = lean_is[which], a[6] = {d[0], d[1], (uint32_t)rows, d[2], d[2] > 1 ? 2 : 1, bits_of(1)}; beside = true; K(LEAN_FAR); C(0, a, 24); B(1, x, 0); B(2, directions[l], d[3] * 4); B(3, lean_far, (uint64_t)which * TILE * 64); T(128); G(d[2], (uint64_t)rows, 1, 256, 1, 1);
}
static void lean_onto(int l, int which, place y, int rows) {
    if (!taught || l < 6) return; const uint32_t *d = lean_is[which], a[6] = {d[0], d[1], (uint32_t)rows, d[2], 1, bits_of(1)}; K(LEAN_ADD); C(0, a, 24); B(1, lean_far, (uint64_t)which * TILE * 64); B(2, directions[l], (d[3] + d[0] * d[2]) * 4); B(3, y, 0); E(d[1], (uint64_t)rows, 1, 256);
}
static place own_ways; static float own_attn, own_ffn; static bool own_there;
static void own_way(int l, int rows, float scale) { if (scale != 0) lean(block, WIDE, own_ways, own_ways, (uint64_t)l, block, WIDE, rows, 1, 1, -scale); }
static void leans(int l, int which, place x, place y, int rows) { lean_look(l, which, x, rows); beside = false; lean_onto(l, which, y, rows); }
static uint32_t *matrix_args(uint32_t *a, uint32_t in, uint32_t out, uint32_t row_bytes, uint32_t unit, uint32_t rows, uint32_t r1) {
    const uint32_t all = row_bytes * out, x = in * 4;
    const uint32_t v[28] = {in, out, 1, 0, unit, 0, row_bytes, 0, all, 0, all, 0, in, rows, 1, 0, 4, 0, x, 0, x * rows, 0, x * rows, 0, out, rows, r1, 65537};
    memcpy(a, v, sizeof v); return a;
}
static void norm(place x, uint32_t n, place weight, place out, place halves, bool with_halves, int rows, uint32_t threads) {
    const uint32_t w = 4 * n, a = w * (uint32_t)rows, v[36] = {n, n / 4, w, 0, a, 0, a, 0, bits_of(NOTHING), (uint32_t)rows, 1, 1, 1, 1, 1, 1, 1, 1, w, 0, w, 0, w, 0, a, 0, w, 0, w, 0, a, 0, w, 0, w, 0};
    K(with_halves ? NORM_HALF : NORM); C(0, v, sizeof v); B(1, x, 0); B(2, weight, 0); B(3, x, 0); B(4, out, 0); if (with_halves) B(5, halves, 0); T(128); G((uint64_t)rows, 1, 1, threads, 1, 1);
}
static void matrix(int k, uint32_t in, uint32_t out, place w, place x, place y, int rows, uint32_t r1, uint32_t tg, uint64_t groups, uint32_t tx, uint32_t ty) {
    matrix_args(say, in, out, in / 32 * 17, 1, 1, r1); K(k); C(0, say, 112); B(1, w, 0); B(2, x, 0); B(3, y, 0); if (tg) T(tg); G(groups, 1, 1, tx, ty, 1);
}
static void turn(place x, uint64_t more, uint32_t stride, uint32_t width, uint32_t heads_n, int pos, int rows, bool back, const float *speed) {
    if (rows > 128) { turn(x, more, stride, width, heads_n, pos, 128, back, speed); beside = true; turn(x, more + 128ull * stride, stride, width, heads_n, pos + 128, rows - 128, back, speed); return; }
    uint32_t a[40] = {width, heads_n, (uint32_t)rows, back}; memcpy(a + 8, speed, 128); struct { uint64_t at; uint32_t pos, nothing; } r[128];
    for (int i = 0; i < rows; i++) r[i] = (typeof(r[0])){(x.b ?: work).gpuAddress + x.at + more + (uint64_t)i * stride, (uint32_t)(pos + i), 0};
    K(TURN);
    C(0, a, sizeof a); C(1, r, 16 * (size_t)rows); [now useResource:x.b ?: work usage:MTLResourceUsageRead | MTLResourceUsageWrite];
     G(heads_n, (uint64_t)rows, 1, 32, 1, 1);
}
static void round_to(place x, uint64_t more, uint32_t n, uint32_t rows, uint32_t what) { const uint32_t a[3] = {n, rows, what}; K(ROUND); C(0, a, 12); B(1, x, more); G(n / (what == 3 ? 16 : 32), rows, 1, 32, 1, 1); }
static void copy(place from, uint64_t a, place to, uint64_t b, uint32_t floats) { const uint32_t n = floats * 2; K(COPY); C(0, &n, 4); B(1, from, a); B(2, to, b); G((n + 1023) / 1024, 1, 1, 256, 1, 1); }
static void halves(place x, place y, uint32_t n, uint32_t rows) { const uint32_t a[3] = {n, n, rows}; K(HALVES); B(0, x, 0); B(1, y, 0); C(2, a, 12); G((n * rows + 255) / 256, 1, 1, 256, 1, 1); }
static double clock_ms(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6; }

static float habit[LAYERS * NAMES], lately[LAYERS * NAMES], fading[256]; static uint32_t lately_at[LAYERS * NAMES], rows_written;
static uint16_t first_ones[LAYERS * NAMES]; static int first_n, first_at;
static float dear[LAYERS * NAMES];
static float price = .3f, waits, waited_rows;
static float decides = 1;
 static bool wait_for_all = true; static int way_of_writing;
 static double lack_by[LAYERS][3]; static float row_lacks[ROWS]; static uint64_t left_out, waited_for, lack_rows, lack_whole; static double lacking, lack_share; static float pace = 3;

enum { LOOKS = 2 }; static const int lead[LOOKS] = {4, 2};
static float sight_floor = .7f, sight_base[LOOKS][LAYERS][NAMES]; static int look_set, sight_queue = 10; static const uint16_t *sight_first; static bool foretold[LAYERS * NAMES]; static uint64_t sight_reads, sight_hits;
static int stand_in = 40; static uint64_t stood_in;
static float lately_of(int32_t e) { const uint32_t n = rows_written - lately_at[e]; return n < 256 ? lately[e] * fading[n] : 0; }
static void asked_by(int l, int n, const int32_t *id, const float *w, float part) {
    for (int r = 0; r < n; r++, id += 6, w += 6) { float all = 0; for (int i = 0; i < 6; i++) if (id[i] >= 0 && w[i] > 0) all += w[i]; for (int i = 0; i < 6; i++) if (id[i] >= 0 && w[i] > 0) { const int32_t e = l * NAMES + id[i]; lately[e] = lately_of(e) + part * w[i] / all; lately_at[e] = rows_written; } }
}
static uint32_t worth_of(int32_t e) { return (uint32_t)(fminf(habit[e] + .1f * lately_of(e), 1) * 4e9f); }
static float row_worth[ROWS] = {1, 1, 1, 1, 1, 1}, row_reach[ROWS] = {1, 1, 1, 1, 1, 1}, row_sure[ROWS];
static bool starts_digit[WORDS], starts_letter[WORDS], ends_open[WORDS], starts_bare[WORDS], has_letter[WORDS]; static uint8_t row_inside[ROWS]; static int inside_from = 28, inside_to = LAYERS; static float inside_share = .08f; static const float again_share = .14f;
static bool here(int32_t e) { return place_of[e] >= 0; }
static float light_part = .04f;
static void without_light(int32_t *id, float *w) {
    float part[6], all = 0, kept = 0; int live = 0; for (int i = 0; i < 6; i++) { const bool on = id[i] >= 0 && w[i] > 0; live += on; all += part[i] = on ? w[i] * w[i] * w[i] * sqrtf(w[i]) : 0; } if (live < 2) return;
    for (int i = 0; i < 6; i++) if (part[i] > 0) { if (part[i] < light_part * all) id[i] = -1, w[i] = 0; else kept += part[i] / all; } if (kept < 1) for (int i = 0; i < 6; i++) w[i] *= fminf(1.3f, 1 / kept);
}
static float price_most = .35f;
static float to_come(int32_t e) {
    int j = 0; while (j < FLYING && flying[j].expert != e) j++; if (j == FLYING || flying[j].kind != URGENT) return 1; float n = 0;
    for (int i = 0; i < FLYING && n < 1; i++) if (flying[i].expert >= 0 && flying[i].kind == URGENT && (i == j || flying[i].asked || flying[i].due < flying[j].due || (flying[i].due == flying[j].due && flying[i].turn < flying[j].turn))) n += 1 - ((float)flying[i].got + .5f * (float)flying[i].asked) / EXPERT;
    return fminf(1, n);
}
static void leave_out(int l, int first, int k) {
    int32_t *id = (int32_t *)at_(picked) + 6 * first; float *w = (float *)at_(picked_weight) + 6 * first;
    if (!l && !first) { static float of[3] = {.3f, .3f, .3f}; static int was; if (waited_rows > 0) of[was] = fminf(fminf(price_most, fmaxf(.25f, .25f + .25f * ((float)places - 1400) / 1400)), fmaxf(.02f, of[was] * expf(.06f * (waits / ((was == 2 ? 4 * pace : was ? 1.33f * pace : pace) * .25f * waited_rows) - 1)))); was = way_of_writing; price = of[was]; waits = 0; waited_rows = 0; } if (!l) for (int r = 0; r < k; r++) waited_rows += row_reach[r], row_lacks[r] = 0;
    static float claim[NAMES]; static bool stay_[NAMES]; int32_t raw[6 * ROWS]; float weight_[6 * ROWS]; const int B_ = l * NAMES; memcpy(raw, id, 24 * (size_t)k); memcpy(weight_, w, 24 * (size_t)k);
    for (int i = 0; i < 6 * k; i++) if (raw[i] >= 0) claim[raw[i]] = 0, stay_[raw[i]] = here(B_ + raw[i]) && !(place_of[B_ + raw[i]] & ON_ITS_WAY); bool light[6 * ROWS];
    for (int r = 0; r < k; r++) without_light(id + 6 * r, w + 6 * r); for (int i = 0; i < 6 * k; i++) light[i] = raw[i] >= 0 && weight_[i] > 0 && id[i] < 0;
    for (int r = 0; r < k; r++) { float all = 0; for (int i = 6 * r; i < 6 * r + 6; i++) if (id[i] >= 0) all += w[i]; if (all > 0) for (int i = 6 * r; i < 6 * r + 6; i++) if (id[i] >= 0 && !stay_[id[i]]) claim[id[i]] += row_worth[r] * row_reach[r] * w[i] / all * w[i] / all * dear[B_ + id[i]]; }
    for (int i = 0; i < 6 * k; i++) if (id[i] >= 0 && !stay_[id[i]]) { const float part = here(B_ + id[i]) ? to_come(B_ + id[i]) : 1; if (claim[id[i]] >= price * price * part * decides) stay_[id[i]] = true, waits += part, waited_for++; }
    for (int r = 0; r < k; r++) if (row_inside[r] == 2 || (row_inside[r] && l >= inside_from && l < inside_to)) { const float share = row_inside[r] == 2 ? again_share : inside_share; float all = 0; for (int i = 6 * r; i < 6 * r + 6; i++) if (id[i] >= 0) all += w[i]; for (int i = 6 * r; i < 6 * r + 6; i++) if (id[i] >= 0 && !stay_[id[i]] && w[i] >= share * all) stay_[id[i]] = true, waits++, waited_for++; }
    for (int r = 0; r < k; r++) {
        float all = 0, kept = 0; int top = -1; for (int i = 6 * r; i < 6 * r + 6; i++) if (id[i] >= 0) { all += w[i]; if (stay_[id[i]]) kept += w[i]; if (top < 0 || w[i] > w[top]) top = i; }
        if (top < 0) continue; if (!(kept > 0)) { stay_[id[top]] = true; waits++; waited_for++; kept = w[top]; }
        const float lack_ = all - kept; int in_[6] = {-1, -1, -1, -1, -1, -1}; float as_[6] = {0};
        if (stand_in && lack_ > 0) {
            const float *p = (const float *)at_(odds) + (first + r) * NAMES, *b = (const float *)at_(router_bias[l]); int a_ = -1; for (int i = 6 * r; i < 6 * r + 6 && a_ < 0; i++) if (raw[i] >= 0 && weight_[i] > 0 && p[raw[i]] > 0) a_ = i;
            for (int i = 6 * r; a_ >= 0 && i < 6 * r + 6; i++) if (id[i] >= 0 && !stay_[id[i]]) {
                int e = -1, before_ = 0; for (int x = 0; x < NAMES; x++) if (place_of[B_ + x] >= 0 && !(place_of[B_ + x] & ON_ITS_WAY) && (e < 0 || p[x] + b[x] > p[e] + b[e])) { bool its = false; for (int j = 0; j < 6; j++) its |= raw[6 * r + j] == x || in_[j] == x; if (!its) e = x; }
                if (e < 0) break; for (int x = 0; x < NAMES; x++) before_ += p[x] + b[x] > p[e] + b[e]; if (before_ >= stand_in || !(p[e] > 0)) break;
                in_[i - 6 * r] = e; as_[i - 6 * r] = weight_[a_] / p[raw[a_]] * p[e]; kept += as_[i - 6 * r]; stood_in++;
            }
        }
        const float gain = sqrtf(all / kept); lack_rows++; lack_whole += lack_ == 0; lack_share += lack_ / all; lack_by[l][0]++; lack_by[l][1] += lack_ / all;
        for (int i = 6 * r; i < 6 * r + 6; i++) if (id[i] >= 0) {
            if (stay_[id[i]]) { w[i] *= gain; continue; }
            const float s = w[i] / all, v = s * s * dear[B_ + id[i]]; left_out++; lacking += v * row_reach[r]; row_lacks[r] += v;
            id[i] = in_[i - 6 * r]; w[i] = id[i] < 0 ? 0 : as_[i - 6 * r] * gain;
        }
    }
    for (int i = 0; i < 6 * k; i++) if (light[i]) {
        if (stay_[raw[i]]) { id[i] = raw[i]; w[i] = weight_[i]; continue; }
        float all = 0; for (int j = i / 6 * 6; j < i / 6 * 6 + 6; j++) if (raw[j] >= 0) all += weight_[j]; lack_by[l][2] += weight_[i] / all;
    }
}

static uint32_t mixed(uint32_t w, uint32_t i) { uint32_t x = w ^ i * 0x9E3779B9u; x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; return x ^ x >> 16; }
static void encoder(void) {
    @autoreleasepool { [now endEncoding]; now = [run computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; } }
static void begin(void) {
    @autoreleasepool { run = [line_up commandBufferWithUnretainedReferences]; now = [run computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; } }
static id<MTLCommandBuffer> ran[64]; static int ran_n; static double gpu_ms;
static id<MTLCommandBuffer> tile_names[2], tile_done[2];
static void orders_gone(void) {
    for (int i = 0; i < 2; i++) { while (tile_names[i] && tile_names[i].status < MTLCommandBufferStatusCompleted) usleep(50); tile_names[i] = tile_done[i] = nil; }
    for (int i = 0; i < 64; i++) ran[i] = nil; ran_n = 0;
}
static void post(void) { @autoreleasepool { [now endEncoding]; [run commit]; } ran[ran_n++ & 63] = run; begin(); }

static place not_first;
static const uint32_t never[LAYERS] = {[15] = 356, [16] = 4, [18] = 148, [20] = 181, [21] = 321, [22] = 122, [23] = 269, [24] = 340, [25] = 245, [26] = 171, [27] = 224, [28] = 8, [29] = 19 | 244 << 9, [30] = 51, [31] = 371, [33] = 333, [34] = 345, [35] = 283 | 317 << 9 | 365u << 18, [37] = 291};
static void ask_experts(int l, int k, uint32_t ticket) {
    const uint32_t f[4] = {0, never[l], ticket, (uint32_t)k}; const float scale = 1.5f;
    K(ROUTER); C(0, &scale, 4); C(1, f, 16); B(2, scores, 0); B(3, router_bias[l], 0); B(4, odds, 0); B(5, picked, 0); B(6, picked_weight, 0); B(7, words_of_rows, 0); B(8, box, 0); G((uint64_t)k, 1, 1, 384, 1, 1);
}
static void experts(int l, int k, int up, uint32_t ticket) {
    const uint32_t K_ = (uint32_t)k, n = 6 * K_, cap = 1u << 30, wait[2][2] = {{2 * ticket + 1, cap}, {2 * ticket + 2, cap}}, b[4] = {n, 9216, 262, 55296};
    const uint32_t g[34] = {6, K_, 24, 0, WIDE, INNER, NAMES, 0, 76, 0, 1520, 0, GATE_UP, 0, WIDE, 1, K_, 1, 4, 0, 20480, 0, 20480, 0, INNER, 6, 9216, 0, 4, 0, 1}, h[12] = {INNER, n, 9216, 0, 9216, 0, 9216, 0, 4, 0, 0, bits_of(10)};
    const uint64_t T_ = (uint64_t)l * NAMES * 8, second = 110592; const place middle2 = {middle.b, middle.at + second};
    beside = true; K(WAIT); B(0, flag, 0); B(1, flag_marks, 0); C(2, wait[0], 8); E(32, 1, 1, 32);
    for (int half_ = 0; half_ < 2; half_++) {
        const uint64_t plan = (uint64_t)(ticket & (BOOK - 1)) * 2 * PLAN * 4 + (half_ ? PLAN * 4 : 0);
        if (half_) { beside = true; K(JOIN); B(0, flag, 0); B(1, flag_marks, 0); C(2, wait[1], 8); E(32, 1, 1, 32); }
        K(up); C(0, g, 136); C(1, h, 48); B(2, gate_table, T_); B(3, up_table, T_); B(4, normed, 0); B(5, heads, 0); B(6, heads, 14155776); B(7, middle, 0); B(8, picked, 0); B(9, picked_weight, 0); B(10, plans, plan); B(12, planes_a, 0); B(13, planes_b, 0); B(15, middle, 0); B(16, middle2, 0); T(k == 2 ? 2560 : 5120); I(plans, plan + 48, 32, 5);
        if (!half_ && taught) { beside = true; lean_onto(l, L_DOWN, next_x, k); beside = false; }
        K(BUILD); B(0, heads, 0); B(1, middle, 0); B(2, middle2, 0); C(3, b, 16); B(4, plans, plan); B(17, down_table, T_); B(18, tails_b, 0); T(32768); I(plans, plan + 16, 512, 1);
    }
    K(SUM_ALL); B(0,picked,0); B(1,down_table,T_); B(2,tails_b,0);
    B(3,next_x,0); B(4,block,0); B(5,sizes[l],0);
    G(WIDE/128,(uint64_t)k,1,32,6,1);
    own_way(l,k,own_ffn);
    block_is=(l==0 || l==13 || l==LAYERS-1)?0:3;
}

static bool waits_for[NAMES], in_tiles;
static void say_flag(uint32_t v) { flag_said = v; __atomic_store_n(at_(flag), v, __ATOMIC_RELEASE); __asm__ volatile("sev"); }
static void let_go(void) { __atomic_store_n(at_(flag), flag_said + (1u << 30), __ATOMIC_RELEASE); }
static void leaves(int s) { let_go(); signal(s, SIG_DFL); raise(s); }
static uint64_t late_reads, soon_reads;
static double stood_by[5][4]; static uint64_t stood_by_n[5][4]; static int stood_what, stood_beside, stood_fresh; static float stood_part;
static double stood_ms, stood_from; static uint64_t stood_n;
static int hand;
static bool place_free(void) { while (hand < places && holds[hand] >= 0) hand++; return hand < places; }
static void lies_at(int32_t e, int32_t p) { const uint64_t at = slab_gpu[p / SLAB] + (uint64_t)(p % SLAB) * EXPERT; ((uint64_t *)at_(gate_table))[e] = at; ((uint64_t *)at_(up_table))[e] = at + GATE_UP; ((uint64_t *)at_(down_table))[e] = at + 2 * GATE_UP; }
static int32_t room_for(int32_t e); static uint32_t busy_since;
enum { LATE_MOST = 8 };
static void bring(void); static bool hear_drive(void);
static void line_back(int i) {
    const int32_t e = flying[i].expert, p = flying[i].place; lines_of[flying[i].kind]--; flying[i].expert = -1; place_of[e] = -1; holds[p] = -1; if (hand > p) hand = p;
}
static int free_line(void) {
    for (;;) {
        for (int i = 0; i < FLYING; i++) if (flying[i].expert < 0) return i;
        for (int i = 0; i < FLYING; i++) if (flying[i].kind == LATE && !flying[i].asked) { line_back(i); return i; }
        hear_drive(); bring();
    }
}
static void open_line(int32_t e, int kind) {
    const int i = free_line();
    const int32_t p = room_for(e); persist_slot(p, -1); holds[p] = e; used_at[p] = clock_of_layers - (kind != URGENT); place_of[e] = p | ON_ITS_WAY;
    flying[i].expert = e; flying[i].place = p; flying[i].kind = kind; flying[i].got = flying[i].asked = 0; flying[i].due = LAYERS; flying[i].turn = ++lines_opened; lines_of[kind]++; reads++; late_reads += kind == LATE; soon_reads += kind == SOON;
}
static uint32_t late_piece = PIECE_LATE; static int late_lines = 3;
static bool line_goes(int i, uint32_t most) {
    const int32_t x = flying[i].expert, p = flying[i].place; const uint32_t got = flying[i].got, n = EXPERT - got < most ? EXPERT - got : most;
    flying[i].io = (struct aiocb){.aio_fildes = expert_file[x / NAMES], .aio_offset = (off_t)(x % NAMES) * EXPERT + got, .aio_buf = slab_at[p / SLAB] + (uint64_t)(p % SLAB) * EXPERT + got, .aio_nbytes = n, .aio_sigevent.sigev_notify = SIGEV_NONE};
    if (aio_read(&flying[i].io)) { if (errno == EAGAIN) return false; die("the drive takes no read: %s", strerror(errno)); }
    flying[i].asked = n; read_bytes += n; return true;
}
static void bring(void) {
    while (lines_of[LATE] < late_lines && first_at < first_n && lines_of[URGENT] + lines_of[SOON] < FLYING / 2) { const int32_t x = first_ones[first_at++]; if (!place_free()) first_at = first_n; else if (place_of[x] < 0) open_line(x, LATE); }
    if (lines_of[URGENT] && !in_tiles) {
        int busy = 0; for (int i = 0; i < FLYING; i++) busy += flying[i].expert >= 0 && flying[i].kind == URGENT && flying[i].asked;
        while (busy++ < 2) {
            int b = -1; for (int i = 0; i < FLYING; i++) if (flying[i].expert >= 0 && flying[i].kind == URGENT && !flying[i].asked && (b < 0 || flying[i].due < flying[b].due || (flying[i].due == flying[b].due && flying[i].turn < flying[b].turn))) b = i;
            if (b < 0 || !line_goes(b, flying[b].due > open_layer ? PIECE_DUE : EXPERT)) return;
        }
        return;
    }
    const int kind = lines_of[URGENT] ? URGENT : lines_of[SOON] ? SOON : LATE; if (!lines_of[kind]) return;
    for (int i = 0; i < FLYING; i++) if (flying[i].expert >= 0 && flying[i].kind == kind && !flying[i].asked && !line_goes(i, kind == URGENT ? EXPERT : late_piece)) return;
}
static int32_t room_for(int32_t e) {
    int32_t best = -1; uint64_t least = UINT64_MAX;
    if (place_free()) return hand++;
    for (int32_t p = 0; p < places; p++) if (used_at[p] < busy_since && place_of[holds[p]] == p) { const uint64_t v = (uint64_t)worth_of(holds[p]) << 32 | used_at[p]; if (v < least) { least = v; best = p; } }
    if (best < 0) die("no expert can give up its place");
    const int32_t out = holds[best]; place_of[out] = -1; ((uint64_t *)at_(gate_table))[out] = ((uint64_t *)at_(up_table))[out] = ((uint64_t *)at_(down_table))[out] = 0;
    return best;
}
static void plan_of(uint32_t *r, const uint16_t (*g)[6], int n) {
    r[4] = 18; r[5] = n ? (uint32_t)n : 1; r[6] = 1; r[9] = (uint32_t)n; r[12] = n ? 72 : 1; r[13] = 1; r[14] = n ? (uint32_t)n : 1;
    if (!n) { r[16] = UINT32_MAX; r[17] = 0; }
    const float *w=(const float *)at_(picked_weight);
    for(int i=0;i<n;i++){
        uint32_t high=0;
        for(int j=0;j<g[i][1];j++) high|=(uint32_t)(w[g[i][2+j]]>=.3f)<<j;
        for(int j=0;j<6;j++)r[16+10*i+j]=g[i][j];
        r[16+10*i+6]=high;
    }
}
static uint8_t far_names[2][NAMES];
static int together = 4;
static int filling;
static void drop_line(int j) {
    used_at[flying[j].place] = 0; if (flying[j].asked || (flying[j].got && lines_of[LATE] < LATE_MOST)) { lines_of[URGENT]--; lines_of[LATE]++; flying[j].kind = LATE; return; }
    line_back(j);
}
static void release_unused(int l) {
    for (int j = 0; j < FLYING; j++) if (flying[j].expert >= 0 && flying[j].kind == URGENT && foretold[flying[j].expert] && flying[j].expert / NAMES <= l) {  drop_line(j); }
}
static void serve(void) {
    const int l = open_layer, k = open_rows - filling; int32_t *id = (int32_t *)at_(picked); static uint16_t g[2][36][6]; int n[2] = {0, 0}, last[2][NAMES]; uint32_t *r = at_(plans) + (uint64_t)(box_ticket & (BOOK - 1)) * 2 * PLAN;
    busy_since = ++clock_of_layers; open_missing = 0; memset(last, -1, sizeof last); if (!l) rows_written += (uint32_t)k; if (filling) memset(id + 6 * k, -1, 24);
    asked_by(l, k, id, (const float *)at_(picked_weight), 1);
    if (!wait_for_all) leave_out(l, 0, k);
    for (int i = 0; i < 6 * k; i++) if (id[i] >= 0 && id[i] < NAMES && here(l * NAMES + id[i])) used_at[place_of[l * NAMES + id[i]] & ~ON_ITS_WAY] = clock_of_layers;
    for (int i = 0; i < 6 * k; i++) if (id[i] >= 0 && id[i] < NAMES) {
        const int32_t e = l * NAMES + id[i]; asked++; if (foretold[e]) foretold[e] = false, sight_hits++; if (place_of[e] < 0) open_line(e, URGENT);
        if (place_of[e] & ON_ITS_WAY) for (int j = 0; j < FLYING; j++) if (flying[j].expert == e) { lines_of[flying[j].kind]--; lines_of[URGENT]++; flying[j].kind = URGENT; if (l < flying[j].due) flying[j].due = l; break; }
        const int late = place_of[e] >> 30 & 1; asked_here += !late; const int key = id[i]; int j=last[late][key];
        if (j < 0 || g[late][j][1] == together) { j = last[late][key] = n[late]++; g[late][j][0] = (uint16_t)id[i]; g[late][j][1] = 0; }
        g[late][j][2 + g[late][j][1]++] = (uint16_t)i;
    }
    open_missing = 0; for (int q = l * NAMES; q < (l + 1) * NAMES; q++) waits_for[q % NAMES] = false; for (int i = 0; i < n[1]; i++) if (!waits_for[g[1][i][0]]) { waits_for[g[1][i][0]] = true; open_missing++; }
    release_unused(l);
    plan_of(r, g[0], n[0]); plan_of(r + PLAN, g[1], n[1]); bring();
    if (open_missing) stood_from = clock_ms(), stood_n++, stood_what = open_missing < 4 ? open_missing : 4, stood_beside = lines_of[LATE] + lines_of[SOON] < 3 ? lines_of[LATE] + lines_of[SOON] : 3; say_flag(2 * box_ticket + (open_missing ? 1 : 2));
}
static void foresee(int l, int name) {
    const int32_t e = l * NAMES + name; if (place_of[e] >= 0 || lines_of[URGENT] >= sight_queue || lines_of[URGENT] + lines_of[SOON] + lines_of[LATE] >= FLYING / 2) return;
    open_line(e, URGENT); for (int j = 0; j < FLYING; j++) if (flying[j].expert == e) flying[j].due = l; used_at[place_of[e] & ~ON_ITS_WAY] = clock_of_layers + (uint32_t)(l < 6 ? l + 2 : 6); foretold[e] = true; sight_reads++;
}
static void take_back(void);
static void first_ahead(int word) {
    if (!look_set || !sight_first || wait_for_all) return; const uint16_t *v = sight_first + 36 * (size_t)word;
    // After idle, prediction can reserve a slot before rows_pass reaches
    // memory_look. Invalidate purged occupants before the first such read.
    take_back();
    for (int i = 0; i < 6; i++) for (int l = 0; l < 6; l++) { const int e = v[6 * l + i] & 511; const float p = (float)(v[6 * l + i] >> 9) / 127; if (e < NAMES && p >= .3f && p * p * dear[l * NAMES + e] >= sight_floor * price * price) foresee(l, e); }
    bring();
}
static void look_ahead(int l, int k) {
    memset(foretold + l * NAMES, 0, NAMES); if (!look_set || wait_for_all) return; static float claim[NAMES], root[NAMES], rank[NAMES];
    int next=-1;float worth=0;
    for (int g = LOOKS - 1; g >= 0; g--) {
        const int to = l + lead[g]; if (!(look_set >> g & 1) || to >= LAYERS) continue; const float *bias = (const float *)at_(router_bias[to]), *base = sight_base[g][l]; float most; vDSP_maxv(bias, 1, &most, NAMES); memset(claim, 0, sizeof claim);
        if(!g) memset(far_names[l&1],0,NAMES);
        for (int r = 0; r < k; r++) {
            const float *y_ = (const float *)at_(ahead[l & 1]) + (size_t)(g * ROWS + r) * NAMES; int six[6], n = 0; float all = 0;
            for (int e = 0; e < NAMES; e++) {
                const float z = y_[e] + base[e]; if (z <= 0 && n == 6 && rank[six[5]] >= .8326f + most) continue; const float s = sqrtf(z > 20 ? z : log1pf(expf(z))), y = s + bias[e]; root[e] = s; rank[e] = y;
                int j = n < 6 ? n++ : 6; if (j == 6) { if (rank[six[5]] >= y) continue; j = 5; } while (j && rank[six[j - 1]] < y) six[j] = six[j - 1], j--; six[j] = e;
            }
            for (int i = 0; i < 6; i++) all += root[six[i]]; if (all > 0) for (int i = 0; i < 6; i++) { const float s = root[six[i]] / all; claim[six[i]] += row_worth[r] * row_reach[r] * s * s * dear[to * NAMES + six[i]]; }

            if ((look_set & 3) == 3) {
                int32_t name[6]; float score[6], sum=0; int top=-1; bool available=false;
                for (int i=0;i<6;i++) name[i]=six[i],score[i]=root[six[i]];
                without_light(name,score);
                for (int i=0;i<6;i++) if(name[i]>=0) {
                    if (!g) far_names[l&1][name[i]] |= 1u<<r;
                    available |= here(to*NAMES+name[i]);
                    if (top<0 || score[i]>score[top]) top=i;
                    sum+=score[i];
                }
                if(g && l>=2 && sum>0) {
                    const bool inside=row_inside[r]==2||(row_inside[r] && to>=inside_from && to<inside_to);
                    const float part=row_inside[r]==2?again_share:inside_share;
                    for(int i=0;i<6;i++) if(name[i]>=0 && (far_names[l&1][name[i]] & (1u<<r))
                            && ((inside && score[i]>=part*sum) || (!available && i==top)) && !here(to*NAMES+name[i])) {
                        float value=score[i]/sum*row_reach[r];
                        if(value>worth) worth=value,next=name[i];
                    }
                }
            }
        }
        for (;;) { int e = 0; for (int i = 1; i < NAMES; i++) if (claim[i] > claim[e]) e = i; if (claim[e] < sight_floor * price * price || lines_of[URGENT] >= sight_queue) break; foresee(to, e); claim[e] = 0; }
    }
    if (next>=0 && lines_of[URGENT]<2 && !here((l+2)*NAMES+next)) {
        foresee(l+2,next);
    }
    bring();
}
static double heard_at, usual[LAYERS + 1][ROWS + 1]; static int run_of; static bool awake, slept, unsure; static uint64_t overslept, naps;
int ds4_idle_fd = -1; void (*ds4_idle_soon)(void); int (*ds4_spare)(void); bool ds4_keys;
static bool cache_trace, lent;
static const struct aiocb *in_progress[FLYING];
static const struct timespec service_again = {0, 4000000};
static void rest(void) {
    if (ds4_idle_soon) ds4_idle_soon();
    if (open_missing && !awake) {
        int count=0;
        for(int i=0; i<FLYING; i++) if(flying[i].asked && flying[i].kind==URGENT) in_progress[count++]=&flying[i].io;
        if(count) {
            aio_suspend(in_progress,count,&service_again);
            slept=true;
            return;
        }
    }
    double left = (heard_at + usual[open_layer][run_of] - .12) - clock_ms(); const bool drive = lines_of[URGENT] + lines_of[SOON] + lines_of[LATE] > (open_missing ? open_missing : 0);
    if (awake || open_missing || left < .06 || unsure) { __asm__ volatile("wfe"); slept = false; return; }
    if (drive && left > .3) left = .3; mach_wait_until(mach_absolute_time() + (uint64_t)((left < 4 ? left : 4) * 24000)); slept = true; naps++;
}
static void learn(double t) {
    double *u = &usual[open_layer][run_of]; const double d = t - heard_at; if (unsure) ; else if (slept) overslept++, *u *= .93; else *u += (*u ? .25 : 1) * (d - *u); heard_at = t; slept = unsure = false;
}
static bool hear_drive(void) {
    bool news = false;
    if (lines_of[URGENT] + lines_of[SOON] + lines_of[LATE]) for (int i = 0; i < FLYING; i++) if (flying[i].asked) {
        const int err = aio_error(&flying[i].io); if (err == EINPROGRESS) continue;
        const int32_t e = flying[i].expert, p = flying[i].place;
        if (err || aio_return(&flying[i].io) != flying[i].asked) die("the drive gives layer %d's expert %d not whole: %s", e / NAMES, e % NAMES, strerror(err));
        news = true; flying[i].got += flying[i].asked; flying[i].asked = 0; if (flying[i].got < EXPERT) { if (flying[i].kind == LATE && lines_of[LATE] > LATE_MOST) line_back(i); continue; } lines_of[flying[i].kind]--;
        flying[i].expert = -1; place_of[e] = p; lies_at(e, p); persist_slot(p, e);
        if (e / NAMES == open_layer && open_missing && waits_for[e % NAMES] && (waits_for[e % NAMES] = false, !--open_missing) && !in_tiles) { const double s_ = clock_ms() - stood_from; stood_ms += s_; stood_by[stood_what][stood_beside] += s_; stood_by_n[stood_what][stood_beside]++; __atomic_thread_fence(__ATOMIC_SEQ_CST); say_flag(2 * box_ticket + 2); box_ticket++; open_layer++; unsure = true; }
    }
    return news;
}

static double worked_at; static void lend(void);
// Milliseconds until the scheduler must service I/O or lend idle buffers.
static int spare(void) {
    const double t = clock_ms();
    if (ds4_keys && t - worked_at > 1000) worked_at = t, take_back(), post();
    ds4_keys = false;
    if (first_at < first_n || lines_of[LATE] || lines_of[SOON] || lines_of[URGENT]) {
        late_piece = EXPERT; late_lines = 4; hear_drive(); bring();
        late_piece = PIECE_LATE; late_lines = 3;
        return 1;
    }
    if (lent || kept) return -1;
    const double left = 2000 - (t - worked_at);
    if (left > 0) return (int)ceil(left);
    lend();
    return -1;
}
static bool hear(void) {
    bool news = hear_drive();
    if (open_layer < LAYERS && !open_missing) {
        const uint32_t *b = at_(box) + 32 + 16 * (box_ticket & 31), np = (uint32_t)(NAMES * open_rows), ns = (uint32_t)(6 * open_rows); uint32_t sum = 0, is = 0;
        for (int r = 0; r < open_rows; r++) { if (__atomic_load_n(b + 2 * r, __ATOMIC_ACQUIRE) != box_ticket) goto refill; sum += b[2 * r + 1]; }
        for (uint32_t i = 0; i < np; i++) is += mixed(at_(odds)[i], i);
        for (uint32_t i = 0; i < ns; i++) is += mixed(at_(picked)[i], np + i) + mixed(at_(picked_weight)[i], np + ns + i);
        if (is != sum) goto refill;
        const int l = open_layer, k = open_rows; learn(clock_ms()); serve(); look_ahead(l, k - filling); if (!open_missing) { box_ticket++; open_layer++; } return true;
    }
refill:
    bring();
    return news;
}

enum { SLEEP_LOOKS = 250 };
static const double GIB = 1073741824.0, KEEP_FREE = 4;
static struct { double all, wired, squeezed, swapped, anonymous, reusable, free, files; int pressure; } mem;
static double swap_first, looked_at, calm_since, asked_back = 1; static int lock_file = -1;
static uint64_t system_number(const char *name) { uint64_t v = 0; size_t n = sizeof v; return sysctlbyname(name, &v, &n, NULL, 0) ? 0 : n == 4 ? *(uint32_t *)&v : v; }
static mach_port_t host;
#ifdef DS4_CACHE_FIXTURE
static bool freeze_memory;
#endif
static void memory_now(void) {
#ifdef DS4_CACHE_FIXTURE
    if (freeze_memory) return;
#endif
    vm_statistics64_data_t v; mach_msg_type_number_t n = HOST_VM_INFO64_COUNT; if (!host) host = mach_host_self(); struct xsw_usage s = {0}; size_t z = sizeof s; const double page = (double)vm_kernel_page_size / GIB;
    if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&v, &n)) return; sysctlbyname("vm.swapusage", &s, &z, NULL, 0);
    mem.all = (double)system_number("hw.memsize") / GIB; mem.wired = v.wire_count * page; mem.squeezed = v.compressor_page_count * page; mem.anonymous = v.internal_page_count * page; mem.free = v.free_count * page; mem.files = v.external_page_count * page;
    mem.reusable = (double)system_number("vm.page_reusable_count") * page; mem.swapped = (double)s.xsu_used / GIB;
    mem.pressure = (int)system_number("kern.memorystatus_vm_pressure_level");
}
static void one_engine(void) {
    char path[1100], who[200] = ""; const struct passwd *u = getpwuid(getuid()); snprintf(path, sizeof path, "%s/Library/Caches/ds4m1", u ? u->pw_dir : "."); mkdir(path, 0755); strlcat(path, "/engine.lock", sizeof path);
    lock_file = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0644); struct flock l = {.l_type = F_WRLCK, .l_whence = SEEK_SET};
    if (lock_file < 0 || fcntl(lock_file, F_SETLK, &l)) { if (lock_file >= 0) pread(lock_file, who, sizeof who - 1, 0); who[strcspn(who, "\n")] = 0; fprintf(stderr, "The engine already runs (%s). This Mac has room for one.\n", who); _exit(75); }
    const int n = snprintf(who, sizeof who, "pid %d %s\n", (int)getpid(), getprogname()); ftruncate(lock_file, 0); pwrite(lock_file, who, (size_t)n, 0);
}
static int cache_limit(int requested) { return (requested < PLACES ? requested : PLACES) / SLAB * SLAB; }
static double memory_left(void) {
    return mem.all - mem.wired - mem.squeezed - fmax(0, mem.anonymous - mem.reusable) - KEEP_FREE;
}
static int places_that_fit(double own) {
    memory_now(); swap_first = mem.swapped; const double left = memory_left() - own;
    return left > 0 ? (int)(left * GIB / EXPERT) / SLAB * SLAB : 0;
}

static const char *kept_name(int i) { static char n[32];
#ifdef DS4_CACHE_FIXTURE
    snprintf(n, sizeof n, "/ds4-f-%d-%d", (int)getpid(), i);
#elif defined(DS4_CACHE_TEST)
    snprintf(n, sizeof n, "/ds4-t3-%d-%d", (int)getuid(), i);
#else
    snprintf(n, sizeof n, "/ds4-e3-%d-%d", (int)getuid(), i);
#endif
    return n;
}
static bool kept_fits(int fd, size_t n) {
    // Darwin rounds POSIX shared objects up to a page and won't resize them.
    struct stat st;
    return !fstat(fd, &st) && st.st_size >= (off_t)n && (size_t)st.st_size - n < (size_t)getpagesize();
}
static void *kept_room(int i, size_t n) {
    const bool metadata = i == SLABS;
    int fd = metadata || backing_present[i] ? shm_open(kept_name(i), O_RDWR, 0) : -1;
    if (fd >= 0 && !kept_fits(fd, n)) {
        close(fd);
        if (!metadata || shm_unlink(kept_name(i))) return NULL;
        fd = -1;
    }
    const bool fresh = fd < 0;
    if (fresh) {
        // Never create zero-filled bytes for a slab with published expert IDs.
        if (!metadata && backing_present[i]) return NULL;
        fd = shm_open(kept_name(i), O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd < 0) return NULL;
    }
    void *m = MAP_FAILED;
    if (!fresh || !ftruncate(fd, (off_t)n))
        m = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) {
        if (fresh) shm_unlink(kept_name(i));
        return NULL;
    }
    if (metadata && fresh) memset(((typeof(kept))m)->lies, -1, sizeof kept->lies);
    return m;
}
// Unlinking a name alone leaves the previous watcher's mapping alive.
static bool retire_generation(const char *name) {
    const int fd = shm_open(name, O_RDWR, 0);
    if (fd < 0) return errno == ENOENT;
    if (kept_fits(fd, sizeof *kept)) {
        typeof(kept) k = mmap(NULL, sizeof *k, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if ((void *)k == MAP_FAILED) { close(fd); return false; }
        __atomic_add_fetch(&k->runs, 1, __ATOMIC_RELEASE);
        munmap(k, sizeof *k);
    }
    close(fd);
    return true;
}
static void kept_gone(void) {
    if (!retire_generation(kept_name(SLABS))) return;
    for (int i = 0; i <= SLABS; i++) shm_unlink(kept_name(i));
}
static double kept_size(void) {
    int n = 0;
    for (int i = 0; i < SLABS; i++) {
        const int fd = shm_open(kept_name(i), O_RDONLY, 0);
        if (fd >= 0) { n += kept_fits(fd, (size_t)SLAB * EXPERT); close(fd); }
    }
    return n * (double)SLAB * EXPERT / GIB;
}
static void kept_cleanup(uint32_t mine) {
    /* Serialize the final generation check and unlink against engine startup. */
    struct flock lock = {.l_type = F_WRLCK, .l_whence = SEEK_SET};
    // A failed startup or a test engine can hold the lock without taking over.
    while (__atomic_load_n(&kept->runs, __ATOMIC_ACQUIRE) == mine) {
        if (!fcntl(lock_file, F_SETLK, &lock)) {
            if (__atomic_load_n(&kept->runs, __ATOMIC_ACQUIRE) == mine) kept_gone();
            return;
        }
        if (errno != EACCES && errno != EAGAIN && errno != EINTR) return;
        poll(NULL, 0, 250);
    }
}
static void kept_watch(void) {
    const uint32_t mine = __atomic_add_fetch(&kept->runs, 1, __ATOMIC_RELEASE); const pid_t of = getpid(); if (fork()) return; setsid(); for (int i = 0; i < 1024; i++) if (i != lock_file) close(i); host = 0; for (int gone = 0; gone < 6 * 3600;) {
        poll(NULL, 0, 1000); if (__atomic_load_n(&kept->runs, __ATOMIC_ACQUIRE) != mine) _exit(0); if (!gone && !kill(of, 0)) continue; gone++; memory_now(); if (mem.pressure > 1 || mem.free + mem.files < KEEP_FREE + 2) break; }
    kept_cleanup(mine);
    _exit(0);
}
/* Persistent records are keyed by physical object, independent of logical order. */
static void persist_slot(int p, int expert) {
    if (kept) {
        int32_t *record = &kept->lies[backing_id[p / SLAB] * SLAB + p % SLAB];
#ifdef DS4_CACHE_TEST
        int32_t old = __atomic_load_n(record, __ATOMIC_SEQ_CST);
#endif
        __atomic_store_n(record, expert, __ATOMIC_SEQ_CST);
#ifdef DS4_CACHE_TEST
        if (expert < 0 && old >= 0 && getenv("DS4_CACHE_INTERRUPT") && !strcmp(getenv("DS4_CACHE_INTERRUPT"), "1")) _exit(86);
#endif
    }
}
static void retire_backing(int k) {
    if (!kept) return;
    const int id = backing_id[k];
    for (int j = 0; j < SLAB; j++) __atomic_store_n(&kept->lies[id * SLAB + j], -1, __ATOMIC_RELEASE);
    munmap(slab_at[k], (size_t)SLAB * EXPERT); shm_unlink(kept_name(id));
    backing_live[id] = backing_present[id] = false; backing_id[k] = -1;
}
static void move_backing(int from, int to) { backing_id[to] = backing_id[from]; backing_id[from] = -1; }
static bool slab_made(int k) {
    @autoreleasepool { const size_t n = (size_t)SLAB * EXPERT; if (kept) {
        int id = -1;
        if (backing_starting) for (int i = 0; i < SLABS; i++) if (backing_present[i] && !backing_live[i]) { id = i; break; }
        if (id < 0) for (int i = 0; i < SLABS; i++) if (!backing_live[i] && !backing_present[i]) { id = i; break; }
        if (id < 0) return false;
        if (!backing_present[id]) for (int j = 0; j < SLAB; j++) kept->lies[id * SLAB + j] = -1;
        backing_id[k] = id; slab_at[k] = kept_room(id, n);
        slab[k] = slab_at[k] ? [gpu newBufferWithBytesNoCopy:slab_at[k] length:n options:MTLResourceStorageModeShared deallocator:nil] : nil;
        if (!slab[k]) {
            if (slab_at[k]) {
                munmap(slab_at[k], n);
                if (!backing_present[id]) shm_unlink(kept_name(id));
            }
            slab_at[k] = NULL; backing_id[k] = -1; return false;
        }
        backing_live[id] = backing_present[id] = true;
    } else slab[k] = [gpu newBufferWithLength:n options:MTLResourceStorageModeShared], slab_at[k] = slab[k].contents;
    if (slab[k]) slab_gpu[k] = slab[k].gpuAddress; return slab[k] != nil; }
}
static void empties(int k) {
    for (int p = k * SLAB; p < (k + 1) * SLAB; p++) { const int32_t e = holds[p]; if (e >= 0 && place_of[e] == p) place_of[e] = -1, ((uint64_t *)at_(gate_table))[e] = ((uint64_t *)at_(up_table))[e] = ((uint64_t *)at_(down_table))[e] = 0; holds[p] = -1; }
}
static uint64_t lent_n, lent_gone;
static double lent_out, lent_swap, lent_most, back_ms, back_at, back_first; static bool out_wanted;
static double experts_out(void) {
    static char here[(size_t)SLAB * EXPERT / 16384]; long n = 0; for (int k = 0; k < places / SLAB; k++) if (!mincore(slab_at[k], (size_t)SLAB * EXPERT, here)) for (size_t i = 0; i < sizeof here; i++) n += !(here[i] & MINCORE_INCORE);
    return (double)n * 16384 / GIB;
}
static void lend(void) {
    if (lent || kept) return;
    lent = true; lent_n++;
    if (out_wanted) memory_now(), lent_swap = mem.swapped + mem.squeezed;
    for (int k = 0; k < places / SLAB; k++)
        [slab[k] setPurgeableState:MTLPurgeableStateVolatile];
    if (cache_trace) fprintf(stderr, "cache lend count=%llu slots=%d\n", lent_n, places);
}
static void take_back(void) {
    if (!lent) return; lent = false; const double t0 = clock_ms(); if (out_wanted) { const double o = experts_out(); memory_now(); lent_out += o; lent_most = fmax(lent_most, o); lent_swap = mem.swapped + mem.squeezed - lent_swap; }
    for (int k = 0; k < places / SLAB; k++) if ([slab[k] setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty) { lent_gone += SLAB; empties(k); if (hand > k * SLAB) hand = k * SLAB; first_at = 0; }
    if (cache_trace) fprintf(stderr, "cache takeback count=%llu purged_slots_total=%llu\n", lent_n, lent_gone);
    back_ms += clock_ms() - t0; back_at = clock_ms();
}
static ds4_cache_options policy;
static cache_slot snapshot[PLACES];
static int snapshot_count;
static cache_plan shrink_plan;

static void tile_wait(id<MTLCommandBuffer> what);
_Static_assert(PLACES <= CACHE_PLAN_MAX_SLOTS && SLABS <= CACHE_PLAN_MAX_SLABS, "cache planner capacity");

static uint8_t *payload(int p) { return slab_at[p / SLAB] + (size_t)(p % SLAB) * EXPERT; }
static bool pending_above(int to) {
    for (int i = 0; i < FLYING; i++)
        if (flying[i].expert >= 0 && flying[i].place >= to) return true;
    return false;
}
static void retire_slab(int k) {
    empties(k);
    @autoreleasepool {
        [(id<MTLResidencySet>)stay removeAllocation:slab[k]];
        [(id<MTLResidencySet>)stay commit];
        slab[k] = nil;
    }
    retire_backing(k);
    slab_at[k] = NULL; slab_gpu[k] = 0;
}
static void move_slab(int from, int to) {
    slab[to] = slab[from]; slab[from] = nil;
    slab_at[to] = slab_at[from]; slab_at[from] = NULL;
    slab_gpu[to] = slab_gpu[from]; slab_gpu[from] = 0;
    move_backing(from, to);
    for (int j = 0; j < SLAB; j++) {
        int a = from * SLAB + j, b = to * SLAB + j, e = holds[a];
        holds[b] = e; used_at[b] = used_at[a]; holds[a] = -1; used_at[a] = 0;
        // GPU addresses and persisted locations are physical and haven't changed.
        if (e >= 0) place_of[e] = b;
    }
}
static void rescue(int a, int b) {
    int e = holds[a], out = holds[b];
    persist_slot(b, -1);
    if (out >= 0) {
        place_of[out] = -1;
        ((uint64_t *)at_(gate_table))[out] = ((uint64_t *)at_(up_table))[out] = ((uint64_t *)at_(down_table))[out] = 0;
    }
    memcpy(payload(b), payload(a), EXPERT);
    holds[b] = e; used_at[b] = used_at[a]; place_of[e] = b; lies_at(e, b);
    persist_slot(b, e); persist_slot(a, -1);
    holds[a] = -1; used_at[a] = 0;
}
static bool plan_shrink(int to, int budget, bool urgent) {
    snapshot_count = places;
    for (int p = 0; p < places; p++) {
        int e = holds[p];
        // The completed queue fence retires GPU use through clock_of_layers.
        // Keep the normal busy window for moderate actions. Under urgent
        // pressure only future reservations and unfinished reads remain busy.
        bool busy = urgent ? used_at[p] > clock_of_layers : used_at[p] >= busy_since;
        bool reserved = e >= 0 && (place_of[e] != p || busy);
        snapshot[p] = (cache_slot){ e, e < 0 ? 0 : worth_of(e), used_at[p], reserved };
    }
    for (int i = 0; i < FLYING; i++)
        if (flying[i].expert >= 0) snapshot[flying[i].place].protected_slot = true;
    return cache_make_plan(&shrink_plan, snapshot, places, to, SLAB, policy.remap, policy.compact, budget);
}
static bool snapshot_valid(void) {
    // Only this thread publishes AIO completions. No servicing between validation and commit.
    if (places != snapshot_count) return false;
    for (int p = 0; p < places; p++) {
        int e = holds[p];
        if (snapshot[p].expert != e || snapshot[p].recent != used_at[p] ||
            (e >= 0 && place_of[e] != p &&
             (!snapshot[p].protected_slot || place_of[e] != (p | ON_ITS_WAY)))) return false;
    }
    for (int i = 0; i < FLYING; i++) if (flying[i].expert >= 0) {
        const int p = flying[i].place;
        if ((unsigned)p >= (unsigned)places || !snapshot[p].protected_slot ||
            holds[p] != flying[i].expert || place_of[holds[p]] != (p | ON_ITS_WAY)) return false;
    }
    return true;
}
static void cache_stats(void) {
    int resident = 0;
    for (int p = 0; p < places; ++p) resident += holds[p] >= 0 && place_of[holds[p]] == p;
    fprintf(stderr, "cache totals slots=%d hits=%llu misses=%llu ssd_bytes=%llu io_wait_ms=%.3f late_reads=%llu soon_reads=%llu resident=%d\n",
            places, asked_here, asked - asked_here, read_bytes, stood_ms, late_reads, soon_reads, resident);
}
#ifdef DS4_CACHE_TEST
static double cache_resumed_from;
void cache_test_output(int generated, double elapsed) {
    if (!cache_trace) return;
    if (!generated) fprintf(stderr, "cache ttft_ms=%.3f\n", elapsed * 1000);
    if (cache_resumed_from) {
        fprintf(stderr, "cache resume_ms=%.3f output_index=%d\n", clock_ms()-cache_resumed_from, generated);
        cache_resumed_from = 0;
    }
}
#endif
static bool shrink_cache(int to, enum cache_action tier, int busy) {
    const double start = clock_ms();
    const int before = places;
    const bool bulk = tier != CACHE_MODERATE;
    int copied = 0, moved = 0, retries = 0;
    const char *reason = "none";
    double first = -1;
    const double initial_swap = mem.swapped;
    if (bulk) first_at = first_n;
    // finish_run waits for the last decode submission. During tiled prefill
    // the expert submission is last on the same queue and post opened a fresh
    // encoder. Service flag-dependent work while waiting, before clearing handles.
    id<MTLCommandBuffer> last = ran_n ? ran[(ran_n - 1) & 63] : nil;
    if (busy >= 0) tile_wait(tile_done[busy]);
    if (last && (busy < 0 || last != tile_done[busy])) tile_wait(last);
    last = nil;
    if (bulk) { orders_gone(); [(id<MTLResidencySet>)stay endResidency]; }
    int budget = policy.compact ? cache_budget(tier, policy.moderate, policy.high, policy.critical) : 0;
    bool planned = false;
    if (to && (policy.remap || budget)) {
        // Collect ready reads, but never wait for optional work while a safe
        // tail can be released. A surviving tail would also change coordinates.
        if (bulk && pending_above(to)) hear_drive();
        if (!pending_above(to)) planned = plan_shrink(to, budget, bulk) && snapshot_valid();
        if (!planned) reason = "protected";
    }
    if (planned) {
        const cache_plan *p = &shrink_plan;
        for (int i = 0; i < p->n_copy; i++) {
            memory_now();
            if (mem.swapped > initial_swap + .1 || mem.wired >= mem.all - KEEP_FREE || (tier != CACHE_CRITICAL && mem.pressure >= 4) ||
                (tier == CACHE_MODERATE && mem.swapped - swap_first >= asked_back)) { reason = "pressure"; break; }
            rescue(p->src[i], p->dst[i]); copied++;
        }
        for (int i = 0; i < p->n_victims; i++) {
            retire_slab(p->victims[i]);
            if (!i) first = clock_ms() - start;
        }
        for (int i = 0; i < p->n_moves; i++) move_slab(p->moves_from[i], p->moves_to[i]);
        moved = p->n_moves; places = to; hand = 0;
        // A bulk release stops speculative refill until growth or recovery.
        if (place_free() && !bulk) first_at = 0;
    } else if (bulk || (!policy.remap && !budget)) {
        // Emergency fallback and the legacy control never score or copy.
        while (places > to && retries < 100000) {
            if (pending_above(places - SLAB)) {
                reason = "aio";
                if (!bulk) break;
#ifdef DS4_CACHE_FIXTURE
                if (freeze_memory) break; // simulate exhaustion of the retry window
#endif
                hear_drive(); bring(); usleep(50); retries++; continue;
            }
            retire_slab(places / SLAB - 1); places -= SLAB;
            if (first < 0) first = clock_ms() - start;
        }
        if (hand > places) hand = places;
    }
    if (bulk) [(id<MTLResidencySet>)stay requestResidency];
#ifdef DS4_CACHE_TEST
    if (places < before) cache_resumed_from = clock_ms();
#endif
    if (cache_trace) {
        fprintf(stderr, "cache shrink tier=%s remap=%u compact=%u before=%d after=%d requested=%d released=%d moved=%d rescued=%d bytes=%llu deferred=%d retries=%d reason=%s first_ms=%.3f total_ms=%.3f\n",
                !to ? "full" : tier == CACHE_MODERATE ? "moderate" : tier == CACHE_HIGH ? "high" : "critical",
                policy.remap, policy.compact, before, places, (before-to)/SLAB, (before-places)/SLAB,
                moved, copied, (uint64_t)copied * EXPERT, places != to, retries, reason, first, clock_ms()-start);
        cache_stats();
    }
    return places == to;
}
static bool slab_comes(void) {
    const int k = places / SLAB; if (k == SLABS || !slab_made(k)) return false; for (int p = places; p < places + SLAB; p++) holds[p] = -1, used_at[p] = 0; places += SLAB;
    @autoreleasepool { [(id<MTLResidencySet>)stay addAllocation:slab[k]]; [(id<MTLResidencySet>)stay commit]; } return true;
}
enum { LEAST = 1152 };
static void ends_here(double grew) { fprintf(stderr, "\nThis Mac runs out of memory (%.1f GiB held, swap grew by %.1f GiB): the engine ends now to free its own.\n", mem.wired, grew); let_go(); _exit(76); }
static void waits_for_room(double grew, int busy) {
    fprintf(stderr, "\nThis Mac is short of memory (%.1f GiB held, swap grew by %.1f GiB): waiting for room.\n", mem.wired, grew); shrink_cache(0, CACHE_WAIT, busy); const double from = clock_ms(); double calm = from, last = grew;
    for (;;) {
        usleep(250000); if (ds4_idle_soon) ds4_idle_soon(); memory_now(); const double t = clock_ms(), g = mem.swapped - swap_first; if (g >= grew + 1 || mem.wired >= mem.all - KEEP_FREE || t - from > 900000) ends_here(g);
        if (places && !shrink_cache(0, CACHE_WAIT, busy)) { calm = t; continue; }
        if (g > last + .02 || mem.pressure >= 4) calm = t; last = g; if (t - calm > 2000 && memory_left() > (double)LEAST * EXPERT / GIB + .5) break;
    }
    while (places < LEAST && slab_comes()) ; if (places < LEAST) ends_here(last); hand = first_at = 0; swap_first += last; while (first_at < first_n || lines_of[LATE]) { hear_drive(); bring(); usleep(200); }
}
#ifdef DS4_CACHE_TEST
static void check_cache(bool verify_bytes) {
    static unsigned char chunk[65536];
    int live = 0, pending = 0;
    bool seen[SLABS] = {false};
    if (places % SLAB || hand < 0 || hand > places) die("cache capacity or cursor");
    for (int k = 0; k < SLABS; k++) {
        if (k >= places / SLAB) {
            if (slab[k] || slab_at[k] || slab_gpu[k]) die("cache stale slab %d", k);
            continue;
        }
        if (!slab[k] || slab[k].contents != slab_at[k] || slab[k].gpuAddress != slab_gpu[k] ||
            ![(id<MTLResidencySet>)stay containsAllocation:slab[k]]) die("cache allocation %d", k);
        if (kept) {
            int id = backing_id[k];
            if ((unsigned)id >= SLABS || seen[id] || !backing_live[id]) die("cache physical ID %d", k);
            seen[id] = true;
        }
    }
    for (int e = 0; e < PLACES; e++) {
        int p = place_of[e];
        if (p >= 0 && ((p & ~ON_ITS_WAY) >= places || holds[p & ~ON_ITS_WAY] != e)) die("cache lost expert %d", e);
        if ((p < 0 || (p & ON_ITS_WAY)) && (((uint64_t *)at_(gate_table))[e] ||
            ((uint64_t *)at_(up_table))[e] || ((uint64_t *)at_(down_table))[e])) die("cache stale addresses %d", e);
    }
    for (int p = 0; p < places; p++) {
        int e = holds[p];
        if (e < 0) { if (p < hand) die("cache cursor skipped %d", p); continue; }
        if (e >= PLACES || (place_of[e] & ~ON_ITS_WAY) != p) die("cache reverse mapping %d", p);
        if (place_of[e] & ON_ITS_WAY) { pending++; continue; }
        uint64_t at = slab_gpu[p / SLAB] + (size_t)(p % SLAB) * EXPERT;
        if (((uint64_t *)at_(gate_table))[e] != at || ((uint64_t *)at_(up_table))[e] != at + GATE_UP ||
            ((uint64_t *)at_(down_table))[e] != at + 2 * GATE_UP) die("cache addresses %d", p);
        if (kept && kept->lies[backing_id[p/SLAB]*SLAB+p%SLAB] != e) die("cache backing %d", p);
        if (verify_bytes) for (size_t i = 0; i < EXPERT; i += sizeof chunk) {
            size_t n = EXPERT - i < sizeof chunk ? EXPERT - i : sizeof chunk;
            if (pread(expert_file[e/NAMES], chunk, n, (off_t)(e%NAMES)*EXPERT+i) != (ssize_t)n ||
                memcmp(chunk, payload(p)+i, n)) die("cache payload %d", e);
        }
        live++;
    }
    for (int i = 0; i < FLYING; i++) if (flying[i].expert >= 0) {
        int p = flying[i].place;
        if (p < 0 || p >= places || holds[p] != flying[i].expert || place_of[holds[p]] != (p | ON_ITS_WAY) || (flying[i].asked &&
            flying[i].io.aio_buf != payload(p)+flying[i].got)) die("cache AIO %d", i);
        pending--;
    }
    if (pending) die("cache outstanding read count");
    if (verify_bytes) fprintf(stderr, "cache verified %d resident experts\n", live);
}
static void inject_shrink(int busy) {
    static int checkpoint, phase, original;
    const char *mode = getenv("DS4_CACHE_INJECT"), *after = getenv("DS4_CACHE_AFTER");
    if (!mode || !strcmp(mode, "none") || (busy >= 0) != !!getenv("DS4_CACHE_TILE") || ++checkpoint < (after ? atoi(after) : 1)) return;
    bool cycle = !strcmp(mode, "cycle");
    if (!cycle && strcmp(mode,"moderate") && strcmp(mode,"high") && strcmp(mode,"critical"))
        die("unknown cache injection: %s", mode);
    if (phase && !cycle) return;
    if (cycle && (phase & 1)) {
        memory_now();
        if (places < original && memory_left() > 3.6 && slab_comes()) first_at = 0;
        if (places >= original) phase++;
    } else {
        original = places; memory_now();
        enum cache_action a = cycle || !strcmp(mode, "moderate") ? CACHE_MODERATE :
            !strcmp(mode, "high") ? CACHE_HIGH : CACHE_CRITICAL;
        int target = a == CACHE_MODERATE ? places - SLAB : LEAST;
        if (target >= LEAST && target < places) {
            if (cache_trace) fprintf(stderr, "cache injection checkpoint=%d tier=%s\n", checkpoint, cycle ? "moderate" : mode);
            /* Match the controller cooldown after a pressure decision. */
            calm_since = clock_ms();
            if (shrink_cache(target, a, busy)) phase++;
        }
    }
    check_cache(getenv("DS4_CACHE_VERIFY") != NULL);
}
#endif
static void memory_look(int busy) {
    static double busy_at, jumped = 1.75;
    static enum cache_action pending = CACHE_NONE;
    const double t = worked_at = clock_ms();
    take_back();
#ifdef DS4_CACHE_TEST
    inject_shrink(busy);
#endif
    if (t - (busy >= 0 ? busy_at : looked_at) < SLEEP_LOOKS) return;
    if (busy >= 0) busy_at = t; else looked_at = t;
    memory_now();
    const double grew = mem.swapped - swap_first;
    enum cache_action action = cache_decide(places, LEAST, busy >= 0, mem.wired >= mem.all - KEEP_FREE,
        grew, jumped, asked_back, mem.pressure, mem.wired >= mem.all - KEEP_FREE - 1 || mem.free + mem.files < 3.5);
    if (action == CACHE_EXIT) ends_here(grew);
    if (action == CACHE_WAIT) {
        pending = CACHE_NONE; waits_for_room(grew, busy); jumped = 1.75; asked_back = 1; calm_since = clock_ms(); return;
    }
    // A bounded AIO drain can finish only part of a bulk release. Keep
    // the original target and allow a stronger signal to supersede it.
    if (pending != CACHE_NONE && action > pending) action = pending;
    if (action != CACHE_GROW) {
        if (action == CACHE_NONE && busy >= 0 && grew < asked_back) return;
        calm_since = t;
        if (action == CACHE_NONE) return;
        if (action == CACHE_MODERATE) {
            shrink_cache(places - SLAB, action, busy);
            return;
        }
        const bool jump = cache_jump(places, LEAST, grew, jumped);
        if (!shrink_cache(LEAST, action, busy)) {
            pending = action;
            return;
        }
        pending = CACHE_NONE;
        if (jump) jumped = grew;
        if (grew >= asked_back) asked_back = grew + .1;
        return;
    }
    if (places < places_most && hand == places && t - calm_since > 30000) {
        const double room_ = fmin(memory_left() - 3, mem.free + fmax(0, mem.files - 3) - KEEP_FREE), gpu_ = ((double)gpu.recommendedMaxWorkingSetSize - (double)gpu.currentAllocatedSize) / GIB;
        if (room_ > 1.5 && gpu_ > 1.6 && mem.wired + .6 < mem.all - KEEP_FREE - 2 && slab_comes()) { calm_since = t - (room_ > 3 ? 29500 : 27000); first_at = 0;
        }
    }
}

enum { POOL = (RING + 8) * 2048, PARTIAL = 40 * HEADS * 516 * 4 };
static int longest_text; static place steer;
static float steering, frost;
static id<MTLBuffer> frost_factors;
static char steered[32];
static uint64_t steered_rows;

static bool curved(int l) { return frost != 0 && l >= 14 && l < 38; }
static void steer_out(int l, int n, uint32_t tiled) {
    if (curved(l)) {
        const uint32_t layer = (uint32_t)(l - 14);
        K(CURVED_B); C(0, &layer, 4); C(1, &frost, 4); B(2, block, 0); B(3, half_low, 0);
        B(4, (place){frost_factors, 0}, 0); B(5, steer, 0); C(6, &steering, 4); C(7, &tiled, 4);
        G((uint64_t)n, 1, 1, 256, 1, 1);
    } else if (steering != 0 && l >= 14) {
        lean(block, WIDE, steer, steer, (uint64_t)l, block, WIDE, n, 1, 1, -steering);
    } else return;
    steered_rows += (uint64_t)n;
}
static const float *speeds(int l) { return l < 2 ? speed_near : speed_far; }

static place query16(int r) { return (place){query.b, query.at + (ROWS * 4ull + (uint64_t)r * 2) * HEADS * HEAD}; }
static void append_ring(place src, int offset, place dst, uint64_t base, int first, int n, bool parallel);

static place t_out, t_none, t_pack, block_list; static int list_base;
static bool group_scores(uint32_t n, uint32_t k) { return n >= 32768 && n <= LONGEST && k == CHOSEN; }
static void by_eight(int step, uint32_t n, uint32_t rows, uint64_t from, uint64_t space, place result, uint64_t at) {
    const uint32_t groups=(n+7)/8, stride=groups+CHOSEN;
    if (!(step&1)) {
        const uint32_t a[4]={n,(uint32_t)step,0,0};
        K(OCTETS); C(0,a,16); B(1,index_scores,from); B(2,t_out,space);
        E(step ? 8*CHOSEN : groups,rows,1,256);
    } else {
        const bool last=step==3;
        const uint32_t a[10]={last ? 8*CHOSEN : groups,CHOSEN,rows,0,stride,0,last ? CHOSEN : stride,0,last ? 2u : 1u,0};
        K(TOP); C(0,a,40); B(1,t_out,space); B(2,last ? result : t_out,last ? at : space + groups*4ull);
        T(16448); G(rows,1,1,1024,1,1);
    }
}

enum { BLOCKS = 2048, BLOCK_ROOM = 9 * BLOCKS * 4 };
static bool narrow(int o, uint32_t n) { return o == 3 && n > 8 * BLOCKS && n <= LONGEST; }
static void blocks_kept(int step, uint32_t n, const uint32_t *own, uint32_t rows, uint64_t from, uint64_t space, uint64_t list) {
    const uint32_t g = (n + 7) / 8, a[10] = {g, BLOCKS, rows, 0, g, 0, BLOCKS, 0, 1, 0};
    if (!step) { K(BLOCK_PEAKS); C(0, &n, 4); C(1, own, 4 * (size_t)rows); B(2, index_scores, from); B(3, t_out, (5 << 20) + space); E(g, rows, 1, 256); }
    else { K(TOP); C(0, a, 40); B(1, t_out, (5 << 20) + space); B(2, block_list, list); T(16448); G(rows, 1, 1, 1024, 1, 1); }
}

static void block_rows(uint32_t n, uint32_t rows, uint64_t from, uint64_t space, uint64_t list) {
    K(BLOCK_ROWS); C(0,&n,4); B(1,index_scores,from); B(2,block_list,list); B(3,t_out,space); E(8*BLOCKS,rows,1,256);
}
static void blocks_scored(const void *args, uint32_t rows, uint64_t question, uint64_t weight, place keys, uint64_t space, uint64_t list) {
    K(BLOCK_SCORES); C(0, args, 20 * (size_t)rows); B(1, t_pack, question); B(2, index_radius_of, weight); B(3, keys, 0); B(4, t_out, space); B(5, block_list, list); T(4096); G(BLOCKS / 4, rows, 1, 32, 1, 1);
}
static void blocks_chosen(uint32_t rows, uint64_t space, place to, uint64_t at) {
    const uint32_t a[10] = {8 * BLOCKS, CHOSEN, rows, 0, 9 * BLOCKS, 0, CHOSEN, 0, 3, 0}; K(TOP); C(0, a, 40); B(1, t_out, space); B(2, to, at); T(16448); G(rows, 1, 1, 1024, 1, 1);
}
static bool need_ranking(int o, int k) {
    talk *const saved=now_talk;
    bool test=false;
    for(int r=0;r<k;r++) {
        const int n=(row_at[r]+1)>>(o!=3);
        now_talk=row_talk[r];
        if(n && (n<64 || n>CHOSEN || gone_n[o!=3])) { test=true; break; }
    }
    now_talk=saved;
    return test;
}
static void looking_back(int l, int k, bool rank) {
    const int o = l < 2 ? -1 : l < 8 ? 0 : l < 14 ? 1 : l < 20 ? 2 : 3; const bool owner = l == 2 || l == 8 || l == 14 || l == 20, asks = owner || (l > 20 && l % 4 == 0); talk *const was = now_talk;
    if (o < 0) {
        static uint32_t w[ROWS][28];
        EACH {
            const uint32_t n = (uint32_t)ITS_K, last = (uint32_t)ITS_AT + n, wide = (uint32_t)window_now, seen = last < wide + n - 1 ? last : wide + n - 1;
            memcpy(w[j_], (uint32_t[28]){n, HEADS, seen, RING, last - seen & (RING - 1), 0, 0, (uint32_t)ITS_AT, wide, 1, 1, n < 3 ? 8 : n == 3 ? 5 : 4, HEADS * HEAD * 4, 0, 2048, 0, 2048, 0, 1024, 0, 0, 0, HEADS * HEAD * 4, 0, 2048, 0, bits_of(.04419417382415922f), 0}, 112);
            beside = j_; K(BACK_ALL); C(0, w[j_], 112); B(1, query, ITS_ROW * HEADS * HEAD * 4); B(2, window_kv[l], 0); B(3, chosen, 0); B(4, chosen, 0); B(5, partial, ITS_ROW * PARTIAL); B(6, kv, 0); T(27392); G(4, n, w[j_][11], 32, 8, 1);
        }
        EACH { beside = j_; K(BACK_ALL_SUM); C(0, w[j_], 112); B(1, partial, ITS_ROW * PARTIAL); B(2, sinks[l], 0); B(3, heads, ITS_ROW * HEADS * HEAD * 4); E(128, 64 * (uint64_t)ITS_K, 1, 128); }
        EACH { beside = j_; turn(heads, ITS_ROW * HEADS * HEAD * 4, HEADS * HEAD * 4, HEAD, HEADS, ITS_AT, ITS_K, true, speeds(l)); } halves(heads, half, HEADS * HEAD / 4 * (uint32_t)k, 1);
        now_talk = was; return;
    }
    #define ROWS_(when) for (int r = 0, p = 0; r < k && (now_talk = row_talk[r], p = row_at[r], true); r++) if (when)
    #define STEP beside = begun; begun = true
    const bool one = l == 20; bool begun; uint32_t a[3] = {KEYVALUE, 1, 0}, b[3] = {INDEX, 1, 0}, n = INDEX, m = KEYVALUE;
    #define R ((uint64_t)r)
    #define TURNED ((uint64_t)((one ? p : p - 1) & 63) * 512 + 256 + (uint64_t)row_whose[r] * 32768)
    #define PLACE_ ((uint64_t)(one ? p : p >> 1))
    #define STORED ((uint32_t)(o == 3 ? p + 1 : (p + 1) >> 1))
    #define LEFT (STORED - (uint32_t)gone_n[o != 3])
    #define TAKEN (LEFT < CHOSEN ? LEFT : CHOSEN)
    if (owner) {
        #define TAKES (one || p & 1)
        if (!one && whose_n > 1) { begun = false; EACH for (int j = 0; j < 2; j++) { append_ring(pool_rows, j * ROWS + whose[j_].row, pool_ring, POOL * (uint64_t)(j * OWNERS + o), ITS_AT, ITS_K, begun); begun = true; } }
        if (!one) { begun = false; ROWS_(TAKES) { const uint64_t from = POOL * (uint64_t)o + (uint64_t)(p - 1 & (RING - 1)) * 2048; STEP; K(POOL_TWO); C(0, a, 12); B(1, pooled, 2048 * R); B(2, pool_ring, from); B(3, pool_ring, POOL * OWNERS + from); B(4, pool_ring, from); B(5, pool_ring, from); E(KEYVALUE, 1, 1, 256); } }
        begun = false; ROWS_(TAKES) { STEP; norm((place){pooled.b, pooled.at + 2048 * R}, KEYVALUE, pool_norm[l], (place){pooled.b, pooled.at + 2048 * R}, half, false, 1, 128); }
        begun = false; ROWS_(TAKES) { matrix_args(say, KEYVALUE, INDEX, 1024, 2, 1, 1); STEP; K(MATRIX_F16_1); C(0, say, 112); B(1, index_k[l], 0); B(2, pooled, 2048 * R); B(3, index_key, 512 * R); T(128); G(INDEX, 1, 1, 32, 1, 1); }
        begun = false; ROWS_(TAKES) { STEP; norm((place){index_key.b, index_key.at + 512 * R}, INDEX, index_norm[l], (place){index_key.b, index_key.at + 512 * R}, half, false, 1, 32); STEP; K(TURN_TABLE); C(0, a, 12); B(1, pooled, 2048 * R); B(2, turn_table, TURNED); G(1, 1, 1, 32, 1, 1); }
        begun = false; ROWS_(TAKES) { STEP; K(TURN_TABLE); C(0, b, 12); B(1, index_key, 512 * R); B(2, turn_table, TURNED); G(1, 1, 1, 32, 1, 1); STEP; round_to(pooled, 2048 * R, KEYVALUE, 1, 3); }
        begun = false; ROWS_(TAKES) { STEP; round_to(index_key, 512 * R, INDEX, 1, 2); STEP; K(COPY_HALF); C(0, &m, 4); B(1, pooled, 2048 * R); B(2, long_kv[o], 1024 * PLACE_); G(1, 1, 1, 256, 1, 1); }
        begun = false; ROWS_(TAKES) { STEP; K(COPY_HALF); C(0, &n, 4); B(1, index_key, 512 * R); B(2, long_index[o], 256 * PLACE_); G(1, 1, 1, 256, 1, 1); }
    }
    if (asks && !rank) {
        begun=false; ROWS_(STORED) { STEP; copy(t_none,0,chosen,2048*R,STORED); }
    } else if (asks) {
        #define ABOVE (l > 20 && narrow(o, STORED))
        K(T_PACK); B(1, index_query, 0); B(4, t_pack, 0); G(8 * (uint64_t)k, 1, 1, 128, 1, 1);
        begun = false; ROWS_(STORED) {
            const uint32_t s = STORED, v[5] = {s, INDEX_HEADS, INDEX, 1, bits_of(.015625f)}, w[2] = {1, 0}; const bool few = s < 32; STEP; if (ABOVE) { blocks_scored(v, 1, 8192 * R, 128 * R, long_index[o], BLOCK_ROOM * R, 8192 * R); continue; }
            K(few ? SCORE_FEW : T_SCORES); C(0, v, 20); B(1, few ? index_query : t_pack, (few ? 16384 : 8192) * R); B(2, index_radius_of, 128 * R); B(3, long_index[o], 0); B(4, index_scores, 4 * (uint64_t)longest_text * R); if (!few) C(5, w, 8); T(few ? 528 : 4096); G(few ? s : (s + 31) / 32, 1, 1, 32, few ? 4 : 1, 1);
        }
        begun = false; ROWS_(STORED && gone_n[o != 3]) { const uint32_t s = STORED; STEP; if (ABOVE) { K(BLOCKS_GONE); B(0, t_out, BLOCK_ROOM * R); B(1, block_list, 8192 * R); } else { K(ONCE_OUT); C(0, &s, 4); B(1, index_scores, 4 * (uint64_t)longest_text * R); } B(2, gone_list[o != 3], 0); E((uint64_t)gone_n[o != 3], 1, 1, 256); }
        for (int step = 0; step < 2 && l == 20; step++) { begun = false; ROWS_(narrow(o, STORED)) { const uint32_t s = STORED; STEP; blocks_kept(step, s, &s, 1, 4 * (uint64_t)longest_text * R, R * (LONGEST / 8) * 4, 8192 * R); } }

        bool grouped=false;
        for(int phase=0;phase<(grouped?4:1);phase++) {
            begun=false;
            ROWS_(STORED) {
                const uint32_t s=STORED, take=TAKEN;
                if(ABOVE) { if(!phase) { STEP; blocks_chosen(1,BLOCK_ROOM*R,chosen,2048*R); } }
                else if(l==20 && s>=65536 && narrow(o,s) && take==CHOSEN) {
                    grouped=true;
                    if(!phase) { STEP; block_rows(s,1,4*R*longest_text,BLOCK_ROOM*R,8192*R); }
                    else if(phase==1) { STEP; blocks_chosen(1,BLOCK_ROOM*R,chosen,2048*R); }
                } else if(group_scores(s,take)) {
                    grouped=true;
                    const uint64_t space=4*R*(LONGEST/8+CHOSEN);
                    STEP; by_eight(phase,s,1,4*R*longest_text,space,chosen,2048*R);
                } else if(!phase) {
                    const uint32_t w=4*s, few[20]={s,1,1,1,4,0,w,0,w,0,w,0,s,1,1,1,s,0,0,0}, many[10]={s,take,1,0,s,0,take,0,1,0};
                    uint32_t wide_=16; while(wide_<s)wide_*=2;
                    STEP; K(s<64?TOP_FEW:TOP); C(0,s<64?few:many,s<64?80:40); B(1,index_scores,4*R*longest_text); B(2,chosen,2048*R);
                    T(s<64?8*wide_:16448); G(1,1,1,s<64?wide_:1024,1,1);
                }
            }
        }
    }
    static uint32_t look_[ROWS][9]; ROWS_(true) { const uint32_t near = p + 1 < window_now ? (uint32_t)p + 1 : (uint32_t)window_now, taken = TAKEN; memcpy(look_[r], (uint32_t[9]){near, RING, (uint32_t)p + 1 - near & (RING - 1), taken, HEADS, 1, (near + taken + 15) / 16, (uint32_t)p & 63, bits_of(.04419417382415922f)}, 36); }
    EACH { const uint32_t *y = look_[ITS_ROW]; beside = j_; K(BACK); C(0, y, 36u * (uint32_t)ITS_K); B(1, query16(whose[j_].row), 0); B(2, window_kv[l], 0); B(3, long_kv[o], 0); B(4, chosen, 2048 * ITS_ROW); B(5, partial, PARTIAL * ITS_ROW); T(23552); G(y[9 * (ITS_K - 1) + 6], 2 * (uint64_t)ITS_K, 1, 512, 1, 1); }
    EACH { beside = j_; K(HEADS_READY); C(0, look_[ITS_ROW], 36u * (uint32_t)ITS_K); B(1, partial, PARTIAL * ITS_ROW); B(2, sinks[l], 0); B(3, heads, HEADS * HEAD * 4 * ITS_ROW); B(4, half, HEADS * HEAD * 2 * ITS_ROW); B(5, turn_table, 256 + 32768 * (uint64_t)j_); G(HEADS, (uint64_t)ITS_K, 1, 128, 1, 1); }
    now_talk = was;
    #undef R
}

static void two_matrices(int k, int step, uint32_t a_out, uint32_t b_out, place a, place b, place to_a, place to_b, place from, place fn, place fn_scale, place fn_base, place split, const uint32_t *g) {

    const uint32_t last = k < 5 ? 64 : 128, how[9] = {g[0], g[1], g[2], (uint32_t)k, 20, bits_of(HARDLY), STATE, bits_of(NOTHING), last};
    K(step); matrix_args(say, WIDE, a_out, 2720, 1, 1, g[3]); C(0, say, 112); B(1, a, 0); B(2, half, 0); B(3, to_a, 0); matrix_args(say, WIDE, b_out, 2720, 1, 1, g[4]); C(4, say, 112); B(5, b, 0); B(6, to_b, 0);
    C(7, how, 36); B(8, from, 0); B(9, fn, 0); B(10, mixes, 0); B(11, scratch_b, 0); B(12, fn_scale, 0); B(13, fn_base, 0); B(14, split, 0); T(g[5]); G(g[0] + g[1] + g[2], 1, 1, 32, k < 5 ? 2 : 4, 1);
}
static place turned_by(int l, int which) { const uint32_t *d = lean_is[which]; return taught && l > 5 ? (place){directions[l].b, directions[l].at + (d[3] + d[0] * d[2]) * 4ull} : block; }
static place far_of(int which) { return (place){lean_far.b, lean_far.at + (uint64_t)which * TILE * 64}; }
static void next_half(int k, int l, place from, place split, place to, place weight) {
    const uint32_t what = (uint32_t)block_is; block_is = 0; K(MIX_NEXT); C(0, &what, 4); B(1, block, 0); B(2, from, 0); B(3, split, 0); B(4, to, 0); B(5, mixes, 0); B(6, weight, 0); B(7, normed, 0); B(8, half, 0);
    B(9, far_of(L_OUT), 0); B(10, turned_by(l, L_OUT), 0); B(11, sizes[l], 0); T(64); G((uint64_t)k, 1, 1, 512, 1, 1);
}
static void spread(int k, place from, place split, place to) {
    const uint32_t K_ = (uint32_t)k, a[40] = {WIDE, 0, STREAMS, 0, K_, 0, 4, 0, 20480, 0, 4, 0, 20480, 0, 4, 0, 20480, 0, 81920, 0, 4, 0, 96, 0, 4, 0, 16, 0, 96, 0, 4, 0, 20480, 0, 81920, 0, 0, 0, 0, 0};
    K(SPREAD); C(0, a, sizeof a); B(1, block, 0); B(2, from, 0); B(3, split, 16); B(4, split, 32); B(5, block, 0); B(6, to, 0); G(5 * (uint64_t)k, 1, 1, 256, 1, 1);
}

enum { GRAM_ROWS = 4096 };
static int gram_base, gram_cursor;
static void ngrams_in(int k); static void ngram_opened(int g, int row, int k);
static void pass(int k, uint32_t ticket) {
    static const struct { int first, two, turn_b, a, b, route, down, up_x, ngram, f16; uint32_t first_g[6], qk[6], gu[6], qb[6], oa[5], ob[4], ro[4], dn[5], f16_r; } by[7] = {
        [2] = {K2_FIRST, K2_TWO, K2_QUERY, K2_OUT_A, K2_OUT_B, K2_ROUTE, K2_DOWN, FIR_UP_2, K2_NGRAM, K2_F16, {320, 128, 1, 4, 4, 512}, {160, 64, 192, 8, 8, 1024}, {288, 288, 192, 8, 8, 1024}, {512, 32, 8, 8, 0}, {32, 32, 8, 8}, {160, 4}, {96, 4, 512}, {160, 32, 4096}, 4},
        [3] = {K3_FIRST, K3_TWO, K3_QUERY, K3_OUT_A, K3_OUT_B, K3_ROUTE, K3_DOWN, FIR_UP_4, K3_NGRAM, K3_F16, {160, 128, 1, 8, 4, 1024}, {160, 128, 288, 8, 4, 1024}, {288, 288, 288, 8, 8, 1024}, {512, 32, 8, 8, 0}, {64, 32, 4, 8}, {160, 8}, {192, 2, 256}, {320, 16, 2048}, 2},
        [4] = {K4_FIRST, K4_TWO, K4_QUERY, K4_OUT_A, K4_OUT_B, K4_ROUTE, K4_DOWN, FIR_UP_4, K4_NGRAM, K4_F16, {320, 128, 1, 4, 4, 512}, {320, 128, 384, 4, 4, 512}, {576, 576, 384, 4, 4, 512}, {512, 32, 8, 8, 0}, {32, 32, 8, 4}, {160, 4}, {192, 2, 256}, {320, 16, 2048}, 2},
        [5] = {K5_ONE, K5_TWO, K5_QUERY, K5_OUT_A, K5_OUT_B, K5_ROUTE, K5_DOWN, FIR_UP_4, K5_NGRAM, K5_F16, {0}, {80, 32, 240, 16, 16, 2048}, {144, 144, 240, 16, 16, 2048}, {1024, 32, 8, 4, 0}, {64, 32, 8, 4}, {320, 4}, {192, 2, 256}, {320, 16, 2048}, 2},
        [6] = {K6_ONE, K6_TWO, K6_QUERY, K6_OUT_A, K6_OUT_B, K6_ROUTE, K6_DOWN, FIR_UP_4, K6_NGRAM, K6_F16, {0}, {80, 32, 288, 16, 16, 2048}, {144, 144, 288, 16, 16, 2048}, {1024, 32, 8, 4, 0}, {64, 32, 8, 4}, {320, 4}, {192, 2, 256}, {320, 16, 2048}, 2} };
    const typeof(by[0]) *s = by + k; const uint64_t R = (uint64_t)k; const uint32_t rows = (uint32_t)k; static uint32_t by_place[ROWS][34]; talk *const was = now_talk;
    EACH for (int p = ITS_AT ? ITS_AT - 1 : 0; p < ITS_AT + ITS_K; p++) { uint32_t a[33] = {(uint32_t)p}; memcpy(a + 1, speed_far, 128); K(ANGLES); C(0, a, 132); B(1, turn_table, (uint64_t)(p & 63) * 512 + 256 + (uint64_t)j_ * 32768); G(1, 1, 1, 32, 1, 1); }
    now_talk = was; const int at = whose[0].at;
    for (int l = 0; l < LAYERS; l++) {
        const bool fresh = l == 0 || l == 1 || l == 14, owner = l == 2 || l == 8 || l == 14 || l == 20, asks = owner || (l > 20 && l % 4 == 0); const int o = l == 2 ? 0 : l == 8 ? 1 : l == 14 ? 2 : 3;
        const bool rank=asks && need_ranking(o,k);

        if (l == 1 || l == 14) {
            const int g = l == 14; const uint32_t a[5] = {WIDE, rows, bits_of(NOTHING), 0, 0}; if (!g) ngrams_in(k);
            ngram_opened(g, gram_base, k); beside = true;
            spread(k, streams[1], split_ffn, streams[0]);
            K(s->ngram); B(0, ngram8[g], 0); B(1, ngram_in, (uint64_t)g * TILE * 6144 * 4); B(2, query, 0); C(3, &rows, 4); B(4, ngram8[g], 157286400); G(16, 100, 1, 32, 4, 1);

            K(NGRAM_ADD); C(0, a, 20); B(1, streams[0], 0); B(2, query, 0); B(3, ngram_q_norm[l], 0); B(4, ngram_k_norm[l], 0); B(5, streams[0], 0); T(16400); G(R, 4, 1, 1024, 1, 1);
        }
        if (fresh) {

            const place before = l ? split_ffn : split_first;
            if (k < 5) {
                const uint32_t a[6] = {WIDE, STREAMS, 20, bits_of(NOTHING), bits_of(HARDLY), 6}, n = l ? 24 : 4;
                K(FIRST_MIX); C(0, a, 24); B(1, streams[0], 0); B(2, attn_mix[l], 0); B(3, attn_mix_scale[l], 0); B(4, attn_mix_base[l], 0); B(5, before, 0); B(6, attn_norm[l], 0); B(7, split_attn, 0); B(8, next_x, 0); B(9, normed, 0); B(10, scratch_a, 0); B(11, mixes, 0); C(12, &n, 4); T(20864); G(25 * R, 1, 1, 256, 1, 1);
                halves(normed, half, 1280, rows);
                const uint32_t how[6] = {s->first_g[0], s->first_g[1], s->first_g[2], rows, 20, bits_of(HARDLY)};
                K(s->first); matrix_args(say, WIDE, QUERY, 2720, 1, 1, s->first_g[3]); C(0, say, 112); B(1, query_a[l], 0); B(2, half, 0); B(3, query_low, 0); matrix_args(say, WIDE, KEYVALUE, 2720, 1, 1, s->first_g[4]); C(4, say, 112); B(5, keyval[l], 0); B(6, kv, 0);
                C(7, how, 24); B(8, mixes, 0); B(9, attn_mix_scale[l], 0); B(10, attn_mix_base[l], 0); B(11, split_attn, 0); T(s->first_g[5]); G(s->first_g[0] + s->first_g[1] + 1, 1, 1, 32, 2, 1);
            } else {
                const uint32_t w = STATE * 4, a_ = w * rows, n[36] = {STATE, STATE / 4, w, 0, a_, 0, a_, 0, bits_of(NOTHING), rows, 1, 1, 1, 1, 1, 1, 1, 1, w, 0, w, 0, w, 0, a_, 0, w, 0, w, 0, a_, 0, w, 0, w, 0};
                const uint32_t p[12] = {STREAMS, 20, rows, 0, 24, 0, 96, 0, 96, 0, bits_of(HARDLY), 0}, q[22] = {WIDE, 0, STREAMS, 0, rows, 0, 4, 0, 20480, 0, 81920, 0, 4, 0, l ? 96 : 16, 0, 4, 0, 20480};
                K(PLAIN_NORM); C(0, n, 144); B(1, streams[0], 0); B(2, streams[0], 0); B(3, streams[0], 0); B(4, query, 0); T(128); G(R, 1, 1, 1024, 1, 1);
                matrix_args(say, STATE, 24, STATE * 2, 2, rows, 1); K(MATRIX_F16_1); C(0, say, 112); B(1, attn_mix[l], 0); B(2, query, 0); B(3, mixes, 0); T(128); G(24, R, 1, 32, 8, 1);
                K(SINKHORN); C(0, p, 48); B(1, mixes, 0); B(2, attn_mix_scale[l], 0); B(3, attn_mix_base[l], 0); B(4, split_attn, 0); G(1, 1, 1, R, 1, 1);
                K(MIX_DOWN); C(0, q, 88); B(1, streams[0], 0); B(2, before, 0); B(3, next_x, 0); G(5 * R, 1, 1, 256, 1, 1);
                norm(next_x, WIDE, attn_norm[l], normed, half, true, k, 1024);
                matrix(s->first, WIDE, QUERY, query_a[l], half, query_low, k, 4, 512, 320, 32, 2); matrix(s->first, WIDE, KEYVALUE, keyval[l], half, kv, k, 4, 512, 128, 32, 2);
            }
        } else {
            next_half(k, l, streams[1], split_ffn, streams[0], attn_norm[l]);
            two_matrices(k, s->two, QUERY, KEYVALUE, query_a[l], keyval[l], query_low, kv, streams[0], attn_mix[l], attn_mix_scale[l], attn_mix_base[l], split_attn, s->qk);
            if (l >= 37) beside = true, copy(streams[0], 0, draft_sees, (uint64_t)(l - 37) * TILE * STATE * 4, STATE * rows);
        }
        if (rank) { matrix_args(say, WIDE, INDEX_HEADS, WIDE * 2, 2, rows, 1); beside = true; K(MATRIX_F16_1); C(0, say, 112); B(1, index_radius[l], 0); B(2, normed, 0); B(3, index_radius_of, 0); T(128); G(32, R, 1, 32, 8, 1); }
        for (int j = 0; owner && j < (l == 20 ? 1 : 2); j++) {
            const int i = at & (RING - 1); const uint64_t start = POOL * (uint64_t)(j * OWNERS + o); const place to = l == 20 ? pooled : whose_n > 1 ? (place){pool_rows.b, pool_rows.at + (uint64_t)(j * ROWS) * 2048} : (place){pool_ring.b, pool_ring.at + start + (uint64_t)i * 2048};
            matrix_args(say, WIDE, KEYVALUE, WIDE * 2, 2, rows, s->f16_r); beside = true; K(s->f16 + K2_F16_4 - K2_F16); C(0, say, 112); B(1, j ? pool_gate[l] : pool_kv[l], 0); B(2, normed, 0); B(3, to, 0); T(k == 2 ? 512 : 256); G(k == 2 ? 128 : 256, 1, 1, 32, 4, 1);
        }
        if (owner && l != 20 && whose_n == 1 && (at & (RING - 1)) + k > RING) for (int j = 0; j < 2; j++) copy(pool_ring, POOL * (uint64_t)(j * OWNERS + o) + RING * 2048, pool_ring, POOL * (uint64_t)(j * OWNERS + o), KEYVALUE * (uint32_t)((at & (RING - 1)) + k - RING));
        const bool with = taught && l > 5; const uint32_t with_ = with; EACH { by_place[j_][0] = with; by_place[j_][1] = (uint32_t)ITS_AT; memcpy(by_place[j_] + 2, speeds(l), 128); }
        lean_look(l, L_QUERY_A, normed, k); lean_look(l, L_KEYS, normed, k); beside = false;
        K(LOW_READY); C(0, &with_, 4); B(1, query_low, 0); B(2, query_norm[l], 0); B(3, half, 0); B(4, far_of(L_QUERY_A), 0); B(5, turned_by(l, L_QUERY_A), 0); T(48); G(R, 1, 1, 320, 1, 1);
        matrix(s->turn_b, QUERY, HEADS * HEAD, query_b[l], half, query, k, s->qb[3], s->qb[4], s->qb[0], s->qb[1], s->qb[2]); lean_look(l, L_QUERY_B, query_low, k);
        EACH { beside = true; K(KEYS_READY); C(0, by_place[j_], 136); B(1, kv, ITS_ROW * 2048); B(2, keyval_norm[l], 0); B(3, window_kv[l], 0); B(4, far_of(L_KEYS), ITS_ROW * 64); B(5, turned_by(l, L_KEYS), 0); T(64); G((uint64_t)ITS_K, 1, 1, 512, 1, 1); }
        if (rank) { matrix_args(say, QUERY, INDEX_HEADS * INDEX, QUERY * 2, 2, rows, s->f16_r); beside = true; K(s->f16); C(0, say, 112); B(1, index_q[l], 0); B(2, query_low, 0); B(3, index_query, 0); T(k == 2 ? 512 : 256); G(k == 2 ? 1024 : 2048, 1, 1, 32, 2, 1); }
        const bool h16 = l > 1; EACH { beside = j_; K(h16 ? QUERY_HALVES : QUERY_READY); if (h16) B(4, query16(whose[j_].row), 0); C(0, by_place[j_], 136); B(1, query, ITS_ROW * HEADS * HEAD * 4); B(2, far_of(L_QUERY_B), ITS_ROW * 64); B(3, turned_by(l, L_QUERY_B), 0); E(HEADS * HEAD / 4, (uint64_t)ITS_K, 1, 256); }
        if (rank) { EACH { beside = true; turn(index_query, ITS_ROW * 16384, 16384, INDEX, INDEX_HEADS, ITS_AT, ITS_K, false, speeds(l)); } round_to(index_query, 0, INDEX, INDEX_HEADS * rows, 2); }
        now_talk = was; looking_back(l, k, rank);
        matrix_args(say, 4096, 1024, 2176, 1, 1, s->oa[3]); say[18] = 8192; say[20] = 65536; say[22] = 32768; K(s->a); C(0, say, 112); B(1, out_a[l], 0); B(2, half, 0); B(3, low, 0); B(4, half_low, 0); T(1024); G(s->oa[0], 1, GROUPS, s->oa[1], s->oa[2], 1); lean_look(l, L_OUT, heads, k); beside = false;
        matrix_args(say, 8192, WIDE, 4352, 1, 1, s->ob[1]); K(s->b); C(0, say, 112); B(1, out_b[l], 0); B(2, half_low, 0); B(3, block, 0); G(s->ob[0], 1, 1, 32, 4, 1);
        if (own_attn == 0 && !(steering != 0 && l >= 14) && !curved(l)) block_is = with;
        else { lean_onto(l, L_OUT, block, k); steer_out(l, k, 0); own_way(l, k, own_attn); }

        next_half(k, l, streams[0], split_attn, streams[1], ffn_norm[l]);
        matrix_args(say, WIDE, NAMES, 5280, 1, rows, s->ro[1]); K(s->route); C(0, say, 112); B(1, router8[l], 0); B(2, normed, 0); B(3, scores, 0); T(s->ro[2]); G(s->ro[0], 1, 1, 32, 4, 1);
        for (int g = 0; g < LOOKS; g++) if (look_set >> g & 1 && l + lead[g] < LAYERS) { beside = true; K(s->route); C(0, say, 112); B(1, sight8[g][l], 0); B(2, normed, 0); B(3, ahead[l & 1], (uint64_t)g * ROWS * NAMES * 4); T(s->ro[2]); G(s->ro[0], 1, 1, 32, 4, 1); }
        ask_experts(l, k, ticket + (uint32_t)l); encoder();
        beside = true; two_matrices(k, k == 3 ? K3_GATE_UP : s->two, INNER, INNER, shared_gate[l], shared_up[l], low, (place){low.b, low.at + TILE * INNER * 4}, streams[1], ffn_mix[l], ffn_mix_scale[l], ffn_mix_base[l], split_ffn, s->gu);
        const uint32_t p_[4] = {rows, WIDE, 6, 3};
        beside = true; K(PLANES); B(0, normed, 0); B(1, planes_a, 0); B(2, planes_b, 0); C(3, p_, 16); E(WIDE * R, 1, 1, 256);
        lean_look(l, L_GATE, normed, k); lean_look(l, L_UP, normed, k); beside = false;
        K(GATE_READY); B(0, low, 0); B(1, low, TILE * INNER * 4); B(2, low, TILE * INNER * 8); B(3, half, 0); B(4, far_of(L_GATE), 0); B(5, far_of(L_UP), 0); B(6, turned_by(l, L_GATE), 0); B(7, turned_by(l, L_UP), 0); C(8, &with_, 4); E(INNER, R, 1, 256);
        matrix(s->down, INNER, WIDE, shared_down[l], half, next_x, k, s->dn[1], s->dn[2], s->dn[0], 32, 4); lean_look(l, L_DOWN, (place){low.b, low.at + TILE * INNER * 8}, k);
        experts(l, k, s->up_x, ticket + (uint32_t)l);

        if ((l & 3) == 0) { post(); hear(); }
    }
    spread(k, streams[1], split_ffn, streams[0]); now_talk = was;
}

enum { GUESSES = 5, BLANK = 128799, D_NAMES = 128, D_PICKS = 3, D_GATE = 3225600, D_DOWN = 3502080, SHORT = 31457 };
static int d_bank[3][D_NAMES], d_bank_n[3];
static void draft_vocabulary(int at) { while (now_talk->short_to <= at) { const int w = history[now_talk->short_to++]; if (!in_short[w]) in_short[w] = 1 | (uint32_t)now_talk->short_to << 2, short_word[short_n++] = w; } }
static void draft_cut(int n) { while (short_n > SHORT && in_short[short_word[short_n - 1]] >> 2 > (uint32_t)n) in_short[short_word[--short_n]] = 0; if (now_talk->short_to > n) now_talk->short_to = n; }
static void matrix_f32(uint32_t in, uint32_t out, place w, place x, place y, int rows) { matrix_args(say, in, out, in * 4, 4, (uint32_t)rows, 1); K(MATRIX_F32); C(0, say, 112); B(1, w, 0); B(2, x, 0); B(3, y, 0); T(128); G(out, (uint64_t)rows, 1, 32, 8, 1); }
static void mix_down(place from, place split, place to, int rows, uint32_t stride) { const uint32_t q[22] = {WIDE, 0, STREAMS, 0, (uint32_t)rows, 0, 4, 0, 20480, 0, 81920, 0, 4, 0, stride, 0, 4, 0, 20480}; K(MIX_DOWN); C(0, q, 88); B(1, from, 0); B(2, split, 0); B(3, to, 0); G(5 * (uint64_t)rows, 1, 1, 256, 1, 1); }
static void mix_up(place from, place fn, place fn_scale, place fn_base, place split, int rows) {
    const uint32_t w = STATE * 4, a = w * (uint32_t)rows, n[36] = {STATE, STATE / 4, w, 0, a, 0, a, 0, bits_of(NOTHING), (uint32_t)rows, 1, 1, 1, 1, 1, 1, 1, 1, w, 0, w, 0, w, 0, a, 0, w, 0, w, 0, a, 0, w, 0, w, 0}, p[12] = {STREAMS, 20, (uint32_t)rows, 0, 24, 0, 96, 0, 96, 0, bits_of(HARDLY), 0};
    K(PLAIN_NORM); C(0, n, 144); B(1, from, 0); B(2, from, 0); B(3, from, 0); B(4, d_flat, 0); T(128); G((uint64_t)rows, 1, 1, 1024, 1, 1);
    matrix_f32(STATE, 24, fn, d_flat, mixes, rows);
    K(SINKHORN); C(0, p, 48); B(1, mixes, 0); B(2, fn_scale, 0); B(3, fn_base, 0); B(4, split, 0); G(1, 1, 1, (uint64_t)rows, 1, 1);
}
static void spread_rows(int k, place y, place from, place split, place to) {
    const uint32_t a[40] = {WIDE, 0, STREAMS, 0, (uint32_t)k, 0, 4, 0, 20480, 0, 4, 0, 20480, 0, 4, 0, 20480, 0, 81920, 0, 4, 0, 96, 0, 4, 0, 16, 0, 96, 0, 4, 0, 20480, 0, 81920, 0, 0, 0, 0, 0};
    K(SPREAD); C(0, a, sizeof a); B(1, y, 0); B(2, from, 0); B(3, split, 16); B(4, split, 32); B(5, y, 0); B(6, to, 0); G(5 * (uint64_t)k, 1, 1, 256, 1, 1);
}
static void append_ring(place src,int offset,place dst,uint64_t base,int first,int n,bool parallel) {
    for(int r=0;r<n;){
        const int i=(first+r)&(RING-1), k=n-r<RING-i?n-r:RING-i;
        beside=parallel||r;copy(src,(uint64_t)(offset+r)*2048,dst,base+(uint64_t)i*2048,KEYVALUE*(uint32_t)k);r+=k;
    }
}
static void draft_learns(int at, int k, int row) {
    static const struct { int down, one; uint32_t g, tg, r; } by[7] = {[2] = {K2_DOWN, K2_ONE, 160, 4096, 32}, [3] = {K3_DOWN, K3_ONE, 320, 2048, 16}, [4] = {K4_DOWN, K4_ONE, 320, 2048, 16}, [5] = {K5_DOWN, K5_ONE, 320, 2048, 16}, [6] = {K6_DOWN, K6_ONE, 320, 2048, 16}};
    const uint32_t a[4] = {0, TILE, 1280, (uint32_t)k}; K(RING_MIX); C(0, a, 16); B(1, draft_sees, (uint64_t)row * STATE * 4); B(2, d_quarter, 0); B(3, d_three, 0); E(1280, 3 * (uint64_t)k, 1, 256);
    halves(d_three, half, 3840, (uint32_t)k); matrix(by[k].down, 3 * WIDE, WIDE, d_main, half, next_x, k, by[k].r, by[k].tg, by[k].g, 32, 4); norm(next_x, WIDE, d_main_norm, next_x, half, true, k, 1024);
    for (int s = 0; s < 3; s++) {
        matrix(by[k].one, WIDE, KEYVALUE, d_keyval[s], half, kv, k, 4, 512, 128, 32, 2); norm(kv, KEYVALUE, d_keyval_norm[s], kv, half, false, k, 128); turn(kv, 0, 2048, HEAD, 1, at, k, false, speed_near); round_to(kv, 0, KEYVALUE, (uint32_t)k, 1);
        append_ring(kv,0,d_window[s],0,at,k,false);
    }
}
static void draft_guesses(int at, int k) {
    draft_vocabulary(at);
    const bool few = k == 3; const int ONE = few ? K3_ONE : K5_ONE, DOWN_K = few ? K3_DOWN : K5_DOWN; const uint64_t R = (uint64_t)k; const uint32_t near = at < WINDOW ? (uint32_t)at : WINDOW, parts = (near + (uint32_t)k + 15) / 16;
    const uint32_t b[9] = {near, RING, (uint32_t)at - near & (RING - 1), (uint32_t)k, HEADS, 0, parts, 0, bits_of(.04419417382415922f)};
    for (int s = 0; s < 3; s++) {
        const place from = s ? d_streams[0] : d_state, before = s ? d_split_b : split_first;
        mix_up(from, d_attn_mix[s], d_attn_mix_scale[s], d_attn_mix_base[s], d_split_a, k); mix_down(from, before, next_x, k, s ? 96 : 16); norm(next_x, WIDE, d_attn_norm[s], normed, half, true, k, 1024);
        matrix(ONE, WIDE, QUERY, d_query_a[s], half, query_low, k, 4, 512, 320, 32, 2); matrix(ONE, WIDE, KEYVALUE, d_keyval[s], half, kv, k, 4, 512, 128, 32, 2);
        norm(query_low, QUERY, d_query_norm[s], query_low, half, true, k, 320); if (few) matrix(K3_QUERY, QUERY, HEADS * HEAD, d_query_b[s], half, query, k, 8, 0, 512, 32, 8); else matrix(K5_QUERY, QUERY, HEADS * HEAD, d_query_b[s], half, query, k, 4, 0, 1024, 32, 8); norm(kv, KEYVALUE, d_keyval_norm[s], kv, half, false, k, 128);
        turn(query, 0, HEADS * HEAD * 4, HEAD, HEADS, at, k, false, speed_near); turn(kv, 0, 2048, HEAD, 1, at, k, false, speed_near); round_to(kv, 0, KEYVALUE, k, 1);
        K(D_BACK); C(0, b, 36); B(1, query, 0); B(2, d_window[s], 0); B(3, kv, 0); B(4, partial, 0); T(16384); G(parts, 4, R, 256, 1, 1);
        K(D_BACK_SUM); C(0, b, 36); B(1, partial, 0); B(2, d_sinks[s], 0); B(3, heads, 0); G(HEADS, R, 1, 128, 1, 1);
        turn(heads, 0, HEADS * HEAD * 4, HEAD, HEADS, at, k, true, speed_near); halves(heads, half, HEADS * HEAD / 4 * (uint32_t)k, 1);
        matrix_args(say, 4096, 1024, 2176, 1, 1, few ? 8 : 4); say[18] = 8192; say[20] = 65536; say[22] = 32768; K(few ? K3_OUT_A : K5_OUT_A); C(0, say, 112); B(1, d_out_a[s], 0); B(2, half, 0); B(3, low, 0); B(4, half_low, 0); T(1024); G(64, 1, GROUPS, 32, few ? 4 : 8, 1);
        matrix_args(say, 8192, WIDE, 4352, 1, 1, few ? 8 : 4); K(few ? K3_OUT_B : K5_OUT_B); C(0, say, 112); B(1, d_out_b[s], 0); B(2, half_low, 0); B(3, block, 0); G(few ? 160 : 320, 1, 1, 32, 4, 1);
        spread_rows(k, block, from, d_split_a, d_streams[1]);
        mix_up(d_streams[1], d_ffn_mix[s], d_ffn_mix_scale[s], d_ffn_mix_base[s], d_split_b, k); mix_down(d_streams[1], d_split_a, next_x, k, 96); norm(next_x, WIDE, d_ffn_norm[s], normed, half, true, k, 1024);
        matrix_f32(WIDE, D_NAMES, d_router[s], normed, scores, k);
        const struct { uint32_t n, used, stride; float scale; } r = {D_NAMES, D_PICKS, D_PICKS, 1.5f}; K(D_ROUTER); C(0, &r, 16); B(1, scores, 0); B(2, d_bias, (uint64_t)s * D_NAMES * 4); B(3, picked, 0); B(4, picked_weight, 0); T(512); G(R, 1, 1, 32, 1, 1);
        matrix(DOWN_K, WIDE, INNER, d_shared_gate[s], half, low, k, 16, 2048, 144, 32, 4); matrix(DOWN_K, WIDE, INNER, d_shared_up[s], half, (place){low.b, low.at + TILE * INNER * 4}, k, 16, 2048, 144, 32, 4);
        const uint32_t n = INNER * (uint32_t)k, g_[16] = {n, 0, 4 * n, 0, n, 0, 4 * n, 0, n, 0, 4 * n, 0, 0, 0, bits_of(1), bits_of(10)}, W = 3 * (uint32_t)k;
        K(GATE); C(0, g_, 64); B(1, low, 0); B(2, low, TILE * INNER * 4); B(3, low, TILE * INNER * 8); B(4, half, 0); G(9 * R, 1, 1, 256, 1, 1);
        matrix(DOWN_K, INNER, WIDE, d_shared_down[s], half, next_x, k, 16, 2048, 320, 32, 4);
        const uint32_t E_ = D_NAMES, p[4] = {(uint32_t)k, WIDE, 5, 2}, q[4] = {W, 9216, 261, 55296};
        const uint32_t u[34] = {3, (uint32_t)k, 12, 0, WIDE, INNER, E_, 0, 70, 0, 1400, 0, D_GATE, 0, WIDE, 1, (uint32_t)k, 1, 4, 0, 20480, 0, 20480, 0, INNER, 3, 9216, 0, 1}, v[12] = {INNER, W, 9216, 0, 9216, 0, 9216, 0, 4, 0, 0, bits_of(10)};
        const uint32_t d[34] = {3, (uint32_t)k, 12, 0, INNER, WIDE, E_, 0, 136, 0, 1224, 0, 6266880, 0, INNER, 3, (uint32_t)k, 1, 4, 0, 9216, 0, 27648, 0, WIDE, 3, 20480, 0, 2};
                K(PLANES); B(0, normed, 0); B(1, planes_a, 0); B(2, planes_b, 0); C(3, p, 16); E(WIDE * R, 1, 1, 256);
        K(D_UP); C(0, u, 136); C(1, v, 48); B(2, d_gate_bank[s], 0); B(3, d_up_bank[s], 0); B(4, normed, 0); B(5, d_mid[0], 0); B(6, d_mid[1], 0); B(7, d_mid[2], 0); B(8, picked, 0); B(9, picked_weight, 0); B(10, d_order, 0); B(12, planes_a, 0); B(13, planes_b, 0); T(1280); G(72, 1, W, 32, 5, 1);
        K(D_PLANES); B(0, d_mid[2], 0); B(1, planes_a, 0); B(2, planes_b, 0); C(3, q, 16); B(4, d_order, 0); E(INNER, W, 1, 128);
        K(D_DOWN_); C(0, d, 136); B(1, d_down_bank[s], 0); B(2, planes_a, 0); B(3, planes_b, 0); B(4, tails, 0); B(5, picked, 0); G(40, R, 3, 32, 4, 1);
        const uint32_t s6[8] = {WIDE, 3, (uint32_t)k, D_NAMES, 12, 0, 20480, 0}; K(SUM_SIX); C(0, s6, 32); B(1, d_down_bank[s], 0); B(2, tails, 0); B(3, block, 0); B(4, picked, 0); B(5, next_x, 0); B(6, block, 0); E(WIDE, R, 1, 256);
        spread_rows(k, block, d_streams[1], d_split_b, d_streams[0]);
        if (!s) post();
    }
    mix_down(d_streams[0], d_split_b, next_x, k, 96); norm(next_x, WIDE, d_last_norm, normed, half, false, k, 1024);
    const uint32_t w[4] = {WIDE, (uint32_t)short_n, 1440, WORDS}; K(few ? D_WORDS3 : D_WORDS); C(0, w, 16); B(1, (place){file[FIRST_LOOK].b, 0}, 0); B(2, normed, 0); B(3, d_odds, 0); B(4, d_short, 0); G(few ? (short_n + 15) / 16 : (short_n + 127) / 128, 1, 1, 32, 4, 1);
}

enum { CUT = 512, NEXT = 256 };
static float bend_by = 2;
typedef struct { int32_t *id; float *p; int n; float most; } cut;
static int32_t answer_id[WORDS], offer_id[GUESSES][CUT];
static float answer_p[WORDS], offer_p[GUESSES][CUT];
static cut answer_space = {answer_id, answer_p}, was_drawn_from[GUESSES];
static uint64_t dice = 0x9E3779B97F4A7C15ull;
static float temperature = 1, top_p = 1, min_p = .05f; static int top_k;
static const uint16_t *next_word;
static const uint8_t *pair_left, *pair_right;
static float throw_dice(void) { dice ^= dice << 13; dice ^= dice >> 7; dice ^= dice << 17; return (float)(dice >> 40) / 16777216.0f; }
static void settle(cut *c,double mass) {
    const int most = top_k > 0 && top_k < c->n ? top_k : c->n; double all = 0, sum = 0; float plain = 0; const float top = c->p[0];
    for (int i = 0; i < c->n; i++) plain += expf(c->p[i] - top); c->most = 1 / plain;
    for (int i = 0; i < most; i++) all += c->p[i] = expf((c->p[i] - top) / temperature);
    c->n = 0; for (int i = 0; i < most; i++) { if (i && c->p[i] < min_p) break; sum += c->p[i]; c->n = i + 1; if (top_p < 1 && sum >= top_p * (mass>0?mass:all)) break; }
    for (int i = 0; i < c->n; i++) c->p[i] = (float)(c->p[i] / sum);
}
static void insert(cut *c, int limit, int32_t id, float z) { int j = c->n < limit ? c->n++ : limit - 1; while (j && c->p[j - 1] < z) { c->p[j] = c->p[j - 1]; c->id[j] = c->id[j - 1]; j--; } c->p[j] = z; c->id[j] = id; }

static void every_word(const float *z,cut *c) {
    static int ids[WORDS];
    static uint32_t order_key[WORDS];
    unsigned freq[4][256]={0};
    for(int i=0;i<WORDS;i++){
        uint32_t u;memcpy(&u,z+i,4);if(!(u<<1))u=0;
        u^=u>>31?0:0x7fffffffU;
        order_key[i]=u;c->id[i]=i;
        for(int d=0;d<4;d++)freq[d][(u>>(d*8))&255]++;
    }
    for(int d=0;d<4;d++){
        int *src=d&1?ids:c->id,*dst=d&1?c->id:ids;
        unsigned total=0,*count=freq[d];
        for(int j=0;j<256;j++){unsigned n=count[j];count[j]=total;total+=n;}
        for(int i=0;i<WORDS;i++){int j=src[i];dst[count[(order_key[j]>>(d*8))&255]++]=j;}
    }
    c->n=top_k>0&&top_k<WORDS?top_k:WORDS;
    for(int i=0;i<c->n;i++)c->p[i]=z[c->id[i]];
    settle(c,0);
}
static void cut_of_model(const float *z, cut *c) {
    const bool prefix=temperature==1 && !top_k && min_p==0 && top_p>0 && top_p<1;
    if(!prefix&&temperature>0&&(min_p<=0||(top_p<1&&top_k>0))){every_word(z,c);return;}
    float32x4_t m = vdupq_n_f32(-INFINITY); for (int i = 0; i < WORDS; i += 4) m = vmaxq_f32(m, vld1q_f32(z + i));
    const float top = vmaxvq_f32(m), low = temperature > 0 ? top - 16 * temperature : top, edge = prefix ? top-logf((float)CUT) : min_p > 0 && temperature > 0 ? top + temperature * logf(min_p) - 1e-3f : low; const float32x4_t e = vdupq_n_f32(edge); c->n = 0; c->most = 1;

    double mass=0;
    if(temperature>0&&top_p<1){
        int n=WORDS;const float sub=-top,inv=1.f/temperature;
        vDSP_vsadd(z,1,&sub,c->p,1,n);
        if(temperature!=1)vDSP_vsmul(c->p,1,&inv,c->p,1,n);
        vvexpf(c->p,c->p,&n);
        for(int j=0;j<n;j++)mass+=c->p[j];
    }
    for (int i = 0; i < WORDS; i += 16) { const uint32x4_t a = vorrq_u32(vcgeq_f32(vld1q_f32(z + i), e), vcgeq_f32(vld1q_f32(z + i + 4), e)), b = vorrq_u32(vcgeq_f32(vld1q_f32(z + i + 8), e), vcgeq_f32(vld1q_f32(z + i + 12), e)); if (vmaxvq_u32(vorrq_u32(a, b))) for (int j = i; j < i + 16; j++) if(z[j]>=edge){if(! (temperature>0)){c->id[0]=j;c->n=1;c->p[0]=1;return;}
            if(c->n==CUT){every_word(z,c);return;}insert(c,CUT,j,z[j]);} }
    if(prefix){

        double need=mass*top_p, sum=0;
        for(int i=0;i<c->n;i++){
            sum+=expf(c->p[i]-top);
            if(fabs(sum-need)<=mass*1.e-5)break;
            if(sum>need) { settle(c,mass); c->most=1.0/mass; return; }
        }
        every_word(z,c);return;
    }
    if (temperature > 0) settle(c,mass); else { c->n = 1; c->p[0] = 1; }
}
static bool echo_of(int a, int b) {
    static char both[2048]; static ds4_tokens t; const uint32_t m = word_len[a], n = word_len[b]; if (!n || n > m || m > 512 || memcmp(word_at[a] + m - n, word_at[b], n) || memmem(word_at[b], n, "｜", 3)) return false;
    size_t x, y; char *p = ds4_token_text(NULL, a, &x), *q = ds4_token_text(NULL, b, &y); memcpy(both, p, x); memcpy(both + x, q, y); bool blank = false, far_ = false, sign = false; for (size_t i = 0; i < x + y; i++) { const uint8_t c = (uint8_t)both[i]; far_ |= c >= 128; sign |= c < 128 && !isalnum(c); blank |= i >= x && isspace(c); } free(p); free(q); if (blank || (far_ && sign)) return false; t.len = 0; words(both, x + y, &t); return t.len != 2 || t.v[0] != a || t.v[1] != b;
}
static float draw_scores[WORDS];
static const float *exclude_score(const float *z, int i) { if (z != draw_scores) memcpy(draw_scores, z, sizeof draw_scores); draw_scores[i] = -1e30f; return draw_scores; }
static const float *cut_behind(const float *z, int before, cut *c) {
    for (bool bad = true; bad;) { cut_of_model(z, c); bad = false; for (int i = 0; before >= 0 && i < c->n; i++) if (echo_of(before, c->id[i])) z = exclude_score(z, c->id[i]), bad = true; } return z;
}
static float fits(const uint8_t *a, const uint8_t *b) {
    float all = 0; for (int k = 0; k < 8; k++, a += 34, b += 34) { __fp16 g, h; memcpy(&g, a, 2); memcpy(&h, b, 2); const int8_t *x = (const int8_t *)a + 2, *y = (const int8_t *)b + 2; all += (float)g * (float)h * (float)vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x), vld1q_s8(y)), vld1q_s8(x + 16), vld1q_s8(y + 16))); }
    return all;
}

static int8x16_t proposed_even[WIDE/32], proposed_odd[WIDE/32];
static float proposed_step[WIDE/32];
static void pack_proposed(const float *x) {
    for (int k = 0; k < WIDE/32; k++) {
        float32x4x4_t a=vld1q_f32_x4(x+32*k), b=vld1q_f32_x4(x+32*k+16);
        float32x4_t h=vdupq_n_f32(0);
        for(int j=0;j<4;j++) h=vmaxq_f32(h,vmaxq_f32(vabsq_f32(a.val[j]),vabsq_f32(b.val[j])));
        const float peak=vmaxvq_f32(h), inv=peak>0 ? 127.f/peak : 0;
        proposed_step[k]=peak/127.f;
        int8x8_t q[4];
        for (int j=0;j<2;j++) {
            q[j]=vmovn_s16(vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(a.val[2*j],inv))),vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(a.val[2*j+1],inv)))));
            q[j+2]=vmovn_s16(vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(b.val[2*j],inv))),vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(b.val[2*j+1],inv)))));
        }
        int8x16_t lo=vcombine_s8(q[0],q[1]),hi=vcombine_s8(q[2],q[3]);
        proposed_even[k]=vuzp1q_s8(lo,hi);
        proposed_odd[k]=vuzp2q_s8(lo,hi);
    }
}
static inline float draft_four(const uint8_t *p) {
    float32x4_t y=vdupq_n_f32(0);
    const uint8x16_t mask=vdupq_n_u8(15), bias=vdupq_n_u8(8);
    for (int k=0;k<WIDE/32;k++) {
        const uint8x16_t z=vld1q_u8(p+16*k);
        int32x4_t r=vdotq_s32(vdupq_n_s32(0),vreinterpretq_s8_u8(vsubq_u8(vandq_u8(z,mask),bias)),proposed_even[k]);
        r=vdotq_s32(r,vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(z,4),bias)),proposed_odd[k]);
        const uint16_t u=p[WIDE/2+k], bits=((u&128)<<8)|((u&127)<<7);
        __fp16 sc;memcpy(&sc,&bits,2);
        y=vfmaq_n_f32(y,vcvtq_f32_s32(r),proposed_step[k]*(4.f*(float)sc));
    }
    return vaddvq_f32(y);
}
static void refine_proposed(cut *c,const float *x,const float *z,const uint8_t *head,int rows) {
    pack_proposed(x);
    const int n=c->n;c->n=0;
    for (int i=0;i<n;i++){
        const int w=c->id[i];
        const float value=i<rows?draft_four(head+(size_t)w*(WIDE/32)*17)+(c->p[i]-z[w]):c->p[i];
        insert(c,64,w,value);
    }
}

static int refine_rows = 16;
static int guess(int row, int last, cut *c) {
    const int before = history[last]; const float *z = (const float *)at_(d_odds) + (uint64_t)row * WORDS; cut *near = &answer_space; near->n = 0; c->n = 0;
    for (int i = 0; i < short_n; i++) { const float v = z[short_word[i]]; if ((near->n < 64 || v > near->p[63]) && short_word[i] != EOS) insert(near, 64, short_word[i], v); }
    for (int i = 0; i < near->n; i++) in_short[near->id[i]] |= 2;
    int n = near->n; for (int i = 0; i < NEXT; i++) { const uint16_t j = next_word[(uint64_t)before * NEXT + i]; if (j < SHORT) { const int32_t w = short_word[j]; if (w != EOS && !(in_short[w] & 2)) { in_short[w] |= 2; near->id[n] = w; near->p[n++] = z[w]; } } }
    for (int i = 0; i < n; i++) { in_short[near->id[i]] &= ~2u; near->p[i] += fits(pair_left + 272ull * (uint32_t)before, pair_right + 272ull * (uint32_t)near->id[i]); if (c->n < 64 || near->p[i] > c->p[63]) insert(c, 64, near->id[i], near->p[i]); }
    if (!c->n) return -1;
    refine_proposed(c,(const float*)at_(normed)+(uint64_t)row*WIDE,z,(const uint8_t*)at_(output),refine_rows);
    if (temperature > 0) settle(c,0); else { float all = 0; for (int i = 0; i < c->n; i++) all += expf(c->p[i] - c->p[0]); c->most = 1 / all; c->n = 1; c->p[0] = 1; return c->id[0]; }
    float r = throw_dice(); for (int i = 0; i < c->n; i++) if ((r -= c->p[i]) <= 0) return c->id[i]; return c->id[c->n - 1];
}
static const cut *bent(const cut *p, const cut *q) {
    static float of_q[4096], p_[4096]; static cut b; float lo = 1 / bend_by, hi = 1; if (p->n > 4096) return p;
    for (int i = 0; i < p->n; i++) { of_q[i] = 0; for (int j = 0; j < q->n; j++) if (q->id[j] == p->id[i]) { of_q[i] = q->p[j]; break; } }
    for (int t = 0; t < 20; t++) { const float c = (lo + hi) / 2; float s = 0; for (int i = 0; i < p->n; i++) s += fminf(fmaxf(of_q[i], c * p->p[i]), c * bend_by * p->p[i]); if (s < 1) lo = c; else hi = c; }
    float s = 0; for (int i = 0; i < p->n; i++) s += p_[i] = fminf(fmaxf(of_q[i], hi * p->p[i]), hi * bend_by * p->p[i]); for (int i = 0; i < p->n; i++) p_[i] /= s;
    b = *p; b.p = p_; return &b;
}
static int from_the_rest(const cut *p, const cut *q) {
    static float by_id[WORDS];float sum=0;
    for(int i=0;i<p->n;i++)by_id[p->id[i]]=p->p[i];
    if(q)for(int j=0;j<q->n;j++)by_id[q->id[j]]-=q->p[j];
    int last=p->id[0];
    for(int i=0;i<p->n;i++){const int w=p->id[i];if(by_id[w]>0)sum+=by_id[w],last=w;}
    if(!(sum>0))return last;
    float r=throw_dice()*sum;
    for(int i=0;i<p->n;i++){int w=p->id[i];if(by_id[w]>0&&(r-=by_id[w])<=0)return w;}
    return last;
}
static const float chance_at[10] = {0, .3f, .6f, .85f, .95f, .99f, .998f, .9995f, .99995f, 1.0001f};
static int chance_near(float most, float *w) { int j = 1; while (j < 9 && most > chance_at[j]) j++; *w = fminf(1, fmaxf(0, (most - chance_at[j - 1]) / (chance_at[j] - chance_at[j - 1]))); return j; }
static float stands(int n, float most) {
    float w; const int j = chance_near(most, &w); const float (*y)[2] = counted[way_of_writing == 1][n]; return (1 - w) * y[j - 1][0] / y[j - 1][1] + w * y[j][0] / y[j][1];
}
static void stood_so(int n, float most, float right) {
    float w; const int j = chance_near(most, &w); float (*y)[2] = counted[way_of_writing == 1][n]; for (int i = 0; i < 2; i++) { float *c = y[j - 1 + i]; const float v = i ? w : 1 - w; c[0] += v * right; if ((c[1] += v) > 400) c[0] *= .5f, c[1] *= .5f; }
}
static const float first_count[2][5][10] = {{{0.607f, 0.63f, 0.761f, 0.855f, 0.895f, 0.972f, 0.987f, 0.995f, 0.997f, 0.999f}, {0.478f, 0.511f, 0.742f, 0.849f, 0.914f, 0.963f, 0.996f, 0.996f, 0.998f, 0.999f}, {0.474f, 0.559f, 0.678f, 0.79f, 0.928f, 0.958f, 0.993f, 0.998f, 0.999f, 0.999f}, {0.458f, 0.531f, 0.665f, 0.784f, 0.895f, 0.962f, 0.998f, 0.998f, 0.998f, 0.999f}, {0.403f, 0.444f, 0.636f, 0.799f, 0.928f, 0.962f, 0.992f, 0.997f, 0.998f, 0.999f}}, {{0.474f, 0.639f, 0.748f, 0.832f, 0.945f, 0.975f, 0.999f, 0.999f, 0.999f, 0.999f}, {0.322f, 0.475f, 0.663f, 0.776f, 0.902f, 0.977f, 0.982f, 0.999f, 0.999f, 0.999f}, {0.237f, 0.43f, 0.616f, 0.749f, 0.9f, 0.971f, 0.983f, 0.996f, 0.999f, 0.999f}, {0.218f, 0.397f, 0.561f, 0.752f, 0.891f, 0.971f, 0.973f, 0.999f, 0.999f, 0.999f}, {0.311f, 0.315f, 0.552f, 0.751f, 0.861f, 0.98f, 0.992f, 0.999f, 0.999f, 0.999f}}};

static void tiles_lay(void); static bool is_blank[WORDS], ends_line[WORDS]; static place ngram_raw[NGRAMS];
static id<MTLBuffer> talk_room[TALKS];
static bool talk_lay(talk *k, int longest) {
    talk *const was = now_talk; id<MTLBuffer> b = nil; uint64_t at = 0; const uint64_t far = (uint64_t)longest + 8, near = (uint64_t)longest / 2 + 8;
    if (k != &first_talk) @autoreleasepool { int i = 0; while (talk_of[i] != k) i++; b = talk_room[i] = [gpu newBufferWithLength:(LAYERS + 3) * RING * 2048ull + 2ull * OWNERS * (RING + 8) * 2048 + (3 * near + far) * 1280 + far * 8 + WORDS * 4 + (1 << 16) options:MTLResourceStorageModeShared]; if (!b) return false; id<MTLResidencySet> set = stay; [set addAllocation:b]; [set commit]; [set requestResidency]; }
    #define LAID(bytes) (b ? (place){b, (at += ((uint64_t)(bytes) + 255) / 256 * 256) - ((uint64_t)(bytes) + 255) / 256 * 256} : room(bytes))
    now_talk = &first_talk; const int *const usual = short_word; now_talk = k; d_short = LAID(WORDS * 4); short_word = (int *)at_(d_short); if (k != &first_talk) for (short_n = 0; short_n < SHORT; short_n++) in_short[short_word[short_n] = usual[short_n]] = 1;
    window_now = 128; pending_at = next_sure = -1; for (int l = 0; l < LAYERS; l++) window_kv[l] = LAID(RING * 2048); for (int i = 0; i < 3; i++) d_window[i] = LAID(RING * 2048); pool_ring = LAID(2 * OWNERS * (RING + 8) * 2048);
    for (int o = 0; o < OWNERS; o++) { const uint64_t n = o == 3 ? far : near; long_kv[o] = LAID(n * 1024); long_index[o] = LAID(n * 256); } gone_list[0] = LAID(far * 4); gone_list[1] = LAID(far * 4); k->laid = true; now_talk = was; return true;
    #undef LAID
}
static const char *lay_memory(int longest) {
    const uint64_t t = TILE, f = 4;
    streams[0] = room(t * STATE * f); streams[1] = room(t * STATE * f); next_x = room(t * WIDE * f); normed = room(t * WIDE * f); half = room(t * HEADS * HEAD * 2); half_low = room(t * 8192 * 2); mixes = room(t * 96);
    split_attn = room(t * 96); split_ffn = room(t * 96); split_first = room(256 * 16); scratch_a = room(1 << 18); scratch_b = room(1 << 18); scratch_c = room(1 << 18);
    query = room(t * HEADS * HEAD * f); query_low = room(t * QUERY * f); kv = room(t * KEYVALUE * f); heads = room(t * HEADS * HEAD * f); partial = room(ROWS * PARTIAL); low = room(t * 8192 * f); block = room(t * WIDE * f);
    scores = room(t * NAMES * f); odds = room(t * NAMES * f); picked = room(t * PICKS * f); picked_weight = room(t * PICKS * f); chosen = room(t * CHOSEN * f);
    index_query = room(t * INDEX_HEADS * INDEX * f); index_radius_of = room(t * INDEX_HEADS * f); index_key = room(t * INDEX * f); pooled = room(t * KEYVALUE * f); turn_table = room(ROWS * 64 * 512); pool_rows = room(2 * ROWS * 2048);
    planes_a = room(4 << 20); planes_b = room(1 << 20); middle = room(16 << 20); tails = room(32 << 20); tails_b = room(16 << 20); ngram_in = room(2 * t * NGRAM_COLUMNS * NGRAM_WIDE * f);
    out_odds = room((uint64_t)ROWS * WORDS * f); draft_sees = room(3 * t * STATE * f);
    plans = room(BOOK * 2 * PLAN * 4); flag = room(64); flag_marks = room(64); box = room(4096); words_of_rows = room(t * 4); not_first = room(1028); for (int i = 1; i < 257; i++) ((uint32_t *)at_(not_first))[i] = 1; gate_table = room(LAYERS * NAMES * 8); up_table = room(LAYERS * NAMES * 8); down_table = room(LAYERS * NAMES * 8);
    steer = room(LAYERS * WIDE * f); own_ways = room(LAYERS * WIDE * f); longest_text = longest; index_scores = room(ROWS * (uint64_t)longest * f > 34 << 20 ? ROWS * (uint64_t)longest * f : 34 << 20);
    talk_lay(&first_talk, longest);
    for (int j = 0; j < 2; j++) ahead[j] = room(LOOKS * ROWS * NAMES * f); for (int l = 0; l < LAYERS; l++) { router8[l] = room(NAMES * 5280ull); for (int g = 0; g < LOOKS; g++) if (l + lead[g] < LAYERS) sight8[g][l] = room(NAMES * 5280ull); if (taught && l > 5) directions[l] = room(215808 * 4); sizes[l] = room(4 * WIDE * 4); } lean_far = room(LEANS * TILE * 64);
    for (int g = 0; g < NGRAMS; g++) ngram_raw[g] = room(GRAM_ROWS * NGRAM_COLUMNS * NGRAM_ROW);
    for (int g = 0; g < NGRAMS; g++) ngram8[g] = room(6144ull * 25600 + 6144 * 25600 / 1024);
    for (int r = 0; r < 256; r++) memcpy(at_(split_first) + 4 * r, (float[4]){1, 0, 0, 0}, 16);
    return NULL;
}
static void router_to_8(const uint32_t *w, int8_t *to) {
    for (int r = 0; r < NAMES; r++, to += 5280) for (int b = 0; b < 160; b++, w += 32) {
        float v[32], most = 0; memcpy(v, w, 128); for (int j = 0; j < 32; j++) most = fmaxf(most, fabsf(v[j]));
        const int e = most > 0 ? (int)fmaxf(-126, ceilf(log2f(most / 127))) : 0; const float s = ldexpf(1, e);
        for (int j = 0; j < 32; j++) to[32 * b + j] = (int8_t)fmaxf(-127, fminf(127, rintf(v[j] / s)));
        to[5120 + b] = (int8_t)e;
    }
}
static void maps_open(const char *name, int g) {
    char p[1100]; struct stat t; snprintf(p, sizeof p, "%s/dense/%s", pack, name); const int fd = open(p, O_RDONLY); const uint8_t *m = fd < 0 || fstat(fd, &t) ? MAP_FAILED : mmap(NULL, (size_t)t.st_size, PROT_READ, MAP_PRIVATE, fd, 0); if (fd >= 0) close(fd); if (m == MAP_FAILED) return; static float v[NAMES * WIDE];
    const uint32_t *h = (const uint32_t *)m, by = (uint32_t)lead[g]; if (h[0] == 0x54484753u) for (uint32_t i = 0; i < h[1]; i++) {
        const uint32_t from = h[2 + 4 * i]; const int8_t *w = (const int8_t *)m + ((uint64_t)h[4 + 4 * i] << 12); const float *s = (const float *)(w + NAMES * WIDE); if (from + by >= LAYERS || h[3 + 4 * i] != from + by) continue;
        for (int e = 0; e < NAMES; e++) for (int j = 0; j < WIDE; j++) v[e * WIDE + j] = s[e] * (float)w[e * WIDE + j]; router_to_8((const uint32_t *)v, (int8_t *)at_(sight8[g][from])); memcpy(sight_base[g][from], s + NAMES, NAMES * 4); look_set |= 1 << g;
    }
    munmap((void *)m, (size_t)t.st_size);
}
static int ngram_to_8(const uint16_t *x, uint8_t *code, int8_t *gain) {
    for (int i = 0; i < 25600; i += 32) for (int j = 0; j < 6144; j += 32) {
        uint32_t top = 0; for (int r = i; r < i + 32; r++) for (int c = j; c < j + 32; c++) { const uint32_t a = x[(uint64_t)r * 6144 + c] & 32767; top = a > top ? a : top; }
        int s = 0; if (top) { const uint64_t a = (uint64_t)(top >> 10 ? (top & 1023) | 1024 : top & 1023) << (top >> 10 ? (top >> 10) - 1 : 0); const int h = 63 - __builtin_clzll(a); s = h - 32 + (4 * a > 7ull << h); }
        gain[i / 32 * 192 + j / 32] = (int8_t)s;
        for (int r = i; r < i + 32; r++) for (int c = j; c < j + 32; c++) {
            const uint32_t b = x[(uint64_t)r * 6144 + c], e = b >> 10 & 31; const uint64_t a = (uint64_t)(e ? (b & 1023) | 1024 : b & 1023) << (e ? e - 1 : 0); uint32_t k = 0;
            if (a) { const int h = 63 - __builtin_clzll(a), field = h - s - 17, shift = field > 0 ? h - 3 : s + 15; if (shift > 0 && a & ((1ull << shift) - 1)) return -3; const uint64_t m = shift >= 0 ? a >> shift : a << -shift; k = (field > 0 ? 8u * (uint32_t)(field - 1) : 0) + (uint32_t)m; if (!k || k > 126) return -4; }
            code[(uint64_t)r * 6144 + c] = (uint8_t)((b >> 8 & 128) | k);
        }
    }
    return 0;
}
static MTLFunctionConstantValues *constants_of(int k) { MTLFunctionConstantValues *v = [MTLFunctionConstantValues new]; const short n = kernel_is[k].groups ?: 1; [v setConstantValue:&n type:MTLDataTypeShort atIndex:600]; const bool yes = true; [v setConstantValue:&yes type:MTLDataTypeBool atIndex:700]; [v setConstantValue:&yes type:MTLDataTypeBool atIndex:701]; return v; }
static const char *kernels_make(const char *path) {
    NSError *e = nil; NSString *s = [NSString stringWithContentsOfFile:@(path) encoding:NSUTF8StringEncoding error:&e]; if (!s) return bad("%s is missing", path);
    MTLCompileOptions *o = [MTLCompileOptions new]; o.mathMode = MTLMathModeFast;
    id<MTLLibrary> lib = [gpu newLibraryWithSource:s options:o error:&e]; if (!lib) return bad("the kernels do not compile: %s", e.localizedDescription.UTF8String);
    for (int k = 0; k < KERNELS; k++) {
        id<MTLFunction> f = [lib newFunctionWithName:@(kernel_is[k].name) constantValues:constants_of(k) error:&e];
        if (f) kernel[k] = [gpu newComputePipelineStateWithFunction:f error:&e];
        if (!kernel[k]) return bad("the kernel %s: %s", kernel_is[k].name, e.localizedDescription.UTF8String ?: "is not there");
    }
    return NULL;
}
static const char *restore_slabs(int how_many, id<MTLResidencySet> set) {
    if (kept) for (int i = 0; i < SLABS; i++) {
        const int fd = shm_open(kept_name(i), O_RDONLY, 0);
        backing_present[i] = fd >= 0 && kept_fits(fd, (size_t)SLAB * EXPERT);
        if (fd >= 0) close(fd);
        if (fd >= 0 && !backing_present[i]) shm_unlink(kept_name(i));
        if (!backing_present[i]) for (int j = 0; j < SLAB; j++) kept->lies[i * SLAB + j] = -1;
    }
    backing_starting = true;
    for (int i = 0; i < SLABS && places + SLAB <= how_many; i++) { if (!slab_made(i)) return bad("no memory for the experts"); places += SLAB; [set addAllocation:slab[i]]; }
    backing_starting = false;
    for (int p = 0; kept && p < places; p++) {
        const int32_t x = kept->lies[backing_id[p / SLAB] * SLAB + p % SLAB];
        if (x >= 0 && x < PLACES && place_of[x] < 0) {
            holds[p] = x; place_of[x] = p; lies_at(x, p);
        } else if (x != -1) persist_slot(p, -1);
    }
    /* Unmapped old objects cannot become live later with stale metadata. */
    for (int i = 0; kept && i < SLABS; i++) if (backing_present[i] && !backing_live[i]) { for (int j = 0; j < SLAB; j++) kept->lies[i * SLAB + j] = -1; shm_unlink(kept_name(i)); backing_present[i] = false; }
    return NULL;
}
static const char *experts_open(int how_many) {
#ifndef DS4_CACHE_TEST
    /* Old layout used logical indices. It cannot be interpreted by this version. */
    char old[32];
    snprintf(old, sizeof old, "/ds4-e2-%d-%d", (int)getuid(), SLABS);
    if (retire_generation(old)) for (int i = 0; i <= SLABS; i++) {
        snprintf(old, sizeof old, "/ds4-e2-%d-%d", (int)getuid(), i);
        shm_unlink(old);
    }
#else
    if (keep_wanted && getenv("DS4_CACHE_COLD")) kept_gone();
#endif
    if (!keep_wanted) kept_gone(); const double kept_ = keep_wanted ? kept_size() : 0; int fit = 0; for (int i = 0; i < 48 && (fit = places_that_fit((double)work_used / GIB + .2 + 1.9 + 4.9 - kept_)) < 1139; i++) usleep(250000);
    if (fit < 1139) { fprintf(stderr, "Not enough free memory: %d experts fit, 1,139 are the least. Close other programs first.\n", fit); _exit(77); }
    places_most = cache_limit(how_many);
    how_many = fit < places_most ? fit : places_most; if (how_many > SLAB * 56) how_many = SLAB * 56;
    MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new]; d.initialCapacity = SLABS; NSError *e = nil; id<MTLResidencySet> set = stay = [gpu newResidencySetWithDescriptor:d error:&e];
    memset(place_of, -1, sizeof place_of); memset(holds, -1, sizeof holds); for (int i = 0; i < FLYING; i++) flying[i].expert = -1;
    if (keep_wanted) {
        uint64_t pack_ = sizeof *kept;
        for (int l = 0; l < LAYERS; l++) {
            struct stat t;
            if (fstat(expert_file[l], &t)) return bad("cannot identify expert file for layer %d", l);
            // Replacing one layer can preserve both its length and whole-second mtime.
            pack_ = pack_ * 1099511628211ull + t.st_ino;
            pack_ = pack_ * 1099511628211ull + (uint64_t)t.st_size * 31 + (uint64_t)t.st_mtime;
            pack_ = pack_ * 1099511628211ull + t.st_mtimespec.tv_nsec;
        }
        kept = kept_room(SLABS, sizeof *kept);
        if (!kept) return bad("cannot open persistent expert cache metadata");
        if (kept->pack != pack_) {
            memset(kept->lies, -1, sizeof kept->lies);
            __atomic_store_n(&kept->pack, pack_, __ATOMIC_RELEASE);
        }
        kept_watch();
    }
    const char *failure = restore_slabs(how_many, set);
    if (failure) return failure;
    if (cache_trace) {
        fprintf(stderr, "cache start remap=%u compact=%u budgets=%u/%u/%u\n", policy.remap, policy.compact,
                policy.moderate, policy.high, policy.critical);
        cache_stats();
    }
#ifdef DS4_CACHE_TEST
    check_cache(getenv("DS4_CACHE_VERIFY") != NULL);
#endif
    [set commit]; [set requestResidency]; [line_up addResidencySet:set]; box_ticket = 1; open_layer = LAYERS;
    return NULL;
}

static uint64_t ngram_at[NGRAMS];

enum { GRAM_GROUPS = NGRAM_COLUMNS / 8, GRAM_SLOTS = 2 * GRAM_ROWS };
static uint16_t gram_slot[NGRAMS][GRAM_GROUPS][GRAM_SLOTS];
static uint64_t gram_tag[NGRAMS][GRAM_GROUPS][GRAM_ROWS], gram_column[NGRAMS][NGRAM_COLUMNS];
static void grams(const int *w, int n, int from, int to, int row) {
    uint32_t id[4]; bool gone = false; for (int j = 0; j < 4; j++) { gone |= n < j || (pictures && picture_of(n - j) >= 0); id[j] = gone ? ngram_blank : ngram_word[w[n - j]]; }
    for (int g = from; g < to; g++) {
        uint64_t h = id[0] * ngram_mult[g][0];
        uint8_t *base = (uint8_t *)at_(ngram_raw[g]);
        for (int q = 0; q < GRAM_GROUPS; q++) {
            h ^= id[q + 1] * ngram_mult[g][q + 1];
            uint16_t *slot = &gram_slot[g][q][(h ^ (h >> 32)) & (GRAM_SLOTS - 1)];
            const int src = *slot - 1;
            const bool hit = src >= 0 && gram_tag[g][q][src] == h;
            if (hit && row < 0) continue;
            if (hit) {
                if (src != row) memcpy(base + (row * NGRAM_COLUMNS + q * 8) * NGRAM_ROW,
                                       base + (src * NGRAM_COLUMNS + q * 8) * NGRAM_ROW, 8 * NGRAM_ROW);
            } else for (int c = 8 * q; c < 8 * (q + 1); c++) {
                const off_t off = (off_t)(gram_column[g][c] + (h % ngram_prime[g][c]) * NGRAM_ROW);
                if (row < 0) { struct radvisory a = {off, NGRAM_ROW}; fcntl(ngram_file, F_RDADVISE, &a); }
                else if (pread(ngram_file, base + (row * NGRAM_COLUMNS + c) * NGRAM_ROW, NGRAM_ROW, off) != NGRAM_ROW) die("the n-gram memory cannot be read");
            }
            if (row >= 0) { gram_tag[g][q][row] = h; *slot = (uint16_t)(row + 1); }
        }
    }
}
static void ngram_ask(const int *w,int n,int from,int to) { grams(w,n,from,to,-1); }
static void ngram_row(const int *w,int n,int g,int row) { grams(w,n,g,g+1,row); }
static void ngram_opened(int g, int row, int k) { K(NGRAM_OPEN); B(0, ngram_raw[g], (uint64_t)row * NGRAM_COLUMNS * NGRAM_ROW); B(1, ngram_in, (uint64_t)g * TILE * 6144 * 4); E(NGRAM_COLUMNS * 8, (uint64_t)k, 1, 192); }
static const char *draft_open(void) {
    char path[1200]; const uint64_t one = 2 * D_GATE + D_DOWN; int all = 0, got = 0; uint8_t h[2][60]; int fd[2]; FILE *f;
    const uint64_t t = TILE; d_state = room(GUESSES * STATE * 4); d_flat = room(GUESSES * STATE * 4); d_three = room(t * 3 * WIDE * 4); d_quarter = room(16); d_split_a = room(GUESSES * 96); d_split_b = room(GUESSES * 96); d_streams[0] = room(GUESSES * STATE * 4); d_streams[1] = room(GUESSES * STATE * 4);
    d_bias = room(3 * D_NAMES * 4); for (int i = 0; i < 3; i++) { d_mid[i] = room(3 * GUESSES * INNER * 4); d_gate_bank[i] = room(D_NAMES * 8); d_up_bank[i] = room(D_NAMES * 8); d_down_bank[i] = room(D_NAMES * 8); }
    d_order = room(4 * 3 * GUESSES); d_odds = room((uint64_t)GUESSES * WORDS * 4);
    for (uint32_t i = 0; i < 3 * GUESSES; i++) at_(d_order)[i] = i; for (int i = 0; i < 4; i++) ((float *)at_(d_quarter))[i] = .25f;
    for (int r = 1; r < GUESSES; r++) { float *to = (float *)at_(d_state) + r * STATE; for (int i = 0; i < STATE; i++) to[i] = (float)embedding[(uint64_t)BLANK * WIDE + (uint64_t)(i % WIDE)]; }
    snprintf(path, sizeof path, "%s/draft/short_32k.txt", pack); if (!(f = fopen(path, "r"))) return bad("%s is missing", path);
    while (got < SHORT && fscanf(f, "%d", &short_word[got]) == 1) got++; fclose(f); if (got != SHORT) return bad("%s is cut short", path);
    memset(in_short, 0, sizeof in_short); for (short_n = 0; short_n < SHORT; short_n++) in_short[short_word[short_n]] = 1;
    next_word = (const uint16_t *)(file[FOLLOWERS].at + 24); pair_left = file[PAIRS].at + 599949312; pair_right = file[PAIRS].at + 635125760; for (int i = 0; i < 100; i++) ((float *)counted)[2 * i + 1] = 100, ((float *)counted)[2 * i] = 100 * ((const float *)first_count)[i];
    for (int i = 0; i < 2; i++) { snprintf(path, sizeof path, "%s/draft/%s", pack, i ? "down_fir.bin" : "gateup_fir.bin"); fd[i] = open(path, O_RDONLY); if (fd[i] < 0 || pread(fd[i], h[i], 60, 0) != 60 || memcmp(h[i], i ? "DF32" : "DF64", 4)) return bad("%s is missing", path); }
    snprintf(path, sizeof path, "%s/draft/bank192.txt", pack); if (!(f = fopen(path, "r"))) return bad("%s is missing", path);
    for (int s = 0; s < 3; s++) { char l[2048], *p = l, *q; if (fgets(l, sizeof l, f)) for (long e; e = strtol(p, &q, 10), q != p && d_bank_n[s] < D_NAMES; p = q) { d_bank[s][d_bank_n[s]++] = (int)e; all++; } } fclose(f);
    d_experts = [gpu newBufferWithLength:one * (uint64_t)all options:MTLResourceStorageModeShared]; if (!d_experts) return bad("no memory for the draft model");
    uint8_t *to = d_experts.contents; uint64_t there = d_experts.gpuAddress;
    for (int s = 0; s < 3; s++) {
        uint64_t up, down; memcpy(&up, h[0] + 36 + 8 * s, 8); memcpy(&down, h[1] + 36 + 8 * s, 8); float *bias = (float *)at_(d_bias) + s * D_NAMES; for (int e = 0; e < D_NAMES; e++) bias[e] = -1e30f;
        for (int i = 0; i < d_bank_n[s]; i++, to += one, there += one) {
            const uint64_t e = (uint64_t)d_bank[s][i]; bias[e] = ((float *)at_(d_router_bias[s]))[e];
            if (pread(fd[0], to, D_GATE, (off_t)(up + e * D_GATE)) != D_GATE || pread(fd[0], to + D_GATE, D_GATE, (off_t)(up + (D_NAMES + e) * D_GATE)) != D_GATE || pread(fd[1], to + 2 * D_GATE, D_DOWN, (off_t)(down + e * D_DOWN)) != D_DOWN) return bad("the draft model cannot be read");
            ((uint64_t *)at_(d_gate_bank[s]))[e] = there; ((uint64_t *)at_(d_up_bank[s]))[e] = there + D_GATE; ((uint64_t *)at_(d_down_bank[s]))[e] = there + 2 * D_GATE;
        }
    }
    close(fd[0]); close(fd[1]); [(id<MTLResidencySet>)stay addAllocation:d_experts]; [(id<MTLResidencySet>)stay commit]; d_on = true; return NULL;
}
static const char *engine_start(const char *model, const char *kernels, int longest, int how_many) {
    for(int i=0;i<GUESSES;i++)was_drawn_from[i]=(cut){offer_id[i],offer_p[i]};
    const char *wrong; uint8_t h[80]; one_engine();
    if ((wrong = files_open(model)) || (wrong = kernels_make(kernels)) || (wrong = lay_memory(longest)) || (tiles_lay(), 0) || (wrong = experts_open(how_many)) || (wrong = draft_open())) return wrong; maps_open("sight_4.bin", 0); maps_open("sight_2.bin", 1); { char p[1100]; struct stat t; snprintf(p, sizeof p, "%s/dense/sight_first.bin", pack); const int fd = open(p, O_RDONLY); void *m = fd < 0 || fstat(fd, &t) || t.st_size != WORDS * 72 ? MAP_FAILED : mmap(NULL, (size_t)t.st_size, PROT_READ, MAP_PRIVATE, fd, 0); if (fd >= 0) close(fd); if (m != MAP_FAILED) sight_first = m; }
    if (pread(ngram_file, h, 80, 0) != 80 || memcmp(h, "EIQ4", 4)) return bad("engram_iq4nl.bin is not the n-gram memory of this pack");
    memset(gram_slot, 0, sizeof gram_slot); gram_cursor = 0;
    for (int g = 0; g < NGRAMS; g++) {
        memcpy(&ngram_at[g], h + 32 + 32 * g, 8);
        uint64_t off = ngram_at[g];
        for (int c = 0; c < NGRAM_COLUMNS; c++) { gram_column[g][c] = off; off += ngram_prime[g][c] * NGRAM_ROW; }
        const int e = ngram_to_8(ngram_kv[g], (uint8_t *)at_(ngram8[g]), (int8_t *)at_(ngram8[g]) + 157286400); if (e) return bad("the n-gram projection does not fit eight bits (%d)", e); }
    for (int l = 0; l < LAYERS; l++) {
        const uint32_t *w = router_from[l]; uint16_t *to = (uint16_t *)at_(router[l]); float *size = (float *)at_(sizes[l]); for (int i = 0; i < 4 * WIDE; i++) size[i] = i < 3 * WIDE;
        if (taught) {
            static float changed[NAMES * WIDE]; const uint8_t *t = file[TAUGHT].at + (uint64_t)l * (file[TAUGHT].bytes / LAYERS); const __fp16 *an = (const __fp16 *)t, *step = an + 2 * WIDE; const int8_t *q = (const int8_t *)(step + NAMES);
            for (int h = 0; h < 2; h++) { float *n = (float *)at_(h ? ffn_norm[l] : attn_norm[l]); for (int i = 0; i < WIDE; i++) n[i] += (float)an[h * WIDE + i] * fabsf(n[i]); }
            for (int e = 0; e < NAMES; e++) { const float *from = (const float *)w + e * WIDE; float all = 0; vDSP_svesq(from, 1, &all, WIDE); const float by = (float)step[e] * sqrtf(all / WIDE); for (int i = 0; i < WIDE; i++) changed[e * WIDE + i] = from[i] + by * q[e * WIDE + i]; }
            if (l > 5) memcpy(at_(directions[l]), q + NAMES * WIDE, 215808 * 4); w = (const uint32_t *)changed;
            const __fp16 *more = (const __fp16 *)(q + NAMES * WIDE + 215808 * 4); if (file[TAUGHT].bytes / LAYERS >= (uint64_t)((const uint8_t *)more - t) + 34304) {
                float *a = (float *)at_(query_norm[l]), *b = (float *)at_(keyval_norm[l]); for (int i = 0; i < QUERY; i++) a[i] += (float)more[i] * fabsf(a[i]); for (int i = 0; i < KEYVALUE; i++) b[i] += (float)more[QUERY + i] * fabsf(b[i]); for (int i = 0; i < 3 * WIDE; i++) size[i] += (float)more[QUERY + KEYVALUE + i]; }
            if (file[TAUGHT].bytes / LAYERS >= (uint64_t)((const uint8_t *)more - t) + 34304 + 2 * WIDE) for (int i = 0; i < WIDE; i++) size[3 * WIDE + i] = (float)more[QUERY + KEYVALUE + 3 * WIDE + i];
        }
        router_to_8(w, (int8_t *)at_(router8[l])); for (int i = 0; i < NAMES * WIDE; i++) to[i] = (uint16_t)((w[i] + 0x7fff + (w[i] >> 16 & 1)) >> 16); }
    static const uint32_t near_[32] = {0x3f800000, 0x3f3ff911, 0x3f0ff59a, 0x3ed7e89b, 0x3ea1e89b, 0x3e72d423, 0x3e361887, 0x3e088d77, 0x3dcccccd, 0x3d99940d, 0x3d6655c2, 0x3d2cba15, 0x3d0186e3, 0x3cc2434f, 0x3c91ad39, 0x3c5a7bf2, 0x3c23d70a, 0x3bf5b9b0, 0x3bb8449c, 0x3b8a2e77, 0x3b4f3e38, 0x3b1b690d, 0x3ae91528, 0x3aaec98e, 0x3a83126f, 0x3a44948c, 0x3a136a16, 0x39dd1725, 0x39a5cb60, 0x3978a815, 0x393a7753, 0x390bd472},
        far_[32] = {0x3f800000, 0x3f300a3a, 0x3ef21c1f, 0x3ea67d01, 0x3e64f92e, 0x3e1d7475, 0x3dd88cb4, 0x3d94e963, 0x3d4ccccd, 0x3d0cd4fb, 0x3cc1b019, 0x3c8530ce, 0x3c372dbf, 0x3bfbed88, 0x3bad3d5e, 0x3b6e4237, 0x3b147ae1, 0x3ab714e0, 0x3a5ebdb6, 0x3a0530ce, 0x399bb3af, 0x39305978, 0x38be904d, 0x383e9b5f, 0x37a3d70c, 0x36b443d0, 0x3677eba6, 0x362a7be8, 0x35ea77ff, 0x35a13bdc, 0x355dbf30, 0x35187c4d};
    atexit(let_go); for (int i = 0; i < 4; i++) { const int s = (int[]){SIGHUP, SIGTERM, SIGINT, SIGQUIT}[i]; struct sigaction was; if (!sigaction(s, NULL, &was) && was.sa_handler == SIG_DFL) signal(s, leaves); }
    thread_time_constraint_policy_data_t punctual = {24000, 12000, 24000, true}; thread_policy_set(pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY, (thread_policy_t)&punctual, THREAD_TIME_CONSTRAINT_POLICY_COUNT);
    for (int i = 0; i < WORDS; i++) { size_t n; char *s = ds4_token_text(NULL, i, &n); size_t j = 0; while (j < n && isspace((uint8_t)s[j])) j++; is_blank[i] = n && j == n; ends_line[i] = n && s[n - 1] == '\n'; const uint8_t *u = (const uint8_t *)s; starts_digit[i] = n && isdigit(u[0]); starts_letter[i] = n && (isalpha(u[0]) || (u[0] >= 0xC3 && u[0] <= 0xD4)); starts_bare[i] = n && !isspace(u[0]); has_letter[i] = false; for (size_t k = 0; k < n; k++) has_letter[i] |= isalpha(u[k]) || u[k] >= 128; ends_open[i] = n && (isalpha(u[n - 1]) || u[n - 1] == '_' || u[n - 1] == '\'' || (n > 1 && u[n - 2] >= 0xC3 && u[n - 2] <= 0xD4) || (n > 2 && !memcmp(u + n - 3, "\xe2\x80\x99", 3))); free(s); }
    for (int i = 0; i < 256; i++) fading[i] = expf(-(float)i / 30); for (int i = 0; i < LAYERS * NAMES; i++) dear[i] = 1, first_ones[i] = (uint16_t)i;
    snprintf(fault, sizeof fault, "%s/name_price4.f32", pack); FILE *f = fopen(fault, "rb"); if (f) { if (fread(dear, 4, LAYERS * NAMES, f) != LAYERS * NAMES) return bad("name_price4.f32 is cut short"); fclose(f); }
    snprintf(fault, sizeof fault, "%s/taught/habit.f32", pack); f = fopen(fault, "rb"); if (!f || fread(habit, 4, LAYERS * NAMES, f) != LAYERS * NAMES) return bad("%s is missing", fault); fclose(f);
    first_n = LAYERS * NAMES; qsort_b(first_ones, first_n, 2, ^(const void *a, const void *b) { const float x = habit[*(const uint16_t *)a], y = habit[*(const uint16_t *)b]; return x < y ? 1 : x > y ? -1 : 0; });
    memcpy(speed_near, near_, 128); memcpy(speed_far, far_, 128);
    work = [gpu newBufferWithBytesNoCopy:work_at length:(work_used + 16383) / 16384 * 16384 options:MTLResourceStorageModeShared deallocator:nil]; if (!work) return bad("no memory for the work of the GPU");
    begin();
    ds4_spare = spare;
    return NULL;
}

static int cut_n;
static void rows_in(int k) {
    for (int r = 0; r < k; r++) {
        now_talk = row_talk[r]; const int w = history[row_at[r]]; const __fp16 *e = embedding + (uint64_t)w * WIDE; float *to = (float *)at_(streams[0]) + (uint64_t)r * STATE;
        for (int i = 0; i < WIDE; i++) to[i] = (float)e[i]; for (int s = 1; s < STREAMS; s++) memcpy(to + s * WIDE, to, WIDE * 4);
        at_(words_of_rows)[r] = (uint32_t)w;
    }
}
static int gram_next = -1, gram_asked = -1;
static talk *gram_of;
static void ngrams_in(int k) {
    gram_base = gram_cursor + k > GRAM_ROWS ? 0 : gram_cursor;
    gram_cursor = gram_base + ((k + 1) & ~1);
    EACH for (int r = 0; r < ITS_K - filling; r++) if (ITS_AT + r != gram_asked || now_talk != gram_of) ngram_ask(history, ITS_AT + r, 0, NGRAMS), hear(); gram_asked = -1;
    for (int g = 0; g < NGRAMS; g++) EACH { for (int r = 0; r < ITS_K; r++) ngram_row(history, ITS_AT + (filling ? 0 : r), g, gram_base + whose[j_].row + r); hear(); }
}
static void odds_out(place from, place split, int k) {
    static const struct { int k; uint32_t groups, r1, tg; } by[7] = {[2] = {K2_WORDS, 16160, 8, 1024}, [3] = {K3_WORDS, 16160, 8, 1024}, [4] = {K4_WORDS, 32320, 4, 512}, [5] = {K5_WORDS, 32320, 4, 512}, [6] = {K6_WORDS, 32320, 4, 512}};
    const uint32_t q[22] = {WIDE, 0, STREAMS, 0, (uint32_t)k, 0, 4, 0, 20480, 0, 81920, 0, 4, 0, 96, 0, 4, 0, 20480};
    K(MIX_DOWN); C(0, q, 88); B(1, from, 0); B(2, split, 0); B(3, next_x, 0); G(5 * (uint64_t)k, 1, 1, 256, 1, 1);
    norm(next_x, WIDE, last_norm, normed, half, false, k, 1024); halves(normed, half, 1280, (uint32_t)k);
    matrix(by[k].k, WIDE, WORDS, output, half, out_odds, k, by[k].r1, by[k].tg, by[k].groups, 32, 2);
}
static void finish_run(void) {
    id<MTLCommandBuffer> last = run; post(); if (gram_next >= 0) ngram_ask(history, gram_asked = gram_next, 0, NGRAMS), gram_of = now_talk, gram_next = -1; while (last.status < MTLCommandBufferStatusCompleted) if (!hear()) rest();
    learn(clock_ms());
    if (last.status == MTLCommandBufferStatusError) die("the GPU: %s", last.error.localizedDescription.UTF8String);
    for (gpu_ms = 0; ran_n; ) { ran_n--; gpu_ms += 1e3 * (ran[ran_n].GPUEndTime - ran[ran_n].GPUStartTime); ran[ran_n] = nil; }
}
static int power = 100;
static void breathe(double since) { if (power < 100) usleep((useconds_t)(1e3 * (clock_ms() - since) * (100 - power) / power)); }
static void rows_pass(void) {
    talk *const was = now_talk; const int k = whose[whose_n - 1].row + whose[whose_n - 1].k; const double begun = clock_ms(); memory_look(-1);
    if (__atomic_load_n(at_(flag), __ATOMIC_ACQUIRE) != flag_said) die("lost");
    rows_in(k); now_talk = was; run_of = open_rows = k; heard_at = clock_ms(); slept = false; open_layer = 0; open_missing = 0; pass(k, box_ticket); odds_out(streams[0], split_ffn, k); if (d_on) EACH draft_learns(ITS_AT, ITS_K < 2 ? 2 : ITS_K, whose[j_].row); now_talk = was; finish_run(); breathe(begun);
}
static void one_pass(int at, int k) { filling = k == 1; whose_n = 0; rows_of(at, k < 2 ? 2 : k); rows_pass(); filling = 0; }

enum { BAD = 1, ASKED = 2, GONE = 4, GOES_ROUND = 8 };
static bool ends_line[WORDS]; static uint64_t circles_held, circles_left; static bool circles_on = true;
static uint32_t of_sixteen(int at) { uint32_t h = 2166136261u; for (int i = at - 15; i <= at; i++) h = (h ^ (uint32_t)history[i]) * 16777619u; return h >> 14; }
static double all_others(const float *z, int w) { static float e[WORDS]; const float t = -z[w]; float s = 0; int n = WORDS; vDSP_vsadd(z, 1, &t, e, 1, WORDS); vvexpf(e, e, &n); e[w] = 0; vDSP_sve(e, 1, &s, WORDS); return s; }
static void circles_back(int from) {
    for (int t = 0; t < 2; t++) while (gone_n[t] && gone_by[t][gone_n[t] - 1] >= from) { gone_n[t]--; if (!t) copy_kind[at_(gone_list[0])[gone_n[0]]] &= ~GONE; }
}
static void sent_away(int t, int place_, int by) { at_(gone_list[t])[gone_n[t]] = (uint32_t)place_; gone_by[t][gone_n[t]++] = by; }

static double short_leave(int at, int start, double leave, bool save) {
    int m = 0; while (m < 4 && !(small[m].start == start && small[m].last == history[at - 1])) m++;
    if (m < 4) leave = fmax(leave, small[m].leave);
    if (save) { if (m == 4) m = small_n++ & 3; small[m] = (typeof(small[0])){start, history[at - 1], leave}; }
    return leave;
}
static void mark_lap(int last, int lag) {
    for (int i = last; i > last - lag && i > 0 && !(copy_kind[i] & GOES_ROUND); i--) copy_kind[i] |= GOES_ROUND;
}
static void record_cost(int at, float cost) {
    const int w = history[at], i_ = at & 63;

    int *dst=now_talk->recent_pos[at&63], used=1;
    dst[0]=at+1;
    if(at) {
        const int *prev=now_talk->recent_pos[(at-1)&63];
        for(int j=0;j<5 && used<5 && prev[j];j++) if(history[prev[j]-1]!=w) dst[used++]=prev[j];
    }
    if(used<5) dst[used]=0;
    word_was[i_] = word_last[w]; plain_word[i_] = saved_leave[at]>=0 && !(evidence[at] & 0x7fffffffu);
    if (saved_leave[at]<0) own_since=at+1;
    if (evidence[at] & 0x7fffffffu) short_leave(at, (int)(evidence[at] & 0x7fffffffu) - 1, saved_leave[at], true);
    word_last[w] = at + 1; nats[at] = cost; nats_before[at + 1] = nats_before[at] + cost; copy_kind[at] = 0; source[at] = -1; chain[at] = at + 1; new_until[at + 1] = new_until[at] + 1; if (at < 15) return;
    const uint32_t h = of_sixteen(at); const int q = last16[h] - 1, goes_on = at > 15 && source[at - 1] >= 0 && history[source[at - 1] + 1] == w ? source[at - 1] + 1 : -1; last_was[i_] = last16[h]; last16[h] = at + 1;
    const int b = q >= 15 && q < at && !memcmp(history + q - 15, history + at - 15, 64) ? q : goes_on; if (b < 0) return; plain_word[i_] = false;
    const bool on = b > 15 && history[b - 16] == history[at - 16]; const int lag = at - b, first = lag > 16 ? lag : 16; int from = at - 15; if (on && b == goes_on && chain[at - 1] < at) from = chain[at - 1]; else while (from > lag && history[from - 1] == history[from - 1 - lag]) from--;
    chain[at] = from; source[at] = b; const int run = at + 1 - from;
    for (int j = at - 15; j <= at; j++) { if (source[j] < 0 && j >= lag) source[j] = j - lag; new_until[j + 1] = new_until[j] + (source[j] < 0); }
    if (own_since > at) return;
    if ((copy_kind[b] | (on ? copy_kind[at - 1] : 0)) & ASKED) { copy_kind[at] = ASKED; return; }
    if (run == 2 * first && nats_before[at + 1] - nats_before[from + lag] < .02) { circles_back(from); for (int j = from; j < at; j++) copy_kind[j] = 0; copy_kind[at] = ASKED; return; }
    if (run != 2 * first && nats_before[at + 1] - nats_before[at - 15] <= .05 && !((copy_kind[b] | (on ? copy_kind[at - 1] : 0)) & BAD)) return;
    copy_kind[at] = BAD; if (!circles_on || 4 * (new_until[at + 1] - new_until[b + 1]) > lag) return;
    for (int q = b; q >= own_since && !(copy_kind[q] & GONE); q = source[q]) { copy_kind[q] |= GONE; sent_away(0, q, at); if (copy_kind[q ^ 1] & GONE) sent_away(1, q >> 1, at); }
}
static void word_noted(int at, const float *z) {
    const int w = history[at]; float cost = 0; if (z && word_last[w] && (word_last[w] > own_since || at + 1 - word_last[w] < 2048)) { const double o = all_others(z, w); cost = o < 1e13 ? (float)log1p(o) : 30; }
    evidence[at] = 0; saved_leave[at]=z ? 0 : -1;
    if (pending_at == at && z) { evidence[at] = pending_start + 1; saved_leave[at] = pending_leave; }
    pending_at = -1; record_cost(at, cost);
}
static void reset_listings(int n);
static void prefix_only(int n) {
    if(!n||n<own_from)reset_listings(n);
    draft_cut(n); own_since=0;
    pending_at = -1; memset(small, 0, sizeof small); small_n = 0;
    memset(last16, 0, sizeof last16); memset(word_last, 0, sizeof word_last);
    gone_n[0] = gone_n[1] = 0; lag_held = list_hold = 0; window_now = WINDOW;
    if (own_from > n) own_from = n;
    for (int i = 0; i < n; i++) {
        record_cost(i, nats[i]);
        if (evidence[i] >> 31) mark_lap(i, i - source[i]);
    }
}
static void words_back(int from, int n) {
    bool plain = from - n <= 48 && n > 16 && n >= own_from; for (int i = n; i < from && plain; i++) plain = plain_word[i & 63]; if (!plain) { prefix_only(n); return; }
    for (int i = from - 1; i >= n; i--) word_last[history[i]] = word_was[i & 63], last16[of_sixteen(i)] = last_was[i & 63];
    draft_cut(n); pending_at = -1; lag_held = 0; list_hold = 0; window_now = WINDOW;
}
static void lines_alike(int last) {
    static int line[512]; int n = last + 1, b = n, k = 0; list_hold = 0; if (n < 192 || nats_before[n] - nats_before[n - 128] >= .1) return;
    while (b > 1 && n - b <= 64 && !ends_line[history[b - 1]]) b--; if (n - b > 64) return;
    for (int e = b; k < 512;) {
        int a = e - 1; while (a > 1 && e - a <= 64 && !ends_line[history[a - 1]]) a--; if (a < 2 || e - a > 64) break; line[k++] = a; e = a; if (k < 2) continue;
        const int z = line[k - 2], end = k > 2 ? line[k - 3] : b; int same = 0; for (int i = a; i < z; i++) for (int j = z; j < end; j++) if (history[i] == history[j]) { same++; break; }
        if (history[a] != history[z] || 2 * same < (z - a > end - z ? z - a : end - z)) { k--; break; }
    }
    if (k < 6 || (n > b && history[b] != history[line[0]]) || (source[last] >= 0 && source[last] < line[k - 1])) return;
    double mean = 0; int c = 0; for (int i = k > 9 ? k - 9 : 0; i + 1 < k; i++, c++) mean += fmin(.9, 1 - exp(-nats[line[i]])); mean /= c; if (mean < .02) return;
    list_hold = fmin(.9, 1 - pow(1 - mean, k >= 48 ? 8 : k / 6)); list_go = history[line[0]];
}
static void look_for_circles(int last) {
    lag_held = 0; window_now = WINDOW; list_hold = 0; if (!circles_on) return; lines_alike(last); const int b = source[last], lag = last - b, run = lag > 16 ? lag : 16; if (b < 0 || copy_kind[last] & ASKED) return;
    if (copy_kind[b] & GOES_ROUND || (copy_kind[last] & BAD && last - chain[last] >= 2 * run && last + 1 > 2 * lag)) { lag_held = lag; evidence[last] |= 1u << 31; mark_lap(last, lag); }
    if (lag >= WINDOW || last + 1 < run + lag || !(copy_kind[last] & BAD)) return;
    if (memcmp(history + last + 1 - run, history + last + 1 - run - lag, 4 * (size_t)run)) { int bad = 0; for (int i = last > 63 ? last - 63 : 0; i <= last; i++) bad += copy_kind[i] & BAD; if (bad < 56) return; }
    window_now = lag;
}
static bool one_of(const int *kind, int k, int w) { for (int j = 0; j < k; j++) if (kind[j] == w) return true; return false; }
static void held_open(cut *c, const float *z, const int *kind, int k, double hold) {
    double in = 0, out = 0; for (int i = 0; i < c->n; i++) if (one_of(kind, k, c->id[i])) in += c->p[i]; else out += c->p[i]; if (out >= hold * (in + out)) return;
    if (out > 0) { for (int i = 0; i < c->n; i++) c->p[i] *= (float)(one_of(kind, k, c->id[i]) ? (1 - hold) / in : hold / out); circles_held++; return; }
    double stay = 0, sum = 0; int n = 0; float best = -INFINITY; for (int i = 0; i < c->n; i++) if (one_of(kind, k, c->id[i])) c->id[n] = c->id[i], stay += c->p[n++] = c->p[i];
    for (int i = 0; i < n; i++) c->p[i] *= (float)((1 - hold) / stay); for (int i = 0; i < WORDS; i++) if (z[i] > best && !one_of(kind, k, i)) best = z[i]; const int from = n;
    for (int i = 0; i < WORDS && n < WORDS; i++) if (z[i] >= best - 1.609f && !one_of(kind, k, i)) c->id[n] = i, sum += c->p[n++] = expf(z[i] - best); for (int i = from; i < n; i++) c->p[i] *= (float)(hold / sum); c->n = n; circles_held++;
}
static void circle_held(int at, const float *z, cut *c) {
    if (!(temperature > 0) || !circles_on) return; const int go = c->id[0]; double hold = 0; int kind[4], k = 0, i = at - 1;
    if(at>own_from) {
        const int *last=now_talk->recent_pos[(at-1)&63];
        while(k<4 && last[k]>own_from) { kind[k]=history[last[k]-1]; k++; }
        i=(k==4 && last[4]>own_from ? last[4] : own_from)-1;
    }
    if (at - i > 24 && one_of(kind, k, go)) {
        double all = 1 + all_others(z, go), stay = 0; for (int j = 0; j < k; j++) stay += exp(z[kind[j]] - z[go]); double leave = fmax(0, all - stay) / all; pending_at = at; pending_start = i + 1; pending_leave = leave;
        leave = short_leave(at, pending_start, leave, false); if (leave > 0) held_open(c, z, kind, k, leave); return;
    }
    if (lag_held && at > lag_held && history[at - lag_held] == go) { int n = 0; float u = 0; for (int q = at - lag_held; source[q] >= 0 && n < 255; q = source[q], n++) u = fmaxf(u, 1 - expf(-nats[q])); hold = 1 - pow(1 - fmin(.9, u), n < 8 ? n : 8); }
    if (list_hold > hold && go == list_go && ends_line[history[at - 1]]) hold = list_hold; if (!(hold > 0)) return; const double o = all_others(z, go); held_open(c, z, &go, 1, fmin(.9, fmax(hold, o / (1 + o))));
}
static const float *shyly(const float *z, int at, int r) {
    if (shy == 0) return z; memcpy(draw_scores, z, sizeof draw_scores); for (int i = 0; i < shown_n; i++) draw_scores[shown_all[i]] -= shy;
    for (int i = 0; i <= r; i++) { const int w = history[at + i]; bool twice = shown[w]; for (int j = 0; j < i && !twice; j++) twice = history[at + j] == w; if (!twice) draw_scores[w] -= shy; } return draw_scores;
}

static float row_price = .65f, stands_from; static bool stands_coin, loose_now; static uint64_t rounds, guessed, stood; static double ms_draft, ms_draw, ms_check;
static void word_into(int w, float *to) { const __fp16 *e = embedding + (uint64_t)w * WIDE; for (int i = 0; i < WIDE; i++) to[i] = (float)e[i]; for (int s = 1; s < STREAMS; s++) memcpy(to + s * WIDE, to, WIDE * 4); }
static void row_into(int at, float *to) { const int i = pictures ? picture_of(at) : -1; if (i < 0 || !picture[i].rows) { word_into(history[at], to); return; } const float *e = picture[i].rows + (uint64_t)(at - picture[i].at) * WIDE; for (int s = 0; s < STREAMS; s++) memcpy(to + s * WIDE, e, WIDE * 4); }
static int known[LONGEST];
static int known_n;
static int what_is_written(int at) {
    for (; at >= 0; at--) { const int w = history[at]; if (w == THINK) return 1; if (w == THOUGHT || w == ASSISTANT || w == USER) return 2; if (w == DSML) return 0; } return 2;
}

static int thought_block = 5, call_block = GUESSES;
static uint64_t given_back, asked_again;
static float copy_broke[3] = {1, 1, 1}, copy_stood[3] = {15, 63, 420}, wide_ms = 600;
static bool copies_on = true; static float wide_worth = .5f; static uint64_t copy_rounds, copy_words, wide_rounds, wide_words; static double wide_took;
static void wide_rows(int at, int n); static place c_streams, c_splits;

static char bare_line[8192], bare_text[1 << 18];
static uint32_t of_eight(const int *end) { uint32_t h = 0; for (int i = -EIGHT; i < 0; i++) h = h * 65599u + (uint32_t)end[i] + 1u; h ^= h >> 16; h *= 0x9E3779B1u; return (h ^ h >> 16) & (HEADS_B - 1); }
static void bare_closed(int size) {
    static ds4_tokens z; z.len = 0; bare_text[size] = 0; ds4_tokenize_text(NULL, bare_text, &z); if (z.len + 2 > BARE) return; if (bare_n + z.len + 2 > BARE) bare_n = 0, memset(bare_last, 0, sizeof bare_last);
    if (!bare_n) bare[bare_n++] = -1; for (int i = 0; i < z.len; i++) { if (i >= EIGHT) { const uint32_t h = of_eight(bare + bare_n); bare_before[bare_n] = bare_last[h]; bare_last[h] = bare_n; } bare[bare_n++] = z.v[i]; } bare[bare_n++] = -1;
}
static void listings_noted(int from, int to) {
    int long_ = 0, size = 0, lines = 0; long number = 0;
    for (int i = from; i <= to; i++) {
        size_t n = 1; char *z = i < to ? ds4_token_text(NULL, history[i], &n) : NULL;
        for (size_t j = 0; j < n; j++) {
            const char c = z ? z[j] : '\n'; if (c != '\n') { if (long_ < (int)sizeof bare_line) bare_line[long_++] = c; continue; }
            int a = 0, b; while (a < long_ && bare_line[a] == ' ') a++; long is = 0; for (b = a; b < long_ && b < a + 7 && isdigit((uint8_t)bare_line[b]); b++) is = 10 * is + bare_line[b] - '0';
            bool numbered = b > a; if (numbered && b < long_) { if (strchr(" \t|", bare_line[b])) b++; else if (b + 3 <= long_ && !memcmp(bare_line + b, "\xe2\x86\x92", 3)) b += 3; else numbered = false; }
            if (lines && (!numbered || is != number + 1 || size + long_ + 2 > (int)sizeof bare_text)) { if (lines > 1) bare_closed(size); lines = size = 0; }
            if (numbered) { memcpy(bare_text + size, bare_line + b, (size_t)(long_ - b)); size += long_ - b; bare_text[size++] = '\n'; lines++; number = is; } long_ = 0;
        }
        free(z);
    }
}
static void reset_listings(int n) {
    if(bare_n){memset(bare_last,0,sizeof bare_last);bare_n=0;if(n)listings_noted(0,n);}
}
static const int *bare_found(int at, int *can, int *like) {
    const int *best = NULL; int look_ = 64; if (at < 2 * EIGHT || !bare_n) return NULL;
    for (int e = bare_last[of_eight(history + at + 1)]; e >= EIGHT && look_--; e = bare_before[e]) { int k = 0; while (k < 64 && k < e && bare[e - 1 - k] == history[at - k]) k++; if (k < 10 || k <= *like) continue; int n = 0; while (n < DS4_VERIFY_CAP - 1 && e + n < bare_n && bare[e + n] >= 0) n++; if (n) best = bare + e, *can = n, *like = k; }
    return best;
}
static float wide_part(int rows) { return .3f + .7f * (float)rows / 64; }
static double copy_ends(int kind) { return copy_broke[kind] / (copy_broke[kind] + copy_stood[kind]) + 1e-4; }
static int copy_many(int most, int kind) {
    const double h = copy_ends(kind); double top = 0; int best = most; static const int say_[4] = {5, 15, 31, DS4_VERIFY_CAP - 1};
    for (int i = 0; i < 4; i++) { int k = say_[i] < most ? say_[i] : most; if (k > 5 && k < 15) break; if ((k + 1) % ROWS == 1) k--; const double ms = k <= 5 ? 22 + 12.5 * (k + 1) : wide_ms * wide_part(k + 1), got = 1 + (1 - h) * (1 - pow(1 - h, k)) / h; if (got / ms > top) top = got / ms, best = k; if (say_[i] >= most) break; }
    return best;
}
static void copy_learns(int kind, int sent, int stood_) { const double d = exp2(-(stood_ + 1) / 300.); copy_broke[kind] = (float)(copy_broke[kind] * d + (stood_ < sent)); copy_stood[kind] = (float)(copy_stood[kind] * d + stood_); copy_rounds++; copy_words += (uint64_t)stood_; }
static int judged_again(int at, int r, const cut *p, int w);
static int wide_round(int at, const int *from, int n, int kind) {
    int32_t only;float unit=1;cut one={&only,&unit,1,1}; const int rows = n + 1; const double t0 = clock_ms(); int r = 0, next = -1; bool again = false; cut *p = &answer_space; for (int i = 0; i < n; i++) history[at + 1 + i] = from[i]; wide_rows(at, rows);
    for (; next < 0; r++) {
        const int g = r % ROWS; if (!g) { odds_out((place){c_streams.b, c_streams.at + (uint64_t)r * STATE * 4}, (place){c_splits.b, c_splits.at + (uint64_t)r * 96}, rows - r < ROWS ? rows - r : ROWS); finish_run(); }
        const float *z = (const float *)at_(out_odds) + (uint64_t)g * WORDS, *y = shyly(z, at, r); y = cut_behind(y, history[at + r], p); circle_held(at + r + 1, y, p);
        if (r == n) { float x = throw_dice(); next = p->id[p->n - 1]; for (int i = 0; i < p->n; i++) if ((x -= p->p[i]) <= 0) { next = p->id[i]; break; } break; }
        const int w = history[at + r + 1]; float a = 0; for (int i = 0; i < p->n; i++) if (p->id[i] == w) a = p->p[i]; if (throw_dice() >= a) { one.id[0] = w; again = !wait_for_all && a < .05f; next = from_the_rest(p, &one); break; } word_noted(at + r + 1, z);
    }
    history[at + r + 1] = next; last_row = r % ROWS; open_rows = rows; odds_at = at + r - last_row; odds_n = last_row + 1;
    for (int i = 0; d_on && i <= r; i += ROWS) { int j = i, k = r + 1 - i < ROWS ? r + 1 - i : ROWS; if (k < 2) { if (i) j--; k = 2; } draft_learns(at + j, k, j); } finish_run();
    if (again) next = history[at + r + 1] = judged_again(at, r, p, next), last_row = 0, odds_at = at + r, odds_n = 1, open_rows = rows;
    if (lag_held && at + r + 1 > lag_held && next != history[at + r + 1 - lag_held]) circles_left++;
    copy_learns(kind, n, r); const double took = clock_ms() - t0; wide_ms += .2f * ((float)took / wide_part(rows) - wide_ms); wide_rounds++; wide_words += (uint64_t)r + 1; wide_took += took; rounds++; guessed += (uint64_t)n; stood += (uint64_t)r; ms_check += took; return r + 1;
}
static talk *at_work;
static const float *odds_rows(void) { return now_talk == at_work ? (const float *)at_(out_odds) : now_talk->odds_kept[0]; }
static int rows_again(int r, int room_left) {
    const int first = r; int next;
    for (;; r++) {
        cut *p = &answer_space; const float *z = odds_rows() + (uint64_t)r * WORDS; if (r > first) word_noted(odds_at + r, z - WORDS), asked_again++;
        z = cut_behind(shyly(z, odds_at + first, r - first), history[odds_at + r], p); circle_held(odds_at + r + 1, z, p); float x = throw_dice(); next = p->id[p->n - 1]; for (int i = 0; i < p->n; i++) if ((x -= p->p[i]) <= 0) { next = p->id[i]; break; }
        if (r + 1 == odds_n || r + 1 - first == room_left || next != history[odds_at + r + 1]) break;
    }
    history[odds_at + r + 1] = next; last_row = r; odds_n = r + 1; return r + 1 - first;
}

static uint64_t words_redone; static int32_t first_id[WORDS]; static float first_p[WORDS]; static cut first_look = {first_id, first_p}; static int held_word, again_at;
static void first_said(const cut *p, int w) { memcpy(first_id, p->id, 4 * (size_t)p->n); memcpy(first_p, p->p, 4 * (size_t)p->n); first_look.n = p->n; held_word = w; }
static bool says_again(int a, int b) {
    const char *x = word_at[a], *y = word_at[b]; uint32_t m = word_len[a], n = word_len[b]; if (is_blank[a] || !has_letter[b]) return false; const bool apart = !starts_bare[b];
    if (m > 2 && !memcmp(x, "Ġ", 2)) x += 2, m -= 2; if (n > 2 && !memcmp(y, "Ġ", 2)) y += 2, n -= 2; return m == n ? !memcmp(x, y, n) : apart ? false : n > m ? !memcmp(y, x, m) : !memcmp(x + m - n, y, n);
}
static int judged_again(int at, int r, const cut *p, int w) {
    first_said(p, w); memset(row_inside, 0, sizeof row_inside); row_inside[0] = 2; row_worth[0] = row_reach[0] = 1; row_worth[1] = 0; one_pass(at + r, 1); row_inside[0] = 0; words_redone++;
    cut *c = &answer_space; const float *z = cut_behind(shyly((const float *)at_(out_odds), at, r), history[at + r], c); circle_held(at + r + 1, z, c);
    float a = 0, b = 1; for (int i = 0; i < c->n; i++) if (c->id[i] == w) a = c->p[i]; for (int i = 0; i < first_look.n; i++) if (first_id[i] == w) b = first_p[i]; return a >= b || throw_dice() * b < a ? w : from_the_rest(c, &first_look);
}
typedef struct { int at, n, k, row, copy_n, kind, way; uint64_t dice; } set_out;
static const int *copy_at(int at, int room_left, int *many, int *kind) {
    const int *from = NULL; int can = 0, long_ = 0; *many = *kind = 0; if (!copies_on || known_n || at <= 16) return NULL;
    if (source[at] >= 0) from = history + source[at] + 1, can = at - source[at], long_ = at + 1 - chain[at]; int like = long_ < 64 ? long_ - 1 : 64; const int *b = bare_found(at, &can, &like); if (b) from = b, long_ = like; if (!from) return NULL;
    if (can > room_left - 1) can = room_left - 1; if (can >= DS4_VERIFY_CAP) can = DS4_VERIFY_CAP - 1; if (window_now < WINDOW || lag_held) can = can < 3 ? can : 3; for (int i = 0; i < can; i++) if (from[i] == EOS || from[i] == USER || from[i] == ASSISTANT) can = i;
    *kind = long_ < 24 ? 0 : long_ < 48 ? 1 : 2; if (can >= 3) *many = copy_many(can, *kind); return from;
}
static set_out round_begins(int at, int room_left, int row, int most_rows, const int *from, int copy_n, int kind, bool alone, bool careful) {
    int n = 0, after = -1; double t0 = clock_ms(), t1; float reach = 1, next_ = .6f; if (room_left > most_rows) room_left = most_rows; cut_n = 0;
    const int most = window_now < WINDOW || !alone ? 3 : way_of_writing == 1 ? thought_block : call_block; float *const worth = row_worth + row, *const reach_ = row_reach + row, *const sure = row_sure + row; cut *const drawn = was_drawn_from + row; reach_[0] = 1;
    if (copy_n) for (const float p = 1 - (float)copy_ends(kind); n < copy_n && n + 1 < room_left; n++) {
        const int w = from[n]; drawn[n].n = 1; drawn[n].id[0] = w; drawn[n].p[0] = drawn[n].most = 1; sure[n] = p; reach *= p; reach_[n + 1] = 1; history[at + n + 1] = w;
    } else
    if (at && room_left > 1) {
        word_into(history[at], (float *)at_(d_state)); run_of = 0; heard_at = clock_ms(); gram_next = at; draft_guesses(at, most); finish_run(); t1 = clock_ms(); ms_draft += t1 - t0; t0 = t1;
        for (; n < most && n + 1 < room_left; n++) { const bool held = careful && !n; const int w = held ? held_word : guess(n, at + n, &drawn[n]); if (w < 0) break; const float p = held ? .5f : stands(n, drawn[n].most); if (n && reach * p < row_price) { after = w; next_ = p; break; } sure[n] = p; reach *= p; reach_[n + 1] = fmaxf(.1f, reach); history[at + n + 1] = w; }
        t1 = clock_ms(); ms_draw += t1 - t0; t0 = t1;
    }
    const int k = n || !alone ? n + 1 : 2; for (int r = 0; r < k; r++) worth[r] = 3.2f * sqrtf(fmaxf(.01f, 1 - (r < n ? sure[r] : next_))); sure[n] = 0; if (!n && alone) history[at + 1] = 0, worth[1] = 0, reach_[1] = 1;
    for (int r = 0; r <= n; r++) { const int u = history[at + r], v = r < n ? history[at + r + 1] : after; row_inside[row + r] = inside_to > inside_from && ends_open[u] && (v < 0 ? starts_bare[u] : starts_letter[v]); }
    if (careful) row_inside[row] = 2; guessed += (uint64_t)n; return (set_out){at, n, k, row, copy_n ? n : 0, kind, way_of_writing, dice};
}
static float lacks_[ROWS];
static int round_ends(const set_out *b, const float *rows, bool alone, bool careful) {
    const int at = b->at, n = b->n, copy_n = b->copy_n; const cut *const drawn = was_drawn_from + b->row; const double t0 = clock_ms(); way_of_writing = b->way;
    int r = 0; int32_t next = -1; bool redone = false; static int32_t was[ROWS + 1]; again_at = -1; loose_now = stands_from > 0 && way_of_writing == 1 && (!stands_coin || rounds & 1);
    odds_n = 0; if (known_n) { memcpy(was, history + at + 1, 4 * (size_t)n); memcpy(history + at + 1, known + at + 1, 4 * (size_t)(n + 1)); while (r < n && was[r] == known[at + 1 + r]) r++, stood++; for (int i = 0; !copy_n && i <= r && i < n; i++) stood_so(i, drawn[i].most, i < r); ms_draw += clock_ms() - t0; return r + 1; }
    for (; r <= n; r++) {
        const cut *p = &answer_space; const float *z = rows + (uint64_t)r * WORDS; if (r) word_noted(at + r, z - WORDS); z = cut_behind(shyly(z, at, r), history[at + r], &answer_space); circle_held(at + r + 1, z, &answer_space);
        const bool held = careful && !r, straight = lag_held || list_hold > 0 || pending_at == at + r + 1 || (source[at + r] >= 0 && at + r + 1 - chain[at + r] >= 8); const float lacks = held || wait_for_all ? 0 : lacks_[b->row + r]; const cut *const q = held ? &first_look : &drawn[r]; bool strange = false; int w = held ? held_word : history[at + r + 1];
        if (r == n && !held) { float x = throw_dice(); w = p->id[p->n - 1]; for (int i = 0; i < p->n; i++) if ((x -= p->p[i]) <= 0) { w = p->id[i]; break; } next = w; }
        else {
            if (bend_by > 1 && way_of_writing == 1 && !copy_n && !held && !straight) p = bent(p, q);
            float a = 0, b_ = 1; for (int i = 0; i < p->n; i++) if (p->id[i] == w) a = p->p[i]; for (int i = 0; i < q->n; i++) if (q->id[i] == w) b_ = q->p[i]; const bool near_best = loose_now && !copy_n && !held && !straight && a >= stands_from * p->p[0] && a > 0; if (!copy_n && !held) stood_so(r, q->most, near_best ? 1 : fminf(1, a / b_));
            if (near_best || a >= b_ || throw_dice() * b_ < a) { if (r == n) next = w; }
            else strange = lacks > 1.2f && !copy_n && b_ >= .8f && a < .05f, next = w = from_the_rest(p, q);
        }
        if (strange || (lacks > .2f && says_again(history[at + r], w))) { if (alone) { first_said(p, w); again_at = r; break; } next = judged_again(at, r, p, w); redone = true; }
        if (next >= 0) break; stood++;
    }
    if (again_at >= 0) { if (copy_n) copy_learns(b->kind, copy_n, r); ms_draw += clock_ms() - t0; return r; }
    if (lag_held && at + r + 1 > lag_held && next != history[at + r + 1 - lag_held]) circles_left++;
    history[at + r + 1] = next; last_row = r; odds_at = at; odds_n = r + 1; if (redone) { last_row = 0; odds_at = at + r; odds_n = 1; open_rows = r + 2 > b->k ? r + 2 : b->k; if (now_talk != at_work) memcpy(now_talk->odds_kept[0], at_(out_odds), WORDS * 4); } if (copy_n) copy_learns(b->kind, copy_n, r); ms_draw += clock_ms() - t0; return r + 1;
}
static int round_of_words(int at, int room_left) {
  int done = 0, far_ = 0; for (bool careful = false; ; careful = true) {
    if (!careful) first_ahead(history[at]); way_of_writing = what_is_written(at); look_for_circles(at); int copy_n, kind; const int *from = copy_at(at, room_left, &copy_n, &kind); if (careful) copy_n = copy_n && *from == held_word ? copy_n < 5 ? copy_n : 5 : 0;
    if (copy_n > 5) { const int got = wide_round(at, from, copy_n, kind); open_rows += done; return done + got; }
    const double draft_was = ms_draft, stood_was = stood_ms; const set_out b = round_begins(at, room_left, 0, ROWS, from, copy_n, kind, true, careful); const double t0 = clock_ms();
    one_pass(at, b.n ? b.k : 1);
    if (back_at) back_first += clock_ms() - back_at, back_at = 0; memset(row_inside, 0, sizeof row_inside); memcpy(lacks_, row_lacks, sizeof lacks_); const double t1 = clock_ms(); ms_check += t1 - t0; rounds++;
    const int got = round_ends(&b, (const float *)at_(out_odds), true, careful); if (done + b.k > far_) far_ = done + b.k;
    if (again_at < 0) { open_rows = done + open_rows > far_ ? done + open_rows : far_; return done + got; }
    done += again_at; at += again_at; room_left -= again_at; words_redone++;
  }
}

enum { ROWS_T = 256, HALF_T = 128, SLICE = 64, STRETCH = 2048, PAIRS_T = 6 * ROWS_T, XT = 6144 * SLICE * 2, PT = 2304 * 8 * SLICE * 4, SPLIT_ = 96 };

enum { T_ONE=0, T_TWO=NAMES, T_FOUR=3*NAMES, T_LIVE=T_FOUR+PAIRS_T+NAMES,
       T_PACKETS=T_LIVE+PAIRS_T, T_CLASS=(T_PACKETS+10*((PAIRS_T+7*NAMES)/8)+63)&~63, T_WORDS=2*T_CLASS };
static uint32_t pairs_[PAIRS_T], gates_[2][3], used_[2], packets_[2];
static int t_begin[NAMES+1];
static place c_chosen, t_turned, t_parts, t_pool[2], t_lists, t_next_ids, t_next_weights, t_next_odds;
static place set_of[2][7];
static const int *ng_text; static int ng_at[2], ng_n[2], ng_asked[2][NGRAMS], ng_have[2][NGRAMS], ng_now;
static bool wide_now;
static uint32_t late_flag;
static uint32_t tile_flag;
static place staging;
static void tiles_lay(void) {
    staging=room(sizeof mark[MARKS-1].span + sizeof mark[MARKS-1].pool);
    const uint64_t t = ROWS_T, f = 4; c_streams = room((STRETCH + 8) * (uint64_t)STATE * f); c_splits = room(STRETCH * SPLIT_); c_chosen = room(STRETCH * CHOSEN * f);
    t_turned = room(4 * XT); t_parts = room(4 * PT); t_out = room(12 << 20); t_pool[0] = room(t * 2048); t_pool[1] = room(t * 2048); t_pack = room(HALF_T * 8192); block_list = room(ROWS_T * 8192); t_none = room(CHOSEN * f); t_lists = room(T_WORDS * 4); t_next_ids = room(t * 24); t_next_weights = room(t * 24); t_next_odds = room(2 * t * NAMES * f);
    for (uint32_t i = 0; i < CHOSEN; i++) at_(t_none)[i] = i;
    const place a[7] = {normed, streams[1], picked, picked_weight, t_lists, t_next_ids, t_next_weights}, b[7] = {room(t * WIDE * f), room(t * STATE * f), room(t * 24), room(t * 24), room(T_WORDS * 4), room(t * 24), room(t * 24)}; memcpy(set_of[0], a, sizeof a); memcpy(set_of[1], b, sizeof b);
}
static void use_set(int z) { const place *s = set_of[z]; normed = s[0]; streams[1] = s[1]; picked = s[2]; picked_weight = s[3]; t_lists = s[4]; t_next_ids = s[5]; t_next_weights = s[6]; }
static void tile_turn(place x, uint32_t in, int n) {
    const uint32_t a[]={in,(uint32_t)n};
    K(T_TURNED); B(2,x,0); B(7,t_turned,0); C(8,a,8); G(in/32,(n+63)/64,1,256,1,1);
}
static void tile_product(place w, uint32_t in, uint32_t out, uint32_t parts, place y, int n) {
    const uint32_t a[]={in,out,(uint32_t)n,1,parts ?: 1}, panels=(n+63)/64;
    const int step=n<=16 ? (parts?FEW_S16:FEW_W16) : n<=32 ? (parts?FEW_S32:FEW_W32) : (parts?T_SPLIT:T_WHOLE);
    K(step); C(0,a,parts||n<=32?20:16); B(1,w,0); B(3,parts?t_parts:y,0); B(7,t_turned,0);
    T(n<=16?6144:n<=32?7168:9216); G(out/64,a[4],panels,128,1,1);
    if (parts) {
        K(T_SPLIT_SUM); C(0,a,20); B(3,y,0); B(4,t_parts,0); E(out*16,panels,1,256);
    }
}
static void tile_mix(place from, place fn, place scale, place base, place before, uint64_t before_at, uint32_t stride, place split, uint64_t split_at, place weight, int n) {
    const uint32_t N_ = (uint32_t)n, a[4] = {N_ < 8 ? 8 : N_, (N_ + 31) / 32, bits_of(NOTHING), 64}, p[12] = {STREAMS, 20, N_, 0, 24, 0, 96, 0, 96, 0, bits_of(HARDLY), 0}, q[22] = {WIDE, 0, STREAMS, 0, N_, 0, 4, 0, 20480, 0, 81920, 0, 4, 0, stride, 0, 4, 0, 20480};
    K(T_MIX); B(0, fn, 0); B(1, from, 0); B(2, t_parts, 0); C(3, a, 16); G(16, a[1], 1, 128, 1, 1);
    beside = true; K(MIX_DOWN); C(0, q, 88); B(1, from, 0); B(2, before, before_at); B(3, next_x, 0); G(5 * (uint64_t)n, 1, 1, 256, 1, 1);
    K(T_MIX_SUM); B(0, t_parts, 0); B(1, mixes, 0); C(3, a, 16); G((N_ + 7) / 8, 1, 1, 256, 1, 1); beside = true; norm(next_x, WIDE, weight, normed, half, false, n, 1024);
    K(SINKHORN); C(0, p, 48); B(1, mixes, 0); B(2, scale, 0); B(3, base, 0); B(4, split, split_at); G(1, 1, 1, N_, 1, 1); beside = true;
}
static void tile_spread(int n, place y, place from, place split, uint64_t split_at, place to) {
    const uint32_t a[40] = {WIDE, 0, STREAMS, 0, (uint32_t)n, 0, 4, 0, 20480, 0, 4, 0, 20480, 0, 4, 0, 20480, 0, 81920, 0, 4, 0, 96, 0, 4, 0, 16, 0, 96, 0, 4, 0, 20480, 0, 81920, 0, 0, 0, 0, 0};
    K(SPREAD); C(0, a, sizeof a); B(1, y, 0); B(2, from, 0); B(3, split, split_at + 16); B(4, split, split_at + 32); B(5, y, 0); B(6, to, 0); G(5 * (uint64_t)n, 1, 1, 256, 1, 1);
}
static void tile_remembers(int l, int o, int at, int n, bool one) {
    const uint32_t f[16] = {WIDE, KEYVALUE, 32, 1, WIDE * 2, 0, 0, 0, WIDE * 4, 0, 0, 0, KEYVALUE * 4, 0, 0, 0};
    for (int j = 0; j < (one ? 1 : 2); j++) for (int s = 0; s < n; s += 32) { beside = j + s; K(T_F16_2); C(0, f, 64); B(1, j ? pool_gate[l] : pool_kv[l], 0); B(2, normed, (uint64_t)s * WIDE * 4); B(3, one ? pooled : t_pool[j], (uint64_t)s * 2048); T(12288); G(32, 1, 1, 32, 4, 1); }
    const int odd = one ? 0 : at & 1, m = one ? n : (at + n) / 2 - at / 2, first = one ? at : at - odd; const uint64_t to = (uint64_t)(one ? at : at / 2); if (m <= 0) goto keep;
    if (!one) { const uint32_t p[3] = {KEYVALUE, (uint32_t)m, (uint32_t)odd}; const uint64_t before = POOL * (uint64_t)o + (uint64_t)(at - 1 & (RING - 1)) * 2048; K(POOL_TWO); C(0, p, 12); B(1, pooled, 0); B(2, t_pool[0], 0); B(3, t_pool[1], 0); B(4, pool_ring, before); B(5, pool_ring, POOL * OWNERS + before); E(KEYVALUE, (uint64_t)m, 1, 256); }
    norm(pooled, KEYVALUE, pool_norm[l], pooled, half, false, m, 128);
    matrix_args(say, KEYVALUE, INDEX, 1024, 2, (uint32_t)m, 1); K(MATRIX_F16_1); C(0, say, 112); B(1, index_k[l], 0); B(2, pooled, 0); B(3, index_key, 0); T(128); G(INDEX, (uint64_t)m, 1, 32, 1, 1);
    norm(index_key, INDEX, index_norm[l], index_key, half, false, m, 32);
    for (int j = 0; j < 2; j++) { uint32_t r[38] = {j ? KEYVALUE : INDEX, 1, (uint32_t)m, (uint32_t)first, 0, one ? 1 : 2}; memcpy(r + 6, speed_far, 128); beside = j != 0; K(T_ROPE); C(0, r, 152); B(1, j ? pooled : index_key, 0); G(1, (uint64_t)m, 1, 32, 1, 1); }
    round_to(index_key, 0, INDEX, (uint32_t)m, 2); beside = true; round_to(pooled, 0, KEYVALUE, (uint32_t)m, 3);
    for (int j = 0; j < 2; j++) { const uint32_t w = (uint32_t)m * (j ? KEYVALUE : INDEX); beside = j; K(COPY_HALF); C(0, &w, 4); B(1, j ? pooled : index_key, 0); B(2, j ? long_kv[o] : long_index[o], to * (j ? 1024 : 256)); G((w + 1023) / 1024, 1, 1, 256, 1, 1); }
keep:
    if(!one)for(int j=0;j<2;j++)append_ring(t_pool[j],0,pool_ring,POOL*(uint64_t)(j*OWNERS+o),at,n,j!=0);

}
static void tile_first(int l, int at, int off, int n, bool only_kv) {
    const place from = {c_streams.b, c_streams.at + (uint64_t)off * STATE * 4}; const bool one = l == 20, owner = l == 2 || l == 8 || l == 14 || one, asks = owner || (l > 20 && l % 4 == 0); const int o = l < 2 ? -1 : l < 8 ? 0 : l < 14 ? 1 : l < 20 ? 2 : 3;
    if ((l == 1 || l == 14) && !tile_sees) {
        const int g = l == 14; const uint32_t a[5] = {WIDE, (uint32_t)n, bits_of(NOTHING), 0, 0}, kc[2] = {6144, SLICE}, c = SLICE; const int m = (n + SLICE - 1) / SLICE; ngram_opened(g, ng_now * STRETCH + off, n);
        for (int s = 0; s < m; s++) { beside = s; K(T_TURNED); B(2, ngram_in, ((uint64_t)g * TILE + (uint64_t)s * SLICE) * 6144 * 4); B(7, t_turned, (uint64_t)s * XT); C(8, kc, 8); G(192, 1, 1, 256, 1, 1); }
        for (int s = 0; s < m; s++) { beside = s; K(T_NGRAM); B(0, ngram8[g], 0); B(1, t_turned, (uint64_t)s * XT); B(2, query, (uint64_t)s * SLICE * 25600 * 4); C(3, &c, 4); B(4, ngram8[g], 157286400); T(9216); G(400, 1, 1, 128, 1, 1); }
        K(NGRAM_ADD); C(0, a, 20); B(1, from, 0); B(2, query, 0); B(3, ngram_q_norm[l], 0); B(4, ngram_k_norm[l], 0); B(5, from, 0); T(16400); G((uint64_t)n, 4, 1, 1024, 1, 1);
    }
    if (only_kv) {
        const place before={c_splits.b,c_splits.at+(uint64_t)off*SPLIT_};
        mix_down(from,before,next_x,n,96);
        norm(next_x,WIDE,attn_norm[l],normed,half,false,n,1024);
        tile_remembers(l,o,at,n,one);
        return;
    }
    tile_mix(from, attn_mix[l], attn_mix_scale[l], attn_mix_base[l], l ? c_splits : split_first, l ? (uint64_t)off * SPLIT_ : 0, l ? 96 : 16, split_attn, 0, attn_norm[l], n);
    tile_turn(normed,WIDE,n); tile_product(keyval[l], WIDE, KEYVALUE, 16, kv, n); leans(l, L_KEYS, normed, kv, n); norm(kv, KEYVALUE, keyval_norm[l], kv, half, false, n, 128); turn(kv, 0, 2048, HEAD, 1, at, n, false, speeds(l)); round_to(kv, 0, KEYVALUE, (uint32_t)n, 1);
    if (owner) tile_remembers(l, o, at, n, one);
    tile_product(query_a[l], WIDE, QUERY, 8, query_low, n); leans(l, L_QUERY_A, normed, query_low, n); norm(query_low, QUERY, query_norm[l], query_low, half, false, n, 320);
    tile_turn(query_low,QUERY,n); tile_product(query_b[l], QUERY, HEADS * HEAD, 0, query, n); leans(l, L_QUERY_B, query_low, query, n); turn(query, 0, HEADS * HEAD * 4, HEAD, HEADS, at, n, false, speeds(l));
    const uint32_t stored = o < 0 ? 0 : (uint32_t)(o == 3 ? at + n : (at + n) >> 1), taken = stored < CHOSEN ? stored : CHOSEN;
    if (asks && stored > CHOSEN) {
        const uint32_t f[16] = {QUERY, INDEX_HEADS * INDEX, 32, 1, QUERY * 2, 0, 0, 0, QUERY * 4, 0, 0, 0, INDEX_HEADS * INDEX * 4, 0, 0, 0};
        for (int s = 0; s < n; s += 32) { beside = s; K(T_F16_4); C(0, f, 64); B(1, index_q[l], 0); B(2, query_low, (uint64_t)s * QUERY * 4); B(3, index_query, (uint64_t)s * 16384); T(16384); G(128, 1, 1, 32, 4, 1); }
        matrix_args(say, WIDE, INDEX_HEADS, WIDE * 2, 2, (uint32_t)n, 1); beside = true; K(MATRIX_F16_1); C(0, say, 112); B(1, index_radius[l], 0); B(2, normed, 0); B(3, index_radius_of, 0); T(128); G(32, (uint64_t)n, 1, 32, 8, 1);
        turn(index_query, 0, 16384, INDEX, INDEX_HEADS, at, n, false, speeds(l)); round_to(index_query, 0, INDEX, INDEX_HEADS * (uint32_t)n, 2);
        int many = (int)((32u << 20) / (4 * stored)); if (many > HALF_T) many = HALF_T;
        for (int s = 0; s < n; s += many) {
            const int m = n - s < many ? n - s : many; struct { uint32_t rows, heads_n, width, one; float scale; } v[HALF_T]; uint32_t own[HALF_T], w[2] = {(uint32_t)m, stored}, h[2] = {stored, 0}, t[10] = {stored, CHOSEN, (uint32_t)m, 0, stored, 0, CHOSEN, 0, 1, 0};
            for (int r = 0; r < m; r++) { own[r] = (uint32_t)(o == 3 ? at + s + r + 1 : (at + s + r + 1) >> 1); v[r].rows = own[r]; v[r].heads_n = INDEX_HEADS; v[r].width = INDEX; v[r].one = 1; v[r].scale = .015625f; } h[1] = own[0];
            K(T_PACK); B(1, index_query, (uint64_t)s * 16384); B(4, t_pack, 0); G(8 * (uint64_t)m, 1, 1, 128, 1, 1); const uint64_t list = (uint64_t)(off + s - list_base) * 8192;
            if (l > 20 && narrow(o, stored)) { blocks_scored(v, (uint32_t)m, 0, (uint64_t)s * 128, long_index[o], 0, list); blocks_chosen((uint32_t)m, 0, c_chosen, (uint64_t)(off + s) * 2048); continue; }
            if (h[1] < stored) { beside = true; K(T_HIDE); B(0, index_scores, 0); C(1, own, 4 * (size_t)m); C(2, h, 8); G((stored - h[1] + 31) / 32, (uint64_t)m, 1, 32, 1, 1); }
            K(T_SCORES); C(0, v, 20 * (size_t)m); B(1, t_pack, 0); B(2, index_radius_of, (uint64_t)s * 128); B(3, long_index[o], 0); B(4, index_scores, 0); C(5, w, 8); T(4096); G((stored + 31) / 32, (uint64_t)m, 1, 32, 1, 1);
            for (int step = 0; step < 2 && l == 20 && narrow(o, stored); step++) blocks_kept(step, stored, own, (uint32_t)m, 0, 0, list);
            if (l == 20 && stored >= 65536 && narrow(o,stored)) {
                block_rows(stored,(uint32_t)m,0,0,list);
                blocks_chosen((uint32_t)m,0,c_chosen,(uint64_t)(off+s)*2048);
            } else if(stored>=65536 && group_scores(stored,CHOSEN)) {
                for(int phase=0;phase<4;phase++)by_eight(phase,stored,(uint32_t)m,0,0,c_chosen,(uint64_t)(off+s)*2048);
            } else {
                K(TOP); C(0, t, 40); B(1, index_scores, 0); B(2, c_chosen, (uint64_t)(off + s) * 2048); T(16448); G((uint64_t)m, 1, 1, 1024, 1, 1);
            }
        }
    }
    for (int s = 0; s < n; s += HALF_T) {
        const int m = n - s < HALF_T ? n - s : HALF_T, base = at + s, back = base > WINDOW - 1 ? base - (WINDOW - 1) : 0, first = l >= 20 && back < oldest ? oldest : back;
        append_ring(kv,s,window_kv[l],0,base,m,false);
        for (int z = 0; z < m; z += SLICE) {
            const int k = m - z < SLICE ? m - z : SLICE; const uint64_t R_ = (uint64_t)(s + z); const uint32_t see = o < 0 ? 0 : (uint32_t)(o == 3 ? base + z + k : (base + z + k) >> 1);
            const uint32_t a[28] = {(uint32_t)k, HEADS, (uint32_t)(base + z + k - first), RING, (uint32_t)first & (RING - 1), see, stored > CHOSEN ? CHOSEN : see, (uint32_t)(base + z), WINDOW, o < 0 || o == 3 ? 1 : 2, 1, 1, HEADS * HEAD * 4, 0, 2048, 0, 2048, 0, 1024, 0, stored > CHOSEN ? 2048 : 0, 0, HEADS * HEAD * 4, 0, 2048, 0, bits_of(.04419417382415922f), 0};
            beside = z; K(T_BACK); C(0, a, 112); B(1, query, R_ * HEADS * HEAD * 4); B(2, window_kv[l], 0); B(3, o < 0 ? window_kv[l] : long_kv[o], 0); B(4, stored > CHOSEN ? c_chosen : t_none, stored > CHOSEN ? (R_ + (uint64_t)off) * 2048 : 0); B(5, heads, R_ * HEADS * HEAD * 4); B(6, window_kv[l], 0); B(7, sinks[l], 0); T(30464); G(2, SLICE, 1, 32, 16, 1);
        }
    }
    turn(heads, 0, HEADS * HEAD * 4, HEAD, HEADS, at, n, true, speeds(l));
    for (int s = 0; s < n; s += HALF_T) {
        const uint32_t x[4] = {4096, 64, 32768, 4096}; const uint64_t in = (uint64_t)s * HEADS * HEAD * 4, two = n - s > SLICE ? 2 : 1; const int words_ = n - s < HALF_T ? n - s : HALF_T;

        const uint64_t offset = curved(l) ? (uint64_t)s * 8192 * 2 : 0;
        K(T_OUT_X); B(2, heads, in); B(7, t_out, 0); C(8, x, 16); G(128, two, 8, 256, 1, 1); K(T_OUT_A); C(8, &words_, 4); B(1, out_a[l], 0); B(2, t_out, 0); B(3, half_low, offset); T(13312); G(16, 1, 8, 256, 1, 1);
        K(T_OUT_B); C(8, &words_, 4); B(1, out_b[l], 0); B(2, half_low, offset); B(3, t_out, 0); T(13312); G(80, 1, 4, 256, 1, 1); K(T_OUT_SUM); B(2, t_out, 0); B(3, block, (uint64_t)s * WIDE * 4); G(640, 1, 1, 256, 1, 1);
    }
    leans(l, L_OUT, heads, block, n); if (taught) { K(SIZED); B(0, block, 0); B(1, sizes[l], 0); E(WIDE / 4, (uint64_t)n, 1, 256); } steer_out(l, n, 1); own_way(l, n, own_attn);
    tile_spread(n, block, from, split_attn, 0, streams[1]);
}
static void tile_second(int l, int at, int off, int n) {
    tile_mix(streams[1], ffn_mix[l], ffn_mix_scale[l], ffn_mix_base[l], split_attn, 0, 96, c_splits, (uint64_t)off * SPLIT_, ffn_norm[l], n);
    const uint32_t f[4] = {0, tile_sees ? 0 : never[l], 0, (uint32_t)n}, g[4] = {0, tile_sees || l + 1 >= LAYERS ? 0 : never[l + 1], 0, (uint32_t)n}; const float scale = 1.5f; matrix_args(say, WIDE, NAMES, WIDE * 2, 2, (uint32_t)n, 2);
    K(T_ROUTE); C(0, say, 112); B(1, router[l], 0); B(2, normed, 0); B(3, scores, 0); T(16384); G(12, (uint64_t)(n + 31) / 32, 1, 32, 4, 1);
    K(ROUTER); C(0, &scale, 4); C(1, f, 16); B(2, scores, 0); B(3, tile_sees ? router_bias_vl[l] : router_bias[l], 0); B(4, odds, 0); B(5, picked, 0); B(6, picked_weight, 0); B(7, not_first, at ? 4 : 0); B(8, odds, 0); G((uint64_t)n, 1, 1, 384, 1, 1);
    if (l + 1 < 20 && !wide_now) {
        matrix_args(say, WIDE, NAMES, WIDE * 2, 2, (uint32_t)n, 2); beside = true; K(T_ROUTE); C(0, say, 112); B(1, router[l + 1], 0); B(2, normed, 0); B(3, t_next_odds, 0); T(16384); G(12, (uint64_t)(n + 31) / 32, 1, 32, 4, 1);
        K(ROUTER); C(0, &scale, 4); C(1, g, 16); B(2, t_next_odds, 0); B(3, tile_sees ? router_bias_vl[l + 1] : router_bias[l + 1], 0); B(4, t_next_odds, ROWS_T * NAMES * 4); B(5, t_next_ids, 0); B(6, t_next_weights, 0); B(7, not_first, at ? 4 : 0); B(8, t_next_odds, ROWS_T * NAMES * 4); G((uint64_t)n, 1, 1, 384, 1, 1);
    }
}
static void tile_experts(int l, int off, int n) {
    const uint32_t N_ = (uint32_t)n, cap = 1u << 30, wait[2][2] = {{tile_flag, cap}, {tile_flag + 1, cap}}, m = INNER * N_, g_[16] = {m, 0, 4 * m, 0, m, 0, 4 * m, 0, m, 0, 4 * m, 0, 0, 0, bits_of(1), bits_of(10)}, p[4] = {N_, WIDE, 4, 3}, q[4] = {6 * N_, 9216, 262, 55296};
    const uint32_t g[34] = {6, N_, 24, 0, WIDE, INNER, NAMES, 0, 76, 0, 1520, 0, GATE_UP, 0, WIDE, 1, N_, 1, 4, 0, 20480, 0, 20480, 0, INNER, 6, 9216, 0, 4, 0, 1}, h[12] = {INNER, 6 * N_, 9216, 0, 9216, 0, 9216, 0, 4, 0, 0, bits_of(10)}, d[34] = {6, N_, 24, 0, INNER, WIDE, NAMES, 0, 84, 0, 756, 0, DOWN, 0, INNER, 6, N_, 1, 4, 0, 9216, 0, 55296, 0, WIDE, 6, 20480, 0, 4, 0, 1};
    const uint64_t T_ = (uint64_t)l * NAMES * 8; const place second_ = {heads.b, heads.at + 14155776}, middle_scales = {tails_b.b, tails_b.at + (8 << 20)};
    tile_turn(normed,WIDE,n); tile_product(shared_gate[l], WIDE, INNER, 8, query, n); tile_product(shared_up[l], WIDE, INNER, 8, (place){query.b, query.at + ROWS_T * INNER * 4}, n); leans(l, L_GATE, normed, query, n); beside = true; leans(l, L_UP, normed, (place){query.b, query.at + ROWS_T * INNER * 4}, n); beside = false;
    K(GATE); C(0, g_, 64); B(1, query, 0); B(2, query, ROWS_T * INNER * 4); B(3, query, 2 * ROWS_T * INNER * 4); B(4, t_parts, 0); G(9 * (uint64_t)n, 1, 1, 256, 1, 1);
    beside = true; K(PLANES); B(0, normed, 0); B(1, planes_a, 0); B(2, planes_b, 0); C(3, p, 16); E(WIDE * (uint64_t)n, 1, 1, 256);
    tile_turn((place){query.b, query.at + 2 * ROWS_T * INNER * 4},INNER,n); tile_product(shared_down[l], INNER, WIDE, 0, low, n); leans(l, L_DOWN, (place){query.b, query.at + 2 * ROWS_T * INNER * 4}, low, n);
    for (int late=0;late<2;late++) if(used_[late]){
        const uint64_t first=(uint64_t)late*T_CLASS;
        if(late && late_flag){beside=true;K(WAIT);B(0,flag,0);B(1,flag_marks,0);C(2,wait[1],8);E(32,1,1,32);}
        bool has_up=false;
        for(int j=0;j<3;j++) if(gates_[late][j]){
            beside=has_up;has_up=true; K(T_UP_1 + j); C(0, g, 136); C(1, h, 48); B(2, gate_table, T_); B(3, up_table, T_); B(4, normed, 0); B(5, heads, 0); B(6, second_, 0); B(7, middle, 0); B(8, picked, 0); B(9, picked_weight, 0); B(10, t_lists, 4ull * (late*T_CLASS + (j==0 ? T_ONE : j==1 ? T_TWO : T_FOUR))); B(12, planes_a, 0); B(13, planes_b, 0); B(15, middle, 0); B(16, middle, 7077888);
            T(1280u<<j); G(INNER/32,1,gates_[late][j],32,5,1);
        }
        K(T_PLANES); B(0,middle,0); B(1,tails_b,0); B(2,middle_scales,0); C(3,q,16); B(4,t_lists,4*(first+T_LIVE)); G(INNER/128,used_[late],1,128,1,1);
        K(T_DOWN); C(0,d,136); B(1,down_table,T_); B(2,t_lists,4*(first+T_PACKETS)); B(3,tails_b,0); B(4,middle_scales,0); B(5,tails,0); G(WIDE/128,packets_[late],1,32,4,1);
    }
    K(SUM_READY); B(0, picked, 0); B(1, down_table, T_); B(2, tails, 0); B(3, low, 0); B(4, block, 0); B(5, sizes[l], 0); E(WIDE / 4, (uint64_t)n, 1, 256); own_way(l, n, own_ffn);
    tile_spread(n, block, streams[1], c_splits, (uint64_t)off * SPLIT_, (place){c_streams.b, c_streams.at + (uint64_t)off * STATE * 4});
}
static int near_rows = 32; static float near_part = .2f;
static int said_from, said_rows = 128; static float said_part = .05f;
bool ds4_aside;
static int his_words(const int *w, int end) {
    int i = end - 1; while (i >= 0 && w[i] != USER) i--; if (i < 0) return end;
    const char *p = "<tool_result>"; for (int j = i + 1; j < end; j++) for (uint32_t k = 0; k < word_len[w[j]]; k++) { if (word_at[w[j]][k] != *p) return i > end - said_rows ? i : end - said_rows; if (!*++p) return end; }
    return i > end - said_rows ? i : end - said_rows;
}
static bool quick_rule; static float read_more = 4;
static const float read_worth[LAYERS] = {9.72e-4f, 6.89e-4f, 7.64e-4f, 1.48e-3f, 1.46e-3f, 1.33e-3f, 1.61e-3f, 1.69e-3f, 1.18e-3f, 1.14e-3f, 1.11e-3f, 1.08e-3f, 1.17e-3f, 1e-3f, 5.8e-4f, 2.03e-4f, 5.57e-4f, 5.02e-4f, 3.95e-4f, 5.72e-4f, 5.27e-4f, 1.96e-4f, 2.53e-4f, 6.93e-5f, 6.84e-5f, 7.08e-5f, 5.16e-5f, 2.46e-5f, 1.95e-5f,
    1.72e-5f, 1.29e-5f, 1.94e-5f, 1.57e-5f, 1.26e-5f, 1.54e-5f, 1.18e-5f, 6.81e-6f, 1.27e-6f, 5.75e-7f, 0};
static bool read_all;
bool ds4_whole; static int exact_to, exact_first = 1024;

static bool is_blank[WORDS];
static float part[PAIRS_T], bid[NAMES], mass[ROWS_T]; static uint8_t hot[NAMES];
static int fetched[STRETCH / 256 + 1];
static int bids(int l, int n, const int *w, int at, int end, int32_t *id, float *v, int32_t *fresh, int most) {
    const float cost = (l < 20 ? 3 : 1) * 4e-6f / fmaxf(read_worth[l], 1e-12f), bar = l < 20 ? 20 * cost : 2; int many = 0; if (l >= 20 || quick_rule) for (int r = 0; r < n; r++) without_light(id + 6 * r, v + 6 * r);

    memset(bid, 0, sizeof bid); for (int e = 0; e < NAMES; e++) hot[e] = place_of[l * NAMES + e] >= 0;
    for (int r = 0; r < n; r++) {
        float all = 0; for (int j = 6 * r; j < 6 * r + 6; j++) all += v[j] * v[j]; mass[r] = all; const int word = w[at + r]; const bool his = at + r >= said_from, near = his || end - (at + r) <= near_rows || word >= 128000; const float value = !near && is_blank[word] ? .25f : 1;
        for (int j = 6 * r; j < 6 * r + 6; j++) { const float p = v[j] > 0 && all > 0 ? value * v[j] * v[j] / all : 0; if (p > 0 && ((l < 20 && near && p > near_part) || (his && p > said_part))) hot[id[j]] = 2; part[j] = near || (l < 20 && !quick_rule) ? p : l < 20 ? p - 12 * cost : p < 12 * cost ? 0 : p; if (part[j] > 0 && id[j] >= 0) bid[id[j]] += part[j]; }
    }
    for (int left = most; left > 0; left--) { int best = -1; for (int e = 0; e < NAMES; e++) if (!hot[e] && bid[e] > bar && (best < 0 || bid[e] > bid[best])) best = e; if (best < 0) break; hot[best] = 1; fresh[many++] = best; }
    return many;
}
static void read_rule(int l, int n, const int *w, int at, int end, int tile) {
    int32_t *id = (int32_t *)at_(picked), fresh[NAMES]; float *v = (float *)at_(picked_weight); asked_by(l, n, id, v, 1.f / (float)n); bids(l, n, w, at, end, id, v, fresh, l < 20 ? (int)((float)(n + 42) / 43 * read_more) - (l ? fetched[tile] : 0) : NAMES);
    for (int r = 0; r < n; r++) {
        float paid = 0; for (int j = 6 * r; j < 6 * r + 6; j++) if (id[j] < 0) v[j] = 0; else if (part[j] > 0 && hot[id[j]]) paid += v[j] * v[j]; else { left_out += v[j] > 0; v[j] = 0; id[j] = -1; }
        const float gain = paid > 0 ? sqrtf(mass[r] / paid) : 0; for (int j = 6 * r; j < 6 * r + 6; j++) v[j] *= gain;
    }
}
static void read_ahead(int l, int n, const int *w, int at, int end, int tile) {
    int32_t fresh[NAMES]; const int m = bids(l, n, w, at, end, (int32_t *)at_(t_next_ids), (float *)at_(t_next_weights), fresh, lines_of[SOON] > 24 ? 0 : (int)((float)(n + 42) / 43 * read_more)); fetched[tile] = m; for (int i = 0; i < m; i++) { const int32_t x = l * NAMES + fresh[i]; open_line(x, SOON); used_at[place_of[x] & ~ON_ITS_WAY] = clock_of_layers + 3; }
}
static void tile_serve(int l, int n) {
    const int32_t *id = (const int32_t *)at_(picked);
    uint32_t *base=at_(t_lists);
    memset(gates_,0,sizeof gates_); memset(used_,0,sizeof used_); memset(packets_,0,sizeof packets_);
    clock_of_layers++; busy_since=clock_of_layers-1; open_layer=l; open_missing=0;
    memset(t_begin,0,sizeof t_begin); memset(waits_for,0,sizeof waits_for);
    for(int i=0;i<6*n;i++) if(id[i]>=0) t_begin[id[i]]++;
    int count=0;
    for(int e=0;e<NAMES;e++) {
        if(t_begin[e]) { const int x=l*NAMES+e; asked++; if(here(x)) used_at[place_of[x]&~ON_ITS_WAY]=clock_of_layers; }
        t_begin[e]=(count+=t_begin[e]);
    }
    t_begin[NAMES]=count;
    for(int i=6*n;i-->0;) if(id[i]>=0) pairs_[--t_begin[id[i]]]=(uint32_t)i;
    for(int e=0;e<NAMES;e++) if(t_begin[e+1]>t_begin[e]){
        const int32_t x = l * NAMES + e; while (lines_of[URGENT] > 40) { hear_drive(); bring(); }
        if (place_of[x] < 0) open_line(x, URGENT); else if (place_of[x] & ON_ITS_WAY) for (int j = 0; j < FLYING; j++) if (flying[j].expert == x && flying[j].kind) { lines_of[flying[j].kind]--; lines_of[URGENT]++; flying[j].kind = URGENT; break; }
        const int late = (place_of[x] & ON_ITS_WAY) != 0; if (late) { waits_for[e] = true; open_missing++; } else asked_here++;
        uint32_t *list=base+late*T_CLASS, *k=gates_[late];
        const uint32_t *v=pairs_+t_begin[e];int m=t_begin[e+1]-t_begin[e];
        memcpy(list+T_LIVE+used_[late],v,4u*m); used_[late]+=m;
        for(int i=0;i<m;i+=8) {
            const int width=m-i<8 ? m-i : 8;
            uint32_t *job=list+T_PACKETS+10*packets_[late]++;
            job[0]=e; job[1]=width; memcpy(job+2,v+i,4u*width);
        }
        while(m>2) {
            uint32_t *four=list+T_FOUR+4*k[2]++;
            four[0]=v[0]; four[1]=v[1]; four[2]=v[2]; four[3]=m==3?UINT32_MAX:v[3];
            if(m==3){ m=0; break; }
            v+=4; m-=4;
        }
        if(m==2) memcpy(list+T_TWO+2*k[1]++,v,8);
        if(m==1) list[T_ONE+k[0]++]=*v;
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST); say_flag(tile_flag); late_flag = tile_flag + 1;
}
static bool tend(void) {
    bring(); const bool news = hear_drive(); if (!late_flag || open_missing) return news; __atomic_thread_fence(__ATOMIC_SEQ_CST); say_flag(late_flag); late_flag = 0; return true;
}
static bool ngram_next(void) {
    for (int j = 0; j < 2; j++) for (int g = 0, s = ng_now ^ j; g < NGRAMS; g++) if (ng_have[s][g] < ng_n[s]) {
        if (ng_asked[s][g] < ng_n[s] && ng_asked[s][g] < ng_have[s][g] + 256) ngram_ask(ng_text, ng_at[s] + ng_asked[s][g]++, g, g + 1); else ngram_row(ng_text, ng_at[s] + ng_have[s][g], g, s * STRETCH + ng_have[s][g]), ng_have[s][g]++;
        return true;
    }
    return false;
}
static int stretch_ = STRETCH;
static int stretch_of(int left) { return left <= stretch_ ? left : left - HALF_T < stretch_ ? left - HALF_T : stretch_; }
static void stretch_words(int s, int at, int n) { ng_at[s] = at; ng_n[s] = n; memset(ng_asked[s], 0, sizeof ng_asked[s]); memset(ng_have[s], 0, sizeof ng_have[s]); }
static void tile_wait(id<MTLCommandBuffer> what) { while ((what && what.status < MTLCommandBufferStatusCompleted) || late_flag) { if (ds4_idle_soon) ds4_idle_soon(); if (tend() || ngram_next()) continue;
        static double since; static id<MTLCommandBuffer> one; if (one != what) one = what, since = clock_ms(); if (clock_ms() - since > 60000) die("the GPU does not answer");
        mach_wait_until(mach_absolute_time() + 1500); }
    if (what.status == MTLCommandBufferStatusError) die("the GPU: %s", what.error.localizedDescription.UTF8String); if (back_at) back_first += clock_ms() - back_at, back_at = 0; }
static double ms_first, ms_second, ms_part[5], ms_ngrams; static uint64_t tiles_read;
static struct { int l, off, k; bool whole, sees; } todo[LAYERS * (10 + 2 * PICTURES)];

static void restore_windows(int at) {
    _Static_assert(TILE==RING && !(TILE&1), "complete paired rings");
    _Static_assert(2*20<=MARK_KV,"one existing slot holds the lower windows");
    for(int l=0;l<20;l++) {
        uint32_t *live=at_(window_kv[l]);
        const uint16_t *src=&mark[MARKS-1].kv[(at==now_talk->last_tile?20:0)+l][0][0];
        for (int i=0;i<WINDOW;i++) {
            uint32_t *p=live+((at-WINDOW+i)&(RING-1))*KEYVALUE;
            for (int j=0;j<KEYVALUE;j++) p[j]=(uint32_t)src[i*KEYVALUE+j]<<16;
        }
    }

    if (at&1) for(int i=0;i<6;i++){
        uint8_t *x=(uint8_t*)at_(pool_ring)+(i/2+(i%2)*OWNERS)*(uint64_t)POOL+((at-1)&(RING-1))*2048ull;
        memcpy(x,mark[MARKS-1].pool[i],2048);
    }
    the_session.seen=first_cut=at; oldest=odds_n=0;
}
static int piece_ = 1024;
static int line_length(void); static bool others_write(void);
static int first_stretch(int at, int n, bool resumed, int *offset) {
    const int phase = !resumed ? 0 : at == now_talk->last_tile ? now_talk->last_offset : at == now_talk->interior ? at : 0;
    *offset = phase % stretch_; return stretch_of(*offset + n) - *offset;
}
static int read_text(const int *w, int at, int n, int end, bool resumed, bool may_pause) {
    bool stopped = false; double tile_begun = 0;
    const int requested_end=at+n;
    stretch_ = may_pause && others_write() ? piece_ : STRETCH; int planned = 0;
    if (!at) now_talk->interior=now_talk->last_tile=0;
    if (at<now_talk->last_tile) now_talk->last_tile=0;

    const int edge=!pictures && n>=2*TILE ? at+(n-TILE)/TILE*TILE : 0;
    for (int done=0, many; done<n && !stopped; done+=many, at+=many) {
        int offset=0; many=done ? planned : first_stretch(at,n,resumed,&offset);
        const int hold=!at && edge>=stretch_ ? stretch_ :
            at>=edge ? 0 : edge<=at+many ? edge : at+many;
        const bool due = may_pause && !pictures && line_length();
        const bool last = at + many == requested_end; ng_text = w; ng_now ^= 1; if (!done) stretch_words(ng_now, at, many); stretch_ = may_pause && others_write() ? piece_ : STRETCH; planned = due ? 0 : stretch_of(n - done - many); stretch_words(ng_now ^ 1, at + many, planned); for (int r = 0; r < many; r++) { row_into(at + r, (float *)at_(c_streams) + (uint64_t)r * STATE); if (r < 64) ngram_next(); }
        memory_look(-1); in_tiles = true; const int seen = many > HALF_T ? many - HALF_T : 0; list_base = seen; oldest = (done || resumed || many > HALF_T) ? at + seen : 0; int todo_n = 0; tile_done[0] = tile_done[1] = nil;
        for (int l = 0, k; l < (last ? LAYERS : 21); l++) for (int off = l > 20 ? seen : 0; off < many; off += k) { k = many - off < ROWS_T ? many - off : ROWS_T; if (l == 20 && off < seen && off + k > seen) k = seen - off; if (pictures) k = until_border(at + off, k); todo[todo_n++] = (typeof(todo[0])){l, off, k, l < 20 || (last && off >= seen), pictures && picture_of(at + off) >= 0}; }
        for (int i = 0, sent = 0; i < todo_n && !stopped; i++) {
            for (; sent < todo_n && sent <= i + 1 && (sent <= i || todo[sent].l == todo[i].l || todo[sent].off + todo[sent].k <= todo[i].off); sent++) {
                const int l = todo[sent].l, off = todo[sent].off, k = todo[sent].k; use_set(sent & 1); tile_sees = todo[sent].sees;
                const double b_ = clock_ms(); if (l == 1 || l == 14) while (ng_have[ng_now][l == 14] < off + k) { tend(); ngram_next(); }
                ms_ngrams += clock_ms() - b_; if (l >= 37) copy(c_streams, (uint64_t)off * STATE * 4, draft_sees, (uint64_t)(l - 37) * TILE * STATE * 4, STATE * (uint32_t)k);
                tile_first(l, at + off, off, k, !todo[sent].whole); if (todo[sent].whole) tile_second(l, at + off, off, k);
                if(hold && l<20 && at+off+k==hold) {
                    const uint64_t bytes=sizeof mark[MARKS-1].span[l];
                    const int start=(hold-WINDOW)&(RING-1), head=RING-start<WINDOW?RING-start:WINDOW;
                    copy(window_kv[l],start*KEYVALUE*4,staging,l*bytes,head*KEYVALUE);
                    if(head<WINDOW)copy(window_kv[l],0,staging,l*bytes+head*KEYVALUE*4,(WINDOW-head)*KEYVALUE);
                    if((hold&1)&&(l==2||l==8||l==14))for(int z=0;z<2;z++) {
                        const int o=(l-2)/6;
                        copy(pool_ring,(uint64_t)(o+z*OWNERS)*POOL+((hold-1)&(RING-1))*2048ull,staging,
                             sizeof mark[MARKS-1].span+(2*o+z)*2048ull,KEYVALUE);
                    }
                }
                tile_names[sent & 1] = run; post();
            }
            const int l = todo[i].l, off = todo[i].off, k = todo[i].k;
            if (!off) { if (tell_shown) tell_shown(tell_shown_to, "prefill_display", at + many * i / todo_n, end); stopped = stop_asked && stop_asked(stop_from); }
            if (!todo[i].whole || stopped) continue; if (tile_begun > 0) breathe(tile_begun); tile_begun = clock_ms(); tile_wait(tile_names[i & 1]); use_set(i & 1); ms_first += 1e3 * (tile_names[i & 1].GPUEndTime - tile_names[i & 1].GPUStartTime); if (tile_done[i & 1]) ms_second += 1e3 * (tile_done[i & 1].GPUEndTime - tile_done[i & 1].GPUStartTime); tiles_read++;
            double c_ = clock_ms(), c2; tile_flag = flag_said + 1; if (!read_all && at + off + k > exact_to) read_rule(l, k, w, at + off, end, off / ROWS_T); c2 = clock_ms(); ms_part[0] += c2 - c_; c_ = c2; tile_serve(l, k); c2 = clock_ms(); ms_part[1] += c2 - c_; c_ = c2; tend(); c2 = clock_ms(); ms_part[2] += c2 - c_; c_ = c2; tile_experts(l, off, k); tile_done[i & 1] = run; post(); c2 = clock_ms(); ms_part[3] += c2 - c_; c_ = c2;
            if (!read_all && at + off + k > exact_to && l + 1 < 20) read_ahead(l + 1, k, w, at + off, end, off / ROWS_T); c2 = clock_ms(); ms_part[4] += c2 - c_; memory_look(i & 1);
        }
        id<MTLCommandBuffer> end_ = run; post(); tile_wait(end_); use_set(0); orders_gone(); if (stopped) break;
        if (hold) {

            const int bank=at?20:0;
            for (int l=0;l<20;l++) {
                uint16_t *dst=&mark[MARKS-1].kv[bank+l][0][0];
                const uint32_t *src=at_(staging)+l*WINDOW*KEYVALUE;
                for (int j=0;j<WINDOW*KEYVALUE;j++)dst[j]=(uint16_t)(src[j]>>16);
            }
            mark[MARKS-1].at=0;
            if (hold&1) memcpy(mark[MARKS-1].pool,(uint8_t*)at_(staging)+sizeof mark[MARKS-1].span,sizeof mark[MARKS-1].pool);
            if (at) { now_talk->last_tile=hold; now_talk->last_offset=offset+hold-at; }
            else now_talk->interior=hold;
        }
        if (last && d_on) for (int r = seen; r < many; r += 6) {
            if (many - r < 2) r = many - 2; const int k = many - r < 6 ? many - r : 6; draft_learns(at + r, k, r - seen); post();
        }
        end_ = run; post(); tile_wait(end_); orders_gone();
        if (!last && (due || (may_pause && !pictures && line_length()))) n = done + many;
    }
    in_tiles = false; ng_n[0] = ng_n[1] = 0; open_layer = LAYERS; box_ticket = flag_said / 2 + 1; return stopped ? -1 : at;
}
static double wide_gpu[5];
static void wide_rows(int at, int n) {
    ng_text = history; ng_now ^= 1; stretch_words(ng_now, at, n); ng_n[ng_now ^ 1] = 0; for (int r = 0; r < n; r++) { row_into(at + r, (float *)at_(c_streams) + (uint64_t)r * STATE); ngram_next(); }
    memory_look(-1); in_tiles = wide_now = true; list_base = 0; tile_sees = false; use_set(0); const double begun = clock_ms(); for (int r = 0; r < ROWS; r++) row_worth[r] = 1, row_reach[r] = wide_worth;
    static id<MTLCommandBuffer> before; before = nil;
    for (int l = 0; l < LAYERS; l++) {
        if (l == 1 || l == 14) while (ng_have[ng_now][l == 14] < n) { tend(); ngram_next(); }
        if (l >= 37) copy(c_streams, 0, draft_sees, (uint64_t)(l - 37) * TILE * STATE * 4, STATE * (uint32_t)n);
        tile_first(l, at, 0, n, false); tile_second(l, at, 0, n); id<MTLCommandBuffer> names = run; post(); tile_wait(names); wide_gpu[0] += 1e3 * (names.GPUEndTime - names.GPUStartTime); if (before) wide_gpu[1] += 1e3 * (before.GPUEndTime - before.GPUStartTime), wide_gpu[2] += 1e3 * (names.GPUStartTime - before.GPUEndTime); wide_gpu[4]++; const double z_ = clock_ms();
        tile_flag = flag_said + 1; asked_by(l, n, (const int32_t *)at_(picked), (const float *)at_(picked_weight), fminf(1, 8.f / (float)n)); for (int r = 0; r < n && !wait_for_all; r += ROWS) leave_out(l, r, n - r < ROWS ? n - r : ROWS);
        tile_serve(l, n); tend(); tile_experts(l, 0, n); before = run; post(); wide_gpu[3] += clock_ms() - z_;
    }
    id<MTLCommandBuffer> end_ = run; post(); tile_wait(end_); orders_gone(); in_tiles = wide_now = false; ng_n[0] = ng_n[1] = 0; open_layer = LAYERS; box_ticket = flag_said / 2 + 1; breathe(begun);
}

static struct { uint8_t *at; uint64_t bytes, data, many; const uint8_t *list; id<MTLBuffer> b, work; bool open; } eye;
static uint64_t eye_weight(const char *form, int layer) {
    char name[80]; const uint64_t c = (uint64_t)snprintf(name, sizeof name, form, layer); uint64_t n; head_at = eye.list; head_end = eye.at + eye.bytes;
    for (uint64_t k = 0; k < eye.many; k++) { const char *s = head_text(&n); for (uint32_t d = (uint32_t)head_n(4); d; d--) head_n(8); head_n(4); const uint64_t off = head_n(8); if (n == c && !memcmp(s, name, n)) return eye.data + off; }
    die("the image encoder has no %s", name); return 0;
}
static const char *eye_opens(const char *path) {
    struct stat st; uint64_t n, facts; const int fd = open(path, O_RDONLY); eye.at = fd < 0 || fstat(fd, &st) || st.st_size < 500000000 ? MAP_FAILED : mmap(NULL, eye.bytes = (uint64_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0); if (fd >= 0) close(fd);
    if (eye.at == MAP_FAILED) { eye.at = NULL; return "the image encoder cannot be read, or it is not complete"; }
    head_at = eye.at; head_end = eye.at + eye.bytes; if (head_n(4) != 0x46554747 || head_n(4) != 3) { munmap(eye.at, eye.bytes); eye.at = NULL; return "the image encoder is no model file"; }
    eye.many = head_n(8); for (facts = head_n(8); facts; facts--) head_text(&n), head_skip((uint32_t)head_n(4)); eye.list = head_at;
    for (uint64_t k = 0; k < eye.many; k++) { head_text(&n); for (uint32_t d = (uint32_t)head_n(4); d; d--) head_n(8); head_n(4); head_n(8); } eye.data = ((uint64_t)(head_at - eye.at) + 31) / 32 * 32; return NULL;
}
static place eye_file(uint64_t at) { return (place){eye.b, at}; }
static void eye_matrix(uint64_t w, uint32_t in, uint32_t out, place x, place y, uint32_t rows) {
    const struct { int32_t in, one; uint64_t row, all, all2; int32_t one2; uint64_t x0, x1, x2, x3; int32_t out, rows; int16_t r2, r3; } a = {(int32_t)in, 1, in * 2, (uint64_t)in * 2 * out, (uint64_t)in * 2 * out, 1, 4, in * 4, (uint64_t)in * rows * 4, (uint64_t)in * rows * 4, (int32_t)out, (int32_t)rows, 1, 1};
    K(V_MATRIX); C(0, &a, sizeof a); B(1, eye_file(w), 0); B(2, x, 0); B(3, y, 0); T(8192); G((rows + 31) / 32, (out + 63) / 64, 1, 128, 1, 1);
}
static void eye_step(int kernel_, place a, place b, place c, uint32_t wide, uint32_t rows) { const uint32_t v[3] = {wide, rows, 0}; K(kernel_); C(0, v, 12); B(1, a, 0); if (b.b) B(2, b, 0); if (c.b) B(3, c, 0); E(wide, rows, 1, 256); }
static void eye_norm(uint64_t w, place x, place y, uint32_t rows) { const struct { uint32_t wide, rows; float least; } a = {1024, rows, 1e-6f}; K(V_NORM); C(0, &a, 12); B(1, x, 0); B(2, eye_file(w), 0); B(3, y, 0); T(32); G(rows, 1, 1, 256, 1, 1); }
static bool look_at(const ds4_image *image, ds4_vision_embedding *out, char *err, size_t n) {
    if (!eye.open) { say_error(err, n, "vision encoder is not loaded"); return false; } memset(out, 0, sizeof *out); ds4_deepseek4_image_patches p = {0}; if (!ds4_image_preprocess_deepseek41(&p, image, err, n)) return false;
    const uint32_t high = p.grid_height, wide = p.grid_width, rows = high * wide, made = ((high + 2) / 3) * ((wide + 2) / 3), row[2] = {rows, wide}, grid[3] = {high, wide, made}; uint64_t used = 0; const place none = {nil, 0};
    static const uint32_t size[13] = {588, 1024, 1024, 3072, 1024, 1024, 1024, 1024, 5632, 2816, 9216, WIDE, WIDE}; place m[13]; for (int i = 0; i < 13; i++) m[i].at = used, used += ((uint64_t)(i < 10 ? rows : made) * size[i] * 4 + 255) / 256 * 256;
    eye.work = [gpu newBufferWithLength:used options:MTLResourceStorageModeShared]; eye.b = [gpu newBufferWithBytesNoCopy:eye.at length:(eye.bytes + 16383) / 16384 * 16384 options:MTLResourceStorageModeShared deallocator:nil]; float *to = malloc((size_t)made * WIDE * 4);
    if (!eye.work || !eye.b || !to) { eye.work = eye.b = nil; free(to); ds4_deepseek4_image_patches_free(&p); say_error(err, n, "no memory for the picture"); return false; } for (int i = 0; i < 13; i++) m[i].b = eye.work;
    memcpy(at_(m[0]), p.patches, (size_t)rows * 588 * 4); place a = m[1], b = m[2]; const place all = m[3], q = m[4], k = m[5], v = m[6], seen = m[7], up = m[8], mid = m[9];
    eye_step(V_ROUND, m[0], none, none, 588, rows); eye_matrix(eye_weight("vision.patch_embed.proj.weight", 0), 588, 1024, m[0], a, rows); eye_step(V_ADD_BIAS, a, eye_file(eye_weight("vision.patch_embed.proj.bias", 0)), none, 1024, rows); eye_step(V_ROUND, a, none, none, 1024, rows);
    for (int l = 0; l < 32; l++) {
        eye_norm(eye_weight("vision.blocks.%d.norm1.weight", l), a, b, rows); eye_step(V_ROUND, b, none, none, 1024, rows); eye_matrix(eye_weight("vision.blocks.%d.attn.wqkv.weight", l), 1024, 3072, b, all, rows);
        K(V_THREE); C(0, row, 8); B(1, all, 0); B(2, eye_file(eye_weight("vision.blocks.%d.attn.wqkv.bias", l)), 0); B(3, q, 0); B(4, k, 0); B(5, v, 0); G(rows, 16, 1, 32, 1, 1);
        const struct { uint32_t rows; float scale; } look_ = {rows, .125f}; K(V_LOOK); C(0, &look_, 8); B(1, q, 0); B(2, k, 0); B(3, v, 0); B(4, seen, 0); G(rows, 16, 1, 32, 1, 1); eye_step(V_ROUND, seen, none, none, 1024, rows);
        eye_matrix(eye_weight("vision.blocks.%d.attn.wo.weight", l), 1024, 1024, seen, b, rows); eye_step(V_BIAS_ADD, b, eye_file(eye_weight("vision.blocks.%d.attn.wo.bias", l)), a, 1024, rows); eye_step(V_ROUND, b, none, none, 1024, rows); post();
        eye_norm(eye_weight("vision.blocks.%d.norm2.weight", l), b, a, rows); eye_step(V_ROUND, a, none, none, 1024, rows); eye_matrix(eye_weight("vision.blocks.%d.mlp.w1.weight", l), 1024, 5632, a, up, rows); eye_step(V_ROUND, up, none, none, 5632, rows);
        eye_step(V_SWIGLU, up, mid, none, 2816, rows); eye_matrix(eye_weight("vision.blocks.%d.mlp.w2.weight", l), 2816, 1024, mid, a, rows); eye_step(V_ROUND, a, none, none, 1024, rows); eye_step(V_ADD, a, b, none, 1024, rows); post();
    }
    eye_norm(eye_weight("vision.norm.weight", 0), a, b, rows); eye_step(V_ROUND, b, none, none, 1024, rows); K(V_THREE_BY_THREE); C(0, grid, 12); B(1, b, 0); B(2, m[10], 0); E(9216, made, 1, 256);
    eye_matrix(eye_weight("aligner.w1.weight", 0), 9216, WIDE, m[10], m[11], made); eye_step(V_GELU, m[11], eye_file(eye_weight("aligner.w1.bias", 0)), m[12], WIDE, made);
    eye_matrix(eye_weight("aligner.w2.weight", 0), WIDE, WIDE, m[12], m[11], made); eye_step(V_ADD_BIAS, m[11], eye_file(eye_weight("aligner.w2.bias", 0)), none, WIDE, made); eye_step(V_ROUND, m[11], none, none, WIDE, made);
    id<MTLCommandBuffer> last = run; post(); tile_wait(last); orders_gone(); memcpy(to, at_(m[11]), (size_t)made * WIDE * 4); eye.work = eye.b = nil;
    *out = (ds4_vision_embedding){.data = to, .token_count = made, .layout = 1, .grid_width = p.llm_grid_width, .grid_height = p.llm_grid_height, .width = image->width, .height = image->height, .content_width = p.content_width, .content_height = p.content_height}; memcpy(out->fingerprint, image->fingerprint, 32);
    ds4_deepseek4_image_patches_free(&p); return true;
}
bool ds4_engine_has_vision(ds4_engine *e) { return eye.open; }
const char *ds4_pack_vision_file(void) { static char p[1200]; snprintf(p, sizeof p, "%s/vision/DeepSeek-V4.1-Flash-1214-Vision.gguf", pack); struct stat st; return !stat(p, &st) && st.st_size > 500000000 ? p : NULL; }
const char *ds4_engine_set_vision(ds4_engine *e, const char *path) { const char *wrong = NULL; if (path && *path && !eye.at) wrong = eye_opens(path); eye.open = path && *path && !wrong; return wrong; }
int ds4_engine_vision_encode_file(ds4_engine *e, const char *p, ds4_vision_embedding *o, char *err, size_t n) { ds4_image i = {0}; if (!ds4_image_decode_file(&i, p, err, n)) return 0; const bool ok = look_at(&i, o, err, n); ds4_image_free(&i); return ok; }
int ds4_engine_vision_encode_memory(ds4_engine *e, const uint8_t *p, size_t c, ds4_vision_embedding *o, char *err, size_t n) { ds4_image i = {0}; if (!ds4_image_decode_memory(&i, p, c, err, n)) return 0; const bool ok = look_at(&i, o, err, n); ds4_image_free(&i); return ok; }
void ds4_vision_embedding_free(ds4_vision_embedding *v) { if (v) free(v->data), memset(v, 0, sizeof *v); }
enum { PICTURE_WORD = 129264 };
int ds4_prompt_append_vision(ds4_engine *e, ds4_tokens *t, ds4_vision_span *s, ds4_vision_embedding *v, char *err, size_t n) {
    ds4_deepseek4_image_layout y = {0}; if (!eye.open || !v->data || v->layout != 1) return !say_error(err, n, "invalid vision prompt input"); if (!ds4_deepseek41_image_layout_build(&y, v->grid_height, v->grid_width, err, n)) return 0;
    const uint16_t *between[5] = {(const uint16_t *)(eye.at + eye_weight("image_start", 0)), NULL, NULL, (const uint16_t *)(eye.at + eye_weight("image_newline", 0)), (const uint16_t *)(eye.at + eye_weight("image_end", 0))}; float *all = malloc((size_t)y.token_count * WIDE * 4); if (!all) die("no memory for a picture");
    for (uint32_t r = 0, p = 0; r < y.token_count; r++) { float *to = all + (uint64_t)r * WIDE; const uint16_t *b = between[y.types[r]]; if (!b) memcpy(to, v->data + (uint64_t)y.perm[p++] * WIDE, WIDE * 4); else for (int i = 0; i < WIDE; i++) { const uint32_t u = (uint32_t)b[i] << 16; memcpy(to + i, &u, 4); } }
    free(v->data); v->data = all; v->token_count = y.token_count; v->layout = v->grid_width = v->grid_height = 0; *s = (ds4_vision_span){.token_start = (uint32_t)t->len, .embedding = *v}; for (uint32_t i = 0; i < y.token_count; i++) ds4_tokens_push(t, PICTURE_WORD); memset(v, 0, sizeof *v); ds4_deepseek4_image_layout_free(&y); return 1;
}
int ds4_prompt_plan_deepseek41_image(ds4_engine *e, ds4_tokens *t, ds4_vision_span *s, const uint8_t *p, size_t c, const ds4_vision_embedding *known_, char *err, size_t n) {
    ds4_vision_embedding m = {0}; uint32_t cols, rows; ds4_deepseek4_image_layout y = {0}; if (!eye.open) return 0; if (known_) m = *known_, m.data = NULL, cols = m.grid_width, rows = m.grid_height;
    else { ds4_image i = {0}; if (!ds4_image_decode_memory(&i, p, c, err, n)) return 0; const int ok = ds4_deepseek41_image_grid(&i, &cols, &rows, err, n); m.width = i.width; m.height = i.height; memcpy(m.fingerprint, i.fingerprint, 32); ds4_image_free(&i); if (!ok) return 0; }
    if (!ds4_deepseek41_image_layout_build(&y, rows, cols, err, n)) return 0; m.token_count = y.token_count; m.layout = m.grid_width = m.grid_height = 0; ds4_deepseek4_image_layout_free(&y); *s = (ds4_vision_span){.token_start = (uint32_t)t->len, .embedding = m}; for (uint32_t i = 0; i < m.token_count; i++) ds4_tokens_push(t, PICTURE_WORD); return 1;
}
int ds4_chat_append_multimodal_message(ds4_engine *e, ds4_tokens *t, const char *role, const char *const *parts, ds4_vision_embedding *v, size_t c, ds4_vision_span *s, char *err, size_t n) {
    if (!c) { ds4_chat_append_message(e, t, role, parts[0]); return 1; } const bool tool = !strcmp(role, "tool") || !strcmp(role, "function"); if (!tool && strcmp(role, "user")) return !say_error(err, n, "multimodal messages require a supported user or tool role");
    const int was = t->len; ds4_tokens_push(t, USER); if (tool) words("<tool_result>", 13, t);
    for (size_t i = 0; i <= c; i++) {
        const char *x = parts[i] ?: ""; if (tool) tool_words(x, t); else words(x, strlen(x), t); if (i == c) break;
        if (!ds4_prompt_append_vision(e, t, &s[i], &v[i], err, n)) { for (size_t j = 0; j < i; j++) v[j] = s[j].embedding, memset(&s[j], 0, sizeof s[j]); t->len = was; return 0; }
    }
    if (tool) words("</tool_result>", 14, t); return 1;
}

struct ds4_engine { int open; };
static struct ds4_engine the_engine;
static draw_rule rule_now(void){return (draw_rule){temperature,top_p,min_p,shy,top_k};}
static place ring_of(int i) { return i<LAYERS ? window_kv[i] : d_window[i-LAYERS]; }
static int rows_at(int n) { return n<WINDOW?n:WINDOW; }
static void transfer_mark(int m,bool load) {
    const int n=mark[m].at, rows=rows_at(n);
    for(int i=0;i<MARK_KV;i++) {

        for(int j=0;j<rows;j++){
            uint32_t *x=at_(ring_of(i))+((n-rows+j)&(RING-1))*KEYVALUE;
            uint16_t *y=mark[m].kv[i][j];
            if(load)for(int k=0;k<KEYVALUE;k++)x[k]=(uint32_t)y[k]<<16;
            else for(int k=0;k<KEYVALUE;k++)y[k]=(uint16_t)(x[k]>>16);
        }
    }
    for(int i=0;i<6;i++){
        uint8_t *x=(uint8_t*)at_(pool_ring)+(i/2+(i%2)*OWNERS)*(uint64_t)POOL+((n-1)&(RING-2))*2048ull;
        uint8_t *y=(uint8_t*)mark[m].pool[i];
        memcpy(load?x:y,load?y:x,2048);
    }
    if(load){the_session.seen=first_cut=n;oldest=0;}
}
static int mark_here(void) {
    int m=-1; double least=INFINITY;
    for(int i=0;i<MARKS-1&&m<0;i++) if(mark[i].at==history_n||!mark[i].at)m=i;
    if(m<0) for(int i=0;i<MARKS-1;i++){
        int before=0, behind=history_n; for(int j=0;j<MARKS-1;j++) if(mark[j].at<mark[i].at)before=mark[j].at>before?mark[j].at:before; else if(mark[j].at>mark[i].at&&mark[j].at<behind)behind=mark[j].at;
        const double missed=(mark[i].at-before)*log((history_n-mark[i].at+64.)/(history_n-behind+64.)); if(missed<least)least=missed,m=i;
    }
    mark[m].at=history_n;transfer_mark(m,false);return m;
}
static int go_back(int n) {
    now_talk->stopped_at = 0;
    if (n <= now_talk->branched_at) now_talk->branched_at=0;
    if (n < now_talk->last_tile) now_talk->last_tile=0;
    if (n < now_talk->interior) now_talk->interior = 0;
    int best=-1;
    for(int i=0;i<MARKS;i++){
        if(mark[i].at>n)mark[i].at=0;
        else if(mark[i].at && (best<0||mark[i].at>mark[best].at))best=i;
    }
    if(n>=first_cut)return n;
    if(best<0){first_cut=oldest=the_session.seen=0;return 0;}
    odds_n=0;transfer_mark(best,true);return mark[best].at;
}
static void written_through(int end) {

    if(first_cut<end-(RING-WINDOW))first_cut=end-(RING-WINDOW);
}
static void known_words(int from) { said.len = from < said.len ? from : said.len; for (int i = said.len; i < history_n; i++) ds4_tokens_push(&said, history[i]); }
static void let_others(const ds4_session *s, double piece_ms);
uint64_t ds4_session_rows_read(ds4_session *s) { return ((talk *)(void *)s)->logical_rows; }
static bool read_from(int at, int n, bool resumed, bool may_pause) {
    const int from=at; const bool again=resumed;
    if (may_pause && !resumed && at) history_n=at, mark_here();
    for (;;) {
        odds_n=0; window_now=WINDOW; way_of_writing=what_is_written(from-1);
        for (int i=0;i<ROWS;i++) row_worth[i]=row_reach[i]=1;
        if (n-at<16) break;
        const double started=clock_ms(); said_from=ds4_aside ? n : his_words(history,n); exact_to = exact_first < n ? exact_first : n; if (ds4_whole) while (exact_to < n && history[exact_to] != USER) exact_to++;
        at=read_text(history,at,n-at-2,n,resumed,may_pause);
        if (at<0) {
            const int tile=now_talk->last_tile ? now_talk->last_tile : now_talk->interior, kept=may_pause && !pictures && tile>=from+!again ? tile : 0;
            the_session.seen=n+RING; first_cut=n; the_session.live=false; next_sure=-1; odds_n=0;
            if (kept) { restore_windows(kept); first_cut=kept+1; history_n=now_talk->stopped_at=kept; }
            else history_n=go_back(from);
            return false;
        }
        if (at==n-2) break;

        the_session.live=false;
        let_others(&the_session,clock_ms()-started);
        resumed=true;
    }
    if(n-from>HALF_T+2)first_cut=n-2;
    decides = .03f; for (int k; at < n; at += k) { k = n - at < ROWS ? n - at : ROWS; if (n - at == ROWS + 1) k = ROWS - 1; const int real = k; if (k < 2) history[at + 1] = 0; one_pass(at, k); waits = waited_rows = 0; the_session.row = real - 1; odds_at = at; odds_n = k = real; }
    decides = 1; now_talk->logical_rows += (uint64_t)(n-from);
    history_n = n; now_talk->stopped_at = 0; the_session.seen = n + 1; written_through(the_session.seen); the_session.live = true; next_sure = -1; return true;
}
static int go_back(int n);
static bool read_on(int at,int n) { if (at && now_talk->stopped_at) at = go_back(at); return read_from(at,n,false,false); }

static talk *inside, *at_work = &first_talk; static int deep; static void turn_to(const ds4_session *s), nobody(void);
static void visit_over(talk **was) { now_talk = *was; }
int (*ds4_me)(void); void (*ds4_sleep)(void), (*ds4_wake)(int);
static struct { talk *t; int task; } turns[TALKS]; static int turns_n; static int line_first(void);
static void gpu_free(void) {
    inside = NULL; if (!ds4_wake) return; if (!turns_n) { const int w = line_first(); if (w >= 0) ds4_wake(w); return; }
    inside = turns[0].t; const int w = turns[0].task; memmove(turns, turns + 1, sizeof *turns * (size_t)--turns_n); ds4_wake(w);
}
static void turn_over(int *x) { if (!--deep) gpu_free(); }
static int turn_of(const ds4_session *s) {
    if (inside && (const void *)inside != s && ds4_sleep) { if (turns_n == TALKS) die("too many wait for the GPU"); turns[turns_n].t = (talk *)(uintptr_t)s; turns[turns_n++].task = ds4_me(); while ((const void *)inside != s) ds4_sleep(); }
    inside = (talk *)(uintptr_t)s; deep++; turn_to(s); return 0;
}
#define VISIT(s) talk *was_ __attribute__((cleanup(visit_over))) = now_talk; now_talk = (talk *)(uintptr_t)(s)
#define TURN(s) int turn_ __attribute__((cleanup(turn_over))) = turn_of(s)
const ds4_tokens *ds4_session_tokens(ds4_session *s) { VISIT(s); return &said; }
int ds4_session_pos(ds4_session *s) { VISIT(s); return history_n; }
int ds4_session_ctx(ds4_session *s) { return s->ctx; }
int ds4_session_common_prefix(ds4_session *s, const ds4_tokens *p) { VISIT(s); int i = 0; while (i < history_n && i < p->len && history[i] == p->v[i]) i++; return i; }
bool ds4_session_checkpoint_valid(const ds4_session *s) { VISIT(s); return history_n > 0; }
void ds4_session_invalidate(ds4_session *s) { TURN(s);
    prefix_only(0);now_talk->branched_at=now_talk->interior=now_talk->last_tile=now_talk->stopped_at=history_n=said.len=pictures=first_cut=oldest=s->seen=0;
    for(int i=0;i<MARKS;i++)mark[i].at=0;
    s->live=false;next_sure=-1;odds_n=0;
}
void ds4_session_rewind(ds4_session *s,int n){ TURN(s);
    if(n>=history_n)return;
    if(n<=0){ds4_session_invalidate(s);return;}
    while(pictures&&picture[pictures-1].at>=n)pictures--;
    if (n >= odds_at && n < odds_at + odds_n && n >= first_cut) {
        go_back(n); words_back(history_n, n); given_back += (uint64_t)(history_n - n); history_n = n; next_sure = -1; s->live = n > odds_at; s->row = n - odds_at - 1; known_words(n); return;
    }
    odds_n=0;const int owner=own_from<n?own_from:n;int from=go_back(n);
    s->live=false;next_sure=-1;
    int seam=now_talk->last_tile;
    if (!seam || n<seam+HALF_T+2) seam=now_talk->interior;
    if (!pictures && seam>from && n>=seam+HALF_T+2) { restore_windows(seam);from=seam; }
    else seam=0;
    if(from<n){
        prefix_only(from);
        for(int i=0;i<pictures;i++)if(picture[i].at+picture[i].n>from&&!picture[i].rows){history_n=from;known_words(from);return;}
        history_n=from;
        if(!read_from(from,n,seam!=0,false)){prefix_only(history_n);known_words(0);return;}
    }
    history_n=n;prefix_only(n);if(from<n){own_from=owner;bare_n=0;memset(bare_last,0,sizeof bare_last);listings_noted(0,owner);}known_words(n);
}
static void odds_wanted(const ds4_session *s) { if (s->live) return; TURN(s); if (history_n) read_on(history_n - 1, history_n); }

int ds4_session_interior(ds4_session *s, int common, int count) {
    VISIT(s);

    if (!pictures && count > 0 && common == count && count == own_from && count < history_n) {
        if (count >= first_cut) return count;
        for (int i = 0; i < MARKS; i++) if (mark[i].at == count) return count;
    }
    int seam=now_talk->last_tile;
    if (!seam || common<seam || count<=seam+HALF_T+2) seam=now_talk->interior;
    if (!seam || pictures || common<seam || count<=seam+HALF_T+2 || common>=first_cut) return 0;
    for (int i=0;i<MARKS;i++) if (mark[i].at>=seam && mark[i].at<=common) return 0;
    return seam;
}

int ds4_session_reach(ds4_session *s, int common, int count) {
    int to = ds4_session_interior(s, common, count); VISIT(s); if (!now_talk->stopped_at && common >= first_cut) return common;
    for (int i = 0; i < MARKS; i++) if (mark[i].at <= common && mark[i].at > to) to = mark[i].at;
    return to;
}
static int sync_words(ds4_session *s, const ds4_tokens *p, char *err, size_t n) {
    if (p->len >= s->ctx) return say_error(err, n, "the text has %d tokens, the context %d", p->len, s->ctx); if (p->len < 1) return say_error(err, n, "nothing to read");
    int common = ds4_session_common_prefix(s, p);
    int seam = ds4_session_interior(s, common, p->len);
    if (seam == p->len) {
        ds4_session_rewind(s, seam);
        seam = 0;
    }
    if (common == p->len && common == history_n) { odds_wanted(s); return 0; }
    if (common == p->len) common--;
    int from = common < history_n || !s->live ? go_back(common) : common;
    if (seam) { restore_windows(seam); from=seam; }
    const bool cut_text = from < history_n, replaced_message = common < own_from;
    if (cut_text) prefix_only(from);
    pending_at = next_sure = -1; history_n = from; for (int i = 0; i < pictures; i++) if (picture[i].at + picture[i].n > from && !picture[i].rows) return say_error(err, n, "the picture has to be looked at again"); memcpy(history + from, p->v + from, sizeof(int) * (size_t)(p->len - from));
    if (tell_read) tell_read(tell_read_to, "prefill_chunk", from, p->len); known_words(from);

    int fork_at = 0; if (cut_text && !pictures && replaced_message && common < p->len - 1 && common - from > HALF_T + 2) { int k = p->len - 1; while (k > from + HALF_T + 2 && k >= p->len - HALF_T && history[k] != USER) k--; if (k > from + HALF_T + 2 && k < common && history[k] == USER) { if (k == now_talk->branched_at) fork_at = k; now_talk->branched_at = k; } }
    if (!read_from(from, fork_at ? fork_at : p->len, seam != 0, true) || (fork_at && !read_from(fork_at, p->len, false, true))) { prefix_only(history_n); known_words(0); say_error(err,n,"interrupted"); return DS4_SESSION_SYNC_INTERRUPTED; }
    known_words(from); if (common > from) prefix_only(common); for (int i = common; i < history_n; i++) word_noted(i, NULL); listings_noted(common, history_n); own_from = history_n; mark_here(); if (tell_read) tell_read(tell_read_to, "prefill_chunk", p->len, p->len); return 0;
}
int ds4_session_sync_multimodal(ds4_session *s, const ds4_tokens *p, const ds4_vision_span *v, size_t c, char *err, size_t n) { TURN(s);
    if (c > PICTURES) return say_error(err, n, "more than %d pictures", PICTURES); int same = 0; while (same < pictures && same < (int)c && picture[same].at == (int)v[same].token_start && picture[same].n == (int)v[same].embedding.token_count && !memcmp(picture[same].sign, v[same].embedding.fingerprint, 32)) same++;
    int other = same < pictures ? picture[same].at : INT32_MAX; if (same < (int)c && (int)v[same].token_start < other) other = (int)v[same].token_start; if (other < history_n) ds4_session_rewind(s, other);
    pictures = (int)c; for (size_t i = 0; i < c; i++) { picture[i].at = (int)v[i].token_start; picture[i].n = (int)v[i].embedding.token_count; picture[i].rows = v[i].embedding.data; memcpy(picture[i].sign, v[i].embedding.fingerprint, 32); }
    const int wrong = sync_words(s, p, err, n); for (int i = 0; i < pictures; i++) picture[i].rows = NULL; return wrong;
}
int ds4_session_sync(ds4_session *s, const ds4_tokens *p, char *err, size_t n) { TURN(s); return ds4_session_sync_multimodal(s, p, NULL, 0, err, n); }
static void ways_of_drawing(float t, int k, float p, float m) { temperature = t; top_k = k; top_p = p <= 0 ? 1 : p; min_p = m; }
static const float *odds_now(void) { return odds_rows() + (uint64_t)the_session.row * WORDS; }
int ds4_session_argmax_excluding(ds4_session *s, int not_) { odds_wanted(s); VISIT(s); const float *o = shyly(odds_now(), 0, -1); int b; for (;;) { b = -1; for (int i = 0; i < WORDS; i++) if (i != not_ && (b < 0 || o[i] > o[b])) b = i; if (!history_n || !echo_of(history[history_n - 1], b)) return b; o = exclude_score(o, b); } }
int ds4_session_argmax(ds4_session *s) { VISIT(s); return ds4_session_argmax_excluding(s, -1); }
int ds4_session_sample(ds4_session *s, float t, int k, float p, float m, uint64_t *rng) { odds_wanted(s); VISIT(s);
    ways_of_drawing(t,k,p,m);
    if(next_sure>=0){

        const draw_rule want=rule_now();
        if(!memcmp(&want,&extra_rule,sizeof want))return next_sure;
        pending_at=next_sure=-1;
    }
    cut c=answer_space; if (rng && *rng) dice = *rng; const float *z = cut_behind(shyly(odds_now(), 0, -1), history_n ? history[history_n - 1] : -1, &c); pending_at = -1; circle_held(history_n, z, &c); float x = throw_dice();
    if (rng) *rng = dice; for (int i = 0; i < c.n; i++) if ((x -= c.p[i]) <= 0) return c.id[i]; return c.id[c.n - 1];
}
int ds4_session_eval(ds4_session *s, int w, char *err, size_t n) { TURN(s); if (history_n + 2 >= s->ctx) return say_error(err, n, "the context is full");
    if (history_n >= odds_at && history_n < odds_at + odds_n && history[history_n] == w) { record_cost(history_n, nats[history_n]); s->row = history_n++ - odds_at; s->live = true; next_sure = -1; asked_again++; known_words(history_n - 1); return 0; }
    odds_wanted(s); const float *z = odds_now(); if (w != next_sure) pending_at = -1; history[history_n] = w; word_noted(history_n, history_n ? z : NULL); read_on(history_n, history_n + 1); known_words(history_n - 1); return 0; }
static int first_word(ds4_session *s, int first) {
    const int at = history_n, old = at > odds_at && at < odds_at + odds_n && history[at] == first ? at - odds_at : 0; history[at] = first; if (first != next_sure) pending_at = -1; word_noted(at, at ? odds_rows() + (uint64_t)s->row * WORDS : NULL); return old;
}
static int words_out(ds4_session *s, int at, int got, int written, int eos, uint64_t *rng, int *out) {
    history_n = at + got; if (written) s->seen = at + written; written_through(s->seen); s->row = last_row; s->live = true; next_sure = history[history_n]; extra_rule = rule_now(); if (rng) *rng = dice;
    memcpy(out, history + at, sizeof(int) * (size_t)got); for (int i = 0; i < got; i++) if (out[i] == eos) { ds4_session_rewind(s, at + i + 1); known_words(at); return i + 1; } known_words(at); return got;
}
static int room_for_words(const ds4_session *s, int most, int cap) { int r = s->ctx - history_n - 8; if (most < r) r = most; return cap < r ? cap : r; }
static void round_alone(ds4_round *x, char *err, size_t n) { ds4_session *const s = x->session; TURN(s);
    const int room_ = room_for_words(s, x->most, x->cap); if (room_ < 1) { say_error(err, n, "the context is full"); x->got = -1; return; }
    if (!s->live && history_n) read_on(history_n - 1, history_n); ways_of_drawing(x->temperature, x->top_k, x->top_p, x->min_p); if (x->rng && *x->rng) dice = *x->rng;
    const int at = history_n, old = first_word(s, x->first), got = old ? rows_again(old, room_) : round_of_words(at, room_); x->got = words_out(s, at, got, old ? 0 : open_rows, x->eos, x->rng, x->out);
}

static uint64_t rounds_shared, rows_shared;
static int rounds_of(ds4_round **q, int count, char *err, size_t n) {
    static int first_one; int wrong = 0;
    for (int from = 0; from < count; from += ROWS) {
        const int m = count - from < ROWS ? count - from : ROWS; static set_out b[ROWS]; static ds4_round *of[ROWS]; static int olds[ROWS]; int going = 0, row = 0;
        if (m == 1) { inside = (talk *)q[from]->session; round_alone(q[from], err, n); continue; }
        first_one++; static const int *copies[ROWS]; static int many[ROWS], kinds[ROWS];
        for (int i = 0; i < m; i++) {
            ds4_round *x = q[from + (i + first_one) % m]; ds4_session *s = x->session; inside = (talk *)s; now_talk = inside;
            const int room_ = room_for_words(s, x->most, x->cap); if (room_ < 1) { wrong = say_error(err, n, "the context is full"); x->got = -1; continue; }
            if (!s->live && history_n) { turn_to(s); read_on(history_n - 1, history_n); } ways_of_drawing(x->temperature, x->top_k, x->top_p, x->min_p); if (x->rng && *x->rng) dice = *x->rng;
            const int at = history_n, old = first_word(s, x->first); if (old) { x->got = words_out(s, at, rows_again(old, room_), 0, x->eos, x->rng, x->out); continue; }
            way_of_writing = what_is_written(at); look_for_circles(at); int c, kind; const int *copy_ = copy_at(at, room_, &c, &kind);
            if (c > 5) { turn_to(s); const int got = wide_round(at, copy_, c, kind); x->got = words_out(s, at, got, open_rows, x->eos, x->rng, x->out); continue; }
            b[going].at = at; b[going].dice = dice; b[going].way = way_of_writing; copies[going] = copy_; many[going] = c; kinds[going] = kind; olds[going] = room_; of[going++] = x;
        }
        if (!going) continue; nobody(); int way = 0; whose_n = 0;
        for (int i = 0; i < going; i++) {
            ds4_round *x = of[i]; now_talk = inside = (talk *)x->session; ways_of_drawing(x->temperature, x->top_k, x->top_p, x->min_p); dice = b[i].dice; way_of_writing = b[i].way; if (way_of_writing > way) way = way_of_writing;
            const int left = ROWS - row - (going - i - 1) * (ROWS / going), most_ = many[i] || going == 1 || (going == 2 && !way_of_writing) ? left : 1;
            b[i] = round_begins(b[i].at, olds[i], row, most_, copies[i], many[i], kinds[i], going == 1, false); rows_of(b[i].at, b[i].k); row += b[i].k;
        }
        const double t0 = clock_ms(); way_of_writing = way; rows_pass(); memset(row_inside, 0, sizeof row_inside); memcpy(lacks_, row_lacks, sizeof lacks_); ms_check += clock_ms() - t0; rounds++; rounds_shared += going > 1; rows_shared += going > 1 ? (uint64_t)row : 0;
        for (int i = 0; i < going; i++) memcpy(((talk *)of[i]->session)->odds_kept[0], (const float *)at_(out_odds) + (uint64_t)b[i].row * WORDS, (size_t)b[i].k * WORDS * 4);
        for (int i = 0; i < going; i++) {
            nobody(); ds4_round *x = of[i]; ds4_session *s = x->session; now_talk = inside = (talk *)s; ways_of_drawing(x->temperature, x->top_k, x->top_p, x->min_p); dice = b[i].dice; s->row = 0; s->live = false; open_rows = b[i].k < 2 ? 2 : b[i].k;
            const int got = round_ends(&b[i], now_talk->odds_kept[0], false, false); x->got = words_out(s, b[i].at, got, open_rows, x->eos, x->rng, x->out);
        }
        nobody();
    }
    return wrong;
}

enum { WANTS = -2 };
static ds4_round *line[TALKS]; static int line_n, talks_open; static char line_err[200];
void (*ds4_yield)(void);
static void line_served(void) {
    static ds4_round *q[TALKS]; const int n = line_n; talk *const was = inside; memcpy(q, line, sizeof *q * (size_t)n); line_n = 0; if (!deep++) inside = (talk *)q[0]->session;
    rounds_of(q, n, line_err, sizeof line_err); for (int i = 0; i < n && ds4_wake; i++) ds4_wake(q[i]->task); if (--deep) inside = was; else gpu_free();
}
static int line_first(void) { return line_n ? line[0]->task : -1; }
int ds4_session_eval_speculative(ds4_session *s, int first, int most, int eos, float t, int k, float p, float m, uint64_t *rng, int *out, int cap, char *err, size_t n) {
    ds4_round me = {.session = s, .first = first, .most = most, .eos = eos, .top_k = k, .temperature = t, .top_p = p, .min_p = m, .rng = rng, .out = out, .cap = cap, .got = WANTS, .task = ds4_me ? ds4_me() : 0}; line[line_n++] = &me; ((talk *)s)->wrote_at = clock_ms();
    while (me.got == WANTS) { if (inside) { ds4_sleep(); continue; } if (talks_open > 1 && ds4_yield) { ds4_yield(); if (me.got != WANTS || inside) continue; } line_served(); }
    if (me.got < 0) say_error(err, n, "%s", line_err); return me.got;
}
int ds4_sessions_eval_rounds(ds4_round *q, int count, char *err, size_t n) { static ds4_round *each[TALKS]; if (count > TALKS) return say_error(err, n, "too many conversations"); for (int i = 0; i < count; i++) each[i] = q + i; if (count < 1) return 0; TURN(q[0].session); return rounds_of(each, count, err, n); }
static int line_length(void) { return line_n + turns_n; }
static bool others_write(void) { if (line_length()) return true; for (int i = 0; i < TALKS && talks_open > 1; i++) if (talk_of[i] && talk_of[i] != now_talk && talk_of[i]->open && clock_ms() - talk_of[i]->wrote_at < 3000) return true; return false; }
void ds4_read_pieces(int words_) { piece_ = words_ < 256 ? 256 : words_ > STRETCH ? STRETCH : words_ / TILE * TILE; }
static void let_others(const ds4_session *s, double piece_ms) {
    if (turns_n) {
        if (line_n) line_served();
        const int depth=deep; deep=0; gpu_free(); turn_of(s); deep=depth;
    }
    const double until=clock_ms()+piece_ms/2;
    while (line_n && clock_ms()<until) { line_served(); if (ds4_yield) ds4_yield(); }
    turn_to(s);
}

enum { SAVED = 0x31343231, SAVED_FORM = 7 };
static uint64_t saved_bytes(int n,int live) {
    uint64_t b=32+8+20ull*n+MARK_KV*(uint64_t)rows_at(n)*KEYVALUE*2+sizeof mark[0].pool;
    for(int o=0;o<OWNERS;o++)b+=(uint64_t)(o==3?n:n/2)*1280;
    return b+(live?4ull*WORDS:0);
}
uint64_t ds4_session_payload_bytes(ds4_session *s) { VISIT(s); return history_n&&!now_talk->stopped_at?saved_bytes(history_n,s->live)+(s->live&&next_sure>=0?sizeof extra_rule:0):0;}

static bool transfer_body(FILE *f,int m,int len,int live,int row,bool load,double *leave){
#define TRANSFER1341(ptr,n) do{size_t b_=(size_t)(n);if(b_ && (load?fread((ptr),1,b_,f):fwrite((ptr),1,b_,f))!=b_)return false;}while(0)
    TRANSFER1341(history,len*4ull);
    TRANSFER1341(nats,len*4ull);
    TRANSFER1341(evidence,len*4ull);
    TRANSFER1341(saved_leave,len*8ull);
    TRANSFER1341(leave,8);
    for(int i=0;i<MARK_KV;i++)TRANSFER1341(mark[m].kv[i],rows_at(len)*1024ull);
    TRANSFER1341(mark[m].pool,sizeof mark[m].pool);
    for(int o=0;o<OWNERS;o++){
        size_t c=o==3?len:len/2;
        TRANSFER1341(at_(long_kv[o]),1024*c);TRANSFER1341(at_(long_index[o]),256*c);
    }
    if(live)TRANSFER1341(at_(out_odds)+(uint64_t)row*WORDS,WORDS*4);
#undef TRANSFER1341
    return true;
}
int ds4_session_save_payload(ds4_session *s,FILE *f,char *err,size_t n) { TURN(s);
    if(!history_n||now_talk->stopped_at)return say_error(err,n,"nothing to save");
    const int m=mark_here(),open=pending_at==history_n;
    uint32_t h[8]={SAVED,SAVED_FORM,(uint32_t)history_n,WORDS,s->live,s->live?(uint32_t)(next_sure+1):0,(uint32_t)own_from,open?(uint32_t)(pending_start+1):0};
    double leave=open?pending_leave:0;
    if(!h[5])h[1]=6;
    return fwrite(h,sizeof h,1,f)==1&&transfer_body(f,m,history_n,s->live,s->row,false,&leave)&&(!h[5]||fwrite(&extra_rule,sizeof extra_rule,1,f)==1)?0:say_error(err,n,"the conversation cannot be written: %s",strerror(errno));
}

static int rebuild_ids(ds4_session *s,FILE *f,uint32_t *h,uint64_t bytes,char *err,size_t n) {
    uint32_t head=8,count=h[2];
    if(h[0]==DS4_SESSION_PAYLOAD_MAGIC){
        head=DS4_SESSION_PAYLOAD_U32_FIELDS;count=h[7];
        if(bytes<4*head || fread(h+8,4,head-8,f)!=head-8 || h[8]!=40 || h[9]!=512 ||
           h[10]!=128 || h[11]!=WORDS || ((h[12]&~0x01000000u)-0x413431u)>2)
            return say_error(err,n,"not a 1214 session");
    }else if(h[3]!=WORDS)return say_error(err,n,"different session vocabulary");
    uint64_t used=4ull*(head+(uint64_t)count);
    if(!count||count>=(uint32_t)s->ctx||bytes<=used||bytes>INT64_MAX||
       fread(history,4,count,f)!=count || fseeko(f,(off_t)(bytes-used-1),SEEK_CUR) || fgetc(f)==EOF)
        return say_error(err,n,"cannot read the saved token history");
    for(uint32_t j=0;j<count;j++)if((unsigned)history[j]>=WORDS)return say_error(err,n,"invalid saved token");

    typeof(tell_shown) display=tell_shown;tell_shown=NULL;
    const bool ok=read_on(0,(int)count);tell_shown=display;
    if(!ok){ds4_session_invalidate(s);return DS4_SESSION_SYNC_INTERRUPTED;}
    for(int j=0;j<history_n;j++)word_noted(j,NULL);
    listings_noted(0,history_n);own_from=history_n;known_words(0);mark_here();
    return 0;
}
int ds4_session_load_payload(ds4_session *s,FILE *f,uint64_t bytes,char *err,size_t n) { TURN(s);
    uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS];ds4_session_invalidate(s);
    if(bytes<32||fread(h,32,1,f)!=1)return say_error(err,n,"missing saved session header");
    if((h[0]==SAVED&&h[1]==1)||(h[0]==DS4_SESSION_PAYLOAD_MAGIC&&h[1]==DS4_SESSION_PAYLOAD_VERSION))
        return rebuild_ids(s,f,h,bytes,err,n);
    if(h[0]!=SAVED||(h[1]!=6&&h[1]!=SAVED_FORM)||h[3]!=WORDS||h[2]>=s->ctx||!h[2]||h[4]>1||
       h[5]>WORDS||h[6]>h[2]||h[7]>h[2]||saved_bytes(h[2],h[4])+(h[1]==SAVED_FORM&&h[5]?sizeof extra_rule:0)!=bytes)
        return say_error(err,n,"this conversation was saved by another engine");
    const int len=h[2];double leave;
    if(!transfer_body(f,0,len,h[4],0,true,&leave))return say_error(err,n,"the saved conversation is cut short");
    for(int i=0;i<len;i++)if((uint32_t)history[i]>=WORDS||(evidence[i]&0x7fffffffu)>(uint32_t)i)return say_error(err,n,"invalid conversation row");
    if(h[5]){
        if(h[1]==6){h[5]=h[7]=0;}
        else if(fread(&extra_rule,sizeof extra_rule,1,f)!=1)return say_error(err,n,"missing saved sampling rule");
    }
    mark[0].at=len;transfer_mark(0,true);
    history_n=len;own_from=h[6];

    bool tagged=false;
    for(int i=0;i<len;i++) if(saved_leave[i]<0){tagged=true;break;}
    if(!tagged) for(int i=0;i<own_from;i++) if(!(evidence[i]&0x7fffffffu))saved_leave[i]=-1;
    prefix_only(len);listings_noted(0,own_from);known_words(0);
    s->row=0;odds_n=0;s->live=h[4]!=0;next_sure=(int)h[5]-1;
    if(h[7]){pending_at=len;pending_start=(int)h[7]-1;pending_leave=leave;}
    return 0;
}

static const char *const log_colour[] = {"", "\x1b[90m", "\x1b[32m", "\x1b[33m", "\x1b[36m", "\x1b[33m", "\x1b[90m", "\x1b[32m", "\x1b[31m"};
bool ds4_log_is_tty(FILE *f) { const int fd = fileno(f); return fd >= 0 && isatty(fd); }
void ds4_log(FILE *f, ds4_log_type t, const char *form, ...) { va_list v; va_start(v, form); const bool c = t != DS4_LOG_DEFAULT && ds4_log_is_tty(f); if (c) fputs(log_colour[t], f); vfprintf(f, form, v); if (c) fputs("\x1b[0m", f); va_end(v); }
static void beside_me(char *to, size_t n, const char *name) {
    const char *r = getenv("DS4_ASSET_ROOT"); char me[2048], real[2048]; uint32_t z = sizeof me; if (r && *r) { snprintf(to, n, "%s/%s", r, name); if (!access(to, R_OK)) return; }
    if (!_NSGetExecutablePath(me, &z) && realpath(me, real)) { char *s = strrchr(real, '/'); if (s) *s = 0; snprintf(to, n, "%s/%s", real, name); } else snprintf(to, n, "%s", name);
}
static const char *model_file(const char *given) {
    static char p[2400]; static const char *const name = "DeepSeek-V4.1-Flash-1214.core", *const near_me[] = {"models/deepseek_1214", "../models/deepseek_1214", "../../models/deepseek_1214"}; struct stat s;
    if (given && !stat(given, &s)) { snprintf(p, sizeof p, "%s", given); if (!S_ISDIR(s.st_mode)) { char *c = strrchr(p, '/'); if (c) *c = 0; else strcpy(p, "."); } strlcat(p, "/", sizeof p); strlcat(p, name, sizeof p); if (!access(p, R_OK)) return p; }
    for (int i = 0; i < 3; i++) { beside_me(p, sizeof p, near_me[i]); strlcat(p, "/", sizeof p); strlcat(p, name, sizeof p); if (!access(p, R_OK)) return p; } return given;
}
int ds4_engine_open(ds4_engine **out, const ds4_engine_options *o) {
    char kernels[2400]; int longest = o->context_size > o->placement_ctx_hint ? o->context_size : o->placement_ctx_hint; if (longest < 32768) longest = 32768; beside_me(kernels, sizeof kernels, "kernels.metal");
    const int most = o->ssd_streaming_cache_experts ? (int)o->ssd_streaming_cache_experts : o->ssd_streaming_cache_bytes ? (int)(o->ssd_streaming_cache_bytes / EXPERT) : PLACES;
    policy = ds4_cache_resolve(&o->cache);
    cache_trace = getenv("DS4_CACHE_TRACE") != NULL;
    if (cache_trace) atexit(cache_stats);
    keep_wanted = o->keep_experts; wait_for_all = read_all = o->wait_for_every_expert; if (o->read_quickly) quick_rule = true, read_more = 1; if (o->power_percent >= 1 && o->power_percent < 100) power = o->power_percent; const char *wrong = engine_start(model_file(o->model_path), kernels, longest + 64, most); if (wrong) { fprintf(stderr, "ds4: %s\n", wrong); return 1; } the_engine.open = 1; *out = &the_engine;
    if (o->directional_steering_attn != 0 || o->directional_steering_ffn != 0) {
        FILE *d = o->directional_steering_file ? fopen(o->directional_steering_file, "rb") : NULL; own_there = d && fread(at_(own_ways), 4, LAYERS * WIDE, d) == LAYERS * WIDE; if (d) fclose(d);
        if (!own_there) { fprintf(stderr, o->directional_steering_file ? "ds4: failed to load directional steering vectors from %s\n" : "ds4: directional steering needs --dir-steering-file\n", o->directional_steering_file); return 1; }
        own_attn = o->directional_steering_attn; own_ffn = o->directional_steering_ffn; fprintf(stderr, "ds4: directional steering enabled: %s attn=%g ffn=%g\n", o->directional_steering_file, own_attn, own_ffn);
    }
    const char *say_[2] = {getenv("DS4_E5B"), getenv("DS4_BLACKFROST")}; for (int i = 0; i < 2; i++) if (say_[i] && *say_[i] && (wrong = i ? ds4_bf_set(say_[i]) : ds4_e5b_set(say_[i]))) { fprintf(stderr, "ds4: %s\n", wrong); return 1; }
    const bool named = o->vision_path && *o->vision_path; if ((wrong = ds4_engine_set_vision(&the_engine, named ? o->vision_path : ds4_pack_vision_file())) && named) { fprintf(stderr, "ds4: %s\n", wrong); return 1; }
    return 0;
}
int ds4_engine_create_with_gpu_config(ds4_engine **out, const ds4_engine_options *o, const struct ds4_gpu_config *g) { return ds4_engine_open(out, o); }
void ds4_engine_close(ds4_engine *e) {}
static size_t kept_rows(void) { return (size_t)(the_session.row + 1 > odds_n ? the_session.row + 1 : odds_n) * WORDS * 4; }
static void nobody(void) { if (!at_work) return; now_talk = at_work; if (the_session.live) memcpy(now_talk->odds_kept, at_(out_odds), kept_rows()); at_work = NULL; }
static void turn_to(const ds4_session *s) {
    if ((const void *)s != (const void *)at_work) { nobody(); now_talk = at_work = (talk *)(uintptr_t)s; if (the_session.live) memcpy(at_(out_odds), now_talk->odds_kept, kept_rows()); gram_next = gram_asked = -1; } now_talk = at_work;
}
int ds4_session_create(ds4_session **out, ds4_engine *e, int ctx) {
    int i = 0; while (i < TALKS && talk_of[i] && talk_of[i]->open) i++; if (i == TALKS) { fprintf(stderr, "ds4: %d conversations at a time are the most\n", TALKS); return 1; } if (ctx > longest_text - 64) { fprintf(stderr, "ds4: the engine was started for %d tokens of context\n", longest_text - 64); return 1; }
    if (!talk_of[i]) { talk *k = mmap(NULL, sizeof *k, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0); if (k == MAP_FAILED) { fprintf(stderr, "ds4: no memory for one more conversation\n"); return 1; } talk_of[i] = k; }
    if (!talk_of[i]->laid && !talk_lay(talk_of[i], longest_text)) { fprintf(stderr, "ds4: no memory for one more conversation\n"); return 1; }
    TURN((ds4_session *)talk_of[i]); the_session = (ds4_session){.ctx = ctx}; ds4_session_invalidate(&the_session); talks_open += !now_talk->open; now_talk->open = true; *out = &the_session; return 0;
}
void ds4_session_free(ds4_session *s) { if (!s) return; TURN(s); ds4_session_invalidate(s); talks_open--; now_talk->open = false; }
void ds4_session_set_progress(ds4_session *s, ds4_session_progress_fn f, void *to) { VISIT(s); tell_read = f; tell_read_to = to; }
void ds4_session_set_display_progress(ds4_session *s, ds4_session_progress_fn f, void *to) { VISIT(s); tell_shown = f; tell_shown_to = to; }
void ds4_session_set_cancel(ds4_session *s, ds4_session_cancel_fn f, void *from) { VISIT(s); stop_asked = f; stop_from = from; }
int ds4_session_distributed_route_ready(ds4_session *s, char *err, size_t n) { return 1; }
int ds4_session_power(ds4_session *s) { return power; }
int ds4_session_set_power(ds4_session *s, int p) { if (p < 1 || p > 100) return 1; power = p; return 0; }
float ds4_session_directional_steering_ffn(ds4_session *s) { return own_ffn; }
int ds4_session_set_directional_steering_ffn(ds4_session *s, float x) { if (!isfinite(x) || fabsf(x) > 100 || (x != 0 && !own_there)) return 1; own_ffn = x; return 0; }
bool ds4_session_rewrite_requires_rebuild(int live, int canonical, int common) { return live < 0 || canonical < 0 || common < 0 || common > live || common > canonical || common < live; }
ds4_session_rewrite_result ds4_session_rewrite_from_common(ds4_session *s, const ds4_tokens *p, int common, char *err, size_t n) { TURN(s); return ds4_session_sync(s, p, err, n) ? DS4_SESSION_REWRITE_ERROR : DS4_SESSION_REWRITE_OK; }
bool ds4_session_rewind_speculative(ds4_session *s,int n){ TURN(s);
    if(n<=0||n>history_n)return false;
    ds4_session_rewind(s,n);
    if(history_n!=n)return false;
    odds_wanted(s); return s->live;
}
static bool same_picture(int i, const ds4_vision_span *v) { return picture[i].n == (int)v->embedding.token_count && !memcmp(picture[i].sign, v->embedding.fingerprint, 32); }
bool ds4_session_vision_fingerprint_prefix_matches(const ds4_session *s, const ds4_vision_span *v, size_t n) { VISIT(s); if (!history_n || pictures > (int)n) return false; for (int i = 0; i < pictures; i++) if (!same_picture(i, &v[i])) return false; return true; }
bool ds4_session_vision_prefix_matches(const ds4_session *s, const ds4_vision_span *v, size_t n) { VISIT(s); if (!ds4_session_vision_fingerprint_prefix_matches(s, v, n)) return false; for (int i = 0; i < pictures; i++) if (picture[i].at != (int)v[i].token_start) return false; return pictures == (int)n || (int)v[pictures].token_start >= history_n; }
bool ds4_session_vision_state_matches(const ds4_session *s, const ds4_vision_span *v, size_t n) { VISIT(s); return pictures == (int)n && ds4_session_vision_prefix_matches(s, v, n); }
bool ds4_session_rebase_vision_state(const ds4_session *s, ds4_vision_span *v, size_t n) { VISIT(s); if (pictures != (int)n || !ds4_session_vision_fingerprint_prefix_matches(s, v, n)) return false; for (int i = 0; i < pictures; i++) v[i].token_start = (uint32_t)picture[i].at; return true; }
bool ds4_session_has_vision_state(const ds4_session *s) { VISIT(s); return pictures; }
void ds4_session_gpu_warmup(ds4_session *s) {}
void ds4_session_begin_sampling(ds4_session *s, float p) { VISIT(s); if(shown_n && p!=0)pending_at=next_sure=-1; shy = p; while (shown_n) shown[shown_all[--shown_n]] = false; }
void ds4_session_note_output(ds4_session *s, int w) { VISIT(s); if (shy != 0 && w >= 0 && w < WORDS && !shown[w]) shown[w] = true, shown_all[shown_n++] = w; }
int ds4_session_argmax_ignoring_eos(ds4_session *s, ds4_think_mode m) { odds_wanted(s); VISIT(s); const float *o = odds_now(); int b = -1; for (int i = 0; i < WORDS; i++) if (!ds4_token_is_stop_for_think_mode(NULL, i, m) && (b < 0 || o[i] > o[b])) b = i; return b; }
int ds4_session_eval_speculative_argmax_ignoring_eos(ds4_session *s, int first, int most, int eos, ds4_think_mode m, int *out, int cap, char *err, size_t n) { TURN(s); if (most < 1 || cap < 1) return 0; if (ds4_session_eval(s, first, err, n)) return -1; out[0] = first; return 1; }
bool ds4_session_can_eval_argmax(const ds4_session *s) { return false; }
int ds4_session_eval_argmax(ds4_session *s, int w, char *err, size_t n) { TURN(s); return ds4_session_eval(s, w, err, n) ? -1 : ds4_session_argmax(s); }
int ds4_sessions_eval_batch(ds4_decode_item *i, int c, char *err, size_t n) {
    static ds4_round q[TALKS]; static int out[TALKS]; if (c > TALKS) return say_error(err, n, "too many conversations"); for (int j = 0; j < c; j++) q[j] = (ds4_round){.session = i[j].session, .first = i[j].token, .most = 1, .cap = 1, .eos = -1, .temperature = temperature, .top_k = top_k, .top_p = top_p, .min_p = min_p, .out = out + j};
    const int wrong = ds4_sessions_eval_rounds(q, c, err, n); for (int j = 0; j < c; j++) { VISIT(i[j].session); next_sure = -1; } return wrong;
}
int ds4_sessions_eval_batch_speculative_argmax(ds4_decode_item *i, int c, int (*got)[2], int *many, char *err, size_t n) { if (ds4_sessions_eval_batch(i, c, err, n)) return 1; for (int j = 0; j < c; j++) got[j][0] = i[j].token, many[j] = 1; return 0; }
int ds4_session_token_logprob(ds4_session *s, int w, ds4_token_score *out) { odds_wanted(s); VISIT(s);
    if (!out || w < 0 || w >= WORDS) return 0; const float *o = odds_now(); float top = -INFINITY; double sum = 0; for (int i = 0; i < WORDS; i++) top = fmaxf(top, o[i]); for (int i = 0; i < WORDS; i++) sum += exp((double)o[i] - top);
    *out = (ds4_token_score){w, o[w], (float)((double)o[w] - top - log(sum))}; return 1;
}
int ds4_session_top_logprobs(ds4_session *s, ds4_token_score *out, int k) { odds_wanted(s); VISIT(s);
    cut c=answer_space; const float *o = odds_now(); double sum = 0; c.n = 0; if (k > CUT) k = CUT; for (int i = 0; i < WORDS; i++) if (c.n < k || o[i] > c.p[k - 1]) insert(&c, k, i, o[i]); for (int i = 0; i < WORDS; i++) sum += exp((double)o[i] - c.p[0]);
    for (int i = 0; i < c.n; i++) out[i] = (ds4_token_score){c.id[i], c.p[i], (float)((double)c.p[i] - c.p[0] - log(sum))}; return c.n;
}
int ds4_session_copy_logits(ds4_session *s, float *out, int cap) { odds_wanted(s); VISIT(s); const int n = cap < WORDS ? cap : WORDS; memcpy(out, odds_now(), sizeof(float) * (size_t)n); return n; }
int ds4_session_stage_payload(ds4_session *s, ds4_session_payload_file *out, char *err, size_t n) { TURN(s);
    char p[1200]; const char *t = getenv("TMPDIR"); snprintf(p, sizeof p, "%s/ds4-session-payload.XXXXXX", t && *t ? t : "."); memset(out, 0, sizeof *out); const int fd = mkstemp(p); FILE *f = fd < 0 ? NULL : fdopen(fd, "wb"); if (!f) return say_error(err, n, "failed to create staged session payload");
    int wrong = ds4_session_save_payload(s, f, err, n); const off_t at = ftello(f); if (fclose(f) && !wrong) wrong = say_error(err, n, "failed to write staged session payload"); if (wrong) { unlink(p); return 1; } out->path = strdup(p); out->bytes = (uint64_t)at; return 0;
}
int ds4_session_write_staged_payload(const ds4_session_payload_file *p, FILE *f, char *err, size_t n) {
    static char b[1 << 20]; FILE *from = p && p->path ? fopen(p->path, "rb") : NULL; if (!from) return say_error(err, n, "failed to open staged session payload"); bool ok = true; for (size_t c; ok && (c = fread(b, 1, sizeof b, from));) ok = fwrite(b, 1, c, f) == c; fclose(from); return ok ? 0 : say_error(err, n, "failed to copy the session payload");
}
void ds4_session_payload_file_free(ds4_session_payload_file *p) { if (p && p->path) unlink(p->path), free(p->path); if (p) memset(p, 0, sizeof *p); }
int ds4_engine_vocab_size(ds4_engine *e) { return WORDS; }
int ds4_engine_layer_count(ds4_engine *e) { return LAYERS; }
int ds4_engine_embd_dim(ds4_engine *e) { return WIDE; }
int ds4_engine_model_id(ds4_engine *e) { return 4; }
int ds4_engine_routed_quant_bits(ds4_engine *e) { return 2; }
int ds4_engine_mtp_draft_tokens(ds4_engine *e) { return d_on ? GUESSES : 0; }
bool ds4_engine_mtp_exact_sampling(ds4_engine *e) { return d_on; }
uint32_t ds4_engine_prefill_chunk(ds4_engine *e) { return STRETCH; }
uint64_t ds4_engine_model_bytes(ds4_engine *e) { uint64_t b = 0; for (int i = 0; i < FILES; i++) b += file[i].bytes; return b + LAYERS * (uint64_t)NAMES * EXPERT; }
const char *ds4_engine_model_name(ds4_engine *e) { return "DeepSeek V4.1 Flash"; }
void ds4_engine_summary(ds4_engine *e) { printf("DeepSeek V4.1 Flash 1214: %d layers, %d experts, %.1f GB in %s\n", LAYERS, LAYERS * NAMES, (double)ds4_engine_model_bytes(e) / 1e9, pack); }
bool ds4_engine_is_deepseek41(ds4_engine *e) { return true; }
bool ds4_engine_is_glm_dsa(ds4_engine *e) { return false; }
bool ds4_engine_is_glm53(ds4_engine *e) { return false; }
bool ds4_engine_is_qwen4(ds4_engine *e) { return false; }
bool ds4_engine_is_qwen4_35b(ds4_engine *e) { return false; }
bool ds4_engine_is_mistral5(ds4_engine *e) { return false; }
const char *ds4_engine_mistral5_model_id(ds4_engine *e) { return ""; }
const char *ds4_mistral5_settings(ds4_think_mode m) { return ""; }
const char *ds4_qwen4_reasoning_effort_text(ds4_think_mode m) { return NULL; }
const char *ds4_glm_reasoning_effort_text(ds4_think_mode m) { return NULL; }
void ds4_apply_qwen4_sampling_defaults(ds4_engine *e, ds4_think_mode m, ds4_sampling_options *o) {}
const char *ds4_backend_name(ds4_backend b) { return b == DS4_BACKEND_METAL ? "metal" : b == DS4_BACKEND_CUDA ? "cuda" : "cpu"; }
const char *ds4_think_mode_name(ds4_think_mode m) { static char n[4]; const int l = ds4_think_mode_level(m); if (l >= 0) { snprintf(n, sizeof n, "%d", l); return n; } return m == DS4_THINK_NONE ? "none" : m == DS4_THINK_HIGH ? "high" : m == DS4_THINK_MAX ? "max" : m == DS4_THINK_LOW ? "low" : m == DS4_THINK_MEDIUM ? "medium" : "unknown"; }
bool ds4_think_mode_parse_level(const char *t, ds4_think_mode *out) { if (!t || !*t || !out) return false; unsigned l = 0; for (; *t; t++) { if (*t < '0' || *t > '9' || l > 100) return false; l = 10 * l + (unsigned)(*t - '0'); } if (l > 100) return false; *out = (ds4_think_mode)(DS4_THINK_LEVEL_BASE + l); return true; }
ds4_think_mode ds4_think_mode_for_context(ds4_think_mode m, int ctx) { return m; }
const char *ds4_think_max_prefix(void) { return ""; }
uint32_t ds4_think_max_min_context(void) { return 0; }
ds4_context_memory ds4_context_memory_estimate_with_prefill_mode(ds4_backend b, int ctx, uint32_t chunk, bool ssd) { ds4_context_memory m = {.prefill_cap = STRETCH, .raw_cap = RING, .comp_cap = (uint32_t)ctx}; m.raw_bytes = LAYERS * RING * 2048ull; m.compressed_bytes = (uint64_t)ctx * 3200; m.scratch_bytes = 1ull << 30; m.total_bytes = m.raw_bytes + m.compressed_bytes + m.scratch_bytes; return m; }
static void words_said(FILE *f, const ds4_tokens *t) { fputc('[', f); for (int i = 0; i < t->len; i++) fprintf(f, "%s%d", i ? ", " : "", t->v[i]); fputs("]\n", f); for (int i = 0; i < t->len; i++) { size_t n; char *s = ds4_token_text(NULL, t->v[i], &n); fprintf(f, "%6d  ", t->v[i]); for (size_t j = 0; j < n; j++) if (s[j] == '\n') fputs("\\n", f); else fputc(s[j], f); fputc('\n', f); free(s); } }
static bool only_words(const char *model) { return words_ready || !files_open(model_file(model)); }
void ds4_engine_dump_tokens(ds4_engine *e, const ds4_tokens *t) { words_said(stdout, t); }
int ds4_dump_text_tokenization(const char *model, const char *text, FILE *f) { ds4_tokens t = {0}; if (!only_words(model)) return 1; ds4_tokenize_rendered_chat(NULL, text ? text : "", &t); words_said(f ? f : stdout, &t); ds4_tokens_free(&t); return 0; }
int ds4_dump_chat_tokenization(const char *model, const char *system, const char *prompt, ds4_think_mode m, int ctx, FILE *f) { ds4_tokens t = {0}; if (!only_words(model)) return 1; ds4_encode_chat_prompt(NULL, system, prompt ? prompt : "", m, &t); words_said(f ? f : stdout, &t); ds4_tokens_free(&t); return 0; }
int ds4_engine_generate_argmax(ds4_engine *e, const ds4_tokens *p, int many, int ctx, ds4_token_emit_fn say_word, ds4_generation_done_fn done, void *to, ds4_session_progress_fn progress, void *progress_to) {
    ds4_session *s; char err[256]; int out[DS4_VERIFY_CAP]; if (ds4_session_create(&s, e, ctx)) return 1; ds4_session_set_progress(s, progress, progress_to); if (ds4_session_sync(s, p, err, sizeof err)) { fprintf(stderr, "ds4: %s\n", err); ds4_session_free(s); return 1; }
    for (int w = ds4_session_argmax(s); many > 0 && w != EOS;) { const int n = ds4_session_eval_speculative(s, w, many, EOS, 0, 0, 1, 0, NULL, out, DS4_VERIFY_CAP, err, sizeof err); if (n < 1) break; for (int i = 0; i < n; i++) if (say_word) say_word(to, out[i]); many -= n; w = ds4_session_argmax(s); } if (done) done(to); ds4_session_free(s); return 0;
}
static int not_here(const char *what) { fprintf(stderr, "ds4: this engine has no %s\n", what); return 1; }
int ds4_engine_collect_imatrix(ds4_engine *e, const char *a, const char *b, int c, int d, int f, int g) { return not_here("imatrix"); }
int ds4_engine_first_token_test(ds4_engine *e, const ds4_tokens *p) { return not_here("test"); }
int ds4_engine_head_test(ds4_engine *e, const ds4_tokens *p) { return not_here("test"); }
int ds4_engine_metal_graph_test(ds4_engine *e, const ds4_tokens *p) { return not_here("test"); }
int ds4_engine_metal_graph_full_test(ds4_engine *e, const ds4_tokens *p) { return not_here("test"); }
int ds4_engine_metal_graph_prompt_test(ds4_engine *e, const ds4_tokens *p, int c) { return not_here("test"); }

static const char *set_strength(const char *s, bool bf) {
    if (!s || !*s) return "Expected off, on or a finite number.";
    char *end = NULL; errno = 0;
    float x = !strcmp(s, "on") ? (bf ? 1.f : .9986409f) : !strcmp(s, "off") ? 0.f : strtof(s, &end);
    if (errno || (end && (end == s || *end)) || (bits_of(x) & 0x7f800000u) == 0x7f800000u)
        return "Expected off, on or a finite number.";
    float *dst = bf ? &frost : &steering;
    if (*dst == x) return NULL;
    static bool loaded;
    if (x != 0 && bf && !frost_factors) {
        const size_t n = 4 * 24 * (5120 + 8192); char path[1200]; snprintf(path, sizeof path, "%s/steer/blackfrost-v2.f32", pack);
        FILE *f = fopen(path, "rb"); id<MTLBuffer> b = [gpu newBufferWithLength:n options:MTLResourceStorageModeShared]; const bool there = f && b && fread(b.contents, 1, n, f) == n; if (f) fclose(f);
        if (!there) return "Could not load steer/blackfrost-v2.f32 in the model directory: make deepseek-setup fetches it."; frost_factors = b;
    }
    if (x != 0 && !bf && !loaded) {
        char path[1200]; snprintf(path, sizeof path, "%s/steer/defused.f32", pack);
        FILE *f = fopen(path, "rb"); loaded = f && fread(at_(steer), 4, LAYERS * WIDE, f) == LAYERS * WIDE;
        if (f) fclose(f);
        if (!loaded) return "Could not load steer/defused.f32 in the model directory.";
    }
    *dst = x == 0 ? 0 : x; steered_rows = 0;
    if (frost != 0) snprintf(steered, sizeof steered, "-bf4-%08x-%08x", bits_of(steering), bits_of(frost));
    else if (steering != 0) snprintf(steered, sizeof steered, "-e5b-v2-%08x", bits_of(steering));
    else steered[0] = 0;
    return NULL;
}
const char *ds4_e5b_set(const char *s) { return set_strength(s, false); }
const char *ds4_bf_set(const char *s) { return set_strength(s, true); }
const char *ds4_e5b_cache_tag(void) { return steered; }
float ds4_e5b_strength(void) { return steering; }
float ds4_bf_strength(void) { return frost; }
unsigned long long ds4_e5b_rows(void) { return steered_rows; }

const char *ds4_inside(void) {
    static uint64_t was[10]; static double stood_was; static char s[1200]; out_wanted = true; memory_now(); const uint64_t is[10] = {rounds, guessed, stood, words_redone, circles_held, circles_left, left_out, waited_for, reads, read_bytes}; uint64_t d[10]; for (int i = 0; i < 10; i++) { d[i] = is[i] - was[i]; was[i] = is[i]; } const double w = stood_ms - stood_was; stood_was = stood_ms;
    snprintf(s, sizeof s, "%llu passes to write; %llu words guessed by the draft model, %llu of them kept (%.0f in 100); %llu words judged again with all their experts; a repetition held down at %llu words, left %llu times; experts left out as too light %llu, waited for %llu, fetched from the SSD %llu (%.2f GB), %.2f s of waiting for it; room for %d experts, %.1f GiB of them in the swap or the compressor now; lent %llu times, %llu experts gone by it, %.1f GiB out of memory when they were fetched back (at most %.1f at once), %.0f ms to fetch them, %.0f ms until the first work behind it was done; swap %.1f GiB (%.1f when the engine began), compressor %.1f, held %.1f", d[0], d[1], d[2], d[1] ? 100. * (double)d[2] / (double)d[1] : 0., d[3], d[4], d[5], d[6], d[7], d[8], (double)d[9] / 1e9, w / 1e3, places, experts_out(), lent_n, lent_gone, lent_out, lent_most, back_ms, back_first, mem.swapped, swap_first, mem.squeezed, mem.wired); return s;
}
void ds4_read_quickly(bool on) { quick_rule = on; read_more = on ? 1 : 4; }
void ds4_session_reproject(ds4_session *s) { TURN(s); pending_at = next_sure = -1; odds_n = 0; }

void ds4_pack_defaults(ds4_engine_options *o) {}

ds4_dist_options *ds4_dist_options_create(void) { return calloc(1, sizeof(ds4_dist_options)); }
void ds4_dist_options_free(ds4_dist_options *o) { free(o); }
ds4_dist_cli_parse_result ds4_dist_parse_cli_arg(const char *a, int *i, int n, char **v, ds4_dist_options *o, char *err, size_t e) { return DS4_DIST_CLI_NOT_MATCHED; }
int ds4_dist_prepare_engine_options(const ds4_dist_options *o, ds4_engine_options *e, char *err, size_t n) { return 0; }
int ds4_dist_run(ds4_engine *e, const ds4_dist_options *o, const ds4_dist_generation_options *g) { return not_here("work with other machines"); }
bool ds4_tp_enabled(const ds4_tp_options *o) { return false; }
int ds4_tp_parse_cli_arg(const char *a, int *i, int n, char **v, ds4_tp_options *o, char *err, size_t e) { return DS4_TP_CLI_NOT_MATCHED; }
int ds4_tp_adopt_distributed_options(ds4_tp_options *t, ds4_distributed_options *d, char *err, size_t n) { return 1; }
int ds4_tp_validate_engine_options(const ds4_engine_options *o, char *err, size_t n) { return 1; }
int ds4_tp_create(ds4_tp **out, const ds4_tp_options *o, const ds4_tp_identity *id, char *err, size_t n) { return 0; }
void ds4_tp_free(ds4_tp *t) {}
int ds4_tp_send_stop(ds4_tp *t) { return 0; }
int ds4_tp_worker_run(ds4_engine *e, const ds4_tp_options *o) { return not_here("work with other machines"); }
int ds4_engine_tp_bind(ds4_engine *e, struct ds4_tp *t, char *err, size_t n) { return 1; }
void ds4_engine_tp_gate_schedule(ds4_engine *e, uint32_t *a, uint32_t *b, uint32_t *c, uint64_t m[DS4_TP_GATE_MASK_WORDS]) { *a = *b = *c = 0; memset(m, 0, 8 * DS4_TP_GATE_MASK_WORDS); }
