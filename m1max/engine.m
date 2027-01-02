/* engine.m -- DeepSeek V4.1 Flash 1214 on Apple silicon: the whole engine in one file and one thread.

   The model has 40 layers. A layer combines four streams of numbers, attends to earlier rows, combines the
   streams again, and asks one shared expert and six of its 384 others. All experts together are 137 GB. They
   lie on the drive; those that are needed most often also lie in memory, on shelves.

   Tokens are generated in rounds. A small model predicts some tokens, one evaluation of the large model
   verifies them all at once, and the first one that is refused is replaced. Long texts are ingested in
   chapters of 2,048 tokens and pages of 256.

   One loop waits for everything that can happen: the GPU asks for experts, the drive delivers them, a client
   calls. There are no locks, and nobody else decides anything: while a long text is read, the processor's two matrix
   units multiply beside this thread, and work is sent to them as to the GPU.

   First comes everything that keeps a value, allocated once for the life of the program; then the code, in the
   order in which it runs. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>
#include <aio.h>
#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <pwd.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include "ds4.h"
#include "ds4_distributed.h"
#include "ds4_image.h"
#include "ds4_tool_text.h"
#include "ds4_tp.h"

/* ======== THE MODEL IN NUMBERS ======== */
enum {
    LAYERS = 40, ALL_LAYERS = LAYERS + 3,   /* with those of the small model */
    ROW_WIDTH = 5120,                 /* numbers in one stream of a row */
    STREAMS = 4,
    STREAMS_WIDTH = ROW_WIDTH * STREAMS,
    VOCABULARY_SIZE = 129280,
    LOWER_LAYERS = 20,                /* a long text goes through these with every row, through the others with its end */

    HEADS = 64,                       /* attention */
    HEAD_WIDTH = 512,
    ROTATED_WIDTH = 64,               /* so many numbers of a head tell the position */
    SHORT_QUERY_WIDTH = 1280,
    KEY_VALUE_WIDTH = 512,
    OUTPUT_GROUPS = 8,
    OUTPUT_MIDDLE_WIDTH = 1024,
    RECENT_ROWS = 128,                /* every layer sees so many earlier rows */
    RING_ROWS = 256,                  /* they lie in a ring twice as long, so going back destroys nothing */
    LONG_MEMORIES = 4,                /* of layers 2, 8 and 14 (two rows in one), and of layer 20 for all above it */
    SELECTED_MEMORIES = 512,          /* a row looks at so many places of a long memory */
    SEARCH_HEADS = 32,
    SEARCH_WIDTH = 128,
    MEMORY_VALUE_BYTES = KEY_VALUE_WIDTH / 16 + KEY_VALUE_WIDTH / 2,   /* of a place: a scale for every 16 numbers, then four bits a number; */
    MEMORY_KEY_BYTES = SEARCH_WIDTH / 32 + SEARCH_WIDTH / 2,           /* a scale for every 32 (store_in_4_bits in kernels.metal) */
    BEST_BLOCK_TOTAL = 2048,          /* in long conversations the upper layers choose among these blocks of eight */

    EXPERTS_PER_LAYER = 384,
    EXPERTS_PER_ROW = 6,
    EXPERT_WIDTH = 2304,
    GATE_BYTES = 2971648,
    DOWN_BYTES = 2969600,
    EXPERT_BYTES = 2 * GATE_BYTES + DOWN_BYTES,

    PHRASE_TABLES = 2,                /* the memory of phrases: what the last four tokens usually mean together */
    PHRASE_COLUMNS = 24,
    PHRASE_WIDTH = 256,
    PHRASE_BYTES = 144,

    ROWS_PER_EVALUATION = 6,
    LONGEST_TEXT = 1 << 20,
    CONTEXT_CAPACITY = LONGEST_TEXT - DS4_VERIFY_CAP  /* one physical tail for the draft and its padding */
};

/* ======== TOKENS ======== */
enum { MERGES = 127741, TOKEN_TABLE_SIZE = 1 << 19, LONGEST_PIECE = 1 << 20 };
static const char *token_text[VOCABULARY_SIZE];             /* as the tokenizer writes it */
static uint32_t token_length[VOCABULARY_SIZE];
static int32_t token_table[TOKEN_TABLE_SIZE];               /* hash of a text -> token + 1 */
static uint64_t pair_table[TOKEN_TABLE_SIZE];               /* hash of two tokens -> the pair, */
static int32_t pair_rank[TOKEN_TABLE_SIZE], merged_token[TOKEN_TABLE_SIZE];   /* its rank, what it becomes */
static uint16_t letter_of_byte[256];                        /* the letter that stands for a byte, */
static int16_t byte_of_letter[512];                         /* and back */
static int32_t token_of_byte[256];
enum { DIGIT = 1, ALPHA = 2, PUNCT = 4, SPACE = 8, LINE = 16, LETTER = 32, HAN = 64 };
static uint8_t ascii_class[256], unicode_class[0x10000];
/* N digits, P marks and signs, S spaces, O none of these; first and last in hexadecimal. The rest are letters. */
static const char unicode_class_ranges[] =
    "O80-84 S85 O86-9f Sa0 Pa1-a9 Pab-ac Oad Pae-b1 Nb2-b3 Pb4 Pb6-b8 Nb9 Pbb Nbc-be Pbf Pd7 Pf7 P2c2-2c5 "
    "P2d2-2df P2e5-2eb P2ed P2ef-2ff P375 P37e P384-385 P387 P3f6 P482 P55a-55f P589-58f P5be P5c0 P5c3 P5c6 "
    "P5f3-5f4 O600-605 P606-60f P61b O61c P61d-61f N660-669 P66a-66d P6d4 O6dd P6de P6e9 N6f0-6f9 P6fd-6fe "
    "P700-70d O70f N7c0-7c9 P7f6-7f9 P7fe-7ff P830-83e P85e P888 O890-891 O8e2 P964-965 N966-96f P970 "
    "N9e6-9ef "
    "P9f2-9f3 N9f4-9f9 P9fa-9fb P9fd Na66-a6f Pa76 Nae6-aef Paf0-af1 Nb66-b6f Pb70 Nb72-b77 Nbe6-bf2 "
    "Pbf3-bfa Nc66-c6f Pc77 Nc78-c7e Pc7f Pc84 Nce6-cef Pd4f Nd58-d5e Nd66-d78 Pd79 Nde6-def Pdf4 Pe3f Pe4f "
    "Ne50-e59 "
    "Pe5a-e5b Ned0-ed9 Pf01-f17 Pf1a-f1f Nf20-f33 Pf34 Pf36 Pf38 Pf3a-f3d Pf85 Pfbe-fc5 Pfc7-fda N1040-1049 "
    "P104a-104f N1090-1099 P109e-109f P10fb P1360-1368 N1369-137c P1390-1399 P1400 P166d-166e S1680 "
    "P169b-169c "
    "P16eb-16ed N16ee-16f0 P1735-1736 P17d4-17d6 P17d8-17db N17e0-17f9 P1800-180a O180e N1810-1819 "
    "P1940-1945 N1946-194f N19d0-19da P19de-19ff P1a1e-1a1f N1a80-1a99 P1aa0-1aa6 P1aa8-1aad P1b4e-1b4f "
    "N1b50-1b59 "
    "P1b5a-1b6a P1b74-1b7f N1bb0-1bb9 P1bfc-1bff P1c3b-1c3f N1c40-1c49 N1c50-1c59 P1c7e-1c7f P1cc0-1cc7 "
    "P1cd3 P1fbd P1fbf-1fc1 P1fcd-1fcf P1fdd-1fdf P1fed-1fef P1ffd-1ffe S2000-200a O200b-200f P2010-2027 "
    "S2028-2029 "
    "O202a-202e S202f P2030-205e S205f O2060-206f N2070 N2074-2079 P207a-207e N2080-2089 P208a-208e "
    "P20a0-20c0 P2100-2101 P2103-2106 P2108-2109 P2114 P2116-2118 P211e-2123 P2125 P2127 P2129 P212e "
    "P213a-213b "
    "P2140-2144 P214a-214d P214f N2150-2182 N2185-2189 P218a-244a N2460-249b P249c-24e9 N24ea-24ff "
    "P2500-2775 N2776-2793 P2794-2bff P2ce5-2cea P2cf9-2cfc N2cfd P2cfe-2cff P2d70 P2e00-2e2e P2e30-2fff "
    "S3000 "
    "P3001-3004 N3007 P3008-3020 N3021-3029 P3030 P3036-3037 N3038-303a P303d-303f P309b-309c P30a0 P30fb "
    "P3190-3191 N3192-3195 P3196-319f P31c0-31ef P3200-321e N3220-3229 P322a-3247 N3248-324f P3250 "
    "N3251-325f "
    "P3260-327f N3280-3289 P328a-32b0 N32b1-32bf P32c0-33ff P4dc0-4dff Pa490-a4c6 Pa4fe-a4ff Pa60d-a60f "
    "Na620-a629 Pa673 Pa67e Na6e6-a6ef Pa6f2-a716 Pa720-a721 Pa789-a78a Pa828-a82b Na830-a835 Pa836-a839 "
    "Pa874-a877 "
    "Pa8ce-a8cf Na8d0-a8d9 Pa8f8-a8fa Pa8fc Na900-a909 Pa92e-a92f Pa95f Pa9c1-a9cd Na9d0-a9d9 Pa9de-a9df "
    "Na9f0-a9f9 Naa50-aa59 Paa5c-aa5f Paa77-aa79 Paade-aadf Paaf0-aaf1 Pab5b Pab6a-ab6b Pabeb Nabf0-abf9 "
    "Pfb29 "
    "Pfbb2-fbc2 Pfd3e-fd4f Pfdcf Pfdfc-fdff Pfe10-fe19 Pfe30-fe6b Ofeff Pff01-ff0f Nff10-ff19 Pff1a-ff20 "
    "Pff3b-ff40 Pff5b-ff65 Pffe0-ffee Offf9-fffb Pfffc-fffd";
static int32_t piece_token[LONGEST_PIECE], piece_successor[LONGEST_PIECE], piece_predecessor[LONGEST_PIECE];
static uint64_t pair_heap[2 * LONGEST_PIECE];
static uint32_t pair_heap_size;
static int BOS, EOS, SYSTEM, USER, ASSISTANT, THINK, THOUGHT, DSML;
static struct {
    const char *text;
    int *word;
    size_t n;
} special_tokens[] = {{"<｜begin▁of▁sentence｜>", &BOS}, {"<｜end▁of▁sentence｜>", &EOS}, {"[gMASK]", &BOS},
    {"<|system|>", &SYSTEM}, {"<｜System｜>", &SYSTEM}, {"<｜User｜>", &USER},
    {"<｜Assistant｜>", &ASSISTANT}, {"<|user|>", &USER}, {"<|assistant|>", &ASSISTANT}, {"<think>", &THINK},
    {"</think>", &THOUGHT}, {"｜DSML｜", &DSML}};
enum { SPECIALS = sizeof special_tokens / sizeof *special_tokens, FIRST_CONTROL_TOKEN = 128000 };
static bool vocabulary_ready;
static char *plain_text;
static size_t plain_text_size;
static char joined_letters[2048], token_letters[4096];
static ds4_tokens joined_tokens;
/* What a token looks like. */
static bool token_is_blank[VOCABULARY_SIZE], token_ends_line[VOCABULARY_SIZE], token_has_letter[VOCABULARY_SIZE];
static bool token_starts_with_letter[VOCABULARY_SIZE], token_starts_without_space[VOCABULARY_SIZE];
static bool token_ends_inside_word[VOCABULARY_SIZE];

/* ======== THE GPU ======== */
typedef struct {   /* a place in the memory of the GPU; no buffer: in the work buffer */
    __unsafe_unretained id<MTLBuffer> b;
    uint64_t at;
} GpuLocation;
static id<MTLDevice> gpu_device;
static id<MTLCommandQueue> gpu_task_queue;
static id<MTLCommandBuffer> gpu_task;                       /* the one that is being written, */
static id<MTLComputeCommandEncoder> gpu_operations;         /* and its operations */
static bool must_wait, may_overlap, list_is_empty;          /* the next operation waits for the last ones; those behind it do not */
static const GpuLocation NOWHERE;
static id<MTLCommandBuffer> sent_gpu_tasks[64];             /* since the last wait */
static uint32_t sent_gpu_task_count;                            /* a ring: this number only says where the next one goes */
static double gpu_milliseconds;
static int gpu_power_percent = 100;

/* The work buffer holds everything the GPU works in. It is laid out once, at the start. */
static const uint64_t LARGEST_WORK_SIZE = 16ull << 30;      /* addresses; what is laid out is what counts */
static uint8_t *work_address;
static id<MTLBuffer> work_buffer;
static uint64_t work_size;

/* The kernels: in kernels.metal the same names stand in small letters. Those of a line that end in a number are used by that number. */
#define FOR_2_TO_6_ROWS(K, name) K(name##_2) K(name##_3) K(name##_4) K(name##_5) K(name##_6)
#define FOR_PANELS(K, name) K(name##_16) K(name##_32) K(name##_48) K(name##_64)
#define KERNEL_LIST(K) \
    K(NORMALIZE) K(NORMALIZE_WITH_HALVES) K(TURN_BY_POSITION) K(REDUCE_PRECISION) K(CONVERT_TO_HALVES) K(REPLICATE) \
    K(STORE_VALUES) K(STORE_SEARCH_KEYS) \
    K(TILED_MATRIX_5) K(TILED_MATRIX_6) FOR_2_TO_6_ROWS(K, OWN_MATRIX) FOR_2_TO_6_ROWS(K, SHARED_MATRIX) FOR_2_TO_6_ROWS(K, OUTPUT_MATRIX) \
    FOR_2_TO_6_ROWS(K, VOCABULARY_MATRIX) FOR_2_TO_6_ROWS(K, HEAD_GROUPS) FOR_2_TO_6_ROWS(K, MATRIX_PAIR) \
    FOR_2_TO_6_ROWS(K, ROUTER_MATRIX) FOR_2_TO_6_ROWS(K, F16_MATRIX) \
    K(PACK_COLUMNS) K(UNPACK_COLUMNS) FOR_PANELS(K, WHOLE_MATRIX) FOR_PANELS(K, SPLIT_MATRIX) FOR_PANELS(K, PAGE_HEAD_GROUPS) K(ADD_PARTS) \
    K(PAGE_ROUTER_MATRIX) K(PAGE_F16_MATRIX) \
    K(BALANCE_SHARES) K(COMBINE_STREAMS) K(DISTRIBUTE_TO_STREAMS) K(BEGIN_NEXT_HALF) K(MEASURE_STREAMS) K(PAGE_MIXER) K(PAGE_MIXER_SUM) \
    K(FINISH_SHORT_QUERY) K(FINISH_QUERIES) K(STORE_KEYS_VALUES) K(ATTEND) K(FINISH_HEADS) K(PAGE_ATTEND) \
    K(SCORE_MEMORIES) K(SCORE_INSIDE_BLOCKS) K(HIDE_MEMORIES) K(HIDE_LATER_PLACES) K(HIDE_INSIDE_BLOCKS) \
    K(FIND_PEAKS_OF_EIGHT) K(FIND_PEAKS_OF_BLOCKS) K(GATHER_BLOCK_SCORES) K(SELECT_BEST) K(MERGE_PAIRS) \
    K(DRAW_SEARCH_LINES) K(FIND_PEAKS_ON_LINES) K(FIND_PEAKS_OF_CHOSEN) \
    K(CHOOSE_EXPERTS) K(WAIT_FOR_FLAG) K(CUT_INTO_BIT_PLANES) K(EXPERT_GATES_2) K(EXPERT_GATES_4) K(MULTIPLY_EXPERTS_DOWN) K(ADD_SIX_EXPERTS) \
    K(PAGE_GATES_1) K(PAGE_GATES_2) K(PAGE_GATES_4) K(CUT_MIDDLE_INTO_PLANES) K(PAGE_EXPERTS_DOWN) K(ADD_PAGE_EXPERTS) K(APPLY_GATE) \
    K(KEEP_FOR_SMALL_MODEL) K(SMALL_CHOOSE_EXPERTS) K(SMALL_EXPERT_GATES) K(SMALL_EXPERTS_DOWN) K(ADD_SMALL_EXPERTS) K(SMALL_VOCABULARY) \
    K(DECODE_PHRASES) FOR_2_TO_6_ROWS(K, PHRASE_MATRIX) K(PAGE_PHRASE_MATRIX) K(ADD_PHRASES) \
    K(MEASURE_DIRECTIONS) K(ADD_CORRECTIONS) K(ADD_DIRECTION) K(SUBTRACT_CURVED_DIRECTION) \
    K(PICTURE_MATRIX) K(PICTURE_NORMALIZE) K(PICTURE_SPLIT_THREE) K(PICTURE_ATTEND) K(PICTURE_ROUND) K(PICTURE_ADD_BIAS) \
    K(PICTURE_BIAS_AND_ADD) K(PICTURE_ADD) K(PICTURE_GATE) K(PICTURE_ACTIVATION) K(PICTURE_MERGE_NINE)
#define AS_ENUMERATOR(name) name,
#define AS_TEXT(name) #name,
enum { KERNEL_LIST(AS_ENUMERATOR) KERNELS };
static const char *const kernel_names[KERNELS] = {KERNEL_LIST(AS_TEXT)};
static id<MTLComputePipelineState> pipelines[KERNELS];

/* ======== FILES ======== */
enum { CORE, SPARK, PAIRS, FOLLOWERS, TAUGHT, BEGINNING, DENSE, DRAFT, FIRST_LOOK, PHRASE_GATES, FILES };   /* from DENSE on the GPU reads them */
static struct {
    const char *name;
    uint8_t *at;
    uint64_t bytes;
    id<MTLBuffer> b;
} model_files[FILES] = {[CORE] = {"DeepSeek-V4.1-Flash-1214.core"},
    [SPARK] = {"DeepSeek-V4.1-Flash-1214-DSpark.core"},
    [PAIRS] = {"draft/q8.span"},
    [FOLLOWERS] = {"draft/next256.dat"},
    [TAUGHT] = {"taught/taught2.bin"},
    [BEGINNING] = {"taught/beginning.bin"},
    [DENSE] = {"dense/dense6_q4s8e.bin"},
    [DRAFT] = {"dense/draft9_q4s8e.bin"},
    [FIRST_LOOK] = {"dense/joint_q2s.bin"},
    [PHRASE_GATES] = {"dense/phrase_gates.bin"}};
static char model_folder[1024], problem_message[512];
static int expert_files[LAYERS], phrase_file;
static const uint8_t *header_cursor, *header_end, *header_tokens, *header_merges;
static const uint8_t header_value_sizes[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
static const __fp16 *token_vectors;                         /* read by the processor where they lie */
static const uint16_t *phrase_projection[2];
static const float *router_in_file[LAYERS];

/* The matrices and norms by layer. The small model is three more layers of the same make: 40, 41 and 42. */
static GpuLocation final_norm, vocabulary_matrix, small_input_matrix, small_input_norm, small_final_norm;
static GpuLocation attention_mixer[ALL_LAYERS], attention_mixer_base[ALL_LAYERS], attention_mixer_scale[ALL_LAYERS], attention_norm[ALL_LAYERS],
    expert_mixer[ALL_LAYERS], expert_mixer_base[ALL_LAYERS], expert_mixer_scale[ALL_LAYERS], expert_norm[ALL_LAYERS],
    query_matrix_a[ALL_LAYERS], query_matrix_b[ALL_LAYERS], query_norm[ALL_LAYERS], key_value_matrix[ALL_LAYERS], key_value_norm[ALL_LAYERS],
    attention_output_a[ALL_LAYERS], attention_output_b[ALL_LAYERS], attention_sinks[ALL_LAYERS], router_matrix[ALL_LAYERS], router_bias[ALL_LAYERS],
    shared_expert_gate[ALL_LAYERS], shared_expert_up[ALL_LAYERS], shared_expert_down[ALL_LAYERS];
static GpuLocation router_bias_picture[LAYERS], phrase_query_norm[LAYERS], phrase_key_norm[LAYERS], memory_value_matrix[LAYERS], memory_norm[LAYERS],
    memory_gate_matrix[LAYERS], search_key_matrix[LAYERS], search_key_norm[LAYERS], search_query_matrix[LAYERS], search_radius_matrix[LAYERS];
#define IN_BOTH_MODELS(name, matrices) {"blk.%." name, matrices}, {"mtp.%." name, matrices + LAYERS}
static const struct {
    const char *name;
    GpuLocation *to;
} matrix_table[] = {{"output_norm", &final_norm}, {"output", &vocabulary_matrix}, {"mtp.0.main_proj", &small_input_matrix},
    {"mtp.0.main_norm", &small_input_norm}, {"mtp.2.norm", &small_final_norm},
    IN_BOTH_MODELS("hc_attn_fn", attention_mixer), IN_BOTH_MODELS("hc_attn_base", attention_mixer_base),
    IN_BOTH_MODELS("hc_attn_scale", attention_mixer_scale), IN_BOTH_MODELS("attn_norm", attention_norm),
    IN_BOTH_MODELS("hc_ffn_fn", expert_mixer), IN_BOTH_MODELS("hc_ffn_base", expert_mixer_base),
    IN_BOTH_MODELS("hc_ffn_scale", expert_mixer_scale), IN_BOTH_MODELS("ffn_norm", expert_norm),
    IN_BOTH_MODELS("attn_q_a", query_matrix_a), IN_BOTH_MODELS("attn_q_b", query_matrix_b), IN_BOTH_MODELS("attn_q_a_norm", query_norm),
    IN_BOTH_MODELS("attn_kv", key_value_matrix), IN_BOTH_MODELS("attn_kv_a_norm", key_value_norm),
    IN_BOTH_MODELS("attn_output_a", attention_output_a), IN_BOTH_MODELS("attn_output_b", attention_output_b),
    IN_BOTH_MODELS("attn_sinks", attention_sinks), IN_BOTH_MODELS("ffn_gate_inp", router_matrix), IN_BOTH_MODELS("exp_probs_b", router_bias),
    IN_BOTH_MODELS("ffn_gate_shexp", shared_expert_gate), IN_BOTH_MODELS("ffn_up_shexp", shared_expert_up),
    IN_BOTH_MODELS("ffn_down_shexp", shared_expert_down), {"blk.%.exp_probs_b_vl", router_bias_picture},
    {"blk.%.engram_q_norm", phrase_query_norm}, {"blk.%.engram_k_norm", phrase_key_norm}, {"blk.%.attn_compressor_kv", memory_value_matrix},
    {"blk.%.attn_compressor_norm", memory_norm}, {"blk.%.attn_compressor_gate", memory_gate_matrix}, {"blk.%.indexer.attn_k", search_key_matrix},
    {"blk.%.indexer.k_norm", search_key_norm}, {"blk.%.indexer.attn_q_b", search_query_matrix}, {"blk.%.indexer.proj", search_radius_matrix}};

/* What tuning has added: norms and routers are corrected at the start, and every dense matrix has directions
   that are added beside it. Columns, rows, directions, where its numbers begin. */
enum { L_QUERY_A, L_KEYS, L_QUERY_B, L_OUT, L_GATE, L_UP, L_DOWN, CORRECTION_KINDS };
static const uint32_t correction_shapes[CORRECTION_KINDS][4] = {{ROW_WIDTH, SHORT_QUERY_WIDTH, 1, 0},
    {ROW_WIDTH, KEY_VALUE_WIDTH, 1, 6400}, {SHORT_QUERY_WIDTH, HEADS *HEAD_WIDTH, 1, 12032},
    {4096, ROW_WIDTH, 16, 46080}, {ROW_WIDTH, EXPERT_WIDTH, 1, 193536}, {ROW_WIDTH, EXPERT_WIDTH, 1, 200960},
    {EXPERT_WIDTH, ROW_WIDTH, 1, 208384}};
static GpuLocation correction_vectors[LAYERS], correction_amount_rows;
static float corrected_router[EXPERTS_PER_LAYER * ROW_WIDTH];
typedef struct {   /* of a layer, in taught2.bin */
    __fp16 attention_norm[ROW_WIDTH], expert_norm[ROW_WIDTH], router_unit[EXPERTS_PER_LAYER];
    int8_t router[EXPERTS_PER_LAYER][ROW_WIDTH];
    float directions[215808];
} LayerCorrections;

/* ======== PHRASES ======== the rows of two tables, chosen by hashes of the last four tokens */
enum { PHRASE_GROUPS = PHRASE_COLUMNS / 8, RAW_PHRASE_ROWS = 4096, PHRASE_TABLE_SIZE = 2 * RAW_PHRASE_ROWS,
       PHRASE_INPUTS = PHRASE_COLUMNS * PHRASE_WIDTH, PHRASE_MATRIX_BYTES = PHRASE_INPUTS * ROW_WIDTH,
       /* how far a stream agrees with the key of its phrase: numbers of each side, and with them those that say how long the key is; for each table the matrix that
          asks the phrases, the directions along which the streams are looked at, and a line from the numbers to the length */
       PHRASE_LOOKS = 32, PHRASE_NUMBERS = STREAMS * PHRASE_LOOKS * 3 / 2, PHRASE_DIRECTIONS_BYTES = STREAMS * ROW_WIDTH * PHRASE_LOOKS * 2,
       PHRASE_GATES_BYTES = PHRASE_NUMBERS * PHRASE_INPUTS * 2 + PHRASE_DIRECTIONS_BYTES + STREAMS * 8 };
static uint64_t phrase_row_counts[PHRASE_TABLES], phrase_primes[PHRASE_TABLES][PHRASE_COLUMNS];
static uint64_t phrase_factors[PHRASE_TABLES][4], phrase_column_offsets[PHRASE_TABLES][PHRASE_COLUMNS];
static uint32_t phrase_token_of[VOCABULARY_SIZE], phrase_vocabulary_size, phrase_blank;
static GpuLocation raw_phrase_rows[PHRASE_TABLES];          /* as they come from the drive; a row read once is kept: */
static uint16_t phrase_table[PHRASE_TABLES][PHRASE_GROUPS][PHRASE_TABLE_SIZE];   /* hash -> row + 1 */
static uint64_t phrase_names[PHRASE_TABLES][PHRASE_GROUPS][RAW_PHRASE_ROWS];
static const struct {
    const char *name;
    uint64_t *to;
} phrase_facts[] = {{"deepseek41.engram.rows", phrase_row_counts}, {"deepseek41.engram.primes", phrase_primes[0]},
    {"deepseek41.engram.multipliers", phrase_factors[0]}};   /* in the header of the model */
static int phrase_first_row, phrase_next_row;
static int next_phrase_position = -1, announced_phrase_position = -1;   /* asked for while the small model works */
static struct {
    int start, count, announced[PHRASE_TABLES], ready[PHRASE_TABLES];
} phrase_plans[2];                                          /* of this chapter and the next one; replaced as a whole, never in part */
static int phrase_side;
/* ---- Experts on shelves. All 15,360 experts lie on the drive, 8.9 MB each. Those that are needed
   most often also lie in memory, on shelves of 64 slots; one shelf is one buffer of the GPU. The
   slots are numbered through, and shelves are added and removed at the end. */
enum {
    EXPERTS_PER_SHELF = 64,
    EXPERT_TOTAL = LAYERS * EXPERTS_PER_LAYER,
    SHELF_TOTAL = EXPERT_TOTAL / EXPERTS_PER_SHELF,
    FEWEST_SLOTS = 1152,      /* so few experts still write */
    GENTLE_SLOTS = 2077,      /* a mere shortage takes no more than what lies above this */
    SLOTS_AT_START = 3584,    /* the others come while the engine works */
    SLOTS_LEFT_VACANT = 8,    /* cancelled deliveries leave a few, and the next ones take them */
    ON_ITS_WAY = 0x40000000   /* added to slot_of_expert until the expert has arrived */
};
static id<MTLBuffer> shelf_buffer[SHELF_TOTAL];
static uint8_t *shelf_address[SHELF_TOTAL];
static uint64_t shelf_gpu_address[SHELF_TOTAL];
static int slot_count, slot_limit = EXPERT_TOTAL, locked_shelf_count;
static int slot_of_expert[EXPERT_TOTAL];      /* -1: it lies on the drive only */
static int expert_in_slot[EXPERT_TOTAL];      /* -1: vacant */
static uint32_t slot_last_needed[EXPERT_TOTAL];
static uint32_t layer_clock = 1024, oldest_busy_clock;   /* what was needed since then the GPU may still read */
static int vacant_slots[EXPERT_TOTAL], vacant_slot_count;
static GpuLocation gate_addresses, up_addresses, down_addresses;   /* of every expert, for the GPU; 0: absent */
static id resident_buffers;

/* The usual demand decides the rank of an expert: 0 is needed most. */
static float usual_demand[EXPERT_TOTAL], recent_demand[EXPERT_TOTAL], demand_decay[256];
static uint32_t recent_demand_time[EXPERT_TOTAL], generated_row_count;
static uint16_t experts_by_rank[EXPERT_TOTAL], rank_of_expert[EXPERT_TOTAL];
static uint64_t shelved_ranks[EXPERT_TOTAL / 64];   /* one bit for every expert that has a slot */

/* --keep-experts on: the shelves are shared memory and outlive the program. */
static bool keep_shelves_after_exit;
static struct {
    uint64_t files_fingerprint;
    uint32_t users;
    int32_t expert_in_slot[EXPERT_TOTAL];
} *shared_shelves;

/* ---- Deliveries: experts on their way from the drive into a slot. */
enum { DELIVERY_TOTAL = 96, UNFINISHED_FILLER_LIMIT = 8, EARLY_PIECE_BYTES = 3 << 20, FILLER_PIECE_BYTES = 1 << 20 };
enum {
    URGENT,    /* a layer waits for it, or will */
    EARLY,     /* the next layer of a page will ask for it */
    FILLER,    /* it fills a vacant slot when the drive has nothing better to do */
    URGENCIES
};
typedef struct {
    struct aiocb request;
    int expert, slot, urgency, needed_by_layer;
    uint32_t sequence_number, received_bytes;
    uint32_t requested_bytes;   /* what the drive works on now; 0: the delivery waits */
} Delivery;
static Delivery deliveries[DELIVERY_TOTAL];
static int delivery_order[DELIVERY_TOTAL], active_delivery_count;   /* the active ones first, then the idle ones */
static uint8_t delivery_of_slot[EXPERT_TOTAL];
static int delivery_count[URGENCIES];
static uint32_t deliveries_begun;
static const struct aiocb *requested_deliveries[DELIVERY_TOTAL];
static const struct timespec drive_patience = {0, 4000000};
static uint64_t experts_brought, bytes_brought, experts_wanted, experts_found;

/* ---- The memory of this Mac. Everybody shares it; the engine takes what others leave and gives it back. */
static const double GIBIBYTE = 1073741824.0;
static const double ALWAYS_FREE_GIB = 4, SHELF_GIB = (double)EXPERTS_PER_SHELF * EXPERT_BYTES / 1073741824.0;
/* What the GPU may hold is one number for all programs, 48 GiB on a Mac as it comes. Their windows take some 4 of it; until 2 January 2027 the engine left .35. */
static const double GPU_ROOM_OF_OTHERS_GIB = 5;
enum { MEMORY_CHECK_INTERVAL_MS = 250 };
static struct {
    double all, wired, squeezed, squeezing, swapped, anonymous, reusable, free, files;   /* GiB; squeezing: GiB a second that macOS puts into its compressor */
    int pressure;
} memory_figures;
static mach_port_t mac_host;
static int lock_file = -1;
static double swap_at_start;                   /* GiB; all growth is counted from here */
static double shrink_at_growth = 1;            /* so much growth: every shelf that can be spared leaves */
static double pause_at_growth = 2;             /* so much growth: all shelves leave and the engine waits */
static double last_memory_check[3];            /* between two evaluations, inside a long text, while nothing is to do */
static double memory_calm_since, last_activity_time;
static uint64_t squeezed_page_count;            /* by macOS, of anybody, since the Mac was started */
static double squeezed_page_time;
static const double SQUEEZED_GIB_A_SECOND = .1; /* more than this means that somebody needs memory */
static char page_states[(size_t)EXPERTS_PER_SHELF * EXPERT_BYTES / 16384], shared_memory_path[32];

/* ---- Which experts a row gets. A row of the text asks the router of every layer for six of 384 experts. */
static float absence_cost[EXPERT_TOTAL];            /* what doing without this expert costs, against the others */
static int router_names[ROWS_PER_EVALUATION][6];    /* as the router chose them */
static float router_weights[ROWS_PER_EVALUATION][6];
static bool is_available[EXPERTS_PER_LAYER];        /* it lies in memory, or the evaluation waits for it */
static bool is_minor[6 * ROWS_PER_EVALUATION];
static float row_next_chance[ROWS_PER_EVALUATION];      /* how sure the word behind a row is before the round */
static float expert_bid[EXPERTS_PER_LAYER];
static float minor_share = .04f;                    /* below this part of a row an expert is minor */
static float upper_minor_share = .08f;              /* and below this one in the layers 20 to 39 of a round, if its neighbour does not want it */
static float share_of_row[ROWS_PER_EVALUATION][6];  /* what an expert is for its row: the weight to the power of 3.5 */
static float waiting_price = .3f, highest_waiting_price = .5f;
static float waiting_prices[3] = {.3f, .3f, .3f};   /* of a tool call, a thought, an answer */
static const float patience_by_text_kind[3] = {1, 1.33f, 4};
static int priced_text_kind;
static float price_paid, priced_row_count, affordable_waits_per_row = 3;
static float price_factor = 1;                      /* the last rows of a text decide how the answer begins */
static int substitute_rank_limit = 40;
static float row_importance[ROWS_PER_EVALUATION] = {1, 1, 1, 1, 1, 1};
static float row_reach_probability[ROWS_PER_EVALUATION] = {1, 1, 1, 1, 1, 1};
static float row_acceptance_probability[ROWS_PER_EVALUATION];
static float missing_cost_of_row[ROWS_PER_EVALUATION];
enum { OUTSIDE_WORD, INSIDE_WORD, RECONSIDERED };   /* what the row says about its token */
static uint8_t row_is_inside_word[ROWS_PER_EVALUATION];
enum { INSIDE_WORD_FIRST_LAYER = 28 };
static const float inside_word_share = .08f, reconsidered_share = .14f;
static bool every_expert_required = true;
enum { IS_TOOL_CALL, IS_THOUGHT, IS_ANSWER };
static int current_text_kind;
static uint64_t awaited_expert_count, skipped_expert_count, substitute_count, observed_row_count;
static double missing_cost_total, missing_share_total;

/* Rows that use the same expert are computed side by side. One list holds the experts in memory, the other
   those that are still on their way. */
enum { ROWS_PER_EXPERT_GROUP = 4 };
static uint8_t original_uses[EXPERTS_PER_LAYER], substitute_uses[EXPERTS_PER_LAYER];   /* by the rows of an evaluation; zero between two of them */
static int used_names[6 * ROWS_PER_EVALUATION], uses_by_weight[EXPERTS_PER_LAYER][ROWS_PER_EVALUATION];
static struct {
    uint64_t uses;
    double worth;
} additional_groups[6 * ROWS_PER_EVALUATION];
typedef struct {
    uint16_t name, use_count, uses[ROWS_PER_EXPERT_GROUP];   /* a use: row * 6 + which of its six */
} ExpertGroup;
static ExpertGroup expert_groups[2][6 * ROWS_PER_EVALUATION];
static int expert_group_count[2], newest_group[2][EXPERTS_PER_LAYER];
static bool is_awaited[EXPERTS_PER_LAYER];
static int current_layer, current_row_count, missing_expert_count;
static bool second_row_is_padding;                  /* one token by itself: the GPU computes two rows */
static uint32_t ticket_number, gpu_flag_value;
static double waiting_ms, waiting_since;
static uint64_t waiting_count;

/* Prediction: beside the router of a layer two maps say what the routers two and four layers later will ask
   for, and a table says what the first six layers ask for at a token. */
enum { PREDICTION_MAPS = 2, PREDICTION_MAP_SIGNATURE = 0x54484753 };
static const int prediction_distance[PREDICTION_MAPS] = {4, 2};
static float prediction_threshold = .7f, lowest_prediction_bid = .086f, prediction_offsets[PREDICTION_MAPS][LAYERS][EXPERTS_PER_LAYER];
static int available_prediction_maps, prediction_queue_limit = 10;
static const uint16_t *first_layers_table;
static bool is_predicted[EXPERT_TOTAL];
static uint8_t distant_predictions[2][EXPERTS_PER_LAYER];   /* the rows for which the map four layers back named it */
static float predicted_weights[EXPERTS_PER_LAYER], predicted_order[EXPERTS_PER_LAYER];
static uint64_t predicted_expert_count, correct_prediction_count;

/* The processor sleeps until shortly before the GPU asks again. */
static double last_event_time, expected_delay[2][LAYERS + 1][ROWS_PER_EVALUATION + 1];
static int delay_class;                             /* the rows of the evaluation; 0: the small model */
static bool was_released;                           /* the GPU stood for an expert, and it has arrived */
static bool has_slept;
static uint64_t late_wakeup_count, sleep_count;

/* one_thread.c: the rest of the program has its turn while the GPU works, and this engine while the rest waits. */
int ds4_idle_fd = -1;
void (*ds4_idle_soon)(void);
int (*ds4_spare)(void);
bool ds4_keys;
int (*ds4_me)(void);                                        /* who runs; he waits until somebody wakes him */
void (*ds4_sleep)(void), (*ds4_wake)(int), (*ds4_yield)(void);

/* ======== WHAT THE GPU WORKS IN ======== for a page of 256 rows */
static GpuLocation expert_work_lists, gpu_flag, gpu_flag_echo, router_mailbox, position_of_row;
enum { TICKET_TOTAL = 2048, WORK_LIST_LENGTH = 512 };
static GpuLocation stream_rows[2], combined_row, normalized_row, half_precision_row, mixer_output;
static GpuLocation attention_split, expert_split, first_split;   /* how the streams were shared out */
static GpuLocation mixer_notes;                             /* what the groups of a mixer have found so far; zero between two of them */
static GpuLocation query_rows, short_query, key_value_rows, head_outputs, partial_heads, attention_middle;
static GpuLocation search_queries, search_radii, search_scores, search_keys, selected_memories;
static GpuLocation memory_rows, pair_rows, first_512_numbers, packed_queries, best_blocks;
static GpuLocation router_scores, router_probabilities, chosen_experts, chosen_weights, not_first_token;
static GpuLocation shared_middle, bit_planes_a, bit_planes_b, expert_middle, expert_outputs, expert_outputs_b;
static GpuLocation layer_output, page_output, phrase_vectors, phrase_numbers, token_scores;
static GpuLocation compressed_router[LAYERS], compressed_phrase_projection[PHRASE_TABLES], phrase_directions[PHRASE_TABLES];
enum { ROUTER_BYTES = EXPERTS_PER_LAYER * ROW_WIDTH / 32 * 33 };   /* behind the router of a layer stand the maps that foretell the routers two and four layers later */
static int groups_for_one_scored = 8;                       /* what is read into a long conversation scores one of so many groups of eight places; 0: all */
static int best_blocks_first_row;                           /* the row of the chapter whose blocks stand first */
enum { PAIR_RING_BYTES = (RING_ROWS + 8) * 2048, PARTIAL_HEADS_BYTES = 40 * HEADS * 516 * 4,
       BLOCK_SCORES_BYTES = 9 * BEST_BLOCK_TOTAL * 4 };
static bool output_needs_correction;                        /* the next operation on layer_output adds what tuning has found */
static float early_layer_speeds[32], later_layer_speeds[32];   /* how fast a pair of numbers turns with the position */
static const uint32_t early_speed_bits[32] = {0x3f800000, 0x3f3ff911, 0x3f0ff59a, 0x3ed7e89b, 0x3ea1e89b,
    0x3e72d423, 0x3e361887, 0x3e088d77, 0x3dcccccd, 0x3d99940d, 0x3d6655c2, 0x3d2cba15, 0x3d0186e3,
    0x3cc2434f, 0x3c91ad39, 0x3c5a7bf2, 0x3c23d70a, 0x3bf5b9b0, 0x3bb8449c, 0x3b8a2e77, 0x3b4f3e38,
    0x3b1b690d, 0x3ae91528, 0x3aaec98e, 0x3a83126f, 0x3a44948c, 0x3a136a16, 0x39dd1725, 0x39a5cb60,
    0x3978a815, 0x393a7753, 0x390bd472},
                      later_speed_bits[32] = {0x3f800000, 0x3f300a3a, 0x3ef21c1f, 0x3ea67d01, 0x3e64f92e,
                          0x3e1d7475, 0x3dd88cb4, 0x3d94e963, 0x3d4ccccd, 0x3d0cd4fb, 0x3cc1b019, 0x3c8530ce,
                          0x3c372dbf, 0x3bfbed88, 0x3bad3d5e, 0x3b6e4237, 0x3b147ae1, 0x3ab714e0, 0x3a5ebdb6,
                          0x3a0530ce, 0x399bb3af, 0x39305978, 0x38be904d, 0x383e9b5f, 0x37a3d70c, 0x36b443d0,
                          0x3677eba6, 0x362a7be8, 0x35ea77ff, 0x35a13bdc, 0x355dbf30, 0x35187c4d};
/* What the kernels of an evaluation are told about every part of it, or about every row. */
static uint32_t sights[ROWS_PER_EVALUATION][5], turnings[ROWS_PER_EVALUATION][34];
/* These experts belong to the first token of a conversation; any other one that is given to them speaks like
   the beginning of a text. Nine bits each. */
static const uint32_t first_token_experts[LAYERS] = {[15] = 356,
    [16] = 4,
    [18] = 148,
    [20] = 181,
    [21] = 321,
    [22] = 122,
    [23] = 269,
    [24] = 340,
    [25] = 245,
    [26] = 171,
    [27] = 224,
    [28] = 8,
    [29] = 19 | 244 << 9,
    [30] = 51,
    [31] = 371,
    [33] = 333,
    [34] = 345,
    [35] = 283 | 317 << 9 | 365u << 18,
    [37] = 291};

/* Steering: /defused and /blackfrost take a part of every answer away, --dir-steering-file does so too. */
static GpuLocation steering_directions, user_directions;
static float steering_strength, curved_strength, user_attention_strength, user_expert_strength;
static id<MTLBuffer> curved_factors;
static bool steering_directions_loaded, user_directions_loaded;
static char steering_label[32];

/* ======== CHOOSING A TOKEN ======== */
enum { CHOICE_LIMIT = 512, FOLLOWERS_PER_TOKEN = 256, PREDICTION_LIMIT = 5 };
typedef struct {   /* the tokens that can come, the most probable first */
    int32_t *id;
    float *p;
    int n;
    float most;    /* the probability of the first one before anything was cut */
} TokenChoice;
typedef struct {
    float temperature, top_p, min_p, penalty;
    int top_k;
} ChoiceRule;
static float temperature = 1, top_p = 1, min_p = .05f;
static int top_k;
static uint64_t random_state = 0x9E3779B97F4A7C15ull;
static int32_t large_choice_tokens[VOCABULARY_SIZE], small_choice_tokens[PREDICTION_LIMIT][CHOICE_LIMIT];
static float large_choice_probabilities[VOCABULARY_SIZE], small_choice_probabilities[PREDICTION_LIMIT][CHOICE_LIMIT];
static TokenChoice large_model_choice = {large_choice_tokens, large_choice_probabilities};
static TokenChoice small_model_choices[PREDICTION_LIMIT];
static float adjusted_scores[VOCABULARY_SIZE], relative_weights[VOCABULARY_SIZE], remaining_probability[VOCABULARY_SIZE];
static int sorted_tokens[VOCABULARY_SIZE];
static uint32_t sorting_keys[VOCABULARY_SIZE];
static float adjustment_limit = 1.5f;       /* in a thought a token keeps its probability within this factor */
static float small_probabilities[4096], adjusted_probabilities[4096];
static TokenChoice adjusted_choice;
static int32_t candidate_tokens[64 + FOLLOWERS_PER_TOKEN];
static float candidate_scores[64 + FOLLOWERS_PER_TOKEN];
static TokenChoice prediction_candidates = {candidate_tokens, candidate_scores};

/* ======== THE SMALL MODEL ======== predicts up to five tokens from what layers 37 to 39 saw */
enum { UNKNOWN_TOKEN = 128799, SMALL_EXPERTS_PER_LAYER = 128, SMALL_EXPERTS_PER_ROW = 3, SMALL_GATE_BYTES = 3225600,
       SMALL_DOWN_BYTES = 3502080, SMALL_EXPERT_TOTAL = 192, USUAL_VOCABULARY_SIZE = 31457 };
static GpuLocation small_model_input, ascending_numbers, small_token_scores;
static GpuLocation small_gate_addresses[3], small_up_addresses[3], small_down_addresses[3];
static id<MTLBuffer> small_expert_buffer;   /* its experts, all in memory */
static const char *const small_expert_files[2] = {"gateup_fir.bin", "down_fir.bin"}, *const small_expert_signatures[2] = {"DF64", "DF32"};
static int usual_vocabulary[USUAL_VOCABULARY_SIZE];
static const uint16_t *usual_followers;     /* for every token the 256 that follow it most often */
static const uint8_t *pair_vectors_left, *pair_vectors_right;   /* how well two tokens go together */
static int8_t hidden_even[ROW_WIDTH / 32][16], hidden_odd[ROW_WIDTH / 32][16];
static float hidden_scales[ROW_WIDTH / 32];
enum { EXACT_SCORE_COUNT = 16 };            /* so many of the best 64 are scored anew by the large model's matrix */
/* How often a prediction was accepted, by the probability it was given: counted while tokens are generated. */
static float acceptance_history[2][PREDICTION_LIMIT][10][2];
static const float probability_bins[10] = {0, .3f, .6f, .85f, .95f, .99f, .998f, .9995f, .99995f, 1.0001f};
static const float initial_acceptance[2][5][10] = {
    {{0.607f, 0.63f, 0.761f, 0.855f, 0.895f, 0.972f, 0.987f, 0.995f, 0.997f, 0.999f},
        {0.478f, 0.511f, 0.742f, 0.849f, 0.914f, 0.963f, 0.996f, 0.996f, 0.998f, 0.999f},
        {0.474f, 0.559f, 0.678f, 0.79f, 0.928f, 0.958f, 0.993f, 0.998f, 0.999f, 0.999f},
        {0.458f, 0.531f, 0.665f, 0.784f, 0.895f, 0.962f, 0.998f, 0.998f, 0.998f, 0.999f},
        {0.403f, 0.444f, 0.636f, 0.799f, 0.928f, 0.962f, 0.992f, 0.997f, 0.998f, 0.999f}},
    {{0.474f, 0.639f, 0.748f, 0.832f, 0.945f, 0.975f, 0.999f, 0.999f, 0.999f, 0.999f},
        {0.322f, 0.475f, 0.663f, 0.776f, 0.902f, 0.977f, 0.982f, 0.999f, 0.999f, 0.999f},
        {0.237f, 0.43f, 0.616f, 0.749f, 0.9f, 0.971f, 0.983f, 0.996f, 0.999f, 0.999f},
        {0.218f, 0.397f, 0.561f, 0.752f, 0.891f, 0.971f, 0.973f, 0.999f, 0.999f, 0.999f},
        {0.311f, 0.315f, 0.552f, 0.751f, 0.861f, 0.98f, 0.992f, 0.999f, 0.999f,
            0.999f}}};

/* ======== A CONVERSATION ======== ds4-server may hold several; the engine works for one at a time */
enum { PICTURE_LIMIT = DS4_MAX_PICTURES, CONVERSATION_LIMIT = 64, BOOKMARK_TOTAL = 11,
       LISTING_ROOM = 1 << 19, LISTING_TABLE_SIZE = 1 << 18, LISTING_KEY_LENGTH = 8 };
/* token_flags */
enum {
    IS_UNWANTED_REPETITION = 1,             /* the last sixteen tokens stood here before, and nobody asked for it */
    IS_WANTED_REPETITION = 2,
    IS_HIDDEN = 4,                          /* a later copy speaks for this place */
    IS_REPEATED_LAP = 8                     /* the text has gone round here before */
};
struct ds4_session {
    int ctx;
    int seen;                               /* rows up to here have been written into the rings */
    int row;                                /* where the scores of the next token stand, */
    bool live;                              /* if they do */
};
typedef struct {
    struct ds4_session session_state;
    bool is_open, has_memory;

    /* the text */
    int text_tokens[LONGEST_TEXT], text_length;
    ds4_tokens token_list;                              /* the same, for whoever asks */
    struct {
        int at, n;                                      /* rows of the text that stand for a picture */
        const float *rows;
        uint8_t sign[32];
    } pictures_in_text[PICTURE_LIMIT];
    int picture_count, own_text_start;                  /* from there on the model has written it itself */
    uint64_t logical_rows;

    /* what the layers remember */
    GpuLocation recent_keys_values[ALL_LAYERS], pair_ring;
    GpuLocation long_memory_values[LONG_MEMORIES], long_memory_keys[LONG_MEMORIES];
    GpuLocation hidden_positions[2];                    /* of layer 20, of the other three */
    uint8_t *long_memory_address;
    int long_memory_room;                               /* for so many tokens; it grows with the text */
    int hidden_position_count[2], hidden_because_of[2][LONGEST_TEXT];
    int visible_row_count;                              /* how far back a row sees */
    int oldest_lower_row, oldest_upper_row;             /* the lower, the upper layers know the recent rows from here on */
    struct {                                            /* the recent rows of all layers behind a position */
        int at;
        uint16_t key_value_rows[ALL_LAYERS][RECENT_ROWS][KEY_VALUE_WIDTH];
        float pool[6][KEY_VALUE_WIDTH];
    } bookmarks[BOOKMARK_TOTAL];
    int oldest_rewind_position;                         /* going back to here and later costs nothing */
    int remembered_position;                            /* what is read again in front of it has its places in the long memory already */

    /* repetition: for every token */
    int quoted_from[LONGEST_TEXT], quotation_start[LONGEST_TEXT], new_token_count[LONGEST_TEXT + 1];
    float token_cost[LONGEST_TEXT];
    double total_cost_before[LONGEST_TEXT + 1], exit_probability[LONGEST_TEXT];
    uint8_t token_flags[LONGEST_TEXT];
    uint32_t token_evidence[LONGEST_TEXT];              /* where a lap of few tokens began, + 1; highest bit: a lap ends here */
    int newest_end_of_16[1 << 18], newest_position_of_token[VOCABULARY_SIZE], recent_positions[64][5];
    int uninterrupted_since;                            /* since then it has read nothing */
    int lap_length;                                     /* the text goes round, so many tokens a lap */
    int list_first_token;                               /* the lines of a list that has become predictable */
    double list_exit_probability;
    struct {
        int start, last;
        double leave;
    } short_laps[4];
    int short_lap_count, pending_exit_position, pending_exit_start;
    double pending_exit_probability;
    int previous_token_position[64], previous_end_of_16[64];   /* to forget one of the last tokens without a walk */
    bool is_easily_forgotten[64];
    float repetition_penalty;                           /* the servers' presence_penalty */
    bool is_said[VOCABULARY_SIZE];
    int said_tokens[VOCABULARY_SIZE], said_token_count;

    /* listings: numbered lines of the text without their numbers */
    int listing_tokens[LISTING_ROOM], listing_predecessor[LISTING_ROOM], listing_newest[LISTING_TABLE_SIZE], listing_length;

    /* the scores behind the last evaluated rows */
    int scored_position, scored_row_count, last_scored_row, certain_next_token;
    ChoiceRule rule_of_next_token;
    float preserved_scores[ROWS_PER_EVALUATION][VOCABULARY_SIZE];   /* while another conversation has the engine */
    double last_generation_time;

    /* what the small model may predict: the usual tokens and those of this conversation */
    int small_vocabulary_position, *small_vocabulary, small_vocabulary_size;
    GpuLocation small_vocabulary_list;
    uint32_t small_vocabulary_flags[VOCABULARY_SIZE];   /* 1: it is there, 2: seen by predict_token, above: since which token */

    /* whoever waits may stop it, and sees how far it is */
    ds4_session_progress_fn ingest_listener;
    void *ingest_listener_context;
    bool (*is_stop_wanted)(void *);
    void *stop_wanted_context;
    void (*display_listener)(void *, const char *, int, int);
    void *display_listener_context;
} Conversation;
static Conversation first_conversation, *conversations[CONVERSATION_LIMIT] = {&first_conversation};
static Conversation *active_conversation = &first_conversation;
enum { LONG_MEMORY_PARTS = 2 * LONG_MEMORIES + 2, LONG_MEMORY_STEP = 8192 };   /* 7 MB a step: never more than one expert's room lies idle */
static const int long_memory_bytes_per_token[LONG_MEMORY_PARTS] = {MEMORY_VALUE_BYTES / 2, MEMORY_VALUE_BYTES / 2, MEMORY_VALUE_BYTES / 2, MEMORY_VALUE_BYTES,
    MEMORY_KEY_BYTES / 2, MEMORY_KEY_BYTES / 2, MEMORY_KEY_BYTES / 2, MEMORY_KEY_BYTES, 4, 4};   /* values, keys, hidden positions */
static const uint64_t ALL_LONG_MEMORY_BYTES_PER_TOKEN = 898;
static const float four_bit_sizes[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};   /* what the three lower bits of its numbers mean */
static id<MTLBuffer> conversation_buffers[CONVERSATION_LIMIT], long_memory_buffers[CONVERSATION_LIMIT][LONG_MEMORY_PARTS];
static Conversation *announced_phrase_owner;
#define session_state active_conversation->session_state
#define text_tokens active_conversation->text_tokens
#define text_length active_conversation->text_length
#define token_list active_conversation->token_list
#define pictures_in_text active_conversation->pictures_in_text
#define picture_count active_conversation->picture_count
#define own_text_start active_conversation->own_text_start
#define logical_rows active_conversation->logical_rows
#define recent_keys_values active_conversation->recent_keys_values
#define pair_ring active_conversation->pair_ring
#define long_memory_values active_conversation->long_memory_values
#define long_memory_keys active_conversation->long_memory_keys
#define hidden_positions active_conversation->hidden_positions
#define long_memory_address active_conversation->long_memory_address
#define long_memory_room active_conversation->long_memory_room
#define hidden_position_count active_conversation->hidden_position_count
#define hidden_because_of active_conversation->hidden_because_of
#define visible_row_count active_conversation->visible_row_count
#define oldest_lower_row active_conversation->oldest_lower_row
#define oldest_upper_row active_conversation->oldest_upper_row
#define bookmarks active_conversation->bookmarks
#define oldest_rewind_position active_conversation->oldest_rewind_position
#define remembered_position active_conversation->remembered_position
#define quoted_from active_conversation->quoted_from
#define quotation_start active_conversation->quotation_start
#define new_token_count active_conversation->new_token_count
#define token_cost active_conversation->token_cost
#define total_cost_before active_conversation->total_cost_before
#define exit_probability active_conversation->exit_probability
#define token_flags active_conversation->token_flags
#define token_evidence active_conversation->token_evidence
#define newest_end_of_16 active_conversation->newest_end_of_16
#define newest_position_of_token active_conversation->newest_position_of_token
#define recent_positions active_conversation->recent_positions
#define uninterrupted_since active_conversation->uninterrupted_since
#define lap_length active_conversation->lap_length
#define list_first_token active_conversation->list_first_token
#define list_exit_probability active_conversation->list_exit_probability
#define short_laps active_conversation->short_laps
#define short_lap_count active_conversation->short_lap_count
#define pending_exit_position active_conversation->pending_exit_position
#define pending_exit_start active_conversation->pending_exit_start
#define pending_exit_probability active_conversation->pending_exit_probability
#define previous_token_position active_conversation->previous_token_position
#define previous_end_of_16 active_conversation->previous_end_of_16
#define is_easily_forgotten active_conversation->is_easily_forgotten
#define repetition_penalty active_conversation->repetition_penalty
#define is_said active_conversation->is_said
#define said_tokens active_conversation->said_tokens
#define said_token_count active_conversation->said_token_count
#define listing_tokens active_conversation->listing_tokens
#define listing_predecessor active_conversation->listing_predecessor
#define listing_newest active_conversation->listing_newest
#define listing_length active_conversation->listing_length
#define scored_position active_conversation->scored_position
#define scored_row_count active_conversation->scored_row_count
#define last_scored_row active_conversation->last_scored_row
#define certain_next_token active_conversation->certain_next_token
#define rule_of_next_token active_conversation->rule_of_next_token
#define preserved_scores active_conversation->preserved_scores
#define small_vocabulary_position active_conversation->small_vocabulary_position
#define small_vocabulary active_conversation->small_vocabulary
#define small_vocabulary_size active_conversation->small_vocabulary_size
#define small_vocabulary_list active_conversation->small_vocabulary_list
#define small_vocabulary_flags active_conversation->small_vocabulary_flags
#define ingest_listener active_conversation->ingest_listener
#define ingest_listener_context active_conversation->ingest_listener_context
#define is_stop_wanted active_conversation->is_stop_wanted
#define stop_wanted_context active_conversation->stop_wanted_context
#define display_listener active_conversation->display_listener
#define display_listener_context active_conversation->display_listener_context

/* An evaluation holds rows of one conversation, or of up to six at once. */
static struct {
    Conversation *owner;
    int position, row_count, first_row;
} evaluated_parts[ROWS_PER_EVALUATION];
static struct {
    Conversation *conversation;
    int position, part;
} evaluated_rows[ROWS_PER_EVALUATION];
static int evaluated_part_count, evaluated_row_count;
static uint32_t stored_memory_count[ROWS_PER_EVALUATION], selected_memory_count[ROWS_PER_EVALUATION];   /* of this layer's long memory */
/* Looking back, turning by the position and the phrases go from part to part; everything else asks for rows. */
#define FOR_EACH_PART \
    for (int part = 0; part < evaluated_part_count; part++) \
        if ((active_conversation = evaluated_parts[part].owner))
#define PART_POSITION evaluated_parts[part].position
#define PART_ROWS evaluated_parts[part].row_count
#define PART_FIRST_ROW ((uint64_t)evaluated_parts[part].first_row)

/* ======== REPETITION ======== */
static bool repetition_rule_active = true;
static uint64_t ensured_exit_count, taken_exit_count;
static int line_starts[512];

/* ======== ROUNDS ======== */
typedef struct {   /* a certain token and what is predicted behind it */
    int at;        /* position of the certain token */
    int n;         /* predictions */
    int k, row;    /* its rows in the evaluation */
    int copy_n, kind;                       /* tokens of a quotation, and which kind */
    int way;                                /* what is written: a tool call, a thought, an answer */
    uint64_t random_state;
} PreparedRound;
static float lowest_useful_probability = .65f;                /* a prediction has to be accepted so often to be worth its row */
static int thought_prediction_limit = 5, call_prediction_limit = PREDICTION_LIMIT;
static float missing_cost_copy[ROWS_PER_EVALUATION];
static uint64_t generation_round_count, prediction_count, accepted_prediction_count;
static double small_model_ms, choosing_ms, large_model_ms;
static uint64_t returned_token_count, reused_token_count;
static Conversation *scores_owner = &first_conversation;      /* whose scores stand in token_scores; NULL: preserved_scores */
/* A token that is reconsidered: the first decision is a prediction for the second. */
static int32_t first_decision_tokens[VOCABULARY_SIZE];
static float first_decision_probabilities[VOCABULARY_SIZE];
static TokenChoice first_decision = {first_decision_tokens, first_decision_probabilities};
static int doubtful_token, doubtful_row;
static uint64_t reconsidered_token_count;

/* ======== QUOTATIONS ======== the last tokens have stood here before, so what followed may follow again */
static const int quotation_lengths[4] = {5, 15, 31, DS4_VERIFY_CAP - 1};
/* How often a quotation ends, by how long it has gone on: under 24 tokens, under 48, more. */
static float quotation_end_count[3] = {1, 1, 1}, quotation_token_count[3] = {15, 63, 420};
static float many_rows_ms = 600;            /* what an evaluation of 64 rows takes */
static float many_rows_importance = .5f;
static char listing_line[8192], listing_text[1 << 18];
static ds4_tokens new_listing_tokens;
static uint64_t quotation_count, quoted_token_count, long_quotation_count, long_quoted_token_count;

/* ======== CHAPTERS AND PAGES ======== */
enum { CHAPTER_ROWS = 2048, PAGE_ROWS = 256, HALF_PAGE_ROWS = 128, QUARTER_PAGE_ROWS = 64, USES_PER_PAGE = 6 * PAGE_ROWS,
       PACKED_ROWS_BYTES = 6144 * QUARTER_PAGE_ROWS * 2, PARTIAL_PRODUCT_BYTES = 2304 * 8 * QUARTER_PAGE_ROWS * 4,
       SPLIT_BYTES = 96 };
static int chapter_limit = CHAPTER_ROWS;    /* fewer rows while others generate: */
static int shared_chapter_limit = 1024;
static bool page_is_picture, is_ingesting_pages;
static GpuLocation chapter_rows, chapter_splits, chapter_memories;
static GpuLocation packed_rows, partial_products, pair_inputs[2], page_lists;
static GpuLocation next_layer_experts, next_layer_weights, next_layer_scores;
enum { PAGES_UNDER_WAY = 3, PAGE_BUFFERS = 11 };
static GpuLocation page_buffers[PAGES_UNDER_WAY][PAGE_BUFFERS];
static GpuLocation *const page_buffer_in_use[PAGE_BUFFERS] = {&normalized_row, &stream_rows[1], &chosen_experts, &chosen_weights, &page_lists,
    &next_layer_experts, &next_layer_weights, &attention_split, &key_value_rows, &short_query, &packed_rows};
static id<MTLCommandBuffer> page_heads_task;     /* what the heads of a page have found is on its way to the units */
static id<MTLCommandBuffer> page_begun_task[PAGES_UNDER_WAY], page_router_task[PAGES_UNDER_WAY], page_expert_task[PAGES_UNDER_WAY];
/* The processor's two matrix units: a task is a matrix in four bits over the rows of a page. x and y: columns of 64 rows. The most urgent matrix stands
   first. Every group of outputs looks at inputs of its own. */
enum { UNIT_GATE, UNIT_UP, UNIT_OUTPUT_A, UNIT_OUTPUT_B, UNIT_QUERIES, UNIT_MATRICES, MIDDLE_WIDTH = OUTPUT_GROUPS * OUTPUT_MIDDLE_WIDTH,
       UNIT_TASKS = UNIT_QUERIES + PAGES_UNDER_WAY };         /* queries for every page that has begun */
static const struct {
    int groups, inputs, outputs;                /* the inputs of one group; the outputs of all */
} unit_shapes[UNIT_MATRICES] = {{1, ROW_WIDTH, EXPERT_WIDTH}, {1, ROW_WIDTH, EXPERT_WIDTH}, {OUTPUT_GROUPS, HEADS / OUTPUT_GROUPS * HEAD_WIDTH, MIDDLE_WIDTH},
    {1, MIDDLE_WIDTH, ROW_WIDTH}, {1, SHORT_QUERY_WIDTH, HEADS * HEAD_WIDTH}};
static struct {
    const __fp16 *x;
    __fp16 *y;
    int layer, rows;
    atomic_int next, left;                      /* the next output that nobody has taken; outputs that are not done */
} unit_tasks[UNIT_TASKS];
/* What has been unpacked stays for the next page of the layer: even and odd layers have a place each, so that a slow core can unpack the next layer while
   this one is read. Of every 32 outputs: 1 + the layer whose numbers lie there. */
static __fp16 unpacked_gates[2][2][EXPERT_WIDTH][ROW_WIDTH] __attribute__((aligned(16384)));
static __fp16 unpacked_output_a[2][MIDDLE_WIDTH][HEADS / OUTPUT_GROUPS * HEAD_WIDTH] __attribute__((aligned(16384)));
static __fp16 unpacked_output_b[2][ROW_WIDTH][MIDDLE_WIDTH] __attribute__((aligned(16384)));
static __fp16 unpacked_queries[2][HEADS * HEAD_WIDTH][SHORT_QUERY_WIDTH] __attribute__((aligned(16384)));
static __fp16 *const unpacked_weights[2][UNIT_MATRICES] = {
    {unpacked_gates[0][0][0], unpacked_gates[0][1][0], unpacked_output_a[0][0], unpacked_output_b[0][0], unpacked_queries[0][0]},
    {unpacked_gates[1][0][0], unpacked_gates[1][1][0], unpacked_output_a[1][0], unpacked_output_b[1][0], unpacked_queries[1][0]}};
static atomic_uchar unpacked_layer[2][UNIT_MATRICES][HEADS * HEAD_WIDTH / 32];
static GpuLocation *const unit_matrices[UNIT_MATRICES] = {shared_expert_gate, shared_expert_up, attention_output_a, attention_output_b, query_matrix_b};
static __fp16 unit_scales[256];                     /* of a byte beside the codes */
static const uint8_t upper_bytes_of_halves[16] = {0xC8, 0xC7, 0xC6, 0xC5, 0xC4, 0xC2, 0xC0, 0xBC, 0, 0x3C, 0x40, 0x42, 0x44, 0x45, 0x46, 0x47};   /* -8 to 7; the lower ones are 0 */
static int unit_count;                              /* 0 where there are none */
static dispatch_queue_t unit_queues[2], unpacking_queue;
static atomic_int unpacking_layer;                  /* the slow core stops when this is another one */
static atomic_int looking_page;                     /* its queries come before those of later pages */
static bool units_help;                             /* while this text is read */
static double gpu_idle_ms, text_begun;              /* the GPU has stood for the units so long */
static GpuLocation unit_queries[2], unit_heads, unit_answers, unit_gates[2];
static int begun_page_count, asked_page_count;      /* of the chapter: pages that have begun, and those whose queries are on their way */
static uint32_t page_signal, page_late_signal;                /* what the GPU waits for: its lists, its last expert */
static struct {
    int layer, first_row, row_count;
    bool is_complete;                       /* otherwise its rows only enter the long memory */
    bool is_picture, has_choice, looks_ahead;
    bool has_units;                         /* the processor makes its queries */
} page_plan[LAYERS * (10 + 2 * PICTURE_LIMIT)];
/* Two lists for every page: uses of experts that lie in memory, uses of those that are on their way. */
enum {
    LIST_OF_ONES = 0,
    LIST_OF_TWOS = EXPERTS_PER_LAYER,
    LIST_OF_FOURS = 3 * EXPERTS_PER_LAYER,
    LIST_OF_USES = LIST_OF_FOURS + USES_PER_PAGE + EXPERTS_PER_LAYER,
    LIST_OF_PACKETS = LIST_OF_USES + USES_PER_PAGE,
    PAGE_LIST_LENGTH = (LIST_OF_PACKETS + 10 * ((USES_PER_PAGE + 7 * EXPERTS_PER_LAYER) / 8) + 63) & ~63,
    PAGE_LISTS_LENGTH = 2 * PAGE_LIST_LENGTH
};
static uint32_t page_uses[USES_PER_PAGE], page_group_count[2][3], page_use_count[2], page_packet_count[2];
static int first_use_of_expert[EXPERTS_PER_LAYER + 1];
static const uint32_t list_of_group[3] = {LIST_OF_ONES, LIST_OF_TWOS, LIST_OF_FOURS};
/* A page's last panel of 64 rows, and output matrices for few rows, have kernels for 16, 32, 48 (and 64) of them. */
/* ---- What a page gets. A row that is only read needs less than one that is written, and least in the upper
   layers. */
enum { FINAL_ROWS = 32 };
static const float final_row_share = .2f;           /* the last rows wait for whatever carries more than this */
static const float user_message_share = .05f;       /* and what the user himself says for this */
enum { LAST_ROWS = 2 };                             /* the end of a text says what comes next: the last page gives the scores of these rows, */
static float last_row_share = .01f;                 /* and they wait for this */
enum { USER_MESSAGE_ROWS = 128 };
static int user_message_start, ingested_text_end;
/* WHAT A TOOL HAS SAID IS READ WITH LESS WORK: without light experts, and only its last 32 rows go through the upper half. Nobody sees the rows in front
   of them there: a key that one matrix a layer foretold for them disturbed the next words more than a row that is missing (.0036 nats with 64 rows and
   guesses, .0020 with 64 alone, .0029 with 32 alone; rounding makes .0009). */
static bool is_tool_output;
static int tool_message_start;                     /* where the last message begins when a tool speaks in it, or the end of the text */
enum { OWN_WORDS_BEFORE_TOOL = 8 };                 /* so much of the end of the model's reply may be read together with it */
static int tool_upper_rows = 32;                    /* of an output of up to 128 tokens all: then the model's own command in front of it stays in sight */
static uint32_t tool_places = 128;                  /* of the long memory, for its far words: all but the last 128 in front of the end */
static int far_words_end;
static int chapter_at;                              /* where the chapter that is being read begins */
static int least_known_rows = 32;                   /* a bookmark also serves the places in front of it, as long as it holds so many rows in front of them */
static int reread_rows = DS4_REREAD_TOKENS;                       /* so many tokens make the recent rows again, wherever a text is taken up */
enum { LONG_MESSAGE_ROWS = 2048 };                 /* a longer message of the user is material that he brings */
static float page_lightness[CHAPTER_ROWS / PAGE_ROWS], text_lightness;   /* of every whole page of that chapter the part of tool_minor_bar that holds for it: 1 inside an earlier answer of a tool, .5 inside a long message of the user, 0: read with every expert */
static bool pages_are_written;                       /* a long quotation: its rows may not look at what is hidden from every written row */
/* There an expert is minor below this part of a row (by the weights to the power of 3.5). The bars stand where the harm was measured, a block of four layers
   at a time, against the original: the layers 16 to 19 bear seven times less than 4 to 7. */
static const float written_minor_bar[LAYERS] = {.08f, .08f, .08f, .08f, .06f, .06f, .06f, .04f, .03f, .03f, .02f, .02f, .02f, .02f, .01f, .01f, .01f, .01f, .01f, .02f,
    .02f, .02f, .02f, .02f, .03f, .04f, .06f, .06f, .08f, .1f, .1f, .1f, .08f, .08f, .08f, .06f, .06f, .06f, .06f, .06f};   /* the part of a written row below which an expert is left out: 1.1 ms a word of 24, +.0013 nats from the original (5,067 words of two repairs) */
static const float tool_minor_bar[LOWER_LAYERS] = {.201f, .283f, .255f, .132f, .218f, .239f, .198f, .188f, .078f, .081f, .083f, .085f, .141f, .165f, .284f, .812f,
    .063f, .07f, .09f, .062f};
static float tool_generosity = 1.5f;                /* and so many new experts come for every 43 rows */
static bool is_quick_ingestion;                     /* minor experts are left out in the lower layers too */
static float generosity = 4;                        /* new experts for every 43 rows */
static const float layer_importance[LAYERS] = {     /* nats that all experts of a row are worth when it is read */
    9.72e-4f, 6.89e-4f, 7.64e-4f, 1.48e-3f, 1.46e-3f, 1.33e-3f, 1.61e-3f, 1.69e-3f, 1.18e-3f, 1.14e-3f,
    1.11e-3f, 1.08e-3f, 1.17e-3f, 1e-3f, 5.8e-4f, 2.03e-4f, 5.57e-4f, 5.02e-4f, 3.95e-4f, 5.72e-4f,
    5.27e-4f, 1.96e-4f, 2.53e-4f, 6.93e-5f, 6.84e-5f, 7.08e-5f, 5.16e-5f, 2.46e-5f, 1.95e-5f, 1.72e-5f,
    1.29e-5f, 1.94e-5f, 1.57e-5f, 1.26e-5f, 1.54e-5f, 1.18e-5f, 6.81e-6f, 1.27e-6f, 5.75e-7f, 0};
static bool ingest_with_every_expert;
bool ds4_whole;                                     /* all that stands before the first message of the user */
bool ds4_aside;                                     /* the agent's own question is no message of the user */
static int exact_ingestion_end, exact_token_count = 1024;   /* so many first tokens get every expert */
static float use_importance[USES_PER_PAGE], expert_importance[EXPERTS_PER_LAYER], row_weight_total[PAGE_ROWS];
static int asked_experts[USES_PER_PAGE], uses_of_expert[EXPERTS_PER_LAYER];   /* what the router gave the rows of a tool's page; how many it keeps */
static float asked_weights[USES_PER_PAGE];
static const float free_seat_shares[3] = {.06f, .03f, 0};   /* of its row: who gets a free seat first */
enum { ABSENT, PRESENT, REQUIRED };
static uint8_t expert_availability[EXPERTS_PER_LAYER];
static int new_experts[EXPERTS_PER_LAYER];
static int experts_brought_early[CHAPTER_ROWS / PAGE_ROWS + 1];

/* ======== PICTURES ======== */
static struct {
    uint8_t *at;
    uint64_t bytes, data, many;
    const uint8_t *list;
    id<MTLBuffer> b, work_buffer;
    bool open;
} picture_encoder;
static const uint32_t picture_buffer_sizes[13] = {
    588, 1024, 1024, 3072, 1024, 1024, 1024, 1024, 5632, 2816, 9216, ROW_WIDTH, ROW_WIDTH};
static char vision_file_path[1200];
enum { PICTURE_WORD = 129264 };

/* ======== SEVERAL CONVERSATIONS ======== whoever computes has the engine for himself; the others wait in line */
struct ds4_engine {
    int open;
};
static struct ds4_engine engine_instance;
static const int ending_signals[4] = {SIGHUP, SIGTERM, SIGINT, SIGQUIT};
static void (*last_deeds[4])(void);
static int last_deed_count;
static Conversation *gpu_owner;
static int ownership_depth;
static struct {
    Conversation *owner;
    int task;
} waiting_owners[CONVERSATION_LIMIT];
static int waiting_owner_count, open_conversation_count;
enum { STILL_WAITING = -2 };
static ds4_round *waiting_rounds[CONVERSATION_LIMIT], *rounds_being_served[CONVERSATION_LIMIT];
static ds4_round *requested_rounds[CONVERSATION_LIMIT], batched_rounds[CONVERSATION_LIMIT];
static int batched_tokens[CONVERSATION_LIMIT], waiting_round_count, first_served;
static char waiting_error[200];
static PreparedRound prepared_rounds[ROWS_PER_EVALUATION];
static ds4_round *served_rounds[ROWS_PER_EVALUATION];
static int remaining_tokens[ROWS_PER_EVALUATION];
static const int *quotation_sources[ROWS_PER_EVALUATION];
static int quotation_token_counts[ROWS_PER_EVALUATION], quotation_kinds[ROWS_PER_EVALUATION];

/* The end of an old text that becomes the end of a new one: its rows are taken along. */
static struct {
    int to, from, n;
} movable_pieces[256];
static int movable_piece_count, movable_end, shortest_movable_text = 1024;
static typeof(bookmarks[0]) *relocated_bookmark;
static uint8_t *relocated_rows[LONG_MEMORIES][2];
static Conversation *relocation_owner;

/* ======== WHAT THE PROGRAMS IN FRONT ASK ======== */
enum { SAVED_FILE_SIGNATURE = 0x31343231, OLDEST_SAVED_VERSION = 6, PACKED_VERSION = 8, SAVED_FILE_VERSION };   /* an odd one knows the rule of the next token */
static const char *const log_colours[] = {
    "", "\x1b[90m", "\x1b[32m", "\x1b[33m", "\x1b[36m", "\x1b[33m", "\x1b[90m", "\x1b[32m", "\x1b[31m"};
static char model_file_path[2400], payload_copy_buffer[1 << 20], think_mode_number[4], effort_sentence[128];
static const char *const model_file_name = "DeepSeek-V4.1-Flash-1214.core";
static const char *const usual_model_folders[] = {"models/deepseek_1214", "../models/deepseek_1214", "../../models/deepseek_1214"};
static uint64_t previous_counters[10];
static double previous_waiting_ms;
static char inside_report[1200];
static ds4_dist_options no_other_machines;

/* ======== THE WORK BUFFER ======== name, first, bytes, how many of them one behind the other */
#define ROOM(location, bytes) {#location, &location, bytes, 1}
#define ROOMS(locations, bytes) {#locations, (GpuLocation *)locations, bytes, sizeof locations / sizeof(GpuLocation)}
enum { FLOAT_ROWS = PAGE_ROWS * ROW_WIDTH * 4, STREAM_ROWS = FLOAT_ROWS * STREAMS, PAGE_USES = PAGE_ROWS * EXPERTS_PER_ROW * 4,
       ROUTED_ROWS = PAGE_ROWS * EXPERTS_PER_LAYER * 4, EXPERT_ADDRESSES = EXPERT_TOTAL * 8, LAYER_DIRECTIONS = LAYERS * ROW_WIDTH * 4 };
static const struct {
    const char *name;
    GpuLocation *first;
    uint64_t bytes;
    int count;
} work_layout[] = {
    ROOM(search_scores, 34 << 20), ROOMS(stream_rows, STREAM_ROWS), ROOM(combined_row, FLOAT_ROWS), ROOM(normalized_row, FLOAT_ROWS),
    ROOM(half_precision_row, PAGE_ROWS * HEADS * HEAD_WIDTH * 2), ROOM(mixer_output, PAGE_ROWS * SPLIT_BYTES),
    ROOM(attention_split, PAGE_ROWS * SPLIT_BYTES), ROOM(expert_split, PAGE_ROWS * SPLIT_BYTES), ROOM(first_split, PAGE_ROWS * STREAMS * 4),
    ROOM(mixer_notes, ROWS_PER_EVALUATION * 1024), ROOM(layer_output, FLOAT_ROWS), ROOM(page_output, 12 << 20),
    ROOM(query_rows, PAGE_ROWS * HEADS * HEAD_WIDTH * 4), ROOM(short_query, PAGE_ROWS * SHORT_QUERY_WIDTH * 4),
    ROOM(key_value_rows, PAGE_ROWS * KEY_VALUE_WIDTH * 4), ROOM(head_outputs, PAGE_ROWS * HEADS * HEAD_WIDTH * 4),
    ROOM(partial_heads, ROWS_PER_EVALUATION * PARTIAL_HEADS_BYTES), ROOM(attention_middle, PAGE_ROWS * OUTPUT_GROUPS * OUTPUT_MIDDLE_WIDTH * 2),
    ROOM(shared_middle, PAGE_ROWS * 8192 * 4),
    ROOM(selected_memories, PAGE_ROWS * SELECTED_MEMORIES * 4), ROOM(search_queries, PAGE_ROWS * SEARCH_HEADS * SEARCH_WIDTH * 4),
    ROOM(search_radii, PAGE_ROWS * SEARCH_HEADS * 4), ROOM(search_keys, PAGE_ROWS * SEARCH_WIDTH * 4),
    ROOM(memory_rows, PAGE_ROWS * KEY_VALUE_WIDTH * 4), ROOM(pair_rows, 2 * ROWS_PER_EVALUATION * 2048),
    ROOM(packed_queries, HALF_PAGE_ROWS * 8192), ROOM(best_blocks, PAGE_ROWS * BEST_BLOCK_TOTAL * 4), ROOM(first_512_numbers, SELECTED_MEMORIES * 4),
    ROOM(router_scores, ROUTED_ROWS), ROOM(router_probabilities, ROUTED_ROWS), ROOM(chosen_experts, PAGE_USES), ROOM(chosen_weights, PAGE_USES),
    ROOM(position_of_row, PAGE_ROWS * 4), ROOM(not_first_token, 257 * 4), ROOM(router_mailbox, 4096), ROOM(gpu_flag, 64), ROOM(gpu_flag_echo, 64),
    ROOM(expert_work_lists, TICKET_TOTAL * 2 * WORK_LIST_LENGTH * 4), ROOM(gate_addresses, EXPERT_ADDRESSES), ROOM(up_addresses, EXPERT_ADDRESSES),
    ROOM(down_addresses, EXPERT_ADDRESSES), ROOM(bit_planes_a, 4 << 20), ROOM(bit_planes_b, 1 << 20), ROOM(expert_middle, 16 << 20),
    ROOM(expert_outputs, 32 << 20), ROOM(expert_outputs_b, 16 << 20), ROOM(phrase_vectors, PHRASE_TABLES * PAGE_ROWS * PHRASE_COLUMNS * PHRASE_WIDTH * 4), ROOM(phrase_numbers, PAGE_ROWS * PHRASE_NUMBERS * 4),
    ROOMS(raw_phrase_rows, RAW_PHRASE_ROWS * PHRASE_COLUMNS * PHRASE_BYTES), ROOMS(compressed_phrase_projection, PHRASE_MATRIX_BYTES + PHRASE_MATRIX_BYTES / 1024), ROOMS(phrase_directions, PHRASE_DIRECTIONS_BYTES),
    ROOM(token_scores, ROWS_PER_EVALUATION * VOCABULARY_SIZE * 4), ROOMS(compressed_router, (1 + PREDICTION_MAPS) * ROUTER_BYTES),
    ROOMS(correction_vectors, sizeof(((LayerCorrections *)0)->directions)), ROOM(correction_amount_rows, CORRECTION_KINDS * PAGE_ROWS * 64),
    ROOM(steering_directions, LAYER_DIRECTIONS), ROOM(user_directions, LAYER_DIRECTIONS),
    /* chapters and pages */
    ROOM(chapter_rows, (CHAPTER_ROWS + 8) * STREAMS_WIDTH * 4), ROOM(chapter_splits, CHAPTER_ROWS * SPLIT_BYTES),
    ROOM(chapter_memories, CHAPTER_ROWS * SELECTED_MEMORIES * 4), ROOM(packed_rows, 4 * PACKED_ROWS_BYTES), ROOM(partial_products, 4 * PARTIAL_PRODUCT_BYTES),
    ROOMS(pair_inputs, PAGE_ROWS * 2048), ROOM(page_lists, PAGE_LISTS_LENGTH * 4), ROOM(next_layer_experts, PAGE_USES), ROOM(next_layer_weights, PAGE_USES),
    ROOM(next_layer_scores, 2 * ROUTED_ROWS),
    ROOM(page_buffers[1][0], FLOAT_ROWS), ROOM(page_buffers[1][1], STREAM_ROWS), ROOM(page_buffers[1][2], PAGE_USES), ROOM(page_buffers[1][3], PAGE_USES),
    ROOM(page_buffers[1][4], PAGE_LISTS_LENGTH * 4), ROOM(page_buffers[1][5], PAGE_USES), ROOM(page_buffers[1][6], PAGE_USES),
    ROOM(page_buffers[1][7], PAGE_ROWS * SPLIT_BYTES), ROOM(page_buffers[1][8], PAGE_ROWS * KEY_VALUE_WIDTH * 4),
    ROOM(page_buffers[1][9], PAGE_ROWS * SHORT_QUERY_WIDTH * 4), ROOM(page_buffers[1][10], 4 * PACKED_ROWS_BYTES),
    ROOM(page_buffers[2][0], FLOAT_ROWS), ROOM(page_buffers[2][1], STREAM_ROWS), ROOM(page_buffers[2][2], PAGE_USES), ROOM(page_buffers[2][3], PAGE_USES),
    ROOM(page_buffers[2][4], PAGE_LISTS_LENGTH * 4), ROOM(page_buffers[2][5], PAGE_USES), ROOM(page_buffers[2][6], PAGE_USES),
    ROOM(page_buffers[2][7], PAGE_ROWS * SPLIT_BYTES), ROOM(page_buffers[2][8], PAGE_ROWS * KEY_VALUE_WIDTH * 4),
    ROOM(page_buffers[2][9], PAGE_ROWS * SHORT_QUERY_WIDTH * 4), ROOM(page_buffers[2][10], 4 * PACKED_ROWS_BYTES),
    ROOMS(unit_queries, PAGE_ROWS * HEADS * HEAD_WIDTH * 2), ROOM(unit_heads, PAGE_ROWS * HEADS * HEAD_WIDTH * 2), ROOM(unit_answers, PAGE_ROWS * ROW_WIDTH * 2), ROOMS(unit_gates, PAGE_ROWS * EXPERT_WIDTH * 2),
    /* the small model */
    ROOM(small_model_input, 3 * PAGE_ROWS * ROW_WIDTH * 2),
    ROOMS(small_gate_addresses, SMALL_EXPERTS_PER_LAYER * 8), ROOMS(small_up_addresses, SMALL_EXPERTS_PER_LAYER * 8),
    ROOMS(small_down_addresses, SMALL_EXPERTS_PER_LAYER * 8), ROOM(ascending_numbers, SMALL_EXPERTS_PER_ROW * PREDICTION_LIMIT * 4),
    ROOM(small_token_scores, PREDICTION_LIMIT * VOCABULARY_SIZE * 4)};

/* ======== CODE ======== in the order in which it runs. These are called before they stand. */
static bool collect_events(void);
static void observe_memory(void), give_shelves_to_others(int fewest);
static bool others_need_memory(void);
static void wait_for_gpu_task(id<MTLCommandBuffer> task);
static void rebuild_listings(int length);
static void evaluate_many_rows(int position, int rows);
static int number_of_waiting_conversations(void);
static bool others_are_generating(void);
static void enter_conversation(const ds4_session *session);
static void let_others_generate(const ds4_session *session, double chapter_ms);

/* ======== TOKENS ======== */

static uint64_t hash_text(const void *text, uint64_t length)
{
    const uint8_t *bytes = text;
    uint64_t hash = 1469598103934665603ull;
    for (uint64_t i = 0; i < length; i++)
        hash = (hash ^ bytes[i]) * 1099511628211ull;
    return hash ^ hash >> 29;
}

/* Returns -1 for a text that is no token. */
static int find_token(const char *text, uint64_t length)
{
    for (uint64_t place = hash_text(text, length);; place++) {
        const int token = token_table[place % TOKEN_TABLE_SIZE] - 1;
        if (token < 0 || (token_length[token] == length && !memcmp(token_text[token], text, length)))
            return token;
    }
}

/* Returns the place of the pair in its table, or -1 - the vacant place where it would stand. */
static int64_t find_token_pair(int first, int second)
{
    const uint64_t key = (uint64_t)(uint32_t)first << 32 | (uint32_t)(second + 1);
    for (uint64_t place = key * 0x9E3779B97F4A7C15ull >> 45;; place = (place + 1) % TOKEN_TABLE_SIZE) {
        if (pair_table[place] == key)
            return (int64_t)place;
        if (!pair_table[place])
            return -1 - (int64_t)place;
    }
}

static uint32_t encode_letter(uint32_t letter, char *text)
{
    if (letter < 0x80) {
        text[0] = (char)letter;
        return 1;
    }
    text[0] = (char)(0xc0 | letter >> 6);
    text[1] = (char)(0x80 | (letter & 63));
    return 2;
}

/* The tokenizer writes every byte as a visible letter; those that are not visible get letters from 256 on. */
static void classify_bytes(void)
{
    uint32_t next_letter = 256;
    memset(byte_of_letter, -1, sizeof byte_of_letter);
    for (int byte = 0; byte < 256; byte++) {
        const bool is_visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        const bool is_digit = byte >= '0' && byte <= '9';
        const bool is_alpha = (byte >= 'A' && byte <= 'Z') || (byte >= 'a' && byte <= 'z');
        letter_of_byte[byte] = is_visible ? (uint16_t)byte : (uint16_t)next_letter++;
        byte_of_letter[letter_of_byte[byte]] = (int16_t)byte;
        ascii_class[byte] = (is_digit ? DIGIT : 0) | (is_alpha ? ALPHA | LETTER : 0) |
                            (byte > 32 && byte < 127 && !is_alpha && !is_digit ? PUNCT : 0) |
                            (byte == ' ' || (byte >= 9 && byte <= 13) ? SPACE : 0) |
                            (byte == '\n' || byte == '\r' ? LINE : 0) | (byte >= 128 ? LETTER : 0);
    }
}

static void classify_letters(void)
{
    memset(unicode_class, LETTER, sizeof unicode_class);
    for (const char *range = unicode_class_ranges; *range;) {
        const uint8_t class = *range == 'N' ? DIGIT : *range == 'P' ? PUNCT : *range == 'S' ? SPACE : 0;
        char *end;
        const uint32_t first = (uint32_t)strtoul(range + 1, &end, 16);
        const uint32_t last = *end == '-' ? (uint32_t)strtoul(end + 1, &end, 16) : first;
        memset(unicode_class + first, class, last - first + 1);
        range = end + (*end == ' ');
    }
    memset(unicode_class + 0x3040, HAN, 0xc0);
    memset(unicode_class + 0x4e00, HAN, 0x9fa6 - 0x4e00);
}

/* read_text delivers the tokens (0) and the merges (1) one after the other. Returns what is wrong, or NULL. */
static const char *build_vocabulary(const char *(*read_text)(int kind, uint32_t number, uint64_t *length))
{
    char letter[2], both[1024];
    uint64_t length;
    classify_bytes();
    classify_letters();
    for (int token = 0; token < VOCABULARY_SIZE; token++) {
        const char *text = read_text(0, (uint32_t)token, &length);
        if (!text || length > sizeof token_letters)
            return "the tokens of the model are cut short";
        token_text[token] = text;
        token_length[token] = (uint32_t)length;
        uint64_t place = hash_text(text, length) % TOKEN_TABLE_SIZE;
        while (token_table[place])
            place = (place + 1) % TOKEN_TABLE_SIZE;
        token_table[place] = token + 1;
    }
    for (int byte = 0; byte < 256; byte++)
        if ((token_of_byte[byte] = find_token(letter, encode_letter(letter_of_byte[byte], letter))) < 0)
            return "a byte has no token";
    for (int rank = 0; rank < MERGES; rank++) {   /* 'left right' */
        const char *text = read_text(1, (uint32_t)rank, &length);
        const char *gap = text ? memchr(text + 1, ' ', length - 1) : NULL;
        if (!gap || length >= sizeof both)
            return "the merges of the model are cut short";
        const uint64_t left = (uint64_t)(gap - text), right = length - left - 1;
        memcpy(both, text, left);
        memcpy(both + left, gap + 1, right);
        const int first = find_token(text, left), second = find_token(gap + 1, right), merged = find_token(both, left + right);
        if (first < 0 || second < 0 || merged < 0)
            return "a merge makes no token";
        const int64_t place = -1 - find_token_pair(first, second);
        if (place < 0)
            continue;
        pair_table[place] = (uint64_t)(uint32_t)first << 32 | (uint32_t)(second + 1);
        pair_rank[place] = rank;
        merged_token[place] = merged;
    }
    for (int i = 0; i < SPECIALS; i++) {   /* some marks have a second spelling, and one of the two is a token */
        special_tokens[i].n = strlen(special_tokens[i].text);
        *special_tokens[i].word = -1;
    }
    for (int i = 0; i < SPECIALS; i++) {
        const int token = find_token(special_tokens[i].text, special_tokens[i].n);
        if (token >= 0)
            *special_tokens[i].word = token;
    }
    for (int i = 0; i < SPECIALS; i++)
        if (*special_tokens[i].word < 0)
            return "a mark of the conversation has no token";
    vocabulary_ready = true;
    return NULL;
}

/* ---- merging: the pair with the lowest rank first, and of equal ones the first in the text */
static void enqueue_token_pair(int first)
{
    const int second = piece_successor[first];
    const int64_t place = second < 0 ? -1 : find_token_pair(piece_token[first], piece_token[second]);
    if (place < 0)
        return;
    const uint64_t entry = (uint64_t)pair_rank[place] << 32 | (uint32_t)first;
    uint32_t i = pair_heap_size++;
    for (; i && pair_heap[(i - 1) / 2] > entry; i = (i - 1) / 2)
        pair_heap[i] = pair_heap[(i - 1) / 2];
    pair_heap[i] = entry;
}

static uint64_t dequeue_token_pair(void)
{
    const uint64_t lowest = pair_heap[0], entry = pair_heap[--pair_heap_size];
    uint32_t i = 0;
    for (;;) {
        uint32_t child = 2 * i + 1;
        if (child + 1 < pair_heap_size && pair_heap[child + 1] < pair_heap[child])
            child++;
        if (child >= pair_heap_size || pair_heap[child] >= entry)
            break;
        pair_heap[i] = pair_heap[child];
        i = child;
    }
    pair_heap[i] = entry;
    return lowest;
}

static void merge_into_tokens(const uint8_t *text, int length, ds4_tokens *tokens)
{
    for (int i = 0; i < length; i++) {
        piece_token[i] = token_of_byte[text[i]];
        piece_predecessor[i] = i - 1;
        piece_successor[i] = i + 1 < length ? i + 1 : -1;
    }
    pair_heap_size = 0;
    for (int i = 0; i + 1 < length; i++)
        enqueue_token_pair(i);
    while (pair_heap_size) {
        const uint64_t entry = dequeue_token_pair();
        const int first = (int)(uint32_t)entry, second = piece_token[first] < 0 ? -1 : piece_successor[first];
        const int64_t place = second < 0 ? -1 : find_token_pair(piece_token[first], piece_token[second]);
        if (place < 0 || pair_rank[place] != (int32_t)(entry >> 32))
            continue;   /* one of the two has been merged meanwhile */
        piece_token[first] = merged_token[place];
        piece_token[second] = -1;
        piece_successor[first] = piece_successor[second];
        if (piece_successor[first] >= 0)
            piece_predecessor[piece_successor[first]] = first;
        enqueue_token_pair(first);
        if (piece_predecessor[first] >= 0)
            enqueue_token_pair(piece_predecessor[first]);
    }
    for (int i = length ? 0 : -1; i >= 0; i = piece_successor[i])
        ds4_tokens_push(tokens, piece_token[i]);
}

/* ---- cutting a text into pieces, as DeepSeek's tokenizer does; no merge crosses a cut */

/* Returns how many bytes the letter has. */
static uint32_t decode_letter(const uint8_t *text, uint64_t left, uint32_t *letter)
{
    const uint32_t first = text[0];
    const uint32_t length = (first & 0xe0) == 0xc0 ? 2 : (first & 0xf0) == 0xe0 ? 3 : (first & 0xf8) == 0xf0 ? 4 : 1;
    *letter = first;
    if (length == 1 || length > left)
        return 1;
    *letter &= 0x7f >> length;
    for (uint32_t i = 1; i < length; i++)
        *letter = *letter << 6 | (text[i] & 63);
    return length;
}

static uint8_t classify_letter(const uint8_t *text, uint64_t left, uint32_t *length)
{
    uint32_t letter;
    *length = 1;
    if (*text < 128)
        return ascii_class[*text];
    *length = decode_letter(text, left, &letter);
    if (*length == 1)
        return LETTER;
    if (letter >= 0x10000)
        return letter - 0x1f000 < 0xb00 ? PUNCT : LETTER;
    return unicode_class[letter];
}

static void append_text_as_tokens(const char *text, uint64_t length, ds4_tokens *tokens)
{
    const uint8_t *bytes = (const uint8_t *)text;
    uint32_t step;
#define CLASS_AT(position) ((position) < length ? classify_letter(bytes + (position), length - (position), &step) : 0)
#define SKIP_ALL(classes) while (CLASS_AT(end) & (classes)) end += step
    for (uint64_t start = 0, end; start < length; start = end) {
        const uint8_t class = CLASS_AT(start);
        end = start + step;
        const uint8_t next = CLASS_AT(end);
        if (class & DIGIT) {
            for (int digits = 1; digits < 3 && CLASS_AT(end) & DIGIT; digits++)
                end += step;
        } else if (class & HAN) {
            SKIP_ALL(HAN);
        } else if (bytes[start] < 128 && class & PUNCT && next & ALPHA) {
            SKIP_ALL(ALPHA);
        } else if (class & LETTER || (!(class & (LINE | PUNCT)) && next & LETTER)) {
            SKIP_ALL(LETTER);
        } else if (class & PUNCT || (bytes[start] == ' ' && next & PUNCT)) {
            SKIP_ALL(PUNCT);
            SKIP_ALL(LINE);
        } else if (class & SPACE) {
            /* white space ends behind its last line; without a line its last blank belongs to the next word */
            uint64_t behind_line = class & LINE ? end : 0, last = start;
            while (CLASS_AT(end) & SPACE) {
                last = end;
                end += step;
                if (ascii_class[bytes[last]] & LINE)
                    behind_line = end;
            }
            if (behind_line)
                end = behind_line;
            else if (last > start && end < length && !(CLASS_AT(end) & (DIGIT | HAN)))
                end = last;
        }
        for (uint64_t part = start; part < end; part += LONGEST_PIECE)
            merge_into_tokens(bytes + part, (int)(end - part < LONGEST_PIECE ? end - part : LONGEST_PIECE), tokens);
    }
#undef CLASS_AT
#undef SKIP_ALL
}

void ds4_tokens_push(ds4_tokens *tokens, int token)
{
    if (tokens->len == tokens->cap) {
        tokens->cap = tokens->cap ? 2 * tokens->cap : 64;
        tokens->v = realloc(tokens->v, sizeof(int) * (size_t)tokens->cap);
    }
    tokens->v[tokens->len++] = token;
}

void ds4_tokens_free(ds4_tokens *tokens)
{
    free(tokens->v);
    *tokens = (ds4_tokens){0};
}

void ds4_tokens_copy(ds4_tokens *to, const ds4_tokens *from)
{
    to->len = 0;
    for (int i = 0; i < from->len; i++)
        ds4_tokens_push(to, from->v[i]);
}

bool ds4_tokens_starts_with(const ds4_tokens *tokens, const ds4_tokens *beginning)
{
    return tokens->len >= beginning->len && !memcmp(tokens->v, beginning->v, sizeof(int) * (size_t)beginning->len);
}

void ds4_tokenize_text(ds4_engine *engine, const char *text, ds4_tokens *tokens)
{
    if (text)
        append_text_as_tokens(text, strlen(text), tokens);
}

/* Returns SPECIALS where no mark of the conversation stands. */
static int find_mark(const char *text)
{
    int i = 0;
    if (*text != '<' && *text != '[' && *(const uint8_t *)text != 0xef)
        return SPECIALS;
    while (i < SPECIALS && strncmp(text, special_tokens[i].text, strlen(special_tokens[i].text)))
        i++;
    return i;
}

bool ds4_text_is_mark(const char *text)
{
    return find_mark(text) < SPECIALS;
}

/* A text in which the marks of the conversation stand as words. A mark behind DS4_AS_TEXT is text. */
void ds4_tokenize_rendered_chat(ds4_engine *engine, const char *text, ds4_tokens *tokens)
{
    if (!text)
        return;
    if (plain_text_size <= strlen(text)) {
        plain_text_size = 2 * strlen(text) + 1;
        plain_text = realloc(plain_text, plain_text_size);
    }
    char *end = plain_text;
    while (*text) {
        if (*text == DS4_AS_TEXT && ds4_text_is_mark(text + 1)) {
            *end++ = text[1];
            text += 2;
            continue;
        }
        const int mark = find_mark(text);
        if (mark == SPECIALS) {
            *end++ = *text++;
            continue;
        }
        append_text_as_tokens(plain_text, (uint64_t)(end - plain_text), tokens);
        ds4_tokens_push(tokens, *special_tokens[mark].word);
        text += special_tokens[mark].n;
        end = plain_text;
    }
    append_text_as_tokens(plain_text, (uint64_t)(end - plain_text), tokens);
}

/* What a token says, in at most token_length[token] bytes. Returns how many. */
static size_t write_token_bytes(int token, char *to)
{
    const uint8_t *text = (const uint8_t *)token_text[token];
    const uint32_t length = token_length[token];
    size_t count = 0;
    if (length >= 3 && memmem(text, length, "｜", 3)) {   /* a mark is written as it is */
        memcpy(to, text, length);
        return length;
    }
    for (uint32_t i = 0, letter; i < length;) {
        i += decode_letter(text + i, length - i, &letter);
        if (letter < 512 && byte_of_letter[letter] >= 0)
            to[count++] = (char)byte_of_letter[letter];
    }
    return count;
}

/* The caller frees it. */
char *ds4_token_text(ds4_engine *engine, int token, size_t *length)
{
    const bool is_known = token >= 0 && token < VOCABULARY_SIZE;
    char *text = malloc(is_known ? token_length[token] + 1 : 1);
    const size_t count = is_known ? write_token_bytes(token, text) : 0;
    text[count] = 0;
    if (length)
        *length = count;
    return text;
}

/* What the rules for predictions and repetition ask about a token. */
static void describe_tokens(void)
{
    for (int token = 0; token < VOCABULARY_SIZE; token++) {
        const size_t length = write_token_bytes(token, token_letters);
        const uint8_t *bytes = (const uint8_t *)token_letters, *end = bytes + length;
        size_t blanks = 0;
        while (blanks < length && isspace(bytes[blanks]))
            blanks++;
        for (size_t i = 0; i < length; i++)
            token_has_letter[token] |= isalpha(bytes[i]) || bytes[i] >= 128;
        if (length) {
            token_is_blank[token] = blanks == length;
            token_ends_line[token] = end[-1] == '\n';
            token_starts_with_letter[token] = isalpha(bytes[0]) || (bytes[0] >= 0xC3 && bytes[0] <= 0xD4);
            token_starts_without_space[token] = !isspace(bytes[0]);
            token_ends_inside_word[token] = isalpha(end[-1]) || end[-1] == '_' || end[-1] == '\'' ||
                                            (length > 1 && end[-2] >= 0xC3 && end[-2] <= 0xD4) ||
                                            (length > 2 && !memcmp(end - 3, "’", 3));
        }
    }
}

/* ======== THE TOKENS OF A CONVERSATION ======== */

int ds4_think_mode_level(ds4_think_mode mode)
{
    const int level = (int)mode - DS4_THINK_LEVEL_BASE;
    return (unsigned)mode < DS4_THINK_LEVEL_BASE || level > 100 ? -1 : level;
}

static int thinking_effort_percent(ds4_think_mode mode)
{
    switch (mode) {
    case DS4_THINK_LOW: return 50;
    case DS4_THINK_MEDIUM:
    case DS4_THINK_HIGH: return 75;
    case DS4_THINK_MAX: return 100;
    default: return ds4_think_mode_level(mode);
    }
}

bool ds4_think_mode_enabled(ds4_think_mode mode)
{
    return thinking_effort_percent(mode) > 0;
}

const char *ds4_deepseek41_reasoning_effort_text(ds4_think_mode mode)
{
    if (!ds4_think_mode_enabled(mode))
        return NULL;
    snprintf(effort_sentence, sizeof effort_sentence,
        "Reasoning Effort: %d (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
        thinking_effort_percent(mode));
    return effort_sentence;
}

int ds4_token_eos(ds4_engine *engine)
{
    return EOS;
}

int ds4_token_user(ds4_engine *engine)
{
    return USER;
}

int ds4_token_assistant(ds4_engine *engine)
{
    return ASSISTANT;
}

bool ds4_token_is_stop(ds4_engine *engine, int token)
{
    return token == EOS;
}

bool ds4_token_is_thinking_control(ds4_engine *engine, int token)
{
    return token >= 0 && (token == THINK || token == THOUGHT);
}

bool ds4_token_is_stop_for_think_mode(ds4_engine *engine, int token, ds4_think_mode mode)
{
    return token == EOS || (!ds4_think_mode_enabled(mode) && ds4_token_is_thinking_control(engine, token));
}

void ds4_chat_begin(ds4_engine *engine, ds4_tokens *tokens)
{
    ds4_tokens_push(tokens, BOS);
}

void ds4_chat_append_think_prefix(ds4_engine *engine, ds4_tokens *tokens, ds4_think_mode mode)
{
    const char *sentence = ds4_deepseek41_reasoning_effort_text(mode);
    if (!sentence)
        return;
    ds4_tokens_push(tokens, SYSTEM);
    append_text_as_tokens(sentence, strlen(sentence), tokens);
}

void ds4_chat_append_assistant_prefix(ds4_engine *engine, ds4_tokens *tokens, ds4_think_mode mode)
{
    ds4_tokens_push(tokens, ASSISTANT);
    ds4_tokens_push(tokens, ds4_think_mode_enabled(mode) ? THINK : THOUGHT);
}

void ds4_encode_chat_prompt(ds4_engine *engine, const char *system, const char *prompt, ds4_think_mode mode, ds4_tokens *tokens)
{
    ds4_chat_begin(engine, tokens);
    ds4_chat_append_think_prefix(engine, tokens, mode);
    if (system && *system) {
        if (!ds4_think_mode_enabled(mode))
            ds4_tokens_push(tokens, SYSTEM);
        append_text_as_tokens(system, strlen(system), tokens);
    }
    ds4_tokens_push(tokens, USER);
    if (prompt)
        append_text_as_tokens(prompt, strlen(prompt), tokens);
    ds4_chat_append_assistant_prefix(engine, tokens, mode);
}

/* What a tool says cannot end its own frame: the mark that would is written in other letters. */
static void append_tool_text_as_tokens(const char *text, ds4_tokens *tokens)
{
    const char *start = text;
    for (; *text; text++) {
        if (!ds4_tool_text_needs_escape(text, "</tool_result>"))
            continue;
        const char *replacement = *text == '<' ? "&lt;" : "&amp;";
        append_text_as_tokens(start, (uint64_t)(text - start), tokens);
        append_text_as_tokens(replacement, strlen(replacement), tokens);
        start = text + 1;
    }
    append_text_as_tokens(start, strlen(start), tokens);
}

static bool is_role(const char *role, const char *name, const char *other_name)
{
    return !strcmp(role, name) || !strcmp(role, other_name);
}

void ds4_chat_append_message(ds4_engine *engine, ds4_tokens *tokens, const char *role, const char *text)
{
    role = role ?: "user";
    text = text ?: "";
    if (is_role(role, "system", "developer")) {
        /* the first system text may come in pieces behind the sentence on effort; a later one has a mark of its own */
        bool has_mark = false, is_later = false;
        for (int i = 0; i < tokens->len && !is_later; i++) {
            is_later = tokens->v[i] == USER || tokens->v[i] == ASSISTANT;
            has_mark |= tokens->v[i] == SYSTEM;
        }
        if (is_later || !has_mark)
            ds4_tokens_push(tokens, SYSTEM);
    } else if (!strcmp(role, "assistant")) {
        ds4_tokens_push(tokens, ASSISTANT);
        if (strncmp(text, "<think>", 7) && strncmp(text, "</think>", 8))
            ds4_tokens_push(tokens, THOUGHT);
    } else {
        ds4_tokens_push(tokens, USER);
    }
    if (is_role(role, "tool", "function")) {
        append_text_as_tokens("<tool_result>", 13, tokens);
        append_tool_text_as_tokens(text, tokens);
        append_text_as_tokens("</tool_result>", 14, tokens);
    } else {
        append_text_as_tokens(text, strlen(text), tokens);
    }
}

/* ======== FILES ======== */

static void abort_with_message(const char *format, ...)
{
    va_list values;
    va_start(values, format);
    fprintf(stderr, "ds4: ");
    vfprintf(stderr, format, values);
    fprintf(stderr, "\n");
    va_end(values);
    exit(1);
}

/* For functions that return 1 when they fail and tell their caller why. */
static int explain_failure(char *message, size_t room, const char *format, ...)
{
    va_list values;
    va_start(values, format);
    if (message && room)
        vsnprintf(message, room, format, values);
    va_end(values);
    return 1;
}

/* For functions that return what is wrong, or NULL. */
static const char *describe_problem(const char *format, ...)
{
    va_list values;
    va_start(values, format);
    vsnprintf(problem_message, sizeof problem_message, format, values);
    va_end(values);
    return problem_message;
}

/* Whoever asks a Metal buffer for its address holds it until a pool lets go, and this program has none of its own. */
static uint32_t *cpu_address(GpuLocation location)
{
    if (!location.b)
        return (uint32_t *)(work_address + location.at);
    @autoreleasepool {
        return (uint32_t *)((uint8_t *)location.b.contents + location.at);
    }
}

static GpuLocation allocate_gpu_memory(const char *name, uint64_t bytes)
{
    const GpuLocation location = {nil, work_size};
    work_size += (bytes + 255) / 256 * 256;
    if (work_size > LARGEST_WORK_SIZE)
        abort_with_message("the work memory is too small by %.1f MB", (double)(work_size - LARGEST_WORK_SIZE) / 1e6);
    return location;
}

/* ---- the header of the model (GGUF): facts, then a name and a place for every matrix. Behind its end every
   number is 0 and every text is NULL. */
static uint64_t parse_header_number(int bytes)
{
    uint64_t number = 0;
    if (header_end - header_cursor < bytes) {
        header_cursor = header_end;
        return 0;
    }
    memcpy(&number, header_cursor, (size_t)bytes);
    header_cursor += bytes;
    return number;
}

static const char *parse_header_text(uint64_t *length)
{
    *length = parse_header_number(8);
    const char *text = (const char *)header_cursor;
    if (*length > (uint64_t)(header_end - header_cursor)) {
        header_cursor = header_end;
        *length = 0;
        return NULL;
    }
    header_cursor += *length;
    return text;
}

enum { HEADER_TEXT = 8, HEADER_LIST = 9 };

static void ignore_header_value(uint32_t type)
{
    uint64_t length;
    if (type == HEADER_TEXT) {
        parse_header_text(&length);
    } else if (type == HEADER_LIST) {
        const uint32_t element = (uint32_t)parse_header_number(4);
        for (uint64_t left = parse_header_number(8); left && header_cursor < header_end; left--)
            ignore_header_value(element);
    } else {
        parse_header_number(header_value_sizes[type < 13 ? type : 0]);
    }
}

/* The tokens (0) and the merges (1), one after the other. */
static const char *parse_next_token_text(int kind, uint32_t number, uint64_t *length)
{
    const uint8_t **cursor = kind ? &header_merges : &header_tokens;
    header_cursor = *cursor;
    const char *text = parse_header_text(length);
    *cursor = header_cursor;
    return text;
}

static bool is_header_name(const char *name, uint64_t length, const char *wanted)
{
    return name && length == strlen(wanted) && !memcmp(name, wanted, length);
}

static void remember_fact(const char *name, uint64_t length)
{
    const uint8_t *value = header_cursor;
    if (is_header_name(name, length, "tokenizer.ggml.tokens"))
        header_tokens = value + 12;
    if (is_header_name(name, length, "tokenizer.ggml.merges"))
        header_merges = value + 12;
    if (is_header_name(name, length, "deepseek41.engram.compressed_vocab_size"))
        phrase_vocabulary_size = (uint32_t)parse_header_number(4);
    if (is_header_name(name, length, "deepseek41.engram.pad_id"))
        phrase_blank = (uint32_t)parse_header_number(4);
    if (is_header_name(name, length, "deepseek41.engram.token_map")) {
        header_cursor += 12;
        for (int token = 0; token < VOCABULARY_SIZE; token++)
            phrase_token_of[token] = (uint32_t)parse_header_number(4);
    }
    for (int i = 0; i < 3; i++) {
        if (!is_header_name(name, length, phrase_facts[i].name))
            continue;
        const uint64_t type = parse_header_number(4), count = parse_header_number(8);
        for (uint64_t k = 0; k < count; k++)
            phrase_facts[i].to[k] = parse_header_number(type == 4 || type == 5 ? 4 : 8);
    }
    header_cursor = value;
}

/* "blk.7.attn_norm.weight" -> &attention_norm[7] */
static GpuLocation *find_matrix_by_name(const char *name, uint64_t length)
{
    if (length > 7 && !memcmp(name + length - 7, ".weight", 7))
        length -= 7;
    else if (length > 5 && !memcmp(name + length - 5, ".bias", 5))
        length -= 5;
    for (size_t i = 0; i < sizeof matrix_table / sizeof *matrix_table; i++) {
        const char *pattern = matrix_table[i].name;
        uint64_t at = 0;
        int layer = 0;
        for (; *pattern && at < length; pattern++) {
            if (*pattern == '%' && isdigit(name[at])) {
                while (at < length && isdigit(name[at]))
                    layer = 10 * layer + name[at++] - '0';
            } else if (*pattern != name[at++]) {
                break;
            }
        }
        if (!*pattern && at == length)
            return matrix_table[i].to + layer;
    }
    return NULL;
}

/* A file of the pack begins with a page of 16 KiB: which parts of the original file it holds, one after the other. */
static const uint8_t *locate_in_pack(const uint8_t *base, uint64_t offset)
{
    const uint64_t *index = (const uint64_t *)base, part_count = index[2];
    const uint8_t *part = base + 16384;
    for (uint64_t i = 0; i < part_count; i++) {
        const uint64_t begin = index[3 + 2 * i], bytes = index[4 + 2 * i];
        if (offset >= begin && offset < begin + bytes)
            return part + offset - begin;
        part += bytes;
    }
    return NULL;
}

/* Small matrices are copied into the work memory, large ones are read where they lie. */
static void place_matrix(const char *name, uint64_t length, const uint8_t *from, uint64_t bytes)
{
    GpuLocation *matrix = find_matrix_by_name(name, length);
    if (is_header_name(name, length, "token_embd.weight"))
        token_vectors = (const __fp16 *)from;
    if (is_header_name(name, length, "blk.1.engram_kv.weight"))
        phrase_projection[0] = (const uint16_t *)from;
    if (is_header_name(name, length, "blk.14.engram_kv.weight"))
        phrase_projection[1] = (const uint16_t *)from;
    if (!matrix)
        return;
    if (matrix >= router_matrix && matrix < router_matrix + LAYERS) {   /* corrected and copied at the start */
        router_in_file[matrix - router_matrix] = (const float *)from;
        *matrix = allocate_gpu_memory("a router", EXPERTS_PER_LAYER * ROW_WIDTH * 2);
        return;
    }
    *matrix = allocate_gpu_memory("a matrix of the model", bytes);
    memcpy(cpu_address(*matrix), from, bytes);
}

static const char *parse_model_header(int which)
{
    const uint8_t *base = model_files[which].at;
    const uint64_t *index = (const uint64_t *)base;
    uint64_t length;
    if (memcmp(base, "DS4PAGES", 8) || index[2] > 1022)
        return describe_problem("%s is not a file of this pack", model_files[which].name);
    header_cursor = base + 16384;
    header_end = header_cursor + index[4];
    if (parse_header_number(4) != 0x46554747 || parse_header_number(4) != 3)
        return describe_problem("%s has no model header", model_files[which].name);
    const uint64_t matrix_count = parse_header_number(8), fact_count = parse_header_number(8);
    for (uint64_t i = 0; i < fact_count; i++) {
        const char *name = parse_header_text(&length);
        const uint32_t type = (uint32_t)parse_header_number(4);
        remember_fact(name, length);
        ignore_header_value(type);
    }
    const uint8_t *list = header_cursor;
    for (uint64_t i = 0; i < matrix_count; i++) {   /* the data begin where the list ends */
        parse_header_text(&length);
        for (uint64_t skip = parse_header_number(4) * 8 + 12; skip; skip -= 4)
            parse_header_number(4);
    }
    if (header_cursor >= header_end)
        return describe_problem("the header of %s is cut short", model_files[which].name);
    const uint64_t data = ((uint64_t)(header_cursor - base - 16384) + 16383) / 16384 * 16384;
    header_cursor = list;
    for (uint64_t i = 0; i < matrix_count; i++) {
        const char *name = parse_header_text(&length);
        uint64_t bytes = 1;
        for (uint64_t dimensions = parse_header_number(4); dimensions; dimensions--)
            bytes *= parse_header_number(8);
        bytes *= parse_header_number(4) == 0 ? 4 : 2;
        const uint8_t *from = locate_in_pack(base, data + parse_header_number(8));
        if (from)
            place_matrix(name, length, from, bytes);
    }
    return NULL;
}

/* NAME.idx says which matrix lies where in NAME.bin. */
static const char *parse_matrix_list(int which, const char *list)
{
    char path[1200], line[256], name[128];
    unsigned long long from, at;
    int inputs, outputs;
    snprintf(path, sizeof path, "%s/%s", model_folder, list);
    FILE *file = fopen(path, "r");
    if (!file)
        return describe_problem("%s is missing: make deepseek-setup fetches it", path);
    while (fgets(line, sizeof line, file)) {
        GpuLocation *matrix = sscanf(line, "%llu %llu %d %d %127s", &from, &at, &inputs, &outputs, name) == 5
            ? find_matrix_by_name(name, strlen(name)) : NULL;
        if (matrix)
            *matrix = (GpuLocation){model_files[which].b, at};
    }
    fclose(file);
    return NULL;
}

static const char *map_model_file(int which)
{
    char path[1200];
    struct stat facts;
    snprintf(path, sizeof path, "%s/%s", model_folder, model_files[which].name);
    const int file = open(path, O_RDONLY);
    if (file < 0 || fstat(file, &facts))
        return describe_problem("%s is missing: make deepseek-setup fetches it", path);
    model_files[which].bytes = (uint64_t)facts.st_size;
    model_files[which].at = mmap(NULL, model_files[which].bytes, PROT_READ, MAP_SHARED, file, 0);
    close(file);
    if (model_files[which].at == MAP_FAILED)
        return describe_problem("%s: %s", path, strerror(errno));
    if (which < DENSE)
        return NULL;
    model_files[which].b = [gpu_device newBufferWithBytesNoCopy:model_files[which].at
                                                         length:(model_files[which].bytes + 16383) / 16384 * 16384
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
    return model_files[which].b ? NULL : describe_problem("the GPU does not take %s", path);
}

/* The files of the experts are read past the cache of macOS; the one of the phrases is not read ahead. */
static const char *open_drive_files(void)
{
    char path[1200];
    for (int layer = 0; layer <= LAYERS; layer++) {
        if (layer < LAYERS)
            snprintf(path, sizeof path, "%s/FIRwide/%02d.fir", model_folder, layer);
        else
            snprintf(path, sizeof path, "%s/engram_iq4nl.bin", model_folder);
        const int file = open(path, O_RDONLY);
        if (file < 0)
            return describe_problem("%s is missing: make deepseek-setup fetches it", path);
        fcntl(file, layer < LAYERS ? F_NOCACHE : F_RDAHEAD, layer < LAYERS);
        *(layer < LAYERS ? &expert_files[layer] : &phrase_file) = file;
    }
    return NULL;
}

static const char *open_model_files(const char *model)
{
    const char *slash = strrchr(model, '/'), *problem;
    snprintf(model_folder, sizeof model_folder, "%.*s", slash ? (int)(slash - model) : 1, slash ? model : ".");
    gpu_device = MTLCreateSystemDefaultDevice();
    gpu_task_queue = [gpu_device newCommandQueue];
    if (!gpu_task_queue)
        return "this Mac has no GPU for Metal";
    work_address = mmap(NULL, LARGEST_WORK_SIZE, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
    if (work_address == MAP_FAILED)
        return "no memory for the work of the GPU";
    for (int i = 0; i < FILES; i++)
        if ((problem = map_model_file(i)))
            return problem;
    if ((problem = parse_model_header(CORE)) || (problem = parse_model_header(SPARK)) ||
        (problem = parse_matrix_list(DENSE, "dense/dense6_q4s8e.idx")) ||
        (problem = parse_matrix_list(DRAFT, "dense/draft9_q4s8e.idx")))
        return problem;
    header_end = model_files[CORE].at + model_files[CORE].bytes;
    if ((problem = build_vocabulary(parse_next_token_text)))
        return problem;
    return open_drive_files();
}

/* ======== THE PROCESSOR'S MATRIX UNITS ======== Every four quick cores share a unit that adds 32 x 32 products of halves to 32 x 32 sums with one
   instruction: what 32 outputs of a matrix and 32 rows make of one input. Apple does not document the instructions; their numbers are those of
   github.com/corsix/amx. Work is sent to the two units like work for the GPU: each of them takes the next 32 outputs until none are left. Nobody locks
   anything. */
#define TELL_UNIT(what, number) \
    __asm__ volatile(".word (0x201000 + (%0 << 5) + 0%1 - ((0%1 >> 4) * 6))" : : "i"(what), "r"((uint64_t)(number)) : "memory")
#define SWITCH_UNIT(off) __asm__ volatile("nop\nnop\nnop\n.word (0x201000 + (17 << 5) + %0)" : : "i"(off) : "memory")

/* 16 x 16 bytes: rows become columns. */
static inline void turn_square(uint8x16_t *square)
{
    uint8x16_t other[16];
    for (int step = 0; step < 4; step++) {
        uint8x16_t *from = step % 2 ? other : square, *to = step % 2 ? square : other;
        for (int i = 0; i < 8; i++) {
            to[2 * i] = vzip1q_u8(from[i], from[i + 8]);
            to[2 * i + 1] = vzip2q_u8(from[i], from[i + 8]);
        }
    }
}

/* 32 rows of a matrix in four bits become columns of halves: [input][32 outputs]. */
static void unpack_outputs(const uint8_t *rows, int inputs, __fp16 *columns)
{
    enum { AHEAD = 512 };      /* so far in front the memory is told what comes next */
    const size_t row_bytes = (size_t)inputs / 32 * 17;
    const uint8x16_t table = vld1q_u8(upper_bytes_of_halves), zero = vdupq_n_u8(0), low = vdupq_n_u8(15);
    for (int block = 0; block < inputs / 32; block++, columns += 1024)
        for (int half = 0; half < 2; half++) {      /* sixteen outputs */
            uint8x16_t codes[2][16];                /* of the even and the odd inputs */
            __fp16 scales[16];
            for (int output = 0; output < 16; output++) {
                const uint8_t *row = rows + (size_t)(16 * half + output) * row_bytes;
                const uint8x16_t pairs = vld1q_u8(row + 16 * block);
                if (block % 4 == 0)
                    __builtin_prefetch(row + 16 * block + AHEAD);
                codes[0][output] = vqtbl1q_u8(table, vandq_u8(pairs, low));
                codes[1][output] = vqtbl1q_u8(table, vshrq_n_u8(pairs, 4));
                scales[output] = unit_scales[row[inputs / 2 + block]];
            }
            turn_square(codes[0]);
            turn_square(codes[1]);
            const float16x8_t scale_a = vld1q_f16(scales), scale_b = vld1q_f16(scales + 8);
            for (int input = 0; input < 32; input++) {
                const uint8x16_t upper = codes[input % 2][input / 2];
                __fp16 *to = columns + 32 * input + 16 * half;
                vst1q_f16(to, vmulq_f16(vreinterpretq_f16_u8(vzip1q_u8(zero, upper)), scale_a));
                vst1q_f16(to + 8, vmulq_f16(vreinterpretq_f16_u8(vzip2q_u8(zero, upper)), scale_b));
            }
        }
}

/* The sums of 32 outputs over all inputs, for 64 rows: as columns of halves again. The first rows that want these weights call them ahead. */
static void add_products(const __fp16 *weights, const __fp16 *x, int inputs, __fp16 *y, bool is_first)
{
    enum { LOAD_X, LOAD_Y, STORE = 5, ADD_PRODUCTS = 15, AHEAD = 2048 };
    const uint64_t two = 1ull << 62;              /* registers of 64 bytes at once */
    uint64_t from_zero = 1ull << 27;
    for (int input = 0; input < inputs; input += 4, weights += 128, x += 256, from_zero = 0) {
        if (is_first) {
            __builtin_prefetch(weights + AHEAD, 0, 2);
            __builtin_prefetch(weights + AHEAD + 64, 0, 2);
        }
        TELL_UNIT(LOAD_Y, (uint64_t)weights | two);
        TELL_UNIT(LOAD_Y, (uint64_t)(weights + 64) | 2ull << 56 | two);
#pragma unroll
        for (uint64_t i = 0; i < 4; i++) {
            TELL_UNIT(LOAD_X, (uint64_t)(x + 64 * i) | (2 * i) << 56 | two);
            TELL_UNIT(ADD_PRODUCTS, (i ? 0 : from_zero) | 64 * i | (128 * i) << 10);
            TELL_UNIT(ADD_PRODUCTS, (i ? 0 : from_zero) | 64 * i | (128 * i + 64) << 10 | 1ull << 20);
        }
    }
    for (uint64_t row = 0; row < 64; row += 2)
        TELL_UNIT(STORE, (uint64_t)(y + 32 * row) | row << 56 | two);
}

/* The unpacked numbers of 32 outputs. Two may come for the same ones at once: then both write the same. */
static const __fp16 *bring_unpacked(int layer, int matrix, int output)
{
    const int inputs = unit_shapes[matrix].inputs;
    __fp16 *weights = unpacked_weights[layer % 2][matrix] + (size_t)output * (size_t)inputs;
    atomic_uchar *whose = &unpacked_layer[layer % 2][matrix][output / 32];
    if (atomic_load(whose) != layer + 1) {
        unpack_outputs((const uint8_t *)cpu_address(unit_matrices[matrix][layer]) + (size_t)output * ((size_t)inputs / 32 * 17), inputs, weights);
        atomic_store(whose, (unsigned char)(layer + 1));
    }
    return weights;
}

/* A slow core does this for a whole layer while the one before it is read. Whatever it has not done in time the units do themselves. */
static void unpack_layer_ahead(void *which)
{
    const int layer = (int)(intptr_t)which;
    for (int matrix = UNIT_MATRICES - 1; matrix >= 0; matrix--)     /* the queries are wanted first */
        for (int output = 0; output < unit_shapes[matrix].outputs && atomic_load(&unpacking_layer) == layer; output += 32)
            bring_unpacked(layer, matrix, output);
}

static void do_nothing(void *unused)
{
}

/* Nobody may still write for an old layer where a new one is unpacked. The system lends the slow core the urgency of whoever waits for it. */
static void stop_unpacking(void)
{
    atomic_store(&unpacking_layer, -1);
    dispatch_sync_f(unpacking_queue, NULL, do_nothing);
}

/* Both units take the next 32 outputs of the most urgent task, until none has any left. */
static void call_units(void);
static void work_on_unit(void *unused)
{
    SWITCH_UNIT(0);
    for (int i = 0; i < UNIT_TASKS; i++) {
        const int matrix = i < UNIT_QUERIES ? i : UNIT_QUERIES, number = i < UNIT_QUERIES ? i : UNIT_QUERIES + (atomic_load(&looking_page) + i - UNIT_QUERIES) % PAGES_UNDER_WAY;
        const int inputs = unit_shapes[matrix].inputs, outputs = unit_shapes[matrix].outputs, groups = unit_shapes[matrix].groups;
        typeof(unit_tasks[0]) *task = &unit_tasks[number];
        const int output = atomic_load(&task->next) < outputs ? atomic_fetch_add(&task->next, 32) : outputs;
        if (output >= outputs)
            continue;
        const __fp16 *weights = bring_unpacked(task->layer, matrix, output);
        const __fp16 *x = task->x + output / (outputs / groups) * inputs * 64;
        for (int panel = 0; panel < (task->rows + 63) / 64; panel++)
            add_products(weights, x + (size_t)panel * (size_t)(inputs * groups) * 64, inputs, task->y + ((size_t)panel * (size_t)outputs + (size_t)output) * 64, !panel);
        if (atomic_fetch_sub(&task->left, 32) == 32 && matrix == UNIT_OUTPUT_A) {     /* the second output matrix goes on with what the first one has made */
            atomic_store(&unit_tasks[UNIT_OUTPUT_B].next, 0);
            call_units();
        }
        i = -1;   /* again from the most urgent one */
    }
    SWITCH_UNIT(1);
}

static void call_units(void)
{
    for (int i = 0; i < unit_count; i++)
        dispatch_async_f(unit_queues[i], NULL, work_on_unit);
}

/* From here on the task counts as under way. Nobody takes anything of it until it is released. */
static void prepare_unit_task(int number, int layer, GpuLocation x, GpuLocation y, int rows)
{
    typeof(unit_tasks[0]) *task = &unit_tasks[number];
    task->layer = layer;
    task->x = (const __fp16 *)cpu_address(x);
    task->y = (__fp16 *)cpu_address(y);
    task->rows = rows;
    atomic_store(&task->left, unit_shapes[number < UNIT_QUERIES ? number : UNIT_QUERIES].outputs);
}

static void release_unit_task(int number)
{
    atomic_store(&unit_tasks[number].next, 0);
    call_units();
}

/* The instructions are there on M1, M2 and M3, outside a virtual machine; two units need two groups of quick cores. */
static void open_units(void)
{
    char chip[64] = "";
    int cores = 0, together = 0;
    size_t size = sizeof chip, int_size = sizeof cores;
    sysctlbyname("machdep.cpu.brand_string", chip, &size, NULL, 0);
    sysctlbyname("hw.perflevel0.physicalcpu", &cores, &int_size, NULL, 0);
    sysctlbyname("hw.perflevel0.cpusperl2", &together, &int_size, NULL, 0);
    unit_count = !strncmp(chip, "Apple M", 7) && chip[7] >= '1' && chip[7] <= '3' && !strstr(chip, "irtual") && cores >= 2 * together ? 2 : 0;
    for (int code = 0; code < 256; code++) {
        const uint16_t bits = (uint16_t)((code & 128) << 8 | (code & 127) << 7);
        memcpy(&unit_scales[code], &bits, 2);
        unit_scales[code] *= 4;
    }
    for (int i = 0; i < UNIT_TASKS; i++)
        atomic_store(&unit_tasks[i].next, HEADS * HEAD_WIDTH);   /* nothing to take yet */
    for (int i = 0; i < 2; i++)
        unit_queues[i] = dispatch_queue_create_with_target("matrix unit", DISPATCH_QUEUE_SERIAL, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0));
    unpacking_queue = dispatch_queue_create_with_target("unpacking", DISPATCH_QUEUE_SERIAL, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
}

/* ======== OPERATIONS OF THE GPU ======== */

/* An operation is a kernel, what is attached to it, and the threads that execute it. It waits until all
   operations before it have finished. Those between begin_overlap() and end_overlap() touch different memory:
   they wait only for what came before begin_overlap(), which may be called again to begin the next group. */
static void begin_overlap(void)
{
    must_wait = may_overlap = true;
}

static void end_overlap(void)
{
    must_wait = true;
    may_overlap = false;
}

static void begin_operation(int kernel)
{
    [gpu_operations setComputePipelineState:pipelines[kernel]];
}

static GpuLocation inside(GpuLocation location, uint64_t offset)
{
    location.at += offset;
    return location;
}

/* These locations at successive indexes. */
#define ATTACH(first_index, ...) \
    attach_buffers(first_index, sizeof((GpuLocation[]){__VA_ARGS__}) / sizeof(GpuLocation), (GpuLocation[]){__VA_ARGS__})
static void attach_buffers(int first_index, int count, const GpuLocation *locations)
{
    for (int i = 0; i < count; i++) {
        [gpu_operations setBuffer:locations[i].b ?: work_buffer
                           offset:locations[i].at
                          atIndex:(NSUInteger)(first_index + i)];
    }
}

#define ATTACH_NUMBERS(index, ...) attach_numbers(index, (uint32_t[]){__VA_ARGS__}, sizeof((uint32_t[]){__VA_ARGS__}))
static void attach_numbers(int index, const void *numbers, size_t size)
{
    [gpu_operations setBytes:numbers length:size atIndex:(NSUInteger)index];
}

static uint32_t float_as_bits(float number)
{
    uint32_t bits;
    memcpy(&bits, &number, 4);
    return bits;
}

static void attach_scratch(uint32_t size)
{
    [gpu_operations setThreadgroupMemoryLength:size atIndex:0];
}

static void insert_barrier(void)
{
    if (must_wait && !list_is_empty)
        [gpu_operations memoryBarrierWithScope:MTLBarrierScopeBuffers];
    must_wait = !may_overlap;
    list_is_empty = false;
}

static void execute_groups(uint64_t x, uint64_t y, uint64_t z, uint64_t group_x, uint64_t group_y)
{
    insert_barrier();
    [gpu_operations dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(group_x, group_y, 1)];
}

static void execute_threads(uint64_t x, uint64_t y, uint64_t group_x)
{
    insert_barrier();
    [gpu_operations dispatchThreads:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(group_x, 1, 1)];
}

/* The number of groups stands in a list that the processor writes while the GPU is already at work. */
static void execute_groups_from_list(GpuLocation list, uint64_t group_x, uint64_t group_y)
{
    insert_barrier();
    [gpu_operations dispatchThreadgroupsWithIndirectBuffer:list.b ?: work_buffer
                                      indirectBufferOffset:list.at
                                     threadsPerThreadgroup:MTLSizeMake(group_x, group_y, 1)];
}

/* ---- operations that many parts of the model need */

/* The kernels for two to six rows stand one behind the other in KERNEL_LIST. Every team of 32 threads computes eight outputs for up to four rows,
   four for more. */
#define FOR_ROWS(kernel_for_2, rows) (kernel_for_2 + (int)(rows) - 2)
static uint32_t outputs_at_once(uint32_t rows)
{
    return rows < 5 ? 8 : 4;
}

/* y = matrix * x for some rows. 'sharing': two teams compute the same outputs from half of the inputs each. */
static void multiply_rows(int kernel_for_2, uint32_t inputs, uint32_t outputs, GpuLocation matrix, GpuLocation x, GpuLocation y, uint32_t rows,
    uint32_t teams, uint32_t sharing)
{
    /* five and six rows go through these matrices quicker in tiles of eight by eight */
    const bool is_for_queries = outputs == HEADS * HEAD_WIDTH, is_for_experts = inputs == EXPERT_WIDTH;
    if ((kernel_for_2 == OWN_MATRIX_2 && ((rows >= 5 && is_for_queries) || (rows == 6 && is_for_experts))) || (kernel_for_2 == OUTPUT_MATRIX_2 && rows == 6)) {
        begin_operation(TILED_MATRIX_5 + (int)rows - 5);
        ATTACH_NUMBERS(0, inputs, outputs, kernel_for_2 == OWN_MATRIX_2);
        ATTACH(1, matrix, x, y);
        attach_scratch(4096);
        execute_groups(outputs / 32, 1, 1, 32, 4);
        return;
    }
    begin_operation(FOR_ROWS(kernel_for_2, rows));
    ATTACH_NUMBERS(0, inputs, outputs);
    ATTACH(1, matrix, x, y);
    attach_scratch(1024);
    execute_groups(outputs / (teams / sharing * outputs_at_once(rows)), 1, 1, 32, teams);
}

/* The same for matrices that are not in four bits. */
static void multiply_plain_rows(int kernel_for_2, uint32_t inputs, uint32_t outputs, GpuLocation matrix, GpuLocation x, GpuLocation y, uint32_t rows, uint32_t teams)
{
    begin_operation(FOR_ROWS(kernel_for_2, rows));
    ATTACH_NUMBERS(0, inputs, outputs, 0, 0);
    ATTACH(1, matrix, x, y);
    attach_scratch(1024);
    execute_groups(outputs / (rows == 2 ? 4 : 2), 1, 1, 32, teams);
}

/* What is foretold stands behind the six rows of the router itself, for even and for odd layers apart: the GPU may be one ahead. */
static uint32_t first_foretold_row(int layer, int map)
{
    return (uint32_t)(ROWS_PER_EVALUATION * (layer % 2 * PREDICTION_MAPS + PREDICTION_MAPS - map));
}

/* The router of this layer and, with the same rows, what the routers two and four layers later will say. */
static void multiply_routers(int layer, uint32_t rows)
{
    const uint32_t has_near = (available_prediction_maps & 2) && layer + prediction_distance[1] < LAYERS;
    const uint32_t has_far = (available_prediction_maps & 1) && layer + prediction_distance[0] < LAYERS;
    begin_operation(FOR_ROWS(ROUTER_MATRIX_2, rows));
    ATTACH_NUMBERS(0, ROW_WIDTH, EXPERTS_PER_LAYER, has_near ? 1 : 2, first_foretold_row(layer, 1));
    ATTACH(1, compressed_router[layer], normalized_row, router_scores);
    attach_scratch(1024);
    execute_groups(EXPERTS_PER_LAYER / (rows == 2 ? 4 : 2), 1 + has_near + has_far, 1, 32, 4);
}

/* y = x / rms(x) * weight. NORMALIZE_WITH_HALVES writes y in half precision as well. */
static void normalize_rows(int kernel, GpuLocation x, uint32_t width, GpuLocation weight, GpuLocation y, GpuLocation halves, uint32_t rows)
{
    begin_operation(kernel);
    ATTACH_NUMBERS(0, width);
    ATTACH(1, x, weight, y, halves);
    attach_scratch(128);
    execute_groups(rows, 1, 1, width < ROW_WIDTH ? width / 4 : 1024, 1);
}

static const float *rotation_speeds(int layer)
{
    return layer < 2 || layer >= LAYERS ? early_layer_speeds : later_layer_speeds;
}

/* Turns pairs of numbers by an angle that grows with the position: the first row has this position, and every next one 'step' more. */
static void turn_by_position(GpuLocation x, uint32_t width, uint32_t heads, int position, uint32_t step, uint32_t rows, bool is_back, const float *speeds)
{
    uint32_t numbers[37] = {width, heads, (uint32_t)position, step, is_back};
    memcpy(numbers + 5, speeds, 128);
    begin_operation(TURN_BY_POSITION);
    attach_numbers(0, numbers, sizeof numbers);
    ATTACH(1, x);
    execute_groups(heads, rows, 1, 32, 1);
}

/* The model was trained with fewer bits here than a float has: 1 for keys and values, 2 for search queries. */
static void reduce_precision(GpuLocation x, uint32_t width, uint32_t rows, uint32_t format)
{
    begin_operation(REDUCE_PRECISION);
    ATTACH_NUMBERS(0, width, rows, format);
    ATTACH(1, x);
    execute_groups(width / 32, rows, 1, 32, 1);
}

/* Rows enter a long memory from this place on: rounded as the model was trained, four bits a number. */
static void store_memories(int memory, uint64_t place, GpuLocation values, GpuLocation keys, uint32_t rows)
{
    begin_operation(STORE_VALUES);
    ATTACH(0, values, inside(long_memory_values[memory], MEMORY_VALUE_BYTES * place));
    execute_groups(KEY_VALUE_WIDTH / 16, rows, 1, 32, 1);
    begin_operation(STORE_SEARCH_KEYS);
    ATTACH(0, keys, inside(long_memory_keys[memory], MEMORY_KEY_BYTES * place));
    execute_groups(SEARCH_WIDTH / 32, rows, 1, 32, 1);
}

static void replicate_gpu_memory(GpuLocation from, GpuLocation to, uint32_t numbers)
{
    begin_operation(REPLICATE);
    ATTACH(0, from, to);
    execute_threads(numbers, 1, 256);
}

static void convert_to_halves(GpuLocation x, GpuLocation y, uint64_t numbers)
{
    begin_operation(CONVERT_TO_HALVES);
    ATTACH(0, x, y);
    execute_threads(numbers / 4, 1, 256);
}

/* ---- corrections: every dense matrix has directions beside it that tuning has added. First, beside the matrix, how
   far a row lies along them; then, behind it, what the result gets for that. */
static bool is_corrected(int layer)
{
    return layer >= 6 && layer < LAYERS;
}

static GpuLocation correction_amounts(int which)
{
    return inside(correction_amount_rows, (uint64_t)which * PAGE_ROWS * 64);
}

static GpuLocation correction_directions(int layer, int which)
{
    const uint32_t *shape = correction_shapes[which];
    return is_corrected(layer) ? inside(correction_vectors[layer], (shape[3] + shape[0] * shape[2]) * 4ull) : layer_output;
}

/* For this matrix, or for this one and the next when both look at the same rows and have one direction each. */
static void compute_correction_amounts(int layer, int which, int matrices, GpuLocation x, uint32_t rows)
{
    const uint32_t *shape = correction_shapes[which], count = matrices == 2 ? 2 : shape[2];
    if (!is_corrected(layer))
        return;
    begin_operation(MEASURE_DIRECTIONS);
    ATTACH_NUMBERS(0, shape[0], count, matrices == 2 ? correction_shapes[which + 1][3] - shape[3] : shape[0], matrices == 2 ? PAGE_ROWS * 16 : 1);
    ATTACH(1, x, inside(correction_vectors[layer], shape[3] * 4), correction_amounts(which));
    attach_scratch(128);
    execute_groups(count, rows, 1, 256, 1);
}

static void apply_corrections(int layer, int which, GpuLocation y, uint32_t rows)
{
    const uint32_t *shape = correction_shapes[which];
    if (!is_corrected(layer))
        return;
    begin_operation(ADD_CORRECTIONS);
    ATTACH_NUMBERS(0, shape[0], shape[1], shape[2]);
    ATTACH(1, correction_amounts(which), correction_directions(layer, which), y);
    execute_threads(shape[1], rows, 256);
}

/* ---- steering: what an answer says along the direction of its layer is taken out */
static void subtract_direction(GpuLocation directions, int layer, uint32_t rows, float strength)
{
    if (strength == 0)
        return;
    begin_operation(ADD_DIRECTION);
    ATTACH_NUMBERS(0, float_as_bits(-strength));
    ATTACH(1, inside(directions, (uint64_t)layer * ROW_WIDTH * 4), layer_output);
    attach_scratch(128);
    execute_groups(rows, 1, 1, 1024, 1);
}

static bool has_curved_steering(int layer)
{
    return curved_strength != 0 && layer >= 14 && layer < 38;
}

static bool has_steering(int layer)
{
    return has_curved_steering(layer) || (steering_strength != 0 && layer >= 14);
}

static void steer_answers(int layer, uint32_t rows, bool is_page)
{
    if (!has_steering(layer))
        return;
    if (!has_curved_steering(layer)) {
        subtract_direction(steering_directions, layer, rows, steering_strength);
        return;
    }
    begin_operation(SUBTRACT_CURVED_DIRECTION);
    ATTACH_NUMBERS(0, (uint32_t)layer - 14, is_page, float_as_bits(curved_strength), float_as_bits(steering_strength));
    ATTACH(1, layer_output, attention_middle, (GpuLocation){curved_factors, 0}, steering_directions);
    execute_groups(rows, 1, 1, 256, 1);
}

/* ---- tasks: the GPU executes the first operations while the next ones are still being written. Nobody else holds
   a task, so it needs a pool to be released from. */
static double current_milliseconds(void)
{
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6;
}

/* What the operations of a list have written is visible to the processor when the list ends. */
static void begin_operation_list(void)
{
    @autoreleasepool {
        [gpu_operations endEncoding];
        gpu_operations = [gpu_task computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    }
    list_is_empty = true;
}

static void begin_gpu_task(void)
{
    @autoreleasepool {
        gpu_task = [gpu_task_queue commandBufferWithUnretainedReferences];
        gpu_operations = [gpu_task computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    }
    list_is_empty = true;
}

static void send_gpu_task(void)
{
    @autoreleasepool {
        [gpu_operations endEncoding];
        [gpu_task commit];
    }
    sent_gpu_tasks[sent_gpu_task_count++ % 64] = gpu_task;
    begin_gpu_task();
}

/* Whoever keeps a task keeps the memory it was sent with. Everybody who has waited for the last task comes here: any number of tasks may have been sent
   since the last time, for a server sends one whenever a client knocks. */
static void forget_finished_gpu_tasks(void)
{
    for (int i = 0; i < PAGES_UNDER_WAY; i++) {
        [page_begun_task[i] waitUntilCompleted];
        [page_router_task[i] waitUntilCompleted];
        [page_expert_task[i] waitUntilCompleted];
        page_begun_task[i] = page_router_task[i] = page_expert_task[i] = nil;
    }
    gpu_milliseconds = 0;
    for (int i = 0; i < 64; i++) {
        gpu_milliseconds += 1e3 * (sent_gpu_tasks[i].GPUEndTime - sent_gpu_tasks[i].GPUStartTime);
        sent_gpu_tasks[i] = nil;
    }
}

/* ---- the flag: the GPU waits until it has reached a number. A layer's number is its ticket: 2 * ticket + 1 says that
   the lists of its experts are written, 2 * ticket + 2 that the last one has arrived. */
static void tell_gpu(uint32_t number)
{
    gpu_flag_value = number;
    __atomic_store_n(cpu_address(gpu_flag), number, __ATOMIC_RELEASE);
    __asm__ volatile("sev");
}

/* The last thing a program does that ends. Every layer that has been sent waits there for this processor, and a dead
   one never answers: the GPU would hold the dead program and its memory for minutes. */
static void unblock_gpu(void)
{
    __atomic_store_n(cpu_address(gpu_flag), gpu_flag_value + (1u << 30), __ATOMIC_RELEASE);
}

/* What has to be done however the program ends, by exit or by a signal. A deed may only do what a signal handler may. */
static void do_last_deeds(void)
{
    for (int i = 0; i < last_deed_count; i++)
        last_deeds[i]();
}

static void do_last_deeds_and_end(int signal_number)
{
    do_last_deeds();
    signal(signal_number, SIG_DFL);
    raise(signal_number);
}

void ds4_at_the_end(void (*deed)(void))
{
    struct sigaction present;
    last_deeds[last_deed_count++] = deed;
    if (last_deed_count > 1)
        return;
    atexit(do_last_deeds);
    for (int i = 0; i < 4; i++)
        if (!sigaction(ending_signals[i], NULL, &present) && present.sa_handler == SIG_DFL)
            signal(ending_signals[i], do_last_deeds_and_end);
}

static void append_wait_for_flag(uint32_t number)
{
    begin_operation(WAIT_FOR_FLAG);
    ATTACH_NUMBERS(0, number, 1u << 30);
    ATTACH(1, gpu_flag, gpu_flag_echo);
    execute_threads(32, 1, 32);
}

/* ---- the shared expert, and the inputs of the others cut into bits */
static void cut_rows_into_bit_planes(uint32_t rows, uint32_t planes, bool is_odd)
{
    begin_operation(CUT_INTO_BIT_PLANES);
    ATTACH_NUMBERS(0, rows, ROW_WIDTH, planes, is_odd);
    ATTACH(1, normalized_row, bit_planes_a, bit_planes_b);
    execute_threads(ROW_WIDTH * (uint64_t)rows, 1, 256);
}

static void apply_shared_gate(int layer, uint32_t rows, GpuLocation gate, GpuLocation up, GpuLocation product, GpuLocation halves, bool with_corrections)
{
    begin_operation(APPLY_GATE);
    ATTACH_NUMBERS(0, with_corrections);
    ATTACH(1, gate, up, product, halves, correction_amounts(L_GATE), correction_amounts(L_UP), correction_directions(layer, L_GATE),
        correction_directions(layer, L_UP));
    execute_threads(EXPERT_WIDTH, rows, 256);
}

/* ---- the experts: the GPU names six of 384 for every row, and the processor writes lists of them: those that lie in
   memory, and those that the drive brings meanwhile. With a ticket the answer goes to the processor as a letter. */
static void append_router(int layer, uint32_t rows, uint32_t ticket, bool is_picture, GpuLocation scores, GpuLocation probabilities, GpuLocation experts,
    GpuLocation weights, GpuLocation is_later_token)
{
    begin_operation(CHOOSE_EXPERTS);
    ATTACH_NUMBERS(0, is_picture ? 0 : first_token_experts[layer], ticket, rows);
    ATTACH(1, scores, is_picture ? router_bias_picture[layer] : router_bias[layer], probabilities, experts, weights, is_later_token, router_mailbox);
    execute_groups(rows, 1, 1, EXPERTS_PER_LAYER, 1);
}

static void append_expert_operations(int layer, uint32_t rows, uint32_t ticket)
{
    const uint64_t addresses = (uint64_t)layer * EXPERTS_PER_LAYER * 8;
    append_wait_for_flag(2 * ticket + 1);
    for (uint64_t turn = 0; turn < 2; turn++) {
        const GpuLocation list = inside(expert_work_lists, (ticket % TICKET_TOTAL * 2ull + turn) * WORK_LIST_LENGTH * 4);
        begin_overlap();
        begin_operation(rows == 2 ? EXPERT_GATES_2 : EXPERT_GATES_4);
        ATTACH(0, inside(gate_addresses, addresses), inside(up_addresses, addresses), chosen_experts, chosen_weights, bit_planes_a, bit_planes_b, list,
            expert_middle);
        attach_scratch(rows == 2 ? 2560 : 5120);
        execute_groups_from_list(inside(list, 48), 32, 5);
        if (!turn)   /* the last matrix of the shared expert, beside the first two of the others */
            multiply_rows(OWN_MATRIX_2, EXPERT_WIDTH, ROW_WIDTH, shared_expert_down[layer], half_precision_row, combined_row, rows, 4, 1);
        begin_overlap();
        if (!turn)
            apply_corrections(layer, L_DOWN, combined_row, rows);
        begin_operation(MULTIPLY_EXPERTS_DOWN);
        ATTACH(0, expert_middle, list, inside(down_addresses, addresses), expert_outputs_b);
        attach_scratch(32768);
        execute_groups_from_list(inside(list, 16), 512, 1);
        if (!turn)
            append_wait_for_flag(2 * ticket + 2);
    }
    end_overlap();
    begin_operation(ADD_SIX_EXPERTS);
    ATTACH(0, chosen_experts, inside(down_addresses, addresses), expert_outputs_b, combined_row, layer_output);
    execute_groups(ROW_WIDTH / 128, rows, 1, 32, 6);
    subtract_direction(user_directions, layer, rows, user_expert_strength);
}

/* ======== SHELVES AND DELIVERIES ======== */

/* A demand fades within some thirty rows. */
static float compute_recent_demand(int expert)
{
    uint32_t age = generated_row_count - recent_demand_time[expert];
    return age < 256 ? recent_demand[expert] * demand_decay[age] : 0;
}

/* An expert is as useful as the share of a row it usually carries, and a tenth of what the last
   rows asked of it. */
static float compute_usefulness(int expert)
{
    return fminf(1, usual_demand[expert] + .1f * compute_recent_demand(expert));
}

static bool has_shelf_slot(int expert)
{
    return slot_of_expert[expert] >= 0;
}

static uint8_t *address_of_slot(int slot)
{
    return shelf_address[slot / EXPERTS_PER_SHELF] + (size_t)(slot % EXPERTS_PER_SHELF) * EXPERT_BYTES;
}

/* Tells the GPU where an expert lies; slot -1: nowhere. */
static void publish_expert_address(int expert, int slot)
{
    uint64_t address = 0;
    if (slot >= 0)
        address = shelf_gpu_address[slot / EXPERTS_PER_SHELF] + (uint64_t)(slot % EXPERTS_PER_SHELF) * EXPERT_BYTES;
    ((uint64_t *)cpu_address(gate_addresses))[expert] = address;
    ((uint64_t *)cpu_address(up_addresses))[expert] = address ? address + GATE_BYTES : 0;
    ((uint64_t *)cpu_address(down_addresses))[expert] = address ? address + 2 * GATE_BYTES : 0;
}

static void occupy_slot(int slot, int expert)
{
    int rank = rank_of_expert[expert];
    expert_in_slot[slot] = expert;
    slot_of_expert[expert] = slot;
    shelved_ranks[rank / 64] |= 1ull << rank % 64;
}

static void vacate_slot(int slot)
{
    int expert = expert_in_slot[slot];
    if (expert < 0)
        return;
    int rank = rank_of_expert[expert];
    expert_in_slot[slot] = -1;
    slot_of_expert[expert] = -1;
    shelved_ranks[rank / 64] &= ~(1ull << rank % 64);
    publish_expert_address(expert, -1);
    if (shared_shelves)
        shared_shelves->expert_in_slot[slot] = -1;
    vacant_slots[vacant_slot_count++] = slot;
}

/* From the expert with the lowest usual demand upwards. Nobody is less useful than his usual demand,
   so the search ends as soon as that alone exceeds the best candidate. */
static int find_least_useful_slot(void)
{
    int least_useful = -1;
    float lowest = INFINITY;
    for (int group = EXPERT_TOTAL / 64 - 1; group >= 0; group--) {
        for (uint64_t ranks = shelved_ranks[group]; ranks;) {
            int highest = 63 - __builtin_clzll(ranks);
            int expert = experts_by_rank[64 * group + highest], slot = slot_of_expert[expert];
            ranks ^= 1ull << highest;
            if (usual_demand[expert] >= lowest)
                return least_useful;
            if (slot & ON_ITS_WAY || slot_last_needed[slot] >= oldest_busy_clock)
                continue;
            float usefulness = compute_usefulness(expert);
            if (usefulness < lowest) {
                lowest = usefulness;
                least_useful = slot;
            }
        }
    }
    return least_useful;
}

static int obtain_slot(void)
{
    if (!vacant_slot_count) {
        int slot = find_least_useful_slot();
        if (slot < 0)
            abort_with_message("no expert can give up its slot");
        vacate_slot(slot);
    }
    return vacant_slots[--vacant_slot_count];
}

static int find_most_useful_absent_expert(void)
{
    for (int group = 0; group < EXPERT_TOTAL / 64; group++)
        if (~shelved_ranks[group])
            return experts_by_rank[64 * group + __builtin_ctzll(~shelved_ranks[group])];
    return -1;
}

static double compute_swapped_out_memory(void)
{
    long pages = 0;
    for (int shelf = 0; shelf < slot_count / EXPERTS_PER_SHELF; shelf++) {
        if (mincore(shelf_address[shelf], (size_t)EXPERTS_PER_SHELF * EXPERT_BYTES, page_states))
            continue;
        for (size_t page = 0; page < sizeof page_states; page++)
            pages += !(page_states[page] & MINCORE_INCORE);
    }
    return (double)pages * 16384 / GIBIBYTE;
}

/* ---- deliveries */
static bool collect_deliveries(void);
static void begin_waiting_deliveries(bool is_idle);

static Delivery *active_delivery(int position)
{
    return &deliveries[delivery_order[position]];
}

static void retire_delivery(int position)
{
    int number = delivery_order[position];
    delivery_count[deliveries[number].urgency]--;
    delivery_order[position] = delivery_order[--active_delivery_count];
    delivery_order[active_delivery_count] = number;
}

static void cancel_delivery(int position)
{
    int slot = active_delivery(position)->slot;
    retire_delivery(position);
    vacate_slot(slot);
}

static bool cancel_waiting_filler(void)
{
    for (int position = active_delivery_count; position-- > 0;) {
        Delivery *delivery = active_delivery(position);
        if (delivery->urgency == FILLER && !delivery->requested_bytes) {
            cancel_delivery(position);
            return true;
        }
    }
    return false;
}

/* Returns false when the drive has nothing to do. */
static bool wait_for_drive(void)
{
    int count = 0;
    for (int position = 0; position < active_delivery_count; position++)
        if (active_delivery(position)->requested_bytes)
            requested_deliveries[count++] = &active_delivery(position)->request;
    if (count)
        aio_suspend(requested_deliveries, count, &drive_patience);
    return count > 0;
}

/* The only way from the drive into a slot. */
static void bring_expert(int expert, int urgency, int layer)
{
    while (active_delivery_count == DELIVERY_TOTAL && !cancel_waiting_filler()) {
        begin_waiting_deliveries(false);
        wait_for_drive();
        collect_deliveries();
    }
    int number = delivery_order[active_delivery_count++], slot = obtain_slot();
    occupy_slot(slot, expert);
    slot_of_expert[expert] |= ON_ITS_WAY;
    slot_last_needed[slot] = layer_clock - (urgency != URGENT);
    delivery_of_slot[slot] = number;
    delivery_count[urgency]++;
    experts_brought++;
    deliveries[number].expert = expert;
    deliveries[number].slot = slot;
    deliveries[number].urgency = urgency;
    deliveries[number].needed_by_layer = layer;
    deliveries[number].sequence_number = ++deliveries_begun;
    deliveries[number].received_bytes = deliveries[number].requested_bytes = 0;
}

static Delivery *delivery_of_expert(int expert)
{
    return &deliveries[delivery_of_slot[slot_of_expert[expert] & ~ON_ITS_WAY]];
}

/* Somebody waits for it now. */
static void hasten_delivery(int expert, int layer)
{
    Delivery *delivery = delivery_of_expert(expert);
    delivery_count[delivery->urgency]--;
    delivery_count[URGENT]++;
    delivery->urgency = URGENT;
    if (layer < delivery->needed_by_layer)
        delivery->needed_by_layer = layer;
}

/* Nobody waits for it any more: what has begun arrives when the drive has nothing better to do. */
static void postpone_delivery(int position)
{
    Delivery *delivery = active_delivery(position);
    slot_last_needed[delivery->slot] = 0;
    if (!delivery->requested_bytes &&
        (!delivery->received_bytes || delivery_count[FILLER] >= UNFINISHED_FILLER_LIMIT)) {
        cancel_delivery(position);
        return;
    }
    delivery_count[delivery->urgency]--;
    delivery_count[FILLER]++;
    delivery->urgency = FILLER;
}

/* Returns false when the drive takes no more requests at a time. */
static bool begin_delivery(Delivery *delivery, uint32_t most_bytes)
{
    uint32_t bytes = EXPERT_BYTES - delivery->received_bytes;
    if (bytes > most_bytes)
        bytes = most_bytes;
    memset(&delivery->request, 0, sizeof delivery->request);
    delivery->request.aio_fildes = expert_files[delivery->expert / EXPERTS_PER_LAYER];
    delivery->request.aio_offset =
        (off_t)(delivery->expert % EXPERTS_PER_LAYER) * EXPERT_BYTES + delivery->received_bytes;
    delivery->request.aio_buf = address_of_slot(delivery->slot) + delivery->received_bytes;
    delivery->request.aio_nbytes = bytes;
    delivery->request.aio_sigevent.sigev_notify = SIGEV_NONE;
    if (aio_read(&delivery->request)) {
        if (errno == EAGAIN)
            return false;
        abort_with_message("the drive refuses a request: %s", strerror(errno));
    }
    delivery->requested_bytes = bytes;
    bytes_brought += bytes;
    return true;
}

static bool precedes(const Delivery *a, const Delivery *b)
{
    if (a->needed_by_layer != b->needed_by_layer)
        return a->needed_by_layer < b->needed_by_layer;
    return a->sequence_number < b->sequence_number;
}

/* While tokens are generated: two requests at a time, the most urgent first. What only a later layer
   needs comes in pieces, so that the current layer never waits long behind it. */
static void begin_most_urgent_deliveries(void)
{
    int requested = 0;
    for (int position = 0; position < active_delivery_count; position++)
        requested += active_delivery(position)->urgency == URGENT && active_delivery(position)->requested_bytes;
    for (; requested < 2; requested++) {
        Delivery *first = NULL;
        for (int position = 0; position < active_delivery_count; position++) {
            Delivery *delivery = active_delivery(position);
            if (delivery->urgency == URGENT && !delivery->requested_bytes && (!first || precedes(delivery, first)))
                first = delivery;
        }
        if (!first || !begin_delivery(first, first->needed_by_layer > current_layer ? EARLY_PIECE_BYTES : EXPERT_BYTES))
            return;
    }
}

static void begin_waiting_deliveries(bool is_idle)
{
    while (vacant_slot_count > SLOTS_LEFT_VACANT && delivery_count[FILLER] < (is_idle ? 4 : 3) &&
           delivery_count[URGENT] + delivery_count[EARLY] < DELIVERY_TOTAL / 2)
        bring_expert(find_most_useful_absent_expert(), FILLER, LAYERS);
    if (delivery_count[URGENT] && !is_ingesting_pages) {
        begin_most_urgent_deliveries();
        return;
    }
    int urgency = delivery_count[URGENT] ? URGENT : delivery_count[EARLY] ? EARLY : FILLER;
    uint32_t most_bytes = urgency == URGENT || is_idle ? EXPERT_BYTES : FILLER_PIECE_BYTES;
    for (int position = 0; position < active_delivery_count; position++) {
        Delivery *delivery = active_delivery(position);
        if (delivery->urgency == urgency && !delivery->requested_bytes && !begin_delivery(delivery, most_bytes))
            return;
    }
}

/* The last expert the GPU stood for has arrived. */
static void handle_arrival(int expert)
{
    int name = expert % EXPERTS_PER_LAYER;
    if (expert / EXPERTS_PER_LAYER != current_layer || !missing_expert_count || !is_awaited[name])
        return;
    is_awaited[name] = false;
    if (--missing_expert_count || is_ingesting_pages)
        return;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    tell_gpu(2 * ticket_number + 2);
    ticket_number++;
    current_layer++;
    last_event_time = current_milliseconds();
    waiting_ms += last_event_time - waiting_since;
    was_released = true;
    has_slept = false;
}

static bool collect_deliveries(void)
{
    bool has_news = false;
    for (int position = active_delivery_count; position-- > 0;) {
        Delivery *delivery = active_delivery(position);
        int problem = delivery->requested_bytes ? aio_error(&delivery->request) : EINPROGRESS;
        if (problem == EINPROGRESS)
            continue;
        if (problem || aio_return(&delivery->request) != delivery->requested_bytes)
            abort_with_message("the drive did not deliver expert %d of layer %d: %s", delivery->expert % EXPERTS_PER_LAYER,
                delivery->expert / EXPERTS_PER_LAYER, strerror(problem));
        has_news = true;
        delivery->received_bytes += delivery->requested_bytes;
        delivery->requested_bytes = 0;
        if (delivery->received_bytes < EXPERT_BYTES) {
            if (delivery->urgency == FILLER && delivery_count[FILLER] > UNFINISHED_FILLER_LIMIT)
                cancel_delivery(position);
            continue;
        }
        retire_delivery(position);
        slot_of_expert[delivery->expert] = delivery->slot;
        publish_expert_address(delivery->expert, delivery->slot);
        if (shared_shelves)
            shared_shelves->expert_in_slot[delivery->slot] = delivery->expert;
        handle_arrival(delivery->expert);
    }
    return has_news;
}

/* What the drive still has to bring until this expert is there: 1 is a whole expert, and more counts as 1. */
static float compute_undelivered_share(int expert)
{
    const Delivery *wanted = delivery_of_expert(expert);
    float experts = 0;
    if (wanted->urgency != URGENT)
        return 1;
    for (int position = 0; position < active_delivery_count && experts < 1; position++) {
        const Delivery *delivery = active_delivery(position);
        if (delivery->urgency == URGENT &&
            (delivery == wanted || delivery->requested_bytes || precedes(delivery, wanted)))
            experts += 1 - (delivery->received_bytes + .5f * delivery->requested_bytes) / EXPERT_BYTES;
    }
    return fminf(1, experts);
}

/* one_thread.c calls this whenever every part of the program waits. Returns the milliseconds after which
   it wants to be called again, -1: only when something happens. */
static int maintain_shelves_while_idle(void)
{
    double now = current_milliseconds();
    if (ds4_keys && now - last_activity_time > 1000) {   /* somebody types, or a client has come */
        last_activity_time = now;
        send_gpu_task();
    }
    ds4_keys = false;
    if (active_delivery_count || vacant_slot_count > SLOTS_LEFT_VACANT) {
        collect_deliveries();
        begin_waiting_deliveries(true);
        return 1;
    }
    if (shared_shelves)
        return -1;
    if (now - last_activity_time < 1000)      /* a task may still hold what it was sent with */
        return (int)(1001 - (now - last_activity_time));
    /* The GPU's residency locks the shelves only while there is work. What is not locked macOS squeezes, and experts do not get smaller by it: 10 GiB took 9.6. */
    if (locked_shelf_count < slot_count / EXPERTS_PER_SHELF) {
        mlock(shelf_address[locked_shelf_count++], (size_t)EXPERTS_PER_SHELF * EXPERT_BYTES);
        return 1;
    }
    if (now - last_memory_check[2] < 250)
        return 250;
    last_memory_check[2] = now;
    observe_memory();
    if (!others_need_memory())
        return 500;
    memory_calm_since = now;
    forget_finished_gpu_tasks();
    give_shelves_to_others(memory_figures.pressure >= 2 ? FEWEST_SLOTS : GENTLE_SLOTS);
    return 250;
}

/* ======== THE MEMORY OF THIS MAC: 64 GB for everybody. An engine that took too much has stopped the whole
   machine twice, so this part gives back early and ends the program before the cliff. ======== */

static uint64_t obtain_macos_number(const char *name)
{
    uint64_t number = 0;
    size_t size = sizeof number;
    if (sysctlbyname(name, &number, &size, NULL, 0))
        return 0;
    return size == 4 ? *(uint32_t *)&number : number;
}

static void observe_memory(void)
{
    vm_statistics64_data_t pages;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    struct xsw_usage swap = {0};
    size_t size = sizeof swap;
    const double page = (double)vm_kernel_page_size / GIBIBYTE;
    if (!mac_host)
        mac_host = mach_host_self();
    if (host_statistics64(mac_host, HOST_VM_INFO64, (host_info64_t)&pages, &count))
        return;
    sysctlbyname("vm.swapusage", &swap, &size, NULL, 0);
    memory_figures.all = (double)obtain_macos_number("hw.memsize") / GIBIBYTE;
    memory_figures.wired = pages.wire_count * page;
    memory_figures.squeezed = pages.compressor_page_count * page;
    memory_figures.anonymous = pages.internal_page_count * page;
    memory_figures.free = pages.free_count * page;
    memory_figures.files = pages.external_page_count * page;
    memory_figures.reusable = (double)obtain_macos_number("vm.page_reusable_count") * page;
    memory_figures.swapped = (double)swap.xsu_used / GIBIBYTE;
    memory_figures.pressure = (int)obtain_macos_number("kern.memorystatus_vm_pressure_level");
    const double now = current_milliseconds();
    memory_figures.squeezing = squeezed_page_time ? (double)(pages.compressions - squeezed_page_count) * page * 1000 / fmax(50, now - squeezed_page_time) : 0;
    squeezed_page_count = pages.compressions;
    squeezed_page_time = now;
}

/* The shelves are locked, so macOS can take nothing of them: it squeezes what the other programs hold, or writes it to its swap file. As soon as it does,
   shelves leave. */
static bool others_need_memory(void)
{
    return memory_figures.squeezing > SQUEEZED_GIB_A_SECOND || memory_figures.pressure >= 2 || memory_figures.free + memory_figures.files < 3.5 ||
           memory_figures.wired >= memory_figures.all - ALWAYS_FREE_GIB - 1;
}

/* Every engine of ours takes this lock. */
static void forbid_second_engine(void)
{
    char path[1100], owner[200] = "";
    const struct passwd *user = getpwuid(getuid());
    struct flock lock = {.l_type = F_WRLCK, .l_whence = SEEK_SET};
    snprintf(path, sizeof path, "%s/Library/Caches/ds4m1", user ? user->pw_dir : ".");
    mkdir(path, 0755);
    strlcat(path, "/engine.lock", sizeof path);
    lock_file = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (lock_file < 0 || fcntl(lock_file, F_SETLK, &lock)) {
        if (lock_file >= 0)
            pread(lock_file, owner, sizeof owner - 1, 0);
        owner[strcspn(owner, "\n")] = 0;
        fprintf(stderr, "The engine already runs (%s). This Mac has room for one.\n", owner);
        _exit(75);
    }
    int length = snprintf(owner, sizeof owner, "pid %d %s\n", (int)getpid(), getprogname());
    ftruncate(lock_file, 0);
    pwrite(lock_file, owner, (size_t)length, 0);
}

static double compute_spare_memory(void)
{
    return memory_figures.all - memory_figures.wired - memory_figures.squeezed -
           fmax(0, memory_figures.anonymous - memory_figures.reusable) - ALWAYS_FREE_GIB;
}

/* The slots this Mac can afford beside the other needs of the engine, given in GiB. What macOS keeps of files it does not hand over: it squeezes other
   programs first (3.4 GiB at one start). So two GiB more stay theirs, as long as there is enough for a gentle beginning. */
static int compute_affordable_slots(double other_needs)
{
    observe_memory();
    swap_at_start = memory_figures.swapped;
    double spare = compute_spare_memory() - other_needs;
    spare = fmax(spare - 2, fmin(spare, GENTLE_SLOTS * (double)EXPERT_BYTES / GIBIBYTE));
    return spare > 0 ? (int)(spare * GIBIBYTE / EXPERT_BYTES) / EXPERTS_PER_SHELF * EXPERTS_PER_SHELF : 0;
}

/* ---- --keep-experts on: a caretaker process waits for the end of the program, gives the memory back after
   six hours or as soon as it gets scarce, and leaves it to the next start before that. */
static const char *shared_memory_name(int shelf)
{
    snprintf(shared_memory_path, sizeof shared_memory_path, "/ds4-e2-%d-%d", (int)getuid(), shelf);
    return shared_memory_path;
}

static void *open_shared_memory(int shelf, size_t size)
{
    struct stat status;
    int descriptor = shm_open(shared_memory_name(shelf), O_RDWR | O_CREAT, 0600);
    if (descriptor < 0)
        return NULL;
    void *memory = MAP_FAILED;
    const bool is_new = fstat(descriptor, &status) || (size_t)status.st_size < size;
    if (!is_new || !ftruncate(descriptor, (off_t)size))
        memory = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, descriptor, 0);
    close(descriptor);
    if (is_new && shelf < SHELF_TOTAL)   /* whatever the list says about it, nothing lies on a new shelf */
        memset(shared_shelves->expert_in_slot + shelf * EXPERTS_PER_SHELF, -1, EXPERTS_PER_SHELF * sizeof(int));
    return memory == MAP_FAILED ? NULL : memory;
}

/* The list of the shelves has the number behind the last shelf. A new user number sends the caretaker away. */
static void delete_shared_memory(void)
{
    int descriptor = shm_open(shared_memory_name(SHELF_TOTAL), O_RDWR, 0);
    if (descriptor >= 0) {
        typeof(shared_shelves) shelves =
            mmap(NULL, sizeof *shelves, PROT_READ | PROT_WRITE, MAP_SHARED, descriptor, 0);
        if ((void *)shelves != MAP_FAILED) {
            shelves->users++;
            munmap(shelves, sizeof *shelves);
        }
        close(descriptor);
    }
    for (int shelf = 0; shelf <= SHELF_TOTAL; shelf++)
        shm_unlink(shared_memory_name(shelf));
}

static double compute_shared_memory_size(void)
{
    int shelves = 0;
    for (int shelf = 0; shelf < SHELF_TOTAL; shelf++) {
        int descriptor = shm_open(shared_memory_name(shelf), O_RDONLY, 0);
        if (descriptor >= 0) {
            shelves++;
            close(descriptor);
        }
    }
    return shelves * (double)EXPERTS_PER_SHELF * EXPERT_BYTES / GIBIBYTE;
}

static void appoint_caretaker(void)
{
    const uint32_t my_number = ++shared_shelves->users;
    const pid_t engine = getpid();
    if (fork())
        return;
    setsid();
    for (int descriptor = 0; descriptor < 1024; descriptor++)
        close(descriptor);
    mac_host = 0;
    for (int seconds_alone = 0; seconds_alone < 6 * 3600;) {
        poll(NULL, 0, 1000);
        if (shared_shelves->users != my_number)
            _exit(0);
        if (!seconds_alone && !kill(engine, 0))
            continue;
        seconds_alone++;
        observe_memory();
        if (memory_figures.pressure > 1 || memory_figures.free + memory_figures.files < ALWAYS_FREE_GIB + 2)
            break;
    }
    if (shared_shelves->users == my_number)
        delete_shared_memory();
    _exit(0);
}

/* ---- shelves come and go */
static bool create_shelf(int shelf)
{
    const size_t size = (size_t)EXPERTS_PER_SHELF * EXPERT_BYTES;
    @autoreleasepool {   /* without a pool 'contents' would hold the buffer for ever */
        if (shared_shelves) {
            shelf_address[shelf] = open_shared_memory(shelf, size);
            shelf_buffer[shelf] = !shelf_address[shelf] ? nil
                : [gpu_device newBufferWithBytesNoCopy:shelf_address[shelf]
                                                length:size
                                               options:MTLResourceStorageModeShared
                                           deallocator:nil];
        } else {
            shelf_buffer[shelf] = [gpu_device newBufferWithLength:size options:MTLResourceStorageModeShared];
            shelf_address[shelf] = shelf_buffer[shelf].contents;
        }
        shelf_gpu_address[shelf] = shelf_buffer[shelf].gpuAddress;
        return shelf_buffer[shelf] != nil;
    }
}

static bool add_shelf(void)
{
    int shelf = slot_count / EXPERTS_PER_SHELF;
    if (shelf == SHELF_TOTAL || !create_shelf(shelf))
        return false;
    slot_count += EXPERTS_PER_SHELF;
    for (int slot = slot_count; slot-- > slot_count - EXPERTS_PER_SHELF;) {
        int expert = shared_shelves ? shared_shelves->expert_in_slot[slot] : -1;
        if (expert >= 0 && expert < EXPERT_TOTAL && !has_shelf_slot(expert)) {   /* it lay here before the start */
            occupy_slot(slot, expert);
            publish_expert_address(expert, slot);
        } else {
            expert_in_slot[slot] = -1;
            vacant_slots[vacant_slot_count++] = slot;
        }
    }
    @autoreleasepool {
        [(id<MTLResidencySet>)resident_buffers addAllocation:shelf_buffer[shelf]];
        [(id<MTLResidencySet>)resident_buffers commit];
    }
    return true;
}

/* Returns false while a delivery is on its way into the last shelf. The last one leaves: it was filled last,
   and its experts are needed no more often than those of any other. */
static bool remove_last_shelf(void)
{
    int first_slot = slot_count - EXPERTS_PER_SHELF, shelf = first_slot / EXPERTS_PER_SHELF, vacant = 0;
    for (int position = 0; position < active_delivery_count; position++)
        if (active_delivery(position)->slot >= first_slot)
            return false;
    for (int slot = first_slot; slot < slot_count; slot++)
        vacate_slot(slot);
    for (int i = 0; i < vacant_slot_count; i++)
        if (vacant_slots[i] < first_slot)
            vacant_slots[vacant++] = vacant_slots[i];
    vacant_slot_count = vacant;
    slot_count = first_slot;
    if (locked_shelf_count > shelf)
        locked_shelf_count = shelf;
    @autoreleasepool {
        [(id<MTLResidencySet>)resident_buffers removeAllocation:shelf_buffer[shelf]];
        [(id<MTLResidencySet>)resident_buffers commit];
        shelf_buffer[shelf] = nil;
    }
    if (shared_shelves) {
        munmap(shelf_address[shelf], (size_t)EXPERTS_PER_SHELF * EXPERT_BYTES);
        shm_unlink(shared_memory_name(shelf));
    }
    return true;
}

static void remove_shelves_down_to(int slots)
{
    forget_finished_gpu_tasks();                                   /* a task holds the memory it was sent with */
    [(id<MTLResidencySet>)resident_buffers endResidency];          /* so the memory leaves at once */
    for (int position = active_delivery_count; position-- > 0;)
        if (!active_delivery(position)->requested_bytes)
            cancel_delivery(position);
    while (slot_count > slots)
        if (!remove_last_shelf()) {
            wait_for_drive();
            collect_deliveries();
        }
    [(id<MTLResidencySet>)resident_buffers requestResidency];
}

/* As much as macOS would squeeze in half a second, one at least. */
static void give_shelves_to_others(int fewest)
{
    for (int i = 1 + (int)(memory_figures.squeezing * .5 / SHELF_GIB); i && slot_count > fewest; i--)
        if (!remove_last_shelf())
            break;
}

static void exit_before_memory_is_exhausted(double swap_growth)
{
    fprintf(stderr, "\nThis Mac runs out of memory (%.1f GiB held, swap grew by %.1f GiB): the engine ends now to free its own.\n",
        memory_figures.wired, swap_growth);
    do_last_deeds();
    _exit(76);
}

static bool memory_is_nearly_exhausted(void)
{
    return memory_figures.wired >= memory_figures.all - ALWAYS_FREE_GIB;
}

/* Others take still more: all shelves leave, the conversation stays, and the work goes on as soon as there is
   room for the fewest shelves. That may take a quarter of an hour; one more GiB of swap ends the program. */
static void wait_until_memory_is_available(double swap_growth)
{
    fprintf(stderr, "\nThis Mac is short of memory (%.1f GiB held, swap grew by %.1f GiB): waiting for room.\n",
        memory_figures.wired, swap_growth);
    remove_shelves_down_to(0);
    const double begun = current_milliseconds(), highest_growth = swap_growth + 1;
    double calm_since = begun, previous_growth = swap_growth;
    for (;;) {
        usleep(250000);
        if (ds4_idle_soon)
            ds4_idle_soon();
        observe_memory();
        double now = current_milliseconds(), growth = memory_figures.swapped - swap_at_start;
        if (growth >= highest_growth || memory_is_nearly_exhausted() || now - begun > 900000)
            exit_before_memory_is_exhausted(growth);
        if (growth > previous_growth + .02 || memory_figures.pressure >= 4)
            calm_since = now;
        previous_growth = growth;
        if (now - calm_since > 2000 &&
            compute_spare_memory() > (double)FEWEST_SLOTS * EXPERT_BYTES / GIBIBYTE + .5)
            break;
    }
    while (slot_count < FEWEST_SLOTS)
        if (!add_shelf())
            exit_before_memory_is_exhausted(previous_growth);
    while (active_delivery_count || vacant_slot_count > SLOTS_LEFT_VACANT) {
        begin_waiting_deliveries(true);
        wait_for_drive();
        collect_deliveries();
    }
    swap_at_start += previous_growth;   /* what others hold in the swap from now on is the new beginning */
    shrink_at_growth = 1;
    pause_at_growth = 2;
    memory_calm_since = current_milliseconds();
}

/* Others have left room for some time: one shelf every half second while there is plenty. */
static void add_shelf_if_affordable(double now)
{
    double room = fmin(compute_spare_memory() - 3,
        memory_figures.free + fmax(0, memory_figures.files - 3) - ALWAYS_FREE_GIB);
    double gpu_room =
        ((double)gpu_device.recommendedMaxWorkingSetSize - (double)gpu_device.currentAllocatedSize) / GIBIBYTE;
    if (slot_count >= slot_limit || vacant_slot_count > SLOTS_LEFT_VACANT || now - memory_calm_since < 30000)
        return;
    if (room < 1.5 || gpu_room < SHELF_GIB + GPU_ROOM_OF_OTHERS_GIB || memory_figures.wired + .6 > memory_figures.all - ALWAYS_FREE_GIB - 2)
        return;
    if (!add_shelf())
        return;
    memory_calm_since = now - (room > 3 ? 29500 : 27000);
}

/* Looks four times a second how the memory is: between two evaluations (page_side -1), and inside a long text,
   where the last task of that side has to end before a shelf may leave. (The task itself is not handed over:
   whoever holds a task holds its memory.) */
static void adapt_to_available_memory(int page_side)
{
    const bool is_inside_text = page_side >= 0;
    const double now = last_activity_time = current_milliseconds();
    if (now - last_memory_check[is_inside_text] < MEMORY_CHECK_INTERVAL_MS)
        return;
    last_memory_check[is_inside_text] = now;
    observe_memory();
    const double growth = memory_figures.swapped - swap_at_start;
    if (memory_is_nearly_exhausted())
        exit_before_memory_is_exhausted(growth);
    const bool is_severe = growth >= shrink_at_growth || (memory_figures.pressure >= 4 && !is_inside_text);
    if (is_severe && slot_count > FEWEST_SLOTS) {
        if (is_inside_text)
            wait_for_gpu_task(page_expert_task[page_side]);
        remove_shelves_down_to(FEWEST_SLOTS);
        if (growth >= shrink_at_growth) {
            shrink_at_growth = growth + .1;
            pause_at_growth = fmax(2, growth + .25);
        }
        memory_calm_since = now;
    } else if (growth >= pause_at_growth) {
        if (is_inside_text)
            wait_for_gpu_task(page_expert_task[page_side]);
        wait_until_memory_is_available(growth);
    } else if (is_severe || others_need_memory()) {
        memory_calm_since = now;
        if (!is_inside_text)
            give_shelves_to_others(GENTLE_SLOTS);
    } else if (!is_inside_text) {
        add_shelf_if_affordable(now);
    }
}

/* ======== WHICH EXPERTS A ROW GETS ======== */

/* Each row spreads its part among its experts by their weights. */
static void remember_demand(int layer, int rows, const int *names, const float *weights, float part)
{
    for (; rows--; names += 6, weights += 6) {
        float total = 0;
        for (int i = 0; i < 6; i++)
            total += names[i] >= 0 && weights[i] > 0 ? weights[i] : 0;
        for (int i = 0; i < 6; i++) {
            if (names[i] < 0 || weights[i] <= 0)
                continue;
            int expert = layer * EXPERTS_PER_LAYER + names[i];
            recent_demand[expert] = compute_recent_demand(expert) + part * weights[i] / total;
            recent_demand_time[expert] = generated_row_count;
        }
    }
}

/* An expert is minor when its weight to the power of 3.5 is less than a twenty-fifth of the row's. Minor
   experts are never fetched, and the others share their part. */
static void discard_minor_experts(int *names, float *weights, float least)
{
    float importance[6], total = 0, kept = 0;
    int count = 0;
    for (int i = 0; i < 6; i++) {
        bool is_present = names[i] >= 0 && weights[i] > 0;
        importance[i] = is_present ? weights[i] * weights[i] * weights[i] * sqrtf(weights[i]) : 0;
        total += importance[i];
        count += is_present;
    }
    if (count < 2)
        return;
    for (int i = 0; i < 6; i++) {
        if (importance[i] >= least * total) {
            kept += importance[i] / total;
        } else if (importance[i] > 0) {
            names[i] = -1;
            weights[i] = 0;
        }
    }
    if (kept < 1)
        for (int i = 0; i < 6; i++)
            weights[i] *= fminf(1.3f, 1 / kept);
}

/* The price follows what waiting has cost; a thought may wait a third longer than a tool call, an answer
   four times as long. With few shelves the price has to stay low. What is read ahead of its layer costs no
   waiting, so it does not get dearer than at a price of .35. */
static void adapt_waiting_price(void)
{
    if (priced_row_count > 0) {
        float affordable = .25f * affordable_waits_per_row * patience_by_text_kind[priced_text_kind] * priced_row_count;
        float price = waiting_prices[priced_text_kind] * expf(.06f * (price_paid / affordable - 1));
        float highest = fmaxf(.25f, .25f + .25f * ((float)slot_count - 1400) / 1400);
        waiting_prices[priced_text_kind] = fminf(fminf(highest, highest_waiting_price), fmaxf(.02f, price));
    }
    priced_text_kind = current_text_kind;
    waiting_price = waiting_prices[priced_text_kind];
    lowest_prediction_bid = prediction_threshold * fminf(waiting_price * waiting_price, .1225f);
    price_paid = priced_row_count = 0;
}

static void await_expert(int name, float price)
{
    is_available[name] = true;
    price_paid += price;
    awaited_expert_count++;
}

static bool lies_in_memory(int expert)
{
    return has_shelf_slot(expert) && !(slot_of_expert[expert] & ON_ITS_WAY);
}

/* The next expert in the router's order that lies in memory, if it is among the first forty. */
static int find_substitute(int layer, const float *probabilities, const int *used, const int *substitutes)
{
    const float *bias = (const float *)cpu_address(router_bias[layer]);
    int best = -1, rank = 0;
    for (int name = 0; name < EXPERTS_PER_LAYER; name++) {
        if (best >= 0 && probabilities[name] + bias[name] <= probabilities[best] + bias[best])
            continue;
        if (!lies_in_memory(layer * EXPERTS_PER_LAYER + name))
            continue;
        bool is_used = false;
        for (int i = 0; i < 6; i++)
            is_used |= used[i] == name || substitutes[i] == name;
        if (!is_used)
            best = name;
    }
    if (best < 0 || !(probabilities[best] > 0))
        return -1;
    for (int name = 0; name < EXPERTS_PER_LAYER; name++)
        rank += probabilities[name] + bias[name] > probabilities[best] + bias[best];
    return rank < substitute_rank_limit ? best : -1;
}

/* Substitutes take the places of the experts the row does without, and the row is scaled up by the root of
   what is still missing. */
static void complete_row(int layer, int row, const float *probabilities, int *names, float *weights)
{
    float total = 0, present = 0, scale_of_probability = 0;
    int heaviest = -1, substitutes[6] = {-1, -1, -1, -1, -1, -1};
    for (int i = 0; i < 6; i++) {
        if (names[i] < 0)
            continue;
        total += weights[i];
        present += is_available[names[i]] ? weights[i] : 0;
        if (heaviest < 0 || weights[i] > weights[heaviest])
            heaviest = i;
    }
    if (heaviest < 0)
        return;
    if (!(present > 0)) {   /* a row needs one expert at least */
        await_expert(names[heaviest], 1);
        present = weights[heaviest];
    }
    observed_row_count++;
    missing_share_total += (total - present) / total;
    for (int i = 0; i < 6 && !scale_of_probability; i++)
        if (router_names[row][i] >= 0 && router_weights[row][i] > 0 && probabilities[router_names[row][i]] > 0)
            scale_of_probability = router_weights[row][i] / probabilities[router_names[row][i]];
    float substitute_weights[6] = {0};
    for (int i = 0; i < 6 && scale_of_probability && substitute_rank_limit; i++) {
        if (names[i] < 0 || is_available[names[i]])
            continue;
        substitutes[i] = find_substitute(layer, probabilities, router_names[row], substitutes);
        if (substitutes[i] < 0)
            break;
        substitute_weights[i] = scale_of_probability * probabilities[substitutes[i]];
        present += substitute_weights[i];
        substitute_count++;
    }
    const float gain = sqrtf(total / present);
    for (int i = 0; i < 6; i++) {
        if (names[i] < 0)
            continue;
        if (is_available[names[i]]) {
            weights[i] *= gain;
            continue;
        }
        float share = weights[i] / total, cost = share * share * absence_cost[layer * EXPERTS_PER_LAYER + names[i]];
        skipped_expert_count++;
        missing_cost_total += cost * row_reach_probability[row];
        missing_cost_of_row[row] += cost;
        names[i] = substitutes[i];
        weights[i] = substitutes[i] < 0 ? 0 : substitute_weights[i] * gain;
    }
}

/* The GPU computes an expert for up to four rows at once, so a substitute costs nothing where such a group has room. Beyond that the rows get one group more
   for every four of them, for the substitutes that weigh most; the others are left out after all. Returns how many. */
static int drop_costly_substitutes(int rows, int names[][6], float weights[][6])
{
    int name_count = 0, group_count = 0, dropped = 0;
    uint64_t homeless = 0;   /* uses in groups of their own, by bits */
    for (int use = 0; use < 6 * rows; use++) {
        const int name = names[0][use];
        if (name < 0)
            continue;
        if (!original_uses[name] && !substitute_uses[name])
            used_names[name_count++] = name;
        if (name == router_names[0][use]) {
            original_uses[name]++;
            continue;
        }
        int place = substitute_uses[name]++;
        for (; place && weights[0][uses_by_weight[name][place - 1]] < weights[0][use]; place--)
            uses_by_weight[name][place] = uses_by_weight[name][place - 1];
        uses_by_weight[name][place] = use;
    }
    for (int i = 0; i < name_count; i++) {
        const int name = used_names[i], room = (ROWS_PER_EXPERT_GROUP - original_uses[name] % ROWS_PER_EXPERT_GROUP) % ROWS_PER_EXPERT_GROUP;
        for (int first = room; first < substitute_uses[name]; first += ROWS_PER_EXPERT_GROUP) {
            additional_groups[group_count].uses = 0;
            additional_groups[group_count].worth = 0;
            for (int k = first; k < first + ROWS_PER_EXPERT_GROUP && k < substitute_uses[name]; k++) {
                const int use = uses_by_weight[name][k];
                additional_groups[group_count].uses |= 1ull << use;
                additional_groups[group_count].worth += (double)weights[0][use] * weights[0][use];
            }
            homeless |= additional_groups[group_count++].uses;
        }
        original_uses[name] = substitute_uses[name] = 0;
    }
    for (int affordable = (rows + 3) / 4; affordable && homeless; affordable--) {
        int best = 0;
        for (int i = 1; i < group_count; i++)
            if (additional_groups[i].worth > additional_groups[best].worth)
                best = i;
        homeless &= ~additional_groups[best].uses;
        additional_groups[best].worth = -1;
    }
    for (; homeless; homeless &= homeless - 1, dropped++) {
        const int use = __builtin_ctzll(homeless);
        names[0][use] = -1;
        weights[0][use] = 0;
    }
    return dropped;
}

/* The rows of a round in the upper layers. A minor expert stays when the row in front has asked for it with weight, for it is in use anyway.
   What the first row of a pair is refused the second one may ask for once more, and gets for both. */
static void discard_minor_experts_of_round(int rows, int names[][6], float weights[][6])
{
    for (int row = 0; row < rows; row++) {
        float total = 0, kept = 0, refused[6] = {0};
        for (int i = 0; i < 6; i++) {
            const float weight = names[row][i] >= 0 && weights[row][i] > 0 ? weights[row][i] : 0;
            total += share_of_row[row][i] = weight * weight * weight * sqrtf(weight);
        }
        for (int i = 0; i < 6; i++) {
            if (!share_of_row[row][i])
                continue;
            share_of_row[row][i] /= total;
            bool is_kept = share_of_row[row][i] >= upper_minor_share;
            for (int j = 0; row && j < 6; j++) {
                if (router_names[row - 1][j] != names[row][i] || !share_of_row[row - 1][j])
                    continue;
                if (share_of_row[row - 1][j] < upper_minor_share && row % 2)
                    refused[i] = router_weights[row - 1][j];
                is_kept |= share_of_row[row - 1][j] >= upper_minor_share || row % 2;
            }
            if (is_kept) {
                kept += share_of_row[row][i];
            } else {
                names[row][i] = -1;
                weights[row][i] = 0;
            }
        }
        for (int i = 0; i < 6; i++)
            weights[row][i] = refused[i] > 0 ? hypotf(weights[row][i], refused[i]) : weights[row][i] * fminf(1.3f, 1 / kept);
    }
}

/* A row of the upper layers gives up the lightest of the minor experts that have come back to it, up to a sixteenth of what it asks for (by the squares of
   the weights); not those that a row before it in its group of three has as well, for they cost nothing. */
static void spare_minor_experts(int rows, int names[][6], float weights[][6])
{
    for (int row = 0; row < rows; row++) {
        bool may_go[6];
        float left = 0;
        for (int i = 0; i < 6; i++) {
            left += router_weights[row][i] * router_weights[row][i] / 16;
            may_go[i] = is_minor[6 * row + i] && names[row][i] >= 0 && names[row][i] == router_names[row][i];
            for (int use = 6 * (row - row % 3); use < 6 * row; use++)
                may_go[i] &= names[0][use] != names[row][i];
        }
        for (;;) {
            int lightest = -1;
            for (int i = 0; i < 6; i++)
                if (may_go[i] && (lightest < 0 || router_weights[row][i] < router_weights[row][lightest]))
                    lightest = i;
            if (lightest < 0 || (left -= router_weights[row][lightest] * router_weights[row][lightest]) < 0)
                break;
            names[row][lightest] = -1;
            weights[row][lightest] = 0;
            may_go[lightest] = false;
        }
    }
}

/* The second row of a pair has taken on what the first one was refused. Where the first row has got that expert after all, the second one pays for itself alone. */
static void take_back_double_payments(int rows, int names[][6], float weights[][6])
{
    for (int row = 1; row < rows; row += 2)
        for (int pair = 0; pair < 36; pair++) {
            const int i = pair / 6, j = pair % 6, name = names[row][i];
            const float share = share_of_row[row - 1][j];
            if (name >= 0 && name == router_names[row][i] && name == names[row - 1][j] && name == router_names[row - 1][j] && share > 0 && share < upper_minor_share)
                weights[row][i] = router_weights[row][i];
        }
}

/* A light expert of a written row is not computed although it lies in memory (written_minor_bar). One that another row of the round keeps is computed anyway
   and stays. What is left of the row takes the part of the others. */
static void leave_out_light_experts(int layer, int rows, int names[][6], float weights[][6])
{
    float share[6 * ROWS_PER_EVALUATION];
    bool may_go[6 * ROWS_PER_EVALUATION];
    for (int row = 0; row < rows; row++) {
        float total = 0;
        for (int use = 6 * row; use < 6 * row + 6; use++) {
            const float weight = router_names[0][use] >= 0 && router_weights[0][use] > 0 ? router_weights[0][use] : 0;
            total += share[use] = weight * weight * weight * sqrtf(weight);
        }
        for (int use = 6 * row; use < 6 * row + 6; use++) {
            share[use] = total > 0 ? share[use] / total : 1;
            may_go[use] = names[0][use] >= 0 && names[0][use] == router_names[0][use] && is_available[names[0][use]] && share[use] < written_minor_bar[layer];
        }
    }
    for (int use = 0; use < 6 * rows; use++)
        for (int other = 0; may_go[use] && other < 6 * rows; other++)
            may_go[use] = names[0][other] != names[0][use] || may_go[other];
    for (int row = 0; row < rows; row++) {
        float kept = 1;
        for (int use = 6 * row; use < 6 * row + 6; use++)
            if (may_go[use]) {
                kept -= share[use];
                names[0][use] = -1;
                weights[0][use] = 0;
            }
        for (int use = 6 * row; use < 6 * row + 6 && kept < 1; use++)
            weights[0][use] *= fminf(1.3f, 1 / kept);
    }
}

/* Up to layer 31 a written row works for the rows behind it, above for its own next word. Where that is sure before the round, little is enough: from
   layer 24 on its three heaviest experts, from 32 on two, and what another row has computed anyway. From the unquantized model: 0 +- .0002 nats; with
   one expert .006, with none .85. */

static void leave_out_late_experts(int layer, int rows, int names[][6], float weights[][6])
{
    const int most = layer >= 32 ? 2 : 3;
    bool stays[6 * ROWS_PER_EVALUATION] = {false};
    for (int row = 0; row < rows; row++) {
        const bool is_sure = row_next_chance[row] >= .95f;
        for (int i = 0; i < 6; i++) {
            int heavier = 0;
            for (int j = 0; j < 6; j++)
                heavier += names[row][j] >= 0 && (weights[row][j] > weights[row][i] || (weights[row][j] == weights[row][i] && j < i));
            stays[6 * row + i] = names[row][i] >= 0 && (!is_sure || heavier < most);
        }
    }
    for (int use = 0; use < 6 * rows; use++)      /* what another row has computed anyway costs nothing */
        for (int other = 0; names[0][use] >= 0 && !stays[use] && other < 6 * rows; other++)
            if (stays[other] && names[0][other] == names[0][use] && other / 6 != use / 6)
                stays[use] = true;
    for (int row = 0; row < rows; row++) {
        float all = 0, kept = 0;
        for (int i = 0; i < 6; i++)
            if (names[row][i] >= 0) {
                all += weights[row][i];
                kept += stays[6 * row + i] ? weights[row][i] : 0;
            }
        for (int i = 0; i < 6; i++)
            if (names[row][i] >= 0 && !stays[6 * row + i]) {
                names[row][i] = -1;
                weights[row][i] = 0;
            } else if (kept > 0)
                weights[row][i] *= fminf(1.3f, all / kept);
    }
}

/* Decides for up to six rows which missing experts are worth waiting for; the others are left out. */
static void choose_experts_for_rows(int layer, int first_row, int rows)
{
    const int layer_start = layer * EXPERTS_PER_LAYER;
    int (*names)[6] = (int (*)[6])cpu_address(chosen_experts) + first_row;
    float (*weights)[6] = (float (*)[6])cpu_address(chosen_weights) + first_row;
    const float *probabilities = (const float *)cpu_address(router_probabilities) + first_row * EXPERTS_PER_LAYER;

    if (!layer && !first_row)
        adapt_waiting_price();
    for (int row = 0; row < rows && !layer; row++) {
        priced_row_count += row_reach_probability[row];
        missing_cost_of_row[row] = 0;
    }
    memcpy(router_names, names, sizeof *names * (size_t)rows);
    memcpy(router_weights, weights, sizeof *weights * (size_t)rows);
    for (int use = 0; use < 6 * rows; use++) {
        int name = names[0][use];
        if (name >= 0) {
            expert_bid[name] = 0;
            is_available[name] = lies_in_memory(layer_start + name);
        }
    }
    if (layer >= LOWER_LAYERS && !is_ingesting_pages && evaluated_part_count == 1)
        discard_minor_experts_of_round(rows, names, weights);
    else
        for (int row = 0; row < rows; row++)
            discard_minor_experts(names[row], weights[row], minor_share);
    for (int use = 0; use < 6 * rows; use++)
        is_minor[use] = router_names[0][use] >= 0 && router_weights[0][use] > 0 && names[0][use] < 0;

    /* A row bids for a missing expert by the square of its share. */
    for (int row = 0; row < rows; row++) {
        float total = 0;
        for (int i = 0; i < 6; i++)
            total += names[row][i] >= 0 ? weights[row][i] : 0;
        for (int i = 0; i < 6; i++) {
            int name = names[row][i];
            if (name < 0 || is_available[name])
                continue;
            float share = weights[row][i] / total;
            expert_bid[name] += row_importance[row] * row_reach_probability[row] * share * share *
                                absence_cost[layer_start + name];
        }
    }
    for (int use = 0; use < 6 * rows; use++) {
        int name = names[0][use];
        if (name < 0 || is_available[name])
            continue;
        float undelivered = has_shelf_slot(layer_start + name) ? compute_undelivered_share(layer_start + name) : 1;
        if (expert_bid[name] >= waiting_price * waiting_price * undelivered * price_factor)
            await_expert(name, undelivered);
    }

    /* A row that has read a piece of a word, or is looked at for the second time, waits for more. */
    for (int row = 0; row < rows; row++) {
        const bool is_reconsidered = row_is_inside_word[row] == RECONSIDERED;
        if (!is_reconsidered && (row_is_inside_word[row] != INSIDE_WORD || layer < INSIDE_WORD_FIRST_LAYER))
            continue;
        float total = 0;
        for (int i = 0; i < 6; i++)
            total += names[row][i] >= 0 ? weights[row][i] : 0;
        for (int i = 0; i < 6; i++)
            if (names[row][i] >= 0 && !is_available[names[row][i]] &&
                weights[row][i] >= (is_reconsidered ? reconsidered_share : inside_word_share) * total)
                await_expert(names[row][i], 1);
    }
    for (int row = 0; row < rows; row++)
        complete_row(layer, row, probabilities + row * EXPERTS_PER_LAYER, names[row], weights[row]);

    /* A minor expert that is available anyway comes back with its own weight. */
    for (int use = 0; use < 6 * rows; use++) {
        int name = router_names[0][use];
        if (is_minor[use] && is_available[name]) {
            names[0][use] = name;
            weights[0][use] = router_weights[0][use];
        }
    }
    if (!is_ingesting_pages && evaluated_part_count == 1 && substitute_rank_limit)
        substitute_count -= (uint64_t)drop_costly_substitutes(rows, names, weights);
    if (layer >= LOWER_LAYERS && layer < LAYERS && !is_ingesting_pages && evaluated_part_count == 1 && !first_row) {
        spare_minor_experts(rows, names, weights);
        take_back_double_payments(rows, names, weights);
    }
    if (layer < LAYERS && !is_ingesting_pages && evaluated_part_count == 1 && !first_row)
        leave_out_light_experts(layer, rows, names, weights);
    if (layer >= 24 && layer < LAYERS && !is_ingesting_pages && evaluated_part_count == 1 && !first_row)
        leave_out_late_experts(layer, rows, names, weights);
}

/* ======== THE CURRENT LAYER ======== */

static void add_use_to_group(int is_missing, int name, int use)
{
    int newest = newest_group[is_missing][name];
    if (newest < 0 || expert_groups[is_missing][newest].use_count == ROWS_PER_EXPERT_GROUP) {
        newest = newest_group[is_missing][name] = expert_group_count[is_missing]++;
        expert_groups[is_missing][newest].name = (uint16_t)name;
        expert_groups[is_missing][newest].use_count = 0;
    }
    ExpertGroup *group = &expert_groups[is_missing][newest];
    group->uses[group->use_count++] = (uint16_t)use;
}

/* The list tells the GPU how many groups there are and what is in each of them. */
static void write_expert_work_list(uint32_t *list, int is_missing)
{
    const float *weights = (const float *)cpu_address(chosen_weights);
    const uint32_t count = (uint32_t)expert_group_count[is_missing];
    memcpy(list + 4, (uint32_t[3]){18, count, 1}, 12);     /* the size of the second step, down */
    memcpy(list + 12, (uint32_t[3]){72, 1, count}, 12);    /* the size of the first step, gate and up */
    for (uint32_t i = 0; i < count; i++) {
        const ExpertGroup *group = &expert_groups[is_missing][i];
        uint32_t *entry = list + 16 + 10 * i, heavy_uses = 0;
        entry[0] = group->name;
        entry[1] = group->use_count;
        for (int j = 0; j < ROWS_PER_EXPERT_GROUP; j++)
            entry[2 + j] = group->uses[j];
        for (int j = 0; j < group->use_count; j++)
            heavy_uses |= (uint32_t)(weights[group->uses[j]] >= .3f) << j;
        entry[6] = heavy_uses;
    }
}

/* What was predicted for this layer and is not used waits behind everything else. */
static void postpone_wrong_predictions(int layer)
{
    for (int position = active_delivery_count; position-- > 0;) {
        const Delivery *delivery = active_delivery(position);
        if (delivery->urgency == URGENT && is_predicted[delivery->expert] &&
            delivery->expert / EXPERTS_PER_LAYER <= layer)
            postpone_delivery(position);
    }
}

/* The router has answered for the current layer: the GPU begins with the experts in memory, and the others
   are brought meanwhile. */
static void handle_chosen_experts(void)
{
    const int layer = current_layer, layer_start = layer * EXPERTS_PER_LAYER;
    const int rows = current_row_count - second_row_is_padding;
    int *names = (int *)cpu_address(chosen_experts);
    const float *weights = (const float *)cpu_address(chosen_weights);
    uint32_t *lists = cpu_address(expert_work_lists) + (uint64_t)(ticket_number % TICKET_TOTAL) * 2 * WORK_LIST_LENGTH;

    oldest_busy_clock = ++layer_clock;
    if (!layer)
        generated_row_count += (uint32_t)rows;
    if (second_row_is_padding)
        memset(names + 6 * rows, -1, 6 * sizeof *names);
    remember_demand(layer, rows, names, weights, 1);
    if (!every_expert_required)
        choose_experts_for_rows(layer, 0, rows);

    for (int use = 0; use < 6 * rows; use++)   /* nobody gives up a slot that this layer needs */
        if (names[use] >= 0 && has_shelf_slot(layer_start + names[use]))
            slot_last_needed[slot_of_expert[layer_start + names[use]] & ~ON_ITS_WAY] = layer_clock;
    memset(newest_group, -1, sizeof newest_group);
    memset(is_awaited, 0, sizeof is_awaited);
    expert_group_count[0] = expert_group_count[1] = 0;
    for (int use = 0; use < 6 * rows; use++) {
        if (names[use] < 0)
            continue;
        int expert = layer_start + names[use];
        experts_wanted++;
        correct_prediction_count += is_predicted[expert];
        is_predicted[expert] = false;
        if (!has_shelf_slot(expert))
            bring_expert(expert, URGENT, layer);
        else if (slot_of_expert[expert] & ON_ITS_WAY)
            hasten_delivery(expert, layer);
        experts_found += lies_in_memory(expert);
        add_use_to_group(!lies_in_memory(expert), names[use], use);
    }
    int missing = 0;
    for (int i = 0; i < expert_group_count[1]; i++) {
        int name = expert_groups[1][i].name;
        if (!is_awaited[name] && !lies_in_memory(layer_start + name)) {
            is_awaited[name] = true;
            missing++;
        }
    }
    missing_expert_count = missing;
    postpone_wrong_predictions(layer);
    write_expert_work_list(lists, 0);
    write_expert_work_list(lists + WORK_LIST_LENGTH, 1);
    begin_waiting_deliveries(false);
    if (missing) {
        waiting_since = current_milliseconds();
        waiting_count++;
    }
    tell_gpu(2 * ticket_number + (missing ? 1 : 2));
}

/* ---- prediction */
static void bring_predicted_expert(int layer, int name)
{
    const int expert = layer * EXPERTS_PER_LAYER + name;
    if (has_shelf_slot(expert) || delivery_count[URGENT] >= prediction_queue_limit ||
        active_delivery_count >= DELIVERY_TOTAL / 2)
        return;
    bring_expert(expert, URGENT, layer);
    /* it keeps its slot until its layer has come */
    slot_last_needed[slot_of_expert[expert] & ~ON_ITS_WAY] = layer_clock + (uint32_t)(layer < 6 ? layer + 2 : 6);
    is_predicted[expert] = true;
    predicted_expert_count++;
}

/* As soon as the token is certain, while the small model still works. */
static void predict_experts_from_token(int token)
{
    const uint16_t *entries = first_layers_table + 36 * (size_t)token;
    if (!available_prediction_maps || !first_layers_table || every_expert_required)
        return;
    for (int i = 0; i < 6; i++) {
        for (int layer = 0; layer < 6; layer++) {
            const int name = entries[6 * layer + i] & 511;
            const float probability = (float)(entries[6 * layer + i] >> 9) / 127;
            if (name < EXPERTS_PER_LAYER && probability >= .3f &&
                probability * probability * absence_cost[layer * EXPERTS_PER_LAYER + name] >=
                    lowest_prediction_bid)
                bring_predicted_expert(layer, name);
        }
    }
    begin_waiting_deliveries(false);
}

/* The router's own rule: the weight of an expert is the root of its softened score, and its bias counts for
   the order alone. A score below zero has a root of .8326 at most, so hardly one of these is among six. */
static void choose_six_experts(const float *scores, const float *offsets, const float *bias, int *six)
{
    float highest_bias;
    int count = 0;
    vDSP_maxv(bias, 1, &highest_bias, EXPERTS_PER_LAYER);
    for (int name = 0; name < EXPERTS_PER_LAYER; name++) {
        const float score = scores[name] + offsets[name];
        if (score <= 0 && count == 6 && predicted_order[six[5]] >= .8326f + highest_bias)
            continue;
        predicted_weights[name] = sqrtf(score > 20 ? score : log1pf(expf(score)));
        predicted_order[name] = predicted_weights[name] + bias[name];
        if (count == 6 && predicted_order[six[5]] >= predicted_order[name])
            continue;
        int place = count < 6 ? count++ : 5;
        for (; place && predicted_order[six[place - 1]] < predicted_order[name]; place--)
            six[place] = six[place - 1];
        six[place] = name;
    }
}

/* Where both maps name the same missing expert, a row that will wait for it anyway has it brought early. */
static int find_doubly_predicted_expert(int layer, int target, int map, int row, const int *six, float *highest)
{
    int names[6], heaviest = -1, found = -1;
    float weights[6], total = 0;
    bool has_one = false;
    for (int i = 0; i < 6; i++) {
        names[i] = six[i];
        weights[i] = predicted_weights[six[i]];
    }
    discard_minor_experts(names, weights, minor_share);
    for (int i = 0; i < 6; i++) {
        if (names[i] < 0)
            continue;
        if (!map)
            distant_predictions[layer & 1][names[i]] |= 1u << row;
        has_one |= has_shelf_slot(target * EXPERTS_PER_LAYER + names[i]);
        total += weights[i];
        if (heaviest < 0 || weights[i] > weights[heaviest])
            heaviest = i;
    }
    if (!map || layer < 2 || !(total > 0))
        return -1;
    const bool waits = row_is_inside_word[row] == RECONSIDERED ||
                       (row_is_inside_word[row] == INSIDE_WORD && target >= INSIDE_WORD_FIRST_LAYER);
    const float share = row_is_inside_word[row] == RECONSIDERED ? reconsidered_share : inside_word_share;
    for (int i = 0; i < 6; i++) {
        if (names[i] < 0 || !(distant_predictions[layer & 1][names[i]] >> row & 1) ||
            has_shelf_slot(target * EXPERTS_PER_LAYER + names[i]))
            continue;
        if (!(waits && weights[i] >= share * total) && !(!has_one && i == heaviest))
            continue;
        const float value = weights[i] / total * row_reach_probability[row];
        if (value > *highest) {
            *highest = value;
            found = names[i];
        }
    }
    return found;
}

/* Behind the answer for a layer: what will the routers two and four layers later ask for? */
static void predict_experts_from_rows(int layer, int rows)
{
    const float threshold = lowest_prediction_bid;
    int doubly_predicted = -1, six[6];
    float highest = 0;
    memset(is_predicted + layer * EXPERTS_PER_LAYER, 0, EXPERTS_PER_LAYER);
    if (!available_prediction_maps || every_expert_required)
        return;
    for (int map = PREDICTION_MAPS - 1; map >= 0; map--) {   /* the nearer layer first */
        const int target = layer + prediction_distance[map];
        if (!(available_prediction_maps >> map & 1) || target >= LAYERS)
            continue;
        memset(expert_bid, 0, sizeof expert_bid);
        if (!map)   /* until now it held what was said two layers ago about the layer after the next */
            memset(distant_predictions[layer & 1], 0, EXPERTS_PER_LAYER);
        for (int row = 0; row < rows; row++) {
            choose_six_experts((const float *)cpu_address(router_scores) + (size_t)(first_foretold_row(layer, map) + (uint32_t)row) * EXPERTS_PER_LAYER,
                prediction_offsets[map][layer], (const float *)cpu_address(router_bias[target]), six);
            float total = 0;
            for (int i = 0; i < 6; i++)
                total += predicted_weights[six[i]];
            for (int i = 0; i < 6 && total > 0; i++) {
                const float share = predicted_weights[six[i]] / total;
                expert_bid[six[i]] += row_importance[row] * row_reach_probability[row] * share * share *
                                      absence_cost[target * EXPERTS_PER_LAYER + six[i]];
            }
            if (available_prediction_maps == 3) {
                int name = find_doubly_predicted_expert(layer, target, map, row, six, &highest);
                doubly_predicted = name < 0 ? doubly_predicted : name;
            }
        }
        while (delivery_count[URGENT] < prediction_queue_limit) {
            vDSP_Length best;
            float bid;
            vDSP_maxvi(expert_bid, 1, &bid, &best, EXPERTS_PER_LAYER);
            if (bid < threshold)
                break;
            bring_predicted_expert(target, (int)best);
            expert_bid[best] = 0;
        }
    }
    if (doubly_predicted >= 0 && delivery_count[URGENT] < 2)
        bring_predicted_expert(layer + 2, doubly_predicted);
    begin_waiting_deliveries(false);
}

/* ---- waiting for what happens next */
static uint32_t scramble_bits(uint32_t number, uint32_t position)
{
    uint32_t bits = number ^ position * 0x9E3779B9u;
    bits *= 0x85EBCA6Bu;
    bits ^= bits >> 13;
    bits *= 0xC2B2AE35u;
    return bits ^ bits >> 16;
}

/* The numbers of a router arrive in any order; they are complete when their checksum is right. */
static bool router_has_answered(void)
{
    const uint32_t *answers = cpu_address(router_mailbox) + 32 + 16 * (ticket_number & 31);
    const uint32_t *probabilities = cpu_address(router_probabilities);
    const uint32_t *names = cpu_address(chosen_experts), *weights = cpu_address(chosen_weights);
    const uint32_t probability_count = (uint32_t)(EXPERTS_PER_LAYER * current_row_count);
    const uint32_t use_count = (uint32_t)(6 * current_row_count);
    uint32_t expected = 0, checksum = 0;
    for (int row = 0; row < current_row_count; row++) {
        if (__atomic_load_n(answers + 2 * row, __ATOMIC_ACQUIRE) != ticket_number)
            return false;
        expected += answers[2 * row + 1];
    }
    for (uint32_t i = 0; i < probability_count; i++)
        checksum += scramble_bits(probabilities[i], i);
    for (uint32_t i = 0; i < use_count; i++)
        checksum += scramble_bits(names[i], probability_count + i) +
                    scramble_bits(weights[i], probability_count + use_count + i);
    return checksum == expected;
}

/* How long the GPU takes until it asks again is learned for every layer, behind its last question and behind
   the arrival it stood for. An answer that was there before the processor woke shortens the sleep. */
static void learn_event_timing(double now)
{
    double *expected = &expected_delay[was_released][current_layer][delay_class];
    if (has_slept) {
        late_wakeup_count++;
        *expected *= .93;
    } else {
        *expected += (*expected ? .25 : 1) * (now - last_event_time - *expected);
    }
    last_event_time = now;
    has_slept = was_released = false;
}

/* One look at everything that can have happened: the drive, then the GPU. */
static bool collect_events(void)
{
    const bool has_news = collect_deliveries();
    if (current_layer == LAYERS || missing_expert_count || !router_has_answered()) {
        begin_waiting_deliveries(false);
        return has_news;
    }
    learn_event_timing(current_milliseconds());
    handle_chosen_experts();
    predict_experts_from_rows(current_layer, current_row_count - second_row_is_padding);
    if (!missing_expert_count) {
        ticket_number++;
        current_layer++;
    }
    return true;
}

/* The processor sleeps while the GPU works: whatever it uses comes out of the GPU's power. */
static void wait_for_next_event(void)
{
    if (ds4_idle_soon)
        ds4_idle_soon();
    if (missing_expert_count && wait_for_drive())
        return;
    double left = last_event_time + expected_delay[was_released][current_layer][delay_class] - .12 -
                  current_milliseconds();
    if (missing_expert_count || left < .06) {
        __asm__ volatile("wfe");
        has_slept = false;
        return;
    }
    left = fmin(left, active_delivery_count ? .3 : 4);
    mach_wait_until(mach_absolute_time() + (uint64_t)(left * 24000));
    has_slept = true;
    sleep_count++;
}

/* ======== PHRASES ======== what the last four tokens mean together stands in 24 rows of a table on the drive */

/* The first picture that has one of these rows, or -1. */
static int find_picture(int begin, int end)
{
    for (int i = 0; i < picture_count; i++)
        if (end > pictures_in_text[i].at && begin < pictures_in_text[i].at + pictures_in_text[i].n)
            return i;
    return -1;
}

/* A text that has no picture in it is read like any other one, however many pictures stand in front of it. They stand in their order. */
static bool has_picture_behind(int position)
{
    return picture_count && pictures_in_text[picture_count - 1].at + pictures_in_text[picture_count - 1].n > position;
}

/* Every eight of the rows have one name: a hash of the last two, three or four tokens. */
static void name_phrase(int position, int table, uint64_t *names)
{
    uint32_t tokens[4];
    bool is_outside = false;   /* in front of the text, or in a picture */
    for (int back = 0; back < 4; back++) {
        is_outside |= position < back || find_picture(position - back, position - back + 1) >= 0;
        tokens[back] = is_outside ? phrase_blank : phrase_token_of[text_tokens[position - back]];
    }
    uint64_t name = tokens[0] * phrase_factors[table][0];
    for (int group = 0; group < PHRASE_GROUPS; group++)
        names[group] = name ^= tokens[group + 1] * phrase_factors[table][group + 1];
}

/* What has been read once is found again in memory. Two names may share an entry, so the name is compared as well. */
static uint16_t *entry_of_phrase(int table, int group, uint64_t name)
{
    return &phrase_table[table][group][(name ^ name >> 32) % PHRASE_TABLE_SIZE];
}

static bool is_phrase_in_memory(int table, int group, uint64_t name)
{
    const int row = *entry_of_phrase(table, group, name) - 1;
    return row >= 0 && phrase_names[table][group][row] == name;
}

static off_t drive_offset_of_phrase(int table, int column, uint64_t name)
{
    return (off_t)(phrase_column_offsets[table][column] + name % phrase_primes[table][column] * PHRASE_BYTES);
}

/* Tells the drive what will be read soon. */
static void announce_phrase(int position, int table)
{
    uint64_t names[PHRASE_GROUPS];
    name_phrase(position, table, names);
    for (int column = 0; column < PHRASE_COLUMNS; column++) {
        struct radvisory place = {drive_offset_of_phrase(table, column, names[column / 8]), PHRASE_BYTES};
        if (!is_phrase_in_memory(table, column / 8, names[column / 8]))
            fcntl(phrase_file, F_RDADVISE, &place);
    }
}

static void announce_phrases(int position)
{
    for (int table = 0; table < PHRASE_TABLES; table++)
        announce_phrase(position, table);
}

static void read_phrase(int position, int table, int row)
{
    uint8_t (*rows)[PHRASE_COLUMNS][PHRASE_BYTES] = (void *)cpu_address(raw_phrase_rows[table]);
    uint64_t names[PHRASE_GROUPS];
    name_phrase(position, table, names);
    for (int group = 0; group < PHRASE_GROUPS; group++) {
        uint16_t *entry = entry_of_phrase(table, group, names[group]);
        const int known_row = is_phrase_in_memory(table, group, names[group]) ? *entry - 1 : -1;
        for (int column = 8 * group; known_row < 0 && column < 8 * (group + 1); column++)
            if (pread(phrase_file, rows[row][column], PHRASE_BYTES, drive_offset_of_phrase(table, column, names[group])) != PHRASE_BYTES)
                abort_with_message("the memory of phrases cannot be read");
        if (known_row >= 0 && known_row != row)
            memcpy(rows[row][8 * group], rows[known_row][8 * group], 8 * PHRASE_BYTES);
        phrase_names[table][group][row] = names[group];
        *entry = (uint16_t)(row + 1);
    }
}

static void decode_phrases(int table, int first_row, int rows)
{
    begin_operation(DECODE_PHRASES);
    ATTACH(0, inside(raw_phrase_rows[table], (uint64_t)first_row * PHRASE_COLUMNS * PHRASE_BYTES),
        inside(phrase_vectors, (uint64_t)table * PAGE_ROWS * 6144 * 4));
    execute_threads(PHRASE_COLUMNS * 8, (uint64_t)rows, 192);
}

/* The phrases of the rows of an evaluation. Those of the certain token were announced while the small model worked. */
static void insert_phrases_into_rows(int rows)
{
    phrase_first_row = phrase_next_row + rows > RAW_PHRASE_ROWS ? 0 : phrase_next_row;
    phrase_next_row = phrase_first_row + rows;
    FOR_EACH_PART
        for (int row = 0; row < PART_ROWS - second_row_is_padding; row++) {
            if (PART_POSITION + row == announced_phrase_position && active_conversation == announced_phrase_owner)
                continue;
            announce_phrases(PART_POSITION + row);
            collect_events();
        }
    announced_phrase_position = -1;
    for (int table = 0; table < PHRASE_TABLES; table++)
        FOR_EACH_PART {
            for (int row = 0; row < PART_ROWS; row++)
                read_phrase(PART_POSITION + (second_row_is_padding ? 0 : row), table, phrase_first_row + (int)PART_FIRST_ROW + row);
            collect_events();
        }
}

/* ======== AN EVALUATION ======== of up to six rows: predictions that are verified, or the last tokens of a text */

/* Layers 0 and 1, and those of the small model, have none. */
static int memory_of_layer(int layer)
{
    return layer < 2 || layer >= LAYERS ? -1 : layer < 8 ? 0 : layer < 14 ? 1 : layer < 20 ? 2 : 3;
}

/* These layers write a long memory; the layers above them read the same one. */
static bool writes_long_memory(int layer)
{
    return layer == 2 || layer == 8 || layer == 14 || layer == 20;
}

/* These choose which 512 of its places a row looks at; the layers above them look at the same ones. */
static bool selects_memories(int layer)
{
    return writes_long_memory(layer) || (layer > 20 && layer % 4 == 0 && layer < LAYERS);
}

/* The conversation of this row becomes the active one. It returns nothing, so it cannot stand inside an expression that asks a conversation for
   something: C does not say which of the two comes first. */
static void enter_row(int row)
{
    active_conversation = evaluated_rows[row].conversation;
}

static void add_rows_of_conversation(int position, int count)
{
    const int first = evaluated_row_count, part = evaluated_part_count++;
    evaluated_row_count += count;
    evaluated_parts[part] = (typeof(evaluated_parts[0])){active_conversation, position, count, first};
    for (int row = 0; row < count; row++)
        evaluated_rows[first + row] = (typeof(evaluated_rows[0])){active_conversation, position + row, part};
}

static GpuLocation half_precision_query(uint64_t row)
{
    return inside(query_rows, (ROWS_PER_EVALUATION * 4 + row * 2) * HEADS * HEAD_WIDTH);
}

static GpuLocation scores_of_memories(uint64_t row)
{
    return inside(search_scores, 4 * row * LONGEST_TEXT);
}

/* Copies keys and values of successive rows into a ring of 256. */
static void copy_into_ring(GpuLocation rows, GpuLocation ring, int position, int count)
{
    for (int done = 0, some; done < count; done += some) {
        const int place = (position + done) % RING_ROWS;
        some = count - done < RING_ROWS - place ? count - done : RING_ROWS - place;
        replicate_gpu_memory(inside(rows, (uint64_t)done * 2048), inside(ring, (uint64_t)place * 2048), KEY_VALUE_WIDTH * (uint32_t)some);
    }
}

/* ---- the streams */

/* All four of them begin as the vector of the token. */
static void insert_token_vector(float *streams, int token)
{
    const __fp16 *vector = token_vectors + (size_t)token * ROW_WIDTH;
    for (int stream = 0; stream < STREAMS; stream++)
        for (int i = 0; i < ROW_WIDTH; i++)
            streams[stream * ROW_WIDTH + i] = (float)vector[i];
}

/* The mixer's 24 numbers become shares: how the streams are combined, and what each of them gets back. */
static void compute_stream_shares(GpuLocation scale, GpuLocation base, GpuLocation shares, uint32_t rows)
{
    begin_operation(BALANCE_SHARES);
    ATTACH(0, mixer_output, scale, base, shares);
    execute_threads(rows, 1, rows);
}

static void combine_streams(GpuLocation streams, GpuLocation shares, uint32_t shares_per_row, uint32_t rows)
{
    begin_operation(COMBINE_STREAMS);
    ATTACH_NUMBERS(0, shares_per_row);
    ATTACH(1, streams, shares, combined_row);
    execute_threads(ROW_WIDTH / 4, rows, 256);
}

static void distribute_to_streams(uint32_t rows, GpuLocation from, GpuLocation shares, GpuLocation to)
{
    begin_operation(DISTRIBUTE_TO_STREAMS);
    ATTACH(0, layer_output, from, shares, to);
    execute_threads(ROW_WIDTH / 4, rows, 256);
}

/* An answer goes back into the four streams, and they are combined and normalized for the next half of the layer. */
static void finish_half_of_layer(int layer, uint32_t rows, GpuLocation from, GpuLocation shares, GpuLocation to, GpuLocation norm)
{
    begin_operation(BEGIN_NEXT_HALF);
    ATTACH_NUMBERS(0, output_needs_correction);
    ATTACH(1, layer_output, from, shares, to, mixer_output, norm, normalized_row, half_precision_row, correction_amounts(L_OUT),
        correction_directions(layer, L_OUT));
    attach_scratch(64);
    execute_groups(rows, 1, 1, 512, 1);
    output_needs_correction = false;
}

/* Where the streams stand already: at the beginning of both models, and behind the phrases in front of layers 1 and 14. */
static void begin_from_streams(GpuLocation streams, GpuLocation shares, uint32_t shares_per_row, GpuLocation norm, uint32_t rows)
{
    begin_overlap();
    combine_streams(streams, shares, shares_per_row, rows);
    begin_operation(MEASURE_STREAMS);
    ATTACH(0, streams, mixer_output);
    attach_scratch(128);
    execute_groups(rows, 1, 1, 1024, 1);
    end_overlap();
    normalize_rows(NORMALIZE_WITH_HALVES, combined_row, ROW_WIDTH, norm, normalized_row, half_precision_row, rows);
}

/* Two matrices over the same rows, and beside them how the streams will be shared out next: 24 outputs for a row, each in eight slices. */
static void multiply_pair_of_matrices(uint32_t rows, GpuLocation matrix_a, uint32_t outputs_a, GpuLocation a, GpuLocation matrix_b, uint32_t outputs_b,
    GpuLocation b, GpuLocation streams, GpuLocation mixer, GpuLocation mixer_scale, GpuLocation mixer_base, GpuLocation shares)
{
    const uint32_t teams = rows < 5 ? 2 : 4, outputs = rows < 5 ? 8 : 16;   /* of a group */
    const uint32_t groups[3] = {24 * (8 / teams) * rows, outputs_a / outputs, outputs_b / outputs};
    begin_operation(FOR_ROWS(MATRIX_PAIR_2, rows));
    ATTACH_NUMBERS(0, ROW_WIDTH, outputs_a);
    ATTACH(1, matrix_a, half_precision_row, a);
    ATTACH_NUMBERS(4, ROW_WIDTH, outputs_b);
    ATTACH(5, matrix_b, b);
    attach_numbers(7, groups, sizeof groups);
    ATTACH(8, streams, mixer, mixer_output, mixer_notes, mixer_scale, mixer_base, shares);
    attach_scratch(1024);
    execute_groups(groups[0] + groups[1] + groups[2], 1, 1, 32, teams);
}

/* What the phrases mean is added to the streams in front of layers 1 and 14. */
static GpuLocation phrase_gates(int table, uint64_t offset)
{
    return (GpuLocation){model_files[PHRASE_GATES].b, (uint64_t)table * PHRASE_GATES_BYTES + offset};
}

static void add_phrases_to_streams(int table, GpuLocation streams, uint32_t rows)
{
    begin_operation(ADD_PHRASES);
    ATTACH(0, streams, query_rows, phrase_numbers, phrase_directions[table], phrase_gates(table, PHRASE_GATES_BYTES - STREAMS * 8));
    attach_scratch(272);
    execute_groups(rows, STREAMS, 1, 1024, 1);
}

static void append_phrase_operations(int layer, uint32_t rows)
{
    const int table = layer == 14;
    if (table == 0)
        insert_phrases_into_rows((int)rows);   /* the GPU is at layer 0 meanwhile */
    begin_overlap();
    decode_phrases(table, phrase_first_row, (int)rows);
    distribute_to_streams(rows, stream_rows[1], expert_split, stream_rows[0]);
    end_overlap();
    const GpuLocation vectors = inside(phrase_vectors, (uint64_t)table * PAGE_ROWS * PHRASE_INPUTS * 4);
    begin_overlap();
    begin_operation(FOR_ROWS(PHRASE_MATRIX_2, rows));
    ATTACH_NUMBERS(0, rows);
    ATTACH(1, compressed_phrase_projection[table], inside(compressed_phrase_projection[table], PHRASE_MATRIX_BYTES), vectors, query_rows);
    execute_groups(ROW_WIDTH / 16, 1, 1, 32, 4);
    multiply_plain_rows(F16_MATRIX_2, PHRASE_INPUTS, PHRASE_NUMBERS, phrase_gates(table, 0), vectors, phrase_numbers, rows, 4);
    end_overlap();
    add_phrases_to_streams(table, stream_rows[0], rows);
}

/* ---- the long memory */

/* Layer 20 writes every row; the others make one place of two rows, when the second one is there. */
static void append_to_long_memory(int layer, int memory, uint32_t rows)
{
    const bool is_paired = memory != 3;
    int places[ROWS_PER_EVALUATION], count = 0;
    for (int row = 0; row < rows; row++)
        if (!is_paired || evaluated_rows[row].position % 2)
            places[count++] = row;
    if (is_paired) {
        if (evaluated_part_count > 1) {
            begin_overlap();
            FOR_EACH_PART
                for (int gate = 0; gate < 2; gate++)
                    copy_into_ring(inside(pair_rows, (gate * ROWS_PER_EVALUATION + PART_FIRST_ROW) * 2048),
                        inside(pair_ring, PAIR_RING_BYTES * (uint64_t)(gate * LONG_MEMORIES + memory)), PART_POSITION, PART_ROWS);
        }
        begin_overlap();
        for (int i = 0; i < count; i++) {
            enter_row(places[i]);
            const int first = evaluated_rows[places[i]].position - 1;
            const GpuLocation pair = inside(pair_ring, PAIR_RING_BYTES * (uint64_t)memory + (uint64_t)first % RING_ROWS * 2048);
            begin_operation(MERGE_PAIRS);
            ATTACH_NUMBERS(0, 0);
            ATTACH(1, inside(memory_rows, 2048ull * places[i]), pair, inside(pair, PAIR_RING_BYTES * LONG_MEMORIES), pair, pair);
            execute_threads(KEY_VALUE_WIDTH, 1, 256);
        }
        end_overlap();
    }
    normalize_rows(NORMALIZE, memory_rows, KEY_VALUE_WIDTH, memory_norm[layer], memory_rows, NOWHERE, rows);
    multiply_plain_rows(F16_MATRIX_2, KEY_VALUE_WIDTH, SEARCH_WIDTH, search_key_matrix[layer], memory_rows, search_keys, rows, 2);
    normalize_rows(NORMALIZE, search_keys, SEARCH_WIDTH, search_key_norm[layer], search_keys, NOWHERE, rows);
    begin_overlap();
    for (int i = 0; i < count; i++) {
        const int first = evaluated_rows[places[i]].position - is_paired;
        turn_by_position(inside(memory_rows, 2048ull * places[i]), KEY_VALUE_WIDTH, 1, first, 1, 1, false, later_layer_speeds);
        turn_by_position(inside(search_keys, 512ull * places[i]), SEARCH_WIDTH, 1, first, 1, 1, false, later_layer_speeds);
    }
    begin_overlap();
    for (int i = 0; i < count; i++) {
        enter_row(places[i]);
        store_memories(memory, (uint64_t)evaluated_rows[places[i]].position >> is_paired, inside(memory_rows, 2048ull * places[i]), inside(search_keys, 512ull * places[i]), 1);
    }
    end_overlap();
}

/* The best places of a list of scores. They are named as they stand in the list (1), or through the list of groups
   (2) or blocks (3) that stands behind the scores. */
static void select_best(GpuLocation scores, uint32_t count, uint32_t score_stride, GpuLocation best, uint32_t best_count,
    uint32_t best_stride, uint32_t rows, uint32_t naming)
{
    begin_operation(SELECT_BEST);
    ATTACH_NUMBERS(0, count, best_count, score_stride, best_stride, naming);
    ATTACH(1, scores, best);
    attach_scratch(16448);
    execute_groups(rows, 1, 1, 1024, 1);
}

/* Among many places the search takes four steps: the best score of every eight places, the 512 best of these groups,
   the scores in them, the 512 best of those. */
static bool has_many_scores(uint32_t count, uint32_t selected)
{
    return count >= 32768 && count <= LONGEST_TEXT && selected == SELECTED_MEMORIES;
}

static void select_best_in_groups(int step, uint32_t count, uint32_t rows, GpuLocation scores, GpuLocation space, GpuLocation best, uint32_t places)
{
    const uint32_t groups = (count + 7) / 8, stride = groups + SELECTED_MEMORIES;
    if (step == 1) {
        select_best(space, groups, stride, inside(space, groups * 4), SELECTED_MEMORIES, stride, rows, 1);
    } else if (step == 3) {
        select_best(space, 8 * SELECTED_MEMORIES, stride, best, places, SELECTED_MEMORIES, rows, 2);
    } else {
        begin_operation(FIND_PEAKS_OF_EIGHT);
        ATTACH_NUMBERS(0, count, (uint32_t)step);
        ATTACH(1, scores, space);
        execute_threads(step ? 8 * SELECTED_MEMORIES : groups, rows, 256);
    }
}

/* In a long conversation layer 20 keeps its 2,048 best blocks of eight places, always with the newest one, and the
   layers above it search only in those. This is how the model was published. */
static bool is_long_conversation(int memory, uint32_t count)
{
    return memory == 3 && count > 8 * BEST_BLOCK_TOTAL && count <= LONGEST_TEXT;
}

static void select_best_blocks(int step, uint32_t count, const uint32_t *newest, uint32_t rows, GpuLocation scores,
    GpuLocation space, GpuLocation blocks)
{
    const uint32_t groups = (count + 7) / 8;
    if (step) {
        select_best(space, groups, groups, blocks, BEST_BLOCK_TOTAL, BEST_BLOCK_TOTAL, rows, 1);
        return;
    }
    begin_operation(FIND_PEAKS_OF_BLOCKS);
    ATTACH_NUMBERS(0, count);
    attach_numbers(1, newest, 4 * (size_t)rows);
    ATTACH(2, scores, space);
    execute_threads(groups, rows, 256);
}

static void copy_scores_of_blocks(uint32_t count, uint32_t rows, GpuLocation scores, GpuLocation blocks, GpuLocation space)
{
    begin_operation(GATHER_BLOCK_SCORES);
    ATTACH_NUMBERS(0, count);
    ATTACH(1, scores, blocks, space);
    execute_threads(8 * BEST_BLOCK_TOTAL, rows, 256);
}

static void compute_scores_inside_blocks(const uint32_t *places, uint32_t rows, GpuLocation queries, GpuLocation radii,
    GpuLocation keys, GpuLocation space, GpuLocation blocks, uint32_t kept)
{
    begin_operation(SCORE_INSIDE_BLOCKS);
    attach_numbers(0, places, 4 * (size_t)rows);
    ATTACH(1, queries, radii, keys, space, blocks);
    ATTACH_NUMBERS(6, kept);
    attach_scratch(4096);
    execute_groups(kept / 4, rows, 1, 32, 1);
}

static void select_best_inside_blocks(uint32_t rows, GpuLocation space, GpuLocation best)
{
    select_best(space, 8 * BEST_BLOCK_TOTAL, 9 * BEST_BLOCK_TOTAL, best, SELECTED_MEMORIES, SELECTED_MEMORIES, rows, 3);
}

/* How many places of the long memory are written, and how many a row looks at. Returns whether it has to choose. */
static bool count_memories(int memory, uint32_t rows)
{
    bool must_choose = false;
    for (int row = 0; row < rows; row++) {
        enter_row(row);
        const int stored = memory == 3 ? evaluated_rows[row].position + 1 : (evaluated_rows[row].position + 1) / 2;
        const int hidden = hidden_position_count[memory != 3], visible = stored - hidden;
        stored_memory_count[row] = (uint32_t)stored;
        selected_memory_count[row] = visible < SELECTED_MEMORIES ? (uint32_t)visible : SELECTED_MEMORIES;
        must_choose |= stored > SELECTED_MEMORIES || (stored && hidden);
    }
    return must_choose;
}

/* How well every place of the long memory answers the question of a row. */
static void compute_memory_scores(const uint32_t *places, uint32_t score_stride, uint32_t rows, GpuLocation queries, GpuLocation radii, GpuLocation keys,
    GpuLocation scores)
{
    begin_operation(SCORE_MEMORIES);
    attach_numbers(0, places, 4 * (size_t)rows);
    ATTACH(1, queries, radii, keys, scores);
    ATTACH_NUMBERS(5, score_stride);
    attach_scratch(4096);
    execute_groups((places[rows - 1] + 31) / 32, rows, 1, 32, 1);
}

/* The places for which a later copy speaks leave the scores of these rows. 'stride' is how many scores a row has; 0: they are those inside its blocks. */
static void exclude_hidden_places(int memory, uint32_t rows, uint32_t stride, GpuLocation scores, GpuLocation blocks, uint32_t kept)
{
    if (stride) {
        begin_operation(HIDE_MEMORIES);
        ATTACH_NUMBERS(0, stride);
        ATTACH(1, scores);
    } else {
        begin_operation(HIDE_INSIDE_BLOCKS);
        ATTACH(0, scores, blocks);
        ATTACH_NUMBERS(3, kept);
    }
    ATTACH(2, hidden_positions[memory != 3]);
    execute_threads((uint64_t)hidden_position_count[memory != 3], rows, 256);
}

static void append_memory_scores(int layer, int memory, uint32_t rows)
{
    convert_to_halves(search_queries, packed_queries, SEARCH_HEADS * SEARCH_WIDTH * rows);
    begin_overlap();
    for (uint64_t row = 0; row < rows; row++) {
        const uint32_t count = stored_memory_count[row];
        const GpuLocation radii = inside(search_radii, 128 * row), queries = inside(packed_queries, 8192 * row);
        enter_row((int)row);
        if (!count)
            continue;
        if (layer > 20 && is_long_conversation(memory, count))
            compute_scores_inside_blocks(&count, 1, queries, radii, long_memory_keys[memory], inside(page_output, BLOCK_SCORES_BYTES * row),
                inside(best_blocks, 8192 * row), BEST_BLOCK_TOTAL);
        else
            compute_memory_scores(&count, count, 1, queries, radii, long_memory_keys[memory], scores_of_memories(row));
    }
    begin_overlap();
    for (uint64_t row = 0; row < rows; row++) {
        const uint32_t count = stored_memory_count[row];
        enter_row((int)row);
        if (!count || !hidden_position_count[memory != 3])
            continue;
        if (layer > 20 && is_long_conversation(memory, count))
            exclude_hidden_places(memory, 1, 0, inside(page_output, BLOCK_SCORES_BYTES * row), inside(best_blocks, 8192 * row), BEST_BLOCK_TOTAL);
        else
            exclude_hidden_places(memory, 1, count, scores_of_memories(row), NOWHERE, 0);
    }
}

static void append_memory_selection(int layer, int memory, uint32_t rows)
{
    append_memory_scores(layer, memory, rows);
    for (int step = 0; step < 2 && layer == 20; step++) {
        begin_overlap();
        for (uint64_t row = 0; row < rows; row++)
            if (is_long_conversation(memory, stored_memory_count[row]))
                select_best_blocks(step, stored_memory_count[row], &stored_memory_count[row], 1, scores_of_memories(row),
                    inside(page_output, (5 << 20) + row * (LONGEST_TEXT / 8) * 4), inside(best_blocks, 8192 * row));
    }
    for (int step = 0; step < 4; step++) {
        begin_overlap();
        for (uint64_t row = 0; row < rows; row++) {
            const uint32_t count = stored_memory_count[row], selected = selected_memory_count[row];
            const GpuLocation best = inside(selected_memories, 2048 * row), space = inside(page_output, BLOCK_SCORES_BYTES * row);
            const bool is_long = is_long_conversation(memory, count) && (layer > 20 || selected == SELECTED_MEMORIES);
            if (is_long && layer == 20 && step == 0) {
                copy_scores_of_blocks(count, 1, scores_of_memories(row), inside(best_blocks, 8192 * row), space);
            } else if (is_long) {
                if (step == (layer == 20))
                    select_best_inside_blocks(1, space, best);
            } else if (has_many_scores(count, selected)) {
                select_best_in_groups(step, count, 1, scores_of_memories(row),
                    inside(page_output, 4 * row * (LONGEST_TEXT / 8 + SELECTED_MEMORIES)), best, SELECTED_MEMORIES);
            } else if (count && step == 0) {
                select_best(scores_of_memories(row), count, count, best, selected, selected, 1, 1);
            }
        }
    }
    end_overlap();
}

/* ---- looking back */

/* Every row sees the recent rows, and from layer 2 on the selected places of the long memory. The rows of the small model stand for tokens that
   nobody knows yet: they also see each other, for their keys and values lie in the ring until the true ones take their place. */
static void describe_sights(int layer, uint32_t rows)
{
    for (int row = 0; row < rows; row++) {
        enter_row(row);
        const uint32_t position = (uint32_t)evaluated_rows[row].position, reach = layer < LAYERS ? (uint32_t)visible_row_count : RECENT_ROWS + rows;
        const uint32_t end = layer < LAYERS ? position + 1 : position - (uint32_t)row + rows, known = end - (uint32_t)(layer < LOWER_LAYERS ? oldest_lower_row : oldest_upper_row);
        const uint32_t recent = known < reach ? known : reach;
        const uint32_t selected = memory_of_layer(layer) < 0 ? 0 : selected_memory_count[row];
        memcpy(sights[row], (uint32_t[5]){recent, (end - recent) % RING_ROWS, selected, (recent + selected + 15) / 16, position}, sizeof sights[row]);
    }
}

/* The heads come out in head_outputs and half_precision_row. */
static void append_attention(int layer, uint32_t rows)
{
    const int memory = memory_of_layer(layer);
    describe_sights(layer, rows);
    begin_overlap();
    FOR_EACH_PART {
        begin_operation(ATTEND);
        attach_numbers(0, sights[PART_FIRST_ROW], sizeof sights[0] * (size_t)PART_ROWS);
        ATTACH(1, half_precision_query(PART_FIRST_ROW), recent_keys_values[layer], memory < 0 ? NOWHERE : long_memory_values[memory],
            inside(selected_memories, 2048 * PART_FIRST_ROW), inside(partial_heads, PARTIAL_HEADS_BYTES * PART_FIRST_ROW));
        attach_scratch(23552);
        execute_groups(sights[PART_FIRST_ROW + PART_ROWS - 1][3], 2 * (uint64_t)PART_ROWS, 1, 512, 1);
    }
    begin_overlap();
    FOR_EACH_PART {
        begin_operation(FINISH_HEADS);
        attach_numbers(0, sights[PART_FIRST_ROW], sizeof sights[0] * (size_t)PART_ROWS);
        ATTACH(1, inside(partial_heads, PARTIAL_HEADS_BYTES * PART_FIRST_ROW), attention_sinks[layer],
            inside(head_outputs, HEADS * HEAD_WIDTH * 4 * PART_FIRST_ROW), inside(half_precision_row, HEADS * HEAD_WIDTH * 2 * PART_FIRST_ROW));
        attach_numbers(5, rotation_speeds(layer), sizeof later_layer_speeds);
        execute_groups(HEADS, (uint64_t)PART_ROWS, 1, 128, 1);
    }
    end_overlap();
}

/* ---- a layer */

/* Keys and values are finished and stored in the ring, where later rows find them. */
static void store_keys_values(int layer, const uint32_t *turning, GpuLocation x, GpuLocation amounts, uint64_t rows)
{
    begin_operation(STORE_KEYS_VALUES);
    attach_numbers(0, turning, sizeof turnings[0]);
    ATTACH(1, x, key_value_norm[layer], recent_keys_values[layer], amounts, correction_directions(layer, L_KEYS));
    attach_scratch(64);
    execute_groups(rows, 1, 1, KEY_VALUE_WIDTH, 1);
}

static void describe_turning(uint32_t *turning, int layer, int position)
{
    turning[0] = is_corrected(layer);
    turning[1] = (uint32_t)position;
    memcpy(turning + 2, rotation_speeds(layer), 128);
}

/* The question of every row, and what the row itself will answer to later ones. */
static void append_queries(int layer, uint32_t rows, bool must_search)
{
    FOR_EACH_PART
        describe_turning(turnings[part], layer, PART_POSITION);
    begin_operation(FINISH_SHORT_QUERY);
    ATTACH_NUMBERS(0, is_corrected(layer));
    ATTACH(1, short_query, query_norm[layer], half_precision_row, correction_amounts(L_QUERY_A), correction_directions(layer, L_QUERY_A));
    attach_scratch(48);
    execute_groups(rows, 1, 1, SHORT_QUERY_WIDTH / 4, 1);
    begin_overlap();
    multiply_rows(OWN_MATRIX_2, SHORT_QUERY_WIDTH, HEADS * HEAD_WIDTH, query_matrix_b[layer], half_precision_row, query_rows, rows, 8, 1);
    compute_correction_amounts(layer, L_QUERY_B, 1, short_query, rows);
    FOR_EACH_PART
        store_keys_values(layer, turnings[part], inside(key_value_rows, PART_FIRST_ROW * 2048), inside(correction_amounts(L_KEYS), PART_FIRST_ROW * 64),
            (uint64_t)PART_ROWS);
    if (must_search)
        multiply_plain_rows(F16_MATRIX_2, SHORT_QUERY_WIDTH, SEARCH_HEADS * SEARCH_WIDTH, search_query_matrix[layer], short_query, search_queries, rows, 2);
    begin_overlap();
    FOR_EACH_PART {
        begin_operation(FINISH_QUERIES);
        attach_numbers(0, turnings[part], sizeof turnings[part]);
        ATTACH(1, inside(query_rows, PART_FIRST_ROW * HEADS * HEAD_WIDTH * 4), inside(correction_amounts(L_QUERY_B), PART_FIRST_ROW * 64),
            correction_directions(layer, L_QUERY_B), half_precision_query(PART_FIRST_ROW));
        execute_threads(HEADS * HEAD_WIDTH / 4, (uint64_t)PART_ROWS, 256);
    }
    if (must_search)
        FOR_EACH_PART
            turn_by_position(inside(search_queries, PART_FIRST_ROW * SEARCH_HEADS * SEARCH_WIDTH * 4), SEARCH_WIDTH, SEARCH_HEADS, PART_POSITION, 1,
                (uint32_t)PART_ROWS, false, rotation_speeds(layer));
    end_overlap();
    if (must_search)
        reduce_precision(search_queries, SEARCH_WIDTH, SEARCH_HEADS * rows, 2);
}

/* What the long memory will keep of the rows, and how strict their search is. */
static void append_memory_matrices(int layer, int memory, uint32_t rows, bool must_search)
{
    const int position = evaluated_parts[0].position % RING_ROWS;
    if (must_search)
        multiply_plain_rows(F16_MATRIX_2, ROW_WIDTH, SEARCH_HEADS, search_radius_matrix[layer], normalized_row, search_radii, rows, 4);
    for (int gate = 0; writes_long_memory(layer) && gate < (layer == 20 ? 1 : 2); gate++) {
        const GpuLocation ring = inside(pair_ring, PAIR_RING_BYTES * (uint64_t)(gate * LONG_MEMORIES + memory) + (uint64_t)position * 2048);
        multiply_plain_rows(F16_MATRIX_2, ROW_WIDTH, KEY_VALUE_WIDTH, gate ? memory_gate_matrix[layer] : memory_value_matrix[layer], normalized_row,
            layer == 20 ? memory_rows : evaluated_part_count > 1 ? inside(pair_rows, gate * ROWS_PER_EVALUATION * 2048) : ring, rows, 4);
    }
    if (!writes_long_memory(layer) || layer == 20 || evaluated_part_count > 1 || position + (int)rows <= RING_ROWS)
        return;
    begin_overlap();
    for (int gate = 0; gate < 2; gate++) {   /* the ring closes */
        const GpuLocation ring = inside(pair_ring, PAIR_RING_BYTES * (uint64_t)(gate * LONG_MEMORIES + memory));
        replicate_gpu_memory(inside(ring, RING_ROWS * 2048), ring, KEY_VALUE_WIDTH * ((uint32_t)position + rows - RING_ROWS));
    }
}

/* The heads become an answer: a matrix for each of eight groups of heads, then one over all of them. */
static void multiply_output_matrices(GpuLocation matrices_a, GpuLocation matrix_b, uint32_t rows)
{
    begin_operation(FOR_ROWS(HEAD_GROUPS_2, rows));
    ATTACH(1, matrices_a, half_precision_row, attention_middle);
    attach_scratch(1024);
    execute_groups(OUTPUT_MIDDLE_WIDTH / (4 * outputs_at_once(rows)), 1, OUTPUT_GROUPS, 32, 8);
    begin_overlap();
    multiply_rows(OUTPUT_MATRIX_2, OUTPUT_GROUPS * OUTPUT_MIDDLE_WIDTH, ROW_WIDTH, matrix_b, attention_middle, layer_output, rows, 4, 1);
}

static void append_attention_output(int layer, uint32_t rows)
{
    multiply_output_matrices(attention_output_a[layer], attention_output_b[layer], rows);
    compute_correction_amounts(layer, L_OUT, 1, head_outputs, rows);
    end_overlap();
    if (layer >= LAYERS || (user_attention_strength == 0 && !has_steering(layer))) {
        output_needs_correction = is_corrected(layer);
        return;
    }
    apply_corrections(layer, L_OUT, layer_output, rows);
    steer_answers(layer, rows, false);
    subtract_direction(user_directions, layer, rows, user_attention_strength);
}

/* The layers 37 to 39 are what the small model sees of a row. */
static void give_rows_to_small_model(GpuLocation streams, int layer, int row, uint32_t rows)
{
    begin_operation(KEEP_FOR_SMALL_MODEL);
    ATTACH(0, streams, inside(small_model_input, ((uint64_t)row * 3 + (uint64_t)(layer - 37)) * ROW_WIDTH * 2));
    execute_threads(ROW_WIDTH / 4, rows, 256);
}

/* The first half of a layer of either model: every row looks back. */
static void append_first_half(int layer, uint32_t rows)
{
    const int memory = memory_of_layer(layer);
    const bool must_search = selects_memories(layer) && count_memories(memory, rows);
    if (layer == 1 || layer == 14)
        append_phrase_operations(layer, rows);
    if (layer == 0 || layer == LAYERS)
        begin_from_streams(stream_rows[0], first_split, 4, attention_norm[layer], rows);
    else if (layer == 1 || layer == 14)
        begin_from_streams(stream_rows[0], expert_split, 24, attention_norm[layer], rows);
    else
        finish_half_of_layer(layer, rows, stream_rows[1], expert_split, stream_rows[0], attention_norm[layer]);
    begin_overlap();
    multiply_pair_of_matrices(rows, query_matrix_a[layer], SHORT_QUERY_WIDTH, short_query, key_value_matrix[layer], KEY_VALUE_WIDTH, key_value_rows,
        stream_rows[0], attention_mixer[layer], attention_mixer_scale[layer], attention_mixer_base[layer], attention_split);
    if (layer >= 37 && layer < LAYERS)
        give_rows_to_small_model(stream_rows[0], layer, 0, rows);
    append_memory_matrices(layer, memory, rows, must_search);
    compute_correction_amounts(layer, L_QUERY_A, 2, normalized_row, rows);   /* and of L_KEYS */
    end_overlap();
    append_queries(layer, rows, must_search);
    if (writes_long_memory(layer))
        append_to_long_memory(layer, memory, rows);
    if (must_search) {
        append_memory_selection(layer, memory, rows);
    } else if (selects_memories(layer)) {   /* every row looks at all places, in their order */
        begin_overlap();
        for (uint64_t row = 0; row < rows; row++)
            if (stored_memory_count[row])
                replicate_gpu_memory(first_512_numbers, inside(selected_memories, 2048 * row), stored_memory_count[row]);
        end_overlap();
    }
    append_attention(layer, rows);
    append_attention_output(layer, rows);
}

/* The second half: one expert that every row asks, and six of 384. */
static void append_second_half(int layer, uint32_t rows, uint32_t ticket)
{
    const GpuLocation gate = shared_middle, up = inside(shared_middle, PAGE_ROWS * EXPERT_WIDTH * 4);
    const GpuLocation product = inside(shared_middle, PAGE_ROWS * EXPERT_WIDTH * 8);
    finish_half_of_layer(layer, rows, stream_rows[0], attention_split, stream_rows[1], expert_norm[layer]);
    begin_overlap();   /* the router and the shared expert do not need each other */
    multiply_routers(layer, rows);
    multiply_pair_of_matrices(rows, shared_expert_gate[layer], EXPERT_WIDTH, gate, shared_expert_up[layer], EXPERT_WIDTH, up, stream_rows[1],
        expert_mixer[layer], expert_mixer_scale[layer], expert_mixer_base[layer], expert_split);
    cut_rows_into_bit_planes(rows, 6, true);
    compute_correction_amounts(layer, L_GATE, 2, normalized_row, rows);   /* and of L_UP */
    begin_overlap();
    append_router(layer, rows, ticket, false, router_scores, router_probabilities, chosen_experts, chosen_weights, position_of_row);
    apply_shared_gate(layer, rows, gate, up, product, half_precision_row, is_corrected(layer));
    begin_operation_list();   /* now the processor sees which experts the rows have chosen */
    begin_overlap();
    compute_correction_amounts(layer, L_DOWN, 1, product, rows);
    append_expert_operations(layer, rows, ticket);
}

/* The rows of evaluated_parts go through all layers. The GPU begins while the later layers are being written. */
static void append_all_layers(uint32_t rows, uint32_t ticket)
{
    for (int layer = 0; layer < LAYERS; layer++) {
        append_first_half(layer, rows);
        append_second_half(layer, rows, ticket + (uint32_t)layer);
        if (layer % 4 == 0) {
            send_gpu_task();
            collect_events();
        }
    }
    distribute_to_streams(rows, stream_rows[1], expert_split, stream_rows[0]);
}

/* ======== THE SMALL MODEL ======== three more layers, 40 to 42, that look back at what the layers 37 to 39 saw of the last rows */

/* It may predict the usual tokens and those that this conversation has used. */
static void teach_small_model_new_tokens(int position)
{
    while (small_vocabulary_position <= position) {
        const int token = text_tokens[small_vocabulary_position++];
        if (small_vocabulary_flags[token])
            continue;
        small_vocabulary_flags[token] = 1 | (uint32_t)small_vocabulary_position << 2;
        small_vocabulary[small_vocabulary_size++] = token;
    }
}

/* Tokens that came into its vocabulary behind this position leave it. */
static void remove_small_model_tokens(int position)
{
    while (small_vocabulary_size > USUAL_VOCABULARY_SIZE &&
           small_vocabulary_flags[small_vocabulary[small_vocabulary_size - 1]] >> 2 > (uint32_t)position)
        small_vocabulary_flags[small_vocabulary[--small_vocabulary_size]] = 0;
    if (small_vocabulary_position > position)
        small_vocabulary_position = position;
}

/* What the layers 37 to 39 saw of the last rows becomes keys and values of its three layers. */
static void show_rows_to_small_model(int position, int count, int first_row)
{
    const uint32_t rows = (uint32_t)count;
    const uint64_t room = ROWS_PER_EVALUATION * 2048;
    multiply_rows(OWN_MATRIX_2, 3 * ROW_WIDTH, ROW_WIDTH, small_input_matrix, inside(small_model_input, (uint64_t)first_row * 3 * ROW_WIDTH * 2),
        combined_row, rows, 4, 1);
    normalize_rows(NORMALIZE_WITH_HALVES, combined_row, ROW_WIDTH, small_input_norm, combined_row, half_precision_row, rows);
    describe_turning(turnings[0], LAYERS, position);
    begin_overlap();
    for (uint64_t i = 0; i < 3; i++)
        multiply_rows(SHARED_MATRIX_2, ROW_WIDTH, KEY_VALUE_WIDTH, key_value_matrix[LAYERS + i], half_precision_row, inside(key_value_rows, i * room), rows, 2, 2);
    begin_overlap();
    for (uint64_t i = 0; i < 3; i++)
        store_keys_values(LAYERS + (int)i, turnings[0], inside(key_value_rows, i * room), correction_amounts(L_KEYS), rows);
    end_overlap();
}

/* The second half of its layers: a shared expert and three of 128. All of them lie in memory, so the GPU never waits. */
static void append_small_experts(int layer, uint32_t rows)
{
    const uint32_t uses = SMALL_EXPERTS_PER_ROW * rows;
    const int which = layer - LAYERS;
    const GpuLocation gate = shared_middle, up = inside(shared_middle, PAGE_ROWS * EXPERT_WIDTH * 4);
    const GpuLocation product = inside(shared_middle, PAGE_ROWS * EXPERT_WIDTH * 8);
    finish_half_of_layer(layer, rows, stream_rows[0], attention_split, stream_rows[1], expert_norm[layer]);
    begin_overlap();
    multiply_pair_of_matrices(rows, shared_expert_gate[layer], EXPERT_WIDTH, gate, shared_expert_up[layer], EXPERT_WIDTH, up, stream_rows[1],
        expert_mixer[layer], expert_mixer_scale[layer], expert_mixer_base[layer], expert_split);
    multiply_plain_rows(F16_MATRIX_2, ROW_WIDTH, SMALL_EXPERTS_PER_LAYER, router_matrix[layer], normalized_row, router_scores, rows, 4);
    cut_rows_into_bit_planes(rows, 5, false);
    begin_overlap();
    begin_operation(SMALL_CHOOSE_EXPERTS);
    ATTACH_NUMBERS(0, 0, 0, rows);
    ATTACH(1, router_scores, router_bias[layer], router_probabilities, chosen_experts, chosen_weights, position_of_row, router_mailbox);
    execute_groups(rows, 1, 1, SMALL_EXPERTS_PER_LAYER, 1);
    apply_shared_gate(layer, rows, gate, up, product, half_precision_row, false);
    begin_overlap();
    multiply_rows(OWN_MATRIX_2, EXPERT_WIDTH, ROW_WIDTH, shared_expert_down[layer], half_precision_row, combined_row, rows, 4, 1);
    begin_operation(SMALL_EXPERT_GATES);
    ATTACH(0, small_gate_addresses[which], small_up_addresses[which], chosen_experts, chosen_weights, bit_planes_a, bit_planes_b, NOWHERE, expert_middle);
    attach_scratch(1280);
    execute_groups(EXPERT_WIDTH / 32, 1, uses, 32, 5);
    end_overlap();
    begin_operation(CUT_MIDDLE_INTO_PLANES);
    ATTACH_NUMBERS(0, 5);
    ATTACH(1, expert_middle, bit_planes_a, bit_planes_b, ascending_numbers);
    execute_threads(EXPERT_WIDTH, uses, 128);
    begin_operation(SMALL_EXPERTS_DOWN);
    ATTACH(0, small_down_addresses[which], chosen_experts, bit_planes_a, bit_planes_b, expert_outputs);
    execute_groups(ROW_WIDTH / 128, uses, 1, 32, 4);
    begin_operation(ADD_SMALL_EXPERTS);
    ATTACH(0, expert_outputs, combined_row, layer_output);
    execute_threads(ROW_WIDTH, rows, 256);
}

/* The certain token at this position, and behind it tokens nobody knows yet. */
static void append_small_model_operations(int position, uint32_t rows)
{
    teach_small_model_new_tokens(position);
    evaluated_part_count = evaluated_row_count = 0;
    add_rows_of_conversation(position, (int)rows);
    for (int row = 0; row < rows; row++)
        insert_token_vector((float *)cpu_address(stream_rows[0]) + (size_t)row * STREAMS_WIDTH, row ? UNKNOWN_TOKEN : text_tokens[position]);
    for (int layer = LAYERS; layer < ALL_LAYERS; layer++) {
        append_first_half(layer, rows);
        append_small_experts(layer, rows);
        if (layer == LAYERS)
            send_gpu_task();
    }
    distribute_to_streams(rows, stream_rows[1], expert_split, stream_rows[0]);
    combine_streams(stream_rows[0], expert_split, 24, rows);
    normalize_rows(NORMALIZE, combined_row, ROW_WIDTH, small_final_norm, normalized_row, NOWHERE, rows);
    begin_operation(SMALL_VOCABULARY);
    ATTACH_NUMBERS(0, (uint32_t)small_vocabulary_size);
    ATTACH(1, (GpuLocation){model_files[FIRST_LOOK].b, 0}, normalized_row, small_token_scores, small_vocabulary_list);
    execute_groups((small_vocabulary_size + 127) / 128, 1, 1, 32, 4);
}

/* ======== CHOOSING A TOKEN ======== */

static float random_fraction(void)
{
    random_state ^= random_state << 13;
    random_state ^= random_state >> 7;
    random_state ^= random_state << 17;
    return (float)(random_state >> 40) / 16777216.0f;
}

static void insert_by_score(TokenChoice *choice, int limit, int32_t token, float score)
{
    int i = choice->n < limit ? choice->n++ : limit - 1;
    for (; i && choice->p[i - 1] < score; i--) {
        choice->p[i] = choice->p[i - 1];
        choice->id[i] = choice->id[i - 1];
    }
    choice->p[i] = score;
    choice->id[i] = token;
}

/* Scores, the best first, become probabilities, and what top_k, min_p and top_p exclude is cut off. top_p is a share
   of the sum over the whole vocabulary where that is known, otherwise of the sum over this choice. */
static void convert_scores_to_probabilities(TokenChoice *choice, double vocabulary_sum)
{
    const int count = top_k > 0 && top_k < choice->n ? top_k : choice->n;
    const float best = choice->p[0];
    float plain_sum = 0;
    double all = 0, sum = 0;
    for (int i = 0; i < choice->n; i++)
        plain_sum += expf(choice->p[i] - best);
    choice->most = 1 / plain_sum;
    for (int i = 0; i < count; i++)
        all += choice->p[i] = expf((choice->p[i] - best) / temperature);
    choice->n = 0;
    while (choice->n < count && (!choice->n || choice->p[choice->n] >= min_p)) {
        sum += choice->p[choice->n++];
        if (top_p < 1 && sum >= top_p * (vocabulary_sum > 0 ? vocabulary_sum : all))
            break;
    }
    for (int i = 0; i < choice->n; i++)
        choice->p[i] = (float)(choice->p[i] / sum);
}

/* Without a limit that keeps the choice small. Four passes over the bytes of the scores; equal ones stay in order. */
static void sort_entire_vocabulary(const float *scores, TokenChoice *choice)
{
    unsigned count[4][256] = {0};
    for (int token = 0; token < VOCABULARY_SIZE; token++) {
        uint32_t bits = scores[token] == 0 ? 0 : float_as_bits(scores[token]);
        bits ^= bits >> 31 ? 0 : 0x7fffffffu;   /* the highest score gets the lowest key */
        sorting_keys[token] = bits;
        choice->id[token] = token;
        for (int byte = 0; byte < 4; byte++)
            count[byte][bits >> 8 * byte & 255]++;
    }
    for (int byte = 0; byte < 4; byte++) {
        const int *from = byte & 1 ? sorted_tokens : choice->id;
        int *to = byte & 1 ? choice->id : sorted_tokens;
        for (unsigned key = 0, before = 0, here; key < 256; key++, before += here) {
            here = count[byte][key];
            count[byte][key] = before;
        }
        for (int i = 0; i < VOCABULARY_SIZE; i++)
            to[count[byte][sorting_keys[from[i]] >> 8 * byte & 255]++] = from[i];
    }
    choice->n = top_k > 0 && top_k < VOCABULARY_SIZE ? top_k : VOCABULARY_SIZE;
    for (int i = 0; i < choice->n; i++)
        choice->p[i] = scores[choice->id[i]];
    convert_scores_to_probabilities(choice, 0);
}

static void select_probable_tokens(const float *scores, TokenChoice *choice)
{
    float best;
    vDSP_Length best_token;
    vDSP_maxvi(scores, 1, &best, &best_token, VOCABULARY_SIZE);
    if (temperature <= 0) {
        choice->id[0] = (int32_t)best_token;
        choice->p[0] = choice->most = 1;
        choice->n = 1;
        return;
    }
    if (min_p <= 0 || (top_p < 1 && top_k > 0)) {
        sort_entire_vocabulary(scores, choice);
        return;
    }
    double vocabulary_sum = 0;
    if (top_p < 1) {
        const int count = VOCABULARY_SIZE;
        for (int token = 0; token < VOCABULARY_SIZE; token++)
            choice->p[token] = (scores[token] - best) / temperature;
        vvexpf(choice->p, choice->p, &count);
        for (int token = 0; token < VOCABULARY_SIZE; token++)
            vocabulary_sum += choice->p[token];
    }
    const float lowest = best + temperature * logf(min_p) - 1e-3f;
    choice->n = 0;
    for (int block = 0; block < VOCABULARY_SIZE; block += 64) {
        float highest;
        vDSP_maxv(scores + block, 1, &highest, 64);
        for (int token = block; highest >= lowest && token < block + 64; token++) {
            if (scores[token] < lowest)
                continue;
            if (choice->n == CHOICE_LIMIT) {
                sort_entire_vocabulary(scores, choice);
                return;
            }
            insert_by_score(choice, CHOICE_LIMIT, token, scores[token]);
        }
    }
    convert_scores_to_probabilities(choice, vocabulary_sum);
}

static int choose_token(const TokenChoice *choice)
{
    float left = random_fraction();
    for (int i = 0; i < choice->n; i++)
        if ((left -= choice->p[i]) <= 0)
            return choice->id[i];
    return choice->id[choice->n - 1];
}

/* Whether a token says the end of the one before it once more in a way no text is ever cut into tokens. The model has
   never seen such a pair. */
static bool repeats_end_of_token(int before, int token)
{
    const uint32_t length_before = token_length[before], length = token_length[token];
    if (!length || length > length_before || length_before > 512 ||
        memcmp(token_text[before] + length_before - length, token_text[token], length) || memmem(token_text[token], length, "｜", 3))
        return false;
    const size_t first = write_token_bytes(before, joined_letters), second = write_token_bytes(token, joined_letters + first);
    bool has_blank = false, has_sign = false, has_foreign_letter = false;
    for (size_t i = 0; i < first + second; i++) {
        const uint8_t letter = (uint8_t)joined_letters[i];
        has_foreign_letter |= letter >= 128;
        has_sign |= letter < 128 && !isalnum(letter);
        has_blank |= i >= first && isspace(letter);
    }
    if (has_blank || (has_foreign_letter && has_sign))
        return false;
    joined_tokens.len = 0;
    append_text_as_tokens(joined_letters, first + second, &joined_tokens);
    return joined_tokens.len != 2 || joined_tokens.v[0] != before || joined_tokens.v[1] != token;
}

static const float *exclude_token(const float *scores, int token)
{
    if (scores != adjusted_scores)
        memcpy(adjusted_scores, scores, sizeof adjusted_scores);
    adjusted_scores[token] = -1e30f;
    return adjusted_scores;
}

static const float *select_tokens_without_echo(const float *scores, int before, TokenChoice *choice)
{
    for (bool has_echo = true; has_echo;) {
        has_echo = false;
        select_probable_tokens(scores, choice);
        for (int i = 0; before >= 0 && i < choice->n; i++)
            if (repeats_end_of_token(before, choice->id[i])) {
                scores = exclude_token(scores, choice->id[i]);
                has_echo = true;
            }
    }
    return scores;
}

/* A token was refused: the next one is drawn from what the large model gives more than the small one did, so that in
   the end every token comes as often as the large model says. */
static int choose_from_remaining_probability(const TokenChoice *large, const TokenChoice *small)
{
    float sum = 0;
    int last = large->id[0];
    for (int i = 0; i < large->n; i++)
        remaining_probability[large->id[i]] = large->p[i];
    for (int i = 0; small && i < small->n; i++)
        remaining_probability[small->id[i]] -= small->p[i];
    for (int i = 0; i < large->n; i++)
        if (remaining_probability[large->id[i]] > 0) {
            last = large->id[i];
            sum += remaining_probability[last];
        }
    if (!(sum > 0))
        return last;
    float left = random_fraction() * sum;
    for (int i = 0; i < large->n; i++) {
        const float probability = remaining_probability[large->id[i]];
        if (probability > 0 && (left -= probability) <= 0)
            return large->id[i];
    }
    return last;
}

/* Tokens of a thought: every probability of the large model may move towards the small one's by a factor of at most
   adjustment_limit. That lets more predictions stand: at 1.5 it costs .0032 nats a token from the original and saves .8 ms; the step to 2 would cost .0068
   more for .45 ms. The end of the thought keeps its own chance: how long a
   thought gets is not for the small model to say. */
static const TokenChoice *adjust_towards_small_model(const TokenChoice *large, const TokenChoice *small)
{
    float low = 1 / adjustment_limit, high = 1, sum = 0;
    if (large->n > 4096)
        return large;
    for (int i = 0; i < large->n; i++) {
        small_probabilities[i] = 0;
        for (int j = 0; j < small->n; j++)
            if (small->id[j] == large->id[i])
                small_probabilities[i] = small->p[j];
    }
    for (int step = 0; step <= 20; step++) {   /* the scale at which they sum to one */
        const float scale = step == 20 ? high : (low + high) / 2;
        sum = 0;
        for (int i = 0; i < large->n; i++) {
            const float least = scale * large->p[i], most = scale * adjustment_limit * large->p[i];
            sum += adjusted_probabilities[i] = large->id[i] == THOUGHT ? large->p[i] : fminf(fmaxf(small_probabilities[i], least), most);
        }
        *(sum < 1 ? &low : &high) = scale;
    }
    for (int i = 0; i < large->n; i++)
        adjusted_probabilities[i] /= sum;
    adjusted_choice = *large;
    adjusted_choice.p = adjusted_probabilities;
    return &adjusted_choice;
}

/* ---- predictions of the small model */

/* How well a token follows another one: 256 numbers of each, 32 with one scale. */
static float compute_pair_affinity(const uint8_t *left, const uint8_t *right)
{
    float affinity = 0;
    for (int group = 0; group < 8; group++, left += 34, right += 34) {
        const int8_t *a = (const int8_t *)left + 2, *b = (const int8_t *)right + 2;
        int32_t sum = 0;
        for (int i = 0; i < 32; i++)
            sum += a[i] * b[i];
        affinity += (float)*(const __fp16 *)left * (float)*(const __fp16 *)right * (float)sum;
    }
    return affinity;
}

/* A row in eight bits, 32 numbers with one scale; even and odd ones apart, as the four-bit matrix has them. */
static void compress_hidden_row(const float *row)
{
    for (int group = 0; group < ROW_WIDTH / 32; group++, row += 32) {
        float peak = 0;
        for (int i = 0; i < 32; i++)
            peak = fmaxf(peak, fabsf(row[i]));
        const float scale = peak > 0 ? 127 / peak : 0;
        hidden_scales[group] = peak / 127;
        for (int i = 0; i < 16; i++) {
            hidden_even[group][i] = (int8_t)lrintf(row[2 * i] * scale);
            hidden_odd[group][i] = (int8_t)lrintf(row[2 * i + 1] * scale);
        }
    }
}

/* The score that the large model's matrix gives to a token. */
static float compute_exact_score(int token)
{
    const uint8_t *matrix = (const uint8_t *)cpu_address(vocabulary_matrix) + (size_t)token * (ROW_WIDTH / 32 * 17);
    const uint8_t *scales = matrix + ROW_WIDTH / 2;
    const uint8x16_t low = vdupq_n_u8(15), middle = vdupq_n_u8(8);
    float32x4_t score = vdupq_n_f32(0);
    for (int group = 0; group < ROW_WIDTH / 32; group++) {
        const uint8x16_t pairs = vld1q_u8(matrix + 16 * group);
        const int8x16_t even = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(pairs, low), middle));
        const int8x16_t odd = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(pairs, 4), middle));
        const int32x4_t sum = vdotq_s32(vdotq_s32(vdupq_n_s32(0), even, vld1q_s8(hidden_even[group])), odd, vld1q_s8(hidden_odd[group]));
        const uint16_t bits = (uint16_t)((scales[group] & 128) << 8 | (scales[group] & 127) << 7);
        score = vfmaq_n_f32(score, vcvtq_f32_s32(sum), hidden_scales[group] * (4 * (float)*(const __fp16 *)&bits));
    }
    return vaddvq_f32(score);
}

/* A prediction for the token behind this one: from the 64 best of the row and the 256 usual followers, weighed with how
   well they follow it. The best 16 are scored by the large model's matrix. Returns -1 when there is none. */
static int predict_token(int row, int position, TokenChoice *choice)
{
    const int before = text_tokens[position];
    const uint16_t *followers = usual_followers + (size_t)before * FOLLOWERS_PER_TOKEN;
    const float *scores = (const float *)cpu_address(small_token_scores) + (size_t)row * VOCABULARY_SIZE;
    TokenChoice *candidates = &prediction_candidates;
    candidates->n = choice->n = 0;
    for (int i = 0; i < small_vocabulary_size; i++) {
        const float score = scores[small_vocabulary[i]];
        if ((candidates->n < 64 || score > candidates->p[63]) && small_vocabulary[i] != EOS)
            insert_by_score(candidates, 64, small_vocabulary[i], score);
    }
    for (int i = 0; i < candidates->n; i++)
        small_vocabulary_flags[candidates->id[i]] |= 2;
    for (int i = 0; i < FOLLOWERS_PER_TOKEN; i++) {
        const int token = followers[i] < USUAL_VOCABULARY_SIZE ? small_vocabulary[followers[i]] : EOS;
        if (token == EOS || small_vocabulary_flags[token] & 2)
            continue;
        small_vocabulary_flags[token] |= 2;
        candidates->id[candidates->n] = token;
        candidates->p[candidates->n++] = scores[token];
    }
    for (int i = 0; i < candidates->n; i++) {
        const int token = candidates->id[i];
        const float score = candidates->p[i] + compute_pair_affinity(pair_vectors_left + 272ull * (uint32_t)before,
            pair_vectors_right + 272ull * (uint32_t)token);
        small_vocabulary_flags[token] &= ~2u;
        if (choice->n < 64 || score > choice->p[63])
            insert_by_score(choice, 64, token, score);
    }
    if (!choice->n)
        return -1;
    compress_hidden_row((const float *)cpu_address(normalized_row) + (size_t)row * ROW_WIDTH);
    const int count = choice->n;
    choice->n = 0;
    for (int i = 0; i < count; i++) {
        const int token = choice->id[i];
        const float score = choice->p[i];
        insert_by_score(choice, 64, token, i < EXACT_SCORE_COUNT ? compute_exact_score(token) + (score - scores[token]) : score);
    }
    if (temperature > 0) {
        convert_scores_to_probabilities(choice, 0);
        return choose_token(choice);
    }
    float sum = 0;
    for (int i = 0; i < choice->n; i++)
        sum += expf(choice->p[i] - choice->p[0]);
    choice->most = 1 / sum;
    choice->n = 1;
    choice->p[0] = 1;
    return choice->id[0];
}

/* ---- how often predictions are accepted, by the probability they were given: between two bins both count */
static int find_probability_bin(float probability, float *share)
{
    int bin = 1;
    while (bin < 9 && probability > probability_bins[bin])
        bin++;
    *share = (probability - probability_bins[bin - 1]) / (probability_bins[bin] - probability_bins[bin - 1]);
    *share = fminf(1, fmaxf(0, *share));
    return bin;
}

static float estimate_acceptance(int number, float probability)
{
    float share;
    const int bin = find_probability_bin(probability, &share);
    const float (*history)[2] = acceptance_history[current_text_kind == IS_THOUGHT][number];
    return (1 - share) * history[bin - 1][0] / history[bin - 1][1] + share * history[bin][0] / history[bin][1];
}

static void remember_acceptance(int number, float probability, float accepted)
{
    float share;
    const int bin = find_probability_bin(probability, &share);
    for (int i = 0; i < 2; i++) {
        float *history = acceptance_history[current_text_kind == IS_THOUGHT][number][bin - 1 + i];
        const float weight = i ? share : 1 - share;
        history[0] += weight * accepted;
        history[1] += weight;
        if (history[1] > 400) {   /* what is long past counts less */
            history[0] /= 2;
            history[1] /= 2;
        }
    }
}

/* ======== THE START ======== */

static const char *compile_kernels(const char *path)
{
    NSError *problem = nil;
    NSString *source = [NSString stringWithContentsOfFile:@(path) encoding:NSUTF8StringEncoding error:&problem];
    if (!source)
        return describe_problem("%s is missing", path);
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeFast;
    id<MTLLibrary> library = [gpu_device newLibraryWithSource:source options:options error:&problem];
    if (!library)
        return describe_problem("the kernels do not compile: %s", problem.localizedDescription.UTF8String);
    for (int kernel = 0; kernel < KERNELS; kernel++) {
        id<MTLFunction> function = [library newFunctionWithName:[@(kernel_names[kernel]) lowercaseString]];
        MTLComputePipelineReflection *reflection = nil;
        if (function)
            pipelines[kernel] = [gpu_device newComputePipelineStateWithFunction:function
                                                                        options:MTLPipelineOptionBindingInfo
                                                                     reflection:&reflection
                                                                          error:&problem];
        if (!pipelines[kernel])
            return describe_problem("the kernel %s: %s", kernel_names[kernel],
                problem.localizedDescription.UTF8String ?: "is not there");
    }
    return NULL;
}

static void allocate_work_memory(void)
{
    for (size_t i = 0; i < sizeof work_layout / sizeof *work_layout; i++)
        for (int k = 0; k < work_layout[i].count; k++)
            work_layout[i].first[k] = allocate_gpu_memory(work_layout[i].name, work_layout[i].bytes);
    for (int i = 0; i < PAGE_BUFFERS; i++)
        page_buffers[0][i] = *page_buffer_in_use[i];
    open_units();
    for (int i = 0; i < 257; i++)
        cpu_address(not_first_token)[i] = i > 0;
    for (int i = 0; i < SELECTED_MEMORIES; i++)
        cpu_address(first_512_numbers)[i] = (uint32_t)i;
    for (int i = 0; i < SMALL_EXPERTS_PER_ROW * PREDICTION_LIMIT; i++)
        cpu_address(ascending_numbers)[i] = (uint32_t)i;
    for (int i = 0; i < PAGE_ROWS * STREAMS; i++)
        ((float *)cpu_address(first_split))[i] = i % STREAMS == 0;
}

/* ---- the memory of a conversation. What it knows of its last rows has a buffer of its own. The long memory grows with the text: each part of
   it has addresses for the longest one, and a buffer over as many of them as are used, for Metal holds in memory what a buffer covers. */
static GpuLocation take_room(id<MTLBuffer> buffer, uint64_t *used, uint64_t bytes)
{
    const GpuLocation location = {buffer, *used};
    *used += (bytes + 255) / 256 * 256;
    return location;
}

static bool allocate_conversation(int number)
{
    Conversation *const previous = active_conversation;
    id<MTLBuffer> buffer = nil;
    active_conversation = conversations[number];
    for (int turn = 0; turn < 2; turn++) {   /* how much it needs, then where it lies */
        uint64_t used = 0;
        for (int layer = 0; layer < ALL_LAYERS; layer++)
            recent_keys_values[layer] = take_room(buffer, &used, RING_ROWS * 2048);
        pair_ring = take_room(buffer, &used, 2 * LONG_MEMORIES * PAIR_RING_BYTES);
        small_vocabulary_list = take_room(buffer, &used, VOCABULARY_SIZE * 4);
        if (turn)
            break;
        @autoreleasepool {
            buffer = conversation_buffers[number] = [gpu_device newBufferWithLength:used options:MTLResourceStorageModeShared];
        }
        long_memory_address = mmap(NULL, LONGEST_TEXT * ALL_LONG_MEMORY_BYTES_PER_TOKEN, PROT_READ | PROT_WRITE,
            MAP_ANON | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
        if (!buffer || (void *)long_memory_address == MAP_FAILED) {
            active_conversation = previous;
            return false;
        }
    }
    small_vocabulary = (int *)cpu_address(small_vocabulary_list);
    memcpy(small_vocabulary, usual_vocabulary, sizeof usual_vocabulary);
    for (small_vocabulary_size = 0; small_vocabulary_size < USUAL_VOCABULARY_SIZE; small_vocabulary_size++)
        small_vocabulary_flags[small_vocabulary[small_vocabulary_size]] = 1;
    visible_row_count = RECENT_ROWS;
    pending_exit_position = certain_next_token = -1;
    active_conversation->has_memory = true;
    active_conversation = previous;
    return true;
}

/* Experts leave until so many GiB more fit into the memory and into what the GPU may hold. The GPU's margin is smaller than what
   add_shelf_if_affordable leaves, or a shelf would come and go. */
static void make_room_for(double needed)
{
    observe_memory();
    const double gpu_room = ((double)gpu_device.recommendedMaxWorkingSetSize - (double)gpu_device.currentAllocatedSize) / GIBIBYTE;
    const double lacking = needed + fmax(.5 - compute_spare_memory(), GPU_ROOM_OF_OTHERS_GIB - .25 - gpu_room);
    const int slots = slot_count - (1 + (int)(lacking / SHELF_GIB)) * EXPERTS_PER_SHELF;
    if (needed > 0 && lacking > 0 && slot_count > FEWEST_SLOTS)
        remove_shelves_down_to(slots > FEWEST_SLOTS ? slots : FEWEST_SLOTS);
}

/* The long memory gets room for so many tokens. What stands there stays, what is no longer covered goes back to macOS.
   Returns false when it cannot be: then everything is as before. */
static bool resize_long_memory(int room)
{
    GpuLocation *const parts[LONG_MEMORY_PARTS] = {long_memory_values, long_memory_values + 1, long_memory_values + 2, long_memory_values + 3,
        long_memory_keys, long_memory_keys + 1, long_memory_keys + 2, long_memory_keys + 3, hidden_positions, hidden_positions + 1};
    id<MTLBuffer> resized[LONG_MEMORY_PARTS];
    int number = 0;
    while (conversations[number] != active_conversation)
        number++;
    make_room_for((double)(room - long_memory_room) * (double)ALL_LONG_MEMORY_BYTES_PER_TOKEN / GIBIBYTE);
    forget_finished_gpu_tasks();
    @autoreleasepool {
        uint8_t *address = long_memory_address;
        for (int part = 0; part < LONG_MEMORY_PARTS; address += (size_t)LONGEST_TEXT * (size_t)long_memory_bytes_per_token[part++]) {
            resized[part] = [gpu_device newBufferWithBytesNoCopy:address
                                                          length:(size_t)room * (size_t)long_memory_bytes_per_token[part]
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
            if (!resized[part])
                return false;
        }
        for (int part = 0; part < LONG_MEMORY_PARTS; part++)
            *parts[part] = (GpuLocation){long_memory_buffers[number][part] = resized[part], 0};
    }
    uint8_t *address = long_memory_address;
    for (int part = 0; room < long_memory_room && part < LONG_MEMORY_PARTS; address += (size_t)LONGEST_TEXT * (size_t)long_memory_bytes_per_token[part++])
        mmap(address + (size_t)room * (size_t)long_memory_bytes_per_token[part], (size_t)(long_memory_room - room) * (size_t)long_memory_bytes_per_token[part],
            PROT_READ | PROT_WRITE, MAP_FIXED | MAP_ANON | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
    long_memory_room = room;
    return true;
}

/* As much as the text needs, to the next step. Nothing is copied, so small steps cost nothing; what is not needed yet belongs to the experts. */
static int compute_long_memory_room(int tokens)
{
    return (tokens / LONG_MEMORY_STEP + 1) * LONG_MEMORY_STEP;
}

static bool extend_long_memory(int tokens)
{
    return tokens <= long_memory_room || resize_long_memory(compute_long_memory_room(tokens));
}

static void ensure_long_memory(int tokens)
{
    if (!extend_long_memory(tokens))
        abort_with_message("there is no memory for a text of %d tokens", tokens);
}

/* The text has been summed up, or a new one has begun. */
static void shorten_long_memory(void)
{
    if (compute_long_memory_room(text_length) < long_memory_room)
        resize_long_memory(compute_long_memory_room(text_length));
}

/* ---- numbers of the model that are made smaller, once */

/* Eight bits a number, and a power of two for every 32 of them. */
static void compress_scores_matrix(const float *matrix, int8_t *to)
{
    for (int expert = 0; expert < EXPERTS_PER_LAYER; expert++, to += ROW_WIDTH / 32 * 33)
        for (int group = 0; group < ROW_WIDTH / 32; group++, matrix += 32) {
            float peak = 0;
            for (int i = 0; i < 32; i++)
                peak = fmaxf(peak, fabsf(matrix[i]));
            const int exponent = peak > 0 ? (int)fmaxf(-126, ceilf(log2f(peak / 127))) : 0;
            const float unit = ldexpf(1, exponent);
            for (int i = 0; i < 32; i++)
                to[32 * group + i] = (int8_t)fmaxf(-127, fminf(127, rintf(matrix[i] / unit)));
            to[ROW_WIDTH + group] = (int8_t)exponent;
        }
}

/* A half float as a whole number of 2^-24. */
static uint64_t units_of_half_float(uint32_t bits)
{
    const uint32_t exponent = bits >> 10 & 31, fraction = bits & 1023;
    return exponent ? (uint64_t)(fraction | 1024) << (exponent - 1) : fraction;
}

/* The matrix of the phrases fits without loss into a byte a number: a sign, four bits of exponent, three of fraction,
   and a power of two for every 32 by 32. Returns false if it did not. */
static bool compress_phrase_matrix(const uint16_t *matrix, uint8_t *codes, int8_t *exponents)
{
    enum { INPUTS = PHRASE_INPUTS, OUTPUTS = ROW_WIDTH };
    for (int first_row = 0; first_row < OUTPUTS; first_row += 32)
        for (int first_column = 0; first_column < INPUTS; first_column += 32) {
            uint32_t peak = 0;
            for (int row = first_row; row < first_row + 32; row++)
                for (int column = first_column; column < first_column + 32; column++) {
                    const uint32_t size = matrix[(size_t)row * INPUTS + column] & 32767;
                    peak = size > peak ? size : peak;
                }
            const uint64_t most = units_of_half_float(peak);
            const int highest = most ? 63 - __builtin_clzll(most) : 0;
            const int exponent = most ? highest - 32 + (4 * most > 7ull << highest) : 0;
            exponents[first_row / 32 * (INPUTS / 32) + first_column / 32] = (int8_t)exponent;
            for (int row = first_row; row < first_row + 32; row++)
                for (int column = first_column; column < first_column + 32; column++) {
                    const uint32_t bits = matrix[(size_t)row * INPUTS + column];
                    const uint64_t units = units_of_half_float(bits & 32767);
                    uint32_t code = 0;
                    if (units) {
                        const int top = 63 - __builtin_clzll(units), field = top - exponent - 17;
                        const int shift = field > 0 ? top - 3 : exponent + 15;
                        code = (field > 0 ? 8u * (uint32_t)(field - 1) : 0) + (uint32_t)(shift >= 0 ? units >> shift : units << -shift);
                        if ((shift > 0 && units & ((1ull << shift) - 1)) || !code || code > 126)
                            return false;
                    }
                    codes[(size_t)row * INPUTS + column] = (uint8_t)(bits >> 8 & 128) | (uint8_t)code;
                }
        }
    return true;
}

static const char *prepare_phrases(void)
{
    uint8_t header[80];
    if (pread(phrase_file, header, sizeof header, 0) != sizeof header || memcmp(header, "EIQ4", 4))
        return "engram_iq4nl.bin is not the memory of phrases of this pack";
    for (int table = 0; table < PHRASE_TABLES; table++) {
        uint8_t *compressed = (uint8_t *)cpu_address(compressed_phrase_projection[table]);
        uint64_t offset;
        memcpy(&offset, header + 32 + 32 * table, 8);
        for (int column = 0; column < PHRASE_COLUMNS; column++) {
            phrase_column_offsets[table][column] = offset;
            offset += phrase_primes[table][column] * PHRASE_BYTES;
        }
        if (!compress_phrase_matrix(phrase_projection[table] + (size_t)STREAMS * ROW_WIDTH * PHRASE_INPUTS, compressed, (int8_t *)compressed + PHRASE_MATRIX_BYTES))
            return "the matrix of the phrases does not fit into a byte a number";
        /* the weights that stream and key are normalized with belong to the directions */
        const int layer = table ? 14 : 1;
        const float *stream_weight = (const float *)cpu_address(phrase_query_norm[layer]), *key_weight = (const float *)cpu_address(phrase_key_norm[layer]);
        const __fp16 *directions = (const __fp16 *)(model_files[PHRASE_GATES].at + (size_t)table * PHRASE_GATES_BYTES + PHRASE_NUMBERS * PHRASE_INPUTS * 2);
        for (int i = 0; i < STREAMS * ROW_WIDTH * PHRASE_LOOKS; i++)
            ((__fp16 *)cpu_address(phrase_directions[table]))[i] = (__fp16)((float)directions[i] * stream_weight[i / PHRASE_LOOKS] * key_weight[i / PHRASE_LOOKS]);
    }
    return NULL;
}

/* ---- what tuning has found: norms and routers are corrected here, the dense matrices while they are used */
static void correct_norm(GpuLocation norm, const __fp16 *correction)
{
    float *weight = (float *)cpu_address(norm);
    for (int i = 0; i < ROW_WIDTH; i++)
        weight[i] += (float)correction[i] * fabsf(weight[i]);
}

static const char *prepare_routers(void)
{
    const LayerCorrections *corrections = (const LayerCorrections *)model_files[TAUGHT].at;
    if (model_files[TAUGHT].bytes != LAYERS * sizeof *corrections)
        return describe_problem("%s is not of this pack", model_files[TAUGHT].name);
    for (int layer = 0; layer < LAYERS; layer++, corrections++) {
        uint16_t *half_router = (uint16_t *)cpu_address(router_matrix[layer]);
        correct_norm(attention_norm[layer], corrections->attention_norm);
        correct_norm(expert_norm[layer], corrections->expert_norm);
        for (int expert = 0; expert < EXPERTS_PER_LAYER; expert++) {
            const float *row = router_in_file[layer] + expert * ROW_WIDTH;
            float squares = 0;
            vDSP_svesq(row, 1, &squares, ROW_WIDTH);
            const float unit = (float)corrections->router_unit[expert] * sqrtf(squares / ROW_WIDTH);
            for (int i = 0; i < ROW_WIDTH; i++)
                corrected_router[expert * ROW_WIDTH + i] = row[i] + unit * corrections->router[expert][i];
        }
        if (is_corrected(layer))
            memcpy(cpu_address(correction_vectors[layer]), corrections->directions, sizeof corrections->directions);
        compress_scores_matrix(corrected_router, (int8_t *)cpu_address(compressed_router[layer]));
        for (int i = 0; i < EXPERTS_PER_LAYER * ROW_WIDTH; i++) {   /* pages read it in sixteen bits */
            const uint32_t bits = float_as_bits(corrected_router[i]);
            half_router[i] = (uint16_t)((bits + 0x7fff + (bits >> 16 & 1)) >> 16);
        }
    }
    return NULL;
}

/* ---- maps that predict the experts of a later layer from the row an earlier router sees: a header, and for every
   layer a matrix of bytes, a scale and an offset for each expert. The engine works without them. */
static const void *map_whole_file(const char *name, size_t *size)
{
    char path[1200];
    struct stat facts;
    void *address = MAP_FAILED;
    snprintf(path, sizeof path, "%s/%s", model_folder, name);
    const int file = open(path, O_RDONLY);
    if (file >= 0 && !fstat(file, &facts))
        address = mmap(NULL, *size = (size_t)facts.st_size, PROT_READ, MAP_PRIVATE, file, 0);
    if (file >= 0)
        close(file);
    return address == MAP_FAILED ? NULL : address;
}

static void open_prediction_maps(const char *name, int map)
{
    size_t size;
    const uint32_t *header = map_whole_file(name, &size);
    if (!header)
        return;
    for (uint32_t i = 0; header[0] == PREDICTION_MAP_SIGNATURE && i < header[1]; i++) {
        const uint32_t from = header[2 + 4 * i], to = header[3 + 4 * i];
        const int8_t *matrix = (const int8_t *)header + ((size_t)header[4 + 4 * i] << 12);
        const float *scales = (const float *)(matrix + EXPERTS_PER_LAYER * ROW_WIDTH);
        if (to >= LAYERS || to != from + (uint32_t)prediction_distance[map])
            continue;
        for (int k = 0; k < EXPERTS_PER_LAYER * ROW_WIDTH; k++)
            corrected_router[k] = scales[k / ROW_WIDTH] * (float)matrix[k];
        compress_scores_matrix(corrected_router, (int8_t *)cpu_address(inside(compressed_router[from], (uint64_t)(PREDICTION_MAPS - map) * ROUTER_BYTES)));
        memcpy(prediction_offsets[map][from], scales + EXPERTS_PER_LAYER, EXPERTS_PER_LAYER * 4);
        available_prediction_maps |= 1 << map;
    }
    munmap((void *)header, size);
}

/* ---- the small model */
static const char *read_usual_vocabulary(void)
{
    char path[1200];
    int count = 0;
    snprintf(path, sizeof path, "%s/draft/short_32k.txt", model_folder);
    FILE *file = fopen(path, "r");
    while (file && count < USUAL_VOCABULARY_SIZE && fscanf(file, "%d", &usual_vocabulary[count]) == 1)
        count++;
    if (file)
        fclose(file);
    return count == USUAL_VOCABULARY_SIZE ? NULL : describe_problem("%s is missing or cut short", path);
}

/* bank192.txt has a line for each of its three layers: the experts that are worth their memory. */
static const char *read_small_experts(void)
{
    enum { ONE = 2 * SMALL_GATE_BYTES + SMALL_DOWN_BYTES };
    char path[1200], line[2048];
    uint8_t header[2][60];
    int files[2], total = 0;
    for (int i = 0; i < 2; i++) {
        snprintf(path, sizeof path, "%s/draft/%s", model_folder, small_expert_files[i]);
        files[i] = open(path, O_RDONLY);
        if (files[i] < 0 || pread(files[i], header[i], 60, 0) != 60 || memcmp(header[i], small_expert_signatures[i], 4))
            return describe_problem("%s is missing", path);
    }
    snprintf(path, sizeof path, "%s/draft/bank192.txt", model_folder);
    FILE *list = fopen(path, "r");
    small_expert_buffer = [gpu_device newBufferWithLength:(uint64_t)ONE * SMALL_EXPERT_TOTAL options:MTLResourceStorageModeShared];
    if (!list || !small_expert_buffer)
        return describe_problem(list ? "no memory for the small model" : "%s is missing", path);
    for (int layer = 0; layer < 3; layer++) {
        uint64_t gates, downs;
        bool is_there[SMALL_EXPERTS_PER_LAYER] = {false};
        memcpy(&gates, header[0] + 36 + 8 * layer, 8);
        memcpy(&downs, header[1] + 36 + 8 * layer, 8);
        char *text = fgets(line, sizeof line, list) ? line : "", *end;
        for (uint64_t expert; expert = strtoul(text, &end, 10), end != text && total < SMALL_EXPERT_TOTAL; text = end, total++) {
            uint8_t *to = (uint8_t *)small_expert_buffer.contents + (size_t)total * ONE;
            const uint64_t address = small_expert_buffer.gpuAddress + (uint64_t)total * ONE;
            if (pread(files[0], to, SMALL_GATE_BYTES, (off_t)(gates + expert * SMALL_GATE_BYTES)) != SMALL_GATE_BYTES ||
                pread(files[0], to + SMALL_GATE_BYTES, SMALL_GATE_BYTES,
                    (off_t)(gates + (SMALL_EXPERTS_PER_LAYER + expert) * SMALL_GATE_BYTES)) != SMALL_GATE_BYTES ||
                pread(files[1], to + 2 * SMALL_GATE_BYTES, SMALL_DOWN_BYTES, (off_t)(downs + expert * SMALL_DOWN_BYTES)) != SMALL_DOWN_BYTES)
                return "the small model cannot be read";
            is_there[expert] = true;
            ((uint64_t *)cpu_address(small_gate_addresses[layer]))[expert] = address;
            ((uint64_t *)cpu_address(small_up_addresses[layer]))[expert] = address + SMALL_GATE_BYTES;
            ((uint64_t *)cpu_address(small_down_addresses[layer]))[expert] = address + 2 * SMALL_GATE_BYTES;
        }
        for (int expert = 0; expert < SMALL_EXPERTS_PER_LAYER; expert++)
            if (!is_there[expert])   /* the router never names it */
                ((float *)cpu_address(router_bias[LAYERS + layer]))[expert] = -1e30f;
    }
    fclose(list);
    close(files[0]);
    close(files[1]);
    [(id<MTLResidencySet>)resident_buffers addAllocation:small_expert_buffer];
    [(id<MTLResidencySet>)resident_buffers commit];
    return NULL;
}

/* The large model has these matrices in sixteen bits. */
static void convert_matrix_to_halves(GpuLocation matrix, int numbers)
{
    const float *from = (const float *)cpu_address(matrix);
    __fp16 *to = (__fp16 *)cpu_address(matrix);
    for (int i = 0; i < numbers; i++)
        to[i] = (__fp16)from[i];
}

static void prepare_small_model(void)
{
    for (int layer = LAYERS; layer < ALL_LAYERS; layer++) {
        convert_matrix_to_halves(attention_mixer[layer], 24 * STREAMS_WIDTH);
        convert_matrix_to_halves(expert_mixer[layer], 24 * STREAMS_WIDTH);
        convert_matrix_to_halves(router_matrix[layer], SMALL_EXPERTS_PER_LAYER * ROW_WIDTH);
    }
    for (int i = 0; i < PREDICTION_LIMIT; i++)
        small_model_choices[i] = (TokenChoice){small_choice_tokens[i], small_choice_probabilities[i]};
    for (int kind = 0; kind < 2; kind++)
        for (int number = 0; number < PREDICTION_LIMIT; number++)
            for (int bin = 0; bin < 10; bin++) {
                acceptance_history[kind][number][bin][0] = 100 * initial_acceptance[kind][number][bin];
                acceptance_history[kind][number][bin][1] = 100;
            }
    usual_followers = (const uint16_t *)(model_files[FOLLOWERS].at + 24);
    pair_vectors_left = model_files[PAIRS].at + 599949312;
    pair_vectors_right = model_files[PAIRS].at + 635125760;
}

/* ---- the experts */

/* The usual demand was counted on sessions of the agent, the cost of an absence on their texts. */
static const char *read_expert_numbers(const char *name, float *numbers)
{
    char path[1200];
    snprintf(path, sizeof path, "%s/%s", model_folder, name);
    FILE *file = fopen(path, "rb");
    const size_t count = file ? fread(numbers, 4, EXPERT_TOTAL, file) : 0;
    if (file)
        fclose(file);
    return count == EXPERT_TOTAL ? NULL : describe_problem("%s is missing or cut short", path);
}

static void rank_experts(void)
{
    for (int expert = 0; expert < EXPERT_TOTAL; expert++)
        experts_by_rank[expert] = (uint16_t)expert;
    qsort_b(experts_by_rank, EXPERT_TOTAL, 2, ^(const void *a, const void *b) {
        const float first = usual_demand[*(const uint16_t *)a], second = usual_demand[*(const uint16_t *)b];
        return first < second ? 1 : first > second ? -1 : 0;
    });
    for (int rank = 0; rank < EXPERT_TOTAL; rank++)
        rank_of_expert[experts_by_rank[rank]] = (uint16_t)rank;
    for (int age = 0; age < 256; age++)
        demand_decay[age] = expf(-(float)age / 30);
}

/* A shelf in shared memory is worth something only with the files it was filled from. */
static void open_shared_shelves(void)
{
    uint64_t fingerprint = sizeof *shared_shelves;
    shared_shelves = open_shared_memory(SHELF_TOTAL, sizeof *shared_shelves);
    if (!shared_shelves)
        return;
    for (int layer = 0; layer < LAYERS; layer++) {
        struct stat facts;
        if (!fstat(expert_files[layer], &facts))
            fingerprint = fingerprint * 1099511628211ull + (uint64_t)facts.st_size * 31 + (uint64_t)facts.st_mtime;
    }
    if (shared_shelves->files_fingerprint != fingerprint)
        memset(shared_shelves->expert_in_slot, -1, sizeof shared_shelves->expert_in_slot);
    shared_shelves->files_fingerprint = fingerprint;
    appoint_caretaker();
}

/* As many shelves as this Mac can spare now; the others come while the engine works. */
static const char *open_expert_shelves(int wanted_slots)
{
    const double other_needs = (double)(work_size + conversation_buffers[0].length) / GIBIBYTE + 7;
    int affordable = 0;
    if (!keep_shelves_after_exit)
        delete_shared_memory();
    for (int quarter_second = 0; quarter_second < 48; quarter_second++) {   /* an engine that has just ended */
        const double already_ours = keep_shelves_after_exit ? compute_shared_memory_size() : 0;
        affordable = compute_affordable_slots(other_needs - already_ours);
        if (affordable >= FEWEST_SLOTS)
            break;
        usleep(250000);
    }
    if (affordable < FEWEST_SLOTS) {
        fprintf(stderr, "Not enough free memory: %d experts fit, %d are the least. Close other programs first.\n",
            affordable, FEWEST_SLOTS);
        _exit(77);
    }
    slot_limit = (wanted_slots < EXPERT_TOTAL ? wanted_slots : EXPERT_TOTAL) / EXPERTS_PER_SHELF * EXPERTS_PER_SHELF;

    MTLResidencySetDescriptor *description = [MTLResidencySetDescriptor new];
    description.initialCapacity = SHELF_TOTAL;
    resident_buffers = [gpu_device newResidencySetWithDescriptor:description error:nil];
    memset(slot_of_expert, -1, sizeof slot_of_expert);
    memset(expert_in_slot, -1, sizeof expert_in_slot);
    for (int i = 0; i < DELIVERY_TOTAL; i++)
        delivery_order[i] = i;
    if (keep_shelves_after_exit)
        open_shared_shelves();
    while (slot_count + EXPERTS_PER_SHELF <= affordable && slot_count < slot_limit && slot_count < SLOTS_AT_START)
        if (!add_shelf())
            return "no memory for the experts";
    [(id<MTLResidencySet>)resident_buffers requestResidency];
    [gpu_task_queue addResidencySet:resident_buffers];
    ticket_number = 1;
    current_layer = LAYERS;
    return NULL;
}

/* ---- everything together */
static void prepare_program(void)
{
    thread_time_constraint_policy_data_t punctual = {24000, 12000, 24000, true};
    ds4_at_the_end(unblock_gpu);
    /* macOS wakes it to the tenth of a millisecond */
    thread_policy_set(pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY, (thread_policy_t)&punctual,
        THREAD_TIME_CONSTRAINT_POLICY_COUNT);
    ds4_spare = maintain_shelves_while_idle;
}

static const char *initialize_engine(const char *model, const char *kernels, int wanted_slots)
{
    const char *problem;
    size_t size;
    forbid_second_engine();
    if ((problem = open_model_files(model)) || (problem = compile_kernels(kernels)) || (problem = read_usual_vocabulary()) ||
        (problem = read_expert_numbers("taught/habit.f32", usual_demand)) || (problem = read_expert_numbers("name_price4.f32", absence_cost)))
        return problem;
    rank_experts();
    describe_tokens();
    memcpy(early_layer_speeds, early_speed_bits, sizeof early_layer_speeds);
    memcpy(later_layer_speeds, later_speed_bits, sizeof later_layer_speeds);
    allocate_work_memory();
    if (!allocate_conversation(0))
        return "no memory for a conversation";
    if ((problem = open_expert_shelves(wanted_slots)) || (problem = prepare_phrases()) || (problem = prepare_routers()) ||
        (problem = read_small_experts()))
        return problem;
    prepare_small_model();
    open_prediction_maps("dense/sight_4.bin", 0);
    open_prediction_maps("dense/sight_2.bin", 1);
    first_layers_table = map_whole_file("dense/sight_first.bin", &size);
    if (first_layers_table && size != VOCABULARY_SIZE * 72)
        first_layers_table = NULL;
    work_buffer = [gpu_device newBufferWithBytesNoCopy:work_address
                                                length:(work_size + 16383) / 16384 * 16384
                                               options:MTLResourceStorageModeShared
                                           deallocator:nil];
    if (!work_buffer)
        return "no memory for the work of the GPU";
    begin_gpu_task();
    prepare_program();
    return NULL;
}

/* ======== REPETITION ========

   A model that goes in circles reads its own tokens as fresh evidence: every copy in the context makes the next one more
   probable, and the probability to stop fades from .6 to .03 a lap. Two rules work on that, and neither forbids anything.

   (1) Equal laps count as one witness. Where the text goes round, that is, where at least three quarters of what stands
       between a token and the place it repeats are repetitions too, the older places leave the long memory, and a row
       inside such a lap sees this lap alone. Only what the model has written itself in this answer can leave, never what
       it has read.
   (2) A repetition never makes leaving it less probable than it was when it began. Every repeated token knows the place
       it repeats. A text that has gone round k times is left with the probability 1 - (1 - u)^k, where u is the largest
       doubt the model has had at that place. What somebody has asked for costs it no doubt from the second time on, and
       is left alone. */

static uint32_t hash_last_16_tokens(int position)
{
    uint32_t hash = 2166136261u;
    for (int i = position - 15; i <= position; i++)
        hash = (hash ^ (uint32_t)text_tokens[i]) * 16777619u;
    return hash >> 14;
}

/* How much all other tokens weigh when this one weighs 1. */
static double compute_weight_of_other_tokens(const float *scores, int token)
{
    const float offset = -scores[token];
    const int count = VOCABULARY_SIZE;
    float sum = 0;
    vDSP_vsadd(scores, 1, &offset, relative_weights, 1, VOCABULARY_SIZE);
    vvexpf(relative_weights, relative_weights, &count);
    relative_weights[token] = 0;
    vDSP_sve(relative_weights, 1, &sum, VOCABULARY_SIZE);
    return sum;
}

/* ---- places that have left the long memory: of layer 20 (0), and of the layers that make one place of two rows (1) */
static void hide_memory(int list, int place, int because_of)
{
    cpu_address(hidden_positions[list])[hidden_position_count[list]] = (uint32_t)place;
    hidden_because_of[list][hidden_position_count[list]++] = because_of;
}

/* The tokens from here on are taken back. */
static void reveal_hidden_memories(int position)
{
    for (int list = 0; list < 2; list++)
        while (hidden_position_count[list] && hidden_because_of[list][hidden_position_count[list] - 1] >= position) {
            hidden_position_count[list]--;
            if (list == 0)
                token_flags[cpu_address(hidden_positions[0])[hidden_position_count[0]]] &= ~IS_HIDDEN;
        }
}

/* ---- laps of at most four different tokens: how probable leaving was at the same token of an earlier lap */
static double remember_exit_probability(int position, int start, double probability, bool is_certain)
{
    const int before = text_tokens[position - 1];
    int lap = 0;
    while (lap < 4 && !(short_laps[lap].start == start && short_laps[lap].last == before))
        lap++;
    if (lap < 4)
        probability = fmax(probability, short_laps[lap].leave);
    if (is_certain) {   /* a token that is only drawn may still be cut off */
        if (lap == 4)
            lap = short_lap_count++ % 4;
        short_laps[lap] = (typeof(short_laps[0])){start, before, probability};
    }
    return probability;
}

/* ---- every token of the text: what it repeats, and what it has cost */

/* The last five different tokens in front of the next one, the newest first; position + 1. */
static void remember_recent_tokens(int position)
{
    int *recent = recent_positions[position % 64], count = 1;
    const int *before = recent_positions[(position + 63) % 64];
    recent[0] = position + 1;
    for (int i = 0; position && i < 5 && count < 5 && before[i]; i++)
        if (text_tokens[before[i] - 1] != text_tokens[position])
            recent[count++] = before[i];
    if (count < 5)
        recent[count] = 0;
}

/* The place whose sixteen tokens are the last sixteen of the text; the nearest one, or the one that has been repeated so
   far. Returns -1 when there is none. */
static int find_repeated_place(int position)
{
    int *entry = &newest_end_of_16[hash_last_16_tokens(position)];
    const int place = *entry - 1, next = position > 15 && quoted_from[position - 1] >= 0 ? quoted_from[position - 1] + 1 : -1;
    previous_end_of_16[position % 64] = *entry;
    *entry = position + 1;
    if (place >= 15 && place < position && !memcmp(text_tokens + place - 15, text_tokens + position - 15, 64))
        return place;
    return next >= 0 && text_tokens[next] == text_tokens[position] ? next : -1;
}

/* A repetition that nobody has asked for. If most of what lies between the two places is a repetition as well, the text goes
   round, and the older places leave the long memory. */
static void hide_repeated_places(int position, int place)
{
    const int distance = position - place, new_tokens = new_token_count[position + 1] - new_token_count[place + 1];
    if (!repetition_rule_active || 4 * new_tokens > distance)
        return;
    for (int i = place; i >= uninterrupted_since && !(token_flags[i] & IS_HIDDEN); i = quoted_from[i]) {
        token_flags[i] |= IS_HIDDEN;
        hide_memory(0, i, position);
        if (token_flags[i ^ 1] & IS_HIDDEN)
            hide_memory(1, i / 2, position);
    }
}

static void judge_repetition(int position, int place)
{
    const bool goes_on = place > 15 && text_tokens[place - 16] == text_tokens[position - 16];
    const bool is_same_place = position > 15 && quoted_from[position - 1] >= 0 && quoted_from[position - 1] + 1 == place;
    const int distance = position - place, lap = distance > 16 ? distance : 16;
    const uint8_t flags = token_flags[place] | (goes_on ? token_flags[position - 1] : 0);
    const int farthest = position - (lap > 32 ? 2 * lap : 64);   /* nobody asks for more than two laps, or than 64 tokens */
    int start = position - 15;
    is_easily_forgotten[position % 64] = false;
    if (goes_on && is_same_place && quotation_start[position - 1] < position)
        start = quotation_start[position - 1];
    else
        while (start > distance && start > farthest && text_tokens[start - 1] == text_tokens[start - 1 - distance])
            start--;
    quotation_start[position] = start;
    quoted_from[position] = place;
    for (int i = position - 15; i <= position; i++) {
        if (quoted_from[i] < 0 && i >= distance)
            quoted_from[i] = i - distance;
        new_token_count[i + 1] = new_token_count[i] + (quoted_from[i] < 0);
    }
    if (uninterrupted_since > position)   /* it has read this, which costs nothing and does not mean that it was asked to */
        return;
    if (flags & IS_WANTED_REPETITION) {
        token_flags[position] = IS_WANTED_REPETITION;
        return;
    }
    const int length = position + 1 - start;
    const double cost = total_cost_before[position + 1] - total_cost_before[length == 2 * lap ? start + distance : position - 15];
    if (length == 2 * lap && cost < .02) {
        reveal_hidden_memories(start);
        for (int i = start; i < position; i++)
            token_flags[i] = 0;
        token_flags[position] = IS_WANTED_REPETITION;
        return;
    }
    if (length != 2 * lap && cost <= .05 && !(flags & IS_UNWANTED_REPETITION))
        return;
    token_flags[position] = IS_UNWANTED_REPETITION;
    hide_repeated_places(position, place);
}

/* exit_probability and token_evidence of this position are set. */
static void memorize_token(int position, float cost)
{
    const int token = text_tokens[position], lap_start = (int)(token_evidence[position] & 0x7fffffffu) - 1;
    remember_recent_tokens(position);
    previous_token_position[position % 64] = newest_position_of_token[token];
    newest_position_of_token[token] = position + 1;
    is_easily_forgotten[position % 64] = exit_probability[position] >= 0 && lap_start < 0;
    if (exit_probability[position] < 0)
        uninterrupted_since = position + 1;
    if (lap_start >= 0)
        remember_exit_probability(position, lap_start, exit_probability[position], true);
    token_cost[position] = cost;
    total_cost_before[position + 1] = total_cost_before[position] + cost;
    token_flags[position] = 0;
    quoted_from[position] = -1;
    quotation_start[position] = position + 1;
    new_token_count[position + 1] = new_token_count[position] + 1;
    const int place = position < 15 ? -1 : find_repeated_place(position);
    if (place >= 0)
        judge_repetition(position, place);
}

/* The token at this position stands: it was drawn from these scores, or it was read (NULL). */
static void memorize_generated_token(int position, const float *scores)
{
    const int token = text_tokens[position], newest = newest_position_of_token[token];
    const bool is_drawn = scores != NULL, is_exit = is_drawn && pending_exit_position == position;
    float cost = 0;
    if (is_drawn && newest && (newest > uninterrupted_since || position + 1 - newest < 2048)) {
        const double others = compute_weight_of_other_tokens(scores, token);
        cost = others < 1e13 ? (float)log1p(others) : 30;
    }
    token_evidence[position] = is_exit ? (uint32_t)pending_exit_start + 1 : 0;
    exit_probability[position] = is_exit ? pending_exit_probability : is_drawn ? 0 : -1;
    pending_exit_position = -1;
    memorize_token(position, cost);
}

/* ---- tokens are taken back */
static void declare_lap_repeated(int last, int length)
{
    for (int i = last; i > last - length && i > 0 && !(token_flags[i] & IS_REPEATED_LAP); i--)
        token_flags[i] |= IS_REPEATED_LAP;
}

static void see_everything_again(void)
{
    lap_length = 0;
    list_exit_probability = 0;
    visible_row_count = RECENT_ROWS;
}

static void rebuild_token_memory(int length)
{
    if (!length || length < own_text_start)
        rebuild_listings(length);
    remove_small_model_tokens(length);
    see_everything_again();
    pending_exit_position = -1;
    uninterrupted_since = short_lap_count = 0;
    hidden_position_count[0] = hidden_position_count[1] = 0;
    memset(short_laps, 0, sizeof short_laps);
    memset(newest_end_of_16, 0, sizeof newest_end_of_16);
    memset(newest_position_of_token, 0, sizeof newest_position_of_token);
    if (own_text_start > length)
        own_text_start = length;
    for (int i = 0; i < length; i++) {
        memorize_token(i, token_cost[i]);
        if (token_evidence[i] >> 31)
            declare_lap_repeated(i, i - quoted_from[i]);
    }
}

/* Of a text that ended at 'end' only 'length' tokens stay. A few of the last ones go without a look at all others. */
static void forget_tokens(int end, int length)
{
    bool is_easy = end - length <= 48 && length > 16 && length >= own_text_start;
    for (int i = length; i < end; i++)
        is_easy = is_easy && is_easily_forgotten[i % 64];
    if (!is_easy) {
        rebuild_token_memory(length);
        return;
    }
    for (int i = end - 1; i >= length; i--) {
        newest_position_of_token[text_tokens[i]] = previous_token_position[i % 64];
        newest_end_of_16[hash_last_16_tokens(i)] = previous_end_of_16[i % 64];
    }
    remove_small_model_tokens(length);
    see_everything_again();
    pending_exit_position = -1;
}

/* ---- before every round: does the text go round? */

/* Where the line ends, or begins, that contains the token before 'end'. Returns -1 when it is longer than 64 tokens. */
static int find_start_of_line(int end)
{
    int start = end;
    while (start > 1 && end - start <= 64 && !token_ends_line[text_tokens[start - 1]])
        start--;
    return end - start > 64 ? -1 : start;
}

static bool is_similar_line(int a, int b, int end)   /* the lines a..b and b..end */
{
    const int length_a = b - a, length_b = end - b;
    int common = 0;
    for (int i = a; i < b; i++)
        for (int j = b; j < end; j++)
            if (text_tokens[i] == text_tokens[j]) {
                common++;
                break;
            }
    return text_tokens[a] == text_tokens[b] && 2 * common >= (length_a > length_b ? length_a : length_b);
}

/* A list whose lines differ in little and cost nothing any more. Its end keeps the probability it had at its first lines. */
static void detect_endless_list(int last)
{
    const int length = last + 1, line = find_start_of_line(length);
    int lines = 0;
    if (length < 192 || line < 0 || total_cost_before[length] - total_cost_before[length - 128] >= .1)
        return;
    for (int end = line; lines < 512;) {
        const int start = end > 1 ? find_start_of_line(end - 1) : -1;
        if (start < 2 || end - start > 64)
            break;
        if (lines && !is_similar_line(start, end, lines > 1 ? line_starts[lines - 2] : line))
            break;
        line_starts[lines++] = end = start;
    }
    if (lines < 6 || (length > line && text_tokens[line] != text_tokens[line_starts[0]]) ||
        (quoted_from[last] >= 0 && quoted_from[last] < line_starts[lines - 1]))
        return;
    const int first = lines > 9 ? lines - 9 : 0, count = lines - 1 - first;
    double doubt = 0;
    for (int i = first; i < lines - 1; i++)
        doubt += fmin(.9, 1 - exp(-token_cost[line_starts[i]]));
    doubt /= count;
    if (doubt < .02)
        return;
    list_exit_probability = fmin(.9, 1 - pow(1 - doubt, lines >= 48 ? 8 : lines / 6));
    list_first_token = text_tokens[line_starts[0]];
}

static void detect_repetition(int last)
{
    see_everything_again();
    if (!repetition_rule_active)
        return;
    detect_endless_list(last);
    const int place = quoted_from[last], distance = last - place, lap = distance > 16 ? distance : 16;
    const uint8_t flags = token_flags[last];
    if (place < 0 || flags & IS_WANTED_REPETITION)
        return;
    if (token_flags[place] & IS_REPEATED_LAP ||
        (flags & IS_UNWANTED_REPETITION && last - quotation_start[last] >= 2 * lap && last + 1 > 2 * distance)) {
        lap_length = distance;
        token_evidence[last] |= 1u << 31;
        declare_lap_repeated(last, distance);
    }
    if (distance >= RECENT_ROWS || last + 1 < lap + distance || !(flags & IS_UNWANTED_REPETITION))
        return;
    const int *tokens = text_tokens + last + 1 - lap;
    if (memcmp(tokens, tokens - distance, 4 * (size_t)lap)) {   /* almost the same lap is enough */
        int repeated = 0;
        for (int i = last > 63 ? last - 63 : 0; i <= last; i++)
            repeated += token_flags[i] & IS_UNWANTED_REPETITION;
        if (repeated < 56)
            return;
    }
    visible_row_count = distance;
}

/* ---- the choice of a token that would only go round once more */
static bool is_one_of(const int *tokens, int count, int token)
{
    for (int i = 0; i < count; i++)
        if (tokens[i] == token)
            return true;
    return false;
}

/* Going round means one of these tokens. All others together get at least this probability; it is only ever raised. */
static void ensure_exit_probability(TokenChoice *choice, const float *scores, const int *tokens, int count, double least)
{
    double inside_sum = 0, outside_sum = 0;
    for (int i = 0; i < choice->n; i++)
        *(is_one_of(tokens, count, choice->id[i]) ? &inside_sum : &outside_sum) += choice->p[i];
    if (outside_sum >= least * (inside_sum + outside_sum))
        return;
    ensured_exit_count++;
    if (outside_sum > 0) {
        for (int i = 0; i < choice->n; i++)
            choice->p[i] *= (float)(is_one_of(tokens, count, choice->id[i]) ? (1 - least) / inside_sum : least / outside_sum);
        return;
    }
    /* Nothing else has a chance: the best others share it. */
    float best = -INFINITY;
    int first = 0;
    for (int i = 0; i < choice->n; i++)
        if (is_one_of(tokens, count, choice->id[i])) {
            choice->id[first] = choice->id[i];
            choice->p[first++] = choice->p[i] * (float)((1 - least) / inside_sum);
        }
    choice->n = first;
    for (int token = 0; token < VOCABULARY_SIZE; token++)
        if (scores[token] > best && !is_one_of(tokens, count, token))
            best = scores[token];
    for (int token = 0; token < VOCABULARY_SIZE && choice->n < VOCABULARY_SIZE; token++)
        if (scores[token] >= best - 1.609f && !is_one_of(tokens, count, token)) {
            choice->id[choice->n] = token;
            outside_sum += choice->p[choice->n++] = expf(scores[token] - best);
        }
    for (int i = first; i < choice->n; i++)
        choice->p[i] *= (float)(least / outside_sum);
}

/* The last at most four different tokens, and where the lap that knows only them began. */
static int find_short_lap(int position, int tokens[4], int *start)
{
    int count = 0;
    *start = position;
    if (position <= own_text_start)
        return 0;
    const int *recent = recent_positions[(position - 1) % 64];
    for (; count < 4 && recent[count] > own_text_start; count++)
        tokens[count] = text_tokens[recent[count] - 1];
    *start = count == 4 && recent[4] > own_text_start ? recent[4] : own_text_start;
    return count;
}

static void avoid_repetition(int position, const float *scores, TokenChoice *choice)
{
    const int likeliest = choice->id[0];
    int tokens[4], lap_start;
    double exit = 0;
    if (temperature <= 0 || !repetition_rule_active)
        return;
    const int count = find_short_lap(position, tokens, &lap_start);
    if (position - lap_start > 23 && is_one_of(tokens, count, likeliest)) {
        const double all = 1 + compute_weight_of_other_tokens(scores, likeliest);
        double staying = 0;
        for (int i = 0; i < count; i++)
            staying += exp(scores[tokens[i]] - scores[likeliest]);
        pending_exit_position = position;
        pending_exit_start = lap_start;
        pending_exit_probability = fmax(0, all - staying) / all;
        exit = remember_exit_probability(position, lap_start, pending_exit_probability, false);
        if (exit > 0)
            ensure_exit_probability(choice, scores, tokens, count, exit);
        return;
    }
    if (lap_length && position > lap_length && text_tokens[position - lap_length] == likeliest) {
        int laps = 0;
        float doubt = 0;
        for (int place = position - lap_length; quoted_from[place] >= 0 && laps < 255; place = quoted_from[place], laps++)
            doubt = fmaxf(doubt, 1 - expf(-token_cost[place]));
        exit = 1 - pow(1 - fmin(.9, doubt), laps < 8 ? laps : 8);
    }
    if (list_exit_probability > exit && likeliest == list_first_token && token_ends_line[text_tokens[position - 1]])
        exit = list_exit_probability;
    if (exit <= 0)
        return;
    const double others = compute_weight_of_other_tokens(scores, likeliest);
    ensure_exit_probability(choice, scores, &likeliest, 1, fmin(.9, fmax(exit, others / (1 + others))));
}

/* The servers' presence_penalty: every token that has been said costs so much, also those of this round. */
static const float *discourage_said_tokens(const float *scores, int position, int count)
{
    if (repetition_penalty == 0)
        return scores;
    memcpy(adjusted_scores, scores, sizeof adjusted_scores);
    for (int i = 0; i < said_token_count; i++)
        adjusted_scores[said_tokens[i]] -= repetition_penalty;
    for (int i = 0; i < count; i++) {
        const int token = text_tokens[position + i];
        if (!is_said[token] && !is_one_of(text_tokens + position, i, token))
            adjusted_scores[token] -= repetition_penalty;
    }
    return adjusted_scores;
}

/* ======== ROWS IN, SCORES OUT ======== */

/* The four streams of the last evaluated rows become the scores of all tokens. */
static void append_score_operations(GpuLocation streams, GpuLocation shares, uint32_t rows)
{
    combine_streams(streams, shares, 24, rows);
    normalize_rows(NORMALIZE_WITH_HALVES, combined_row, ROW_WIDTH, final_norm, normalized_row, half_precision_row, rows);
    multiply_rows(VOCABULARY_MATRIX_2, ROW_WIDTH, VOCABULARY_SIZE, vocabulary_matrix, half_precision_row, token_scores, rows, 2, 2);
}

static const float *scores_of_row(int row)
{
    return (const float *)cpu_address(token_scores) + (size_t)row * VOCABULARY_SIZE;
}

/* Everything that has been written for the GPU is sent, and the engine does what comes up until it is done. */
static void finish_evaluation(void)
{
    const id<MTLCommandBuffer> last = gpu_task;
    send_gpu_task();
    if (next_phrase_position >= 0) {
        announce_phrases(next_phrase_position);
        announced_phrase_position = next_phrase_position;
        announced_phrase_owner = active_conversation;
        next_phrase_position = -1;
    }
    while (last.status < MTLCommandBufferStatusCompleted)
        if (!collect_events())
            wait_for_next_event();
    learn_event_timing(current_milliseconds());
    if (last.status == MTLCommandBufferStatusError)
        abort_with_message("the GPU: %s", last.error.localizedDescription.UTF8String);
    forget_finished_gpu_tasks();
}

/* /power: the GPU rests for a share of the time. */
static void reduce_gpu_power(double since)
{
    if (gpu_power_percent < 100)
        usleep((useconds_t)(1e3 * (current_milliseconds() - since) * (100 - gpu_power_percent) / gpu_power_percent));
}

/* The rows of evaluated_parts. */
static void evaluate_prepared_rows(void)
{
    Conversation *const previous = active_conversation;
    const uint32_t rows = (uint32_t)evaluated_row_count;
    const double begun = current_milliseconds();
    adapt_to_available_memory(-1);
    FOR_EACH_PART
        ensure_long_memory((int)(PART_POSITION + PART_ROWS));
    for (int row = 0; row < rows; row++) {
        enter_row(row);
        const int position = evaluated_rows[row].position;
        insert_token_vector((float *)cpu_address(stream_rows[0]) + (size_t)row * STREAMS_WIDTH, text_tokens[position]);
        cpu_address(position_of_row)[row] = (uint32_t)position;
    }
    active_conversation = previous;
    delay_class = current_row_count = (int)rows;
    last_event_time = current_milliseconds();
    has_slept = false;
    current_layer = missing_expert_count = 0;
    append_all_layers(rows, ticket_number);
    append_score_operations(stream_rows[0], expert_split, rows);
    FOR_EACH_PART
        show_rows_to_small_model(PART_POSITION, PART_ROWS < 2 ? 2 : PART_ROWS, (int)PART_FIRST_ROW);
    active_conversation = previous;
    finish_evaluation();
    reduce_gpu_power(begun);
}

/* There are no kernels for a single row, so an empty one goes along. */
static void evaluate_rows(int position, int rows)
{
    second_row_is_padding = rows == 1;
    evaluated_part_count = evaluated_row_count = 0;
    add_rows_of_conversation(position, rows < 2 ? 2 : rows);
    evaluate_prepared_rows();
    second_row_is_padding = false;
}

/* ======== QUOTATIONS ======== the last tokens have stood here before, so what followed them may follow again */

/* ---- listings: lines that a tool has numbered stand here once more without their numbers, for that is how they are
   written again. They are found by the last eight tokens. */
static uint32_t hash_last_8_tokens(const int *end)
{
    uint32_t hash = 0;
    for (int i = -LISTING_KEY_LENGTH; i < 0; i++)
        hash = hash * 65599u + (uint32_t)end[i] + 1u;
    hash = (hash ^ hash >> 16) * 0x9E3779B1u;
    return (hash ^ hash >> 16) % LISTING_TABLE_SIZE;
}

/* listing_text becomes tokens, with a -1 in front and behind. When there is no room the older ones are forgotten. */
static void store_listing(int size)
{
    listing_text[size] = 0;
    new_listing_tokens.len = 0;
    append_text_as_tokens(listing_text, (uint64_t)size, &new_listing_tokens);
    if (new_listing_tokens.len + 2 > LISTING_ROOM)
        return;
    if (listing_length + new_listing_tokens.len + 2 > LISTING_ROOM) {
        listing_length = 0;
        memset(listing_newest, 0, sizeof listing_newest);
    }
    if (!listing_length)
        listing_tokens[listing_length++] = -1;
    for (int i = 0; i < new_listing_tokens.len; i++) {
        if (i >= LISTING_KEY_LENGTH) {
            int *newest = &listing_newest[hash_last_8_tokens(listing_tokens + listing_length)];
            listing_predecessor[listing_length] = *newest;
            *newest = listing_length;
        }
        listing_tokens[listing_length++] = new_listing_tokens.v[i];
    }
    listing_tokens[listing_length++] = -1;
}

/* '  12 text', '12|text' and '12→text' have a number. Returns what stands behind it, or NULL. */
static const char *skip_line_number(const char *line, const char *end, long *number)
{
    while (line < end && *line == ' ')
        line++;
    const char *digits = line;
    for (*number = 0; line < end && line < digits + 7 && isdigit((uint8_t)*line); line++)
        *number = 10 * *number + *line - '0';
    if (line == digits)
        return NULL;
    if (line == end)
        return line;
    if (*line == ' ' || *line == '\t' || *line == '|')
        return line + 1;
    return end - line >= 3 && !memcmp(line, "→", 3) ? line + 3 : NULL;
}

/* Two lines and more whose numbers go up by one, in the tokens that have just been read. */
static void collect_listings(int first, int end)
{
    int length = 0, lines = 0, size = 0;
    long number, next_number = 0;
    for (int i = first; i <= end; i++) {
        const size_t count = i < end ? write_token_bytes(text_tokens[i], token_letters) : 1;
        for (size_t k = 0; k < count; k++) {
            if (i < end && token_letters[k] != '\n') {   /* a line ends with the text */
                if (length < (int)sizeof listing_line)
                    listing_line[length++] = token_letters[k];
                continue;
            }
            const char *line_end = listing_line + length, *rest = skip_line_number(listing_line, line_end, &number);
            if (lines && (!rest || number != next_number || size + length + 2 > (int)sizeof listing_text)) {
                if (lines > 1)
                    store_listing(size);
                lines = size = 0;
            }
            if (rest) {
                memcpy(listing_text + size, rest, (size_t)(line_end - rest));
                size += line_end - rest;
                listing_text[size++] = '\n';
                next_number = number + 1;
                lines++;
            }
            length = 0;
        }
    }
    if (lines > 1)
        store_listing(size);
}

static void rebuild_listings(int length)
{
    if (listing_length)
        memset(listing_newest, 0, sizeof listing_newest);
    listing_length = 0;
    collect_listings(0, length);
}

/* The longest match of the last tokens, if it is longer than *matching and at least ten; of equal ones the latest. */
static const int *find_quotation_in_listings(int position, int *available, int *matching)
{
    const int *best = NULL;
    if (position < 2 * LISTING_KEY_LENGTH || !listing_length)
        return NULL;
    int place = listing_newest[hash_last_8_tokens(text_tokens + position + 1)];
    for (int looks = 0; looks < 64 && place >= LISTING_KEY_LENGTH; looks++, place = listing_predecessor[place]) {
        int same = 0, behind = 0;
        while (same < 64 && same < place && listing_tokens[place - 1 - same] == text_tokens[position - same])
            same++;
        while (behind < DS4_VERIFY_CAP - 1 && place + behind < listing_length && listing_tokens[place + behind] >= 0)
            behind++;
        if (same < 10 || same <= *matching || !behind)
            continue;
        best = listing_tokens + place;
        *available = behind;
        *matching = same;
    }
    return best;
}

/* ---- how long a quotation is worth following: its kind is 0, 1 or 2 by how long it has gone on */
static double quotation_end_probability(int kind)
{
    return quotation_end_count[kind] / (quotation_end_count[kind] + quotation_token_count[kind]) + 1e-4;
}

static void learn_from_quotation(int kind, int predicted, int accepted)
{
    const double fading = exp2(-(accepted + 1) / 300.);
    quotation_end_count[kind] = (float)(quotation_end_count[kind] * fading + (accepted < predicted));
    quotation_token_count[kind] = (float)(quotation_token_count[kind] * fading + accepted);
    quotation_count++;
    quoted_token_count += (uint64_t)accepted;
}

static float relative_cost_of_rows(int rows)
{
    return .3f + .7f * (float)rows / 64;
}

/* The length that brings the most tokens a millisecond: up to five are rows of a round, more go the way of a text. */
static int choose_quotation_length(int available, int kind)
{
    const double end = quotation_end_probability(kind);
    double best_speed = 0;
    int best = available;
    for (int i = 0; i < 4; i++) {
        int length = quotation_lengths[i] < available ? quotation_lengths[i] : available;
        if (length > 5 && length < 15)
            break;
        if ((length + 1) % ROWS_PER_EVALUATION == 1)   /* the scores of a single row cost as much as those of two */
            length--;
        const double ms = length <= 5 ? 22 + 12.5 * (length + 1) : many_rows_ms * relative_cost_of_rows(length + 1);
        const double tokens = 1 + (1 - end) * (1 - pow(1 - end, length)) / end;
        if (tokens / ms > best_speed) {
            best_speed = tokens / ms;
            best = length;
        }
        if (quotation_lengths[i] >= available)
            break;
    }
    return best;
}

/* Where the last tokens have stood before. *length: how many of those behind them are worth a row. */
static const int *find_quotation(int position, int room, int *length, int *kind)
{
    const int *source = NULL;
    int available = 0, matching = 0;
    *length = *kind = 0;
    if (position <= 16)
        return NULL;
    if (quoted_from[position] >= 0) {
        source = text_tokens + quoted_from[position] + 1;
        available = position - quoted_from[position];
        matching = position + 1 - quotation_start[position];
    }
    int longer = matching < 64 ? matching - 1 : 64;
    const int *listing = find_quotation_in_listings(position, &available, &longer);
    if (listing) {
        source = listing;
        matching = longer;
    }
    if (!source)
        return NULL;
    if (available > room - 1)
        available = room - 1;
    if (available > DS4_VERIFY_CAP - 1)
        available = DS4_VERIFY_CAP - 1;
    if (available > 5 && hidden_position_count[0] &&   /* the rows of a long one look at 512 places, and as many must be left */
        (position + 1 - hidden_position_count[0] < SELECTED_MEMORIES || (position + 1) / 2 - hidden_position_count[1] < SELECTED_MEMORIES))
        available = 5;
    if ((visible_row_count < RECENT_ROWS || lap_length) && available > 3)   /* a long one would be new laps */
        available = 3;
    for (int i = 0; i < available; i++)
        if (source[i] == EOS || source[i] == USER || source[i] == ASSISTANT)
            available = i;
    *kind = matching < 24 ? 0 : matching < 48 ? 1 : 2;
    if (available >= 3)
        *length = choose_quotation_length(available, *kind);
    return source;
}

/* ======== A ROUND ======== the small model predicts, one evaluation verifies, the first refused token is replaced */

static float probability_in_choice(const TokenChoice *choice, int token, float otherwise)
{
    for (int i = 0; i < choice->n; i++)
        if (choice->id[i] == token)
            return choice->p[i];
    return otherwise;
}

/* What is being written, by the last mark in the text. */
static int identify_text_kind(int position)
{
    for (; position >= 0; position--) {
        const int token = text_tokens[position];
        if (token == THINK)
            return IS_THOUGHT;
        if (token == DSML)
            return IS_TOOL_CALL;
        if (token == THOUGHT || token == ASSISTANT || token == USER)
            break;
    }
    return IS_ANSWER;
}

static const float *current_token_scores(void)
{
    return active_conversation == scores_owner ? scores_of_row(0) : preserved_scores[0];
}

/* The probabilities of the token behind this one, as they stand after all rules. 'count' tokens from 'first' on belong to
   the same round. */
static const TokenChoice *choose_among(const float *scores, int position, int first, int count)
{
    scores = select_tokens_without_echo(discourage_said_tokens(scores, first, count), text_tokens[position], &large_model_choice);
    avoid_repetition(position + 1, scores, &large_model_choice);
    if (current_text_kind == IS_THOUGHT && large_model_choice.id[0] == THOUGHT)   /* where the end is the likeliest word, no lot is drawn */
        large_model_choice.p[0] = large_model_choice.n = 1;
    return &large_model_choice;
}

/* ---- reconsidering. A row that lacks experts hardly sees the token it has just read and says it once more, or finds next to
   nothing in a token the small model was sure of. Such a row is evaluated again and waits for the experts that carry a
   seventh of it. Its first decision is a prediction for the second one, so every token comes as often as the second says.
   Where one conversation writes alone, the row becomes the first of the next round. */
static void remember_first_decision(const TokenChoice *choice, int token)
{
    memcpy(first_decision_tokens, choice->id, 4 * (size_t)choice->n);
    memcpy(first_decision_probabilities, choice->p, 4 * (size_t)choice->n);
    first_decision.n = choice->n;
    doubtful_token = token;
}

/* The same token once more, or in the same word the whole of it, or its end. */
static bool repeats_previous_token(int before, int token)
{
    const char *a = token_text[before], *b = token_text[token];
    uint32_t length_a = token_length[before], length_b = token_length[token];
    if (token_is_blank[before] || !token_has_letter[token])
        return false;
    if (length_a > 2 && !memcmp(a, "Ġ", 2)) {   /* a space, as the tokenizer writes it */
        a += 2;
        length_a -= 2;
    }
    if (length_b > 2 && !memcmp(b, "Ġ", 2)) {
        b += 2;
        length_b -= 2;
    }
    if (length_a == length_b)
        return !memcmp(a, b, length_a);
    if (!token_starts_without_space[token])
        return false;
    return length_b > length_a ? !memcmp(b, a, length_a) : !memcmp(a + length_a - length_b, b, length_b);
}

static int reconsider_token(int position, int first, const TokenChoice *choice, int token)
{
    remember_first_decision(choice, token);
    memset(row_is_inside_word, 0, sizeof row_is_inside_word);
    row_is_inside_word[0] = RECONSIDERED;
    row_importance[0] = row_reach_probability[0] = 1;
    row_next_chance[0] = 0;
    row_importance[1] = 0;
    evaluate_rows(position, 1);
    row_is_inside_word[0] = 0;
    reconsidered_token_count++;
    choice = choose_among(scores_of_row(0), position, first, position - first + 1);
    const float probability = probability_in_choice(choice, token, 0), before = probability_in_choice(&first_decision, token, 1);
    return random_fraction() * before < probability
        ? token : choose_from_remaining_probability(choice, &first_decision);
}

/* The scores of these tokens count from now on; the last one is not evaluated yet. */
static void finish_round(int position, int first_scored_row, int row, int next)
{
    text_tokens[position + row + 1] = next;
    scored_position = position + first_scored_row;
    last_scored_row = row - first_scored_row;
    scored_row_count = last_scored_row + 1;
    if (lap_length && position + row + 1 > lap_length && next != text_tokens[position + row + 1 - lap_length])
        taken_exit_count++;
}

/* A quotation of more than five tokens goes through the model like a text. Returns how many tokens stand. */
static int verify_long_quotation(int position, const int *source, int length, int kind)
{
    const int rows = length + 1;
    const double begun = current_milliseconds();
    const TokenChoice *choice = NULL;
    int row = 0, next = -1;
    bool is_doubtful = false;
    memcpy(text_tokens + position + 1, source, 4 * (size_t)length);
    evaluate_many_rows(position, rows);
    for (;; row++) {
        const int block_row = row % ROWS_PER_EVALUATION, left = rows - row;
        if (block_row == 0) {
            append_score_operations(inside(chapter_rows, (uint64_t)row * STREAMS_WIDTH * 4), inside(chapter_splits, (uint64_t)row * SPLIT_BYTES),
                left < ROWS_PER_EVALUATION ? (uint32_t)left : ROWS_PER_EVALUATION);
            finish_evaluation();
        }
        choice = choose_among(scores_of_row(block_row), position + row, position, row + 1);
        if (row == length) {
            next = choose_token(choice);
            break;
        }
        const int token = text_tokens[position + row + 1];
        const float probability = probability_in_choice(choice, token, 0);
        if (random_fraction() >= probability) {
            const TokenChoice quoted = {(int32_t[]){token}, (float[]){1}, 1, 1};
            is_doubtful = !every_expert_required && probability < .05f;
            next = choose_from_remaining_probability(choice, &quoted);
            break;
        }
        memorize_generated_token(position + row + 1, scores_of_row(block_row));
    }
    for (int first = 0; first <= row; first += ROWS_PER_EVALUATION) {
        const int count = row + 1 - first < ROWS_PER_EVALUATION ? row + 1 - first : ROWS_PER_EVALUATION;
        const int begin = count < 2 && first ? first - 1 : first;
        show_rows_to_small_model(position + begin, count < 2 ? 2 : count, begin);
    }
    finish_evaluation();
    if (is_doubtful)
        next = reconsider_token(position + row, position, choice, next);
    finish_round(position, is_doubtful ? row : row / ROWS_PER_EVALUATION * ROWS_PER_EVALUATION, row, next);
    current_row_count = rows;
    learn_from_quotation(kind, length, row);
    const double ms = current_milliseconds() - begun;
    many_rows_ms += .2f * ((float)ms / relative_cost_of_rows(rows) - many_rows_ms);
    large_model_ms += ms;
    long_quotation_count++;
    long_quoted_token_count += (uint64_t)row + 1;
    generation_round_count++;
    prediction_count += (uint64_t)length;
    accepted_prediction_count += (uint64_t)row;
    return row + 1;
}

/* A caller has taken tokens back that the last evaluation has read, to choose in another way from here on: the same rows are
   asked once more. Returns how many tokens stand. */
static int reuse_evaluated_rows(int first_row, int room)
{
    const int first = scored_position + first_row;
    for (int row = first_row;; row++) {
        const int position = scored_position + row, count = row + 1 - first_row;
        const float *scores = current_token_scores() + (size_t)row * VOCABULARY_SIZE;
        if (row > first_row) {
            memorize_generated_token(position, scores - VOCABULARY_SIZE);
            reused_token_count++;
        }
        const int next = choose_token(choose_among(scores, position, first, count));
        if (row + 1 < scored_row_count && count < room && next == text_tokens[position + 1])
            continue;
        text_tokens[position + 1] = next;
        last_scored_row = row;
        scored_row_count = row + 1;
        return count;
    }
}

/* What may stand behind the certain token becomes rows of the evaluation: a short quotation, or what the small model says. */
static PreparedRound prepare_predictions(int position, int room, int first_row, const int *quotation, int quoted, int quotation_kind,
    bool is_alone, bool is_reconsidered)
{
    const int most = visible_row_count < RECENT_ROWS || !is_alone ? 3 : current_text_kind == IS_THOUGHT ? thought_prediction_limit : call_prediction_limit;
    TokenChoice *const choices = small_model_choices + first_row;
    int count = 0, refused = -1;   /* the first prediction that is not worth a row */
    float reach = 1, acceptance[ROWS_PER_EVALUATION + 1] = {0}, next_acceptance = .6f;
    row_reach_probability[first_row] = 1;
    if (quoted) {
        for (; count < quoted && count + 1 < room; count++) {
            choices[count].n = 1;
            choices[count].id[0] = text_tokens[position + count + 1] = quotation[count];
            choices[count].p[0] = choices[count].most = 1;
            acceptance[count] = 1 - (float)quotation_end_probability(quotation_kind);
            row_reach_probability[first_row + count + 1] = 1;
        }
    } else if (position && room > 1) {
        const double begun = current_milliseconds();
        delay_class = 0;
        last_event_time = begun;
        next_phrase_position = position;
        append_small_model_operations(position, (uint32_t)most);
        finish_evaluation();
        const double evaluated = current_milliseconds();
        for (; count < most && count + 1 < room; count++) {
            const bool is_first_decision = is_reconsidered && count == 0;
            const int token = is_first_decision ? doubtful_token : predict_token(count, position + count, &choices[count]);
            if (token < 0)
                break;
            const float probability = is_first_decision ? .5f : estimate_acceptance(count, choices[count].most);
            if (count && reach * probability < lowest_useful_probability) {
                refused = token;
                next_acceptance = probability;
                break;
            }
            acceptance[count] = probability;
            reach *= probability;
            row_reach_probability[first_row + count + 1] = fmaxf(.1f, reach);
            text_tokens[position + count + 1] = token;
        }
        small_model_ms += evaluated - begun;
        choosing_ms += current_milliseconds() - evaluated;
    }
    /* What a row may ask of the drive grows with the doubt about the token behind it: what is left out costs a sure token .009
       nats and a doubtful one up to .24. */
    acceptance[count] = next_acceptance;
    for (int row = 0; row <= count; row++) {
        const int token = text_tokens[position + row], next = row < count ? text_tokens[position + row + 1] : refused;
        row_importance[first_row + row] = 3.2f * sqrtf(fmaxf(.01f, 1 - acceptance[row]));
        row_acceptance_probability[first_row + row] = row < count ? acceptance[row] : 0;
        row_next_chance[first_row + row] = row >= count || (is_reconsidered && !row) || (!quoted && choices[row].id[0] != next) ? 0 : quoted ? acceptance[row] : choices[row].most;
        row_is_inside_word[first_row + row] = token_ends_inside_word[token] &&
            (next < 0 ? token_starts_without_space[token] : token_starts_with_letter[next]);
    }
    if (count == 0 && is_alone) {   /* an empty row goes along */
        text_tokens[position + 1] = 0;
        row_importance[first_row + 1] = 0;
        row_reach_probability[first_row + 1] = 1;
    }
    if (is_reconsidered)
        row_is_inside_word[first_row] = RECONSIDERED;
    prediction_count += (uint64_t)count;
    return (PreparedRound){position, count, count || !is_alone ? count + 1 : 2, first_row, quoted ? count : 0, quotation_kind, current_text_kind, random_state};
}

/* Which predictions stand. The token behind them is the next certain one. Returns how many tokens stand; doubtful_row tells
   which row has to be evaluated again first. */
static int verify_predictions(const PreparedRound *round, const float *rows, bool is_alone, bool is_reconsidered)
{
    const int position = round->at, count = round->n;
    const bool is_quotation = round->copy_n > 0;
    const TokenChoice *const predictions = small_model_choices + round->row;
    const double begun = current_milliseconds();
    int row = 0, next = -1, first_scored_row = 0;
    current_text_kind = round->way;
    doubtful_row = -1;
    scored_row_count = 0;
    for (;; row++) {
        const int here = position + row;
        const float *scores = rows + (size_t)row * VOCABULARY_SIZE;
        if (row)
            memorize_generated_token(here, scores - VOCABULARY_SIZE);
        const TokenChoice *choice = choose_among(scores, here, position, row + 1);
        const bool is_first_decision = is_reconsidered && row == 0, has_prediction = row < count || is_first_decision;
        const bool repeats = lap_length || list_exit_probability > 0 || pending_exit_position == here + 1 ||
                             (quoted_from[here] >= 0 && here + 1 - quotation_start[here] >= 8);
        const float missing = is_first_decision || every_expert_required ? 0 : missing_cost_copy[round->row + row];
        const TokenChoice *prediction = is_first_decision ? &first_decision : &predictions[row];
        bool is_surprising = false;
        int token = is_first_decision ? doubtful_token : text_tokens[here + 1];
        if (!has_prediction) {
            token = next = choose_token(choice);
        } else {
            if (current_text_kind == IS_THOUGHT && !is_quotation && !is_first_decision && !repeats)
                choice = adjust_towards_small_model(choice, prediction);
            const float wanted = probability_in_choice(choice, token, 0), predicted = probability_in_choice(prediction, token, 1);
            if (!is_quotation && !is_first_decision)
                remember_acceptance(row, prediction->most, fminf(1, wanted / predicted));
            if (random_fraction() * predicted < wanted) {
                if (row == count)
                    next = token;
            } else {
                is_surprising = missing > 1.2f && !is_quotation && predicted >= .8f && wanted < .05f;
                token = next = choose_from_remaining_probability(choice, prediction);
            }
        }
        if (is_surprising || (missing > .2f && repeats_previous_token(text_tokens[here], token))) {
            if (is_alone) {
                remember_first_decision(choice, token);
                doubtful_row = row;
                break;
            }
            next = reconsider_token(here, position, choice, token);
            first_scored_row = row;
            current_row_count = row + 2 > round->k ? row + 2 : round->k;
            if (active_conversation != scores_owner)
                memcpy(preserved_scores[0], scores_of_row(0), sizeof preserved_scores[0]);
        }
        if (next >= 0)
            break;
        accepted_prediction_count++;
    }
    if (is_quotation)
        learn_from_quotation(round->kind, count, row);
    choosing_ms += current_milliseconds() - begun;
    if (doubtful_row >= 0)
        return row;
    finish_round(position, first_scored_row, row, next);
    return row + 1;
}

/* The token at this position is certain and not evaluated yet. Returns how many tokens stand behind the round. */
static int generate_some_tokens(int position, int room)
{
    int done = 0, evaluated = 0, length, kind;
    for (bool is_reconsidered = false;; is_reconsidered = true) {
        if (!is_reconsidered)
            predict_experts_from_token(text_tokens[position]);
        current_text_kind = identify_text_kind(position);
        detect_repetition(position);
        const int *source = find_quotation(position, room, &length, &kind);
        if (is_reconsidered)
            length = !length || *source != doubtful_token ? 0 : length < 5 ? length : 5;
        if (length > 5) {
            const int accepted = verify_long_quotation(position, source, length, kind);
            current_row_count += done;
            return done + accepted;
        }
        const int row_limit = room < ROWS_PER_EVALUATION ? room : ROWS_PER_EVALUATION;
        const PreparedRound round = prepare_predictions(position, row_limit, 0, source, length, kind, true, is_reconsidered);
        const double begun = current_milliseconds();
        evaluate_rows(position, round.n ? round.k : 1);
        memset(row_is_inside_word, 0, sizeof row_is_inside_word);
        memcpy(missing_cost_copy, missing_cost_of_row, sizeof missing_cost_copy);
        const double ms = current_milliseconds() - begun;
        large_model_ms += ms;
        generation_round_count++;
        const int accepted = verify_predictions(&round, scores_of_row(0), true, is_reconsidered);
        evaluated = done + round.k > evaluated ? done + round.k : evaluated;
        if (doubtful_row < 0) {
            current_row_count = done + current_row_count > evaluated ? done + current_row_count : evaluated;
            return done + accepted;
        }
        done += accepted;
        position += accepted;
        room -= accepted;
        reconsidered_token_count++;
    }
}

/* ======== PAGES ======== a long text goes through the model layer by layer, 256 rows at a time */

/* The matrix kernels for pages read the rows column by column, in panels of 64. */
static void pack_page_rows(GpuLocation x, GpuLocation packed, uint32_t width, uint32_t rows)
{
    begin_operation(PACK_COLUMNS);
    ATTACH_NUMBERS(0, width, rows);
    ATTACH(1, x, packed);
    execute_groups(width / 32, (rows + 63) / 64, 1, 256, 1);
}

/* The panels of a page: the full ones at once, the last one with a kernel for as many rows as it has. */
enum { PANEL_16, PANEL_32, PANEL_48, PANEL_64 };   /* the kernels of a kind stand in this order */
static void multiply_panels(int kernels, uint32_t inputs, uint32_t outputs, uint32_t slices, GpuLocation matrix, GpuLocation x, GpuLocation y, uint32_t rows)
{
    const uint32_t full = (rows + 15) / 64;   /* more than 48 rows are full enough */
    for (uint32_t first = 0; first < rows;) {
        const uint32_t panels = first < 64 * full ? full : 1, size = first < 64 * full ? PANEL_64 : (rows - first - 1) / 16;
        begin_operation(kernels + (int)size);
        ATTACH_NUMBERS(0, inputs, outputs, rows, 0, slices);
        ATTACH(1, matrix, inside(x, (uint64_t)first * inputs * 2), inside(y, (uint64_t)first * slices * outputs * 4));
        attach_scratch(11264 + 1024 * size);
        execute_groups(outputs / 128, slices, panels, 128, 1);
        first += 64 * panels;
    }
}

/* A sum whose parts have been computed for so many slices of the inputs. */
static void add_slices(uint32_t outputs, uint32_t slices, GpuLocation parts, GpuLocation y, uint32_t rows, bool is_rounded)
{
    begin_operation(ADD_PARTS);
    ATTACH_NUMBERS(0, 0, outputs, rows, is_rounded, slices);
    ATTACH(1, parts, y);
    execute_threads(outputs * 16, (rows + 63) / 64, 256);
}

/* A dense matrix over packed_rows, which are the rows x, and its corrections. Matrices with many inputs are cut into slices. */
static void multiply_page(int layer, int which, GpuLocation matrix, uint32_t slices, GpuLocation x, GpuLocation y, uint32_t rows)
{
    const uint32_t inputs = correction_shapes[which][0], outputs = correction_shapes[which][1];
    begin_overlap();
    multiply_panels(slices > 1 ? SPLIT_MATRIX_16 : WHOLE_MATRIX_16, inputs, outputs, slices, matrix, packed_rows, slices > 1 ? partial_products : y, rows);
    compute_correction_amounts(layer, which, 1, x, rows);
    end_overlap();
    if (slices > 1)
        add_slices(outputs, slices, partial_products, y, rows, true);
    apply_corrections(layer, which, y, rows);
}

/* The same when the processor's units have multiplied. */
static void take_product_of_units(int layer, int which, GpuLocation columns, GpuLocation x, GpuLocation y, uint32_t rows)
{
    begin_overlap();
    begin_operation(UNPACK_COLUMNS);
    ATTACH_NUMBERS(0, correction_shapes[which][1], rows);
    ATTACH(1, columns, y);
    execute_threads(correction_shapes[which][1] / 4, rows, 256);
    compute_correction_amounts(layer, which, 1, x, rows);
    end_overlap();
    apply_corrections(layer, which, y, rows);
}

/* Matrices that are not compressed, for 32 rows and 32 outputs in a group. */
static void multiply_plain_page(int kernel, GpuLocation matrix, uint32_t inputs, GpuLocation x, uint32_t outputs, GpuLocation y, uint32_t rows)
{
    begin_operation(kernel);
    ATTACH_NUMBERS(0, inputs, outputs);
    ATTACH(1, matrix, x, y);
    attach_scratch(16384);
    execute_groups(outputs / 32, (rows + 31) / 32, 1, 32, 4);
}

/* How the four streams are combined for this half of the layer, and the rows that come of it, normalized. The next operation
   may overlap the last one of these. */
static void combine_page_streams(GpuLocation streams, GpuLocation mixer, GpuLocation scale, GpuLocation base, GpuLocation shares,
    uint32_t shares_per_row, GpuLocation new_shares, GpuLocation norm, uint32_t rows)
{
    const uint32_t computed_rows = rows < 8 ? 8 : rows, blocks = (rows + 31) / 32;
    begin_overlap();
    begin_operation(PAGE_MIXER);
    ATTACH_NUMBERS(0, computed_rows, blocks);
    ATTACH(1, mixer, streams, partial_products);
    execute_groups(16, blocks, 1, 128, 1);
    combine_streams(streams, shares, shares_per_row, rows);
    begin_overlap();
    begin_operation(PAGE_MIXER_SUM);
    ATTACH_NUMBERS(0, computed_rows, blocks);
    ATTACH(1, partial_products, mixer_output);
    execute_groups((rows + 7) / 8, 1, 1, 256, 1);
    normalize_rows(NORMALIZE, combined_row, ROW_WIDTH, norm, normalized_row, NOWHERE, rows);
    begin_overlap();
    compute_stream_shares(scale, base, new_shares, rows);
}

static void append_page_phrases(int layer, int first_row, GpuLocation streams, uint32_t rows)
{
    const uint64_t table = layer == 14, width = PHRASE_COLUMNS * PHRASE_WIDTH;
    const GpuLocation vectors = inside(phrase_vectors, table * PAGE_ROWS * width * 4);
    decode_phrases((int)table, phrase_side * CHAPTER_ROWS + first_row, (int)rows);
    pack_page_rows(vectors, packed_rows, (uint32_t)width, rows);
    begin_overlap();
    for (uint64_t first = 0; first < rows; first += QUARTER_PAGE_ROWS) {
        begin_operation(PAGE_PHRASE_MATRIX);
        ATTACH_NUMBERS(0, QUARTER_PAGE_ROWS);
        ATTACH(1, compressed_phrase_projection[table], inside(compressed_phrase_projection[table], PHRASE_MATRIX_BYTES),
            inside(packed_rows, first * width * 2), inside(query_rows, first * ROW_WIDTH * 4));
        attach_scratch(9216);
        execute_groups(ROW_WIDTH / 64, 1, 1, 128, 1);
    }
    multiply_plain_page(PAGE_F16_MATRIX, phrase_gates((int)table, 0), PHRASE_INPUTS, vectors, PHRASE_NUMBERS, phrase_numbers, rows);
    end_overlap();
    add_phrases_to_streams((int)table, streams, rows);
}

/* Layer 20 writes every row into its long memory; the others make one place of two rows, and keep what the next page needs. */
static void append_page_to_long_memory(int layer, int memory, int position, int rows)
{
    const bool is_paired = layer != 20;
    const int odd = is_paired ? position % 2 : 0, places = is_paired ? (position + rows) / 2 - position / 2 : rows;
    const int first_place = is_paired ? position / 2 : position, known = (is_paired ? remembered_position / 2 : remembered_position) - first_place;
    const GpuLocation ring = inside(pair_ring, PAIR_RING_BYTES * (uint64_t)memory);
    begin_overlap();
    for (int gate = 0; gate <= is_paired; gate++)
        multiply_plain_page(PAGE_F16_MATRIX, gate ? memory_gate_matrix[layer] : memory_value_matrix[layer], ROW_WIDTH, normalized_row,
            KEY_VALUE_WIDTH, is_paired ? pair_inputs[gate] : memory_rows, (uint32_t)rows);
    end_overlap();
    if (is_paired && places) {
        const GpuLocation before = inside(ring, (uint64_t)((position + RING_ROWS - 1) % RING_ROWS) * 2048);
        begin_operation(MERGE_PAIRS);
        ATTACH_NUMBERS(0, (uint32_t)odd);
        ATTACH(1, memory_rows, pair_inputs[0], pair_inputs[1], before, inside(before, PAIR_RING_BYTES * LONG_MEMORIES));
        execute_threads(KEY_VALUE_WIDTH, (uint64_t)places, 256);
    }
    if (places > known) {
        const uint32_t step = is_paired + 1;
        normalize_rows(NORMALIZE, memory_rows, KEY_VALUE_WIDTH, memory_norm[layer], memory_rows, NOWHERE, (uint32_t)places);
        multiply_plain_page(PAGE_F16_MATRIX, search_key_matrix[layer], KEY_VALUE_WIDTH, memory_rows, SEARCH_WIDTH, search_keys, (uint32_t)places);
        normalize_rows(NORMALIZE, search_keys, SEARCH_WIDTH, search_key_norm[layer], search_keys, NOWHERE, (uint32_t)places);
        begin_overlap();
        turn_by_position(memory_rows, KEY_VALUE_WIDTH, 1, position - odd, step, (uint32_t)places, false, later_layer_speeds);
        turn_by_position(search_keys, SEARCH_WIDTH, 1, position - odd, step, (uint32_t)places, false, later_layer_speeds);
        begin_overlap();
        const uint64_t skipped = known > 0 ? (uint64_t)known : 0;
        store_memories(memory, (uint64_t)first_place + skipped, inside(memory_rows, skipped * KEY_VALUE_WIDTH * 4), inside(search_keys, skipped * SEARCH_WIDTH * 4),
            (uint32_t)places - (uint32_t)skipped);
    }
    begin_overlap();
    for (int gate = 0; is_paired && gate < 2; gate++)
        copy_into_ring(pair_inputs[gate], inside(ring, PAIR_RING_BYTES * LONG_MEMORIES * (uint64_t)gate), position, rows);
    end_overlap();
}

/* How lightly is the page of this row read (mark_light_pages)? */
static float lightness_of_page(int position)
{
    const unsigned row = (unsigned)(position - chapter_at);
    return row < CHAPTER_ROWS ? page_lightness[row / PAGE_ROWS] : 0;
}

static float lightness_of_row(int position)
{
    return is_tool_output ? 1 : lightness_of_page(position);
}

/* So many places of the long memory the rows of half a page look at that ends here. */
static uint32_t count_places_for_rows(int layer, int end)
{
    return layer < LOWER_LAYERS && (end <= far_words_end || lightness_of_page(end - 1) > 0) ? tool_places : SELECTED_MEMORIES;
}

/* What is read into a long conversation searches it in two steps (draw_search_lines in kernels.metal): one question a row names an eighth of all groups of
   eight places, and only these get their exact scores. Layer 20 looks at twice the blocks that it keeps for the layers above it, or at more. */
static uint32_t count_groups_to_score(int layer, uint32_t stored)
{
    const uint32_t share = (stored + 7) / 8 / (uint32_t)groups_for_one_scored, least = layer == 20 ? 2 * BEST_BLOCK_TOTAL : SELECTED_MEMORIES;
    return (share > least ? share : least) + 3 & ~3u;
}

static bool is_searched_in_two_steps(int layer, uint32_t stored)
{
    return groups_for_one_scored && layer <= 20 && stored <= LONGEST_TEXT && 2 * count_groups_to_score(layer, stored) <= (stored + 7) / 8;
}

/* So much of search_scores a row takes: its line, the peaks, the chosen groups, their scores and, in layer 20, their peaks. */
static uint32_t size_of_search_in_two_steps(int layer, uint32_t stored)
{
    return SEARCH_WIDTH * 2 + ((stored + 7) / 8 + 12 * count_groups_to_score(layer, stored)) * 4;
}

static void search_in_two_steps(int layer, int memory, const uint32_t *visible, uint32_t stored, uint32_t rows, GpuLocation radii, GpuLocation best, uint32_t places,
    GpuLocation blocks, bool hides)
{
    const uint32_t groups = (stored + 7) / 8, kept = count_groups_to_score(layer, stored);
    const GpuLocation lines = search_scores, peaks = inside(lines, (uint64_t)(rows + 31 & ~31u) * SEARCH_WIDTH * 2), chosen = inside(peaks, (uint64_t)rows * groups * 4);
    const GpuLocation scores = inside(chosen, (uint64_t)rows * kept * 4), chosen_peaks = inside(scores, (uint64_t)rows * kept * 36);
    end_overlap();
    begin_operation(DRAW_SEARCH_LINES);
    ATTACH(0, packed_queries, radii, lines);
    execute_groups(rows, 1, 1, 32, 1);
    begin_operation(FIND_PEAKS_ON_LINES);
    attach_numbers(0, visible, 4 * (size_t)rows);
    ATTACH_NUMBERS(1, rows, groups);
    ATTACH(2, lines, long_memory_keys[memory], peaks);
    attach_scratch(4096);
    execute_groups((groups + 3) / 4, (rows + 31) / 32, 1, 32, 1);
    select_best(peaks, groups, groups, chosen, kept, kept, rows, 1);
    compute_scores_inside_blocks(visible, rows, packed_queries, radii, long_memory_keys[memory], scores, chosen, kept);
    if (hides)
        exclude_hidden_places(memory, rows, 0, scores, chosen, kept);
    if (layer == 20) {
        begin_operation(FIND_PEAKS_OF_CHOSEN);
        attach_numbers(0, visible, 4 * (size_t)rows);
        ATTACH_NUMBERS(1, kept);
        ATTACH(2, scores, chosen_peaks);
        execute_threads(kept, rows, 256);
        select_best(chosen_peaks, kept, 2 * kept, blocks, BEST_BLOCK_TOTAL, BEST_BLOCK_TOTAL, rows, 4);
    }
    select_best(scores, 8 * kept, 9 * kept, best, places, SELECTED_MEMORIES, rows, 3);
}

/* Which 512 places of the long memory every row looks at, for as many rows at a time as search_scores has room for. */
static void append_page_memory_selection(int layer, int memory, int position, int first_row, int rows, uint32_t stored)
{
    const bool is_long = is_long_conversation(memory, stored), hides = pages_are_written && hidden_position_count[memory != 3];
    const bool has_two_steps = is_searched_in_two_steps(layer, stored);
    const int row_bytes = has_two_steps ? (int)size_of_search_in_two_steps(layer, stored) : 4 * (int)stored;
    int most = HALF_PAGE_ROWS;
    while (most > (32 << 20) / row_bytes)
        most /= 2;   /* the halves of a page stay whole: they have one number of places */
    begin_overlap();
    multiply_plain_page(PAGE_F16_MATRIX, search_query_matrix[layer], SHORT_QUERY_WIDTH, short_query, SEARCH_HEADS * SEARCH_WIDTH, search_queries, (uint32_t)rows);
    multiply_plain_page(PAGE_F16_MATRIX, search_radius_matrix[layer], ROW_WIDTH, normalized_row, SEARCH_HEADS, search_radii, (uint32_t)rows);
    end_overlap();
    turn_by_position(search_queries, SEARCH_WIDTH, SEARCH_HEADS, position, 1, (uint32_t)rows, false, rotation_speeds(layer));
    reduce_precision(search_queries, SEARCH_WIDTH, SEARCH_HEADS * (uint32_t)rows, 2);
    for (int first = 0; first < rows; first += most) {
        const uint32_t count = (uint32_t)(rows - first < most ? rows - first : most);
        const GpuLocation radii = inside(search_radii, (uint64_t)first * 128), best = inside(chapter_memories, (uint64_t)(first_row + first) * 2048);
        const GpuLocation blocks = inside(best_blocks, (uint64_t)(first_row + first - best_blocks_first_row) * 8192);
        const int half_end = (first / HALF_PAGE_ROWS + 1) * HALF_PAGE_ROWS;
        const uint32_t places = count_places_for_rows(layer, position + (half_end < rows ? half_end : rows));
        uint32_t visible[HALF_PAGE_ROWS];
        for (int row = 0; row < count; row++)   /* a row sees nothing that comes behind it */
            visible[row] = (uint32_t)(position + first + row + 1) / (memory == 3 ? 1 : 2);
        begin_overlap();
        convert_to_halves(inside(search_queries, (uint64_t)first * SEARCH_HEADS * SEARCH_WIDTH * 4), packed_queries, SEARCH_HEADS * SEARCH_WIDTH * count);
        if (layer > 20 && is_long) {
            end_overlap();
            compute_scores_inside_blocks(visible, count, packed_queries, radii, long_memory_keys[memory], page_output, blocks, BEST_BLOCK_TOTAL);
            if (hides)
                exclude_hidden_places(memory, count, 0, page_output, blocks, BEST_BLOCK_TOTAL);
            select_best_inside_blocks(count, page_output, best);
            continue;
        }
        if (has_two_steps) {
            search_in_two_steps(layer, memory, visible, stored, count, radii, best, places, blocks, hides);
            continue;
        }
        if (visible[0] < stored) {
            begin_operation(HIDE_LATER_PLACES);
            ATTACH_NUMBERS(0, stored, visible[0]);
            ATTACH(1, search_scores);
            attach_numbers(2, visible, 4 * (size_t)count);
            execute_threads(stored - visible[0], count, 32);
        }
        end_overlap();
        compute_memory_scores(visible, stored, count, packed_queries, radii, long_memory_keys[memory], search_scores);
        if (hides)
            exclude_hidden_places(memory, count, stored, search_scores, NOWHERE, 0);
        if (layer == 20 && is_long) {
            select_best_blocks(0, stored, visible, count, search_scores, inside(page_output, 5 << 20), blocks);
            select_best_blocks(1, stored, visible, count, search_scores, inside(page_output, 5 << 20), blocks);
            copy_scores_of_blocks(stored, count, search_scores, blocks, page_output);
            select_best_inside_blocks(count, page_output, best);
        } else if (has_many_scores(stored, SELECTED_MEMORIES)) {
            for (int step = 0; step < 4; step++)
                select_best_in_groups(step, stored, count, search_scores, page_output, best, places);
        } else {
            select_best(search_scores, stored, stored, best, places, SELECTED_MEMORIES, count, 1);
        }
    }
}

/* Half a page enters the ring of recent rows, then its two slices look back. */
static void append_page_heads(int layer, int memory, int position, int first_row, int rows, uint32_t stored)
{
    const uint32_t head_bytes = HEADS * HEAD_WIDTH * 4, is_selected = stored > SELECTED_MEMORIES;
    for (int half = 0; half < rows; half += HALF_PAGE_ROWS) {
        const int count = rows - half < HALF_PAGE_ROWS ? rows - half : HALF_PAGE_ROWS, begin = position + half;
        const int reach = begin >= RECENT_ROWS ? begin - RECENT_ROWS + 1 : 0, known = layer < LOWER_LAYERS ? oldest_lower_row : oldest_upper_row;
        begin_overlap();
        copy_into_ring(inside(key_value_rows, (uint64_t)half * 2048), recent_keys_values[layer], begin, count);
        begin_overlap();
        for (int slice = 0; slice < count; slice += QUARTER_PAGE_ROWS) {
            const int some = count - slice < QUARTER_PAGE_ROWS ? count - slice : QUARTER_PAGE_ROWS, end = begin + slice + some;
            const uint64_t row = (uint64_t)(half + slice);
            const uint32_t visible = (uint32_t)(memory == 3 ? end : end / 2);
            begin_operation(PAGE_ATTEND);
            ATTACH_NUMBERS(0, (uint32_t)(reach < known ? known : reach), (uint32_t)(begin + slice), RECENT_ROWS, memory < 0 ? 0 : is_selected ? count_places_for_rows(layer, begin + count) : visible,
                memory < 0 || memory == 3 ? 1 : 2, is_selected);
            ATTACH(1, inside(query_rows, row * head_bytes), recent_keys_values[layer], memory < 0 ? recent_keys_values[layer] : long_memory_values[memory],
                is_selected ? inside(chapter_memories, (row + (uint64_t)first_row) * 2048) : first_512_numbers, inside(head_outputs, row * head_bytes),
                attention_sinks[layer]);
            attach_scratch(30464);
            execute_groups(2, (uint64_t)some, 1, 32, 16);
        }
    }
    end_overlap();
    turn_by_position(head_outputs, HEAD_WIDTH, HEADS, position, 1, (uint32_t)rows, true, rotation_speeds(layer));
}

/* The two output matrices on the GPU, 128 rows at a time. */
static void append_page_output(int layer, uint32_t rows)
{
    const uint32_t heads_width = HEADS * HEAD_WIDTH, middle_width = OUTPUT_GROUPS * OUTPUT_MIDDLE_WIDTH;
    for (uint32_t first = 0; first < rows; first += HALF_PAGE_ROWS) {
        const uint32_t left = rows - first, count = left < HALF_PAGE_ROWS ? left : HALF_PAGE_ROWS, size = count > 64 ? PANEL_64 : (count - 1) / 16;
        const GpuLocation middle = inside(attention_middle, has_curved_steering(layer) ? (uint64_t)first * middle_width * 2 : 0);   /* it is read again */
        pack_page_rows(inside(head_outputs, (uint64_t)first * heads_width * 4), page_output, heads_width, count);
        begin_operation(PAGE_HEAD_GROUPS_16 + (int)size);
        ATTACH_NUMBERS(0, heads_width / OUTPUT_GROUPS, OUTPUT_MIDDLE_WIDTH, count, 1, 1);
        ATTACH(1, attention_output_a[layer], page_output, middle);
        attach_scratch(11264 + 1024 * size);
        execute_groups(OUTPUT_MIDDLE_WIDTH / 128, (count + 63) / 64, OUTPUT_GROUPS, 128, 1);
        multiply_panels(SPLIT_MATRIX_16, middle_width, ROW_WIDTH, 4, attention_output_b[layer], middle, page_output, count);
        add_slices(ROW_WIDTH, 4, page_output, inside(layer_output, (uint64_t)first * ROW_WIDTH * 4), count, false);
    }
}

/* The first half of a layer begins for the rows from first_row of the chapter on: with their keys and short queries. Rows that only enter the long
   memory of layer 20 need no more. */
static void begin_page_attention(int layer, int position, int first_row, int count, bool only_long_memory)
{
    const uint32_t rows = (uint32_t)count;
    const int memory = memory_of_layer(layer);
    const GpuLocation streams = inside(chapter_rows, (uint64_t)first_row * STREAMS_WIDTH * 4);
    const GpuLocation shares = layer ? inside(chapter_splits, (uint64_t)first_row * SPLIT_BYTES) : first_split;
    if ((layer == 1 || layer == 14) && !page_is_picture)
        append_page_phrases(layer, first_row, streams, rows);
    if (only_long_memory) {
        combine_streams(streams, shares, 24, rows);
        normalize_rows(NORMALIZE, combined_row, ROW_WIDTH, attention_norm[layer], normalized_row, NOWHERE, rows);
        append_page_to_long_memory(layer, memory, position, count);
        return;
    }
    combine_page_streams(streams, attention_mixer[layer], attention_mixer_scale[layer], attention_mixer_base[layer], shares, layer ? 24 : 4,
        attention_split, attention_norm[layer], rows);
    pack_page_rows(normalized_row, packed_rows, ROW_WIDTH, rows);
    multiply_page(layer, L_KEYS, key_value_matrix[layer], 16, normalized_row, key_value_rows, rows);   /* they become the keys and values that later rows see */
    normalize_rows(NORMALIZE, key_value_rows, KEY_VALUE_WIDTH, key_value_norm[layer], key_value_rows, NOWHERE, rows);
    turn_by_position(key_value_rows, HEAD_WIDTH, 1, position, 1, rows, false, rotation_speeds(layer));
    reduce_precision(key_value_rows, KEY_VALUE_WIDTH, rows, 1);
    if (writes_long_memory(layer))
        append_page_to_long_memory(layer, memory, position, count);
    multiply_page(layer, L_QUERY_A, query_matrix_a[layer], 8, normalized_row, short_query, rows);
    normalize_rows(NORMALIZE, short_query, SHORT_QUERY_WIDTH, query_norm[layer], short_query, NOWHERE, rows);
    pack_page_rows(short_query, packed_rows, SHORT_QUERY_WIDTH, rows);
}

/* They look back. With queries: the processor's units have made them. */
static void append_page_heads_of_rows(int layer, int position, int first_row, int count, const GpuLocation *queries)
{
    const uint32_t rows = (uint32_t)count, memory_rows_stored = (uint32_t)(position + count);
    const int memory = memory_of_layer(layer);
    const uint32_t stored = memory < 0 ? 0 : memory == 3 ? memory_rows_stored : memory_rows_stored / 2;
    if (queries)
        take_product_of_units(layer, L_QUERY_B, *queries, short_query, query_rows, rows);
    else
        multiply_page(layer, L_QUERY_B, query_matrix_b[layer], 1, short_query, query_rows, rows);
    turn_by_position(query_rows, HEAD_WIDTH, HEADS, position, 1, rows, false, rotation_speeds(layer));
    if (selects_memories(layer) && stored > SELECTED_MEMORIES)   /* fewer places are all looked at */
        append_page_memory_selection(layer, memory, position, first_row, count, stored);
    append_page_heads(layer, memory, position, first_row, count, stored);
    compute_correction_amounts(layer, L_OUT, 1, head_outputs, rows);
}

/* What the heads have found becomes the answer, and enters the streams. With units: they have multiplied by the two output matrices. */
static void append_page_answer(int layer, int first_row, uint32_t rows, bool with_units)
{
    if (with_units) {
        begin_operation(UNPACK_COLUMNS);
        ATTACH_NUMBERS(0, ROW_WIDTH, rows);
        ATTACH(1, unit_answers, layer_output);
        execute_threads(ROW_WIDTH / 4, rows, 256);
    } else {
        append_page_output(layer, rows);
    }
    apply_corrections(layer, L_OUT, layer_output, rows);
    steer_answers(layer, rows, true);
    subtract_direction(user_directions, layer, rows, user_attention_strength);
    distribute_to_streams(rows, inside(chapter_rows, (uint64_t)first_row * STREAMS_WIDTH * 4), attention_split, stream_rows[1]);
}

/* The second half up to the router, and what the next layer's router would say of the same rows. */
static void append_page_router(int layer, int position, int first_row, int count, bool with_next_layer)
{
    const uint32_t rows = (uint32_t)count;
    const GpuLocation is_later_token = inside(not_first_token, position == 0 ? 0 : 4);
    combine_page_streams(stream_rows[1], expert_mixer[layer], expert_mixer_scale[layer], expert_mixer_base[layer], attention_split, 24,
        inside(chapter_splits, (uint64_t)first_row * SPLIT_BYTES), expert_norm[layer], rows);
    multiply_plain_page(PAGE_ROUTER_MATRIX, router_matrix[layer], ROW_WIDTH, normalized_row, EXPERTS_PER_LAYER, router_scores, rows);
    if (with_next_layer)
        multiply_plain_page(PAGE_ROUTER_MATRIX, router_matrix[layer + 1], ROW_WIDTH, normalized_row, EXPERTS_PER_LAYER, next_layer_scores, rows);
    begin_overlap();
    append_router(layer, rows, 0, page_is_picture, router_scores, router_probabilities, chosen_experts, chosen_weights, is_later_token);
    if (with_next_layer)
        append_router(layer + 1, rows, 0, page_is_picture, next_layer_scores, inside(next_layer_scores, PAGE_ROWS * EXPERTS_PER_LAYER * 4),
            next_layer_experts, next_layer_weights, is_later_token);
    end_overlap();
}

/* The uses of one list: those of experts that lie in memory (0), or of those that are on their way (1). */
static void append_page_uses(int layer, uint32_t rows, int late)
{
    const uint32_t planes = rows >= 64 ? 4 : 6;   /* of what lies between the matrices */
    const uint64_t addresses = (uint64_t)layer * EXPERTS_PER_LAYER * 8;
    const GpuLocation lists = inside(page_lists, 4ull * PAGE_LIST_LENGTH * (uint64_t)late), scales = inside(expert_outputs_b, 8 << 20);
    begin_overlap();
    for (int group = 0; group < 3; group++) {   /* experts that one, two or four rows ask */
        if (!page_group_count[late][group])
            continue;
        begin_operation(PAGE_GATES_1 + group);
        ATTACH(0, inside(gate_addresses, addresses), inside(up_addresses, addresses), chosen_experts, chosen_weights, bit_planes_a, bit_planes_b,
            inside(lists, 4 * list_of_group[group]), expert_middle);
        attach_scratch(1280u << group);
        execute_groups(EXPERT_WIDTH / 32, 1, page_group_count[late][group], 32, 5);
    }
    end_overlap();
    begin_operation(CUT_MIDDLE_INTO_PLANES);
    ATTACH_NUMBERS(0, planes);
    ATTACH(1, expert_middle, expert_outputs_b, scales, inside(lists, 4 * LIST_OF_USES));
    execute_threads(EXPERT_WIDTH, page_use_count[late], 128);
    begin_operation(PAGE_EXPERTS_DOWN);
    ATTACH_NUMBERS(0, planes);
    ATTACH(1, inside(down_addresses, addresses), inside(lists, 4 * LIST_OF_PACKETS), expert_outputs_b, scales, expert_outputs);
    execute_groups(ROW_WIDTH / 128, page_packet_count[late], 1, 32, 4);
}

static void append_page_experts(int layer, uint32_t rows)
{
    cut_rows_into_bit_planes(rows, 4, true);
    for (int late = 0; late < 2; late++) {
        if (!page_use_count[late])
            continue;
        if (late && page_late_signal)
            append_wait_for_flag(page_signal + 1);
        append_page_uses(layer, rows, late);
    }
}

/* The shared expert, and the sum of all. With units: they have multiplied by its first two matrices. */
static void append_page_sum(int layer, int first_row, int count, bool with_units)
{
    const uint32_t rows = (uint32_t)count;
    const GpuLocation gate = query_rows, up = inside(gate, PAGE_ROWS * EXPERT_WIDTH * 4), product = inside(up, PAGE_ROWS * EXPERT_WIDTH * 4);
    if (with_units) {
        take_product_of_units(layer, L_GATE, unit_gates[0], normalized_row, gate, rows);
        take_product_of_units(layer, L_UP, unit_gates[1], normalized_row, up, rows);
    } else {
        pack_page_rows(normalized_row, packed_rows, ROW_WIDTH, rows);
        multiply_page(layer, L_GATE, shared_expert_gate[layer], 8, normalized_row, gate, rows);
        multiply_page(layer, L_UP, shared_expert_up[layer], 8, normalized_row, up, rows);
    }
    apply_shared_gate(layer, rows, gate, up, product, partial_products, false);
    pack_page_rows(product, packed_rows, EXPERT_WIDTH, rows);
    multiply_page(layer, L_DOWN, shared_expert_down[layer], 1, product, shared_middle, rows);
    begin_operation(ADD_PAGE_EXPERTS);
    ATTACH(0, chosen_experts, inside(down_addresses, (uint64_t)layer * EXPERTS_PER_LAYER * 8), expert_outputs, shared_middle, layer_output);
    execute_threads(ROW_WIDTH / 4, rows, 256);
    subtract_direction(user_directions, layer, rows, user_expert_strength);
    distribute_to_streams(rows, stream_rows[1], inside(chapter_splits, (uint64_t)first_row * SPLIT_BYTES),
        inside(chapter_rows, (uint64_t)first_row * STREAMS_WIDTH * 4));
}

/* ======== WHICH EXPERTS A PAGE GETS ======== */

/* Where the last message of the user begins, or the end of the text when a tool speaks there. The mark of a
   tool is compared letter by letter, for it may end inside a token. */
static bool starts_tool_result(int start, int end)
{
    const char *mark = "<tool_result>";
    for (int position = start + 1; position < end; position++) {
        const int token = text_tokens[position];
        for (uint32_t i = 0; i < token_length[token]; i++) {
            if (token_text[token][i] != *mark)
                return false;
            if (!*++mark)
                return true;
        }
    }
    return false;
}

/* A completed result has its own closing tag, even if the client added more user text
   in the same turn. Its last window and pages crossing an edge use the ordinary path.
   Returns where the tag begins, or the place it was given when there is none. */
static int find_result_end(int first, int end)
{
    const char *close = "</tool_result>";
    int matched = 0, opening = first;
    for (int i = first + 1; i < end; i++) {
        const int token = text_tokens[i];
        if (token >= FIRST_CONTROL_TOKEN) break;
        for (uint32_t j = 0; j < token_length[token]; j++) {
            const char c = token_text[token][j];
            if (c == '<') opening = i;
            matched = c == close[matched] ? matched + 1 : c == '<';
            if (!close[matched]) return opening;
        }
    }
    return first;
}

/* Where the answer of a tool ends that begins with this mark of the user, or the user's own message when it is a long one; the place itself for any other. */
static int find_end_of_light_text(int first)
{
    int last = first;
    if (starts_tool_result(first, tool_message_start)) {
        text_lightness = 1;
        return find_result_end(first, tool_message_start);
    }
    text_lightness = .5f;
    while (++last < tool_message_start && text_tokens[last] < FIRST_CONTROL_TOKEN)
        continue;
    return last - first > LONG_MESSAGE_ROWS ? last : first;
}

/* The pages that are read lightly although no tool has the last word: those inside earlier answers of tools, and those inside a long message of the user
   behind its first 256 tokens (a fact there loses .6 of 9 nats and is answered wrongly no more often; with all of the bars 1.0: E138). The last window of such
   a text and pages that cross its edges are read with every expert. Returns where the text ends that goes on behind this chapter. */
static int mark_light_pages(int position, int length, int through)
{
    const int end = position + length;
    chapter_at = position;
    memset(page_lightness, 0, sizeof page_lightness);
    if (is_tool_output || ds4_aside || has_picture_behind(position) || ingest_with_every_expert)
        return position;
    if (through < 0 && length >= PAGE_ROWS) {
        int at = position;
        while (at > 0 && text_tokens[at - 1] < FIRST_CONTROL_TOKEN)
            at--;
        if (at && text_tokens[at - 1] == USER && at - 1 < tool_message_start)
            through = find_end_of_light_text(at - 1);
    }
    for (int i = position; i < end && i < tool_message_start;) {
        if (i >= through) {
            if (text_tokens[i] != USER) {
                i++;
                continue;
            }
            through = find_end_of_light_text(i++);
            if (through > i && text_lightness < 1)
                i += PAGE_ROWS;
        }
        int page = (i - position + PAGE_ROWS - 1) / PAGE_ROWS;
        for (int next = position + (page + 1) * PAGE_ROWS; next <= end && next + RECENT_ROWS <= through; next += PAGE_ROWS, page++)
            if (next - PAGE_ROWS >= exact_ingestion_end)
                page_lightness[page] = text_lightness;
        if (through > i)
            i = through;
    }
    return through > end ? through : end;
}

static int find_start_of_user_message(int end)
{
    int start = end - 1;
    tool_message_start = end;
    while (start >= 0 && text_tokens[start] != USER)
        start--;
    if (start < 0)
        return end;
    if (starts_tool_result(start, end)) {
        tool_message_start = start;
        return end;
    }
    return start > end - USER_MESSAGE_ROWS ? start : end - USER_MESSAGE_ROWS;
}

/* Four nats are worth a second, a use costs 36 microseconds and a new expert sixty. Returns how many new
   experts are worth bringing for these rows; new_experts holds their names, and at the end of a text those that have to come. */
static int decide_which_experts_to_bring(int layer, int rows, int position, int *names, float *weights, int most)
{
    const bool is_lower = layer < LOWER_LAYERS;
    const float cost_of_use = (is_lower ? 3 : 1) * 4e-6f / fmaxf(layer_importance[layer], 1e-12f);
    const float cost_of_expert = is_lower ? 20 * cost_of_use : 2;
    int count = 0;
    const float lightness = lightness_of_row(position);
    for (int row = 0; row < rows; row++) {
        const bool is_last = position + row >= ingested_text_end - LAST_ROWS;
        if (is_last || !is_lower || is_quick_ingestion || lightness > 0)
            discard_minor_experts(names + 6 * row, weights + 6 * row, is_lower && lightness > 0 && !is_last ? lightness * tool_minor_bar[layer] : minor_share);
    }
    memset(expert_importance, 0, sizeof expert_importance);
    for (int name = 0; name < EXPERTS_PER_LAYER; name++)
        expert_availability[name] = has_shelf_slot(layer * EXPERTS_PER_LAYER + name) ? PRESENT : ABSENT;
    for (int row = 0; row < rows; row++) {
        const int token = text_tokens[position + row];
        const bool is_from_user = position + row >= user_message_start;
        const bool is_essential = is_from_user || ingested_text_end - (position + row) <= FINAL_ROWS ||
                                  token >= FIRST_CONTROL_TOKEN;
        const float row_value = token_is_blank[token] && !is_essential ? .25f : 1;
        float total = 0;
        for (int use = 6 * row; use < 6 * row + 6; use++)
            total += weights[use] * weights[use];
        row_weight_total[row] = total;
        for (int use = 6 * row; use < 6 * row + 6; use++) {
            float importance = weights[use] > 0 && total > 0 ? row_value * weights[use] * weights[use] / total : 0;
            if ((is_lower && is_essential && importance > final_row_share) || (is_from_user && importance > user_message_share) ||
                (position + row >= ingested_text_end - LAST_ROWS && importance > last_row_share))
                expert_availability[names[use]] = REQUIRED;
            if (!is_essential && is_lower && is_quick_ingestion)
                importance -= 12 * cost_of_use;
            if (!is_essential && !is_lower && importance < 12 * cost_of_use)
                importance = 0;
            use_importance[use] = importance;
            if (importance > 0 && names[use] >= 0)
                expert_importance[names[use]] += importance;
        }
    }
    for (int name = 0; name < EXPERTS_PER_LAYER; name++)
        if (expert_availability[name] != ABSENT)
            expert_importance[name] = 0;
    while (count < most) {
        float importance;
        vDSP_Length name;
        vDSP_maxvi(expert_importance, 1, &importance, &name, EXPERTS_PER_LAYER);
        if (importance <= cost_of_expert)
            break;
        expert_importance[name] = 0;
        expert_availability[name] = PRESENT;
        new_experts[count++] = (int)name;
    }
    for (int name = 0; name < EXPERTS_PER_LAYER && position + rows == ingested_text_end; name++)
        if (expert_availability[name] == REQUIRED && !has_shelf_slot(layer * EXPERTS_PER_LAYER + name))
            new_experts[count++] = name;
    return count;
}

static int affordable_new_experts(int rows, int position)
{
    return (int)((float)(rows + 42) / 43 * (lightness_of_row(position) > 0 ? tool_generosity : generosity));
}

/* An expert computes four rows at a time. Where it is computed anyway and a group of four has a seat free, a use that was left out comes back,
   the heavier ones first. From here on the weights are the router's own. */
static void fill_free_seats(int rows, int *names, float *weights)
{
    memset(uses_of_expert, 0, sizeof uses_of_expert);
    memset(row_weight_total, 0, sizeof row_weight_total);
    for (int use = 0; use < 6 * rows; use++) {
        row_weight_total[use / 6] += asked_weights[use] * asked_weights[use];
        weights[use] = names[use] < 0 ? 0 : asked_weights[use];
        if (names[use] >= 0)
            uses_of_expert[names[use]]++;
    }
    for (int step = 0; step < 3; step++)
        for (int use = 0; use < 6 * rows; use++) {
            const int name = asked_experts[use];
            if (names[use] >= 0 || name < 0 || !(asked_weights[use] > 0) || !(uses_of_expert[name] % 4) ||
                asked_weights[use] * asked_weights[use] < free_seat_shares[step] * row_weight_total[use / 6])
                continue;
            names[use] = name;
            weights[use] = asked_weights[use];
            uses_of_expert[name]++;
        }
}

/* Decides which of its six experts every row of the page keeps, and scales the row up by what it loses. */
static void choose_experts_for_page(int layer, int rows, int position, int page)
{
    int *names = (int *)cpu_address(chosen_experts), most = EXPERTS_PER_LAYER;
    float *weights = (float *)cpu_address(chosen_weights);
    if (layer < LOWER_LAYERS)
        most = affordable_new_experts(rows, position) - (layer ? experts_brought_early[page] : 0);
    remember_demand(layer, rows, names, weights, 1.f / (float)rows);
    memcpy(asked_experts, names, 24 * (size_t)rows);
    memcpy(asked_weights, weights, 24 * (size_t)rows);
    decide_which_experts_to_bring(layer, rows, position, names, weights, most);
    for (int use = 0; use < 6 * rows; use++) {
        if (names[use] >= 0 && use_importance[use] > 0 && expert_availability[names[use]] != ABSENT)
            continue;
        skipped_expert_count += names[use] >= 0 && weights[use] > 0;
        names[use] = -1;
        weights[use] = 0;
    }
    if (layer < LOWER_LAYERS && lightness_of_row(position) > 0)
        fill_free_seats(rows, names, weights);
    for (int row = 0; row < rows; row++) {
        float kept = 0;
        for (int use = 6 * row; use < 6 * row + 6; use++)
            kept += weights[use] * weights[use];
        const float gain = kept > 0 ? sqrtf(row_weight_total[row] / kept) : 0;
        for (int use = 6 * row; use < 6 * row + 6; use++)
            weights[use] *= gain;
    }
}

/* The router of the next layer has already seen these rows, one layer early: what it would bring comes now. */
static void bring_experts_for_next_layer(int layer, int rows, int position, int page)
{
    const int count = decide_which_experts_to_bring(layer, rows, position, (int *)cpu_address(next_layer_experts),
        (float *)cpu_address(next_layer_weights), delivery_count[EARLY] > 24 || layer >= LOWER_LAYERS ? 0 : affordable_new_experts(rows, position));
    experts_brought_early[page] = count;
    for (int i = 0; i < count; i++) {
        const int expert = layer * EXPERTS_PER_LAYER + new_experts[i];
        bring_expert(expert, EARLY, LAYERS);
        slot_last_needed[slot_of_expert[expert] & ~ON_ITS_WAY] = layer_clock + 3;   /* two pages are under way */
    }
}

/* The rows that use the same expert stand together: in groups of four, two and one for the first step, in
   packets of eight for the second. */
static void append_uses_to_page_lists(int name, int is_missing, const uint32_t *uses, int count)
{
    uint32_t *list = cpu_address(page_lists) + is_missing * PAGE_LIST_LENGTH, *groups = page_group_count[is_missing];
    memcpy(list + LIST_OF_USES + page_use_count[is_missing], uses, 4u * (size_t)count);
    page_use_count[is_missing] += (uint32_t)count;
    for (int i = 0; i < count; i += 8) {
        const uint32_t width = count - i < 8 ? (uint32_t)(count - i) : 8;
        uint32_t *packet = list + LIST_OF_PACKETS + 10 * page_packet_count[is_missing]++;
        packet[0] = (uint32_t)name;
        packet[1] = width;
        memcpy(packet + 2, uses + i, 4 * width);
    }
    for (; count > 2; uses += 4, count -= 4) {
        uint32_t *four = list + LIST_OF_FOURS + 4 * groups[2]++;
        memcpy(four, uses, 12);
        four[3] = count == 3 ? UINT32_MAX : uses[3];
    }
    if (count == 2)
        memcpy(list + LIST_OF_TWOS + 2 * groups[1]++, uses, 8);
    if (count == 1)
        list[LIST_OF_ONES + groups[0]++] = *uses;
}

/* The experts of a page are chosen: those in memory begin at once, the others are brought. */
static void bring_experts_for_page(int layer, int rows)
{
    const int *names = (const int *)cpu_address(chosen_experts), layer_start = layer * EXPERTS_PER_LAYER;
    int count = 0;
    memset(page_group_count, 0, sizeof page_group_count);
    memset(page_use_count, 0, sizeof page_use_count);
    memset(page_packet_count, 0, sizeof page_packet_count);
    memset(first_use_of_expert, 0, sizeof first_use_of_expert);
    memset(is_awaited, 0, sizeof is_awaited);
    oldest_busy_clock = layer_clock++;
    current_layer = layer;
    missing_expert_count = 0;

    /* sort the uses by expert: count them, add the numbers up, hand the uses out from behind */
    for (int use = 0; use < 6 * rows; use++)
        if (names[use] >= 0)
            first_use_of_expert[names[use]]++;
    for (int name = 0; name < EXPERTS_PER_LAYER; name++) {
        const int expert = layer_start + name;
        if (first_use_of_expert[name] && has_shelf_slot(expert))
            slot_last_needed[slot_of_expert[expert] & ~ON_ITS_WAY] = layer_clock;
        experts_wanted += first_use_of_expert[name] > 0;
        first_use_of_expert[name] = count += first_use_of_expert[name];
    }
    first_use_of_expert[EXPERTS_PER_LAYER] = count;
    for (int use = 6 * rows; use-- > 0;)
        if (names[use] >= 0)
            page_uses[--first_use_of_expert[names[use]]] = (uint32_t)use;

    for (int name = 0; name < EXPERTS_PER_LAYER; name++) {
        const int expert = layer_start + name, first = first_use_of_expert[name];
        if (first_use_of_expert[name + 1] == first)
            continue;
        while (delivery_count[URGENT] > 40) {
            begin_waiting_deliveries(false);
            wait_for_drive();
            collect_deliveries();
        }
        if (!has_shelf_slot(expert))
            bring_expert(expert, URGENT, LAYERS);
        else if (slot_of_expert[expert] & ON_ITS_WAY)
            hasten_delivery(expert, LAYERS);
        const bool is_missing = !lies_in_memory(expert);
        is_awaited[name] = is_missing;
        missing_expert_count += is_missing;
        experts_found += !is_missing;
        append_uses_to_page_lists(name, is_missing, page_uses + first, first_use_of_expert[name + 1] - first);
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    tell_gpu(page_signal);
    page_late_signal = page_signal + 1;
}

/* ======== CHAPTERS ======== up to 2,048 rows go through a layer, page by page, before the next layer begins */

/* Once the last expert that a page stands for has arrived, the GPU may go on. */
static bool collect_deliveries_for_page(void)
{
    begin_waiting_deliveries(false);
    const bool has_news = collect_deliveries();
    if (!page_late_signal || missing_expert_count)
        return has_news;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    tell_gpu(page_late_signal);
    page_late_signal = 0;
    return true;
}

/* ---- the phrases of this chapter and the next one are announced and read in small pieces while the GPU works */
static void plan_phrases(int side, int position, int rows)
{
    phrase_plans[side] = (typeof(phrase_plans[0])){position, rows};
}

/* Returns false when nothing is left to do. */
static bool prepare_next_phrase(void)
{
    for (int i = 0; i < 2 * PHRASE_TABLES; i++) {
        const int side = phrase_side ^ i / PHRASE_TABLES, table = i % PHRASE_TABLES;
        typeof(phrase_plans[0]) *plan = &phrase_plans[side];
        const int announced = plan->announced[table], ready = plan->ready[table];
        if (ready == plan->count)
            continue;
        if (announced < plan->count && announced < ready + 256) {
            announce_phrase(plan->start + announced, table);
            plan->announced[table]++;
        } else {
            read_phrase(plan->start + ready, table, side * CHAPTER_ROWS + ready);
            plan->ready[table]++;
        }
        return true;
    }
    return false;
}

static void prepare_phrases_for_layer(int layer, int rows)
{
    if (layer == 1 || layer == 14)
        while (phrase_plans[phrase_side].ready[layer == 14] < rows) {
            collect_deliveries_for_page();
            prepare_next_phrase();
        }
}

/* ---- waiting */

/* The short queries of the next page that has begun are there: the units may make queries of them. */
static bool send_queries_to_units(void)
{
    const int side = asked_page_count % PAGES_UNDER_WAY;
    const typeof(page_plan[0]) *page = &page_plan[asked_page_count];
    if (asked_page_count == begun_page_count || page_begun_task[side].status < MTLCommandBufferStatusCompleted)
        return false;
    if (page->has_units) {
        prepare_unit_task(UNIT_QUERIES + side, page->layer, page_buffers[side][PAGE_BUFFERS - 1], unit_queries[asked_page_count % 2], page->row_count);
        release_unit_task(UNIT_QUERIES + side);
    }
    asked_page_count++;
    return true;
}

static bool send_heads_to_units(void)
{
    if (!page_heads_task || page_heads_task.status < MTLCommandBufferStatusCompleted)
        return false;
    page_heads_task = nil;
    release_unit_task(UNIT_OUTPUT_A);
    return true;
}

static void look_around(void)
{
    if (ds4_idle_soon)
        ds4_idle_soon();
    if (!collect_deliveries_for_page() && !send_heads_to_units() && !send_queries_to_units() && !prepare_next_phrase())
        mach_wait_until(mach_absolute_time() + 1500);   /* 60 microseconds; whoever never sleeps loses his place */
}

/* When the GPU has stood for a quarter of a text, other programs keep the processor busy, and the GPU goes on alone until the text is read. */
static void wait_for_units(int number)
{
    const double begun = current_milliseconds();
    if (!atomic_load(&unit_tasks[number].left))
        return;
    while (atomic_load(&unit_tasks[number].left))
        look_around();
    const id<MTLCommandBuffer> last = sent_gpu_tasks[(sent_gpu_task_count + 63) % 64];
    const double now = current_milliseconds();
    if (last.status == MTLCommandBufferStatusCompleted)
        gpu_idle_ms += fmax(0, now - fmax(begun, last.GPUEndTime * 1e3));
    units_help &= gpu_idle_ms < 100 || gpu_idle_ms < .25 * (now - text_begun);
}

static void wait_for_gpu_task(id<MTLCommandBuffer> task)
{
    while ((task && task.status < MTLCommandBufferStatusCompleted) || page_late_signal)
        look_around();
    if (task.status == MTLCommandBufferStatusError)
        abort_with_message("the GPU: %s", task.error.localizedDescription.UTF8String);
}

static void finish_gpu_tasks(void)
{
    const id<MTLCommandBuffer> last = gpu_task;
    send_gpu_task();
    wait_for_gpu_task(last);
    forget_finished_gpu_tasks();
}

/* The pages under way have their own buffers. */
static void select_page_buffers(int number)
{
    for (int i = 0; i < PAGE_BUFFERS; i++)
        *page_buffer_in_use[i] = page_buffers[number % PAGES_UNDER_WAY][i];
}

static void insert_row_vector(float *streams, int position)
{
    const int picture = find_picture(position, position + 1);
    if (picture < 0 || !pictures_in_text[picture].rows) {
        insert_token_vector(streams, text_tokens[position]);
        return;
    }
    const float *row = pictures_in_text[picture].rows + (size_t)(position - pictures_in_text[picture].at) * ROW_WIDTH;
    for (int stream = 0; stream < STREAMS; stream++)
        memcpy(streams + stream * ROW_WIDTH, row, ROW_WIDTH * 4);
}

/* A page is text or picture, never both. */
static int shorten_at_picture_border(int position, int rows)
{
    for (int i = 0; i < picture_count; i++) {
        const int begin = pictures_in_text[i].at, end = begin + pictures_in_text[i].n, border = position < begin ? begin : end;
        if (position < border && position + rows > border)
            rows = border - position;
    }
    return rows;
}

/* ---- the plan of a chapter */

/* The last 128 rows of a text are never split. */
static int compute_chapter_length(int left)
{
    if (left <= chapter_limit)
        return left;
    return left - HALF_PAGE_ROWS < chapter_limit ? left - HALF_PAGE_ROWS : chapter_limit;
}

/* As in the model's own code only the last 128 rows of a text go through the upper layers, and see one another there and the long
   memory of layer 20, which takes every row; fewer, when a tool has said it. */
static int find_first_upper_row(int rows)
{
    const int most = is_tool_output && rows > HALF_PAGE_ROWS ? tool_upper_rows : HALF_PAGE_ROWS;
    return rows > most ? rows - most : 0;
}

/* Returns the number of pages. */
static int plan_pages(int position, int rows, bool is_last)
{
    const int first_upper_row = find_first_upper_row(rows);
    int count = 0, size;
    for (int layer = 0; layer < (is_last ? LAYERS : LOWER_LAYERS + 1); layer++)
        for (int row = layer > LOWER_LAYERS ? first_upper_row : 0; row < rows; row += size) {
            size = rows - row < PAGE_ROWS ? rows - row : PAGE_ROWS;
            if (layer == LOWER_LAYERS && row < first_upper_row && row + size > first_upper_row)
                size = first_upper_row - row;
            size = shorten_at_picture_border(position + row, size);
            page_plan[count].layer = layer;
            page_plan[count].first_row = row;
            page_plan[count].row_count = size;
            page_plan[count].is_complete = layer < LOWER_LAYERS || (is_last && row >= first_upper_row);
            page_plan[count].is_picture = find_picture(position + row, position + row + 1) >= 0;
            page_plan[count].has_choice = !ingest_with_every_expert && position + row + size > exact_ingestion_end;
            page_plan[count].looks_ahead = page_plan[count].has_choice && (layer + 1 < LOWER_LAYERS || (is_last && layer + 1 < LAYERS && row + size == rows));
            count++;
        }
    return count;
}

/* ---- the parts of a page. Three are under way: one begins, one looks back, one gets its experts. So the GPU and the processor's units have something to
   do at every moment: the units make the queries of the first and the answers of the second. */
static void begin_page(int number, bool is_ahead, int position, int first_upper_row)
{
    typeof(page_plan[0]) *page = &page_plan[number];
    const int layer = page->layer, row = page->first_row, rows = page->row_count;
    while (asked_page_count + PAGES_UNDER_WAY <= number)
        look_around();
    select_page_buffers(number);
    page_is_picture = page->is_picture;
    page->has_units = units_help && is_ahead && page->is_complete && rows >= QUARTER_PAGE_ROWS;
    prepare_phrases_for_layer(layer, row + rows);
    if (layer >= 37)
        give_rows_to_small_model(inside(chapter_rows, (uint64_t)row * STREAMS_WIDTH * 4), layer, row - first_upper_row, (uint32_t)rows);
    begin_page_attention(layer, position + row, row, rows, !page->is_complete);
    page_begun_task[number % PAGES_UNDER_WAY] = gpu_task;
    send_gpu_task();
    asked_page_count += !page->has_units && asked_page_count == number;
}

/* A page may begin when the GPU has been sent everything that writes what it reads, and the page that had its buffers has got its experts: unsent is the
   first page whose experts are not chosen yet. */
static bool may_begin(int number, int unsent)
{
    const typeof(page_plan[0]) *page = &page_plan[number], *before = &page_plan[unsent];
    return number <= unsent || (number < unsent + PAGES_UNDER_WAY && (page->layer == before->layer ||
           (page->layer == before->layer + 1 && page->first_row + page->row_count <= before->first_row)));
}

/* Returns whether the units make its answers. */
static bool look_back_with_page(int number, int position, bool with_units)
{
    const typeof(page_plan[0]) *page = &page_plan[number];
    const int layer = page->layer, row = page->first_row, rows = page->row_count;
    select_page_buffers(number);
    page_is_picture = page->is_picture;
    append_page_heads_of_rows(layer, position + row, row, rows, page->has_units ? &unit_queries[number % 2] : NULL);
    atomic_store(&looking_page, number);
    while (page->has_units && asked_page_count <= number)
        look_around();
    wait_for_units(UNIT_QUERIES + number % PAGES_UNDER_WAY);
    if (!with_units || rows < QUARTER_PAGE_ROWS)
        return false;
    pack_page_rows(head_outputs, unit_heads, HEADS * HEAD_WIDTH, (uint32_t)rows);
    page_heads_task = gpu_task;
    send_gpu_task();
    prepare_unit_task(UNIT_OUTPUT_A, layer, unit_heads, attention_middle, rows);
    prepare_unit_task(UNIT_OUTPUT_B, layer, attention_middle, unit_answers, rows);
    return true;
}

static void answer_page(int number, int position, bool with_units)
{
    const typeof(page_plan[0]) *page = &page_plan[number];
    const int layer = page->layer, row = page->first_row, rows = page->row_count;
    select_page_buffers(number);
    page_is_picture = page->is_picture;
    append_page_answer(layer, row, (uint32_t)rows, with_units);
    append_page_router(layer, position + row, row, rows, page->looks_ahead);
    if (units_help && rows >= QUARTER_PAGE_ROWS)
        pack_page_rows(normalized_row, packed_rows, ROW_WIDTH, (uint32_t)rows);   /* for the gates of the shared expert */
    while (page_heads_task)
        look_around();
    wait_for_units(UNIT_OUTPUT_B);
    page_router_task[number % PAGES_UNDER_WAY] = gpu_task;
    send_gpu_task();
}

static void give_page_its_experts(int number, int position)
{
    const typeof(page_plan[0]) *page = &page_plan[number];
    const int layer = page->layer, row = page->first_row, rows = page->row_count, side = number % PAGES_UNDER_WAY;
    const bool with_units = units_help && rows >= QUARTER_PAGE_ROWS;
    if (!page->is_complete)
        return;
    wait_for_gpu_task(page_router_task[side]);
    select_page_buffers(number);
    for (int i = 0; i < 2 && with_units; i++) {
        prepare_unit_task(UNIT_GATE + i, layer, packed_rows, unit_gates[i], rows);
        release_unit_task(UNIT_GATE + i);
    }
    if (with_units && !row && layer + 1 < LOWER_LAYERS) {    /* nobody needs the layer before this one any more: its place is free */
        stop_unpacking();
        atomic_store(&unpacking_layer, layer + 1);
        dispatch_async_f(unpacking_queue, (void *)(intptr_t)(layer + 1), unpack_layer_ahead);
    }
    page_signal = gpu_flag_value + 1;
    if (page->has_choice)
        choose_experts_for_page(layer, rows, position + row, row / PAGE_ROWS);
    bring_experts_for_page(layer, rows);
    collect_deliveries_for_page();
    append_page_experts(layer, (uint32_t)rows);
    if (with_units)
        send_gpu_task();
    append_page_sum(layer, row, rows, with_units);
    wait_for_units(UNIT_GATE);
    wait_for_units(UNIT_UP);
    page_expert_task[side] = gpu_task;
    send_gpu_task();
    if (page->looks_ahead)
        bring_experts_for_next_layer(layer + 1, rows, position + row, row / PAGE_ROWS);
    adapt_to_available_memory(side);
}

static void begin_ingesting(int position, int rows)
{
    phrase_side ^= 1;
    if (phrase_plans[phrase_side].start != position || phrase_plans[phrase_side].count != rows)
        plan_phrases(phrase_side, position, rows);
    for (int row = 0; row < rows; row++) {
        insert_row_vector((float *)cpu_address(chapter_rows) + (size_t)row * STREAMS_WIDTH, position + row);
        if (row < 64)
            prepare_next_phrase();
    }
    adapt_to_available_memory(-1);
    is_ingesting_pages = true;
}

static void finish_ingesting(void)
{
    is_ingesting_pages = false;
    memset(page_lightness, 0, sizeof page_lightness);
    far_words_end = 0;   /* what is written has no far words, wherever it stands */
    pages_are_written = false;
    memset(phrase_plans, 0, sizeof phrase_plans);
    current_layer = LAYERS;
    ticket_number = gpu_flag_value / 2 + 1;
}

/* Reads the tokens from this position on, of a text that ends at text_end. Returns the position behind the last chapter that was read, or -1 minus
   that position when it was stopped. It may pause behind a chapter when other conversations wait. */
static int ingest_chapters(int position, int rows, int text_end, bool may_pause)
{
    const int end = position + rows;
    int light_end = -1;
    double page_begun = 0;
    bool is_paused = false, is_stopped = false;
    ensure_long_memory(end + 2);
    units_help = unit_count > 0;
    gpu_idle_ms = 0;
    text_begun = current_milliseconds();
    for (bool is_first = true; position < end && !is_paused; is_first = false) {
        chapter_limit = may_pause && others_are_generating() ? shared_chapter_limit : CHAPTER_ROWS;
        const int length = compute_chapter_length(end - position);
        is_tool_output = tool_message_start <= position + (is_first ? OWN_WORDS_BEFORE_TOOL : 0) && !ds4_aside && !has_picture_behind(position) &&
            position >= exact_ingestion_end && !ingest_with_every_expert;
        light_end = mark_light_pages(position, length, light_end);
        const int next = position + length, first_upper_row = find_first_upper_row(length);
        const bool is_last = next == end;
        plan_phrases(phrase_side, next, is_last ? 0 : compute_chapter_length(end - next));   /* where the last chapter's were */
        begin_ingesting(position, length);
        best_blocks_first_row = first_upper_row;
        if (first_upper_row)
            oldest_upper_row = position + first_upper_row;
        begun_page_count = asked_page_count = 0;
        far_words_end = is_tool_output ? end - RECENT_ROWS : 0;
        const int page_count = plan_pages(position, length, is_last);
        int unsent = 0;   /* the first page whose experts are not chosen yet */
        for (int page = 0; page < page_count && !is_stopped; page++) {
            while (begun_page_count == page && !may_begin(page, unsent))
                give_page_its_experts(unsent++, position);
            if (begun_page_count == page)
                begin_page(begun_page_count++, false, position, first_upper_row);
            if (!page_plan[page].first_row) {
                if (display_listener)
                    display_listener(display_listener_context, "prefill_display", position + length * page / page_count, text_end);
                is_stopped = is_stop_wanted && is_stop_wanted(stop_wanted_context);
            }
            if (!page_plan[page].is_complete || is_stopped)
                continue;
            if (page_begun > 0)
                reduce_gpu_power(page_begun);
            page_begun = current_milliseconds();
            const bool with_units = look_back_with_page(page, position, units_help && unsent < page);
            if (!with_units)
                answer_page(page, position, false);
            while (unsent < page)
                give_page_its_experts(unsent++, position);
            for (; begun_page_count < page_count && begun_page_count < page + PAGES_UNDER_WAY && may_begin(begun_page_count, unsent); begun_page_count++)
                begin_page(begun_page_count, true, position, first_upper_row);
            if (with_units)
                answer_page(page, position, true);
        }
        while (unsent < page_count && !is_stopped)
            give_page_its_experts(unsent++, position);
        finish_gpu_tasks();
        for (int side = 0; side < PAGES_UNDER_WAY; side++)
            wait_for_units(UNIT_QUERIES + side);
        stop_unpacking();
        begun_page_count = asked_page_count = 0;
        select_page_buffers(0);
        if (is_stopped)
            break;
        if (is_last)
            append_score_operations(inside(chapter_rows, (uint64_t)(length - LAST_ROWS) * STREAMS_WIDTH * 4), inside(chapter_splits, (uint64_t)(length - LAST_ROWS) * SPLIT_BYTES), LAST_ROWS);
        for (int row = first_upper_row; is_last && row < length; row += ROWS_PER_EVALUATION) {
            const int first = length - row < 2 ? length - 2 : row, count = length - first < ROWS_PER_EVALUATION ? length - first : ROWS_PER_EVALUATION;
            show_rows_to_small_model(position + first, count, first - first_upper_row);
            send_gpu_task();
        }
        finish_gpu_tasks();
        position = next;
        if (!is_last)
            oldest_upper_row = next;
        is_paused = !is_last && may_pause && !has_picture_behind(position) && number_of_waiting_conversations();
    }
    finish_ingesting();
    return is_stopped ? -1 - position : position;
}

/* A certain token and a long quotation behind it, through all layers at once. Every row says something of its own here, so the rule of
   writing decides which experts it gets. Their streams stay in chapter_rows. */
static void evaluate_many_rows(int position, int rows)
{
    const double begun = current_milliseconds();
    ensure_long_memory(position + rows);
    begin_ingesting(position, rows);
    pages_are_written = true;
    best_blocks_first_row = 0;
    page_is_picture = false;
    select_page_buffers(0);
    for (int row = 0; row < ROWS_PER_EVALUATION; row++) {
        row_importance[row] = 1;
        row_reach_probability[row] = many_rows_importance;   /* hardly any of them will be the last one that stands */
    }
    for (int layer = 0; layer < LAYERS; layer++) {
        prepare_phrases_for_layer(layer, rows);
        if (layer >= 37)
            give_rows_to_small_model(chapter_rows, layer, 0, (uint32_t)rows);
        begin_page_attention(layer, position, 0, rows, false);
        append_page_heads_of_rows(layer, position, 0, rows, NULL);
        append_page_answer(layer, 0, (uint32_t)rows, false);
        append_page_router(layer, position, 0, rows, false);
        const id<MTLCommandBuffer> first_part = gpu_task;
        send_gpu_task();
        wait_for_gpu_task(first_part);
        page_signal = gpu_flag_value + 1;
        remember_demand(layer, rows, (const int *)cpu_address(chosen_experts), (const float *)cpu_address(chosen_weights), fminf(1, 8.f / (float)rows));
        for (int row = 0; row < rows && !every_expert_required; row += ROWS_PER_EVALUATION)
            choose_experts_for_rows(layer, row, rows - row < ROWS_PER_EVALUATION ? rows - row : ROWS_PER_EVALUATION);
        bring_experts_for_page(layer, rows);
        collect_deliveries_for_page();
        append_page_experts(layer, (uint32_t)rows);
        append_page_sum(layer, 0, rows, false);
        send_gpu_task();
    }
    finish_gpu_tasks();
    finish_ingesting();
    reduce_gpu_power(begun);
}

/* ======== PICTURES ======== antirez's encoder: 32 layers over pieces of 14 x 14 points; three by three pieces become one row of
   the text. Its file is opened and its memory taken only while it looks at a picture. */

/* Where a matrix of the encoder lies in its file. */
static uint64_t find_picture_matrix(const char *form, int layer)
{
    char name[80];
    uint64_t length;
    snprintf(name, sizeof name, form, layer);
    header_cursor = picture_encoder.list;
    header_end = picture_encoder.at + picture_encoder.bytes;
    for (uint64_t i = 0; i < picture_encoder.many; i++) {
        const char *text = parse_header_text(&length);
        const bool is_wanted = is_header_name(text, length, name);
        for (uint64_t dimensions = parse_header_number(4); dimensions; dimensions--)
            parse_header_number(8);
        parse_header_number(4);
        const uint64_t offset = parse_header_number(8);
        if (is_wanted)
            return picture_encoder.data + offset;
    }
    abort_with_message("the image encoder has no %s", name);
    return 0;
}

static GpuLocation picture_matrix(const char *form, int layer)
{
    return (GpuLocation){picture_encoder.b, find_picture_matrix(form, layer)};
}

/* Returns what is wrong, or NULL. */
static const char *open_picture_encoder(const char *path)
{
    struct stat facts;
    uint64_t length;
    void *address = MAP_FAILED;
    const int file = open(path, O_RDONLY);
    if (file >= 0 && !fstat(file, &facts) && facts.st_size >= 500000000)
        address = mmap(NULL, (size_t)facts.st_size, PROT_READ, MAP_SHARED, file, 0);
    if (file >= 0)
        close(file);
    if (address == MAP_FAILED)
        return "the image encoder cannot be read, or it is not complete";
    header_cursor = address;
    header_end = header_cursor + facts.st_size;
    if (parse_header_number(4) != 0x46554747 || parse_header_number(4) != 3) {
        munmap(address, (size_t)facts.st_size);
        return "the image encoder is no model file";
    }
    picture_encoder.at = address;
    picture_encoder.bytes = (uint64_t)facts.st_size;
    picture_encoder.many = parse_header_number(8);
    for (uint64_t count = parse_header_number(8); count; count--) {
        parse_header_text(&length);
        ignore_header_value((uint32_t)parse_header_number(4));
    }
    picture_encoder.list = header_cursor;
    for (uint64_t i = 0; i < picture_encoder.many; i++) {
        parse_header_text(&length);
        for (uint64_t skip = parse_header_number(4) * 8 + 12; skip; skip -= 4)
            parse_header_number(4);
    }
    picture_encoder.data = ((uint64_t)(header_cursor - picture_encoder.at) + 31) / 32 * 32;
    return NULL;
}

static void multiply_picture_matrix(GpuLocation matrix, uint32_t inputs, uint32_t outputs, GpuLocation x, GpuLocation y, uint32_t rows)
{
    begin_operation(PICTURE_MATRIX);
    ATTACH_NUMBERS(0, inputs, outputs, rows);
    ATTACH(1, matrix, x, y);
    attach_scratch(16384);
    execute_groups((rows + 63) / 64, (outputs + 63) / 64, 1, 128, 1);
}

/* One of the kernels that take every number for itself; b and c may be NOWHERE. */
static void change_picture_rows(int kernel, uint32_t width, uint32_t rows, GpuLocation a, GpuLocation b, GpuLocation c)
{
    begin_operation(kernel);
    ATTACH_NUMBERS(0, width, rows);
    ATTACH(1, a, b, c);
    execute_threads(width, rows, 256);
}

/* The model was trained with sixteen bits a number. */
static void round_picture_rows(GpuLocation x, uint32_t width, uint32_t rows)
{
    change_picture_rows(PICTURE_ROUND, width, rows, x, NOWHERE, NOWHERE);
}

static void normalize_picture_rows(GpuLocation weight, GpuLocation x, GpuLocation y, uint32_t rows)
{
    begin_operation(PICTURE_NORMALIZE);
    ATTACH_NUMBERS(0, 1024, rows);
    ATTACH(1, x, weight, y);
    attach_scratch(128);
    execute_groups(rows, 1, 1, 256, 1);
    round_picture_rows(y, 1024, rows);
}

static void append_picture_layer(int layer, const GpuLocation *room, uint32_t rows, uint32_t width)
{
    const GpuLocation x = room[1], y = room[2], both = room[3], queries = room[4], keys = room[5], values = room[6], seen = room[7];
    normalize_picture_rows(picture_matrix("vision.blocks.%d.norm1.weight", layer), x, y, rows);
    multiply_picture_matrix(picture_matrix("vision.blocks.%d.attn.wqkv.weight", layer), 1024, 3072, y, both, rows);
    begin_operation(PICTURE_SPLIT_THREE);
    ATTACH_NUMBERS(0, rows, width);
    ATTACH(1, both, picture_matrix("vision.blocks.%d.attn.wqkv.bias", layer), queries, keys, values);
    execute_groups(rows, 16, 1, 32, 1);
    begin_operation(PICTURE_ATTEND);
    ATTACH_NUMBERS(0, rows);
    ATTACH(1, queries, keys, values, seen);
    attach_scratch(22528);
    execute_groups((rows + 63) / 64, 16, 1, 128, 1);
    round_picture_rows(seen, 1024, rows);
    multiply_picture_matrix(picture_matrix("vision.blocks.%d.attn.wo.weight", layer), 1024, 1024, seen, y, rows);
    change_picture_rows(PICTURE_BIAS_AND_ADD, 1024, rows, y, picture_matrix("vision.blocks.%d.attn.wo.bias", layer), x);
    round_picture_rows(y, 1024, rows);
    send_gpu_task();
    normalize_picture_rows(picture_matrix("vision.blocks.%d.norm2.weight", layer), y, x, rows);
    multiply_picture_matrix(picture_matrix("vision.blocks.%d.mlp.w1.weight", layer), 1024, 5632, x, room[8], rows);
    round_picture_rows(room[8], 5632, rows);
    change_picture_rows(PICTURE_GATE, 2816, rows, room[8], room[9], NOWHERE);
    multiply_picture_matrix(picture_matrix("vision.blocks.%d.mlp.w2.weight", layer), 2816, 1024, room[9], x, rows);
    round_picture_rows(x, 1024, rows);
    change_picture_rows(PICTURE_ADD, 1024, rows, x, y, NOWHERE);
    send_gpu_task();
}

/* The pieces of a picture lie in room[0]; the rows for the model come out in room[11]. */
static void encode_picture_pieces(const GpuLocation *room, uint32_t height, uint32_t width, uint32_t rows)
{
    const uint32_t pieces = height * width;
    round_picture_rows(room[0], 588, pieces);
    multiply_picture_matrix(picture_matrix("vision.patch_embed.proj.weight", 0), 588, 1024, room[0], room[1], pieces);
    change_picture_rows(PICTURE_ADD_BIAS, 1024, pieces, room[1], picture_matrix("vision.patch_embed.proj.bias", 0), NOWHERE);
    round_picture_rows(room[1], 1024, pieces);
    for (int layer = 0; layer < 32; layer++)
        append_picture_layer(layer, room, pieces, width);
    normalize_picture_rows(picture_matrix("vision.norm.weight", 0), room[1], room[2], pieces);
    begin_operation(PICTURE_MERGE_NINE);
    ATTACH_NUMBERS(0, height, width);
    ATTACH(1, room[2], room[10]);
    execute_threads(9216, rows, 256);
    multiply_picture_matrix(picture_matrix("aligner.w1.weight", 0), 9216, ROW_WIDTH, room[10], room[11], rows);
    change_picture_rows(PICTURE_ACTIVATION, ROW_WIDTH, rows, room[11], picture_matrix("aligner.w1.bias", 0), room[12]);
    multiply_picture_matrix(picture_matrix("aligner.w2.weight", 0), ROW_WIDTH, ROW_WIDTH, room[12], room[11], rows);
    change_picture_rows(PICTURE_ADD_BIAS, ROW_WIDTH, rows, room[11], picture_matrix("aligner.w2.bias", 0), NOWHERE);
    round_picture_rows(room[11], ROW_WIDTH, rows);
    finish_gpu_tasks();
}

static bool encode_picture(const ds4_image *image, ds4_vision_embedding *embedding, char *message, size_t message_room)
{
    ds4_deepseek4_image_patches patches = {0};
    memset(embedding, 0, sizeof *embedding);
    if (!picture_encoder.open)
        return !explain_failure(message, message_room, "vision encoder is not loaded");
    if (!ds4_image_preprocess_deepseek41(&patches, image, message, message_room))
        return false;
    const uint32_t height = patches.grid_height, width = patches.grid_width, pieces = height * width;
    const uint32_t rows = ((height + 2) / 3) * ((width + 2) / 3);
    const size_t bytes = (size_t)rows * ROW_WIDTH * 4;
    GpuLocation room[13];
    uint64_t used = 0;
    for (int i = 0; i < 13; i++)
        room[i] = take_room(nil, &used, (uint64_t)(i < 10 ? pieces : rows) * picture_buffer_sizes[i] * 4);
    make_room_for((double)(used + picture_encoder.bytes) / GIBIBYTE);
    const id<MTLBuffer> work = [gpu_device newBufferWithLength:used options:MTLResourceStorageModeShared];
    picture_encoder.b = [gpu_device newBufferWithBytesNoCopy:picture_encoder.at
                                                      length:(picture_encoder.bytes + 16383) / 16384 * 16384
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
    float *data = work && picture_encoder.b ? malloc(bytes) : NULL;
    if (data) {
        for (int i = 0; i < 13; i++)
            room[i].b = work;
        memcpy(cpu_address(room[0]), patches.patches, (size_t)pieces * 588 * 4);
        encode_picture_pieces(room, height, width, rows);
        memcpy(data, cpu_address(room[11]), bytes);
        *embedding = (ds4_vision_embedding){.data = data, .token_count = rows, .layout = 1, .grid_width = patches.llm_grid_width,
            .grid_height = patches.llm_grid_height, .width = image->width, .height = image->height,
            .content_width = patches.content_width, .content_height = patches.content_height};
        memcpy(embedding->fingerprint, image->fingerprint, sizeof embedding->fingerprint);
    }
    picture_encoder.b = nil;
    ds4_deepseek4_image_patches_free(&patches);
    return data || !explain_failure(message, message_room, "no memory for the picture");
}

bool ds4_engine_has_vision(ds4_engine *engine)
{
    return picture_encoder.open;
}

const char *ds4_pack_vision_file(void)
{
    struct stat facts;
    snprintf(vision_file_path, sizeof vision_file_path, "%s/vision/DeepSeek-V4.1-Flash-1214-Vision.gguf", model_folder);
    return !stat(vision_file_path, &facts) && facts.st_size > 500000000 ? vision_file_path : NULL;
}

const char *ds4_engine_set_vision(ds4_engine *engine, const char *path)
{
    const bool is_wanted = path && *path;
    const char *problem = is_wanted && !picture_encoder.at ? open_picture_encoder(path) : NULL;
    picture_encoder.open = is_wanted && !problem;
    return problem;
}

int ds4_engine_vision_encode_file(ds4_engine *engine, const char *path, ds4_vision_embedding *embedding, char *message, size_t message_room)
{
    ds4_image image = {0};
    const bool is_right = ds4_image_decode_file(&image, path, message, message_room) && encode_picture(&image, embedding, message, message_room);
    ds4_image_free(&image);
    return is_right;
}

int ds4_engine_vision_encode_memory(ds4_engine *engine, const uint8_t *bytes, size_t count, ds4_vision_embedding *embedding, char *message,
    size_t message_room)
{
    ds4_image image = {0};
    const bool is_right = ds4_image_decode_memory(&image, bytes, count, message, message_room) && encode_picture(&image, embedding, message, message_room);
    ds4_image_free(&image);
    return is_right;
}

void ds4_vision_embedding_free(ds4_vision_embedding *embedding)
{
    if (!embedding)
        return;
    free(embedding->data);
    memset(embedding, 0, sizeof *embedding);
}

/* Its places in the text are taken; what stands there comes later. */
static void append_picture_places(ds4_tokens *tokens, ds4_vision_span *span, const ds4_vision_embedding *embedding)
{
    *span = (ds4_vision_span){.token_start = (uint32_t)tokens->len, .embedding = *embedding};
    for (uint32_t i = 0; i < embedding->token_count; i++)
        ds4_tokens_push(tokens, PICTURE_WORD);
}

/* The rows of the picture stand between a beginning, the ends of its lines, and an end. */
int ds4_prompt_append_vision(ds4_engine *engine, ds4_tokens *tokens, ds4_vision_span *span, ds4_vision_embedding *embedding, char *message,
    size_t message_room)
{
    ds4_deepseek4_image_layout layout = {0};
    if (!picture_encoder.open || !embedding->data || embedding->layout != 1)
        return !explain_failure(message, message_room, "invalid vision prompt input");
    if (!ds4_deepseek41_image_layout_build(&layout, embedding->grid_height, embedding->grid_width, message, message_room))
        return 0;
    const uint16_t *const marks[5] = {(const uint16_t *)(picture_encoder.at + find_picture_matrix("image_start", 0)), NULL, NULL,
        (const uint16_t *)(picture_encoder.at + find_picture_matrix("image_newline", 0)),
        (const uint16_t *)(picture_encoder.at + find_picture_matrix("image_end", 0))};
    float *rows = malloc((size_t)layout.token_count * ROW_WIDTH * 4);
    if (!rows)
        abort_with_message("no memory for a picture");
    for (uint32_t row = 0, next = 0; row < layout.token_count; row++) {
        const uint16_t *mark = marks[layout.types[row]];
        float *to = rows + (size_t)row * ROW_WIDTH;
        if (!mark)
            memcpy(to, embedding->data + (size_t)layout.perm[next++] * ROW_WIDTH, ROW_WIDTH * 4);
        for (int i = 0; mark && i < ROW_WIDTH; i++)
            ((uint32_t *)to)[i] = (uint32_t)mark[i] << 16;
    }
    free(embedding->data);
    embedding->data = rows;
    embedding->token_count = layout.token_count;
    embedding->layout = embedding->grid_width = embedding->grid_height = 0;
    append_picture_places(tokens, span, embedding);
    memset(embedding, 0, sizeof *embedding);
    ds4_deepseek4_image_layout_free(&layout);
    return 1;
}

/* The same places before anybody has looked at the picture; 'known': an encoded picture whose size is the same. */
int ds4_prompt_plan_deepseek41_image(ds4_engine *engine, ds4_tokens *tokens, ds4_vision_span *span, const uint8_t *bytes, size_t count,
    const ds4_vision_embedding *known, char *message, size_t message_room)
{
    ds4_vision_embedding embedding = {0};
    ds4_deepseek4_image_layout layout = {0};
    uint32_t columns, rows;
    if (!picture_encoder.open)
        return 0;
    if (known) {
        embedding = *known;
        embedding.data = NULL;
        columns = embedding.grid_width;
        rows = embedding.grid_height;
    } else {
        ds4_image image = {0};
        if (!ds4_image_decode_memory(&image, bytes, count, message, message_room))
            return 0;
        const int is_right = ds4_deepseek41_image_grid(&image, &columns, &rows, message, message_room);
        embedding.width = image.width;
        embedding.height = image.height;
        memcpy(embedding.fingerprint, image.fingerprint, sizeof embedding.fingerprint);
        ds4_image_free(&image);
        if (!is_right)
            return 0;
    }
    if (!ds4_deepseek41_image_layout_build(&layout, rows, columns, message, message_room))
        return 0;
    embedding.token_count = layout.token_count;
    embedding.layout = embedding.grid_width = embedding.grid_height = 0;
    ds4_deepseek4_image_layout_free(&layout);
    append_picture_places(tokens, span, &embedding);
    return 1;
}

/* count + 1 texts with a picture between each two. */
int ds4_chat_append_multimodal_message(ds4_engine *engine, ds4_tokens *tokens, const char *role, const char *const *texts,
    ds4_vision_embedding *embeddings, size_t count, ds4_vision_span *spans, char *message, size_t message_room)
{
    const bool is_tool = is_role(role, "tool", "function");
    const int length = tokens->len;
    if (!count) {
        ds4_chat_append_message(engine, tokens, role, texts[0]);
        return 1;
    }
    if (!is_tool && strcmp(role, "user"))
        return !explain_failure(message, message_room, "multimodal messages require a supported user or tool role");
    ds4_tokens_push(tokens, USER);
    if (is_tool)
        append_text_as_tokens("<tool_result>", 13, tokens);
    for (size_t i = 0; i <= count; i++) {
        const char *text = texts[i] ?: "";
        if (is_tool)
            append_tool_text_as_tokens(text, tokens);
        else
            append_text_as_tokens(text, strlen(text), tokens);
        if (i == count || ds4_prompt_append_vision(engine, tokens, &spans[i], &embeddings[i], message, message_room))
            continue;
        for (size_t j = 0; j < i; j++) {   /* the caller gets his pictures back */
            embeddings[j] = spans[j].embedding;
            memset(&spans[j], 0, sizeof spans[j]);
        }
        tokens->len = length;
        return 0;
    }
    if (is_tool)
        append_text_as_tokens("</tool_result>", 14, tokens);
    return 1;
}

/* ======== A CONVERSATION ======== What a layer keeps of the last 128 rows lies in rings of 256, and the long memory in arrays by
   position. So going back up to 128 rows costs nothing, and farther back a bookmark brings the rings back. Bookmarks stand where a text
   that was read has ended. */

static ChoiceRule current_choice_rule(void)
{
    return (ChoiceRule){temperature, top_p, min_p, repetition_penalty, top_k};
}

static int recent_row_count(int length)
{
    return length < RECENT_ROWS ? length : RECENT_ROWS;
}

/* The recent rows have sixteen bits a number, the upper ones of a float. A row that the upper layers do not know is stored as zeros; so a stored conversation
   says by itself where its known rows begin. */
static void copy_rings_into_bookmark(int number)
{
    const int position = bookmarks[number].at, rows = recent_row_count(position);
    for (int layer = 0; layer < ALL_LAYERS; layer++) {
        const uint32_t *ring = cpu_address(recent_keys_values[layer]);
        for (int row = 0; row < rows; row++) {
            const bool is_known = position - rows + row >= (layer < LOWER_LAYERS ? oldest_lower_row : oldest_upper_row);
            for (int i = 0; i < KEY_VALUE_WIDTH; i++)
                bookmarks[number].key_value_rows[layer][row][i] = is_known ? (uint16_t)(ring[(position - rows + row) % RING_ROWS * KEY_VALUE_WIDTH + i] >> 16) : 0;
        }
    }
    for (int i = 0; i < 6; i++)   /* half a pair may wait for the other half */
        memcpy(bookmarks[number].pool[i], (uint8_t *)cpu_address(pair_ring) + (i / 2 + i % 2 * LONG_MEMORIES) * (size_t)PAIR_RING_BYTES +
            ((position - 1) & (RING_ROWS - 2)) * (size_t)2048, 2048);
}

/* Rows that are not known are kept as noughts. */
static int find_first_known_row(int number, int layer)
{
    const int position = bookmarks[number].at;
    int first = position - recent_row_count(position);
    for (const uint16_t *row = bookmarks[number].key_value_rows[layer][0]; first < position && !*row && !memcmp(row, row + 1, 2 * (KEY_VALUE_WIDTH - 1)); row += KEY_VALUE_WIDTH)
        first++;
    return first;
}

static void copy_bookmark_into_rings(int number)
{
    const int position = bookmarks[number].at, rows = recent_row_count(position);
    for (int layer = 0; layer < ALL_LAYERS; layer++) {
        uint32_t *ring = cpu_address(recent_keys_values[layer]);
        for (int row = 0; row < rows; row++)
            for (int i = 0; i < KEY_VALUE_WIDTH; i++)
                ring[(position - rows + row) % RING_ROWS * KEY_VALUE_WIDTH + i] = (uint32_t)bookmarks[number].key_value_rows[layer][row][i] << 16;
    }
    for (int i = 0; i < 6; i++)
        memcpy((uint8_t *)cpu_address(pair_ring) + (i / 2 + i % 2 * LONG_MEMORIES) * (size_t)PAIR_RING_BYTES +
            ((position - 1) & (RING_ROWS - 2)) * (size_t)2048, bookmarks[number].pool[i], 2048);
    session_state.seen = oldest_rewind_position = position;
    oldest_lower_row = find_first_known_row(number, 0);
    oldest_upper_row = find_first_known_row(number, LOWER_LAYERS);
}

/* A question is often asked again with other words: the place where they begin lies a little in front of the bookmark behind the old ones. Returns where the
   reading begins, two or three tokens in front of the place (the last pair of rows is made again), or 0. */
static int find_start_in_front_of(int number, int position)
{
    const int start = (position - 2) & ~1;
    if (bookmarks[number].at <= position || start <= 0 || bookmarks[number].at - start > RECENT_ROWS - least_known_rows || find_picture(start, position) >= 0)
        return 0;
    const int lower = find_first_known_row(number, 0), upper = find_first_known_row(number, LOWER_LAYERS);
    return (!lower || start - lower >= least_known_rows) && (!upper || start - upper >= least_known_rows) ? start : 0;
}

/* The one that would be missed least, by what would have to be read again; going far back is rarer than going back a little. So they lie
   dense near the end and thin at the beginning. */
static int choose_bookmark_to_replace(void)
{
    double least = INFINITY;
    int chosen = 0;
    for (int i = 0; i < BOOKMARK_TOTAL; i++) {
        const int position = bookmarks[i].at;
        int before = 0, behind = text_length;
        if (position == text_length || !position)
            return i;
        for (int j = 0; j < BOOKMARK_TOTAL; j++) {
            if (bookmarks[j].at < position && bookmarks[j].at > before)
                before = bookmarks[j].at;
            if (bookmarks[j].at > position && bookmarks[j].at < behind)
                behind = bookmarks[j].at;
        }
        const double missed = (position - before) * log((text_length - position + 64.) / (text_length - behind + 64.));
        if (missed < least) {
            least = missed;
            chosen = i;
        }
    }
    return chosen;
}

static int save_bookmark(void)
{
    const int number = choose_bookmark_to_replace();
    bookmarks[number].at = text_length;
    copy_rings_into_bookmark(number);
    return number;
}

/* Returns the position from which the text has to be read again to have this one: the place itself as long as its recent rows are there, else what a bookmark
   close by leaves to read, else 512 tokens in front of it. The long memory keeps every place, so nothing but the recent rows has to be made again, and behind so many tokens
   they are what the whole text would have left (1,094 words at twelve such places: .0032 nats away, .0030 when 2,048 tokens are read again; E128). */
static int rewind_to_position(int position)
{
    const int begin = position - reread_rows;
    const bool is_there = position >= oldest_rewind_position;
    int nearest = -1, behind = -1, start = 0;
    remembered_position = 0;
    for (int i = 0; i < BOOKMARK_TOTAL; i++) {
        const int at = bookmarks[i].at;
        if (at > position && (behind < 0 || at < bookmarks[behind].at))
            behind = i;
        if (at && at <= position && (nearest < 0 || at > bookmarks[nearest].at))
            nearest = i;
    }
    if (!is_there && behind >= 0 && (nearest < 0 || position - bookmarks[nearest].at > 16) && (start = find_start_in_front_of(behind, position)))
        copy_bookmark_into_rings(behind);
    for (int i = 0; i < BOOKMARK_TOTAL; i++)
        if (bookmarks[i].at > position)
            bookmarks[i].at = 0;
    if (oldest_upper_row > position)
        oldest_upper_row = position;
    if (is_there)
        return position;
    scored_row_count = 0;
    if (start) {
        oldest_rewind_position = position;
        return start;
    }
    if (begin > 0 && (nearest < 0 || bookmarks[nearest].at < begin) && find_picture(begin, position) < 0) {
        remembered_position = position;
        oldest_lower_row = begin;
        return begin;
    }
    if (nearest < 0) {
        oldest_rewind_position = oldest_lower_row = oldest_upper_row = session_state.seen = 0;
        return 0;
    }
    copy_bookmark_into_rings(nearest);
    return bookmarks[nearest].at;
}

/* Every row that was written counts, also those of predictions that were refused. */
static void remember_overwritten_rows(int end)
{
    if (oldest_rewind_position < end - (RING_ROWS - RECENT_ROWS))
        oldest_rewind_position = end - (RING_ROWS - RECENT_ROWS);
}

static void synchronize_token_list(int from)
{
    if (token_list.len > from)
        token_list.len = from;
    for (int i = token_list.len; i < text_length; i++)
        ds4_tokens_push(&token_list, text_tokens[i]);
}

static void forget_scores(void)
{
    session_state.live = false;
    certain_next_token = -1;
    scored_row_count = 0;
}

/* ---- reading */

/* The chapters that have been read whole stay, and the same text goes on behind them: a client with a time limit began at the first token every time. */
static void keep_interrupted_text(int length, int end)
{
    forget_scores();
    text_length = length > remembered_position ? length : remembered_position;
    session_state.seen = text_length ? end + RING_ROWS : 0;
    oldest_rewind_position = text_length ? end + 1 : 0;   /* none of its recent rows is there */
    remembered_position = 0;
}

/* Reads the tokens from 'start' to 'end': sixteen and more in chapters, whose last page gives the scores, fewer in rows. Returns false
   when it was stopped. */
static bool ingest_tokens(int start, int end, bool may_pause, bool prefix_only)
{
    int position = start;
    if (may_pause && start && start >= oldest_rewind_position) {   /* a new message begins here, and may be replaced by another one */
        text_length = start;
        save_bookmark();
    }
    for (;;) {
        scored_row_count = 0;
        visible_row_count = RECENT_ROWS;
        current_text_kind = identify_text_kind(start - 1);
        for (int row = 0; row < ROWS_PER_EVALUATION; row++)
            row_importance[row] = row_reach_probability[row] = 1;
        if (end - position < 16)
            break;
        const double begun = current_milliseconds();
        user_message_start = ds4_aside ? end : find_start_of_user_message(end);
        ingested_text_end = end;
        exact_ingestion_end = exact_token_count < end ? exact_token_count : end;
        while (ds4_whole && exact_ingestion_end < end && text_tokens[exact_ingestion_end] != USER)
            exact_ingestion_end++;
        position = ingest_chapters(position, end - position, end, may_pause);
        is_tool_output = false;
        if (position < 0) {
            keep_interrupted_text(may_pause ? -1 - position : start, end);
            return false;
        }
        if (position == end)
            break;
        session_state.live = false;
        let_others_generate(&session_state, current_milliseconds() - begun);
    }
    if (end - start > HALF_PAGE_ROWS)
        oldest_rewind_position = prefix_only ? end : end - LAST_ROWS;
    if (position == end && !prefix_only) {   /* the last page has said what comes next */
        session_state.row = LAST_ROWS - 1;
        scored_position = end - LAST_ROWS;
        scored_row_count = LAST_ROWS;
    }
    memset(row_next_chance, 0, sizeof row_next_chance);      /* the last round has left here how sure its words were; these rows know nothing of it */
    price_factor = .03f;
    for (int count; position < end; position += count) {
        const int left = end - position;
        count = left == ROWS_PER_EVALUATION + 1 ? left - 2 : left < ROWS_PER_EVALUATION ? left : ROWS_PER_EVALUATION;   /* never one alone at the end */
        if (count == 1)
            text_tokens[position + 1] = 0;
        evaluate_rows(position, count);
        price_paid = priced_row_count = 0;   /* what these rows wait for does not count for those that are generated */
        session_state.row = count - 1;
        scored_position = position;
        scored_row_count = count;
    }
    price_factor = 1;
    logical_rows += (uint64_t)(end - start);
    text_length = end;
    remembered_position = 0;
    session_state.seen = end + !prefix_only;
    remember_overwritten_rows(session_state.seen);
    session_state.live = !prefix_only;
    certain_next_token = -1;
    return true;
}

static bool ingest_last_tokens(int start, int end)
{
    if (start && text_length < oldest_rewind_position)
        start = rewind_to_position(start);
    return ingest_tokens(start, end, false, false);
}

/* ---- who has the engine: whoever computes has it for himself, and the next one in line waits for his end. Whoever only looks or sets
   something leaves it as it was. */
static void return_from_visit(Conversation **previous)
{
    active_conversation = *previous;
}
#define VISIT(session) \
    Conversation *previous __attribute__((cleanup(return_from_visit))) = active_conversation; \
    active_conversation = (Conversation *)(uintptr_t)(session)

/* The first one in line has it now; if nobody computes for himself, those who want tokens are woken. */
static void give_gpu_to_next(void)
{
    gpu_owner = NULL;
    if (!ds4_wake)
        return;
    if (!waiting_owner_count) {
        if (waiting_round_count)
            ds4_wake(waiting_rounds[0]->task);
        return;
    }
    const int task = waiting_owners[0].task;
    gpu_owner = waiting_owners[0].owner;
    memmove(waiting_owners, waiting_owners + 1, sizeof *waiting_owners * (size_t)--waiting_owner_count);
    ds4_wake(task);
}

static void finish_gpu_ownership(int *unused)
{
    if (!--ownership_depth)
        give_gpu_to_next();
}

static int wait_for_gpu_ownership(const ds4_session *session)
{
    Conversation *const conversation = (Conversation *)(uintptr_t)session;
    if (gpu_owner && gpu_owner != conversation && ds4_sleep) {
        if (waiting_owner_count == CONVERSATION_LIMIT)
            abort_with_message("too many wait for the GPU");
        waiting_owners[waiting_owner_count].owner = conversation;
        waiting_owners[waiting_owner_count++].task = ds4_me();
        while (gpu_owner != conversation)
            ds4_sleep();
    }
    gpu_owner = conversation;
    ownership_depth++;
    enter_conversation(session);
    return 0;
}
#define OWN_GPU(session) int ownership __attribute__((cleanup(finish_gpu_ownership))) = wait_for_gpu_ownership(session)

/* ---- looking */
uint64_t ds4_session_rows_read(ds4_session *session)
{
    VISIT(session);
    return logical_rows;
}

const ds4_tokens *ds4_session_tokens(ds4_session *session)
{
    VISIT(session);
    return &token_list;
}

int ds4_session_pos(ds4_session *session)
{
    VISIT(session);
    return text_length;
}

int ds4_session_ctx(ds4_session *session)
{
    return session->ctx;
}

int ds4_session_common_prefix(ds4_session *session, const ds4_tokens *tokens)
{
    VISIT(session);
    int common = 0;
    while (common < text_length && common < tokens->len && text_tokens[common] == tokens->v[common])
        common++;
    return common;
}

bool ds4_session_checkpoint_valid(const ds4_session *session)
{
    VISIT(session);
    return text_length > 0;
}

/* For whoever chooses between sessions: from which token on this one would have to read a text that shares so many tokens with it. */
int ds4_session_reach(ds4_session *session, int common)
{
    VISIT(session);
    int position = common > reread_rows ? common - reread_rows : 0;
    if (common >= oldest_rewind_position)
        return common;
    for (int i = 0; i < BOOKMARK_TOTAL; i++) {
        const int start = bookmarks[i].at <= common ? bookmarks[i].at : find_start_in_front_of(i, common);
        if (start > position)
            position = start;
    }
    return position;
}

/* ---- going back */
void ds4_session_invalidate(ds4_session *session)
{
    OWN_GPU(session);
    rebuild_token_memory(0);
    forget_scores();
    text_length = token_list.len = picture_count = oldest_rewind_position = oldest_lower_row = oldest_upper_row = remembered_position = session->seen = 0;
    for (int i = 0; i < BOOKMARK_TOTAL; i++)
        bookmarks[i].at = 0;
}

void ds4_session_rewind(ds4_session *session, int length)
{
    OWN_GPU(session);
    if (length >= text_length)
        return;
    if (length <= 0) {
        ds4_session_invalidate(session);
        return;
    }
    while (picture_count && pictures_in_text[picture_count - 1].at >= length)
        picture_count--;
    if (length >= scored_position && length < scored_position + scored_row_count && length >= oldest_rewind_position) {
        rewind_to_position(length);   /* the last evaluation has read these tokens: its rows stay */
        forget_tokens(text_length, length);
        returned_token_count += (uint64_t)(text_length - length);
        text_length = length;
        certain_next_token = -1;
        session->live = length > scored_position;
        session->row = length - scored_position - 1;
        synchronize_token_list(length);
        return;
    }
    const int own_start = own_text_start < length ? own_text_start : length, from = rewind_to_position(length);
    forget_scores();
    if (from < length) {
        rebuild_token_memory(from);
        text_length = from;
        for (int i = 0; i < picture_count; i++)
            if (pictures_in_text[i].at + pictures_in_text[i].n > from && !pictures_in_text[i].rows) {
                synchronize_token_list(from);   /* the caller has to bring it once more */
                return;
            }
        if (!ingest_tokens(from, length, false, false)) {
            rebuild_token_memory(text_length);
            synchronize_token_list(0);
            return;
        }
    }
    text_length = length;
    rebuild_token_memory(length);
    if (from < length) {
        own_text_start = own_start;
        rebuild_listings(own_start);
    }
    synchronize_token_list(length);
}

static void ensure_token_scores(const ds4_session *session)
{
    if (session->live)
        return;
    OWN_GPU(session);
    if (text_length)
        ingest_last_tokens(text_length - 1, text_length);
}

/* Back to this length, with the scores of the next token. False: the caller has to go back in the ordinary way. */
bool ds4_session_rewind_speculative(ds4_session *session, int length)
{
    OWN_GPU(session);
    if (length <= 0 || length > text_length)
        return false;
    ds4_session_rewind(session, length);
    if (text_length != length)
        return false;
    ensure_token_scores(session);
    return session->live;
}

/* ---- taking rows along. The agent has pressed a full conversation together, or a client leaves out what is old: the end of the old text
   is the end of the new one. Its rows need not be read again, for a row knows its place only by an angle: the last 64 numbers of a key turn
   with the position. The new text may lack pieces of the old one; every piece moves by itself, by an even number of places, since some
   layers keep two rows in one. The recent rows come from the bookmark where the last message began. */

/* How many tokens are the same in front of these two places. */
static int count_common_tokens(const int *end_a, const int *end_b, int most)
{
    int count = 0;
    while (count < most && end_a[-1 - count] == end_b[-1 - count])
        count++;
    return count;
}

/* The last bookmark whose tokens stand in the new text, there in front of movable_end. Returns -1 when there is none. */
static int find_movable_bookmark(const ds4_tokens *tokens, int common)
{
    for (int below = text_length + 1;;) {
        int number = -1, best = 0;
        for (int i = 0; i < BOOKMARK_TOTAL; i++)
            if (bookmarks[i].at < below && bookmarks[i].at > common + shortest_movable_text && (number < 0 || bookmarks[i].at > bookmarks[number].at))
                number = i;
        if (number < 0)
            return -1;
        below = bookmarks[number].at;
        for (int end = tokens->len; end > common + shortest_movable_text; end--) {
            const int same = count_common_tokens(tokens->v + end, text_tokens + below, 256);
            if (same > best) {
                best = same;
                movable_end = end;
            }
        }
        if (best >= 24)
            return number;
    }
}

/* From the end to the front: pieces that stand in both texts, and what was left out between them. Returns where the first one begins in the
   new text. */
static int collect_movable_pieces(const ds4_tokens *tokens, int common, int old_end)
{
    int end = movable_end;
    movable_piece_count = 0;
    while (movable_piece_count < 256) {
        const int most = end - common < old_end ? end - common : old_end, same = count_common_tokens(tokens->v + end, text_tokens + old_end, most);
        int left_out = 1;
        end -= same;
        old_end -= same;
        if (same)
            movable_pieces[movable_piece_count++] = (typeof(movable_pieces[0])){end, old_end, same};
        if (end < common + 16)
            break;
        while (left_out < 16384 && left_out < old_end - 16 && memcmp(text_tokens + old_end - left_out - 16, tokens->v + end - 16, 64))
            left_out++;
        if (left_out == 16384 || left_out >= old_end - 16 || (old_end - left_out - end) % 2)
            break;
        old_end -= left_out;
    }
    return end;
}

/* A long memory by its number, its values or its keys. */
static uint8_t *address_of_memory(int memory, int is_key, size_t *place_bytes)
{
    *place_bytes = is_key ? MEMORY_KEY_BYTES : MEMORY_VALUE_BYTES;
    return (uint8_t *)cpu_address(is_key ? long_memory_keys[memory] : long_memory_values[memory]);
}

/* The rows are set aside, for the new text in front of them is read over them. Returns from which token on the new text stands in the old
   one, or 0. */
static int find_movable_rows(const ds4_tokens *tokens, int common)
{
    if (picture_count || !shortest_movable_text || tokens->len + shortest_movable_text > text_length ||
        (relocation_owner && relocation_owner != active_conversation))   /* only where the text has become shorter */
        return 0;
    const int number = find_movable_bookmark(tokens, common);
    if (number < 0)
        return 0;
    const int start = collect_movable_pieces(tokens, common, bookmarks[number].at);
    if (!movable_piece_count || (movable_pieces[0].from - movable_pieces[0].to) % 2 || movable_end - start < shortest_movable_text)
        return 0;
    const int first = movable_pieces[movable_piece_count - 1].from, end = bookmarks[number].at;
    relocation_owner = active_conversation;
    relocated_bookmark = malloc(sizeof *relocated_bookmark);
    *relocated_bookmark = bookmarks[number];
    for (int i = 0; i < 2 * LONG_MEMORIES; i++) {
        const int memory = i / 2, is_paired = memory != 3;
        size_t place_bytes;
        const uint8_t *places = address_of_memory(memory, i % 2, &place_bytes);
        const size_t first_place = (size_t)first >> is_paired, count = ((size_t)(end + is_paired) >> is_paired) - first_place;
        relocated_rows[memory][i % 2] = malloc(count * place_bytes);
        memcpy(relocated_rows[memory][i % 2], places + first_place * place_bytes, count * place_bytes);
    }
    return start;
}

static void discard_moved_rows(void)
{
    for (int i = 0; i < 2 * LONG_MEMORIES; i++) {
        free(relocated_rows[i / 2][i % 2]);
        relocated_rows[i / 2][i % 2] = NULL;
    }
    free(relocated_bookmark);
    relocated_bookmark = NULL;
    relocation_owner = NULL;
}

/* Cosine and sine of the angles by which a row turns when it moves back so many places. */
static void compute_turn(float turn[64], int places, const float *speeds)
{
    for (int i = 0; i < 32; i++) {
        turn[2 * i] = (float)cos(-(double)places * speeds[i]);
        turn[2 * i + 1] = (float)sin(-(double)places * speeds[i]);
    }
}

static void turn_pair(float *a, float *b, const float *turn)
{
    const float x = *a, y = *b;
    *a = x * turn[0] - y * turn[1];
    *b = x * turn[1] + y * turn[0];
}

/* A number of a place in the long memory, as store_in_4_bits in kernels.metal has packed it; and the byte of a scale. */
static float scale_of_byte(int byte, int block)
{
    return block == 32 ? ldexpf(1, byte - 127) : byte < 8 ? (float)byte / 512 : ldexpf((float)(8 + byte % 8), byte / 8 - 10);
}

static int byte_of_scale(float scale, int block)
{
    uint32_t bits;
    memcpy(&bits, &scale, 4);
    return block == 32 ? 127 + (int)ceilf(log2f(scale)) : scale < 1.f / 64 ? (int)lrintf(scale * 512) : (int)((bits + 0x7ffff + (bits >> 20 & 1)) >> 20) - 960;
}

static float number_in_memory(const uint8_t *row, int width, int block, int i)
{
    const int four = row[width / block + i / 2] >> i % 2 * 4;
    return (four & 8 ? -1 : 1) * four_bit_sizes[four & 7] * scale_of_byte(row[i / block], block);
}

/* Rounds it to the nearest of the eight sizes. Returns how far it lies from that. */
static float store_in_memory(uint8_t *row, int width, int block, int i, float number, float scale)
{
    uint8_t *const pair = row + width / block + i / 2;
    int size = 0;
    while (size < 7 && fabsf(number) > scale * (four_bit_sizes[size] + four_bit_sizes[size + 1]) / 2)
        size++;
    *pair = (uint8_t)((i % 2 ? *pair & 15 : 0) | (size | (number < 0) << 3) << i % 2 * 4);
    return fabsf(fabsf(number) - scale * four_bit_sizes[size]);
}

/* The largest number of a block, which sets its scale, counts as this at least. */
static float smallest_block(int block)
{
    return block == 32 ? 1e-30f : .01171875f;
}

/* Its last 64 numbers tell the position: they are turned, and rounded once more. */
static void turn_memory(uint8_t *row, int width, int block, const float *turn)
{
    float x[64], scale = 0;
    for (int i = 0; i < 64; i++)
        x[i] = number_in_memory(row, width, block, width - 64 + i);
    for (int i = 0; i < 64; i += 2)
        turn_pair(&x[i], &x[i + 1], turn + i);
    for (int i = 0; i < 64; i++) {
        const int at = width - 64 + i;
        if (i % block == 0) {
            float highest = smallest_block(block);
            for (int k = i; k < i + block; k++)
                highest = fmaxf(highest, fabsf(x[k]));
            row[at / block] = (uint8_t)byte_of_scale(highest / 6, block);
            scale = scale_of_byte(row[at / block], block);
        }
        store_in_memory(row, width, block, at, x[i], scale);
    }
}

static void move_piece(int number, int first_set_aside)
{
    const int to = movable_pieces[number].to, distance = movable_pieces[number].from - to, count = movable_pieces[number].n;
    float turn[64];
    compute_turn(turn, distance, later_layer_speeds);
    for (int i = 0; i < 2 * LONG_MEMORIES; i++) {
        const int memory = i / 2, is_paired = memory != 3, shift = (distance >> is_paired) - (first_set_aside >> is_paired);
        size_t place_bytes;
        uint8_t *places = address_of_memory(memory, i % 2, &place_bytes);
        for (int place = to >> is_paired; place < (to + count + is_paired) >> is_paired; place++) {
            uint8_t *row = memcpy(places + (size_t)place * place_bytes, relocated_rows[memory][i % 2] + (size_t)(place + shift) * place_bytes, place_bytes);
            turn_memory(row, i % 2 ? SEARCH_WIDTH : KEY_VALUE_WIDTH, i % 2 ? 32 : 16, turn);
        }
    }
}

static void turn_bookmark(int places)
{
    /* The pieces run from the end back. Only the surviving rows of the old window have keys here.
       A deletion moves an earlier piece to the right within the window. Take the later pieces first. */
    float turn[64], pair[2];
    int end = RECENT_ROWS;
    for (int p = 0; p < movable_piece_count && end; p++) {
        const int distance = movable_pieces[p].from - movable_pieces[p].to, shift = places - distance;
        const int first = end - movable_pieces[p].n > shift ? end - movable_pieces[p].n : shift;
        if (first >= end)
            break;
        for (int layer = 0; layer < ALL_LAYERS; layer++) {
            uint16_t (*rows)[KEY_VALUE_WIDTH] = relocated_bookmark->key_value_rows[layer];
            if (shift)
                memmove(rows + first, rows + first - shift, (size_t)(end - first) * sizeof *rows);
            compute_turn(turn, distance, rotation_speeds(layer));
            for (int row = first; row < end; row++)
                for (int k = 0; k < 64; k += 2) {
                    uint16_t *halves = rows[row] + KEY_VALUE_WIDTH - 64 + k;
                    if (!(halves[0] | halves[1]))
                        continue;   /* missing rows must stay all bits zero, including the sign */
                    uint32_t bits[2] = {(uint32_t)halves[0] << 16, (uint32_t)halves[1] << 16};
                    memcpy(pair, bits, 8);
                    turn_pair(&pair[0], &pair[1], turn + k);
                    memcpy(bits, pair, 8);
                    for (int i = 0; i < 2; i++)
                        halves[i] = (uint16_t)((bits[i] + 0x7fff + (bits[i] >> 16 & 1)) >> 16);
                }
        }
        end = first;
    }
    if (end)
        for (int layer = 0; layer < ALL_LAYERS; layer++)
            memset(relocated_bookmark->key_value_rows[layer], 0, (size_t)end * KEY_VALUE_WIDTH * sizeof(uint16_t));
}

/* The new text has been read up to the first piece. */
static void relocate_rows(void)
{
    for (int i = movable_piece_count - 1; i >= 0; i--)
        move_piece(i, movable_pieces[movable_piece_count - 1].from);
    turn_bookmark(movable_pieces[0].from - movable_pieces[0].to);
    text_length = movable_end;
    const int number = save_bookmark();
    relocated_bookmark->at = movable_end;
    bookmarks[number] = *relocated_bookmark;
    copy_bookmark_into_rings(number);
    forget_scores();
    discard_moved_rows();
}

/* ---- the text of a conversation becomes this one: what both share stays, the rest is read */

/* ds4-agent begins every conversation with the same words but for one, the level of thinking. What the full model keeps of them in its long memory lies in the
   pack (how many words, how many levels, the words, those of the levels; then for each level values and keys of each memory) and takes the place of what this
   one has read. */
enum { PLACE_OF_THINKING_LEVEL = 8 };
static void take_known_beginning(int from)
{
    const int32_t *known = (const int32_t *)model_files[BEGINNING].at + 2;
    const int length = known[-2], level_count = known[-1];
    int level = 0;
    if (from >= length || text_length < length)
        return;
    while (level < level_count && known[length + level] != text_tokens[PLACE_OF_THINKING_LEVEL])
        level++;
    for (int i = 0; i < length; i++)
        if (level == level_count || (text_tokens[i] != known[i] && i != PLACE_OF_THINKING_LEVEL))
            return;
    const uint8_t *rows = (const uint8_t *)(known + length + level_count) + (size_t)(level * (length + 3 * (length / 2))) * (MEMORY_VALUE_BYTES + MEMORY_KEY_BYTES);
    for (int i = 0; i < 2 * LONG_MEMORIES; i++) {
        size_t bytes;
        uint8_t *const places = address_of_memory(i / 2, i % 2, &bytes);
        bytes *= (size_t)(i / 2 == 3 ? length : length / 2);
        memcpy(places, rows, bytes);
        rows += bytes;
    }
}

static int synchronize_text(ds4_session *session, const ds4_tokens *tokens, char *message, size_t message_room)
{
    const int length = tokens->len;
    if (length >= session->ctx)
        return explain_failure(message, message_room, "the text has %d tokens, the context %d", length, session->ctx);
    if (length < 1)
        return explain_failure(message, message_room, "nothing to read");
    if (!extend_long_memory(length))
        return explain_failure(message, message_room, "this Mac has no memory left for a text of %d tokens", length);
    if (!text_length)
        ds4_session_restore_system(session, tokens, false);
    int common = ds4_session_common_prefix(session, tokens);
    if (common == length && common < text_length) {   /* the same text once more, behind an answer */
        ds4_session_rewind(session, length);
        common = ds4_session_common_prefix(session, tokens);
    }
    if (common == length) {
        ensure_token_scores(session);
        return 0;
    }
    const int moved = find_movable_rows(tokens, common), begin = common < text_length || !session->live ? rewind_to_position(common) : common;
    const int from = moved == common && moved ? moved : begin;
    if (from < text_length)
        rebuild_token_memory(from);
    pending_exit_position = certain_next_token = -1;
    text_length = from;
    for (int i = 0; i < picture_count; i++)
        if (pictures_in_text[i].at + pictures_in_text[i].n > from && !pictures_in_text[i].rows)
            return explain_failure(message, message_room, "the picture has to be looked at again");
    memcpy(text_tokens + from, tokens->v + from, sizeof(int) * (size_t)(length - from));
    if (ingest_listener)
        ingest_listener(ingest_listener_context, "prefill_chunk", from, length);
    synchronize_token_list(from);
    int stop = moved;
    /* Read a new header on its own. The second read saves its starting state
       before any user text is ingested, even if that text is many pages long. */
    bool prefix_only = false;
    if (!from && !stop && !picture_count && !ds4_whole && !ds4_aside) {
        int end = 0;
        while (end < length && text_tokens[end] != USER && text_tokens[end] != ASSISTANT)
            end++;
        if (end >= RECENT_ROWS && end < length && text_tokens[end] == USER && !starts_tool_result(end, length)) {
            stop = end;
            prefix_only = true;
        }
    }
    bool is_read = from >= (stop ? stop : length) || ingest_tokens(from, stop ? stop : length, true, prefix_only);
    if (is_read && moved)
        relocate_rows();
    if (is_read && stop && text_length < length)
        is_read = ingest_tokens(text_length, length, true, false);
    if (!is_read) {
        if (relocation_owner == active_conversation)
            discard_moved_rows();
        rebuild_token_memory(text_length);
        synchronize_token_list(0);
        explain_failure(message, message_room, "interrupted");
        return DS4_SESSION_SYNC_INTERRUPTED;
    }
    take_known_beginning(from);
    synchronize_token_list(from);
    if (common > from)
        rebuild_token_memory(common);
    for (int i = common; i < text_length; i++)
        memorize_generated_token(i, NULL);
    collect_listings(common, text_length);
    own_text_start = text_length;
    save_bookmark();
    shorten_long_memory();
    if (ingest_listener)
        ingest_listener(ingest_listener_context, "prefill_chunk", length, length);
    return 0;
}

static bool is_same_picture(int number, const ds4_vision_span *span)
{
    return pictures_in_text[number].n == (int)span->embedding.token_count &&
           !memcmp(pictures_in_text[number].sign, span->embedding.fingerprint, sizeof pictures_in_text[number].sign);
}

/* A picture at position j cannot change the state before j. A missing image and a moved one both count. */
static int picture_prefix(const ds4_vision_span *spans, size_t count)
{
    int same = 0;
    while (same < picture_count && same < (int)count && pictures_in_text[same].at == (int)spans[same].token_start && is_same_picture(same, &spans[same]))
        same++;
    int unchanged = text_length;
    if (same < picture_count && pictures_in_text[same].at < unchanged)
        unchanged = pictures_in_text[same].at;
    if (same < (int)count && (int)spans[same].token_start < unchanged)
        unchanged = (int)spans[same].token_start;
    return unchanged;
}

int ds4_session_content_reach(ds4_session *session, int common, const ds4_vision_span *spans, size_t count)
{
    VISIT(session);
    if (!common || count > PICTURE_LIMIT)
        return 0;
    const int images = picture_prefix(spans, count);
    return ds4_session_reach(session, common < images ? common : images);
}

/* The places of pictures look alike in the text: what tells them apart is the picture's fingerprint. */
int ds4_session_sync_multimodal(ds4_session *session, const ds4_tokens *tokens, const ds4_vision_span *spans, size_t count, char *message, size_t message_room)
{
    OWN_GPU(session);
    if (count > PICTURE_LIMIT)
        return explain_failure(message, message_room, "more than %d pictures", PICTURE_LIMIT);
    const int unchanged = picture_prefix(spans, count);
    if (unchanged < text_length) {
        const int shared = ds4_session_common_prefix(session, tokens);
        ds4_session_rewind(session, shared < unchanged ? shared : unchanged);
    }
    picture_count = (int)count;
    for (size_t i = 0; i < count; i++) {
        pictures_in_text[i].at = (int)spans[i].token_start;
        pictures_in_text[i].n = (int)spans[i].embedding.token_count;
        pictures_in_text[i].rows = spans[i].embedding.data;
        memcpy(pictures_in_text[i].sign, spans[i].embedding.fingerprint, sizeof pictures_in_text[i].sign);
    }
    const int problem = synchronize_text(session, tokens, message, message_room);
    for (int i = 0; i < picture_count; i++)
        pictures_in_text[i].rows = NULL;
    return problem;
}

int ds4_session_sync(ds4_session *session, const ds4_tokens *tokens, char *message, size_t message_room)
{
    return ds4_session_sync_multimodal(session, tokens, NULL, 0, message, message_room);
}

ds4_session_rewrite_result ds4_session_rewrite_from_common(ds4_session *session, const ds4_tokens *tokens, int common, char *message, size_t message_room)
{
    return ds4_session_sync(session, tokens, message, message_room) ? DS4_SESSION_REWRITE_ERROR : DS4_SESSION_REWRITE_OK;
}

/* ---- one token */
static void set_choice_rule(float new_temperature, int new_top_k, float new_top_p, float new_min_p)
{
    temperature = new_temperature;
    top_k = new_top_k;
    top_p = new_top_p <= 0 ? 1 : new_top_p;
    min_p = new_min_p;
}

static const float *scores_of_next_token(void)
{
    return current_token_scores() + (size_t)session_state.row * VOCABULARY_SIZE;
}

int ds4_session_argmax_excluding(ds4_session *session, int excluded)
{
    ensure_token_scores(session);
    VISIT(session);
    const float *scores = discourage_said_tokens(scores_of_next_token(), 0, 0);
    for (;;) {
        int best = -1;
        for (int token = 0; token < VOCABULARY_SIZE; token++)
            if (token != excluded && (best < 0 || scores[token] > scores[best]))
                best = token;
        if (!text_length || !repeats_end_of_token(text_tokens[text_length - 1], best))
            return best;
        scores = exclude_token(scores, best);
    }
}

int ds4_session_argmax(ds4_session *session)
{
    return ds4_session_argmax_excluding(session, -1);
}

/* The first token of a round stands under the same rules as the others. What was drawn behind the last one still counts if the caller has not
   changed how he wants it drawn. */
int ds4_session_sample(ds4_session *session, float new_temperature, int new_top_k, float new_top_p, float new_min_p, uint64_t *dice)
{
    ensure_token_scores(session);
    VISIT(session);
    set_choice_rule(new_temperature, new_top_k, new_top_p, new_min_p);
    const ChoiceRule rule = current_choice_rule();
    if (certain_next_token >= 0 && !memcmp(&rule, &rule_of_next_token, sizeof rule))
        return certain_next_token;
    pending_exit_position = certain_next_token = -1;
    if (dice && *dice)
        random_state = *dice;
    const float *scores = select_tokens_without_echo(discourage_said_tokens(scores_of_next_token(), 0, 0),
        text_length ? text_tokens[text_length - 1] : -1, &large_model_choice);
    avoid_repetition(text_length, scores, &large_model_choice);
    const int token = choose_token(&large_model_choice);
    if (dice)
        *dice = random_state;
    return token;
}

int ds4_session_eval(ds4_session *session, int token, char *message, size_t message_room)
{
    OWN_GPU(session);
    if (text_length >= session->ctx)
        return explain_failure(message, message_room, "the context is full");
    if (text_length >= scored_position && text_length < scored_position + scored_row_count && text_tokens[text_length] == token) {
        memorize_token(text_length, token_cost[text_length]);   /* it was taken back and is given again */
        session->row = text_length++ - scored_position;
        session->live = true;
        certain_next_token = -1;
        reused_token_count++;
        synchronize_token_list(text_length - 1);
        return 0;
    }
    ensure_token_scores(session);
    if (token != certain_next_token)
        pending_exit_position = -1;
    text_tokens[text_length] = token;
    memorize_generated_token(text_length, text_length ? scores_of_next_token() : NULL);
    ingest_last_tokens(text_length, text_length + 1);
    synchronize_token_list(text_length - 1);
    return 0;
}

/* ======== SEVERAL CONVERSATIONS ======== in one evaluation, each with its own memory, text and dice. An evaluation costs some 25 ms and 11 more
   for every row, so the certain token of one more conversation always counts. */

/* The scores of whoever had the engine go with him. */
static size_t size_of_live_scores(void)
{
    const int rows = session_state.row + 1 > scored_row_count ? session_state.row + 1 : scored_row_count;
    return (size_t)rows * VOCABULARY_SIZE * 4;
}

static void leave_conversation(void)
{
    if (!scores_owner)
        return;
    active_conversation = scores_owner;
    if (session_state.live || scored_row_count)
        memcpy(preserved_scores, scores_of_row(0), size_of_live_scores());
    scores_owner = NULL;
}

/* From here on the engine works for this one. A session is the first thing in its conversation. */
static void enter_conversation(const ds4_session *session)
{
    Conversation *const conversation = (Conversation *)(uintptr_t)session;
    if (conversation != scores_owner) {
        leave_conversation();
        active_conversation = scores_owner = conversation;
        if (session_state.live || scored_row_count)
            memcpy(cpu_address(token_scores), preserved_scores, size_of_live_scores());
        next_phrase_position = announced_phrase_position = -1;
    }
    active_conversation = conversation;
}

/* ---- a round for one of them */
static void take_wishes(const ds4_round *round)
{
    set_choice_rule(round->temperature, round->top_k, round->top_p, round->min_p);
    if (round->rng && *round->rng)
        random_state = *round->rng;
}

/* The certain token goes in. Returns 0, or the row in which the last evaluation has read it already. */
static int append_first_token(ds4_session *session, int token)
{
    const int position = text_length;
    const bool is_evaluated = position > scored_position && position < scored_position + scored_row_count && text_tokens[position] == token;
    text_tokens[position] = token;
    if (token != certain_next_token)
        pending_exit_position = -1;
    memorize_generated_token(position, position ? scores_of_next_token() : NULL);
    return is_evaluated ? position - scored_position : 0;
}

/* The tokens of a round are handed over. rows: so many have been written into the rings. */
static void deliver_tokens(ds4_round *round, int position, int count, int rows)
{
    ds4_session *const session = round->session;
    text_length = position + count;
    if (rows)
        session->seen = position + rows;
    remember_overwritten_rows(session->seen);
    session->row = last_scored_row;
    session->live = true;
    certain_next_token = text_tokens[text_length];
    rule_of_next_token = current_choice_rule();
    if (round->rng)
        *round->rng = random_state;
    memcpy(round->out, text_tokens + position, sizeof(int) * (size_t)count);
    for (int i = 0; i < count; i++)
        if (round->out[i] == round->eos) {
            count = i + 1;
            ds4_session_rewind(session, position + count);
        }
    synchronize_token_list(position);
    round->got = count;   /* last: from now on the conversation goes its own way */
}

/* Returns how many tokens may still come, or 0 when the context is full. */
static int begin_round(ds4_round *round, char *message, size_t message_room)
{
    int room = round->session->ctx - text_length;
    room = round->most < room ? round->most : room;
    room = round->cap < room ? round->cap : room;
    if (room < 1) {
        explain_failure(message, message_room, "the context is full");
        round->got = -1;
        return 0;
    }
    if (!round->session->live && text_length) {
        enter_conversation(round->session);
        ingest_last_tokens(text_length - 1, text_length);
    }
    take_wishes(round);
    return room;
}

static void generate_for_one(ds4_round *round, char *message, size_t message_room)
{
    OWN_GPU(round->session);
    const int room = begin_round(round, message, message_room);
    if (!room)
        return;
    const int position = text_length, row = append_first_token(round->session, round->first);
    const int count = row ? reuse_evaluated_rows(row, room) : generate_some_tokens(position, room);
    deliver_tokens(round, position, count, row ? 0 : current_row_count);
}

/* ---- a round for up to six of them */

/* What needs no evaluation, or one of its own, goes first. Returns whether this one takes part in the common one. */
static bool prepare_common_round(ds4_round *round, int number, int *problem, char *message, size_t message_room)
{
    active_conversation = gpu_owner = (Conversation *)round->session;
    const int room = begin_round(round, message, message_room);
    if (!room) {
        *problem = 1;
        return false;
    }
    const int position = text_length, row = append_first_token(round->session, round->first);
    if (row) {
        deliver_tokens(round, position, reuse_evaluated_rows(row, room), 0);
        return false;
    }
    current_text_kind = identify_text_kind(position);
    detect_repetition(position);
    quotation_sources[number] = find_quotation(position, room, &quotation_token_counts[number], &quotation_kinds[number]);
    if (quotation_token_counts[number] > 5) {
        enter_conversation(round->session);
        const int count = verify_long_quotation(position, quotation_sources[number], quotation_token_counts[number], quotation_kinds[number]);
        deliver_tokens(round, position, count, current_row_count);
        return false;
    }
    prepared_rounds[number].at = position;
    prepared_rounds[number].random_state = random_state;
    prepared_rounds[number].way = current_text_kind;
    remaining_tokens[number] = room;
    served_rounds[number] = round;
    return true;
}

static void enter_common_round(int number)
{
    active_conversation = gpu_owner = (Conversation *)served_rounds[number]->session;
    take_wishes(served_rounds[number]);
    random_state = prepared_rounds[number].random_state;
    current_text_kind = prepared_rounds[number].way;
}

/* Everybody brings his certain token, and quoted ones; the small model predicts only in tool calls of two, where four of five stand. */
static void generate_common_round(int count)
{
    int kind = 0, rows = 0;
    leave_conversation();
    for (int i = 0; i < count; i++) {
        enter_common_round(i);
        kind = current_text_kind > kind ? current_text_kind : kind;
        const int left = ROWS_PER_EVALUATION - rows - (count - i - 1) * (ROWS_PER_EVALUATION / count);
        const bool may_predict = quotation_token_counts[i] || count == 1 || (count == 2 && current_text_kind == IS_TOOL_CALL);
        const int most = !may_predict ? 1 : left < remaining_tokens[i] ? left : remaining_tokens[i];
        prepared_rounds[i] = prepare_predictions(prepared_rounds[i].at, most, rows, quotation_sources[i], quotation_token_counts[i],
            quotation_kinds[i], count == 1, false);
        rows += prepared_rounds[i].k;
    }
    evaluated_part_count = evaluated_row_count = 0;
    for (int i = 0; i < count; i++) {
        active_conversation = (Conversation *)served_rounds[i]->session;
        add_rows_of_conversation(prepared_rounds[i].at, prepared_rounds[i].k);
    }
    const double begun = current_milliseconds();
    current_text_kind = kind;
    evaluate_prepared_rows();
    memset(row_is_inside_word, 0, sizeof row_is_inside_word);
    memcpy(missing_cost_copy, missing_cost_of_row, sizeof missing_cost_copy);
    large_model_ms += current_milliseconds() - begun;
    generation_round_count++;
    for (int i = 0; i < count; i++) {
        active_conversation = (Conversation *)served_rounds[i]->session;
        memcpy(preserved_scores, scores_of_row(prepared_rounds[i].row), (size_t)prepared_rounds[i].k * VOCABULARY_SIZE * 4);
    }
    for (int i = 0; i < count; i++) {
        leave_conversation();
        enter_common_round(i);
        session_state.row = 0;
        session_state.live = false;
        current_row_count = prepared_rounds[i].k < 2 ? 2 : prepared_rounds[i].k;
        const int accepted = verify_predictions(&prepared_rounds[i], preserved_scores[0], false, false);
        deliver_tokens(served_rounds[i], prepared_rounds[i].at, accepted, current_row_count);
    }
    leave_conversation();
}

/* The caller has the engine. Returns 1 when one of them could not go on. */
static int generate_for_several(ds4_round **rounds, int count, char *message, size_t message_room)
{
    int problem = 0;
    for (int first = 0; first < count; first += ROWS_PER_EVALUATION) {
        const int some = count - first < ROWS_PER_EVALUATION ? count - first : ROWS_PER_EVALUATION;
        int common = 0;
        if (some == 1) {
            gpu_owner = (Conversation *)rounds[first]->session;
            generate_for_one(rounds[first], message, message_room);
            continue;
        }
        first_served++;
        for (int i = 0; i < some; i++) {
            ds4_round *round = rounds[first + (i + first_served) % some];
            common += prepare_common_round(round, common, &problem, message, message_room);
        }
        if (common)
            generate_common_round(common);
    }
    return problem;
}

/* ---- the line at the GPU. Who wants tokens says so and waits. Whoever finds the GPU free lets the others that are awake say what they want, then
   takes all of them into one evaluation. A long text that is read stops between two chapters while somebody stands here. */
static void serve_waiting_conversations(void)
{
    const int count = waiting_round_count;
    Conversation *const previous_owner = gpu_owner;
    memcpy(rounds_being_served, waiting_rounds, sizeof *rounds_being_served * (size_t)count);
    waiting_round_count = 0;
    if (!ownership_depth++)
        gpu_owner = (Conversation *)rounds_being_served[0]->session;
    generate_for_several(rounds_being_served, count, waiting_error, sizeof waiting_error);
    for (int i = 0; i < count && ds4_wake; i++)
        ds4_wake(rounds_being_served[i]->task);
    if (--ownership_depth)
        gpu_owner = previous_owner;
    else
        give_gpu_to_next();
}

int ds4_session_eval_speculative(ds4_session *session, int first, int most, int end_token, float wanted_temperature, int wanted_top_k, float wanted_top_p,
    float wanted_min_p, uint64_t *dice, int *tokens, int token_room, char *message, size_t message_room)
{
    ds4_round round = {.session = session, .first = first, .most = most, .eos = end_token, .top_k = wanted_top_k, .temperature = wanted_temperature,
        .top_p = wanted_top_p, .min_p = wanted_min_p, .rng = dice, .out = tokens, .cap = token_room, .got = STILL_WAITING, .task = ds4_me ? ds4_me() : 0};
    waiting_rounds[waiting_round_count++] = &round;
    ((Conversation *)session)->last_generation_time = current_milliseconds();
    while (round.got == STILL_WAITING) {
        if (gpu_owner) {
            ds4_sleep();
            continue;
        }
        if (open_conversation_count > 1 && ds4_yield)
            ds4_yield();
        if (round.got == STILL_WAITING && !gpu_owner)
            serve_waiting_conversations();
    }
    if (round.got < 0)
        explain_failure(message, message_room, "%s", waiting_error);
    return round.got;
}

int ds4_sessions_eval_rounds(ds4_round *rounds, int count, char *message, size_t message_room)
{
    if (count > CONVERSATION_LIMIT)
        return explain_failure(message, message_room, "too many conversations");
    if (count < 1)
        return 0;
    for (int i = 0; i < count; i++)
        requested_rounds[i] = rounds + i;
    OWN_GPU(rounds[0].session);
    return generate_for_several(requested_rounds, count, message, message_room);
}

static int number_of_waiting_conversations(void)
{
    return waiting_round_count + waiting_owner_count;
}

static bool others_are_generating(void)
{
    if (number_of_waiting_conversations())
        return true;
    for (int i = 0; i < CONVERSATION_LIMIT && open_conversation_count > 1; i++)
        if (conversations[i] && conversations[i] != active_conversation && conversations[i]->is_open &&
            current_milliseconds() - conversations[i]->last_generation_time < 3000)
            return true;
    return false;
}

void ds4_read_pieces(int tokens)
{
    shared_chapter_limit = tokens < PAGE_ROWS ? PAGE_ROWS : tokens > CHAPTER_ROWS ? CHAPTER_ROWS : tokens / PAGE_ROWS * PAGE_ROWS;
}

/* Between two chapters of a long text: the others have their turn, for half the time this one had. */
static void let_others_generate(const ds4_session *session, double chapter_ms)
{
    if (waiting_owner_count) {
        const int depth = ownership_depth;
        if (waiting_round_count)
            serve_waiting_conversations();
        ownership_depth = 0;
        give_gpu_to_next();
        wait_for_gpu_ownership(session);
        ownership_depth = depth;
    }
    const double end = current_milliseconds() + chapter_ms / 2;
    while (waiting_round_count && current_milliseconds() < end) {
        serve_waiting_conversations();
        if (ds4_yield)
            ds4_yield();
    }
    enter_conversation(session);
}

/* ======== A CONVERSATION AS A FILE ======== eight numbers, the text, the last recent rows, the long memory, the scores of the next token, its rule,
   the pictures. SAVED_LIVE: 1 with scores, and 2 for every picture. */
enum { SAVED_LENGTH = 2, SAVED_VOCABULARY, SAVED_LIVE, SAVED_NEXT_TOKEN, SAVED_OWN_START, SAVED_EXIT_START, SAVED_PICTURE_BYTES = 40 };

/* While a text is read, the pictures further on are known already. */
static int count_pictures_before(int position)
{
    int count = picture_count;
    while (count && pictures_in_text[count - 1].at >= position)
        count--;
    return count;
}

static uint64_t compute_saved_size(int length, bool is_live, uint64_t bytes_per_place)
{
    const uint64_t tokens = (uint64_t)length, places = 3 * (tokens / 2) + tokens;
    return 32 + 8 + 20 * tokens + ALL_LAYERS * (uint64_t)recent_row_count(length) * KEY_VALUE_WIDTH * 2 + sizeof bookmarks[0].pool +
           bytes_per_place * places + (is_live ? 4ull * VOCABULARY_SIZE : 0);
}

uint64_t ds4_session_payload_bytes(ds4_session *session)
{
    VISIT(session);
    if (!text_length || text_length < oldest_rewind_position)
        return 0;
    return compute_saved_size(text_length, session->live, MEMORY_VALUE_BYTES + MEMORY_KEY_BYTES) + (session->live && certain_next_token >= 0 ? sizeof rule_of_next_token : 0) +
           SAVED_PICTURE_BYTES * (uint64_t)count_pictures_before(text_length);
}

/* One function for both directions, so that a part which is left out is left out in both. */
static bool transfer(FILE *file, void *address, uint64_t bytes, bool is_loading)
{
    return (is_loading ? fread(address, 1, bytes, file) : fwrite(address, 1, bytes, file)) == bytes;
}

/* Until version 7 the long memory lay in halves. Its numbers had four bits already, so the scale of a block is its largest number divided by one of seven
   sizes. Where none fits (rows that have been turned) they are rounded. */
static void pack_memory(uint8_t *row, const __fp16 *numbers, int width, int block)
{
    for (int first = 0; first < width; first += block) {
        float highest = smallest_block(block), error = 1;
        for (int i = first; i < first + block; i++)
            highest = fmaxf(highest, fabsf((float)numbers[i]));
        for (int size = 7; size >= 0 && error > 0; size--) {
            row[first / block] = (uint8_t)byte_of_scale(highest / four_bit_sizes[size ? size : 7], block);
            const float scale = scale_of_byte(row[first / block], block);
            error = 0;
            for (int i = first; i < first + block; i++)
                error += store_in_memory(row, width, block, i, numbers[i], scale);
        }
    }
}

static bool load_halves(FILE *file, uint8_t *row, uint64_t places, int width, int block)
{
    const uint64_t most = sizeof payload_copy_buffer / 2 / (uint64_t)width;
    for (uint64_t some; places; places -= some) {
        some = places < most ? places : most;
        if (!transfer(file, payload_copy_buffer, some * (uint64_t)width * 2, true))
            return false;
        for (uint64_t i = 0; i < some; i++, row += width / block + width / 2)
            pack_memory(row, (const __fp16 *)(const void *)payload_copy_buffer + i * (uint64_t)width, width, block);
    }
    return true;
}

static bool transfer_conversation(FILE *file, int bookmark, int length, float *scores, bool is_loading, bool is_packed, double *exit)
{
    const uint64_t tokens = (uint64_t)length;
    bool is_right = transfer(file, text_tokens, 4 * tokens, is_loading) && transfer(file, token_cost, 4 * tokens, is_loading) &&
                    transfer(file, token_evidence, 4 * tokens, is_loading) && transfer(file, exit_probability, 8 * tokens, is_loading) &&
                    transfer(file, exit, 8, is_loading);
    for (int layer = 0; layer < ALL_LAYERS; layer++)
        is_right = is_right && transfer(file, bookmarks[bookmark].key_value_rows[layer], (uint64_t)recent_row_count(length) * KEY_VALUE_WIDTH * 2, is_loading);
    is_right = is_right && transfer(file, bookmarks[bookmark].pool, sizeof bookmarks[bookmark].pool, is_loading);
    for (int memory = 0; memory < LONG_MEMORIES; memory++) {
        const uint64_t places = memory == 3 ? tokens : tokens / 2;
        uint8_t *const values = (uint8_t *)cpu_address(long_memory_values[memory]), *const keys = (uint8_t *)cpu_address(long_memory_keys[memory]);
        is_right = is_right && (is_packed
            ? transfer(file, values, MEMORY_VALUE_BYTES * places, is_loading) && transfer(file, keys, MEMORY_KEY_BYTES * places, is_loading)
            : load_halves(file, values, places, KEY_VALUE_WIDTH, 16) && load_halves(file, keys, places, SEARCH_WIDTH, 32));
    }
    return is_right && (!scores || transfer(file, scores, 4 * VOCABULARY_SIZE, is_loading));
}

static bool transfer_pictures(FILE *file, int count, bool is_loading)
{
    bool is_right = true;
    for (int i = 0; i < count; i++)
        is_right = is_right && transfer(file, &pictures_in_text[i].at, 8, is_loading) &&
                   transfer(file, pictures_in_text[i].sign, sizeof pictures_in_text[i].sign, is_loading);
    return is_right;
}

/* The conversation is at rest and its memory its own: nobody has to wait for the GPU (a short question beside a long reading stood for six seconds). */
int ds4_session_save_payload(ds4_session *session, FILE *file, char *message, size_t message_room)
{
    VISIT(session);
    if (!text_length || text_length < oldest_rewind_position)
        return explain_failure(message, message_room, "nothing to save");
    const int bookmark = save_bookmark(), next = session->live ? certain_next_token + 1 : 0, pictures = count_pictures_before(text_length);
    const bool has_exit = pending_exit_position == text_length;
    double exit = has_exit ? pending_exit_probability : 0;
    uint32_t header[8] = {SAVED_FILE_SIGNATURE, next ? SAVED_FILE_VERSION : PACKED_VERSION, (uint32_t)text_length, VOCABULARY_SIZE, (uint32_t)(session->live + 2 * pictures), (uint32_t)next,
        (uint32_t)own_text_start, has_exit ? (uint32_t)pending_exit_start + 1 : 0};
    if (transfer(file, header, sizeof header, false) &&
        transfer_conversation(file, bookmark, text_length, !session->live ? NULL : active_conversation == scores_owner ? (float *)scores_of_row(session->row) : preserved_scores[session->row], false, true, &exit) &&
        (!next || transfer(file, &rule_of_next_token, sizeof rule_of_next_token, false)) && transfer_pictures(file, pictures, false))
        return 0;
    return explain_failure(message, message_room, "the conversation cannot be written: %s", strerror(errno));
}

/* The text of a file of another engine for this model, or of an older version: its tokens stand in front, and are read again. */
static int ingest_old_file(ds4_session *session, FILE *file, uint32_t *header, uint64_t bytes, char *message, size_t message_room)
{
    uint32_t header_length = 8, length = header[SAVED_LENGTH];
    if (header[0] == DS4_SESSION_PAYLOAD_MAGIC) {
        header_length = DS4_SESSION_PAYLOAD_U32_FIELDS;
        length = header[7];
        if (bytes < 4 * header_length || !transfer(file, header + 8, 4 * (header_length - 8), true) || header[8] != LAYERS || header[9] != KEY_VALUE_WIDTH ||
            header[10] != RECENT_ROWS || header[11] != VOCABULARY_SIZE || (header[12] & ~0x01000000u) - 0x413431u > 2)
            return explain_failure(message, message_room, "not a 1214 session");
    } else if (header[SAVED_VOCABULARY] != VOCABULARY_SIZE) {
        return explain_failure(message, message_room, "different session vocabulary");
    }
    const uint64_t used = 4 * (header_length + (uint64_t)length);
    if (!length || length > (uint32_t)session->ctx || bytes <= used || bytes > INT64_MAX || !transfer(file, text_tokens, 4ull * length, true) ||
        fseeko(file, (off_t)(bytes - used - 1), SEEK_CUR) || fgetc(file) == EOF)
        return explain_failure(message, message_room, "cannot read the saved token history");
    for (uint32_t i = 0; i < length; i++)
        if ((uint32_t)text_tokens[i] >= VOCABULARY_SIZE)
            return explain_failure(message, message_room, "invalid saved token");
    typeof(display_listener) listener = display_listener;
    display_listener = NULL;
    const bool is_read = ingest_last_tokens(0, (int)length);
    display_listener = listener;
    if (!is_read) {
        ds4_session_invalidate(session);
        return DS4_SESSION_SYNC_INTERRUPTED;
    }
    for (int i = 0; i < text_length; i++)
        memorize_generated_token(i, NULL);
    collect_listings(0, text_length);
    own_text_start = text_length;
    synchronize_token_list(0);
    save_bookmark();
    return 0;
}

int ds4_session_load_payload(ds4_session *session, FILE *file, uint64_t bytes, char *message, size_t message_room)
{
    uint32_t header[DS4_SESSION_PAYLOAD_U32_FIELDS];
    double exit;
    OWN_GPU(session);
    ds4_session_invalidate(session);
    if (bytes < 32 || !transfer(file, header, 32, true))
        return explain_failure(message, message_room, "missing saved session header");
    if ((header[0] == SAVED_FILE_SIGNATURE && header[1] < OLDEST_SAVED_VERSION) || (header[0] == DS4_SESSION_PAYLOAD_MAGIC && header[1] == DS4_SESSION_PAYLOAD_VERSION))
        return ingest_old_file(session, file, header, bytes, message, message_room);
    const uint32_t length = header[SAVED_LENGTH], pictures = header[SAVED_LIVE] / 2;
    const bool is_live = header[SAVED_LIVE] % 2, has_rule = header[1] % 2 && header[SAVED_NEXT_TOKEN], is_packed = header[1] >= PACKED_VERSION;
    if (header[0] != SAVED_FILE_SIGNATURE || header[1] > SAVED_FILE_VERSION || header[SAVED_VOCABULARY] != VOCABULARY_SIZE ||
        !length || length > (uint32_t)session->ctx || pictures > PICTURE_LIMIT || header[SAVED_NEXT_TOKEN] > VOCABULARY_SIZE ||
        header[SAVED_OWN_START] > length || header[SAVED_EXIT_START] > length ||
        compute_saved_size((int)length, is_live, is_packed ? MEMORY_VALUE_BYTES + MEMORY_KEY_BYTES : 2 * (KEY_VALUE_WIDTH + SEARCH_WIDTH)) + (has_rule ? sizeof rule_of_next_token : 0) +
            SAVED_PICTURE_BYTES * (uint64_t)pictures != bytes)
        return explain_failure(message, message_room, "this conversation was saved by another engine");
    if (!extend_long_memory((int)length))
        return explain_failure(message, message_room, "this Mac has no memory left for a text of %u tokens", length);
    if (!transfer_conversation(file, 0, (int)length, is_live ? (float *)scores_of_row(0) : NULL, true, is_packed, &exit) ||
        (has_rule && !transfer(file, &rule_of_next_token, sizeof rule_of_next_token, true)) || !transfer_pictures(file, (int)pictures, true))
        return explain_failure(message, message_room, "the saved conversation is cut short");
    for (uint32_t i = 0; i < pictures; i++) {
        if (pictures_in_text[i].at < 0 || pictures_in_text[i].n < 1 || (uint32_t)pictures_in_text[i].at > length || (uint32_t)pictures_in_text[i].n > length - (uint32_t)pictures_in_text[i].at)
            return explain_failure(message, message_room, "invalid picture in the saved conversation");
        pictures_in_text[i].rows = NULL;
    }
    picture_count = (int)pictures;
    for (uint32_t i = 0; i < length; i++)
        if ((uint32_t)text_tokens[i] >= VOCABULARY_SIZE || (token_evidence[i] & 0x7fffffffu) > i)
            return explain_failure(message, message_room, "invalid conversation row");
    bookmarks[0].at = text_length = (int)length;
    copy_bookmark_into_rings(0);
    own_text_start = (int)header[SAVED_OWN_START];
    rebuild_token_memory(text_length);
    rebuild_listings(own_text_start);
    synchronize_token_list(0);
    scored_row_count = session->row = 0;
    session->live = is_live;
    certain_next_token = has_rule ? (int)header[SAVED_NEXT_TOKEN] - 1 : -1;   /* without its rule it is drawn again */
    if (header[SAVED_EXIT_START] && (has_rule || !header[SAVED_NEXT_TOKEN])) {
        pending_exit_position = text_length;
        pending_exit_start = (int)header[SAVED_EXIT_START] - 1;
        pending_exit_probability = exit;
    }
    return 0;
}

/* Optional, system-only post-prefill states from this pack: the agent's whole instructions at each level, then its tools alone, for whoever has instructions of
   his own. The payload is the usual session payload. A different prompt, effort, or mode falls through to the normal read. Never take a user's turn from disk here. */
bool ds4_session_restore_system(ds4_session *session, const ds4_tokens *tokens, bool exact)
{
    OWN_GPU(session);
    if (picture_count || steering_strength || curved_strength || user_attention_strength || user_expert_strength)
        return false;
    char path[1200], why[160];
    uint64_t bytes;
    bool restored = false;
    for (int part = 0; part < 2 && !restored; part++) {
        snprintf(path, sizeof path, "%s/taught/%s-r%d.bin", model_folder, part ? "tools" : "system", DS4_SYSTEM_READ_AS);
        FILE *file = fopen(path, "rb");
        while (file && fread(&bytes, sizeof bytes, 1, file) == 1) {
            uint32_t header[8];
            const off_t start = ftello(file);
            if (start < 0 || bytes < sizeof header || bytes > (uint64_t)(INT64_MAX - start) ||
                fread(header, sizeof header, 1, file) != 1)
                break;
            const uint32_t n = header[SAVED_LENGTH];
            if (header[0] != SAVED_FILE_SIGNATURE || header[1] != PACKED_VERSION ||
                header[SAVED_VOCABULARY] != VOCABULARY_SIZE || !n || n > sizeof payload_copy_buffer / 4 ||
                header[SAVED_LIVE] != 1 || header[SAVED_NEXT_TOKEN] || header[SAVED_EXIT_START] ||
                header[SAVED_OWN_START] != n || bytes != compute_saved_size(n, true, MEMORY_VALUE_BYTES + MEMORY_KEY_BYTES))
                break;
            if (n <= (uint32_t)tokens->len && (!exact || n == (uint32_t)tokens->len) &&
                fread(payload_copy_buffer, 4, n, file) == n && !memcmp(payload_copy_buffer, tokens->v, 4 * (size_t)n)) {
                if (!fseeko(file, start, SEEK_SET))
                    restored = !ds4_session_load_payload(session, file, bytes, why, sizeof why);
                if (!restored)
                    ds4_session_invalidate(session);
                break;
            }
            if (fseeko(file, start + (off_t)bytes, SEEK_SET))
                break;
        }
        if (file)
            fclose(file);
    }
    return restored;
}

/* ---- a copy that lies aside while the conversation goes on */
int ds4_session_stage_payload(ds4_session *session, ds4_session_payload_file *staged, char *message, size_t message_room)
{
    OWN_GPU(session);
    char path[1200];
    const char *directory = getenv("TMPDIR");
    snprintf(path, sizeof path, "%s/ds4-session-payload.XXXXXX", directory && *directory ? directory : ".");
    memset(staged, 0, sizeof *staged);
    const int descriptor = mkstemp(path);
    FILE *file = descriptor < 0 ? NULL : fdopen(descriptor, "wb");
    if (!file)
        return explain_failure(message, message_room, "failed to create staged session payload");
    int problem = ds4_session_save_payload(session, file, message, message_room);
    const off_t bytes = ftello(file);
    if (fclose(file) && !problem)
        problem = explain_failure(message, message_room, "failed to write staged session payload");
    if (problem) {
        unlink(path);
        return 1;
    }
    staged->path = strdup(path);
    staged->bytes = (uint64_t)bytes;
    return 0;
}

int ds4_session_write_staged_payload(const ds4_session_payload_file *staged, FILE *to, char *message, size_t message_room)
{
    FILE *from = staged && staged->path ? fopen(staged->path, "rb") : NULL;
    bool is_right = true;
    if (!from)
        return explain_failure(message, message_room, "failed to open staged session payload");
    for (size_t bytes; is_right && (bytes = fread(payload_copy_buffer, 1, sizeof payload_copy_buffer, from));)
        is_right = fwrite(payload_copy_buffer, 1, bytes, to) == bytes;
    fclose(from);
    return is_right ? 0 : explain_failure(message, message_room, "failed to copy the session payload");
}

void ds4_session_payload_file_free(ds4_session_payload_file *staged)
{
    if (!staged)
        return;
    if (staged->path)
        unlink(staged->path);
    free(staged->path);
    memset(staged, 0, sizeof *staged);
}

/* ======== WHAT THE PROGRAMS IN FRONT ASK ======== */

bool ds4_log_is_tty(FILE *file)
{
    return isatty(fileno(file));
}

void ds4_log(FILE *file, ds4_log_type type, const char *format, ...)
{
    const bool has_colour = type != DS4_LOG_DEFAULT && ds4_log_is_tty(file);
    va_list values;
    va_start(values, format);
    fputs(has_colour ? log_colours[type] : "", file);
    vfprintf(file, format, values);
    fputs(has_colour ? "\x1b[0m" : "", file);
    va_end(values);
}

/* ---- opening: a file of the program lies where DS4_ASSET_ROOT says, or beside it */
static void path_beside_program(char *path, size_t room, const char *name)
{
    const char *root = getenv("DS4_ASSET_ROOT");
    char program[2048], real[2048], *slash = NULL;
    uint32_t size = sizeof program;
    if (root && *root) {
        snprintf(path, room, "%s/%s", root, name);
        if (!access(path, R_OK))
            return;
    }
    if (!_NSGetExecutablePath(program, &size) && realpath(program, real))
        slash = strrchr(real, '/');
    snprintf(path, room, "%.*s%s", slash ? (int)(slash + 1 - real) : 0, slash ? real : "", name);
}

/* The pack: a directory, a file in it, or models/deepseek_1214 near the program. */
static const char *find_model_file(const char *given)
{
    struct stat facts;
    if (given && !stat(given, &facts)) {
        const char *slash = strrchr(given, '/');
        if (S_ISDIR(facts.st_mode))
            snprintf(model_file_path, sizeof model_file_path, "%s/%s", given, model_file_name);
        else
            snprintf(model_file_path, sizeof model_file_path, "%.*s%s", slash ? (int)(slash + 1 - given) : 0, given, model_file_name);
        if (!access(model_file_path, R_OK))
            return model_file_path;
    }
    for (int i = 0; i < 3; i++) {
        path_beside_program(model_file_path, sizeof model_file_path - 64, usual_model_folders[i]);
        strlcat(model_file_path, "/", sizeof model_file_path);
        strlcat(model_file_path, model_file_name, sizeof model_file_path);
        if (!access(model_file_path, R_OK))
            return model_file_path;
    }
    return given;
}

static bool read_directions(const char *path, void *to, size_t bytes)
{
    FILE *file = fopen(path, "rb");
    const bool is_read = file && fread(to, 1, bytes, file) == bytes;
    if (file)
        fclose(file);
    return is_read;
}

static int report_failure(const char *problem)
{
    fprintf(stderr, "ds4: %s\n", problem);
    return 1;
}

/* --dir-steering-file: what every answer says along these directions is taken out, so strongly. */
static const char *open_user_directions(const ds4_engine_options *options)
{
    const char *path = options->directional_steering_file;
    if (options->directional_steering_attn == 0 && options->directional_steering_ffn == 0)
        return NULL;
    if (!path)
        return "directional steering needs --dir-steering-file";
    if (!read_directions(path, cpu_address(user_directions), LAYERS * ROW_WIDTH * 4))
        return describe_problem("failed to load directional steering vectors from %s", path);
    user_directions_loaded = true;
    user_attention_strength = options->directional_steering_attn;
    user_expert_strength = options->directional_steering_ffn;
    fprintf(stderr, "ds4: directional steering enabled: %s attn=%g ffn=%g\n", path, user_attention_strength, user_expert_strength);
    return NULL;
}

static int report_context_limit(void)
{
    fprintf(stderr, "ds4: requested context exceeds the capacity of %d tokens\n", CONTEXT_CAPACITY);
    return 1;
}

int ds4_engine_open(ds4_engine **engine, const ds4_engine_options *options)
{
    if (options->context_size > CONTEXT_CAPACITY)
        return report_context_limit();
    const int most_experts = options->ssd_streaming_cache_experts ? (int)options->ssd_streaming_cache_experts
        : options->ssd_streaming_cache_bytes ? (int)(options->ssd_streaming_cache_bytes / EXPERT_BYTES) : EXPERT_TOTAL;
    char kernels[2400];
    const char *problem;
    path_beside_program(kernels, sizeof kernels, "kernels.metal");
    keep_shelves_after_exit = options->keep_experts;
    every_expert_required = ingest_with_every_expert = options->wait_for_every_expert;
    if (options->read_quickly)
        ds4_read_quickly(true);
    if (options->power_percent >= 1 && options->power_percent < 100)
        gpu_power_percent = options->power_percent;
    if ((problem = initialize_engine(find_model_file(options->model_path), kernels, most_experts)))
        return report_failure(problem);
    engine_instance.open = 1;
    *engine = &engine_instance;
    if ((problem = open_user_directions(options)))
        return report_failure(problem);
    if ((problem = ds4_e5b_set(getenv("DS4_E5B") ?: "off")) || (problem = ds4_bf_set(getenv("DS4_BLACKFROST") ?: "off")))
        return report_failure(problem);
    const bool is_vision_named = options->vision_path && *options->vision_path;
    problem = ds4_engine_set_vision(&engine_instance, is_vision_named ? options->vision_path : ds4_pack_vision_file());
    if (problem && is_vision_named)
        return report_failure(problem);
    return 0;
}

int ds4_engine_create_with_gpu_config(ds4_engine **engine, const ds4_engine_options *options, const struct ds4_gpu_config *config)
{
    return ds4_engine_open(engine, options);
}

void ds4_engine_close(ds4_engine *engine)
{
}

/* ---- conversations */
int ds4_session_create(ds4_session **session, ds4_engine *engine, int context)
{
    if (context > CONTEXT_CAPACITY)
        return report_context_limit();
    int number = 0;
    while (number < CONVERSATION_LIMIT && conversations[number] && conversations[number]->is_open)
        number++;
    if (number == CONVERSATION_LIMIT)
        return report_failure("too many conversations at a time");
    if (!conversations[number]) {
        void *address = mmap(NULL, sizeof(Conversation), PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        conversations[number] = address == MAP_FAILED ? NULL : address;
    }
    if (!conversations[number] || (!conversations[number]->has_memory && !allocate_conversation(number)))
        return report_failure("no memory for one more conversation");
    OWN_GPU((ds4_session *)conversations[number]);
    session_state = (ds4_session){.ctx = context};
    ds4_session_invalidate(&session_state);
    open_conversation_count += !active_conversation->is_open;
    active_conversation->is_open = true;
    *session = &session_state;
    return 0;
}

void ds4_session_free(ds4_session *session)
{
    if (!session)
        return;
    OWN_GPU(session);
    ds4_session_invalidate(session);
    open_conversation_count--;
    active_conversation->is_open = false;
}

void ds4_session_set_progress(ds4_session *session, ds4_session_progress_fn listener, void *context)
{
    VISIT(session);
    ingest_listener = listener;
    ingest_listener_context = context;
}

void ds4_session_set_display_progress(ds4_session *session, ds4_session_progress_fn listener, void *context)
{
    VISIT(session);
    display_listener = listener;
    display_listener_context = context;
}

void ds4_session_set_cancel(ds4_session *session, ds4_session_cancel_fn wanted, void *context)
{
    VISIT(session);
    is_stop_wanted = wanted;
    stop_wanted_context = context;
}

int ds4_session_power(ds4_session *session)
{
    return gpu_power_percent;
}

int ds4_session_set_power(ds4_session *session, int percent)
{
    if (percent < 1 || percent > 100)
        return 1;
    gpu_power_percent = percent;
    return 0;
}

float ds4_session_directional_steering_ffn(ds4_session *session)
{
    return user_expert_strength;
}

int ds4_session_set_directional_steering_ffn(ds4_session *session, float strength)
{
    if (!isfinite(strength) || fabsf(strength) > 100)
        return 1;
    if (strength != 0 && !user_directions_loaded)
        return report_failure("live FFN steering needs a directional steering vector loaded at startup");
    user_expert_strength = strength;
    return 0;
}

/* A switch that changes how the next tokens come: what has been evaluated ahead no longer counts. */
void ds4_session_reproject(ds4_session *session)
{
    OWN_GPU(session);
    pending_exit_position = certain_next_token = -1;
    scored_row_count = 0;
}

bool ds4_session_vision_fingerprint_prefix_matches(const ds4_session *session, const ds4_vision_span *spans, size_t count)
{
    VISIT(session);
    bool is_same = text_length && picture_count <= (int)count;
    for (int i = 0; is_same && i < picture_count; i++)
        is_same = is_same_picture(i, &spans[i]);
    return is_same;
}

bool ds4_session_vision_prefix_matches(const ds4_session *session, const ds4_vision_span *spans, size_t count)
{
    VISIT(session);
    bool is_same = ds4_session_vision_fingerprint_prefix_matches(session, spans, count);
    for (int i = 0; is_same && i < picture_count; i++)
        is_same = pictures_in_text[i].at == (int)spans[i].token_start;
    return is_same && (picture_count == (int)count || (int)spans[picture_count].token_start >= text_length);
}

bool ds4_session_vision_state_matches(const ds4_session *session, const ds4_vision_span *spans, size_t count)
{
    VISIT(session);
    return picture_count == (int)count && ds4_session_vision_prefix_matches(session, spans, count);
}

size_t ds4_session_pictures(const ds4_session *session, ds4_vision_span *spans, size_t room)
{
    VISIT(session);
    const size_t count = (size_t)count_pictures_before(text_length);
    for (size_t i = 0; i < count && i < room; i++) {
        spans[i] = (ds4_vision_span){.token_start = (uint32_t)pictures_in_text[i].at, .embedding.token_count = (uint32_t)pictures_in_text[i].n};
        memcpy(spans[i].embedding.fingerprint, pictures_in_text[i].sign, sizeof spans[i].embedding.fingerprint);
    }
    return count;
}

/* ---- presence_penalty: what has been said since the answer began */
void ds4_session_begin_sampling(ds4_session *session, float penalty)
{
    VISIT(session);
    if (said_token_count && penalty != 0)
        pending_exit_position = certain_next_token = -1;
    repetition_penalty = penalty;
    while (said_token_count)
        is_said[said_tokens[--said_token_count]] = false;
}

void ds4_session_note_output(ds4_session *session, int token)
{
    VISIT(session);
    if (repetition_penalty == 0 || token < 0 || token >= VOCABULARY_SIZE || is_said[token])
        return;
    is_said[token] = true;
    said_tokens[said_token_count++] = token;
}

/* ---- scores and single tokens */
int ds4_session_argmax_ignoring_eos(ds4_session *session, ds4_think_mode mode)
{
    ensure_token_scores(session);
    VISIT(session);
    const float *scores = scores_of_next_token();
    int best = -1;
    for (int token = 0; token < VOCABULARY_SIZE; token++)
        if (!ds4_token_is_stop_for_think_mode(NULL, token, mode) && (best < 0 || scores[token] > scores[best]))
            best = token;
    return best;
}

int ds4_session_eval_speculative_argmax_ignoring_eos(ds4_session *session, int first, int most, int end_token, ds4_think_mode mode, int *tokens, int room,
    char *message, size_t message_room)
{
    if (most < 1 || room < 1)
        return 0;
    if (ds4_session_eval(session, first, message, message_room))
        return -1;
    tokens[0] = first;
    return 1;
}

int ds4_session_eval_argmax(ds4_session *session, int token, char *message, size_t message_room)
{
    return ds4_session_eval(session, token, message, message_room) ? -1 : ds4_session_argmax(session);
}

/* One token for each conversation, all in one evaluation. */
int ds4_sessions_eval_batch(ds4_decode_item *items, int count, char *message, size_t message_room)
{
    if (count > CONVERSATION_LIMIT)
        return explain_failure(message, message_room, "too many conversations");
    for (int i = 0; i < count; i++)
        batched_rounds[i] = (ds4_round){.session = items[i].session, .first = items[i].token, .most = 1, .cap = 1, .eos = -1, .temperature = temperature,
            .top_k = top_k, .top_p = top_p, .min_p = min_p, .out = batched_tokens + i};
    const int problem = ds4_sessions_eval_rounds(batched_rounds, count, message, message_room);
    for (int i = 0; i < count; i++) {
        VISIT(items[i].session);
        certain_next_token = -1;
    }
    return problem;
}

static double logarithm_of_sum(const float *scores, float highest)
{
    double sum = 0;
    for (int token = 0; token < VOCABULARY_SIZE; token++)
        sum += exp((double)scores[token] - highest);
    return highest + log(sum);
}

int ds4_session_top_logprobs(ds4_session *session, ds4_token_score *best, int count)
{
    ensure_token_scores(session);
    VISIT(session);
    const float *scores = scores_of_next_token();
    TokenChoice *choice = &large_model_choice;
    if (count > CHOICE_LIMIT)
        count = CHOICE_LIMIT;
    choice->n = 0;
    for (int token = 0; token < VOCABULARY_SIZE; token++)
        if (choice->n < count || scores[token] > choice->p[count - 1])
            insert_by_score(choice, count, token, scores[token]);
    const double all = logarithm_of_sum(scores, choice->p[0]);
    for (int i = 0; i < choice->n; i++)
        best[i] = (ds4_token_score){choice->id[i], choice->p[i], (float)(choice->p[i] - all)};
    return choice->n;
}

int ds4_session_token_logprob(ds4_session *session, int token, ds4_token_score *score)
{
    ensure_token_scores(session);
    VISIT(session);
    const float *scores = scores_of_next_token();
    float highest;
    if (!score || token < 0 || token >= VOCABULARY_SIZE)
        return 0;
    vDSP_maxv(scores, 1, &highest, VOCABULARY_SIZE);
    *score = (ds4_token_score){token, scores[token], (float)(scores[token] - logarithm_of_sum(scores, highest))};
    return 1;
}

int ds4_session_copy_logits(ds4_session *session, float *to, int room)
{
    ensure_token_scores(session);
    VISIT(session);
    const int count = room < VOCABULARY_SIZE ? room : VOCABULARY_SIZE;
    memcpy(to, scores_of_next_token(), sizeof(float) * (size_t)count);
    return count;
}

/* ---- /defused and /blackfrost */

/* Returns what is wrong, or NULL. The conversation's text stays; the switch changes what comes. */
static const char *set_steering_strength(const char *text, float *strength, float usual_strength)
{
    char *end = NULL;
    if (!text || !*text)
        return "Expected off, on or a finite number.";
    errno = 0;
    const float wanted = !strcmp(text, "on") ? usual_strength : !strcmp(text, "off") ? 0 : strtof(text, &end);
    if (errno || (end && (end == text || *end)) || (float_as_bits(wanted) & 0x7f800000u) == 0x7f800000u)   /* isfinite() is always true here */
        return "Expected off, on or a finite number.";
    if (*strength == wanted)
        return NULL;
    *strength = wanted == 0 ? 0 : wanted;
    steering_label[0] = 0;
    if (curved_strength != 0)
        snprintf(steering_label, sizeof steering_label, "-bf4-%08x-%08x", float_as_bits(steering_strength), float_as_bits(curved_strength));
    else if (steering_strength != 0)
        snprintf(steering_label, sizeof steering_label, "-e5b-v2-%08x", float_as_bits(steering_strength));
    return NULL;
}

const char *ds4_e5b_set(const char *text)
{
    char path[1200];
    snprintf(path, sizeof path, "%s/steer/defused.f32", model_folder);
    if (text && strcmp(text, "off") && !steering_directions_loaded) {
        steering_directions_loaded = read_directions(path, cpu_address(steering_directions), LAYERS * ROW_WIDTH * 4);
        if (!steering_directions_loaded)
            return "Could not load steer/defused.f32 in the model directory.";
    }
    return set_steering_strength(text, &steering_strength, .9986409f);
}

const char *ds4_bf_set(const char *text)
{
    enum { BYTES = 4 * 24 * (ROW_WIDTH + 8192) };
    char path[1200];
    snprintf(path, sizeof path, "%s/steer/blackfrost-v2.f32", model_folder);
    if (text && strcmp(text, "off") && !curved_factors) {
        const id<MTLBuffer> factors = [gpu_device newBufferWithLength:BYTES options:MTLResourceStorageModeShared];
        if (!factors || !read_directions(path, factors.contents, BYTES))
            return "Could not load steer/blackfrost-v2.f32 in the model directory: make deepseek-setup fetches it.";
        curved_factors = factors;
    }
    return set_steering_strength(text, &curved_strength, 1);
}

const char *ds4_e5b_cache_tag(void)
{
    return steering_label;
}

float ds4_e5b_strength(void)
{
    return steering_strength;
}

float ds4_bf_strength(void)
{
    return curved_strength;
}

void ds4_read_quickly(bool is_wanted)
{
    is_quick_ingestion = is_wanted;
    generosity = is_wanted ? 1 : 4;
}

/* ---- --inside on: what has happened since the last report */
static uint64_t count_since_last_report(int number, uint64_t count)
{
    const uint64_t before = previous_counters[number];
    previous_counters[number] = count;
    return count - before;
}

const char *ds4_inside(void)
{
    const double waited = waiting_ms - previous_waiting_ms;
    const uint64_t predicted = count_since_last_report(1, prediction_count), accepted = count_since_last_report(2, accepted_prediction_count);
    previous_waiting_ms = waiting_ms;
    observe_memory();
    snprintf(inside_report, sizeof inside_report,
        "%llu passes to write; %llu words guessed by the draft model, %llu of them kept (%.0f in 100); %llu words judged again with all their experts; a "
        "repetition held down at %llu words, left %llu times; experts left out as too light %llu, waited for %llu, fetched from the SSD %llu (%.2f GB), %.2f s "
        "of waiting for it; room for %d experts, %.1f GiB of them in the swap or the compressor now; swap %.1f GiB (%.1f "
        "when the engine began), compressor %.1f, held %.1f",
        count_since_last_report(0, generation_round_count), predicted, accepted, predicted ? 100. * (double)accepted / (double)predicted : 0,
        count_since_last_report(3, reconsidered_token_count), count_since_last_report(4, ensured_exit_count), count_since_last_report(5, taken_exit_count),
        count_since_last_report(6, skipped_expert_count), count_since_last_report(7, awaited_expert_count), count_since_last_report(8, experts_brought),
        (double)count_since_last_report(9, bytes_brought) / 1e9, waited / 1e3, slot_count, compute_swapped_out_memory(), memory_figures.swapped, swap_at_start,
        memory_figures.squeezed, memory_figures.wired);
    return inside_report;
}

/* ---- names and sizes */
static uint64_t count_model_bytes(void)
{
    uint64_t bytes = (uint64_t)EXPERT_TOTAL * EXPERT_BYTES;
    for (int i = 0; i < FILES; i++)
        bytes += model_files[i].bytes;
    return bytes;
}

void ds4_engine_summary(ds4_engine *engine)
{
    printf("DeepSeek V4.1 Flash 1214: %d layers, %d experts, %.1f GB in %s\n", LAYERS, EXPERT_TOTAL, (double)count_model_bytes() / 1e9, model_folder);
}

const char *ds4_backend_name(ds4_backend backend)
{
    return backend == DS4_BACKEND_METAL ? "metal" : backend == DS4_BACKEND_CUDA ? "cuda" : "cpu";
}

const char *ds4_think_mode_name(ds4_think_mode mode)
{
    const int level = ds4_think_mode_level(mode);
    if (level >= 0) {
        snprintf(think_mode_number, sizeof think_mode_number, "%d", level);
        return think_mode_number;
    }
    switch (mode) {
    case DS4_THINK_NONE: return "none";
    case DS4_THINK_LOW: return "low";
    case DS4_THINK_MEDIUM: return "medium";
    case DS4_THINK_HIGH: return "high";
    case DS4_THINK_MAX: return "max";
    default: return "unknown";
    }
}

bool ds4_think_mode_parse_level(const char *text, ds4_think_mode *mode)
{
    unsigned level = 0;
    if (!text || !*text || !mode)
        return false;
    for (; *text; text++) {
        if (!isdigit((uint8_t)*text) || level > 100)
            return false;
        level = 10 * level + (unsigned)(*text - '0');
    }
    if (level > 100)
        return false;
    *mode = (ds4_think_mode)(DS4_THINK_LEVEL_BASE + level);
    return true;
}

ds4_context_memory ds4_context_memory_estimate_with_prefill_mode(ds4_backend backend, int context, uint32_t chapter, bool is_streaming)
{
    ds4_context_memory memory = {.prefill_cap = CHAPTER_ROWS, .raw_cap = RING_ROWS, .comp_cap = (uint32_t)context};
    memory.raw_bytes = LAYERS * RING_ROWS * 2048ull;
    memory.compressed_bytes = LONG_MEMORY_STEP * ALL_LONG_MEMORY_BYTES_PER_TOKEN;   /* it grows with the text */
    memory.scratch_bytes = 1ull << 30;
    memory.total_bytes = memory.raw_bytes + memory.compressed_bytes + memory.scratch_bytes;
    return memory;
}

/* ---- the tokenizer alone needs neither the experts nor the kernels */
static void print_tokens(FILE *file, const ds4_tokens *tokens)
{
    fputc('[', file);
    for (int i = 0; i < tokens->len; i++)
        fprintf(file, "%s%d", i ? ", " : "", tokens->v[i]);
    fputs("]\n", file);
    for (int i = 0; i < tokens->len; i++) {
        size_t length;
        char *text = ds4_token_text(NULL, tokens->v[i], &length);
        fprintf(file, "%6d  ", tokens->v[i]);
        for (size_t k = 0; k < length; k++)
            if (text[k] == '\n')
                fputs("\\n", file);
            else
                fputc(text[k], file);
        fputc('\n', file);
        free(text);
    }
}

void ds4_engine_dump_tokens(ds4_engine *engine, const ds4_tokens *tokens)
{
    print_tokens(stdout, tokens);
}

static bool open_vocabulary(const char *model)
{
    return vocabulary_ready || !open_model_files(find_model_file(model));
}

int ds4_dump_text_tokenization(const char *model, const char *text, FILE *file)
{
    ds4_tokens tokens = {0};
    if (!open_vocabulary(model))
        return 1;
    ds4_tokenize_rendered_chat(NULL, text ?: "", &tokens);
    print_tokens(file ?: stdout, &tokens);
    ds4_tokens_free(&tokens);
    return 0;
}

int ds4_dump_chat_tokenization(const char *model, const char *system, const char *prompt, ds4_think_mode mode, int context, FILE *file)
{
    ds4_tokens tokens = {0};
    if (!open_vocabulary(model))
        return 1;
    ds4_encode_chat_prompt(NULL, system, prompt ?: "", mode, &tokens);
    print_tokens(file ?: stdout, &tokens);
    ds4_tokens_free(&tokens);
    return 0;
}

int ds4_engine_generate_argmax(ds4_engine *engine, const ds4_tokens *tokens, int most, int context, ds4_token_emit_fn emit, ds4_generation_done_fn done,
    void *emit_context, ds4_session_progress_fn listener, void *listener_context)
{
    ds4_session *session;
    char message[256];
    int generated[DS4_VERIFY_CAP];
    if (ds4_session_create(&session, engine, context))
        return 1;
    ds4_session_set_progress(session, listener, listener_context);
    if (ds4_session_sync(session, tokens, message, sizeof message)) {
        ds4_session_free(session);
        return report_failure(message);
    }
    for (int count, token = ds4_session_argmax(session); most > 0 && token != EOS; most -= count, token = ds4_session_argmax(session)) {
        count = ds4_session_eval_speculative(session, token, most, EOS, 0, 0, 1, 0, NULL, generated, DS4_VERIFY_CAP, message, sizeof message);
        for (int i = 0; emit && i < count; i++)
            emit(emit_context, generated[i]);
        if (count < 1)
            break;
    }
    if (done)
        done(emit_context);
    ds4_session_free(session);
    return 0;
}

/* ---- facts about this model, and functions of ds4.h that belong to other models or to several machines */
#define ANSWER(type, name, parameters, value) type name parameters { return value; }
ANSWER(int, ds4_engine_vocab_size, (ds4_engine *engine), VOCABULARY_SIZE)
ANSWER(int, ds4_engine_layer_count, (ds4_engine *engine), LAYERS)
ANSWER(int, ds4_engine_embd_dim, (ds4_engine *engine), ROW_WIDTH)
ANSWER(int, ds4_engine_model_id, (ds4_engine *engine), 4)
ANSWER(int, ds4_engine_routed_quant_bits, (ds4_engine *engine), 2)
ANSWER(int, ds4_engine_mtp_draft_tokens, (ds4_engine *engine), PREDICTION_LIMIT)
ANSWER(bool, ds4_engine_mtp_exact_sampling, (ds4_engine *engine), true)
ANSWER(uint32_t, ds4_engine_prefill_chunk, (ds4_engine *engine), CHAPTER_ROWS)
ANSWER(uint64_t, ds4_engine_model_bytes, (ds4_engine *engine), count_model_bytes())
ANSWER(const char *, ds4_engine_model_name, (ds4_engine *engine), "DeepSeek V4.1 Flash")
ANSWER(bool, ds4_engine_is_deepseek41, (ds4_engine *engine), true)
ANSWER(bool, ds4_engine_is_glm_dsa, (ds4_engine *engine), false)
ANSWER(bool, ds4_engine_is_glm53, (ds4_engine *engine), false)
ANSWER(bool, ds4_engine_is_qwen4, (ds4_engine *engine), false)
ANSWER(bool, ds4_engine_is_qwen4_35b, (ds4_engine *engine), false)
ANSWER(bool, ds4_engine_is_mistral5, (ds4_engine *engine), false)
ANSWER(const char *, ds4_engine_mistral5_model_id, (ds4_engine *engine), "")
ANSWER(const char *, ds4_mistral5_settings, (ds4_think_mode mode), "")
ANSWER(const char *, ds4_qwen4_reasoning_effort_text, (ds4_think_mode mode), NULL)
ANSWER(const char *, ds4_glm_reasoning_effort_text, (ds4_think_mode mode), NULL)
ANSWER(ds4_think_mode, ds4_think_mode_for_context, (ds4_think_mode mode, int context), mode)
ANSWER(const char *, ds4_think_max_prefix, (void), "")
ANSWER(uint32_t, ds4_think_max_min_context, (void), 0)
ANSWER(int, ds4_session_distributed_route_ready, (ds4_session *session, char *message, size_t message_room), 1)
ANSWER(bool, ds4_session_can_eval_argmax, (const ds4_session *session), false)
ANSWER(int, ds4_engine_collect_imatrix, (ds4_engine *engine, const char *a, const char *b, int c, int d, int e, int f), report_failure("this engine has no imatrix"))
ANSWER(int, ds4_engine_first_token_test, (ds4_engine *engine, const ds4_tokens *tokens), report_failure("this engine has no test"))
ANSWER(int, ds4_engine_head_test, (ds4_engine *engine, const ds4_tokens *tokens), report_failure("this engine has no test"))
ANSWER(int, ds4_engine_metal_graph_test, (ds4_engine *engine, const ds4_tokens *tokens), report_failure("this engine has no test"))
ANSWER(int, ds4_engine_metal_graph_full_test, (ds4_engine *engine, const ds4_tokens *tokens), report_failure("this engine has no test"))
ANSWER(int, ds4_engine_metal_graph_prompt_test, (ds4_engine *engine, const ds4_tokens *tokens, int count), report_failure("this engine has no test"))
ANSWER(ds4_dist_options *, ds4_dist_options_create, (void), &no_other_machines)
ANSWER(ds4_dist_cli_parse_result, ds4_dist_parse_cli_arg, (const char *argument, int *i, int count, char **values, ds4_dist_options *options, char *message,
    size_t message_room), DS4_DIST_CLI_NOT_MATCHED)
ANSWER(int, ds4_dist_prepare_engine_options, (const ds4_dist_options *options, ds4_engine_options *engine_options, char *message, size_t message_room), 0)
ANSWER(int, ds4_dist_run, (ds4_engine *engine, const ds4_dist_options *options, const ds4_dist_generation_options *generation),
    report_failure("this engine has no work with other machines"))
ANSWER(bool, ds4_tp_enabled, (const ds4_tp_options *options), false)
ANSWER(int, ds4_tp_parse_cli_arg, (const char *argument, int *i, int count, char **values, ds4_tp_options *options, char *message, size_t message_room),
    DS4_TP_CLI_NOT_MATCHED)
ANSWER(int, ds4_tp_adopt_distributed_options, (ds4_tp_options *options, ds4_distributed_options *distributed, char *message, size_t message_room), 1)
ANSWER(int, ds4_tp_validate_engine_options, (const ds4_engine_options *options, char *message, size_t message_room), 1)
ANSWER(int, ds4_tp_create, (ds4_tp **out, const ds4_tp_options *options, const ds4_tp_identity *identity, char *message, size_t message_room), 0)
ANSWER(int, ds4_tp_send_stop, (ds4_tp *out), 0)
ANSWER(int, ds4_tp_worker_run, (ds4_engine *engine, const ds4_tp_options *options), report_failure("this engine has no work with other machines"))
ANSWER(int, ds4_engine_tp_bind, (ds4_engine *engine, struct ds4_tp *other, char *message, size_t message_room), 1)
#undef ANSWER

void ds4_engine_tp_gate_schedule(ds4_engine *engine, uint32_t *a, uint32_t *b, uint32_t *c, uint64_t mask[DS4_TP_GATE_MASK_WORDS])
{
    *a = *b = *c = 0;
    memset(mask, 0, 8 * DS4_TP_GATE_MASK_WORDS);
}

void ds4_dist_options_free(ds4_dist_options *options) {}
void ds4_tp_free(ds4_tp *other) {}
void ds4_session_gpu_warmup(ds4_session *session) {}
void ds4_apply_qwen4_sampling_defaults(ds4_engine *engine, ds4_think_mode mode, ds4_sampling_options *options) {}
