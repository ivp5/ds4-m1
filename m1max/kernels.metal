/* kernels.metal -- what the GPU computes for engine.m, which names every kernel in its KERNEL_LIST.

   A kernel runs in groups of threads. The 32 threads of a team execute the same instruction at once; each of them is
   a lane of it. Where several teams look for one result, they add up what they have found in the memory of their
   group. The rows of a text that is generated lie one behind the other; those of a page lie beside each other as
   columns, in panels of 64, because the GPU multiplies squares of 8 x 8 numbers fastest. */
#include <metal_stdlib>
using namespace metal;

enum {
    ROW_WIDTH = 5120, STREAMS = 4, STREAMS_WIDTH = STREAMS * ROW_WIDTH, SHARES = 24, HEADS = 64, HEAD_WIDTH = 512, KEY_VALUE_WIDTH = 512,
    SHORT_QUERY_WIDTH = 1280, RING_ROWS = 256, SEARCH_HEADS = 32, SEARCH_WIDTH = 128, SELECTED_MEMORIES = 512, BEST_BLOCKS = 2048,
    EXPERTS = 384, EXPERTS_PER_ROW = 6, SMALL_EXPERTS = 128, SMALL_EXPERTS_PER_ROW = 3, EXPERT_WIDTH = 2304, CORRECTIONS_PER_ROW = 16, PHRASE_WIDTH = 6144,
    PARTIAL_HEAD = 4 + HEAD_WIDTH   /* the highest score, the sum of the weights, two empty places, the weighted values */
};
constant float SMALLEST_SQUARE = 9.999999682655225e-21f, SMALLEST_SHARE = 9.999999974752427e-07f;
constant float ATTENTION_SCALE = .04419417382415922f;   /* 1 / sqrt(512) */

#define THREAD uint3 group [[threadgroup_position_in_grid]], ushort member [[thread_index_in_threadgroup]], \
    ushort team [[simdgroup_index_in_threadgroup]], ushort teams [[simdgroups_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]]
/* A loop over what is kept in registers: matrices, the sums of some rows. It has to be unrolled, or a running number would send all of them
   to memory and back at every step, and the kernel takes up to four times as long. */
#define EACH(i, count) _Pragma("clang loop unroll(full)") for (short i = 0; i < (count); i++)
#define WAIT_FOR_GROUP threadgroup_barrier(mem_flags::mem_threadgroup)
#define KERNEL(name, ...) template [[host_name(#name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;

/* ======== NUMBERS ======== */

/* Rounded to the upper sixteen bits of a float: so the model was trained. */
static float in_16_bits(float x)
{
    uint bits = as_type<uint>(x);
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + (bits >> 16 & 1u);
    return as_type<float>(bits & 0xffff0000u);
}

static float4 in_16_bits(float4 x)
{
    uint4 bits = as_type<uint4>(x);
    bits += select(uint4(0), uint4(0x7fffu) + (bits >> 16u & 1u), (bits & 0x7f800000u) != 0x7f800000u);
    return as_type<float4>(bits & 0xffff0000u);
}

template <typename Square>
static Square in_16_bits(Square square)   /* 8 x 8 numbers: every lane holds two of them */
{
    square.thread_elements()[0] = in_16_bits(square.thread_elements()[0]);
    square.thread_elements()[1] = in_16_bits(square.thread_elements()[1]);
    return square;
}

static simdgroup_half8x8 in_halves(simdgroup_float8x8 square)
{
    simdgroup_half8x8 halves;
    halves.thread_elements()[0] = half(square.thread_elements()[0]);
    halves.thread_elements()[1] = half(square.thread_elements()[1]);
    return halves;
}

static half in_halves(float x) { return half(clamp(x, -65504.0f, 65504.0f)); }
static half4 in_halves(float4 x) { return half4(clamp(x, -65504.0f, 65504.0f)); }

/* Still fewer bits: the last ones of the fraction go, small numbers stand in even steps, and there is a highest one. */
static float in_few_bits(float x, uint lost_bits, float least_normal, float steps, float highest)
{
    const float sign = x < 0.0f ? -1.0f : 1.0f, size = min(abs(x), highest);
    if (size < least_normal)
        return sign * (rint(size * steps) * (1.0f / steps));
    uint bits = as_type<uint>(size);
    bits += (1u << (lost_bits - 1u)) - 1u + (bits >> lost_bits & 1u);
    return sign * as_type<float>(bits & ~((1u << lost_bits) - 1u));
}
static float in_8_bits(float x) { return in_few_bits(x, 20u, 0.015625f, 512.0f, 448.0f); }
static float in_4_bits(float x) { return in_few_bits(x, 22u, 1.0f, 2.0f, 6.0f); }

static float next_power_of_two(float x)
{
    const uint bits = as_type<uint>(x);
    return as_type<float>((bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u));
}

/* A block of 32 numbers has one scale, a power of two. 1: numbers of eight bits; 2: of four. */
static float scale_of_keys(float highest) { return next_power_of_two(max(highest, 7.052966104933725e-38f) * (1.0f / 6.0f)); }

kernel void reduce_precision(constant packed_uint3 &shape [[buffer(0)]], device float *x [[buffer(1)]], THREAD)
{
    const uint width = shape.x, column = group.x * 32 + lane;
    const bool has_eight_bits = shape.z == 1u, is_inside = column < width;
    const float value = is_inside ? in_16_bits(x[group.y * width + column]) : 0.0f, highest = simd_max(abs(value));
    const float scale = has_eight_bits ? next_power_of_two(max(highest, 1.0e-4f) * (1.0f / 448.0f)) : scale_of_keys(highest);
    const float size = has_eight_bits ? in_8_bits(abs(value) / scale) : in_4_bits(abs(value) / scale);
    if (is_inside)
        x[group.y * width + column] = in_16_bits(copysign(size, value) * scale);
}

/* ---- a row of the long memory: in front the scales, one byte for every block of numbers, then the numbers, four bits each: a sign and
   0, .5, 1, 1.5, 2, 3, 4 or 6. Values have blocks of 16 and scales of eight bits, search keys blocks of 32 and powers of two. */
enum { VALUE_SCALES = KEY_VALUE_WIDTH / 16, VALUE_BYTES = VALUE_SCALES + KEY_VALUE_WIDTH / 2, KEY_SCALES = SEARCH_WIDTH / 32,
       KEY_BYTES = KEY_SCALES + SEARCH_WIDTH / 2 };
template <bool is_key>
kernel void store_in_4_bits(device const float *x [[buffer(0)]], device uchar *memory [[buffer(1)]], THREAD)
{
    const uint width = is_key ? SEARCH_WIDTH : KEY_VALUE_WIDTH, block = is_key ? 32 : 16, scales = width / block, column = group.x * block + lane;
    device uchar *row = memory + group.y * (scales + width / 2);
    const float value = lane < block ? in_16_bits(x[group.y * width + column]) : 0.0f, highest = simd_max(abs(value));
    const float scale = is_key ? scale_of_keys(highest) : in_8_bits(max(highest, 0.01171875f) / 6.0f), size = in_4_bits(abs(value) / scale);
    const uint number = (size <= 2.0f ? uint(size * 2.0f) : size < 6.0f ? uint(size) + 2u : 7u) | as_type<uint>(value) >> 31 << 3;
    const uint next = simd_shuffle_xor(number, 1), bits = as_type<uint>(scale);
    if (lane < block && lane % 2 == 0)
        row[scales + column / 2] = uchar(number | next << 4);
    if (lane == 0)
        row[group.x] = uchar(is_key ? bits >> 23 : scale < 0.015625f ? uint(scale * 512.0f) : (bits >> 20) - 960u);
}
KERNEL(store_values, store_in_4_bits<false>)
KERNEL(store_search_keys, store_in_4_bits<true>)

static half4 four_numbers(ushort four)
{
    const ushort4 numbers = ushort4(four, four >> 4, four >> 8, four >> 12), sizes = numbers & 7;
    return as_type<half4>(select(as_type<ushort4>(half4(sizes) * 0.5h), (sizes << 9) + 0x3800, sizes > 1) | (numbers & 8) << 12);
}

static half4 recall(device const uchar *memories, uint place, uint four)   /* of a value */
{
    device const uchar *row = memories + ulong(place) * VALUE_BYTES;
    const ushort scale = row[four / 4];
    return four_numbers(((device const ushort *)(row + VALUE_SCALES))[four]) * (scale < 8 ? half(scale) * (1.0h / 512.0h) : as_type<half>(ushort((scale << 7) + 0x2000)));
}

kernel void convert_to_halves(device const float4 *x [[buffer(0)]], device half4 *y [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    y[i] = in_halves(x[i]);
}

kernel void replicate(device const uint *from [[buffer(0)]], device uint *to [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    to[i] = from[i];
}

/* ---- sums over all teams of a group. The second one adds in the order of the teams. */
static float sum_over_teams(float mine, threadgroup float *found, ushort team, ushort teams, ushort lane)
{
    mine = simd_sum(mine);
    if (lane == 0)
        found[team] = mine;
    WAIT_FOR_GROUP;
    return simd_sum(lane < teams ? found[lane] : 0.0f);
}

static float add_up_teams(float mine, threadgroup float *found, ushort team, ushort teams)
{
    float sum = 0;
    found[team] = simd_sum(mine);
    WAIT_FOR_GROUP;
    for (ushort i = 0; i < teams; i++)
        sum += found[i];
    return sum;
}

/* ---- y = x / rms(x) * weight, for some also in half precision */
template <bool HALVES>
kernel void normalize_row(constant uint &width [[buffer(0)]], device const float4 *x [[buffer(1)]], device const float4 *weight [[buffer(2)]],
    device float4 *y [[buffer(3)]], device half4 *halves [[buffer(4)]], threadgroup float *found [[threadgroup(0)]], THREAD)
{
    const uint fours = width / 4, first = group.x * fours, threads = teams * 32;
    float square = 0;
    for (uint i = member; i < fours; i += threads)
        square += dot(x[first + i], x[first + i]);
    square = sum_over_teams(square, found, team, teams, lane);
    const float scale = 1.0f / sqrt(square / width + SMALLEST_SQUARE);
    for (uint i = member; i < fours; i += threads) {
        const float4 value = in_16_bits((x[first + i] * scale) * weight[i]);
        y[first + i] = value;
        if (HALVES)
            halves[first + i] = in_halves(value);
    }
}
KERNEL(normalize, normalize_row<false>)
KERNEL(normalize_with_halves, normalize_row<true>)

/* ---- positions. The last 64 numbers of a head are 32 pairs; each pair turns by an angle that grows with the position. */
static float4 turn(float4 x, float2 c, float2 s)
{
    return in_16_bits(float4(x.x * c.x - x.y * s.x, x.x * s.x + x.y * c.x, x.z * c.y - x.w * s.y, x.z * s.y + x.w * c.y));
}

struct TurnShape {
    uint width, heads, first_position, step, is_back;
    float speeds[32];
};
kernel void turn_by_position(constant TurnShape &shape [[buffer(0)]], device float *x [[buffer(1)]], THREAD)
{
    const float angle = float(shape.first_position + group.y * shape.step) * shape.speeds[lane];
    const float c = precise::cos(angle), s = shape.is_back ? -precise::sin(angle) : precise::sin(angle);
    device float *pair = x + (group.y * shape.heads + group.x + 1) * shape.width - 64 + 2 * lane;
    const float a = pair[0], b = pair[1];
    pair[0] = in_16_bits(a * c - b * s);
    pair[1] = in_16_bits(a * s + b * c);
}

/* ======== MATRICES OVER A FEW ROWS ======== two to six rows are evaluated together while tokens are generated */

/* A row of a matrix in four bits: a code for every input, then a scale for every 32 of them. A code c stands for c - 8. */
#define FOUR_BIT_ROW(inputs) ((inputs) / 32 * 17)
static half decode_scale(uint code) { return as_type<half>(ushort((code & 0x80u) << 8 | (code & 0x7fu) << 7)) * 4.0h; }

/* The codes c are read as the numbers 1024 + c; 'offset' takes away what is too much, for all eight of them at once. */
static float multiply_eight(uint codes, float4 a, float4 b, float offset)
{
    const half2 h0 = as_type<half2>((codes & 0x000F000Fu) | 0x64006400u), h1 = as_type<half2>((codes >> 4 & 0x000F000Fu) | 0x64006400u);
    const half2 h2 = as_type<half2>((codes >> 8 & 0x000F000Fu) | 0x64006400u), h3 = as_type<half2>((codes >> 12 & 0x000F000Fu) | 0x64006400u);
    return fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
           fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, offset))))))));
}

/* Every team multiplies ROWS inputs with OUTPUTS rows of the matrix. Each of its lanes takes eight numbers of every eighth block. */
template <short ROWS, short OUTPUTS>
static void multiply_four_bits(device const uchar *matrix, uint inputs, uint outputs, uint first_output, device const half *x, uint row_length,
    uint first_block, uint block_step, ushort lane, thread float (&sums)[ROWS][OUTPUTS])
{
    device const uchar *lines[OUTPUTS];
    EACH(output, OUTPUTS) lines[output] = matrix + min(first_output + output, outputs - 1) * FOUR_BIT_ROW(inputs);
    EACH(row, ROWS) EACH(output, OUTPUTS) sums[row][output] = 0;
    _Pragma("clang loop unroll(disable)") for (uint block = first_block + lane / 4; block < inputs / 32; block += block_step) {
        const uint at = 32 * block + 8 * (lane % 4);
        uint codes[OUTPUTS], scales[OUTPUTS];
        float4 left[ROWS], right[ROWS];
        float offsets[ROWS];
        EACH(output, OUTPUTS) codes[output] = *(device const uint *)(lines[output] + at / 2);
        EACH(output, OUTPUTS) scales[output] = lines[output][inputs / 2 + block];
        EACH(row, ROWS) {
            const float4 a = float4(((device const half4 *)(x + row * row_length + at))[0]), b = float4(((device const half4 *)(x + row * row_length + at))[1]);
            left[row] = a;
            right[row] = b;
            offsets[row] = -1032.0f * (((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w)));
        }
        EACH(output, OUTPUTS) {
            const float scale = decode_scale(scales[output]);
            EACH(row, ROWS)
                sums[row][output] = fma(multiply_eight(codes[output], left[row], right[row], offsets[row]), scale, sums[row][output]);
        }
    }
}

/* Every team has outputs of its own (SHARED 1), or two teams share theirs, and add up what each has found (2). */
template <short ROWS, short OUTPUTS, short SHARED, bool ROUNDED>
static void compute_outputs(constant uint2 &shape, device const uchar *matrix, device const half *x, device float *y, threadgroup float *found, uint group,
    ushort team, ushort teams, ushort lane)
{
    const uint first = (group * (teams / SHARED) + team / SHARED) * OUTPUTS;
    float sums[ROWS][OUTPUTS];
    multiply_four_bits<ROWS, OUTPUTS>(matrix, shape.x, shape.y, first, x, shape.x, team % SHARED * 8, SHARED * 8, lane, sums);
    EACH(row, ROWS) EACH(output, OUTPUTS) {
        sums[row][output] = simd_sum(sums[row][output]);
        if (SHARED == 2 && team % 2 && lane == 0)
            found[(team / 2 * ROWS + row) * OUTPUTS + output] = sums[row][output];
    }
    if (SHARED == 2)
        WAIT_FOR_GROUP;
    if (lane || team % SHARED)
        return;
    EACH(row, ROWS) EACH(output, OUTPUTS) {
        if (first + output >= shape.y)
            continue;
        const float sum = SHARED == 2 ? sums[row][output] + found[(team / 2 * ROWS + row) * OUTPUTS + output] : sums[row][output];
        y[row * shape.y + first + output] = ROUNDED ? in_16_bits(sum) : sum;
    }
}

template <short ROWS, short OUTPUTS, short SHARED, bool ROUNDED>
kernel void multiply_rows(constant uint2 &shape [[buffer(0)]], device const uchar *matrix [[buffer(1)]], device const half *x [[buffer(2)]],
    device float *y [[buffer(3)]], threadgroup float *found [[threadgroup(0)]], THREAD)
{
    compute_outputs<ROWS, OUTPUTS, SHARED, ROUNDED>(shape, matrix, x, y, found, group.x, team, teams, lane);
}
KERNEL(shared_matrix_2, multiply_rows<2, 8, 2, true>)
KERNEL(shared_matrix_3, multiply_rows<3, 8, 2, true>)
KERNEL(shared_matrix_4, multiply_rows<4, 8, 2, true>)
KERNEL(shared_matrix_5, multiply_rows<5, 4, 2, true>)
KERNEL(shared_matrix_6, multiply_rows<6, 4, 2, true>)
KERNEL(own_matrix_2, multiply_rows<2, 8, 1, true>)
KERNEL(own_matrix_3, multiply_rows<3, 8, 1, true>)
KERNEL(own_matrix_4, multiply_rows<4, 8, 1, true>)
KERNEL(own_matrix_5, multiply_rows<5, 4, 1, true>)
KERNEL(own_matrix_6, multiply_rows<6, 4, 1, true>)
KERNEL(output_matrix_2, multiply_rows<2, 8, 1, false>)
KERNEL(output_matrix_3, multiply_rows<3, 8, 1, false>)
KERNEL(output_matrix_4, multiply_rows<4, 8, 1, false>)
KERNEL(output_matrix_5, multiply_rows<5, 4, 1, false>)
KERNEL(output_matrix_6, multiply_rows<6, 4, 1, false>)
KERNEL(vocabulary_matrix_2, multiply_rows<2, 8, 2, false>)
KERNEL(vocabulary_matrix_3, multiply_rows<3, 8, 2, false>)
KERNEL(vocabulary_matrix_4, multiply_rows<4, 8, 2, false>)
KERNEL(vocabulary_matrix_5, multiply_rows<5, 4, 2, false>)
KERNEL(vocabulary_matrix_6, multiply_rows<6, 4, 2, false>)

/* Five and six rows in tiles of eight by eight. A group computes 32 outputs; each of its four teams takes every fourth block of the inputs, then they add up what
   they have found. A lane holds two numbers of a tile: in this line, in this column and the next. */
template <short ROWS>
kernel void multiply_rows_in_tiles(constant uint *shape [[buffer(0)]], device const uchar *matrix [[buffer(1)]], device const half *x [[buffer(2)]],
    device float *y [[buffer(3)]], threadgroup float2 *found [[threadgroup(0)]], THREAD)
{
    const uint inputs = shape[0], outputs = shape[1], line = (lane & 16) >> 2 | (lane & 6) >> 1, column = (lane & 8) >> 1 | (lane & 1) << 1;
    const uint at = (line >> 1) * 8 + (line & 1) * 4, last_row = ROWS - 1;
    device const uchar *first_line = matrix + (group.x * 32 + line) * FOUR_BIT_ROW(inputs);
    simdgroup_half8x8 sums[4];   /* fewer joules than in floats, see multiply_panel */
    EACH(i, 4) sums[i] = simdgroup_half8x8(0.0h);
    _Pragma("clang loop unroll(disable)")
    for (uint block = team; block < inputs / 32; block += 4) {
        const half4 a = *(device const half4 *)(x + min(column, last_row) * inputs + 32 * block + at);
        const half4 b = *(device const half4 *)(x + min(column + 1, last_row) * inputs + 32 * block + at);
        uint codes[4];
        half scales[4];
        EACH(i, 4) {
            device const uchar *numbers = first_line + i * 8 * FOUR_BIT_ROW(inputs);
            codes[i] = ((device const uint *)numbers)[block * 4 + column / 2];
            scales[i] = decode_scale(numbers[inputs / 2 + block]);
        }
        EACH(k, 4) {
            simdgroup_half8x8 rows;
            rows.thread_elements()[0] = a[k];
            rows.thread_elements()[1] = b[k];
            EACH(i, 4) {   /* four bits behind the bits of 1,024 are 1,024 to 1,039: less 1,032 they are -8 to 7 */
                const half2 two = (as_type<half2>((codes[i] >> (4 * k) & 0x000f000fu) | 0x64006400u) - half2(1032.0h)) * scales[i];
                simdgroup_half8x8 tile;
                tile.thread_elements()[0] = two.x;
                tile.thread_elements()[1] = two.y;
                simdgroup_multiply_accumulate(sums[i], tile, rows, sums[i]);
            }
        }
    }
    EACH(i, 4) found[i * 128 + team * 32 + lane] = float2(float(sums[i].thread_elements()[0]), float(sums[i].thread_elements()[1]));
    WAIT_FOR_GROUP;
    if (column > last_row)
        return;
    threadgroup const float2 *by_team = found + team * 128 + lane;
    const float2 sum = (by_team[0] + by_team[32]) + (by_team[64] + by_team[96]);
    const uint output = group.x * 32 + team * 8 + line;
    y[column * outputs + output] = shape[2] ? in_16_bits(sum.x) : sum.x;
    if (column < last_row)
        y[(column + 1) * outputs + output] = shape[2] ? in_16_bits(sum.y) : sum.y;
}
KERNEL(tiled_matrix_5, multiply_rows_in_tiles<5>)
KERNEL(tiled_matrix_6, multiply_rows_in_tiles<6>)

/* Eight matrices beside each other: each takes eight of the 64 heads, and what comes out has half precision. */
template <short ROWS, short OUTPUTS>
kernel void multiply_head_groups(device const uchar *matrices [[buffer(1)]], device const half *heads [[buffer(2)]], device half *y [[buffer(3)]],
    threadgroup float *found [[threadgroup(0)]], THREAD)
{
    const uint first = (group.x * (teams / 2) + team / 2) * OUTPUTS + group.z * 1024, mine = team * ROWS * OUTPUTS;
    float sums[ROWS][OUTPUTS];
    multiply_four_bits<ROWS, OUTPUTS>(matrices, 4096, 8192, first, heads + group.z * 4096, HEADS * HEAD_WIDTH, team % 2 * 8, 16, lane, sums);
    EACH(row, ROWS) EACH(output, OUTPUTS) {
        const float sum = simd_sum(sums[row][output]);
        if (lane == 0)
            found[mine + row * OUTPUTS + output] = sum;
    }
    WAIT_FOR_GROUP;
    if (team % 2 == 0 && lane < ROWS * OUTPUTS)
        y[lane / OUTPUTS * 8192 + first + lane % OUTPUTS] = in_halves(in_16_bits(found[mine + lane] + found[mine + ROWS * OUTPUTS + lane]));
}
KERNEL(head_groups_2, multiply_head_groups<2, 8>)
KERNEL(head_groups_3, multiply_head_groups<3, 8>)
KERNEL(head_groups_4, multiply_head_groups<4, 8>)
KERNEL(head_groups_5, multiply_head_groups<5, 4>)
KERNEL(head_groups_6, multiply_head_groups<6, 4>)

/* ---- matrices with eight bits a number, where 32 numbers have a power of two as their scale, or in half precision */
struct EightBits {
    device const char4 *numbers;
    device const char *scales;
    EightBits(device const uchar *matrix, uint inputs, uint row)
        : numbers((device const char4 *)(matrix + row * (inputs / 32 * 33))), scales((device const char *)numbers + inputs) {}
    float4 four(uint block, uint i) const { return float4(numbers[block * 8 + i]) * as_type<float>(uint(scales[block] + 127) << 23); }
};
struct SixteenBits {
    device const half4 *numbers;
    SixteenBits(device const uchar *matrix, uint inputs, uint row) : numbers((device const half4 *)(matrix + row * inputs * 2)) {}
    float4 four(uint block, uint i) const { return float4(numbers[block * 8 + i]); }
};
/* Further matrices of this shape may stand behind the first one and be asked with the same rows (group.y): every shape.z-th of them, and their results begin in
   row shape.w, six rows for each. */
template <typename Format, short ROWS, short OUTPUTS>
kernel void multiply_plain_rows(constant uint4 &shape [[buffer(0)]], device const uchar *matrix [[buffer(1)]], device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]], threadgroup float *found [[threadgroup(0)]], THREAD)
{
    const uint which = group.y * shape.z, first_row = which ? shape.w + (which - 1) * 6 : 0;
    float sums[ROWS][OUTPUTS];
    EACH(row, ROWS) EACH(output, OUTPUTS) sums[row][output] = 0;
    for (uint block = team * 8 + lane / 4; block < shape.x / 32; block += teams * 8) {
        const uint at = 32 * block + 8 * (lane % 4);
        float4 left[ROWS], right[ROWS];
        EACH(row, ROWS) {
            left[row] = *(device const float4 *)(x + row * shape.x + at);
            right[row] = *(device const float4 *)(x + row * shape.x + at + 4);
        }
        EACH(output, OUTPUTS) {
            const Format line(matrix, shape.x, which * shape.y + group.x * OUTPUTS + output);
            const float4 a = line.four(block, lane % 4 * 2), b = line.four(block, lane % 4 * 2 + 1);
            EACH(row, ROWS) sums[row][output] += dot(a, left[row]) + dot(b, right[row]);
        }
    }
    EACH(row, ROWS) EACH(output, OUTPUTS) {
        const float sum = simd_sum(sums[row][output]);
        if (lane == 0)
            found[(row * OUTPUTS + output) * teams + team] = sum;
    }
    WAIT_FOR_GROUP;
    if (team)
        return;
    EACH(row, ROWS) EACH(output, OUTPUTS) {
        const float sum = simd_sum(lane < teams ? found[(row * OUTPUTS + output) * teams + lane] : 0.0f);
        if (lane == 0)
            y[(first_row + row) * shape.y + group.x * OUTPUTS + output] = sum;
    }
}
KERNEL(router_matrix_2, multiply_plain_rows<EightBits, 2, 4>)
KERNEL(router_matrix_3, multiply_plain_rows<EightBits, 3, 2>)
KERNEL(router_matrix_4, multiply_plain_rows<EightBits, 4, 2>)
KERNEL(router_matrix_5, multiply_plain_rows<EightBits, 5, 2>)
KERNEL(router_matrix_6, multiply_plain_rows<EightBits, 6, 2>)
KERNEL(f16_matrix_2, multiply_plain_rows<SixteenBits, 2, 4>)
KERNEL(f16_matrix_3, multiply_plain_rows<SixteenBits, 3, 2>)
KERNEL(f16_matrix_4, multiply_plain_rows<SixteenBits, 4, 2>)
KERNEL(f16_matrix_5, multiply_plain_rows<SixteenBits, 5, 2>)
KERNEL(f16_matrix_6, multiply_plain_rows<SixteenBits, 6, 2>)

/* ======== MATRICES OVER A PAGE ======== */

/* The rows of a page become columns: number k of row 64 p + c goes to [p][k][c], in half precision. */
kernel void pack_columns(constant uint2 &shape [[buffer(0)]], device const float *x [[buffer(1)]], device half *packed [[buffer(2)]], THREAD)
{
    threadgroup half4 square[32][18];   /* 32 numbers of 64 rows; a little wider than that, or the threads meet at the same places */
    const uint first_row = 64 * group.y, first = 32 * group.x;
    for (uint i = member; i < 32 * 64; i += 256) {
        const uint row = i / 32, number = i % 32;
        ((threadgroup half *)square[number])[row] = first_row + row < shape.y ? half(x[(first_row + row) * shape.x + first + number]) : 0.0h;
    }
    WAIT_FOR_GROUP;
    device half4 *to = (device half4 *)(packed + ((group.y * shape.x + first + member / 8) * 64 + member % 8 * 8));
    to[0] = square[member / 8][member % 8 * 2];
    to[1] = square[member / 8][member % 8 * 2 + 1];
}

/* Such columns, as the processor's matrix units leave them, become rows again. */
kernel void unpack_columns(constant uint2 &shape [[buffer(0)]], device const half *packed [[buffer(1)]], device float4 *y [[buffer(2)]],
    uint2 at [[thread_position_in_grid]])
{
    device const half *from = packed + (at.y / 64 * shape.x + 4 * at.x) * 64 + at.y % 64;
    y[at.y * (shape.x / 4) + at.x] = in_16_bits(float4(from[0], from[64], from[128], from[192]));
}

/* 128 outputs for a panel of COLUMNS rows: every thread unpacks one row of the matrix, every team adds up 32 of them for all rows. The product is a
   part of the sum when the matrix is cut into slices; or the rounded result; or the middle of the two output matrices, for one of eight groups of
   heads, as columns in half precision. group: the outputs, the slice and the panel; for heads the outputs, the panel and the group of heads.
   THE SUMS STAND IN HALF PRECISION: .85 of the joules of sums in floats, and the GPU has so many watts and no more. They lose 1e-4 of the squares,
   the four bits of the matrix a hundred times that. */
struct PanelShape {
    int inputs, outputs, rows, is_rounded, slices;
};
enum PanelResult { WHOLE, PART, HEAD_GROUP };
template <int COLUMNS, PanelResult RESULT>
kernel void multiply_panel(constant PanelShape &shape [[buffer(0)]], device const uchar *matrix [[buffer(1)]], device const half *x [[buffer(2)]],
    device float *y [[buffer(3)]], threadgroup half *room [[threadgroup(0)]], THREAD)
{
    constexpr int OUTPUTS = 128, SQUARES = COLUMNS / 8, WEIGHTS_ROW = 40;
    const int inputs = shape.inputs, outputs = shape.outputs, blocks = inputs / 32, slices = RESULT == PART ? shape.slices : 1;
    const int slice = RESULT == PART ? group.y : 0, panel = RESULT == HEAD_GROUP ? group.y : group.z;
    const int first_block = blocks * slice / slices, end = blocks * (slice + 1) / slices, first_output = group.x * OUTPUTS;
    const int number = member / 4, column = member % 4 * (COLUMNS / 4);
    threadgroup half *weights = room, *columns = room + OUTPUTS * WEIGHTS_ROW;
    if (RESULT == HEAD_GROUP) {
        matrix += group.z * 1024 * FOUR_BIT_ROW(4096);
        x += (panel * HEADS * HEAD_WIDTH + group.z * 4096) * 64;
    } else {
        x += panel * inputs * 64;
    }
    device const uchar *line = matrix + (first_output + member) * FOUR_BIT_ROW(inputs);
    simdgroup_half8x8 sums[4][SQUARES];
    EACH(i, 4) EACH(j, SQUARES) sums[i][j] = simdgroup_half8x8(0.0h);
    uint4 codes = uint4(((device const packed_uint4 *)line)[first_block]);
    half scale = decode_scale(line[inputs / 2 + first_block]);
    for (int block = first_block; block < end; block++) {
        EACH(i, 4) {
            half2 pairs[4];
            EACH(k, 4) pairs[k] = (as_type<half2>((codes[i] >> (4 * k) & 0x000f000fu) | 0x64006400u) - half2(1032.h)) * scale;
            threadgroup half4 *eight = (threadgroup half4 *)(weights + member * WEIGHTS_ROW + i * 8);
            eight[0] = half4(pairs[0].x, pairs[1].x, pairs[2].x, pairs[3].x);
            eight[1] = half4(pairs[0].y, pairs[1].y, pairs[2].y, pairs[3].y);
        }
        EACH(i, COLUMNS / 16)
            *(threadgroup half4 *)(columns + number * COLUMNS + column + 4 * i) =
                *(device const half4 *)(x + (32 * block + number) * 64 + column + 4 * i);
        WAIT_FOR_GROUP;
        if (block + 1 < end) {   /* the next block is on its way while this one is multiplied */
            codes = uint4(((device const packed_uint4 *)line)[block + 1]);
            scale = decode_scale(line[inputs / 2 + block + 1]);
        }
        for (int k = 0; k < 32; k += 8) {
            simdgroup_half8x8 a[4], b[SQUARES];
            EACH(i, 4) simdgroup_load(a[i], weights + (32 * team + 8 * i) * WEIGHTS_ROW + k, WEIGHTS_ROW);
            EACH(j, SQUARES) simdgroup_load(b[j], columns + k * COLUMNS + 8 * j, COLUMNS);
            EACH(i, 4) EACH(j, SQUARES) simdgroup_multiply_accumulate(sums[i][j], a[i], b[j], sums[i][j]);
        }
        WAIT_FOR_GROUP;
    }
    EACH(i, 4) EACH(j, SQUARES) {
        const int row = first_output + 32 * team + 8 * i;
        simdgroup_float8x8 square;
        EACH(k, 2) square.thread_elements()[k] = float(sums[i][j].thread_elements()[k]);
        if (RESULT != PART)
            square = in_16_bits(square);
        if (RESULT == HEAD_GROUP)
            simdgroup_store(in_halves(square), (device half *)y + (panel * 8192 + group.z * 1024 + row) * 64 + 8 * j, 64);
        else
            simdgroup_store(square, y + ((panel * slices + slice) * 64 + 8 * j) * outputs + row, outputs, ulong2(0, 0), true);
    }
}
KERNEL(whole_matrix_16, multiply_panel<16, WHOLE>)
KERNEL(whole_matrix_32, multiply_panel<32, WHOLE>)
KERNEL(whole_matrix_48, multiply_panel<48, WHOLE>)
KERNEL(whole_matrix_64, multiply_panel<64, WHOLE>)
KERNEL(split_matrix_16, multiply_panel<16, PART>)
KERNEL(split_matrix_32, multiply_panel<32, PART>)
KERNEL(split_matrix_48, multiply_panel<48, PART>)
KERNEL(split_matrix_64, multiply_panel<64, PART>)
KERNEL(page_head_groups_16, multiply_panel<16, HEAD_GROUP>)
KERNEL(page_head_groups_32, multiply_panel<32, HEAD_GROUP>)
KERNEL(page_head_groups_48, multiply_panel<48, HEAD_GROUP>)
KERNEL(page_head_groups_64, multiply_panel<64, HEAD_GROUP>)

/* The parts of a sum that was cut into slices; 'at' is a place in a panel and the number of the panel. */
kernel void add_parts(constant PanelShape &shape [[buffer(0)]], device const float4 *parts [[buffer(1)]], device float4 *y [[buffer(2)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint panel = 16 * shape.outputs, place = at.y * panel + at.x;
    if (place >= uint(shape.rows * shape.outputs) / 4)
        return;
    parts += at.y * shape.slices * panel + at.x;
    float4 sum = parts[0];
    for (int slice = 1; slice < shape.slices; slice++)
        sum += parts[slice * panel];
    y[place] = shape.is_rounded ? in_16_bits(sum) : sum;
}

/* ---- matrices that are not compressed, over 32 rows of a page: a team takes every fourth stretch of the inputs */
template <typename Number, typename Square, int STRETCH, short OUTPUT_SQUARES>
kernel void multiply_plain_page(constant uint2 &shape [[buffer(0)]], device const Number *matrix [[buffer(1)]], device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]], threadgroup float *found [[threadgroup(0)]], THREAD)
{
    constexpr int OUTPUTS = 8 * OUTPUT_SQUARES;
    const uint inputs = shape.x, first_output = group.x * OUTPUTS, first_row = group.y * 32;
    simdgroup_float8x8 sums[OUTPUT_SQUARES][4];
    EACH(i, OUTPUT_SQUARES) EACH(j, 4) sums[i][j] = simdgroup_float8x8(0.0f);
    for (uint stretch = team * STRETCH; stretch < inputs; stretch += 4 * STRETCH)
        for (uint k = stretch; k < stretch + STRETCH; k += 8) {
            Square a[OUTPUT_SQUARES];
            EACH(i, OUTPUT_SQUARES) simdgroup_load(a[i], matrix + (first_output + 8 * i) * inputs + k, inputs);
            EACH(j, 4) {
                simdgroup_float8x8 b;
                simdgroup_load(b, x + (first_row + 8 * j) * inputs + k, inputs, ulong2(0, 0), true);
                if constexpr (is_same<Number, half>::value) {
                    const simdgroup_half8x8 halves = in_halves(b);
                    EACH(i, OUTPUT_SQUARES) simdgroup_multiply_accumulate(sums[i][j], a[i], halves, sums[i][j]);
                } else {
                    EACH(i, OUTPUT_SQUARES) simdgroup_multiply_accumulate(sums[i][j], a[i], b, sums[i][j]);
                }
            }
        }
    EACH(i, OUTPUT_SQUARES) EACH(j, 4) simdgroup_store(sums[i][j], found + (team * OUTPUTS + 8 * i) * 32 + 8 * j, 32);
    WAIT_FOR_GROUP;
    for (uint i = member; i < OUTPUTS * 32; i += 128)
        y[(first_row + i % 32) * shape.y + first_output + i / 32] =
            found[i] + found[OUTPUTS * 32 + i] + found[2 * OUTPUTS * 32 + i] + found[3 * OUTPUTS * 32 + i];
}
KERNEL(page_router_matrix, multiply_plain_page<bfloat, simdgroup_bfloat8x8, 8, 4>)
KERNEL(page_f16_matrix, multiply_plain_page<half, simdgroup_half8x8, 32, 4>)

/* ======== FOUR STREAMS ======== A row is carried on in four copies. In front of every half of a layer they are combined, and behind
   it each of them gets a share of the answer. A matrix computes from the streams what these shares are: 24 numbers for a row. */

static float sum_of(float4 x) { return x.x + x.y + x.z + x.w; }

/* 4: how the streams are combined; 4: what each one gets of the answer; 4 x 4: what each one keeps of all of them. The last sixteen
   are positive and add up to 1 in both directions: they are divided by their sums twenty times, row by row and column by column. */
static void balance(device const float *mix, device const float *scale, device const float *base, device float *shares)
{
    device const float4 *from = (device const float4 *)mix, *start = (device const float4 *)base;
    device float4 *to = (device float4 *)shares;
    float4 rows[4];
    to[0] = 0.5f * tanh(0.5f * (from[0] * scale[0] + start[0])) + 0.5f + SMALLEST_SHARE;
    to[1] = 1.0f + tanh(0.5f * (from[1] * scale[1] + start[1]));
    EACH(i, 4) {
        rows[i] = from[2 + i] * scale[2] + start[2 + i];
        rows[i] = exp(rows[i] - max(max(rows[i].x, rows[i].y), max(rows[i].z, rows[i].w)));
        rows[i] = rows[i] * (1.0f / sum_of(rows[i])) + SMALLEST_SHARE;
    }
    float4 columns = 1.0f / (rows[0] + rows[1] + rows[2] + rows[3] + SMALLEST_SHARE);
    EACH(i, 4) rows[i] *= columns;
    for (int time = 1; time < 20; time++) {
        EACH(i, 4) rows[i] *= 1.0f / (sum_of(rows[i]) + SMALLEST_SHARE);
        columns = 1.0f / (rows[0] + rows[1] + rows[2] + rows[3] + SMALLEST_SHARE);
        EACH(i, 4) rows[i] *= columns;
    }
    EACH(i, 4) to[2 + i] = rows[i];
}

kernel void balance_shares(device const float *mixes [[buffer(0)]], device const float *scale [[buffer(1)]], device const float *base [[buffer(2)]],
    device float *shares [[buffer(3)]], uint row [[thread_position_in_grid]])
{
    balance(mixes + SHARES * row, scale, base, shares + SHARES * row);
}

/* The first streams of a text have shares of their own, four for a row. */
kernel void combine_streams(constant uint &shares_per_row [[buffer(0)]], device const float4 *streams [[buffer(1)]], device const float *shares [[buffer(2)]],
    device float4 *y [[buffer(3)]], uint2 at [[thread_position_in_grid]])
{
    float4 sum = 0;
    EACH(stream, STREAMS)
        sum += streams[(at.y * STREAMS + stream) * (ROW_WIDTH / 4) + at.x] * shares[at.y * shares_per_row + stream];
    y[at.y * (ROW_WIDTH / 4) + at.x] = in_16_bits(sum);
}

/* What one stream becomes: its share of the answer, and what it keeps of all four. */
static float4 share_out(float4 answer, const thread float4 (&before)[STREAMS], device const float *shares, short stream)
{
    float4 sum = answer * shares[4 + stream];
    EACH(i, STREAMS) sum += shares[8 + stream + 4 * i] * before[i];
    return in_16_bits(sum);
}

kernel void distribute_to_streams(device const float4 *answer [[buffer(0)]], device const float4 *from [[buffer(1)]], device const float *shares [[buffer(2)]],
    device float4 *to [[buffer(3)]], uint2 at [[thread_position_in_grid]])
{
    const uint place = at.y * STREAMS_WIDTH / 4 + at.x;
    float4 before[STREAMS];
    EACH(i, STREAMS) before[i] = from[place + i * (ROW_WIDTH / 4)];
    EACH(stream, STREAMS)
        to[place + stream * (ROW_WIDTH / 4)] = share_out(answer[at.y * (ROW_WIDTH / 4) + at.x], before, shares + at.y * SHARES, stream);
}

/* The end of one half of a layer and the beginning of the next: the answer goes into the streams, and these are combined and
   normalized. The scale of all four together is left in 'mixes' for the matrix that computes the next shares. */
kernel void begin_next_half(constant uint &is_corrected [[buffer(0)]], device const float4 *answers [[buffer(1)]], device const float4 *from [[buffer(2)]],
    device const float *all_shares [[buffer(3)]], device float4 *to [[buffer(4)]], device float *mixes [[buffer(5)]], device const float4 *weight [[buffer(6)]],
    device float4 *normalized [[buffer(7)]], device half4 *halves [[buffer(8)]], device const float *amounts [[buffer(9)]],
    device const float4 *directions [[buffer(10)]], threadgroup float *found [[threadgroup(0)]], THREAD)
{
    const uint row = group.x, fours = ROW_WIDTH / 4, threads = teams * 32;
    device const float *shares = all_shares + row * SHARES;
    float4 combined[4];
    float square = 0, square_of_all = 0;
    int count = 0;
    for (uint i = member; i < fours; i += threads, count++) {
        float4 answer = answers[row * fours + i], before[STREAMS], sum = 0;
        if (is_corrected) {
            float4 correction = 0;
            for (int k = 0; k < CORRECTIONS_PER_ROW; k++)
                correction += amounts[row * CORRECTIONS_PER_ROW + k] * directions[k * fours + i];
            answer += correction;
        }
        EACH(k, STREAMS) before[k] = from[(row * STREAMS + k) * fours + i];
        EACH(stream, STREAMS) {
            const float4 x = share_out(answer, before, shares, stream);
            to[(row * STREAMS + stream) * fours + i] = x;
            square_of_all += dot(x, x);
            sum += x * shares[stream];
        }
        combined[count] = in_16_bits(sum);
        square += dot(combined[count], combined[count]);
    }
    square = add_up_teams(square, found, team, teams);
    WAIT_FOR_GROUP;
    square_of_all = add_up_teams(square_of_all, found, team, teams);
    if (member == 0)
        mixes[row * SHARES] = 1.0f / sqrt(square_of_all / STREAMS_WIDTH + SMALLEST_SQUARE);
    const float scale = 1.0f / sqrt(square / ROW_WIDTH + SMALLEST_SQUARE);
    count = 0;
    for (uint i = member; i < fours; i += threads, count++) {
        const float4 value = in_16_bits((combined[count] * scale) * weight[i]);
        normalized[row * fours + i] = value;
        halves[row * fours + i] = in_halves(value);
    }
}

/* Where the streams of a row stand already, only their scale is needed. */
kernel void measure_streams(device const float4 *streams [[buffer(0)]], device float *mixes [[buffer(1)]], threadgroup float *found [[threadgroup(0)]], THREAD)
{
    float square = 0;
    streams += group.x * (STREAMS_WIDTH / 4);
    for (uint i = member; i < STREAMS_WIDTH / 4; i += teams * 32)
        square += dot(streams[i], streams[i]);
    square = sum_over_teams(square, found, team, teams, lane);
    if (member == 0)
        mixes[group.x * SHARES] = 1.0f / sqrt(square / STREAMS_WIDTH + SMALLEST_SQUARE);
}

/* ---- the matrix of the shares: 20,480 inputs, which are the four streams normalized together, and 24 outputs. Every output is
   computed in eight slices. Whoever finishes the last slice of an output adds it up; whoever finishes the last output of a row balances
   the shares. notes: for every row the slices [8 x 24], the outputs [24], how many slices of each are done [24], and in the last place
   how many outputs. */
struct MixerShape {
    uint groups, groups_a, groups_b;   /* so many groups for the shares, and for each of the two matrices beside them */
};
enum { OUTPUT_NOTES = 192, SLICES_DONE = 216, OUTPUTS_DONE = 255, NOTES_PER_ROW = 256, BALANCED_MIXES = 64 };
#define FENCE atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)

static float multiply_slice(device const half4 *weights, device const float4 *streams, float scale, uint slice, ushort lane)
{
    float sum = 0;
    for (uint block = slice * 16 + lane / 2; block < STREAMS_WIDTH / 32; block += 128) {
        const uint at = block * 8 + lane % 2 * 4;
        float part = 0;
        EACH(i, 4) part += dot(float4(weights[at + i]), as_type<float4>(as_type<uint4>(streams[at + i] * scale)));
        sum += part;
    }
    return simd_sum(sum);
}

static void compute_shares(device const float4 *streams, device const half4 *matrix, device float *mixes, device atomic_uint *all_notes,
    device const float *scale, device const float *base, device float *shares, threadgroup uint *is_last, uint group, ushort team, ushort teams, ushort lane)
{
    const uint groups_per_output = 8 / teams, row = group / (SHARES * groups_per_output), output = group / groups_per_output % SHARES;
    const uint slice = group % groups_per_output * teams + team;
    device atomic_uint *notes = all_notes + NOTES_PER_ROW * row;
    const float product = multiply_slice(matrix + output * (STREAMS_WIDTH / 4), streams + row * (STREAMS_WIDTH / 4), mixes[SHARES * row], slice, lane);
    if (lane == 0)
        atomic_store_explicit(&notes[8 * output + slice], as_type<uint>(product), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (team == 0 && lane == 0) {   /* without the fences the last group sometimes added what the layer before had left there */
        FENCE;
        *is_last = atomic_fetch_add_explicit(&notes[SLICES_DONE + output], 1u, memory_order_relaxed) == groups_per_output - 1;
        FENCE;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*is_last || team)
        return;
    const float sum = simd_sum(lane < 8 ? as_type<float>(atomic_load_explicit(&notes[8 * output + lane], memory_order_relaxed)) : 0.0f);
    if (lane)
        return;
    atomic_store_explicit(&notes[SLICES_DONE + output], 0u, memory_order_relaxed);
    atomic_store_explicit(&notes[OUTPUT_NOTES + output], as_type<uint>(sum), memory_order_relaxed);
    FENCE;
    if (atomic_fetch_add_explicit(&notes[OUTPUTS_DONE], 1u, memory_order_relaxed) != SHARES - 1)
        return;
    FENCE;
    atomic_store_explicit(&notes[OUTPUTS_DONE], 0u, memory_order_relaxed);
    device float *mix = mixes + SHARES * (row + BALANCED_MIXES);
    for (int i = 0; i < SHARES; i++)
        mix[i] = as_type<float>(atomic_load_explicit(&notes[OUTPUT_NOTES + i], memory_order_relaxed));
    balance(mix, scale, base, shares + SHARES * row);
}

/* Two matrices over the same rows, and beside them the shares of the streams. */
template <short ROWS, short OUTPUTS, short SHARED>
kernel void multiply_two_matrices(constant uint2 &shape_a [[buffer(0)]], device const uchar *matrix_a [[buffer(1)]], device const half *x [[buffer(2)]],
    device float *a [[buffer(3)]], constant uint2 &shape_b [[buffer(4)]], device const uchar *matrix_b [[buffer(5)]], device float *b [[buffer(6)]],
    constant MixerShape &mixer_shape [[buffer(7)]], device const float4 *streams [[buffer(8)]], device const half4 *mixer [[buffer(9)]],
    device float *mixes [[buffer(10)]], device atomic_uint *notes [[buffer(11)]], device const float *scale [[buffer(12)]],
    device const float *base [[buffer(13)]], device float *shares [[buffer(14)]], threadgroup float *found [[threadgroup(0)]], THREAD)
{
    uint number = group.x;
    if (number < mixer_shape.groups) {
        compute_shares(streams, mixer, mixes, notes, scale, base, shares, (threadgroup uint *)found, number, team, teams, lane);
        return;
    }
    number -= mixer_shape.groups;
    if (number < mixer_shape.groups_a)
        compute_outputs<ROWS, OUTPUTS, SHARED, true>(shape_a, matrix_a, x, a, found, number, team, teams, lane);
    else
        compute_outputs<ROWS, OUTPUTS, SHARED, true>(shape_b, matrix_b, x, b, found, number - mixer_shape.groups_a, team, teams, lane);
}
KERNEL(matrix_pair_2, multiply_two_matrices<2, 8, 2>)
KERNEL(matrix_pair_3, multiply_two_matrices<3, 8, 2>)
KERNEL(matrix_pair_4, multiply_two_matrices<4, 8, 2>)
KERNEL(matrix_pair_5, multiply_two_matrices<5, 4, 1>)
KERNEL(matrix_pair_6, multiply_two_matrices<6, 4, 1>)

/* ---- the same for a page: a sixteenth of the inputs for 32 rows, three times eight outputs and the squares of the inputs */
constant uint MIXER_STRETCH = STREAMS_WIDTH / 16;
kernel void page_mixer(constant uint2 &shape [[buffer(0)]], device const half *mixer [[buffer(1)]], device const float *streams [[buffer(2)]],
    device float *parts [[buffer(3)]], THREAD)
{
    const uint begin = group.x * MIXER_STRETCH;
    uint rows[4];
    float squares[4];
    simdgroup_float8x8 sums[3][4];
    EACH(i, 4) {
        rows[i] = min((group.y * 4 + i) * 8, shape.x - 8);
        squares[i] = 0;
    }
    EACH(i, 3) EACH(j, 4) sums[i][j] = simdgroup_float8x8(0.0f);
    for (uint k = begin + team * 8; k < begin + MIXER_STRETCH; k += 32) {
        simdgroup_half8x8 a[3];
        simdgroup_float8x8 b[4];
        EACH(i, 3) simdgroup_load(a[i], mixer + i * 8 * STREAMS_WIDTH + k, STREAMS_WIDTH);
        EACH(j, 4) {
            simdgroup_load(b[j], streams + rows[j] * STREAMS_WIDTH + k, STREAMS_WIDTH, ulong2(0, 0), true);
            const float2 pair = ((device const float2 *)(streams + (rows[j] + lane / 4) * STREAMS_WIDTH + k))[lane % 4];
            squares[j] += dot(pair, pair);
        }
        EACH(i, 3) EACH(j, 4) simdgroup_multiply_accumulate(sums[i][j], a[i], b[j], sums[i][j]);
    }
    device float *to = parts + ((group.x * 4 + team) * shape.y + group.y) * 1024;
    EACH(i, 3) EACH(j, 4) simdgroup_store(sums[i][j], to + (j * 32 + i) * 8, 32, ulong2(0, 0), true);
    EACH(j, 4) {
        const float square = quad_sum(squares[j]);
        if (lane % 4 == 0)
            to[(j * 8 + lane / 4) * 32 + SHARES] = square;
    }
}

kernel void page_mixer_sum(constant uint2 &shape [[buffer(0)]], device const float *parts [[buffer(1)]], device float *mixes [[buffer(2)]], THREAD)
{
    const uint row = group.x * 8 + team;
    if (row >= shape.x)
        return;
    const uint eight = row / 8 * 8, place = eight + (row - min(eight, shape.x - 8));   /* the last eight rows may overlap those before */
    device const float *from = parts + (place / 32 * 1024 + place % 32 * 32 + lane);
    float sum = 0;
    for (uint part = 0; part < 64 && lane <= SHARES; part++)
        sum += from[part * shape.y * 1024];
    const float scale = 1.0f / sqrt(simd_broadcast(sum, SHARES) / float(STREAMS_WIDTH) + SMALLEST_SQUARE);
    if (lane < SHARES)
        mixes[row * SHARES + lane] = sum * scale;
}

/* ======== ATTENTION ======== */

struct Turning {   /* the first of the rows, and how fast each pair of numbers turns */
    uint is_corrected, position;
    float speeds[32];
};
static float2 angles_of(constant Turning &turning, uint row, uint i)   /* for the four numbers i - 112 of the last sixteen fours */
{
    return float(turning.position + row) * float2(turning.speeds[2 * i - 224], turning.speeds[2 * i - 223]);
}

/* The short query of a row: corrected, normalized, in half precision. */
kernel void finish_short_query(constant uint &is_corrected [[buffer(0)]], device float4 *x [[buffer(1)]], device const float4 *weight [[buffer(2)]],
    device half4 *halves [[buffer(3)]], device const float *amounts [[buffer(4)]], device const float4 *direction [[buffer(5)]],
    threadgroup float *found [[threadgroup(0)]], THREAD)
{
    const uint place = group.x * (SHORT_QUERY_WIDTH / 4) + member;
    float4 value = x[place];
    if (is_corrected)
        value += amounts[group.x * CORRECTIONS_PER_ROW] * direction[member];
    const float scale = 1.0f / sqrt(add_up_teams(dot(value, value), found, team, teams) / SHORT_QUERY_WIDTH + SMALLEST_SQUARE);
    value = (value * scale) * weight[member];
    x[place] = value;
    halves[place] = in_halves(value);
}

/* The queries of the 64 heads: corrected, turned by their position, in half precision. */
kernel void finish_queries(constant Turning &turning [[buffer(0)]], device const float4 *queries [[buffer(1)]], device const float *amounts [[buffer(2)]],
    device const float4 *direction [[buffer(3)]], device half4 *halves [[buffer(4)]], uint2 at [[thread_position_in_grid]])
{
    const uint place = at.y * (HEADS * HEAD_WIDTH / 4) + at.x, i = at.x % 128;
    float4 value = queries[place];
    if (turning.is_corrected)
        value += amounts[at.y * CORRECTIONS_PER_ROW] * direction[at.x];
    if (i >= 112) {
        const float2 angles = angles_of(turning, at.y, i);
        value = turn(value, precise::cos(angles), precise::sin(angles));
    }
    halves[place] = in_halves(value);
}

/* What a row will answer to later ones, key and value in one: corrected, normalized, turned, rounded, and stored in the ring. */
kernel void store_keys_values(constant Turning &turning [[buffer(0)]], device float *x [[buffer(1)]], device const float *weight [[buffer(2)]],
    device float *ring [[buffer(3)]], device const float *amounts [[buffer(4)]], device const float *direction [[buffer(5)]],
    threadgroup float *found [[threadgroup(0)]], THREAD)
{
    const uint row = group.x, position = turning.position + row;
    float value = x[row * KEY_VALUE_WIDTH + member];
    if (turning.is_corrected)
        value += amounts[row * CORRECTIONS_PER_ROW] * direction[member];
    const float scale = 1.0f / sqrt(add_up_teams(value * value, found, team, teams) / KEY_VALUE_WIDTH + SMALLEST_SQUARE);
    value = in_16_bits((value * scale) * weight[member]);
    if (member >= KEY_VALUE_WIDTH - 64) {
        const float other = simd_shuffle(value, ushort(lane ^ 1)), angle = float(position) * turning.speeds[(member - (KEY_VALUE_WIDTH - 64)) / 2];
        const float c = precise::cos(angle), s = precise::sin(angle);
        value = in_16_bits(member % 2 ? other * s + value * c : value * c - other * s);
    }
    const float block_scale = next_power_of_two(max(simd_max(abs(value)), 1.0e-4f) * (1.0f / 448.0f));
    value = in_16_bits(copysign(in_8_bits(abs(value) / block_scale), value) * block_scale);
    x[row * KEY_VALUE_WIDTH + member] = value;
    ring[position % RING_ROWS * KEY_VALUE_WIDTH + member] = value;
}

/* ---- a row sees the recent rows in the ring and the places that were selected from the long memory. They are cut into slices of
   sixteen; a group compares one slice with 32 heads, in two halves of eight teams, and leaves for every head the highest score, the sum
   of the weights and the weighted values. */
struct Sight {
    uint recent, first_recent, selected, slices, position;
};
enum { MOST_SLICES = 40 };
kernel void attend(constant Sight *sights [[buffer(0)]], device const half *queries [[buffer(1)]], device const float4 *ring [[buffer(2)]],
    device const uchar *memories [[buffer(3)]], device const int *selected [[buffer(4)]], device float *partial_heads [[buffer(5)]],
    threadgroup half4 *room [[threadgroup(0)]], THREAD)
{
    const uint slice = group.x, begin = 16 * slice, row = group.y / 2, half_of_group = member / 256, head = group.y % 2 * 32 + half_of_group * 16;
    constant Sight &sight = sights[row];
    if (slice >= sight.slices)
        return;
    const uint count = min(16u, sight.recent + sight.selected - begin);
    for (uint i = member; i < 16 * 128; i += 512) {
        const uint place = begin + min(i / 128, count - 1), four = i % 128;
        room[i] = place < sight.recent ? half4(ring[(sight.first_recent + place) % RING_ROWS * 128 + four])
                                       : recall(memories, uint(selected[row * SELECTED_MEMORIES + place - sight.recent]), four);
    }
    WAIT_FOR_GROUP;
    threadgroup half *values = (threadgroup half *)room;
    threadgroup float *found = (threadgroup float *)(room + 17 * 128) + half_of_group * 768;
    device float *to = partial_heads + ((row * MOST_SLICES + slice) * HEADS + head) * PARTIAL_HEAD;
    queries += (row * HEADS + head) * HEAD_WIDTH;
    const uint eight_heads = team / 2 % 2 * 8, eight_places = team % 2 * 8, half_of_head = team / 4 % 2 * 256;
    simdgroup_float8x8 products = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint i = 0; i < 32; i++) {
        simdgroup_half8x8 a, b;
        simdgroup_load(a, queries + eight_heads * HEAD_WIDTH + half_of_head + 8 * i, HEAD_WIDTH);
        simdgroup_load(b, values + eight_places * HEAD_WIDTH + half_of_head + 8 * i, HEAD_WIDTH, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(products, a, b, products);
    }
    simdgroup_store(products, found + half_of_head + eight_heads * 16 + eight_places, 16);
    WAIT_FOR_GROUP;
    const uint pair = member % 256, one_head = pair / 16, one_place = pair % 16;
    const float score = (found[pair] + found[pair + 256]) * ATTENTION_SCALE;
    float highest = one_place < count ? score : -INFINITY;
    for (ushort i = 1; i < 16; i *= 2)
        highest = max(highest, simd_shuffle_xor(highest, i));
    const float weight = one_place < count ? exp(score - highest) : 0.0f;
    float sum = weight;
    for (ushort i = 1; i < 16; i *= 2)
        sum += simd_shuffle_xor(sum, i);
    found[512 + pair] = weight;
    if (one_place == 0) {
        to[one_head * PARTIAL_HEAD] = highest;
        to[one_head * PARTIAL_HEAD + 1] = sum;
    }
    WAIT_FOR_GROUP;
    simdgroup_float8x8 weights[2];
    simdgroup_load(weights[0], found + 512 + eight_places * 16, 16);
    simdgroup_load(weights[1], found + 520 + eight_places * 16, 16);
    for (uint i = 0; i < 16; i++) {
        const uint column = team / 2 % 4 * 128 + 8 * i;
        simdgroup_half8x8 a, b;
        simdgroup_float8x8 result = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_load(a, values + column, HEAD_WIDTH);
        simdgroup_load(b, values + 8 * HEAD_WIDTH + column, HEAD_WIDTH);
        simdgroup_multiply_accumulate(result, weights[0], a, result);
        simdgroup_multiply_accumulate(result, weights[1], b, result);
        simdgroup_store(result, to + eight_places * PARTIAL_HEAD + 4 + column, PARTIAL_HEAD);
    }
}

/* The slices of a head are weighed against each other and against a constant that takes what is left; then the head is turned back. */
kernel void finish_heads(constant Sight *sights [[buffer(0)]], device const float *partial_heads [[buffer(1)]], device const float *sinks [[buffer(2)]],
    device float4 *heads [[buffer(3)]], device half4 *halves [[buffer(4)]], constant float *speeds [[buffer(5)]], THREAD)
{
    constexpr uint STEP = HEADS * PARTIAL_HEAD;
    constant Sight &sight = sights[group.y];
    const uint slices = sight.slices, head = group.x, place = (group.y * HEADS + head) * 128 + member;
    device const float *from = partial_heads + (group.y * MOST_SLICES * HEADS + head) * PARTIAL_HEAD;
    const float2 first = lane < slices ? *(device const float2 *)(from + lane * STEP) : float2(-INFINITY, 0.0f);
    const float2 second = lane + 32u < slices ? *(device const float2 *)(from + (lane + 32u) * STEP) : float2(-INFINITY, 0.0f);
    const float sink = sinks[head], highest = max(sink, simd_max(max(first.x, second.x)));
    const float2 weights = exp(float2(first.x, second.x) - highest);
    float all = exp(sink - highest);
    float4 value = 0;
    for (ushort i = 0; i < slices; i++) {
        const float weight = i < 32 ? simd_shuffle(weights.x, i) : simd_shuffle(weights.y, ushort(i - 32));
        all += (i < 32 ? simd_shuffle(first.y, i) : simd_shuffle(second.y, ushort(i - 32))) * weight;
        value += weight * ((device const float4 *)(from + i * STEP + 4))[member];
    }
    value /= all;
    if (member >= 112) {
        const float2 angles = float(sight.position) * float2(speeds[2 * member - 224], speeds[2 * member - 223]);
        value = turn(value, precise::cos(angles), -precise::sin(angles));
    }
    heads[place] = value;
    halves[place] = in_halves(value);
}

/* ---- a page: 64 rows look back at a time, 32 heads in a group. No row sees what comes behind it. */
struct PageSight {
    uint oldest, position, reach;   /* the oldest row in the ring that counts; the first of these rows; how far they see */
    uint selected, rows_per_memory, has_list;
};
kernel void page_attend(constant PageSight &sight [[buffer(0)]], device const float4 *queries [[buffer(1)]], device const float4 *ring [[buffer(2)]],
    device const uchar *memories [[buffer(3)]], device const int *lists [[buffer(4)]], device float4 *heads [[buffer(5)]],
    device const float *sinks [[buffer(6)]], threadgroup half4 *room [[threadgroup(0)]], THREAD)
{
    constexpr uint WIDE = HEAD_WIDTH + 8;   /* a little wider than a head, or the threads meet at the same places */
    const uint row = group.y, head = group.x * 32, position = sight.position + row;
    const uint first = max(sight.oldest, position + 1 > sight.reach ? position + 1 - sight.reach : 0u), recent = position - first + 1;
    const uint count = recent + sight.selected, visible = (position + 1) / sight.rows_per_memory, column = team % 4 * 128, eight_heads = team / 4;
    device const int *list = lists + (sight.has_list ? row * SELECTED_MEMORIES : 0);
    threadgroup half *values = (threadgroup half *)room;
    threadgroup float *products = (threadgroup float *)(values + 16 * WIDE), *weights = products + 2048, *decay = weights + 512;
    threadgroup int *places = (threadgroup int *)(decay + 256);
    /* A lane of a square holds two numbers of it: three bits of the lane say the line, the two others the pair in the line. So every
       lane reads its own pairs of the queries and writes its own pairs of the heads, and nobody waits for the group (bit for bit what
       going through the group's memory gave, on eighteen shapes). */
    const uint line = ((lane & 16u) >> 2) | ((lane & 6u) >> 1), pair = ((lane & 8u) >> 1) | ((lane & 1u) << 1);
    device const float2 *query_pairs = (device const float2 *)queries + ((row * HEADS + head + 8 * eight_heads + line) * HEAD_WIDTH + column + pair) / 2;
    simdgroup_half8x8 query[16];
    EACH(k, 16) {
        const half2 two = half2(query_pairs[4 * k]);
        query[k].thread_elements()[0] = two.x;
        query[k].thread_elements()[1] = two.y;
    }
    simdgroup_float8x8 results[16];
    EACH(k, 16)
        results[k] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    if (member < 256)
        decay[member] = 0.0f;
    /* where every place lies: in the ring (-2 and below), in the long memory (0 and above), or behind this row (-1) */
    for (uint i = member; i < count; i += 512) {
        const int memory = i < recent ? 0 : list[i - recent];
        places[i] = i < recent ? -2 - int((first + i) % RING_ROWS) : memory >= 0 && uint(memory) < visible ? memory : -1;
    }
    WAIT_FOR_GROUP;
    const uint one_head = member / 16, one_place = member % 16;
    float highest = -FLT_MAX / 2.0f, all = 0.0f;
    for (uint sixteen = 0; sixteen < count; sixteen += 16) {
        for (uint i = member; i < 16 * 128; i += 512) {
            const uint four = i % 128;
            const int place = sixteen + i / 128 < count ? places[sixteen + i / 128] : -1;
            room[i / 128 * (WIDE / 4) + four] = place >= 0 ? recall(memories, uint(place), four)
                                              : place < -1 ? half4(ring[uint(-2 - place) * 128 + four]) : half4(0.0h);
        }
        WAIT_FOR_GROUP;
        simdgroup_float8x8 squares[2];
        EACH(j, 2) squares[j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        EACH(k, 16)
            EACH(j, 2) {
                simdgroup_half8x8 b;
                simdgroup_load(b, values + 8 * j * WIDE + column + k * 8, WIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(squares[j], query[k], b, squares[j]);
            }
        EACH(j, 2) simdgroup_store(squares[j], products + team * 128 + 8 * j, 16);
        WAIT_FOR_GROUP;
        float score = 0.0f;
        for (uint i = 0; i < 4; i++)
            score += products[(one_head / 8 * 4 + i) * 128 + one_head % 8 * 16 + one_place];
        score *= ATTENTION_SCALE;
        const bool is_there = sixteen + one_place < count && places[sixteen + one_place] != -1;
        float here = is_there ? score : -INFINITY;
        for (ushort i = 1; i < 16; i *= 2)
            here = max(here, simd_shuffle_xor(here, i));
        const float new_highest = max(highest, here), old_part = exp(highest - new_highest), weight = is_there ? exp(score - new_highest) : 0.0f;
        float sum = weight;
        for (ushort i = 1; i < 16; i *= 2)
            sum += simd_shuffle_xor(sum, i);
        all = all * old_part + sum;
        highest = new_highest;
        weights[member] = weight;
        if (one_place == 0)
            decay[one_head] = old_part;
        WAIT_FOR_GROUP;
        const uint sixteen_heads = team / 8, half_column = team % 8 * 64;
        simdgroup_float8x8 old_parts[2], left[2], right[2];
        EACH(i, 2) {
            simdgroup_load(old_parts[i], decay + (2 * sixteen_heads + i) * 8, 0, ulong2(0, 0), true);
            simdgroup_load(left[i], weights + (2 * sixteen_heads + i) * 128, 16);
            simdgroup_load(right[i], weights + (2 * sixteen_heads + i) * 128 + 8, 16);
        }
        EACH(k, 8) {
            simdgroup_float8x8 result[2];
            simdgroup_half8x8 a, b;
            EACH(i, 2) {
                result[i] = results[8 * i + k];
                result[i].thread_elements() *= old_parts[i].thread_elements();
            }
            simdgroup_load(a, values + half_column + k * 8, WIDE);
            EACH(i, 2) simdgroup_multiply_accumulate(result[i], left[i], a, result[i]);
            simdgroup_load(b, values + 8 * WIDE + half_column + k * 8, WIDE);
            EACH(i, 2) simdgroup_multiply_accumulate(results[8 * i + k], right[i], b, result[i]);
        }
        WAIT_FOR_GROUP;
    }
    if (one_place == 0) {
        const float sink = sinks[head + one_head], top = max(sink, highest), part = all > 0.0f ? exp(highest - top) : 0.0f;
        const float whole = exp(sink - top) + all * part;
        decay[one_head] = whole > 0.0f ? part / whole : 0.0f;
    }
    WAIT_FOR_GROUP;
    EACH(i, 2) {
        const uint one = team / 8 * 16 + i * 8 + line;
        const float kept = decay[one];
        device float2 *answer = (device float2 *)heads + ((row * HEADS + head + one) * HEAD_WIDTH + team % 8 * 64 + pair) / 2;
        EACH(k, 8)
            answer[4 * k] = float2(results[i * 8 + k].thread_elements()[0], results[i * 8 + k].thread_elements()[1]) * kept;
    }
}

/* ======== THE SEARCH IN THE LONG MEMORY ======== 32 heads compare their query with the key of every place, and their results are added
   with weights of their own. The 512 best places are what a row looks at. */

struct Search {   /* for one row: so many places are there for it */
    uint places;
};
static float add_heads(threadgroup const float *products, device const float *radii)
{
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    float score = 0.0f;
    for (uint head = 0; head < SEARCH_HEADS; head++)
        score = score + max(products[head] * (1.0f / 64.0f), 0.0f) * radii[head];
    return score;
}

/* The products of 32 places, eight and eight of them behind each other, with all heads. Every lane unpacks the two numbers of a key that it holds of an
   8 x 8 matrix: this line of it, and this pair of columns. */
static void compare_places(device const half *queries, device const uchar *keys, const thread uint (&eights)[4], threadgroup float *products, uint lane)
{
    const uint line = ((lane & 16) >> 2) | ((lane & 6) >> 1);
    const uint pair = ((lane & 8) >> 1) | ((lane & 1) << 1);
    device const uchar *keys_here[4];
    EACH(i, 4) keys_here[i] = keys + ulong(eights[i]+line)*KEY_BYTES;
    simdgroup_float8x8 squares[4][4];
    EACH(i, 4) EACH(j, 4) squares[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (short k = 0; k < SEARCH_WIDTH; k += 8) {
        simdgroup_half8x8 b[4];
        EACH(j, 4) simdgroup_load(b[j], queries + j * 8 * SEARCH_WIDTH + k, SEARCH_WIDTH, ulong2(0, 0), true);
        EACH(i, 4) {
            simdgroup_half8x8 a;
            const uint byte = keys_here[i][KEY_SCALES + (uint(k) + pair) / 2];
            const float scale = as_type<float>(uint(keys_here[i][uint(k) / 32]) << 23);
            const half4 codes = four_numbers(ushort(byte));
            a.thread_elements()[0] = in_halves(float(codes.x) * scale);
            a.thread_elements()[1] = in_halves(float(codes.y) * scale);
            EACH(j, 4) simdgroup_multiply_accumulate(squares[i][j], a, b[j], squares[i][j]);
        }
    }
    EACH(i, 4) EACH(j, 4) simdgroup_store(squares[i][j], products + i * 256 + j * 8, 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

/* All places. The last group begins 32 places before the end, and writes only what the others have not. */
kernel void score_memories(constant Search *searches [[buffer(0)]], device const half *queries [[buffer(1)]], device const float *radii [[buffer(2)]],
    device const uchar *keys [[buffer(3)]], device float *scores [[buffer(4)]], constant uint &score_stride [[buffer(5)]],
    threadgroup float *products [[threadgroup(0)]], THREAD)
{
    const uint row = group.y, places = searches[row].places, first = group.x * 32, begin = places < 32 ? 0 : min(first, places - 32);
    const uint eights[4] = {begin, begin + 8, begin + 16, begin + 24};
    if (first >= places)
        return;
    compare_places(queries + row * SEARCH_HEADS * SEARCH_WIDTH, keys, eights, products, lane);
    if (begin + lane >= first && begin + lane < places)
        scores[row * score_stride + begin + lane] = add_heads(products + lane * 32, radii + row * SEARCH_HEADS);
}

/* No row sees what comes behind it, and nobody sees places for which a later copy speaks. */
kernel void hide_later_places(constant uint2 &from [[buffer(0)]], device float *scores [[buffer(1)]], constant Search *searches [[buffer(2)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint stride = from.x, place = from.y + at.x;
    if (place >= searches[at.y].places && place < stride)
        scores[at.y * stride + place] = -INFINITY;
}

kernel void hide_memories(constant uint &places [[buffer(0)]], device float *scores [[buffer(1)]], device const uint *hidden [[buffer(2)]],
    uint2 at [[thread_position_in_grid]])   /* for one row, or for the rows of a long quotation */
{
    if (hidden[at.x] < places)
        scores[at.y * places + hidden[at.x]] = -INFINITY;
}

/* ---- in a long conversation layer 20 keeps its 2,048 best blocks of eight places, and the layers above it search only in these. The
   numbers of the blocks stand behind the 16,384 scores of a row. */
enum { PLACES_IN_BLOCKS = 8 * BEST_BLOCKS, BLOCK_SCORES = PLACES_IN_BLOCKS + BEST_BLOCKS };
constant uint NEVER = 0xFF800000u;   /* the bits of the lowest score there is: quick arithmetic is not exact about infinities */

/* Floats as whole numbers in the same order, and back. */
static uint as_ordered(uint bits) { return bits >> 31 ? ~bits : bits | 0x80000000u; }
static uint from_ordered(uint order) { return order >> 31 ? order ^ 0x80000000u : ~order; }

/* A block is worth as much as its best place, and the newest block always stays. */
kernel void find_peaks_of_blocks(constant uint &stride [[buffer(0)]], constant Search *searches [[buffer(1)]], device const uint *scores [[buffer(2)]],
    device uint *peaks [[buffer(3)]], uint2 at [[thread_position_in_grid]])
{
    const uint places = searches[at.y].places, first = at.x * 8;
    uint best = 0;
    for (uint i = first; i < min(places, first + 8); i++)
        best = max(best, as_ordered(scores[at.y * stride + i]));
    if (at.x == (places - 1) / 8)
        best = 0xFF800000u;
    peaks[at.y * ((stride + 7) / 8) + at.x] = from_ordered(best);
}

kernel void gather_block_scores(constant uint &stride [[buffer(0)]], device const uint *scores [[buffer(1)]], device const uint *blocks [[buffer(2)]],
    device uint *gathered [[buffer(3)]], uint2 at [[thread_position_in_grid]])
{
    const uint block = blocks[at.y * BEST_BLOCKS + at.x / 8], place = block * 8 + at.x % 8;
    device uint *to = gathered + at.y * BLOCK_SCORES;
    to[at.x] = place < stride ? scores[at.y * stride + place] : ~0u;
    if (at.x % 8 == 0)
        to[PLACES_IN_BLOCKS + at.x / 8] = block;
}

kernel void score_inside_blocks(constant Search *searches [[buffer(0)]], device const half *queries [[buffer(1)]], device const float *radii [[buffer(2)]],
    device const uchar *keys [[buffer(3)]], device uint *scores [[buffer(4)]], device const uint *blocks [[buffer(5)]],
    constant uint &kept [[buffer(6)]], threadgroup float *products [[threadgroup(0)]], THREAD)
{
    const uint row = group.y;
    device const uint *four = blocks + row * kept + group.x * 4;
    device uint *to = scores + row * 9 * kept;
    const uint eights[4] = {four[0] * 8, four[1] * 8, four[2] * 8, four[3] * 8};
    compare_places(queries + row * SEARCH_HEADS * SEARCH_WIDTH, keys, eights, products, lane);
    if (lane < 4)
        to[8 * kept + group.x * 4 + lane] = four[lane];
    const float score = add_heads(products + lane * 32, radii + row * SEARCH_HEADS);
    to[group.x * 32 + lane] = four[lane / 8] * 8 + lane % 8 < searches[row].places ? as_type<uint>(score) : NEVER;
}

kernel void hide_inside_blocks(device uint *scores [[buffer(0)]], device const uint *blocks [[buffer(1)]], device const uint *hidden [[buffer(2)]],
    constant uint &kept [[buffer(3)]], uint2 at [[thread_position_in_grid]])
{
    const uint i = at.x, block = hidden[i] / 8;
    blocks += at.y * kept;
    scores += at.y * 9 * kept;
    uint low = 0, high = kept;
    while (low < high) {
        const uint middle = (low + high) / 2;
        if (blocks[middle] < block)
            low = middle + 1;
        else
            high = middle;
    }
    if (low < kept && blocks[low] == block)
        scores[low * 8 + hidden[i] % 8] = NEVER;
}

/* ---- what is read into a long conversation searches it in two steps. The score of a place is the sum over the heads of weight x max(product, 0), which is
   half of a straight line and half of the products' sizes. The line of all heads together is one question; it names the groups of eight places that are worth
   the exact score. */
kernel void draw_search_lines(device const half4 *queries [[buffer(0)]], device const float *radii [[buffer(1)]], device half4 *lines [[buffer(2)]], THREAD)
{
    const uint row = group.x;
    float4 line = 0.0f;
    for (uint head = 0; head < SEARCH_HEADS; head++)
        line += float4(queries[(row * SEARCH_HEADS + head) * (SEARCH_WIDTH / 4) + lane]) * radii[row * SEARCH_HEADS + head];
    const float4 size = abs(line);
    const float highest = simd_max(max(max(size.x, size.y), max(size.z, size.w)));
    lines[row * (SEARCH_WIDTH / 4) + lane] = half4(line / max(highest, 1.0e-30f));
}

/* The best place on the line of every eight, for 32 rows at once: they stand where else the heads of one row stand. The group of the newest place always stays. */
kernel void find_peaks_on_lines(constant Search *searches [[buffer(0)]], constant uint2 &shape [[buffer(1)]], device const half *lines [[buffer(2)]],
    device const uchar *keys [[buffer(3)]], device uint *peaks [[buffer(4)]], threadgroup float *products [[threadgroup(0)]], THREAD)
{
    const uint rows = shape.x, groups = shape.y, row = group.y * 32 + lane, begin = min(group.x * 32, groups * 8 - 32);
    const uint eights[4] = {begin, begin + 8, begin + 16, begin + 24};
    compare_places(lines + group.y * 32 * SEARCH_WIDTH, keys, eights, products, lane);
    if (row >= rows)
        return;
    const uint places = searches[row].places;
    for (uint i = group.x * 4 - begin / 8; i < 4; i++) {   /* the last team looks at the last 32 places, and some of them are its neighbour's */
        float best = -MAXFLOAT;
        for (uint j = 0; j < 8; j++)
            if (eights[i] + j < places)
                best = max(best, products[(i * 8 + j) * 32 + lane]);
        peaks[row * groups + begin / 8 + i] = begin / 8 + i == (places - 1) / 8 ? 0x7F800000u : as_type<uint>(best);
    }
}

/* The peaks of groups whose exact scores lie one behind the other, their numbers behind them; the numbers stand behind the peaks once more. */
kernel void find_peaks_of_chosen(constant Search *searches [[buffer(0)]], constant uint &kept [[buffer(1)]], device const uint *scores [[buffer(2)]],
    device uint *peaks [[buffer(3)]], uint2 at [[thread_position_in_grid]])
{
    scores += at.y * 9 * kept;
    peaks += at.y * 2 * kept;
    const uint block = scores[8 * kept + at.x];
    uint best = 0;
    for (uint i = 0; i < 8; i++)
        best = max(best, as_ordered(scores[8 * at.x + i]));
    peaks[at.x] = block == (searches[at.y].places - 1) / 8 ? 0x7F800000u : from_ordered(best);
    peaks[kept + at.x] = block;
}

/* Among many places first the best of every eight are compared (step 0), then all places of the best 512 groups (step 2). */
kernel void find_peaks_of_eight(constant uint2 &shape [[buffer(0)]], device const uint *scores [[buffer(1)]], device uint *room [[buffer(2)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint places = shape.x, groups = (places + 7) / 8;
    room += at.y * (groups + SELECTED_MEMORIES);
    scores += at.y * places;
    if (shape.y) {
        const uint place = room[groups + at.x / 8] * 8 + at.x % 8;
        room[at.x] = place < places ? scores[place] : ~0u;
        return;
    }
    uint best = 0;
    for (uint i = 8 * at.x; i < min(places, 8 * at.x + 8); i++)
        best = max(best, as_ordered(scores[i]));
    room[at.x] = from_ordered(best);
}

/* ---- the best of a list, in the order in which they stand there. The lowest score that still belongs to them is found digit by digit:
   eleven bits, eleven, ten. Then every team marks what is higher, and what is equal as long as there is room, and the marks before it say
   where it writes. naming 1: the places of the list itself; 2, 3: the list holds groups or blocks of eight, whose numbers stand behind it;
   4: its entries are blocks themselves, and their numbers stand behind them. */
struct Selection {
    uint count, wanted, stride, wanted_stride, naming;
};
enum { DIGITS = 2048, SECOND_COUNT = DIGITS + 16 };   /* two teams side by side count apart, so that they do not wait for each other */

kernel void select_best(constant Selection &selection [[buffer(0)]], device const uint *scores [[buffer(1)]], device int *best [[buffer(2)]],
    threadgroup uint *room [[threadgroup(0)]], THREAD)
{
    const uint count = selection.count, wanted = selection.wanted;
    scores += group.x * selection.stride;
    best += group.x * selection.wanted_stride;
    if (wanted >= count) {
        for (uint i = member; i < wanted; i += 1024)
            best[i] = i < count ? int(i) : -1;
        return;
    }
    uint limit = 0, known_bits = 0, needed = wanted;   /* the digits of the lowest score so far; so many of those that begin with them belong */
    for (uint digit = 0; digit < 3; digit++) {
        const uint shift = digit == 0 ? 21 : digit == 1 ? 10 : 0, values = digit == 2 ? 1024 : 2048, per_member = values / 1024;
        threadgroup atomic_uint *counts = (threadgroup atomic_uint *)(room + team % 2 * SECOND_COUNT);
        for (uint i = member; i < values; i += 1024)
            room[i] = room[SECOND_COUNT + i] = 0;
        WAIT_FOR_GROUP;
        for (uint i = member; i < count; i += 1024) {
            const uint score = as_ordered(scores[i]);
            if ((score & known_bits) == limit)
                atomic_fetch_add_explicit(&counts[score >> shift & (values - 1)], 1u, memory_order_relaxed);
        }
        WAIT_FOR_GROUP;
        /* from the highest value down: so many scores lie above the one or two values of this thread */
        const uint high = values - 1 - member * per_member, low = high - (per_member - 1);
        const uint in_high = room[high] + room[SECOND_COUNT + high], in_low = per_member == 2 ? room[low] + room[SECOND_COUNT + low] : 0;
        const uint up_to_here = simd_prefix_inclusive_sum(in_high + in_low);
        WAIT_FOR_GROUP;
        threadgroup uint *in_teams = room, *before_teams = room + 32, *all = room + 64, *found = room + 96;
        if (lane == 31)
            in_teams[team] = up_to_here;
        WAIT_FOR_GROUP;
        if (team == 0) {
            const uint sum = simd_prefix_inclusive_sum(in_teams[lane]);
            before_teams[lane] = sum - in_teams[lane];
            if (lane == 31)
                *all = sum;
        }
        WAIT_FOR_GROUP;
        const uint above = before_teams[team] + up_to_here - (in_high + in_low);
        if (above < needed && above + in_high >= needed) {
            found[0] = high;
            found[1] = needed - above;
            found[2] = in_high;
        } else if (per_member == 2 && above + in_high < needed && above + in_high + in_low >= needed) {
            found[0] = low;
            found[1] = needed - (above + in_high);
            found[2] = in_low;
        }
        if (member == 0 && *all < needed) {
            found[0] = 0;
            found[1] = needed - *all;
            found[2] = 0;
        }
        WAIT_FOR_GROUP;
        limit |= found[0] << shift;
        known_bits |= (values - 1) << shift;
        needed = found[1];
        const bool is_complete = found[2] == needed && limit > 0;   /* all of them belong */
        WAIT_FOR_GROUP;
        if (digit < 2 && is_complete) {
            limit -= 1;
            needed = 0;
            break;
        }
    }
    threadgroup uint *higher_in_team = room + 32, *equal_in_team = room, *equal_before = room + 64, *first_place = room + 96, *in_team = room + 128;
    threadgroup uint *is_enough = room + 160;
    for (uint attempt = 0; attempt < 2; attempt++) {   /* often the first 1,024 hold all of them */
        const uint extent = attempt == 0 ? min(count, 1024u) : count, span = (extent + 1023) / 1024 * 32, begin = team * span, end = min(begin + span, extent);
        uint equal_count = 0, higher_count = 0;
        for (uint i = begin + lane; i < end; i += 32) {
            const uint score = as_ordered(scores[i]);
            equal_count += score == limit;
            higher_count += score > limit;
        }
        equal_count = simd_sum(equal_count);
        higher_count = simd_sum(higher_count);
        if (lane == 0) {
            equal_in_team[team] = equal_count;
            higher_in_team[team] = higher_count;
        }
        WAIT_FOR_GROUP;
        if (team == 0) {
            const uint equal = equal_in_team[lane], higher = higher_in_team[lane];
            const uint equal_sum = simd_prefix_inclusive_sum(equal), higher_sum = simd_prefix_inclusive_sum(higher), before = equal_sum - equal;
            const uint chosen = higher + min(equal, needed > before ? needed - before : 0);
            equal_before[lane] = before;
            first_place[lane] = simd_prefix_exclusive_sum(chosen);
            in_team[lane] = chosen;
            if (lane == 31)
                *is_enough = higher_sum == wanted - needed && equal_sum >= needed;
        }
        WAIT_FOR_GROUP;
        if (attempt == 0 && !*is_enough)
            continue;
        uint place = first_place[team], equal_so_far = equal_before[team];
        const uint last = place + in_team[team], before_lane = (1u << lane) - 1;
        for (uint i = begin; i < end && place < last; i += 32) {
            const uint score = i + lane < end ? as_ordered(scores[i + lane]) : 0, still_needed = needed > equal_so_far ? needed - equal_so_far : 0;
            const bool is_equal = i + lane < end && score == limit, is_higher = i + lane < end && score > limit;
            const uint equal_marks = uint(ulong(simd_ballot(is_equal))), higher_marks = uint(ulong(simd_ballot(is_higher)));
            const uint equal_here = popcount(equal_marks & before_lane);
            if (is_higher || (is_equal && equal_here < still_needed)) {
                uint name = i + lane;
                if (selection.naming == 4)
                    name = scores[selection.stride - count + name];
                else if (selection.naming > 1)
                    name = scores[selection.stride - count / 8 + name / 8] * 8 + name % 8;
                best[place + popcount(higher_marks & before_lane) + min(equal_here, still_needed)] = int(name);
            }
            equal_so_far += popcount(equal_marks);
            place += popcount(higher_marks) + min(popcount(equal_marks), still_needed);
        }
        return;
    }
}

/* ---- two rows become one place of the long memory: every number is weighed by gates of its own. 'is_split': the first row belongs to the
   page before. */
struct Pairs {
    uint is_split;
};
kernel void merge_pairs(constant Pairs &pairs [[buffer(0)]], device float *y [[buffer(1)]], device const float *rows [[buffer(2)]],
    device const float *gates [[buffer(3)]], device const float *row_before [[buffer(4)]], device const float *gate_before [[buffer(5)]],
    uint2 at [[thread_position_in_grid]])
{
    const int first = int(at.y) * 2 - int(pairs.is_split);
    const uint second = uint(first + 1) * KEY_VALUE_WIDTH + at.x;
    const float a = first < 0 ? row_before[at.x] : rows[uint(first) * KEY_VALUE_WIDTH + at.x];
    const float gate_a = first < 0 ? gate_before[at.x] : gates[uint(first) * KEY_VALUE_WIDTH + at.x], gate_b = gates[second];
    const float highest = max(gate_a, gate_b), weight_a = exp(gate_a - highest), weight_b = exp(gate_b - highest);
    y[at.y * KEY_VALUE_WIDTH + at.x] = in_16_bits((a * weight_a + rows[second] * weight_b) / (weight_a + weight_b));
}

/* ======== THE EXPERTS ======== */

/* Noise in the bits of a number and of its place: the processor recognizes by the sum that everything has arrived. */
static uint scramble(uint bits, uint place)
{
    bits ^= place * 0x9E3779B9u;
    bits *= 0x85EBCA6Bu;
    bits ^= bits >> 13;
    bits *= 0xC2B2AE35u;
    return bits ^ bits >> 16;
}

static float4 soften(float4 x)   /* log(1 + exp(x)), also where exp(x) is small */
{
    const float4 power = exp(x), small = min(power, 0.03125f);
    const float4 series = small * (1.0f - small * (0.5f - small * (1.0f / 3.0f - 0.25f * small)));
    return select(select(log(1.0f + power), series, power < 0.03125f), x, x > 20.0f);
}

/* A row names the experts whose weight and bias are highest: six of 384, or three of 128 in the small model. The answer goes into a mailbox
   that the processor watches. */
struct Choice {
    uint forbidden, ticket, rows;   /* three names of nine bits + 1: experts of the first token; 0: nobody waits */
};
template <uint ALL, uint WANTED>
kernel void choose_best_experts(constant Choice &choice [[buffer(0)]], device const float *scores [[buffer(1)]], device const float *bias [[buffer(2)]],
    device float *probabilities [[buffer(3)]], device int *names [[buffer(4)]], device float *weights [[buffer(5)]],
    device const uint *is_later_token [[buffer(6)]], device atomic_uint *mailbox [[buffer(7)]], THREAD)
{
    const uint row = group.x;
    threadgroup float weight_of[ALL], rank_of[ALL], highest_in_team[12], best_weights[WANTED], sum_of_best[1];
    threadgroup uint name_in_team[12], best[WANTED], noise_in_team[12];
    scores += row * ALL;
    probabilities += row * ALL;
    names += row * WANTED;
    weights += row * WANTED;
    if (member < ALL / 4) {
        float4 four = sqrt(soften(((device const float4 *)scores)[member]));
        if (choice.forbidden && is_later_token[row]) {
            const uint4 name = member * 4 + uint4(1, 2, 3, 4);
            four = select(four, float4(-0x1p60f),
                name == (choice.forbidden & 511) || name == (choice.forbidden >> 9 & 511) || name == choice.forbidden >> 18);
        }
        ((device float4 *)probabilities)[member] = four;
        for (uint i = 0; i < 4; i++) {
            weight_of[4 * member + i] = four[i];
            rank_of[4 * member + i] = four[i] + bias[4 * member + i];
        }
    }
    WAIT_FOR_GROUP;
    float rank = rank_of[member];
    for (uint k = 0; k < WANTED; k++) {
        const float highest = simd_max(rank);
        const uint name = simd_min(rank == highest ? uint(member) : ~0u);
        if (lane == 0) {
            highest_in_team[team] = highest;
            name_in_team[team] = name;
        }
        WAIT_FOR_GROUP;
        if (team == 0) {
            const float here = lane < teams ? highest_in_team[lane] : -INFINITY, all = simd_max(here);
            const uint winner = simd_min(lane < teams && here == all ? name_in_team[lane] : ~0u);
            if (lane == 0)
                best[k] = winner;
        }
        WAIT_FOR_GROUP;
        if (member == best[k])
            rank = -INFINITY;
    }
    if (team == 0 && lane < WANTED) {
        const float weight = weight_of[best[lane]], sum = simd_sum(weight);
        best_weights[lane] = weight;
        if (lane == 0)
            sum_of_best[0] = clamp(sum, 6.103515625e-5f, INFINITY);
    }
    WAIT_FOR_GROUP;
    if (member < WANTED) {
        names[member] = int(best[member]);
        weights[member] = best_weights[member] / sum_of_best[0] * 1.5f;
    }
    if (!choice.ticket)
        return;
    uint noise = scramble(as_type<uint>(weight_of[member]), ALL * row + member);
    if (member < WANTED) {
        const uint place = ALL * choice.rows + WANTED * row + member;
        noise += scramble(best[member], place) + scramble(as_type<uint>(weights[member]), place + WANTED * choice.rows);
    }
    noise = simd_sum(noise);
    if (lane == 0)
        noise_in_team[team] = noise;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (member)
        return;
    device atomic_uint *letter = mailbox + 32 + 16 * (choice.ticket & 31) + 2 * row;
    uint all = 0;
    for (uint i = 0; i < teams; i++)
        all += noise_in_team[i];
    atomic_store_explicit(letter + 1, all, memory_order_relaxed);
    atomic_store_explicit(letter, choice.ticket, memory_order_relaxed);
}
KERNEL(choose_experts, choose_best_experts<EXPERTS, EXPERTS_PER_ROW>)
KERNEL(small_choose_experts, choose_best_experts<SMALL_EXPERTS, SMALL_EXPERTS_PER_ROW>)

/* The GPU waits until the processor has raised the flag to a number, and gives up behind so many looks. */
struct Wait {
    uint number, most_looks;
};
kernel void wait_for_flag(constant Wait &wait [[buffer(0)]], device atomic_uint *flag [[buffer(1)]], device uint *looks_taken [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    uint looks = 0;
    if (i)
        return;
    while (looks < wait.most_looks && int(atomic_load_explicit(flag, memory_order_acquire, mem_flags::mem_device) - wait.number) < 0)
        looks++;
    *looks_taken = looks;   /* without this the compiler would see no reason to look at all */
}

/* ---- the inputs of an expert. Its matrices have two bits for a pair of inputs, made of six neighbours by two filters. So the inputs go
   through the same filters, and then every number is cut into bits: the first bits of 32 numbers make one word, their second bits the next,
   and a product becomes counting. */
constant float FILTER_A[6] = {-0.42231510f, 0.21983117f, -0.13412148f, -0.00954437f, 0.22861125f, 0.44736665f};
constant float FILTER_B[6] = {-0.41326538f, -0.19771314f, -0.20949275f, 0.07955629f, 0.25004588f, -0.42453081f};
static float2 pass_filters(device const float *x, uint at, uint width)
{
    float2 sum = 0;
    EACH(i, 6) sum += float2(FILTER_A[i], FILTER_B[i]) * (at + i < width ? x[at + i] : 0.0f);
    return sum;
}
static uint marks_of(bool mark) { return uint(ulong(simd_ballot(mark))); }

/* A rounded block is scaled so that it is as large along the block as the block itself: rounding adds noise, and at equal length the answer
   would be too small for it, by half a percent for each matrix at four planes. */
static float scale_of_rounded(float power, float common) { return common > 0.0f ? power / common : 0.0f; }

/* As whole numbers with a sign, for the older experts of the small model. A negative scale says that the inputs were filtered. */
static void cut_with_sign(float2 x, uint planes, device uint *words, device float2 *scale, ushort lane)
{
    const float highest = float((1u << (planes - 1)) - 1);
    const float peak = simd_max(max(max(x.x, x.y) / highest, -min(x.x, x.y) / (highest + 1.0f))), step = peak > 0.0f ? peak : 1.0f;
    const int a = int(rint(x.x / step)), b = int(rint(x.y / step));
    const int sum = simd_sum(a + b);
    const float size = scale_of_rounded(simd_sum(dot(x, x)), simd_sum(dot(x, float2(a, b))));
    for (uint bit = 0; bit < 8; bit++) {
        const uint first = bit < planes ? marks_of(uint(a) >> bit & 1) : 0, second = bit < planes ? marks_of(uint(b) >> bit & 1) : 0;
        if (lane == 0) {
            words[bit] = first;
            words[8 + bit] = second;
        }
    }
    if (lane == 0)
        *scale = float2(-size, size * float(sum));
}

/* As odd numbers: their sum with the signs of the matrix needs no correction. The second word says where the two differ. */
static void cut_into_odd_numbers(float2 x, uint planes, uint second_words, device uint *words, device float2 *scale, ushort lane)
{
    const float2 both = float2(x.x + x.y, x.x - x.y);
    const float peak = simd_max(max(abs(both.x), abs(both.y))), highest = float((1u << planes) - 1), step = (peak > 0.0f ? peak : 1.0f) / highest;
    const float2 odd = clamp(2.0f * floor(both * (.5f / step)) + 1.0f, -highest, highest);
    const float power = simd_sum(dot(both, both)), size = scale_of_rounded(power, simd_sum(dot(both, odd)));
    const uint2 codes = uint2((odd + highest) * .5f);
    const float size_of_four = planes == 6 ? scale_of_rounded(power, simd_sum(dot(both, 8.0f * float2(codes >> 2) - 60.0f))) : 0.0f;   /* its upper four planes alone */
    for (uint bit = 0; bit < planes; bit++) {
        const uint first = marks_of(codes.x & 1u << bit), second = marks_of(codes.y & 1u << bit);
        if (lane == 0) {
            words[bit] = first;
            words[second_words + bit] = first ^ second;
        }
    }
    if (lane == 0)
        *scale = float2(-size, -size_of_four);
}

struct Planes {
    uint rows, width, planes, is_odd;
};
kernel void cut_into_bit_planes(constant Planes &shape [[buffer(0)]], device const float *x [[buffer(1)]], device uint *words [[buffer(2)]],
    device float2 *scales [[buffer(3)]], uint i [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint block = i / 32, row = i / shape.width, words_per_block = shape.planes == 4 && shape.is_odd ? 8 : 16;
    const float2 pair = pass_filters(x + row * shape.width, i % shape.width, shape.width);
    if (shape.is_odd)
        cut_into_odd_numbers(pair, shape.planes, words_per_block / 2, words + block * words_per_block, scales + block, lane);
    else
        cut_with_sign(pair, shape.planes, words + block * words_per_block, scales + block, lane);
}

/* ---- gate and up, the first two matrices of an expert. Every output has 160 pairs of words, one for each block of 32 inputs, and four
   scales, one for forty blocks. For up to four rows that ask the same expert the matrices are read once. A group computes 32 outputs. */
enum { GATE_ROW = 1288, BLOCKS = ROW_WIDTH / 32, EXPERT_TEAMS = 5, LIST_HEAD = 16, LIST_ENTRY = 10 };
/* An entry of the processor's list: the expert, how many rows ask it, up to four uses, and which of these weigh so much that they get six
   planes instead of four. A use is a row and one of its six experts. */
enum { ENTRY_EXPERT, ENTRY_COUNT, ENTRY_USES, ENTRY_HEAVY = 6 };

struct ExpertInputs {
    device const ulong *gates, *ups;       /* where the matrices of an expert lie, 0: nowhere */
    device const int *names;               /* the expert of every use */
    device const float *weights;
    device const uint *words;              /* the inputs, cut into bits */
    device const float2 *scales;
};

/* The lanes of a team add up in pairs. Two results become one a lane: each half of the lanes goes on with one of them. */
static float fold(float own, float other, bool is_upper, ushort distance)
{
    return (is_upper ? other : own) + simd_shuffle_xor(is_upper ? own : other, distance);
}

template <short ROWS, short PLANES, bool MIXED, bool LISTED>
static void compute_expert_middle(ExpertInputs in, const thread uint (&uses)[ROWS], uint count, uint heavy, device float *y, threadgroup float *found,
    uint first_group, ushort member, ushort team, ushort lane)
{
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    constexpr int RESULTS = 2 * ROWS, OUTPUTS = 32, SKIPPED = LISTED && PLANES == 4 ? 2 : 0, SECOND = LISTED ? 8 : 4;   /* words */
    constexpr int ALL = 16 * ((1 << PLANES) - 1);
    const int name = in.names[uses[0]];
    if (name < 0 || name >= EXPERTS || !in.gates[name] || !in.ups[name])
        return;
    const uint order = MIXED ? 0 : lane * ROWS >> 4 & (ROWS - 1);   /* which row comes first differs by lane, so that the sums need no exchange */
    uint first[ROWS][PLANES], second[ROWS][PLANES];
    float scales[ROWS];
    bool is_light[ROWS];
    EACH(i, ROWS) {
        const uint k = i ^ order, block = uses[k] / EXPERTS_PER_ROW * BLOCKS + member;
        device const uint *words = in.words + block * 2 * SECOND + SKIPPED;
        is_light[i] = MIXED && !(heavy >> (k < count ? k : 0) & 1);
        EACH(plane, PLANES) {
            first[i][plane] = words[plane];
            second[i][plane] = words[SECOND + plane];
        }
        scales[i] = -(SKIPPED || is_light[i] ? in.scales[block].y : in.scales[block].x) * float(1 << SKIPPED);
    }
    device const uchar *gate = (device const uchar *)in.gates[name] + first_group * OUTPUTS * GATE_ROW;
    device const uchar *up = (device const uchar *)in.ups[name] + first_group * OUTPUTS * GATE_ROW;
    for (int output = 0; output < OUTPUTS; output++) {
        const uint word = output * (GATE_ROW / 8) + member, half_word = output * (GATE_ROW / 2) + ROW_WIDTH / 8 + member / 40;
        const uint2 gate_words = ((device const uint2 *)gate)[word], up_words = ((device const uint2 *)up)[word];
        const float gate_scale = ((device const half *)gate)[half_word], up_scale = ((device const half *)up)[half_word];
        const uint gate_differs = gate_words.x ^ gate_words.y, up_differs = up_words.x ^ up_words.y;
        float sums[RESULTS];
        EACH(i, ROWS) {
            int in_gate = 0, in_up = 0;
            if (MIXED && is_light[i])
                in_gate = in_up = 48;
            EACH(plane, PLANES)
                if (!MIXED || plane > 1 || !is_light[i]) {
                    in_gate += int(popcount(first[i][plane] ^ gate_words.x ^ (gate_differs & second[i][plane]))) << plane;
                    in_up += int(popcount(first[i][plane] ^ up_words.x ^ (up_differs & second[i][plane]))) << plane;
                }
            sums[i] = gate_scale * (float(ALL - in_gate) * scales[i]);
            sums[ROWS + i] = up_scale * (float(ALL - in_up) * scales[i]);
        }
        EACH(i, ROWS) sums[i] = fold(sums[i], sums[i + ROWS], lane & 16, 16);
        if constexpr (ROWS == 4)
            EACH(i, 2) sums[i] = fold(sums[i], sums[i + 2], MIXED && (lane & 8), 8);
        if constexpr (ROWS > 1)
            sums[0] = fold(sums[0], sums[1], MIXED && (lane & 16 / ROWS), 16 / ROWS);
        for (ushort distance = 8 / ROWS; distance > 0; distance /= 2)
            sums[0] += simd_shuffle_xor(sums[0], distance);
        constexpr int LANES_PER_RESULT = 32 / RESULTS;
        if (lane % LANES_PER_RESULT == 0)
            found[(lane / LANES_PER_RESULT * EXPERT_TEAMS + team) * OUTPUTS + output] = sums[0];
    }
    WAIT_FOR_GROUP;
    if (team >= count)
        return;
    float gate_sum = 0, up_sum = 0;
    for (int i = 0; i < EXPERT_TEAMS; i++) {
        gate_sum += found[(team * EXPERT_TEAMS + i) * OUTPUTS + lane];
        up_sum += found[((ROWS + team) * EXPERT_TEAMS + i) * OUTPUTS + lane];
    }
    gate_sum = min(gate_sum, 10.0f);
    up_sum = clamp(up_sum, -10.0f, 10.0f);
    y[uses[team] * EXPERT_WIDTH + first_group * OUTPUTS + lane] = ((gate_sum * in.weights[uses[team]]) * up_sum) * (1.0f / (1.0f + exp(-gate_sum)));
}

#define EXPERT_BUFFERS device const ulong *gates [[buffer(0)]], device const ulong *ups [[buffer(1)]], device const int *names [[buffer(2)]], \
    device const float *weights [[buffer(3)]], device const uint *words [[buffer(4)]], device const float2 *scales [[buffer(5)]], \
    device const uint *list [[buffer(6)]], device float *y [[buffer(7)]], threadgroup float *found [[threadgroup(0)]]

/* A page's list has one, two or four uses for a group; the last one may be missing. */
template <short ROWS>
kernel void compute_page_middle(EXPERT_BUFFERS, THREAD)
{
    const ExpertInputs in = {gates, ups, names, weights, words, scales};
    device const uint *given = list + group.z * ROWS;
    const uint count = given[ROWS - 1] == ~0u ? ROWS - 1 : ROWS;
    uint uses[ROWS];
    EACH(i, ROWS) uses[i] = given[uint(i) < count ? i : 0];
    compute_expert_middle<ROWS, 4, false, false>(in, uses, count, 0, y, found, group.x, member, team, lane);
}
KERNEL(page_gates_1, compute_page_middle<1>)
KERNEL(page_gates_2, compute_page_middle<2>)
KERNEL(page_gates_4, compute_page_middle<4>)

template <short ROWS, short PLANES, bool MIXED>
static void compute_listed_middle(ExpertInputs in, device const uint *entry, device float *y, threadgroup float *found, uint group, ushort member, ushort team, ushort lane)
{
    uint uses[ROWS];
    EACH(i, ROWS) uses[i] = entry[ENTRY_USES + (uint(i) < entry[ENTRY_COUNT] ? i : 0)];
    compute_expert_middle<ROWS, PLANES, MIXED, true>(in, uses, entry[ENTRY_COUNT], entry[ENTRY_HEAVY], y, found, group, member, team, lane);
}

template <short MOST_ROWS>
kernel void compute_middle(EXPERT_BUFFERS, THREAD)
{
    const ExpertInputs in = {gates, ups, names, weights, words, scales};
    device const uint *entry = list + LIST_HEAD + LIST_ENTRY * group.z;
    const uint count = entry[ENTRY_COUNT], heavy = entry[ENTRY_HEAVY], all = (1u << count) - 1;
#define COMPUTE(rows, planes, mixed) compute_listed_middle<rows, planes, mixed>(in, entry, y, found, group.x, member, team, lane)
    if (count == 1 && heavy)
        COMPUTE(1, 6, false);
    else if (count == 1)
        COMPUTE(1, 4, false);
    else if (count == 2 && heavy == all)
        COMPUTE(2, 6, false);
    else if (count == 2 && heavy)
        COMPUTE(2, 6, true);
    else if (count == 2)
        COMPUTE(2, 4, false);
    else if (MOST_ROWS == 4 && heavy == all)
        COMPUTE(4, 6, false);
    else if (MOST_ROWS == 4 && heavy)
        COMPUTE(4, 6, true);
    else if (MOST_ROWS == 4)
        COMPUTE(4, 4, false);
#undef COMPUTE
}
KERNEL(expert_gates_2, compute_middle<2>)
KERNEL(expert_gates_4, compute_middle<4>)

/* ---- down, the last matrix: 72 blocks of 32 inputs for each of 5,120 outputs, and two scales, for the first and the last 36 blocks.
   While tokens are generated, a group takes four blocks. The sum of eight inputs with all 256 signs they can have is computed first;
   then every byte of the matrix is a place in one of these tables. */
enum { MIDDLE_BLOCKS = EXPERT_WIDTH / 32, TABLE_BLOCKS = 4, PARTS = MIDDLE_BLOCKS / TABLE_BLOCKS };

static float2 pass_filters_exactly(device const float *x, uint at)
{
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    float2 sum = 0;
    EACH(i, 6)
        if (at + i < EXPERT_WIDTH)
            sum += float2(FILTER_A[i], FILTER_B[i]) * x[at + i];
    return sum;
}

template <typename Numbers, typename Halves>   /* one row, or two at once */
static void multiply_by_tables(device const uint2 *matrix, device const float *x, uint use, uint other_use, device float *parts, threadgroup Halves *tables,
    uint first_block, uint part, ushort member, ushort lane)
{
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    if (member < 256) {   /* eight lanes fill a table: each begins with other signs for the last three inputs */
        const uint table = member / 8, signs = member % 8 * 32, second = table / 4 % 2;
        const uint at = (first_block + table / 8) * 32 + table % 4 * 8 + lane % 8;
        Numbers inputs[8], sum = 0, own;
        if constexpr (sizeof(Numbers) == 8)
            own = Numbers(pass_filters_exactly(x + use * EXPERT_WIDTH, at)[second], pass_filters_exactly(x + other_use * EXPERT_WIDTH, at)[second]);
        else
            own = pass_filters_exactly(x + use * EXPERT_WIDTH, at)[second];
        EACH(i, 8) {
            inputs[i] = simd_shuffle(own, ushort((lane & 24) + i));
            sum += signs >> i & 1 ? inputs[i] : -inputs[i];
            inputs[i] *= 2.0f;
        }
        threadgroup Halves *to = tables + table * 256 + signs;
        to[0] = Halves(sum);
        uint code = 0;
        EACH(step, 31) {   /* from one to the next only one sign changes */
            const uint changed = ctz(uint(step + 1));
            code ^= 1u << changed;
            sum += code >> changed & 1 ? inputs[changed] : -inputs[changed];
            to[code] = Halves(sum);
        }
    }
    WAIT_FOR_GROUP;
    for (uint output = member; output < ROW_WIDTH; output += 512) {
        Numbers sum = 0;
        EACH(block, TABLE_BLOCKS) {
            const uint2 words = matrix[(first_block + block) * ROW_WIDTH + output];
            EACH(i, 2) {
                const uchar4 bytes = as_type<uchar4>(words[i]);
                EACH(k, 4) sum += Numbers(tables[(block * 8 + i * 4 + k) * 256 + bytes[k]]);
            }
        }
        if constexpr (sizeof(Numbers) == 8) {
            parts[(use * PARTS + part) * ROW_WIDTH + output] = sum.x;
            parts[(other_use * PARTS + part) * ROW_WIDTH + output] = sum.y;
        } else {
            parts[(use * PARTS + part) * ROW_WIDTH + output] = sum;
        }
    }
}

kernel void multiply_experts_down(device const float *x [[buffer(0)]], device const uint *list [[buffer(1)]], device const ulong *downs [[buffer(2)]],
    device float *parts [[buffer(3)]], threadgroup half *tables [[threadgroup(0)]], THREAD)
{
    device const uint *entry = list + LIST_HEAD + LIST_ENTRY * group.y;
    device const uint2 *matrix = (device const uint2 *)downs[entry[ENTRY_EXPERT]];
    for (uint i = 0; i < entry[ENTRY_COUNT]; i += 2) {
        const uint use = entry[ENTRY_USES + i];
        if (i)
            WAIT_FOR_GROUP;
        if (i + 1 == entry[ENTRY_COUNT])
            multiply_by_tables<float, half>(matrix, x, use, use, parts, tables, group.x * TABLE_BLOCKS, group.x, member, lane);
        else
            multiply_by_tables<float2, half2>(matrix, x, use, entry[ENTRY_USES + i + 1], parts, (threadgroup half2 *)tables, group.x * TABLE_BLOCKS,
                group.x, member, lane);
    }
}

/* The scales of the last matrix stand behind it. The six experts of a row and the shared one are added up. */
kernel void add_six_experts(device const int *names [[buffer(0)]], device const ulong *downs [[buffer(1)]], device const float4 *parts [[buffer(2)]],
    device const float4 *shared [[buffer(3)]], device float4 *y [[buffer(4)]], THREAD)
{
    constexpr uint FOURS = ROW_WIDTH / 4;
    threadgroup float4 found[EXPERTS_PER_ROW * 32];
    const uint use = group.y * EXPERTS_PER_ROW + team, four = group.x * 32 + lane;
    const int name = names[use];
    float4 value = 0;
    if (name >= 0 && name < EXPERTS && downs[name]) {
        device const half4 *scales = (device const half4 *)((device const uint2 *)downs[name] + MIDDLE_BLOCKS * ROW_WIDTH) + four;
        float4 left = 0, right = 0;
        parts += use * PARTS * FOURS + four;
        EACH(i, PARTS / 2) {
            left += parts[i * FOURS];
            right += parts[(i + PARTS / 2) * FOURS];
        }
        value = .5f * (left * float4(scales[0]) + right * float4(scales[FOURS]));
    }
    found[member] = value;
    WAIT_FOR_GROUP;
    if (team)
        return;
    float4 sum = 0;
    EACH(i, EXPERTS_PER_ROW) sum += found[i * 32 + lane];
    y[group.y * FOURS + four] = sum + shared[group.y * FOURS + four];
}

/* ---- a page cuts what lies between the matrices into bits as well. When many rows are read, four planes are enough, and the best of four
   scales is chosen. */
kernel void cut_middle_into_planes(constant uint &planes [[buffer(0)]], device const float *x [[buffer(1)]], device uint *words [[buffer(2)]],
    device float2 *scales [[buffer(3)]], device const uint *uses [[buffer(4)]], uint2 at [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint use = uses[at.y], block = use * MIDDLE_BLOCKS + at.x / 32;
    const float2 pair = pass_filters(x + use * EXPERT_WIDTH, at.x, EXPERT_WIDTH);
    if (planes != 4) {
        cut_with_sign(pair, planes, words + 16 * block, scales + block, lane);
        return;
    }
    const float power = simd_sum(dot(pair, pair)), step = simd_max(max(max(pair.x, pair.y) / 7.0f, -min(pair.x, pair.y) * .125f));
    const float2 steps = pair / (step > 0.0f ? step : 1.0f);
    float best = -1.0f, best_energy = 1.0f, common = 0.0f;
    int2 codes = 0;
    EACH(i, 4) {
        const float gain = i == 0 ? 1.0f : i == 1 ? 16.0f / 15.0f : i == 2 ? 8.0f / 7.0f : 4.0f / 3.0f;
        const float2 rounded = clamp(rint(steps * gain), -8.0f, 7.0f);
        const float product = simd_sum(dot(pair, rounded)), energy = max(1.0f, simd_sum(dot(rounded, rounded))), quality = product * product;
        if (quality * best_energy > best * energy) {
            codes = int2(rounded);
            best = quality;
            best_energy = energy;
            common = product;
        }
    }
    const float scale = scale_of_rounded(power, common);
    const int sum = simd_sum(codes.x + codes.y);
    EACH(plane, 4) {
        const uint first = marks_of(uint(codes.x) & 1u << plane), second = marks_of(uint(codes.y) & 1u << plane);
        if (lane == 0) {
            words[8 * block + plane] = first;
            words[8 * block + 4 + plane] = second;
        }
    }
    if (lane == 0)
        scales[block] = float2(-scale, scale * float(sum));
}

/* Up to MOST rows that ask the same expert; so many BLOCKS of their inputs at a time lie in the memory of the group. */
template <short PLANES, uint MOST, uint BLOCKS_AT_ONCE>
static void multiply_packet(device const ulong *downs, device const uint *entry, device const uint *words, device const float2 *scales, device float *y,
    threadgroup uint *room, uint output, uint member, uint members)
{
    constexpr uint NOTE = 2 * PLANES + 2, WORDS_PER_BLOCK = PLANES == 4 ? 8 : 16;
    const uint count = entry[ENTRY_COUNT], name = entry[ENTRY_EXPERT];
    if (!downs[name])
        return;
    device const uint2 *matrix = (device const uint2 *)downs[name] + output;
    device const half *scale = (device const half *)((device const uint2 *)downs[name] + MIDDLE_BLOCKS * ROW_WIDTH) + output;
    const float left = scale[0], right = scale[ROW_WIDTH];
    float sums[MOST] = {};
    for (uint begin = 0; begin < MIDDLE_BLOCKS; begin += BLOCKS_AT_ONCE) {
        if (begin)
            WAIT_FOR_GROUP;
        for (uint i = member; i < count * BLOCKS_AT_ONCE; i += members) {
            const uint row = i / BLOCKS_AT_ONCE, block = entry[ENTRY_USES + row] * MIDDLE_BLOCKS + begin + i % BLOCKS_AT_ONCE;
            threadgroup uint *note = room + i * NOTE;
            EACH(plane, PLANES) {
                note[plane] = words[block * WORDS_PER_BLOCK + plane];
                note[PLANES + plane] = words[block * WORDS_PER_BLOCK + WORDS_PER_BLOCK / 2 + plane];
            }
            note[2 * PLANES] = as_type<uint>(scales[block].x);
            note[2 * PLANES + 1] = as_type<uint>(scales[block].y);
        }
        WAIT_FOR_GROUP;
        for (uint eight = 0; eight < BLOCKS_AT_ONCE; eight += 8) {
            uint2 pairs[8];
            EACH(i, 8) pairs[i] = matrix[(begin + eight + i) * ROW_WIDTH];
            for (uint row = 0; row < count; row++) {
                float sum = 0.0f;
                EACH(i, 8) {
                    threadgroup const uint *note = room + (row * BLOCKS_AT_ONCE + eight + i) * NOTE;
                    int product = -int(popcount(pairs[i].x & note[PLANES - 1])) - int(popcount(pairs[i].y & note[2 * PLANES - 1]));
                    EACH(k, PLANES - 1) {
                        const short plane = PLANES - 2 - k;
                        product = 2 * product + int(popcount(pairs[i].x & note[plane])) + int(popcount(pairs[i].y & note[PLANES + plane]));
                    }
                    const float input_scale = as_type<float>(note[2 * PLANES]), input_sum = as_type<float>(note[2 * PLANES + 1]);
                    const float gain = begin + eight + i < MIDDLE_BLOCKS / 2 ? left : right;
                    sum += gain * float(product) * fabs(input_scale) - (.5f * gain) * input_sum;
                }
                sums[row] += sum;
            }
        }
    }
    for (uint row = 0; row < count; row++)
        y[entry[ENTRY_USES + row] * ROW_WIDTH + output] = sums[row];
}

kernel void page_experts_down(constant uint &planes [[buffer(0)]], device const ulong *downs [[buffer(1)]], device const uint *list [[buffer(2)]],
    device const uint *words [[buffer(3)]], device const float2 *scales [[buffer(4)]], device float *y [[buffer(5)]], THREAD)
{
    threadgroup uint room[4032];
    device const uint *entry = list + LIST_ENTRY * group.y;
    const uint members = 32 * teams, output = group.x * members + member;
    const bool is_small = entry[ENTRY_COUNT] <= 4;
#define MULTIPLY(planes, most, blocks) multiply_packet<planes, most, blocks>(downs, entry, words, scales, y, room, output, member, members)
    if (planes == 4 && is_small)
        MULTIPLY(4, 4, 72);
    else if (planes == 4)
        MULTIPLY(4, 8, 24);
    else if (is_small)
        MULTIPLY(6, 4, 72);
    else
        MULTIPLY(6, 8, 24);
#undef MULTIPLY
}

kernel void add_page_experts(device const int *names [[buffer(0)]], device const ulong *downs [[buffer(1)]], device const float4 *outputs [[buffer(2)]],
    device const float4 *shared [[buffer(3)]], device float4 *y [[buffer(4)]], uint2 at [[thread_position_in_grid]])
{
    const uint place = at.y * (ROW_WIDTH / 4) + at.x;
    float4 sum = 0;
    for (uint use = at.y * EXPERTS_PER_ROW; use < (at.y + 1) * EXPERTS_PER_ROW; use++) {
        const int name = names[use];
        if (name >= 0 && name < EXPERTS && downs[name])
            sum += outputs[use * (ROW_WIDTH / 4) + at.x];
    }
    y[place] = sum + shared[place];
}

/* ---- the shared expert: what comes of its gate and its up */
kernel void apply_gate(constant uint &is_corrected [[buffer(0)]], device const float *gates [[buffer(1)]], device const float *ups [[buffer(2)]],
    device float *y [[buffer(3)]], device half *halves [[buffer(4)]], device const float *gate_amounts [[buffer(5)]], device const float *up_amounts [[buffer(6)]],
    device const float *gate_direction [[buffer(7)]], device const float *up_direction [[buffer(8)]], uint2 at [[thread_position_in_grid]])
{
    const uint place = at.y * EXPERT_WIDTH + at.x;
    float gate = gates[place], up = ups[place];
    if (is_corrected) {
        gate += gate_amounts[at.y * CORRECTIONS_PER_ROW] * gate_direction[at.x];
        up += up_amounts[at.y * CORRECTIONS_PER_ROW] * up_direction[at.x];
    }
    gate = min(gate, 10.0f);
    const float value = gate / (1.0f + exp(-gate)) * clamp(up, -10.0f, 10.0f);
    y[place] = value;
    halves[place] = in_halves(value);
}

/* ======== THE SMALL MODEL ======== three more layers of the same make; only their experts are their own */

/* Its experts have an older form: inputs of five planes, a byte for every block and two scales for eight of them. */
static int count_products(uint2 pair, const thread uint (&first)[5], const thread uint (&second)[5])
{
    int product = -int(popcount(pair.y & second[4]) + popcount(pair.x & first[4]));
    for (int plane = 3; plane >= 0; plane--)
        product = 2 * product + int(popcount(pair.y & second[plane]) + popcount(pair.x & first[plane]));
    return product;
}

kernel void small_expert_gates(EXPERT_BUFFERS, THREAD)
{
    constexpr int OUTPUTS = 32, ROW = 1400;
    const uint use = group.z, block = use / SMALL_EXPERTS_PER_ROW * BLOCKS + member, first_output = group.x * OUTPUTS;
    const int name = names[use];
    device const uchar *matrices[2] = {(device const uchar *)gates[name] + first_output * ROW, (device const uchar *)ups[name] + first_output * ROW};
    const float input_scale = fabs(scales[block].x), input_sum = scales[block].y;
    uint first[5], second[5];
    EACH(plane, 5) {
        first[plane] = words[block * 16 + plane];
        second[plane] = words[block * 16 + 8 + plane];
    }
    for (int output = 0; output < OUTPUTS; output++) {
        float sums[2];
        EACH(i, 2) {
            device const uchar *line = matrices[i] + output * ROW;
            const float gain = float(((device const half2 *)(line + 1360))[member / 16].x) * float(line[1280 + member / 2]);
            const int product = count_products(((device const uint2 *)line)[member], first, second);
            sums[i] = gain * float(product) * input_scale + -.5f * gain * input_sum;
        }
        const bool is_upper = lane & 16;
        sums[0] = (is_upper ? sums[1] : sums[0]) + simd_shuffle_xor(is_upper ? sums[0] : sums[1], ushort(16));
        for (ushort distance = 8; distance > 0; distance /= 2)
            sums[0] += simd_shuffle_xor(sums[0], distance);
        if (lane % 16 == 0)
            found[(output * 2 + lane / 16) * EXPERT_TEAMS + team] = sums[0];
    }
    WAIT_FOR_GROUP;
    if (team)
        return;
    float gate = 0, up = 0;
    for (int i = 0; i < EXPERT_TEAMS; i++) {
        gate += found[lane * 2 * EXPERT_TEAMS + i];
        up += found[(lane * 2 + 1) * EXPERT_TEAMS + i];
    }
    gate = min(gate, 10.0f);
    up = clamp(up, -10.0f, 10.0f);
    y[use * EXPERT_WIDTH + first_output + lane] = gate / (1.0f + exp(-gate)) * up * weights[use];
}

kernel void small_experts_down(device const ulong *downs [[buffer(0)]], device const int *names [[buffer(1)]], device const uint *words [[buffer(2)]],
    device const float2 *scales [[buffer(3)]], device float *y [[buffer(4)]], THREAD)
{
    threadgroup uint first_words[MIDDLE_BLOCKS][5], second_words[MIDDLE_BLOCKS][5];
    threadgroup float2 input_scales[MIDDLE_BLOCKS];
    const uint use = group.y, first_block = use * MIDDLE_BLOCKS, output = (group.x * teams + team) * 32 + lane, members = teams * 32;
    device const char *expert = (device const char *)downs[names[use]];
    device const uint2 *matrix = (device const uint2 *)expert + output;
    device const uchar *block_scales = (device const uchar *)(expert + MIDDLE_BLOCKS * ROW_WIDTH * 8) + output;
    device const half2 *eight_scales = (device const half2 *)(expert + MIDDLE_BLOCKS * ROW_WIDTH * 9) + output;
    for (uint i = member; i < MIDDLE_BLOCKS * 5; i += members) {
        first_words[i / 5][i % 5] = words[(first_block + i / 5) * 16 + i % 5];
        second_words[i / 5][i % 5] = words[(first_block + i / 5) * 16 + 8 + i % 5];
    }
    for (uint i = member; i < MIDDLE_BLOCKS; i += members)
        input_scales[i] = scales[first_block + i];
    WAIT_FOR_GROUP;
    float sum = 0;
    for (uint block = 0; block < MIDDLE_BLOCKS; block++) {
        const float gain = float(eight_scales[block / 8 * ROW_WIDTH].x) * float(block_scales[block * ROW_WIDTH]);
        uint first[5], second[5];
        EACH(plane, 5) {
            first[plane] = first_words[block][plane];
            second[plane] = second_words[block][plane];
        }
        sum += gain * float(count_products(matrix[block * ROW_WIDTH], first, second)) * fabs(input_scales[block].x) - .5f * gain * input_scales[block].y;
    }
    y[use * ROW_WIDTH + output] = sum;
}

kernel void add_small_experts(device const float *outputs [[buffer(0)]], device const float *shared [[buffer(1)]], device float *y [[buffer(2)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint place = at.y * ROW_WIDTH + at.x;
    float sum = 0;
    for (uint i = 0; i < SMALL_EXPERTS_PER_ROW; i++)
        sum += outputs[(at.y * SMALL_EXPERTS_PER_ROW + i) * ROW_WIDTH + at.x];
    y[place] = sum + shared[place];
}

/* The three layers see the rows of the layers 37 to 39, of which the four streams are mixed in equal parts. */
kernel void keep_for_small_model(device const float4 *streams [[buffer(0)]], device half4 *y [[buffer(1)]], uint2 at [[thread_position_in_grid]])
{
    float4 sum = 0;
    for (uint i = 0; i < STREAMS; i++)
        sum += streams[(at.y * STREAMS + i) * (ROW_WIDTH / 4) + at.x] * 0.25f;
    y[at.y * 3 * (ROW_WIDTH / 4) + at.x] = in_halves(in_16_bits(sum));
}

/* ---- its vocabulary: two bits a number and a scale for every 32, for the tokens of a list */
struct Vocabulary {
    int count;
};
enum { TWO_BIT_ROW = 1440 };
/* Up to five rows go through as squares of 8 x 8: a lane carries two neighbouring columns, and both sides are ordered so that every load of the
   matrix holds four pairs of lanes. */
static half2 center_pair(uint codes)   /* a field of two bits counts two steps of a half at this exponent */
{
    return as_type<half2>(0x60006000u | ((codes & 15u) * 0x8002u & 0x00060006u)) - 513.5h;
}
kernel void small_vocabulary(constant Vocabulary &vocabulary [[buffer(0)]], device const uchar *matrix [[buffer(1)]], device const float *x [[buffer(2)]],
    device float *scores [[buffer(3)]], device const int *list [[buffer(4)]], THREAD)
{
    constexpr int SQUARES = 4, ROWS = 5;
    const int line = (lane & 16) >> 2 | (lane & 6) >> 1, column = (lane & 8) >> 1 | (lane & 1) << 1;
    const int first = SQUARES * 8 * (group.x * 4 + team) + line, half_of_eight = 8 * (line >> 1) + (line & 1);
    device const float *left = x + min(column, 4) * ROW_WIDTH + half_of_eight, *right = x + min(column + 1, 4) * ROW_WIDTH + half_of_eight;
    int tokens[SQUARES];
    device const uchar *lines[SQUARES];
    simdgroup_float8x8 sums[SQUARES];
    EACH(i, SQUARES) {
        tokens[i] = list[min(first + 8 * i, vocabulary.count - 1)];
        lines[i] = matrix + tokens[i] * TWO_BIT_ROW;
        sums[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    _Pragma("clang loop unroll(disable)") for (ushort block = 0; block < ROW_WIDTH / 32; block++) {
        ushort codes[SQUARES];
        half scales[SQUARES];
        EACH(i, SQUARES) {
            codes[i] = ((device const ushort *)lines[i])[4 * block + column / 2];
            scales[i] = decode_scale(lines[i][ROW_WIDTH / 4 + block]);
        }
        EACH(k, 4) {
            simdgroup_half8x8 b;
            b.thread_elements()[0] = half(left[32 * block + 2 * k]);
            b.thread_elements()[1] = half(right[32 * block + 2 * k]);
            EACH(i, SQUARES) {
                const half2 pair = center_pair(uint(codes[i]) >> (4 * k)) * scales[i];
                simdgroup_half8x8 a;
                a.thread_elements()[0] = pair.x;
                a.thread_elements()[1] = pair.y;
                simdgroup_multiply_accumulate(sums[i], a, b, sums[i]);
            }
        }
    }
    EACH(i, SQUARES)
        if (first + 8 * i < vocabulary.count && column < ROWS) {
            scores[column * 129280 + tokens[i]] = sums[i].thread_elements()[0];
            if (column < ROWS - 1)
                scores[(column + 1) * 129280 + tokens[i]] = sums[i].thread_elements()[1];
        }
}

/* ======== PHRASES ======== what the last tokens mean together: 24 rows of a table for every token, and a matrix over them */

/* A row of the table: eight times a scale in half precision and 32 numbers of four bits. at: one of the 24 x 8 blocks, and the token. */
kernel void decode_phrases(device const uchar *rows [[buffer(0)]], device float *y [[buffer(1)]], uint2 at [[thread_position_in_grid]])
{
    constexpr float values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    device const uchar *block = rows + (at.y * 24 * 8 + at.x) * 18;
    const float scale = as_type<half>(ushort(block[0] | block[1] << 8));
    device float *to = y + at.y * PHRASE_WIDTH + at.x * 32;
    for (uint i = 0; i < 32; i++) {
        const uint codes = block[2 + i % 16];
        to[i] = in_16_bits(scale * values[i < 16 ? codes & 15 : codes >> 4]);
    }
}

/* The matrix has eight bits a number: a sign, four bits of exponent and three of the fraction. 32 x 32 of them have a power of two in common. */
enum { PHRASE_OUTPUTS = ROW_WIDTH, PHRASE_FOURS = PHRASE_WIDTH / 4, PHRASE_SCALES = PHRASE_WIDTH / 32 };
static float4 decode_eight_bits(char4 codes, int scale)
{
    const uint4 bits = uint4(as_type<uchar4>(codes)), size = bits & 127u;
    const uint4 normal = (size + uint((120 + scale) * 8)) << 20u;
    const float4 small = float4(size) * as_type<float>(uint(118 + scale) << 23);
    return as_type<float4>(select(as_type<uint4>(small), normal, size >= 8u) | (bits & 128u) << 24u);
}

template <short ROWS>
kernel void multiply_phrases(constant uint &rows [[buffer(0)]], device const char4 *matrix [[buffer(1)]], device const char *scales [[buffer(2)]],
    device const float4 *x [[buffer(3)]], device float *y [[buffer(4)]], THREAD)
{
    constexpr short OUTPUTS = 4;
    const uint first = (group.x * teams + team) * OUTPUTS;
    float sums[OUTPUTS][ROWS];
    EACH(output, OUTPUTS) EACH(row, ROWS) sums[output][row] = 0;
    for (uint at = lane * 2; at < PHRASE_FOURS; at += 64) {
        const int scale = scales[first / 32 * PHRASE_SCALES + at / 8];
        float4 left[ROWS], right[ROWS];
        EACH(row, ROWS) {
            left[row] = float4(half4(x[row * PHRASE_FOURS + at]));
            right[row] = float4(half4(x[row * PHRASE_FOURS + at + 1]));
        }
        EACH(output, OUTPUTS) {
            device const char4 *line = matrix + (first + output) * PHRASE_FOURS + at;
            const float4 a = decode_eight_bits(line[0], scale), b = decode_eight_bits(line[1], scale);
            EACH(row, ROWS)
                sums[output][row] = fma(b.w, right[row].w, fma(b.z, right[row].z, fma(b.y, right[row].y, fma(b.x, right[row].x,
                    fma(a.w, left[row].w, fma(a.z, left[row].z, fma(a.y, left[row].y, fma(a.x, left[row].x, sums[output][row]))))))));
        }
    }
    EACH(output, OUTPUTS) EACH(row, ROWS) {
        const float sum = simd_sum(sums[output][row]);
        if (lane == 0)
            y[row * PHRASE_OUTPUTS + first + output] = sum;
    }
}
KERNEL(phrase_matrix_2, multiply_phrases<2>)
KERNEL(phrase_matrix_3, multiply_phrases<3>)
KERNEL(phrase_matrix_4, multiply_phrases<4>)
KERNEL(phrase_matrix_5, multiply_phrases<5>)
KERNEL(phrase_matrix_6, multiply_phrases<6>)

/* The same for 64 rows of a page, as squares. */
kernel void page_phrase_matrix(constant uint &rows [[buffer(0)]], device const uint4 *matrix [[buffer(1)]], device const char *all_scales [[buffer(2)]],
    device const half *x [[buffer(3)]], device float *y [[buffer(4)]], threadgroup float *room [[threadgroup(0)]], THREAD)
{
    constexpr uint WEIGHTS_ROW = 40;
    const uint first = group.x * 64, output = member / 2, number = member / 4, column = member % 4 * 16;
    const short lower = team / 2, right = team % 2;
    threadgroup half *weights = (threadgroup half *)room, *columns = weights + 64 * WEIGHTS_ROW;
    device const uint4 *line = matrix + (first + output) * (PHRASE_WIDTH / 16) + member % 2;
    device const char *scales = all_scales + (first + output) / 32 * PHRASE_SCALES;
    simdgroup_float8x8 sums[4][4];
    EACH(i, 4) EACH(j, 4) sums[i][j] = simdgroup_float8x8(0.0f);
    uint4 codes = line[0];
    int scale = scales[0];
    for (uint block = 0; block < PHRASE_SCALES; block++) {
        EACH(i, 4) {
            ((threadgroup half4 *)(weights + output * WEIGHTS_ROW + member % 2 * 16))[i] = half4(decode_eight_bits(as_type<char4>(codes[i]), scale));
            ((threadgroup half4 *)(columns + number * 64 + column))[i] = ((device const half4 *)(x + (block * 32 + number) * 64 + column))[i];
        }
        WAIT_FOR_GROUP;
        if (block + 1 < PHRASE_SCALES) {
            codes = line[(block + 1) * 2];
            scale = scales[block + 1];
        }
        for (short k = 0; k < 32; k += 8) {
            simdgroup_half8x8 a[4], b[4];
            EACH(i, 4) simdgroup_load(a[i], weights + (lower * 32 + i * 8) * WEIGHTS_ROW + k, WEIGHTS_ROW);
            EACH(j, 4) simdgroup_load(b[j], columns + k * 64 + right * 32 + j * 8, 64);
            EACH(i, 4) EACH(j, 4) simdgroup_multiply_accumulate(sums[i][j], a[i], b[j], sums[i][j]);
        }
        WAIT_FOR_GROUP;
    }
    for (short side = 0; side < 2; side++) {
        if (right == side)
            EACH(i, 4) EACH(j, 4) simdgroup_store(sums[i][j], room + j * 8 * 64 + lower * 32 + i * 8, 64, ulong2(0, 0), true);
        WAIT_FOR_GROUP;
        for (uint i = member; i < 32 * 64; i += 128)
            if (side * 32 + i / 64 < rows)
                y[(side * 32 + i / 64) * PHRASE_OUTPUTS + first + i % 64] = room[i];
        WAIT_FOR_GROUP;
    }
}

/* The phrases have a key for each stream and a value; every stream takes as much of the value as it agrees with its key. The keys themselves are not computed:
   PHRASE_LOOKS numbers of each side say how far they agree, half as many more how long the key is. They lie along the few directions that both sides use.
   group: the row and the stream. */
enum { PHRASE_LOOKS = 32, PHRASE_NUMBERS = PHRASE_LOOKS * 3 / 2 };
kernel void add_phrases(device float *streams [[buffer(0)]], device const float *values [[buffer(1)]], device const float *all_numbers [[buffer(2)]],
    device const half4 *all_directions [[buffer(3)]], constant float2 *length_rule [[buffer(4)]], threadgroup float *room [[threadgroup(0)]], THREAD)
{
    const uint stream = group.y, look = team % 8;
    device float *to = streams + (group.x * STREAMS + stream) * ROW_WIDTH;
    device const float *value = values + group.x * ROW_WIDTH, *numbers = all_numbers + (group.x * STREAMS + stream) * PHRASE_NUMBERS;
    device const half4 *directions = all_directions + stream * ROW_WIDTH * 8 + look;
    threadgroup float *gate = room + 64;
    float4 found = 0;
    float square = 0;
    for (uint i = team / 8 * 32 + lane; i < ROW_WIDTH; i += 128) {
        found += to[i] * float4(directions[i * 8]);
        square += to[i] * to[i];
    }
    found = simd_sum(found);
    room[team] = dot(found, float4(numbers[look * 4], numbers[look * 4 + 1], numbers[look * 4 + 2], numbers[look * 4 + 3]));
    room[32 + team] = simd_sum(square) * 0.125f;      /* eight teams add up the same */
    WAIT_FOR_GROUP;
    if (team == 0) {
        const float all = simd_sum(room[lane]), stream_square = simd_sum(room[32 + lane]);
        const float half_length = lane < PHRASE_LOOKS / 2 ? numbers[PHRASE_LOOKS + lane] : 0.0f;
        const float key_square = max(length_rule[stream].x * simd_sum(half_length * half_length) + length_rule[stream].y, 1.0e-3f);
        const float product = all * rsqrt(stream_square / ROW_WIDTH + SMALLEST_SQUARE) * rsqrt(key_square / ROW_WIDTH) * rsqrt(float(ROW_WIDTH));
        if (lane == 0)
            *gate = 1.0f / (1.0f + exp(-copysign(sqrt(max(abs(product), 1.0e-6f)), product)));
    }
    WAIT_FOR_GROUP;
    for (uint i = member; i < ROW_WIDTH; i += 1024)
        to[i] = in_16_bits(to[i] + *gate * in_16_bits(value[i]));
}

/* ======== DIRECTIONS ======== An output is moved along one direction by as much as its input lies along another: this is how tuning has
   corrected the matrices, and how /defused, /blackfrost and --dir-steering-file work. */

/* How far the rows lie along the directions of a matrix: there is one, or there are two for each of eight groups of heads. Two matrices that look at the same
   rows are asked at once: then the strides lead from one to the other. */
struct Directions {
    uint inputs, outputs, count;
};
struct Measurement {
    uint inputs, count, direction_stride, amount_stride;
};
kernel void measure_directions(constant Measurement &shape [[buffer(0)]], device const float *x [[buffer(1)]], device const float *directions [[buffer(2)]],
    device float *amounts [[buffer(3)]], threadgroup float *found [[threadgroup(0)]], THREAD)
{
    const uint which = group.x, row = group.y;
    device const float *from = x + (row * max(shape.count / 2, 1u) + which / 2) * shape.inputs, *direction = directions + which * shape.direction_stride;
    float sum = 0;
    for (uint i = member; i < shape.inputs; i += teams * 32)
        sum += from[i] * direction[i];
    sum = add_up_teams(sum, found, team, teams);
    if (member == 0)
        amounts[row * CORRECTIONS_PER_ROW + which * shape.amount_stride] = sum;
}

kernel void add_corrections(constant Directions &shape [[buffer(0)]], device const float *amounts [[buffer(1)]], device const float *directions [[buffer(2)]],
    device float *y [[buffer(3)]], uint2 at [[thread_position_in_grid]])
{
    float sum = 0;
    for (uint i = 0; i < shape.count; i++)
        sum += amounts[at.y * CORRECTIONS_PER_ROW + i] * directions[i * shape.outputs + at.x];
    y[at.y * shape.outputs + at.x] += sum;
}

/* y += strength * (y . direction) direction, for a whole row */
kernel void add_direction(constant float &strength [[buffer(0)]], device const float *direction [[buffer(1)]], device float *y [[buffer(2)]],
    threadgroup float *found [[threadgroup(0)]], THREAD)
{
    float sum = 0;
    y += group.x * ROW_WIDTH;
    for (uint i = member; i < ROW_WIDTH; i += teams * 32)
        sum += y[i] * direction[i];
    sum = add_up_teams(sum, found, team, teams);
    WAIT_FOR_GROUP;
    for (uint i = member; i < ROW_WIDTH; i += teams * 32)
        y[i] += strength * sum * direction[i];
}

/* /blackfrost: what the middle of the output matrices holds along one direction is taken out of the answer along another one; /defused then
   takes only what is perpendicular to that. Both see the row as it was. The rows of a page lie as columns in panels of 64. */
struct Curve {
    uint layer, is_page;
    float strength, other_strength;
};
kernel void subtract_curved_direction(constant Curve &curve [[buffer(0)]], device float *answers [[buffer(1)]], device const half *middle [[buffer(2)]],
    device const float *factors [[buffer(3)]], device const float *other_directions [[buffer(4)]], THREAD)
{
    threadgroup float4 found[8];
    device const float4 *sensor = (device const float4 *)(factors + 24 * ROW_WIDTH + curve.layer * 8192);
    device const float4 *direction = (device const float4 *)(factors + curve.layer * ROW_WIDTH);
    device const float4 *other = (device const float4 *)(other_directions + (curve.layer + 14) * ROW_WIDTH);
    device float4 *y = (device float4 *)(answers + group.x * ROW_WIDTH);
    float4 sums = 0;   /* along the sensor; along the other direction; how much the two directions agree; the square of the first */
    if (curve.is_page) {
        device const half *x = middle + group.x / 64 * 8192 * 64 + group.x % 64;
        for (uint i = member; i < 2048; i += 256)
            sums.x += dot(sensor[i], float4(x[i * 256], x[i * 256 + 64], x[i * 256 + 128], x[i * 256 + 192]));
    } else {
        device const half4 *x = (device const half4 *)(middle + group.x * 8192);
        for (uint i = member; i < 2048; i += 256)
            sums.x += dot(sensor[i], float4(x[i]));
    }
    for (uint i = member; curve.other_strength != 0 && i < ROW_WIDTH / 4; i += 256)
        sums += float4(0, dot(other[i], y[i]), dot(other[i], direction[i]), dot(direction[i], direction[i]));
    sums = float4(simd_sum(sums.x), simd_sum(sums.y), simd_sum(sums.z), simd_sum(sums.w));
    if (lane == 0)
        found[team] = sums;
    WAIT_FOR_GROUP;
    sums = lane < 8 ? found[lane] : float4(0.0f);
    const float other_part = curve.other_strength != 0 ? curve.other_strength * simd_sum(sums.y) : 0.0f;
    const float overlap = curve.other_strength != 0 ? other_part * (simd_sum(sums.z) / simd_sum(sums.w)) : 0.0f;
    const float part = curve.strength * (simd_sum(sums.x) - overlap);
    for (uint i = member; i < ROW_WIDTH / 4; i += 256)
        y[i] -= other_part * other[i] + part * direction[i];
}

/* ======== PICTURES ======== antirez's encoder (ds4: metal/deepseek4_vision.metal, glm53_vision.metal): 1,024 numbers for each piece of
   14 x 14 points, 16 heads of 64. Its matrices have sixteen bits a number. */

struct PictureRows {
    uint width, rows;
};

/* 64 outputs for 64 rows, 32 inputs at a time: both sides are brought into the memory of the group in half precision. Each of the four teams has half of the
   outputs for half of the rows. All widths are multiples of four. */
kernel void picture_matrix(constant packed_uint3 &shape [[buffer(0)]], device const bfloat *matrix [[buffer(1)]], device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]], threadgroup half *room [[threadgroup(0)]], THREAD)
{
    const uint inputs = shape.x, outputs = shape.y, rows = shape.z, first_row = group.x * 64, first_output = group.y * 64;
    const uint line = member / 2, part = member % 2 * 16, lower = team / 2, right = team % 2;
    const bool has_output = first_output + line < outputs, has_row = first_row + line < rows;
    threadgroup half *weights = room, *numbers = room + 2048;      /* [output][input], [row][input] */
    simdgroup_float8x8 sums[4][4];
    EACH(i, 4) EACH(j, 4) sums[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint begin = 0; begin < inputs; begin += 32) {
        EACH(i, 4) {
            const uint input = begin + part + i * 4;
            const bool is_there = input < inputs;
            ((threadgroup half4 *)(weights + line * 32 + part))[i] = is_there && has_output ?
                half4(float4(*(device const bfloat4 *)(matrix + (first_output + line) * inputs + input))) : half4(0.0h);
            ((threadgroup half4 *)(numbers + line * 32 + part))[i] = is_there && has_row ?
                half4(*(device const float4 *)(x + (first_row + line) * inputs + input)) : half4(0.0h);
        }
        WAIT_FOR_GROUP;
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_half8x8 a[4], b[4];
            EACH(i, 4) simdgroup_load(a[i], weights + (lower * 32 + i * 8) * 32 + k, 32);
            EACH(j, 4) simdgroup_load(b[j], numbers + (right * 32 + j * 8) * 32 + k, 32, ulong2(0, 0), true);
            EACH(i, 4) EACH(j, 4) simdgroup_multiply_accumulate(sums[i][j], a[i], b[j], sums[i][j]);
        }
        WAIT_FOR_GROUP;
    }
    threadgroup float *found = (threadgroup float *)room;           /* [row][output] */
    EACH(i, 4) EACH(j, 4) simdgroup_store(sums[i][j], found + (right * 32 + j * 8) * 64 + lower * 32 + i * 8, 64, ulong2(0, 0), true);
    WAIT_FOR_GROUP;
    for (uint i = member; i < 64 * 64; i += 128)
        if (first_row + i / 64 < rows && first_output + i % 64 < outputs)
            y[(first_row + i / 64) * outputs + first_output + i % 64] = found[i];
}

kernel void picture_normalize(constant PictureRows &shape [[buffer(0)]], device const float *x [[buffer(1)]], device const bfloat *weight [[buffer(2)]],
    device float *y [[buffer(3)]], threadgroup float *found [[threadgroup(0)]], THREAD)
{
    float square = 0.0f;
    for (uint i = member; i < shape.width; i += 256)
        square = fma(x[group.x * shape.width + i], x[group.x * shape.width + i], square);
    const float scale = rsqrt(sum_over_teams(square, found, team, teams, lane) / float(shape.width) + 1e-6f);
    for (uint i = member; i < shape.width; i += 256)
        y[group.x * shape.width + i] = x[group.x * shape.width + i] * scale * float(weight[i]);
}

/* Queries, keys and values lie beside each other. Half of a head turns with the row of the piece in the picture, half with its column. */
kernel void picture_split_three(constant uint2 &shape [[buffer(0)]], device const float *x [[buffer(1)]], device const bfloat *bias [[buffer(2)]],
    device float *queries [[buffer(3)]], device float *keys [[buffer(4)]], device float *values [[buffer(5)]], THREAD)
{
    const uint row = group.x, head = group.y, pictures_width = shape.y, from = row * 3072 + head * 64 + lane, to = row * 1024 + head * 64 + lane;
    const float place = float(lane < 16 ? row / pictures_width : row % pictures_width);
    const float angle = place * powr(10000.0f, -float(lane % 16) / 16.0f), c = cos(angle), s = sin(angle);
    float2 pairs[3];
    for (uint i = 0; i < 3; i++)
        pairs[i] = float2(in_16_bits(x[from + i * 1024] + float(bias[i * 1024 + head * 64 + lane])),
            in_16_bits(x[from + i * 1024 + 32] + float(bias[i * 1024 + head * 64 + lane + 32])));
    queries[to] = in_16_bits(pairs[0].x * c - pairs[0].y * s);
    queries[to + 32] = in_16_bits(pairs[0].y * c + pairs[0].x * s);
    keys[to] = in_16_bits(pairs[1].x * c - pairs[1].y * s);
    keys[to + 32] = in_16_bits(pairs[1].y * c + pairs[1].x * s);
    values[to] = pairs[2].x;
    values[to + 32] = pairs[2].y;
}

/* Every piece sees all others. A group has 64 pieces of one head and lets the others pass by, 32 at a time: sixteen pieces for each team. The sums are kept
   as parts of the highest score so far; when a higher one comes they shrink. */
kernel void picture_attend(constant uint &rows [[buffer(0)]], device const float *queries [[buffer(1)]], device const float *keys [[buffer(2)]],
    device const float *values [[buffer(3)]], device float *y [[buffer(4)]], threadgroup half *room [[threadgroup(0)]], THREAD)
{
    const uint first_row = group.x * 64, head = group.y * 64, own_row = team * 16;
    threadgroup half *query = room, *key = room + 4096, *value = room + 6144, *part = room + 8192;      /* [piece][64], [own piece][other piece] */
    threadgroup float *score = (threadgroup float *)room, *shrink = (threadgroup float *)(room + 10240) + team * 128, *found = score;
    for (uint i = member; i < 4096; i += 128)
        query[i] = first_row + i / 64 < rows ? half(queries[(first_row + i / 64) * 1024 + head + i % 64]) : 0.0h;
    WAIT_FOR_GROUP;
    simdgroup_half8x8 own[2][8];
    simdgroup_float8x8 sums[2][8];
    float highest[16], all[16];
    EACH(h, 2) EACH(k, 8) {
        simdgroup_load(own[h][k], query + (own_row + h * 8) * 64 + k * 8, 64);
        sums[h][k] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    EACH(i, 16) {
        highest[i] = -1.0e30f;
        all[i] = 0.0f;
    }
    WAIT_FOR_GROUP;      /* the scores take the place of the queries */
    for (uint begin = 0; begin < rows; begin += 32) {
        EACH(i, 4) {
            const uint at = member + i * 128, other = begin + at / 16, from = other * 1024 + head + at % 16 * 4;
            ((threadgroup half4 *)key)[at] = other < rows ? half4(*(device const float4 *)(keys + from)) : half4(0.0h);
            ((threadgroup half4 *)value)[at] = other < rows ? half4(*(device const float4 *)(values + from)) : half4(0.0h);
        }
        WAIT_FOR_GROUP;
        simdgroup_float8x8 scores[2][4];
        EACH(h, 2) EACH(j, 4) scores[h][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        EACH(j, 4) EACH(k, 8) {
            simdgroup_half8x8 other;
            simdgroup_load(other, key + j * 512 + k * 8, 64, ulong2(0, 0), true);
            EACH(h, 2) simdgroup_multiply_accumulate(scores[h][j], own[h][k], other, scores[h][j]);
        }
        EACH(h, 2) EACH(j, 4) simdgroup_store(scores[h][j], score + (own_row + h * 8) * 32 + j * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        bool is_higher = false;
        EACH(i, 16) {
            const float mine = begin + lane < rows ? score[(own_row + i) * 32 + lane] * 0.125f : -1.0e30f, now = max(highest[i], simd_max(mine));
            const float left = begin == 0 ? 1.0f : exp(highest[i] - now), share = exp(mine - now);
            part[(own_row + i) * 32 + lane] = half(share);
            all[i] = all[i] * left + simd_sum(share);
            is_higher |= left != 1.0f;
            highest[i] = now;
            if (lane < 8)
                shrink[i * 8 + lane] = lane == ushort(i % 8) ? left : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (is_higher)
            EACH(h, 2) {
                simdgroup_float8x8 factor;
                simdgroup_load(factor, shrink + h * 64, 8);
                EACH(k, 8) sums[h][k] = factor * sums[h][k];
            }
        EACH(j, 4) {
            simdgroup_half8x8 shares[2];
            EACH(h, 2) simdgroup_load(shares[h], part + (own_row + h * 8) * 32 + j * 8, 32);
            EACH(k, 8) {
                simdgroup_half8x8 other;
                simdgroup_load(other, value + j * 512 + k * 8, 64);
                EACH(h, 2) simdgroup_multiply_accumulate(sums[h][k], shares[h], other, sums[h][k]);
            }
        }
        WAIT_FOR_GROUP;
    }
    EACH(h, 2) EACH(k, 8) simdgroup_store(sums[h][k], found + (own_row + h * 8) * 64 + k * 8, 64);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    EACH(i, 16) for (uint k = lane; k < 64; k += 32)
        if (first_row + own_row + i < rows)
            y[(first_row + own_row + i) * 1024 + head + k] = found[(own_row + i) * 64 + k] / all[i];
}

/* ---- every number for itself */
kernel void picture_round(constant PictureRows &shape [[buffer(0)]], device float *x [[buffer(1)]], uint2 at [[thread_position_in_grid]])
{
    x[at.y * shape.width + at.x] = in_16_bits(x[at.y * shape.width + at.x]);
}

kernel void picture_add_bias(constant PictureRows &shape [[buffer(0)]], device float *x [[buffer(1)]], device const bfloat *bias [[buffer(2)]],
    uint2 at [[thread_position_in_grid]])
{
    x[at.y * shape.width + at.x] += float(bias[at.x]);
}

kernel void picture_bias_and_add(constant PictureRows &shape [[buffer(0)]], device float *x [[buffer(1)]], device const bfloat *bias [[buffer(2)]],
    device const float *before [[buffer(3)]], uint2 at [[thread_position_in_grid]])
{
    const uint place = at.y * shape.width + at.x;
    x[place] = in_16_bits(in_16_bits(x[place] + float(bias[at.x])) + before[place]);
}

kernel void picture_add(constant PictureRows &shape [[buffer(0)]], device float *x [[buffer(1)]], device const float *before [[buffer(2)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint place = at.y * shape.width + at.x;
    x[place] = in_16_bits(x[place] + before[place]);
}

kernel void picture_gate(constant PictureRows &shape [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint from = at.y * shape.width * 2 + at.x;
    const float gate = x[from], up = x[from + shape.width];
    y[at.y * shape.width + at.x] = in_16_bits(in_16_bits(gate / (1.0f + exp(-gate))) * up);
}

static float error_function(float x)
{
    const float size = abs(x), t = 1.0f / (1.0f + 0.3275911f * size);
    const float series = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return (x < 0.0f ? -1.0f : 1.0f) * (1.0f - series * exp(-size * size));
}
kernel void picture_activation(constant PictureRows &shape [[buffer(0)]], device const float *x [[buffer(1)]], device const bfloat *bias [[buffer(2)]],
    device float *y [[buffer(3)]], uint2 at [[thread_position_in_grid]])
{
    const uint place = at.y * shape.width + at.x;
    const float value = in_16_bits(x[place] + float(bias[at.x]));
    y[place] = in_16_bits(0.5f * value * (1.0f + error_function(value * 0.7071067811865475f)));
}

/* Three by three pieces become one row: first the number of the channel, then the piece. What lies outside of the picture is zero. */
kernel void picture_merge_nine(constant uint2 &grid [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint height = grid.x, width = grid.y, merged_width = (width + 2) / 3;
    const uint line = at.y / merged_width * 3 + at.x % 9 / 3, column = at.y % merged_width * 3 + at.x % 3;
    y[at.y * 9216 + at.x] = line < height && column < width ? x[(line * width + column) * 1024 + at.x / 9] : 0.0f;
}
