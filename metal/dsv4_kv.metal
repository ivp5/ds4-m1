struct ds4_metal_args_dsv4_kv_fp8_store {
    int32_t head_dim;
    int32_t n_rot;
    int32_t raw_row;
};

struct ds4_metal_args_dsv4_ratio4_shift {
    uint32_t width;
};

struct ds4_metal_args_dsv4_compressor_pack_ratio4 {
    uint32_t head_dim;
    uint32_t n_comp;
    uint32_t replay;
    uint32_t n_threads;
};

struct ds4_metal_args_dsv4_compressor_store_one {
    uint32_t width;
    uint32_t ratio;
    uint32_t pos;
    uint32_t ape_type;
};

// Normal magnitudes share the IEEE exponent. Drop 23-M bits with
// nearest-even carry. Below the first normal the grid is uniform.
template<uint M>
static inline float ds4_small_float(float x, float peak, float step) {
    const float a = min(abs(x), peak);
    const uint drop = 23u - M, bits = as_type<uint>(a);
    const uint rounded = bits + ((1u << (drop-1)) - 1u) + ((bits >> drop) & 1u);
    const float v = a < step * float(1u << M)
        ? rint(a / step) * step : as_type<float>(rounded & (~0u << drop));
    return x < 0.f ? -v : v;
}

static inline float dsv4_e4m3fn_dequant(float x) { return ds4_small_float<3>(x,448.f,1.f/512.f); }
static inline float dsv4_e2m1fn_dequant(float x) { return ds4_small_float<1>(x,6.f,0.5f); }

static inline float2 ds4_fp8_pair(float a, float b) {
    const float amax = max(simd_max(max(abs(a),abs(b))), 1.e-4f);
    const float scale = exp2(ceil(log2(amax / 448.f)));
    return float2(dsv4_e4m3fn_dequant(a/scale),dsv4_e4m3fn_dequant(b/scale))*scale;
}

static inline float ds4_cache_raw(float value) {
#ifdef DS4_METAL_KV_RAW_F32
    return value;
#else
    return float(half(value));
#endif
}

// One SIMD group per independent 64-value block. A partial block ends
// before the rotary suffix. Only the cache path needs to read that suffix.
kernel void kernel_dsv4_kv_fp8_store_f32(
        constant ds4_metal_args_dsv4_kv_fp8_store &args,
        device float *kv, device float *raw_cache,
        uint2 block [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint head = args.head_dim, end = head - args.n_rot;
    const uint i = block.y * 64u + lane;
    kv += (ulong)block.x * head;
    float a = i < end ? kv[i] : 0.f;
    float b = i+32u < end ? kv[i+32u] : 0.f;
    const float2 pair = ds4_fp8_pair(a,b);
    FOR_UNROLL (uint j = 0; j < 2; ++j) {
        const uint col = i + 32u*j;
        if (col >= head) continue;
        float q;
        if (col < end) {
            q = pair[j];
            kv[col] = q;
        } else if (args.raw_row >= 0) {
            q = kv[col];
        } else continue;
        if (args.raw_row >= 0)
            raw_cache[(ulong)args.raw_row * head + col] = ds4_cache_raw(q);
    }
}

// One lane holds the same coordinate of four 32-wide quantization
// blocks. The last two Hadamard butterflies are register operations.
static inline float4 ds4_qat128(float4 v, uint lane) {
    FOR_UNROLL (ushort j = 0; j < 5; ++j) {
        const ushort mask = 1u << j;
        const float4 p = simd_shuffle_xor(v, mask);
        v = (lane & mask) ? p - v : v + p;
    }
    const float4 h = float4(v.x+v.y, v.x-v.y, v.z+v.w, v.z-v.w);
    v = float4(h.xy+h.zw,h.xy-h.zw) * 0.08838834764831845f;
    FOR_UNROLL (uint i = 0; i < 4; ++i) {
        const float amax = max(simd_max(abs(v[i])), 7.052966104933725e-38f);
        const float scale = exp2(ceil(log2(amax / 6.f)));
        // Preserve the reference sign of zero even on flushed empty blocks.
        v[i] = dsv4_e2m1fn_dequant(clamp(v[i] / scale, -6.f, 6.f)) * scale;
    }
    return v;
}

kernel void kernel_dsv4_indexer_hadamard_fp4_f32(
        device float *x, uint row [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    x += (ulong)row * 128u + lane;
    float4 v = ds4_qat128(float4(x[0],x[32],x[64],x[96]),lane);
    x[0]=v.x; x[32]=v.y; x[64]=v.z; x[96]=v.w;
}

// Exact decode specialization for the first two operations in GGML's
// softmax -> multiply -> sum_rows compressor reduction. The normalized
// softmax values are deliberately materialized in device memory and reloaded
// after a device barrier before the in-place product, preserving the dispatch
// boundary's float store/load semantics. The final sum remains the standalone
// eight-thread sum_rows kernel: changing a 32-thread group into the original
// eight-thread reduction inside this kernel would make its threadgroup
// barriers non-uniform or alter simd_sum's active-lane topology.
kernel void kernel_dsv4_compressor_exact_softmax_product_ratio4(
        constant ds4_metal_args_dsv4_compressor_pack_ratio4 & args,
        device const float * packed_kv,
        device const float * packed_score,
        device       float * softmax,
        device       float * product,
        threadgroup  float * softmax_scratch [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]]) {
    if (row >= args.head_dim || args.n_comp != 1u ||
        args.n_threads != 32u) {
        return;
    }

    device const float4 * score4 =
        (device const float4 *)(packed_score + (uint64_t)row * 8u);
    device float4 * softmax4 =
        (device float4 *)(softmax + (uint64_t)row * 8u);
    const float scale = (float)args.replay;
    const float zero = (float)(args.n_comp - 1u);

    // Match kernel_soft_max_f32_4(width=8, nth=32) literally. Only lanes zero
    // and one own float4s, while all 32 lanes participate in both reductions.
    float4 lmax4 = -INFINITY;
    for (int i00 = (int)tid; i00 < 2; i00 += 32) {
        lmax4 = fmax(lmax4, score4[i00] * scale + (float4)zero);
    }

    const float lmax =
        MAX(MAX(lmax4[0], lmax4[1]), MAX(lmax4[2], lmax4[3]));
    const float max_val = simd_max(lmax);

    float4 lsum4 = 0.0f;
    for (int i00 = (int)tid; i00 < 2; i00 += 32) {
        const float4 exp_score4 =
            exp((score4[i00] * scale + (float4)zero) - max_val);
        lsum4 += exp_score4;
        softmax4[i00] = exp_score4;
    }

    const float lsum =
        lsum4[0] + lsum4[1] + lsum4[2] + lsum4[3];
    threadgroup_barrier(mem_flags::mem_none);
    const float sum = simd_sum(lsum);
    const float inv_sum = 1.0f / sum;

    for (int i00 = (int)tid; i00 < 2; i00 += 32) {
        softmax4[i00] *= inv_sum;
    }

    // Force the same normalized-softmax device store/reload boundary that the
    // separate multiply dispatch observes.
    threadgroup_barrier(mem_flags::mem_device);
    device volatile const float * reloaded_softmax =
        (device volatile const float *)(softmax + (uint64_t)row * 8u);
    device const float * kv_row = packed_kv + (uint64_t)row * 8u;
    device float * product_row = product + (uint64_t)row * 8u;

    // Match kernel_bin_fuse_f32_f32_f32(width=8, nth=4): four lanes each
    // process their low element followed by the element four positions later.
    if (tid < 4u) {
        for (uint i0 = tid; i0 < 8u; i0 += 4u) {
            float value = kv_row[i0];
            value *= reloaded_softmax[i0];
            product_row[i0] = value;
        }
    }

    // All 32 lanes reach the final device barrier. The following standalone
    // sum_rows dispatch performs the required global reload and exact TG8
    // two-stage simd_sum topology.
    threadgroup_barrier(mem_flags::mem_device);
    (void)softmax_scratch;
}

// Exact one-dispatch ratio-4 decode pool. This specializes the three-dispatch
// pack -> exact softmax/product -> sum_rows chain above without changing any
// floating-point operation or reduction topology. The normalized softmax and
// product are still materialized and volatile-reloaded through device memory.
// The two simd_sum calls in the final reduction execute under an eight-lane
// active mask, exactly matching kernel_sum_rows_f32_f32's original TG8.
kernel void kernel_dsv4_compressor_exact_pool_ratio4_decode_ggml(
        constant ds4_metal_args_dsv4_compressor_pack_ratio4 & args,
        device const float * state_kv,
        device const float * state_score,
        device       float * softmax,
        device       float * product,
        device       float * dst,
        threadgroup  float * sum_scratch [[threadgroup(0)]],
        uint col [[threadgroup_position_in_grid]],
        uint tid [[thread_position_in_threadgroup]]) {
    if (col >= args.head_dim || args.n_comp != 1u ||
        args.n_threads != 32u) {
        return;
    }

    const uint64_t state_row_stride = 2ull * args.head_dim;
    const float scale = (float)args.replay;
    const float zero = (float)(args.n_comp - 1u);

    // Match the packed float4 ownership: lane 0 owns rows 0..3 and lane 1
    // rows 4..7. The gather itself is an integer-addressed bit-preserving load.
    float4 score_values = -INFINITY;
    if (tid < 2u) {
        const uint row0 = 4u * tid;
        for (uint j = 0u; j < 4u; ++j) {
            const uint row = row0 + j;
            const uint64_t src = (uint64_t)row * state_row_stride +
                                 (row >= 4u ? args.head_dim : 0u) + col;
            score_values[j] = state_score[src];
        }
    }

    const uint64_t scratch_base = (uint64_t)col * 8u;
    device float4 * softmax4 =
        (device float4 *)(softmax + scratch_base);

    // Verbatim kernel_soft_max_f32_4(width=8, nth=32) arithmetic.
    float4 lmax4 = -INFINITY;
    for (int i00 = (int)tid; i00 < 2; i00 += 32) {
        lmax4 = fmax(lmax4, score_values * scale + (float4)zero);
    }
    const float lmax =
        MAX(MAX(lmax4[0], lmax4[1]), MAX(lmax4[2], lmax4[3]));
    const float max_val = simd_max(lmax);

    float4 lsum4 = 0.0f;
    for (int i00 = (int)tid; i00 < 2; i00 += 32) {
        const float4 exp_score4 =
            exp((score_values * scale + (float4)zero) - max_val);
        lsum4 += exp_score4;
        softmax4[i00] = exp_score4;
    }
    const float lsum =
        lsum4[0] + lsum4[1] + lsum4[2] + lsum4[3];
    threadgroup_barrier(mem_flags::mem_none);
    const float sum = simd_sum(lsum);
    const float inv_sum = 1.0f / sum;
    for (int i00 = (int)tid; i00 < 2; i00 += 32) {
        softmax4[i00] *= inv_sum;
    }

    threadgroup_barrier(mem_flags::mem_device);
    device volatile const float * reloaded_softmax =
        (device volatile const float *)(softmax + scratch_base);
    device float * product_row = product + scratch_base;

    // Verbatim width=8, TG4 multiply ownership: low element, then +4.
    if (tid < 4u) {
        for (uint i0 = tid; i0 < 8u; i0 += 4u) {
            const uint64_t src = (uint64_t)i0 * state_row_stride +
                                 (i0 >= 4u ? args.head_dim : 0u) + col;
            float value = state_kv[src];
            value *= reloaded_softmax[i0];
            product_row[i0] = value;
        }
    }

    // Preserve the product dispatch's device store/reload boundary.
    threadgroup_barrier(mem_flags::mem_device);
    device volatile const float * reloaded_product =
        (device volatile const float *)product_row;

    // Reproduce kernel_sum_rows_f32_f32(width=8, TG8) literally. MSL defines
    // simdgroup collectives over active lanes, so the branch recreates the
    // original eight-lane partial SIMD group inside this 32-thread group.
    sum_scratch[tid] = 0.0f;
    float row_sum = 0.0f;
    if (tid < 8u) {
        row_sum += reloaded_product[tid];
        row_sum = simd_sum(row_sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sum_scratch[0] = row_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) {
        row_sum = sum_scratch[tid];
        row_sum = simd_sum(row_sum);
        if (tid == 0u) {
            dst[col] = row_sum;
        }
    }
}

// Ratio-4 compression keeps two 4-row halves of recurrent state. After an
// emitted compressed row, the second half becomes the next window's previous
// half. The old encoder expressed this as four generic copies; this DS4-specific
// kernel performs the KV and score copies together.
kernel void kernel_dsv4_ratio4_shift_f32(
        constant ds4_metal_args_dsv4_ratio4_shift & args,
        device float * state_kv,
        device float * state_score,
        uint gid [[thread_position_in_grid]]) {
    const uint n = 4u * args.width;
    if (gid >= n) return;

    state_kv[gid] = state_kv[n + gid];
    state_score[gid] = state_score[n + gid];
}

// The host passes only the final min(rows,cap) writers, with the first
// slot already reduced. No two threads in a column can write the same slot.
kernel void kernel_ds4_raw_kv_ring(constant uint4 & a,
        device const float * src, device float * dst,
        uint2 p [[thread_position_in_grid]]) {
    if (p.x >= a.x) return;
    uint row = a.z + p.y;
    if (row >= a.y) row -= a.y;
    dst[(ulong)row*a.x + p.x] = (float)(half)src[(ulong)p.y*a.x + p.x];
}

// The projection fusions also use the one-row argument layout.
kernel void kernel_dsv4_compressor_store_one(
        constant ds4_metal_args_dsv4_compressor_store_one & args,
        device const float * kv,
        device const float * score,
        device const char  * ape,
        device       float * state_kv,
        device       float * state_score,
        uint2 p [[thread_position_in_grid]]) {
    if (p.x >= args.width) return;
    uint pos_mod = args.pos + p.y;
    if (pos_mod >= args.ratio) pos_mod -= args.ratio;
    const uint dst_row = args.ratio == 4u ? args.ratio + pos_mod : pos_mod;
    const ulong dst = (ulong)dst_row * args.width + p.x;
    const ulong ape_i = (ulong)pos_mod * args.width + p.x;
    const ulong src = (ulong)p.y * args.width + p.x;

    float ape_v;
    if (args.ape_type == 1u) {
        ape_v = (float)(((device const half *)ape)[ape_i]);
    } else {
        ape_v = ((device const float *)ape)[ape_i];
    }

    state_kv[dst] = kv[src];
    state_score[dst] = score[src] + ape_v;
}
