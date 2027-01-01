// Operate on complete contributions, before the four residual streams mix.
enum { LT_VALUE, LT_ATTENTION, LT_FFN };

#ifdef DS4_LT_DIAGNOSTICS
static uint64_t lt_counts[2][3][LAYERS], lt_embeddings, lt_padded, lt_kv_only, lt_visual, lt_replays;
static bool lt_captured[2][3][LAYERS];
static id<MTLBuffer> lt_samples;
static float lt_emb_sample[2][ROW_WIDTH];
#endif

static void lt_embedding(float *to) {
    const float *r = lt_buffer.contents;
#ifdef DS4_LT_DIAGNOSTICS
    if (!lt_embeddings) memcpy(lt_emb_sample[0], to, ROW_WIDTH * sizeof(float));
#endif
    float dot;
    vDSP_dotpr(r, 1, to, 1, &dot, ROW_WIDTH);
    float scale = -lt_strength * dot;
    vDSP_vsma(r, 1, &scale, to, 1, to, 1, ROW_WIDTH);
#ifdef DS4_LT_DIAGNOSTICS
    if (!lt_embeddings++) memcpy(lt_emb_sample[1], to, ROW_WIDTH * sizeof(float));
#endif
}

static void target_word(int token, float *to) {
    const __fp16 *vector = token_vectors + (size_t)token * ROW_WIDTH;
    for (int i = 0; i < ROW_WIDTH; i++) to[i] = (float)vector[i];
    lt_embedding(to);
    for (int stream = 1; stream < STREAMS; stream++)
        memcpy(to + stream * ROW_WIDTH, to, ROW_WIDTH * sizeof(float));
}

static void lt_project(GpuLocation y, int rows, bool engram) {
    if (!lt_strength || rows <= 0) return;
    GpuLocation direction = {lt_buffer, 0};
    begin_operation(LT_PROJECT);
    ATTACH_NUMBERS(0, float_as_bits(lt_strength), engram ? 5 : 1);
    ATTACH(1, direction, y);
    attach_scratch(128);
    execute_groups(rows, 1, 1, lt_threads, 1);
}

static void lt_write(GpuLocation y, int rows, int site, int l, bool tiled) {
#ifdef DS4_LT_DIAGNOSTICS
    lt_counts[tiled][site][l] += rows;
    const bool capture = lt_samples && rows && !lt_captured[tiled][site][l];
    const size_t width = ROW_WIDTH * sizeof(float);
    const size_t at = ((tiled * 3 + site) * LAYERS + l) * 2 * width;
    const size_t offset = site == LT_VALUE ? 4 * width : 0;
    if (capture) {
        replicate_gpu_memory(inside(y, offset), (GpuLocation){lt_samples, at}, ROW_WIDTH);
    }
#endif
    lt_project(y, rows, site == LT_VALUE);
#ifdef DS4_LT_DIAGNOSTICS
    if (capture) {
        replicate_gpu_memory(inside(y, offset), (GpuLocation){lt_samples, at + width}, ROW_WIDTH);
        lt_captured[tiled][site][l] = true;
    }
#endif
}

// Short verification may interleave sessions. Never apply the value edit to
// image placeholders. Ordinary text still uses one dispatch for all rows.
static uint32_t lt_visual_mask;
static void lt_short_values(GpuLocation y, int rows, int l) {
    if (!lt_visual_mask) {
        lt_write(y, rows, LT_VALUE, l, false);
        return;
    }
    for (int i = 0; i < rows;) {
        if (lt_visual_mask & (1u << i)) { i++; continue; }
        int start = i;
        while (i < rows && !(lt_visual_mask & (1u << i))) i++;
        GpuLocation from = {y.b, y.at + (uint64_t)start * 5 * ROW_WIDTH * sizeof(float)};
        lt_write(from, i - start, LT_VALUE, l, false);
    }
}
