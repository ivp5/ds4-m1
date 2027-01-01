// Synthetic tests of the actual projection paths. No model pack is required.
#include "../engine.m"
#include <assert.h>

static void fixture_project(int strided, float strength) {
    const int count = 4, stride = strided ? 5 * ROW_WIDTH : ROW_WIDTH;
    const int cells = (count + 1) * stride;
    id<MTLBuffer> b = [gpu_device newBufferWithLength:(NSUInteger)cells * sizeof(float) options:MTLResourceStorageModeShared];
    assert(b);
    float *actual = b.contents;
    float *before = malloc((size_t)cells * sizeof(float));
    const float *direction = lt_buffer.contents;
    assert(before);
    for (int j = 0; j < cells; j++) before[j] = actual[j] = (float)((j * 37 % 127) - 63) / 71.f;
    // Exercise zero, parallel, and an adjacent general row.
    float *zero = before + (strided ? 4 * ROW_WIDTH : 0);
    memset(zero, 0, ROW_WIDTH * sizeof(float));
    float *parallel = before + stride + (strided ? 4 * ROW_WIDTH : 0);
    memcpy(parallel, direction, ROW_WIDTH * sizeof(float));
    float *orthogonal = before + 3 * stride + (strided ? 4 * ROW_WIDTH : 0);
    orthogonal[0] = direction[1]; orthogonal[1] = -direction[0];
    memcpy(actual, before, (size_t)cells * sizeof(float));
    lt_strength = strength;
    begin_gpu_task();
    lt_project((GpuLocation){b, 0}, count, strided);
    [gpu_operations endEncoding]; [gpu_task commit]; [gpu_task waitUntilCompleted];
    assert(gpu_task.status == MTLCommandBufferStatusCompleted);
    for (int row = 0; row < count; row++) {
        const int off = row * stride + (strided ? 4 * ROW_WIDTH : 0);
        double dot = 0, norm = 0, residual = 0;
        for (int i = 0; i < ROW_WIDTH; i++) dot += (double)direction[i] * before[off+i];
        for (int i = 0; i < ROW_WIDTH; i++) {
            const double expected = before[off+i] - strength * direction[i] * dot;
            assert(fabs(actual[off+i] - expected) < 2e-5);
            residual += (double)direction[i] * actual[off+i];
            norm += (double)before[off+i] * before[off+i];
        }
        if (strength == 1 && norm > 0) assert(fabs(residual) / sqrt(norm) < 1e-5);
    }
    for (int j = 0; j < cells; j++) {
        int row = j / stride, col = j % stride;
        if (row >= count || (strided && col < 4 * ROW_WIDTH)) assert(actual[j] == before[j]);
    }
    if (strided && strength == 1) {
        memcpy(actual, before, cells * sizeof(float));
        lt_visual_mask = 1u << 1;
        begin_gpu_task(); lt_short_values((GpuLocation){b, 0}, count, 1);
        [gpu_operations endEncoding]; [gpu_task commit]; [gpu_task waitUntilCompleted];
        assert(gpu_task.status == MTLCommandBufferStatusCompleted);
        assert(!memcmp(actual + stride, before + stride, stride * sizeof(float)));
        assert(memcmp(actual + 2 * stride, before + 2 * stride, stride * sizeof(float)));
        lt_visual_mask = 0;
    }
    free(before);
}

static void fixture_weighted(void) {
    id<MTLBuffer> b = [gpu_device newBufferWithLength:3 * ROW_WIDTH * sizeof(float) options:MTLResourceStorageModeShared];
    assert(b);
    float *v = b.contents;
    for (int i = 0; i < ROW_WIDTH; i++) {
        v[i] = (float)((i % 17) - 8) / 13.f;
        v[ROW_WIDTH+i] = (float)((i % 11) - 5) / 9.f;
        v[2*ROW_WIDTH+i] = .25f * v[i] + .75f * v[ROW_WIDTH+i];
    }
    lt_strength = 1;
    begin_gpu_task(); lt_project((GpuLocation){b, 0}, 3, false);
    [gpu_operations endEncoding]; [gpu_task commit]; [gpu_task waitUntilCompleted];
    assert(gpu_task.status == MTLCommandBufferStatusCompleted);
    for (int i = 0; i < ROW_WIDTH; i++)
        assert(fabs(v[2*ROW_WIDTH+i] - (.25*v[i] + .75*v[ROW_WIDTH+i])) < 2e-5);
}

static void fixture_embeddings(void) {
    __fp16 *values = calloc(ROW_WIDTH, sizeof(*values));
    float *raw = calloc(STREAMS_WIDTH, sizeof(*raw)), *edited = calloc(STREAMS_WIDTH, sizeof(*edited));
    assert(values && raw && edited);
    for (int i = 0; i < ROW_WIDTH; i++) values[i] = (__fp16)((i % 9) - 4);
    token_vectors = values;
    lt_strength = 1;
    insert_token_vector(raw, 0);
    target_word(0, edited);
    const float *direction = lt_buffer.contents;
    double dot = 0;
    for (int i = 0; i < ROW_WIDTH; i++) dot += (double)direction[i] * raw[i];
    for (int s = 0; s < STREAMS; s++) for (int i = 0; i < ROW_WIDTH; i++) {
        assert(raw[s*ROW_WIDTH+i] == (float)values[i]);
        assert(fabs(edited[s*ROW_WIDTH+i] - (raw[i] - direction[i]*dot)) < 2e-5);
    }
    Conversation *saved_conversation = active_conversation;
    Conversation *fixture_conversation = calloc(1, sizeof(*fixture_conversation));
    assert(fixture_conversation);
    active_conversation = fixture_conversation;
    picture_count = 1;
    pictures_in_text[0].at = 0;
    pictures_in_text[0].n = 1;
    pictures_in_text[0].rows = raw;
    insert_row_vector(edited, 0);
    for (int s = 0; s < STREAMS; s++)
        assert(!memcmp(edited + s * ROW_WIDTH, raw, ROW_WIDTH * sizeof(float)));
    active_conversation = saved_conversation;
    free(fixture_conversation);
    free(values); free(raw); free(edited);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    @autoreleasepool {
        gpu_device = MTLCreateSystemDefaultDevice(); assert(gpu_device);
        gpu_task_queue = [gpu_device newCommandQueue]; assert(gpu_task_queue);
        const char *err = compile_kernels(argv[1]);
        if (err) { fprintf(stderr, "%s\n", err); return 1; }
        lt_buffer = [gpu_device newBufferWithLength:ROW_WIDTH * sizeof(float) options:MTLResourceStorageModeShared];
        assert(lt_buffer);
        float *direction = lt_buffer.contents;
        // A sparse unit vector gives analytically exact parallel and orthogonal inputs.
        memset(direction, 0, ROW_WIDTH * sizeof(float));
        direction[0] = .6f; direction[1] = .8f;
        for (int mode = 0; mode < 2; mode++) {
            fixture_project(mode, 0.f);
            fixture_project(mode, .5f);
            fixture_project(mode, 1.f);
        }
        fixture_weighted();
        fixture_embeddings();
        puts("LessThink Metal math passed");
    }
    return 0;
}
