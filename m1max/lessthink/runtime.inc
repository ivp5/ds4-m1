// This file is part of engine.m. All checks must work with -ffast-math.
static NSString *lt_path;
enum { LT_VERSION = 2 };

static bool lt_valid(float x) {
    return (float_as_bits(x) & 0x7f800000u) != 0x7f800000u && x >= 0 && x <= 1;
}

bool ds4_lessthink_parse(const char *arg, float *out) {
    if (!arg || !*arg || !out) return false;
    char *end;
    errno = 0;
    const double value = strtod(arg, &end);
    if (errno || end == arg || *end || value < 0 || value > 1) return false;
    const float x = (float)value;
    if (!lt_valid(x) || (value != 0 && x == 0)) return false;
    *out = x;
    return true;
}

static void lt_hex(char *to, const uint8_t *digest) {
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) snprintf(to + 2*i, 3, "%02x", digest[i]);
}

static const char *lt_read(float *r, uint8_t *digest, char *hex) {
    char path[2400];
    if (!lt_path) path_beside_program(path, sizeof path, "lessthink/direction.f32");
    NSString *name = lt_path ?: @(path);
    FILE *f = fopen(name.fileSystemRepresentation, "rb");
    if (!f) return "missing LessThink direction, use --lessthink-file PATH";
    struct stat st;
    const size_t bytes = ROW_WIDTH * sizeof(float);
    bool ok = !fstat(fileno(f), &st) && S_ISREG(st.st_mode) && st.st_size == bytes
        && fread(r, 1, bytes, f) == bytes && fgetc(f) == EOF && !ferror(f);
    fclose(f);
    if (!ok) return "expected exactly 20480 bytes of LessThink FP32 data";
    double norm2 = 0;
    for (int i = 0; i < ROW_WIDTH; i++) {
        if ((float_as_bits(r[i]) & 0x7f800000u) == 0x7f800000u) return "nonfinite LessThink direction";
        norm2 += (double)r[i] * r[i];
    }
    if (fabs(sqrt(norm2) - 1) >= 1e-4) return "LessThink direction must have unit norm";
    CC_SHA256(r, (CC_LONG)bytes, digest);
    lt_hex(hex, digest);
    NSString *sidecar = [name stringByAppendingString:@".json"];
    if (stat(sidecar.fileSystemRepresentation, &st) || !S_ISREG(st.st_mode) || st.st_size > 65536)
        return "missing or invalid LessThink .json sidecar";
    NSData *data = [NSData dataWithContentsOfFile:sidecar];
    NSDictionary *meta = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![meta isKindOfClass:[NSDictionary class]] || ![meta[@"converter_version"] isEqual:@1]
        || ![meta[@"dtype"] isEqual:@"float32-le"] || ![meta[@"shape"] isEqual:@[@(ROW_WIDTH)]])
        return "invalid LessThink metadata";
    if (![meta[@"output_sha256"] isEqual:@(hex)]) return "LessThink direction SHA-256 mismatch";
    return NULL;
}

// Bind caches to the local files in the resolved pack. Device, inode and
// nanosecond change times also invalidate caches on in-place replacements.
// Full content verification of the pack is a separate, one-time operation.
static void lt_stamp(NSMutableData *key, const struct stat *st) {
    const uint64_t stamp[] = {st->st_dev, st->st_ino, st->st_size,
        st->st_mtimespec.tv_sec, st->st_mtimespec.tv_nsec,
        st->st_ctimespec.tv_sec, st->st_ctimespec.tv_nsec};
    [key appendBytes:stamp length:sizeof stamp];
}

static bool lt_key(float strength, const uint8_t *digest, uint8_t *identity) {
    NSMutableData *key = [NSMutableData data];
    const uint32_t header[] = {LT_VERSION, float_as_bits(strength), model_files[TAUGHT].bytes != 0, picture_encoder.open};
    [key appendBytes:header length:sizeof header];
    [key appendBytes:digest length:CC_SHA256_DIGEST_LENGTH];
    struct stat st;
    const char *indices[] = {"dense/dense6_q4s8e.idx", "dense/draft9_q4s8e.idx"};
    for (int i = 0; i < FILES + 2; i++) {
        if (i == TAUGHT && !model_files[TAUGHT].bytes) continue;
        const char *name = i < FILES ? model_files[i].name : indices[i - FILES];
        char path[1200];
        snprintf(path, sizeof path, "%s/%s", model_folder, name);
        if (stat(path, &st)) {
            if (i != TAUGHT) return false;
            snprintf(path, sizeof path, "%s/taught/taught1.bin", model_folder);
            if (stat(path, &st)) return false;
        }
        lt_stamp(key, &st);
    }
    for (int l = 0; l <= LAYERS; l++) {
        if (fstat(l == LAYERS ? phrase_file : expert_files[l], &st)) return false;
        lt_stamp(key, &st);
    }
    if (picture_encoder.open) {
        if (!lt_vision_path || stat(lt_vision_path.fileSystemRepresentation, &st)) return false;
        lt_stamp(key, &st);
    }
    CC_SHA256(key.bytes, (CC_LONG)key.length, identity);
    return true;
}

float ds4_lessthink_strength(void) { return lt_strength; }

const char *ds4_lessthink_set(float strength) {
    if (!lt_valid(strength)) return "LessThink requires a finite strength from 0 to 1";
    if (strength == lt_strength) return NULL;
    if (gpu_owner || waiting_owner_count || waiting_round_count) return "LessThink changes require an idle turn boundary";
    if (strength && (steering_strength || curved_strength || user_attention_strength || user_expert_strength))
        return "disable other steering before enabling LessThink";
    id<MTLBuffer> buffer = nil;
    uint8_t identity[sizeof lt_identity] = {0};
    char hex[2 * CC_SHA256_DIGEST_LENGTH + 1];
    if (strength) {
        float r[ROW_WIDTH];
        uint8_t digest[CC_SHA256_DIGEST_LENGTH];
        const char *error = lt_read(r, digest, hex);
        if (error) return error;
        if (!lt_key(strength, digest, identity)) return "cannot identify the LessThink model pack";
        buffer = [gpu_device newBufferWithBytes:r length:sizeof r options:MTLResourceStorageModeShared];
        if (!buffer) return "cannot allocate the LessThink Metal buffer";
    }

    // No failures past this point. Discard all sessions, including speculative
    // state. The interactive clients retain and replay their own transcripts.
    for (int i = 0; i < CONVERSATION_LIMIT; i++)
        if (conversations[i] && conversations[i]->is_open)
            ds4_session_invalidate((ds4_session *)conversations[i]);
    announced_phrase_position = next_phrase_position = -1;
    announced_phrase_owner = NULL;
    lt_buffer = buffer;
    lt_strength = strength;
    memcpy(lt_identity, identity, sizeof identity);
    lt_tag[0] = 0;
    if (strength) {
        int n = snprintf(lt_tag, sizeof lt_tag, "-lt%d-", LT_VERSION);
        lt_hex(lt_tag + n, identity);
        fprintf(stderr, "ds4: lessthink strength=%.9g sha256=%s version=%d\n", strength, hex, LT_VERSION);
    }
    return NULL;
}

const char *ds4_lessthink_change(float strength, ds4_session *s, const ds4_tokens *transcript,
                                 const ds4_vision_span *images, size_t count) {
    const char *missing = "transcript replay unavailable, start a fresh session";
    if (!s || !transcript || !transcript->v || transcript->len <= 0 || transcript->len >= s->ctx)
        return missing;
    for (size_t i = 0; i < count; i++) {
        if (!images || !images[i].embedding.data ||
            (uint64_t)images[i].token_start + images[i].embedding.token_count > transcript->len)
            return missing;
    }
    return ds4_lessthink_set(strength);
}
