/* The caller owns the transcript. Each turn returns the next full prefix
 * or NULL to end the session. Only the worker owns the Metal/KV state. */
/* The initial call and /clear mark the end of the immutable history.
 * UINT32_MAX continues the dialogue. A split makes the last partial
 * prefix tile independent of the first task as well. */
static inline uint32_t hy4_feed_span(uint32_t pos, uint32_t end, uint32_t chunk,
                                     uint32_t split) {
    if (pos < split && split < end) end = split;
    return end - pos < chunk ? end - pos : chunk;
}
/* Keep the same tile geometry across all layers, including an explicit
 * startup boundary and a partial last tile. No allocation per prompt. */
enum { HY4_TILES=16 };
typedef struct { uint32_t pos,n; } hy4_span;
/* A draft restart at p reads exactly state p-1. Attention can only
 * resume when its oldest required key still exists. Keep the latest
 * capacity states, addressed by absolute row even after a rollback. */
typedef struct { float *data; uint32_t cap, width; } hy4_state_ring;
static inline float *hy4_state_at(hy4_state_ring r, uint32_t row) {
    return r.data + (uint64_t)(row % r.cap) * r.width;
}
static inline bool hy4_state_save(hy4_state_ring r, uint32_t row, uint32_t n, const float *src) {
    if (!src || n > r.cap) return false;
    uint32_t first = r.cap - row % r.cap;
    if (first > n) first = n;
    const size_t bytes = (size_t)r.width * sizeof(float);
    memcpy(hy4_state_at(r,row), src, first * bytes);
    if (first < n) memcpy(r.data, src + (size_t)first*r.width, (n-first) * bytes);
    return true;
}
static inline unsigned hy4_spans(hy4_span *out,unsigned slots,uint32_t p,
                           uint32_t end,uint32_t chunk,uint32_t split) {
    unsigned count=0;
    while (count<slots && p<end) {
        const uint32_t n=hy4_feed_span(p,end,chunk,split);
        out[count++]=(hy4_span){p,n};
        p+=n;
    }
    return count;
}
static inline uint32_t hy4_reusable_rows(uint32_t fed, uint32_t reset, uint32_t chunk) {
    if (reset == UINT32_MAX) return fed;
    return (reset < fed ? reset : fed) / chunk * chunk;
}
/* The close token belongs to the action. Hand it to the parser and leave
 * that position pending for the next feed, just like any turn boundary. */
enum { HY_CALLS=120035 };
static inline int hy4_end_action(int token) { return token==HY_CALLS+1; }
static inline bool hy4_stop_token(int32_t id,const int32_t *stop,uint32_t n) {
    for (uint32_t i=0;i<n;i++) if (stop[i]==id) return true;
    return false;
}
/* A reply owns a prefix of the proposed rows. An action close is visible,
 * an end token is hidden, and neither has a successor within this reply. */
static inline bool hy4_reply_ends(int32_t id,bool action,uint32_t left,
                                  const int32_t *stop,uint32_t n) {
    return !left || (action && hy4_end_action(id)) || hy4_stop_token(id,stop,n);
}
static inline uint32_t hy4_emitted_drafts(uint32_t matched,uint32_t emitted) {
    return matched<emitted ? matched : emitted;
}
/* The template opens or closes the thought. Greedy decoding may finish
 * it exactly once. No second pass over the logits on a legal maximum. */
static inline bool hy4_legal_span(uint32_t t,bool open) {
    return t!=120029 && (open || t!=120030);
}
static inline uint32_t hy4_span_pick(const float *row,uint32_t count,uint32_t top,bool open) {
    if (hy4_legal_span(top,open)) return top;
    uint32_t pick=0;
    for (uint32_t i=1;i<count;i++)
        if (hy4_legal_span(i,open) && row[i]>row[pick]) pick=i;
    return pick;
}
/* A request supplies at most 8192 lines. An address is at most nine
 * tokens. Read only its committed prefix including matched proposals.
 * Keep a digit exactly when some decimal extension is in [lo,height]. */
static inline bool hy4_live_number(uint32_t p,uint32_t lo,uint32_t height) {
    if (!p || p>height) return false;
    uint32_t last=p;
    while (last<lo) { p*=10; last=last*10+9; }
    return p<=height;
}
enum { HY4_LINES_TEXT=13353, HY4_VAL_CLOSE=120043 };
static inline uint32_t hy4_address(const int32_t *ids,uint32_t n,uint32_t height) {
    if (!height || n<4) return 0;
    uint32_t j=n;
    while (j && n-j<9 && (ids[j-1]==12 || (ids[j-1]>=15 && ids[j-1]<=24))) j--;
    if (j<4 || ids[j-4]!=120040 || ids[j-3]!=HY4_LINES_TEXT ||
        ids[j-2]!=120041 || ids[j-1]!=120042) return 0;
    uint32_t p=0,lo=1,mask=0;
    bool upper=false;
    for (;j<n;j++) {
        if (ids[j]==12) {lo=p;p=0;upper=true;}
        else p=10*p+(uint32_t)(ids[j]-15);
    }
    for (uint32_t i=0;i<10;i++)
        if (hy4_live_number(10*p+i,lo,height)) mask|=1u<<i;
    if (p>=lo && p<=height) mask|=(upper?0:1024u)|2048u;
    return mask;
}
static inline uint32_t hy4_address_token(unsigned i) {
    return i<10?15+i:i==10?12:HY4_VAL_CLOSE;
}
static inline uint32_t hy4_address_pick(const float *row,uint32_t mask) {
    uint32_t top=UINT32_MAX;
    for (unsigned i=0;i<12;i++) if ((1u<<i)&mask) {
        uint32_t t=hy4_address_token(i);
        if (top==UINT32_MAX || row[t]>row[top] || (row[t]==row[top] && t<top)) top=t;
    }
    return top;
}
/* Only a caller with a real disposable file and a live check may opt
 * into a cheap first proposal. Feedback belongs to the tested revision. */
typedef struct {
    double temperature, min_p;
    uint64_t seed;
    bool (*emit)(void *, int);
} hy4_client;
typedef struct {
    uint32_t height;
    bool staged, failed, thinking_proposal;
    const hy4_client *client;
} hy4_feedback;
typedef const ds4_tokens *(*hy4_turn_fn)(void *, const ds4_tokens *, const char *, uint32_t *, hy4_feedback *);

static inline unsigned hy4_trial_policy(hy4_feedback state,unsigned flags) {
    return !state.staged ? 0 : state.failed ? flags & 6u : flags & 1u;
}
static inline uint32_t hy4_trial_reserve(unsigned policy,uint32_t left,uint32_t reserve) {
    /* Half the remaining IDs at most, even when a new observation
     * leaves less room than the first answer needed. */
    return (policy & 4u) && left/2<reserve ? left/2 : reserve;
}
/* A reasoning proposal still owes the caller a complete edit. Use the
 * existing 1,408-token action allowance, capped at half the usable reply.
 * A caller-supplied reserve (including zero) owns its own policy. */
static inline uint32_t hy4_action_reserve(hy4_feedback state, unsigned policy, uint32_t left,
                                          bool explicit_budget, uint32_t budget) {
    if (state.thinking_proposal && !explicit_budget) return hy4_trial_reserve(4, left, 1408);
    return hy4_trial_reserve(policy, left, budget);
}
/* Number of reasoning tokens BEFORE the mandatory close. Zero means
 * close on the first emission. Only the sentinel means no deadline.
 * A chunk in a streamed reply is not a new reply. Its owner clocks it. */
static inline uint32_t hy4_thought_limit(uint32_t left,uint32_t room,uint32_t reserve,
                                         bool whole_reply) {
    if (!reserve || (!whole_reply && left<=reserve)) return UINT32_MAX;
    uint32_t available=whole_reply && room<left ? room : left;
    return available>reserve ? available-reserve : 0;
}
/* The context fits signed int, so made+count cannot wrap.
 * An accepted prefix followed by one undecided position. Return the
 * number safe to commit before forcing the close at the next slot. */
static inline uint32_t hy4_close_at(uint32_t limit,uint32_t made,bool open,
                                    const int32_t *accepted,uint32_t count) {
    if (made+count<limit) return UINT32_MAX;
    for (uint32_t i=0;;i++) {
        if (open && made+i>=limit) return i;
        if (i==count) return UINT32_MAX;
        if (accepted[i]==120029) open=true;
        if (accepted[i]==120030) open=false;
    }
}
int ds4_hy4_agent(ds4_engine *, hy4_turn_fn, void *, const int *);
