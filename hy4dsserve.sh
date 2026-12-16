#!/bin/sh
set -e
D="$(CDPATH= cd -P "$(dirname "$0")" && pwd)"
HY4_MODEL_DIR="${HY4_MODEL_DIR:-$D/models/hy4_served}"
case "$HY4_MODEL_DIR" in
    /*) ;;
    *) HY4_MODEL_DIR="$PWD/$HY4_MODEL_DIR" ;;
esac
: "${HY4_DS4_MODEL:=$HY4_MODEL_DIR/Hy4-flash-parity-q4all-00001-of-00002.gguf}"
: "${HY4_Q8U8_LIST:=$HY4_MODEL_DIR/q4all_q8u8_tensors.txt}"
export HY4_Q8U8_LIST
export HY4_Q4U4_LIST="${HY4_Q4U4_LIST-$HY4_MODEL_DIR/q4all_q4u4_tensors.txt}"
export HY4_SERVE=1
export HY4_PIPE_FAST="${HY4_PIPE_FAST-1}"
export DS4_GLM_TP_DEBUG="${DS4_GLM_TP_DEBUG:-1}"
export HY4_EXPERTS_LT12="${HY4_EXPERTS_LT12:-1}"
export HY4_SPEC_THR="${HY4_SPEC_THR:-${HY4_PCHAIN_THR:-0.15}}"
export HY4_ROUTED_GAIN="${HY4_ROUTED_GAIN-1.13}"
export HY4_SEG_GREEDY="${HY4_SEG_GREEDY-}"
export HY4_SPEC_QDRAFT="${HY4_SPEC_QDRAFT-1.0}"
# Keep the draft state in place, reuse dead projections and materialize
# only the embedding rows and window keys the current pass consumes.
export DS4_M1_DIRECT_STATE="${DS4_M1_DIRECT_STATE-1}"
export DS4_M1_EMBED_ROWS="${DS4_M1_EMBED_ROWS-1}"
export DS4_M1_REUSE_WORKSPACE="${DS4_M1_REUSE_WORKSPACE-1}"
# VERDICT 12-16 (JOURNAL tailpair, tailfault and acmetal). Borrow the
# unused residual for short calls. 1 keeps separate projection buffers.
export DS4_M1_WORK_ROWS="${DS4_M1_WORK_ROWS-2}"
export DS4_M1_WAVE_KV="${DS4_M1_WAVE_KV-1}"
# VERDICT Dec 16 (JOURNAL engrows). Pack 96-byte rows in the existing
# buffer. One event retires a read without polling every pending slot.
# Restore the old layout and scan with NGRAM_PIPE=15, NGRAM_EVENTS=0.
export DS4_M1_NGRAM_PIPE="${DS4_M1_NGRAM_PIPE-31}"
export DS4_M1_NGRAM_EVENTS="${DS4_M1_NGRAM_EVENTS-2}"
export DS4_M1_TILE_QUEUE="${DS4_M1_TILE_QUEUE-1}"
export DS4_M1_FILL_SUBMIT="${DS4_M1_FILL_SUBMIT-1}"
export DS4_M1_PLACE_LATE="${DS4_M1_PLACE_LATE-1}"
export HY4_NGRAM_DIRECT="${HY4_NGRAM_DIRECT-1}"
export HY4_GPU_ARGMAX="${HY4_GPU_ARGMAX-1}"
# Reuse the narrow serving widths and reduce repeat expert loads on a
# streamed prompt. This changes the model. Leave full routing as the default.
if [ "${DS4_M1_COMPACT_ROUTES:-0}" = 1 ]; then
    export HY4_DEC_NEXP_L="${HY4_DEC_NEXP_L-1-4:6,5-7:12,8-15:6,16-33:12,34:16,35-37:12,38:16,39-41:12,42:8}"
    export HY4_PF_NEXP_L="${HY4_PF_NEXP_L-1-4:6,5-7:12,8-15:6,16-33:12,34:16,35-37:12,38:16,39-40:12}"
    export NEON_DEC_EXP_THR_L="${NEON_DEC_EXP_THR_L-1-40:0.030}"
    export NEON_PF_EXP_THR_L="${NEON_PF_EXP_THR_L-1-40:0.045}"
    export DS4_M1_WEIGHT_REUSE="${DS4_M1_WEIGHT_REUSE-1}"
    export HY4_SERVE_CHUNK="${HY4_SERVE_CHUNK:-1024}"
fi
# In auto mode, spend part of the existing cache budget on a direct
# mapping. Keep manual placements and specialist cache policies explicit.
export DS4_M1_STREAM_LAYERS="${DS4_M1_STREAM_LAYERS:-auto}"
export DS4_M1_EXPERT_CACHE_MIB="${DS4_M1_EXPERT_CACHE_MIB:-36864}"
export DS4_M1_POOL=1 DS4_M1_CACHE_STRIPE=1 DS4_M1_IO_OVERLAP=1 DS4_M1_DOWN_REDUCE=1
# Dispatch resident prefill groups while the CPU fills disjoint cold slots.
export DS4_M1_HIT_FIRST="${DS4_M1_HIT_FIRST:-1}"
# VERDICT 12-15 (JOURNAL flight3345, flight3382). Both applications
# matched all IDs and tests. Keep the full eight-row reduction together.
export DS4_M1_HIT_GATES="${DS4_M1_HIT_GATES:-2}"
# Use all banks the memory planner selects from the first layer onward.
# Set DS4_M1_LAZY_BANKS=1 for a smaller initial footprint.
export DS4_M1_LAZY_BANKS="${DS4_M1_LAZY_BANKS:-0}"
export DS4_M1_PREFILL_TILES="${DS4_M1_PREFILL_TILES:-auto}"
# Dec 15 fit3382 and fit3439. Budget two automatic slots before experts,
# then use residual bytes for extra siblings. Allocate on first use.
export DS4_M1_FIT_TILES="${DS4_M1_FIT_TILES-1}"
# VERDICT Dec 16 (JOURNAL crumb3345, crumb3382). Reserve the first
# prompt wave, then fit groups of eight triples even at a fractional cap.
export DS4_M1_FILL_ROOM="${DS4_M1_FILL_ROOM-2}"
export DS4_M1_READ_FIRST="${DS4_M1_READ_FIRST-1}"
if [ "$DS4_M1_STREAM_LAYERS" = auto ] && [ "$DS4_M1_LAZY_BANKS" = 0 ] &&
   [ -z "$DS4_M1_CORE$DS4_M1_GLOBAL_REUSE$DS4_M1_PAGE_STREAM" ]; then
    export DS4_M1_DIRECT_SLOTS="${DS4_M1_DIRECT_SLOTS:-1}"
    # VERDICT 12-15 (JOURNAL padplane). Only direct slots can widen
    # the window without an increase in staging memory.
    if [ "$DS4_M1_DIRECT_SLOTS" = 1 ]; then
        export DS4_M1_READ_WINDOW="${DS4_M1_READ_WINDOW:-32}"
        export DS4_M1_FILE_ORDER="${DS4_M1_FILE_ORDER-1}"
        # VERDICT Dec 15 (JOURNAL wavehold and tilelive3382). Cold wide
        # tiles share their borrowed slots until the last sibling.
        # VERDICT Dec 16 (JOURNAL secondcut). A cold wide layer can
        # release two groups through one event queue. 0 restores one.
        export DS4_M1_PROMPT_FLOW="${DS4_M1_PROMPT_FLOW-1}"
        # VERDICT Dec 16 (JOURNAL carryfit). Extend that lifetime to
        # warm groups. 1 keeps only groups that began entirely cold.
        export DS4_M1_TILE_KEEP="${DS4_M1_TILE_KEEP-2}"
    fi
    export DS4_M1_HOLD_BANKS="${DS4_M1_HOLD_BANKS:-1}"
    export DS4_M1_BALANCE="${DS4_M1_BALANCE-1}"
    export DS4_M1_TIER="${DS4_M1_TIER-1}"
    # VERDICT Dec 16 (JOURNAL equal3345, equal3382). Move boundaries
    # and slots together without adding route handoffs.
    export DS4_M1_REPARTITION="${DS4_M1_REPARTITION-2}"
    # VERDICT Dec 16 (JOURNAL cutdeck2, pricelow3345/3382).
    # Keep complete layers during repeated cuts. Mode 6 spreads cuts.
    export DS4_M1_WHOLE_GROW="${DS4_M1_WHOLE_GROW-7}"
    # VERDICT 12-15 (JOURNAL twoplane). Wide gates can start after two
    # projections. Narrow batches use the existing hit-first submit only.
    export DS4_M1_STREAM_DOWN="${DS4_M1_STREAM_DOWN-2}"
    export DS4_M1_DEPTH_SLOTS="${DS4_M1_DEPTH_SLOTS:-2}"
    # VERDICT Dec 15 (JOURNAL trimrun). Same memory limits, return
    # groups of eight expert triples when the slab can stay in service.
    export DS4_M1_TRIM_GROUPS="${DS4_M1_TRIM_GROUPS-1}"
    export DS4_M1_ROUTE_EVENT="${DS4_M1_ROUTE_EVENT:-1}"
    # VERDICT 12-15 (JOURNAL warmfix, warmhard, warm3382). Blend two
    # timescales to save fetches. Set 2 for the old eviction order.
    export DS4_M1_WEIGHT_REUSE="${DS4_M1_WEIGHT_REUSE:-blend}"
    export HY4_SERVE_CHUNK="${HY4_SERVE_CHUNK:-1024}"
elif [ "$DS4_M1_STREAM_LAYERS" = auto ]; then
    export DS4_M1_STREAM_LAYERS=all
fi
export DS4_M1_READ_WINDOW="${DS4_M1_READ_WINDOW:-8}"
# VERDICT 12-15 (JOURNAL foldids, wrapgrid, hold3382). Only final scores
# and incomplete groups are needed by the next attention step.
export DS4_M1_INDEX_FOLD="${DS4_M1_INDEX_FOLD-1}"
export DS4_M1_KPOOL_RING="${DS4_M1_KPOOL_RING-1}"
# A fixed retained deck fills on the first prompt, even in lazy mode.
case "${DS4_M1_LAZY_BANKS}:${DS4_M1_RESIDENT_CORE:-0}:${DS4_M1_HOLD_BANKS:-0}:${DS4_M1_DEMAND_CORE:-0}" in
    1:2:1:0) ;;
    1:*) export DS4_METAL_NO_RESIDENCY=1 ;;
esac
case "$DS4_M1_STREAM_LAYERS" in
    0) export HY4_SERVE_CHUNK="${HY4_SERVE_CHUNK:-1024}" ;;
    *) export HY4_SERVE_CHUNK="${HY4_SERVE_CHUNK:-256}" HY4V_CTX="${HY4V_CTX:-4096}" ;;
esac
export HY4_FLUSH_LAYERS="${HY4_FLUSH_LAYERS-6}"
export HY4_IDX_MM="${HY4_IDX_MM-1}"
export HY4_U8_STAGED="${HY4_U8_STAGED-64}"
# 1..15 use the vector route, 16+ use the prefill route. The planner
# keeps the float copy if custom settings leave any width uncovered.
export HY4_FA_VEC="${HY4_FA_VEC-15}"
export HY4_WIN_KC16_ONLY="${HY4_WIN_KC16_ONLY-1}"
# VERDICT 12-16 (JOURNAL pairghost, pairforce). Pack wide gate inputs
# in the output scratch before use. 5 restores direct float reads.
export DS4_M1_STRIPE="${DS4_M1_STRIPE-7}"
# Pack a prompt stripe once per Q4 projection and share the narrow FIR
# inputs between adjacent lanes. Both preserve the full router.
export DS4_M1_Q4_LANE="${DS4_M1_Q4_LANE-1}"
export DS4_M1_FIR_RING="${DS4_M1_FIR_RING-1}"
# VERDICT 12-15 stripeback and back3439. Unfused down only.
export DS4_M1_DOWN_ONCE="${DS4_M1_DOWN_ONCE-1}"
export DS4_M1_PACKED="${DS4_M1_PACKED-2}"
# VERDICT Dec 15 (JOURNAL fanwords, fanlock). Coalesce Q4 products of one input.
export DS4_M1_GROUP_Q4="${DS4_M1_GROUP_Q4-7}"
export HY4_IDX_SPLIT="${HY4_IDX_SPLIT-1}"
export HY4_GRPEXP_PAIR="${HY4_GRPEXP_PAIR-1}"
export HY4_WIN_DECOMP="${HY4_WIN_DECOMP-1}"
export HY4_U8_PF64="${HY4_U8_PF64-64}"
export HY4_FA_WIN_MMA="${HY4_FA_WIN_MMA-1}"
export HY4_FA_HR="${HY4_FA_HR-1}"
export HY4_VIEW_CUT="${HY4_VIEW_CUT-1}"
export HY4_KV16="${HY4_KV16-1}"
export HY4_VIEW_GAPS="${HY4_VIEW_GAPS-1}"
export HY4_COPY_COMPUTE="${HY4_COPY_COMPUTE-1}"
export HY4_FA2P_GATHER="${HY4_FA2P_GATHER-1}"
export HY4_DRAFT_PIPE="${HY4_DRAFT_PIPE-}"
export HY4_Q8U8_F16="${HY4_Q8U8_F16-1}"
export HY4_SPHR_H16="${HY4_SPHR_H16-1}"
export HY4_SPHR16="${HY4_SPHR16-1}"
export HY4_U8_PF64H="${HY4_U8_PF64H-64}"
export HY4_GRPEXP_FEW="${HY4_GRPEXP_FEW-8}"
export HY4_MM_WIDE="${HY4_MM_WIDE:-1}"
export HY4_GRPEXP="${HY4_GRPEXP-64}"
export HY4_SPHR_PF="${HY4_SPHR_PF-1}"
export HY4_FA_PREFILL="${HY4_FA_PREFILL-16}"
export HY4_SPEC_DELTA="${HY4_SPEC_DELTA-1.0,0.0}"
export HY4_SAFE_TOKENS="${HY4_SAFE_TOKENS-$HY4_MODEL_DIR/hy4_safe_tokens.bin}"
export HY4_DRAFT_HEAD_BIN="${HY4_DRAFT_HEAD_BIN-}"
export HY4_NGRAM_CACHE="${HY4_NGRAM_CACHE-}"
# VERDICT 12-15 (JOURNAL roundglue). Fuse both HC steps. For the
# diagnostic strict math mode retain the standalone expansion.
if [ -z "$DS4_METAL_MATH_SAFE" ]; then
    # VERDICT 12-15 (JOURNAL keystable). Preserve the RoPE rounding
    # point and write the requested key formats in one dispatch.
    # VERDICT 12-15 (JOURNAL qjoint). Rotate queries in the key grid.
    export HY4_GLUE_FUSE="${HY4_GLUE_FUSE-126}"
else
    export HY4_GLUE_FUSE="${HY4_GLUE_FUSE-19}"
fi
export HY4_HEAD_SKIP="${HY4_HEAD_SKIP-1}"
if [ -n "$DS4_HY4_AGENT" ]; then
    if [ ! -r "$HY4_DS4_MODEL" ]; then
        case " $* " in
            *" --help "*|*" -h "*|*" -m "*|*" --model "*) ;;
            *) echo 'Run make hy4-setup or set HY4_MODEL_DIR to your existing pack.' >&2; exit 1 ;;
        esac
    fi
fi
if [ "$DS4_HY4_AGENT" = server ]; then
    unset DS4_HY4_AGENT
    export HY4_SERVE=agent
    exec "$D/ds4-server" -m "$HY4_DS4_MODEL" -c "${HY4V_CTX:-32768}" "$@"
fi
if [ "$DS4_HY4_AGENT" = 1 ]; then
    # Only the greedy agent uses a smaller proposal vocabulary. The verifier
    # always scores all IDs. An explicitly empty DS4_M1_DRAFT_IDS restores
    # the full head. Alternate models and sampled requests keep their heads.
    if [ "$HY4_DS4_MODEL" = "$HY4_MODEL_DIR/Hy4-flash-parity-q4all-00001-of-00002.gguf" ] &&
       [ -z "$HY4_DRAFT_HEAD_BIN$DS4_M1_DRAFT_PREFIX" ] && [ -r "$D/hy4/draft.ids" ]; then
        export DS4_M1_DRAFT_IDS="${DS4_M1_DRAFT_IDS-$D/hy4/draft.ids}"
        export DS4_M1_DRAFT_COPY="${DS4_M1_DRAFT_COPY-1}"
    fi
    unset DS4_HY4_AGENT
    export HY4_SERVE=agent
    exec "$D/ds4-agent" -m "$HY4_DS4_MODEL" -c "${HY4V_CTX:-32768}" --nothink "$@"
fi
[ -x "$D/hy4dsserve" ] || { echo "Build the native runner first with make hy4." >&2; exit 1; }
# The worker finds Metal sources beside its executable. Resolve model and
# sidecar overrides from the caller's directory, just like ds4-agent.
exec "$D/hy4dsserve" -m "$HY4_DS4_MODEL" -p x -n 1
