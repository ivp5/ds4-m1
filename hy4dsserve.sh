#!/bin/sh
set -e
[ -x "$(dirname "$0")/hy4dsserve" ] || { echo "Build the native runner first with make hy4." >&2; exit 1; }
D="$(cd "$(dirname "$0")" && pwd)"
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
export HY4_VERIFY_STOP_DRAW="${HY4_VERIFY_STOP_DRAW-1}"
export HY4_BORROW_LOGITS="${HY4_BORROW_LOGITS-1}"
export HY4_NGRAM_DIRECT="${HY4_NGRAM_DIRECT-1}"
export HY4_GPU_ARGMAX="${HY4_GPU_ARGMAX-1}"
# Keep the routed working set across requests. The native planner reduces
# capacity to fit current VM headroom before allocating Metal buffers.
export DS4_M1_STREAM_LAYERS="${DS4_M1_STREAM_LAYERS:-all}"
export DS4_M1_EXPERT_CACHE_MIB="${DS4_M1_EXPERT_CACHE_MIB:-18432}"
export DS4_M1_POOL=1 DS4_M1_CACHE_STRIPE=1 DS4_M1_IO_OVERLAP=1 DS4_M1_DOWN_REDUCE=1
case "$DS4_M1_STREAM_LAYERS" in
    0) export HY4_SERVE_CHUNK="${HY4_SERVE_CHUNK:-1024}" ;;
    *) export HY4_SERVE_CHUNK="${HY4_SERVE_CHUNK:-256}" HY4V_CTX="${HY4V_CTX:-4096}" ;;
esac
export HY4_FLUSH_LAYERS="${HY4_FLUSH_LAYERS-6}"
export HY4_IDX_MM="${HY4_IDX_MM-1}"
export HY4_U8_STAGED="${HY4_U8_STAGED-64}"
export HY4_NGRAM_BATCH="${HY4_NGRAM_BATCH-1}"
export HY4_LOGITS_NEED="${HY4_LOGITS_NEED-1}"
export HY4_F32SK_BATCH="${HY4_F32SK_BATCH-1}"
export HY4_FA_VEC="${HY4_FA_VEC-8}"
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
export HY4_FOOTPRINT="${HY4_FOOTPRINT-1}"
export HY4_FA2P_GATHER="${HY4_FA2P_GATHER-1}"
export HY4_STATE_ROWS1="${HY4_STATE_ROWS1-1}"
export HY4_NGRAM_ASYNC="${HY4_NGRAM_ASYNC-1}"
export HY4_NGRAM_ROWS="${HY4_NGRAM_ROWS-1}"
export HY4_KPOOL_ROWS="${HY4_KPOOL_ROWS-1}"
export HY4_ROWSB_MIN="${HY4_ROWSB_MIN-16}"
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
export HY4_GLUE_FUSE="${HY4_GLUE_FUSE-19}"
export HY4_HEAD_SKIP="${HY4_HEAD_SKIP-1}"
cd "$D" || exit 1
exec "$D/hy4dsserve" -m "$HY4_DS4_MODEL" -p x -n 1
