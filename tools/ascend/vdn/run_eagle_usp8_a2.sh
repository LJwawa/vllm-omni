#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail

: "${VDN_MODEL:?Set VDN_MODEL to the native MiniMax-H3 checkpoint}"
: "${VDN_ADAPTER:?Set VDN_ADAPTER to the OpenVDN adapter directory or repository}"

runtime="${VDN_RUNTIME_DIR:-${PWD}/.vdn-a2-runtime}"
export ASCEND_CACHE_PATH="${ASCEND_CACHE_PATH:-${runtime}/cann}"
export ACL_OP_COMPILER_CACHE_DIR="${ACL_OP_COMPILER_CACHE_DIR:-${runtime}/acl-op}"
export ACL_OP_COMPILER_CACHE_MODE="${ACL_OP_COMPILER_CACHE_MODE:-enable}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${runtime}/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${runtime}/inductor}"
export H3_VDN_STEP_PROFILE_DIR="${H3_VDN_STEP_PROFILE_DIR:-${runtime}/step4}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export H3_OPT_ENGAGEMENT="${H3_OPT_ENGAGEMENT:-1}"
export H3_VDN_EAGLE_POOL_BACKEND="${H3_VDN_EAGLE_POOL_BACKEND:-legacy}"
mkdir -p -- "$ASCEND_CACHE_PATH" "$ACL_OP_COMPILER_CACHE_DIR" "$TRITON_CACHE_DIR" \
  "$TORCHINDUCTOR_CACHE_DIR" "$H3_VDN_STEP_PROFILE_DIR"

attention=$(python3 - <<'PY'
import json
import os

print(json.dumps({"per_role": {"minimax_h3.dit": {
    "backend": "VDNH3_ATTN",
    "vdn_npu_provider": "eagle_bsa",
    "vdn_npu_sparsity": float(os.getenv("VDN_EAGLE_SPARSITY", "0.8")),
    "vdn_npu_eagle_paged": True,
    "vdn_npu_eagle_require_paged": True,
    "vdn_npu_eagle_pack_backend": os.getenv("VDN_EAGLE_PACK_BACKEND", "torch"),
    "vdn_npu_eagle_pack_q_view": os.getenv("VDN_EAGLE_PACK_Q_VIEW", "0") == "1",
    "vdn_npu_eagle_fused_postprocess": os.getenv("VDN_EAGLE_FUSED_POSTPROCESS", "1") == "1",
    "vdn_npu_eagle_score_gather_once": os.getenv("VDN_EAGLE_SCORE_GATHER_ONCE", "0") == "1",
    "vdn_npu_eagle_mask_stats": False,
}}}))
PY
)

args=(
  vllm serve "$VDN_MODEL" --omni --trust-remote-code
  --host "${VDN_HOST:-127.0.0.1}" --port "${VDN_PORT:-19085}"
  --task-type ref2va --lora-path "$VDN_ADAPTER" --dtype bfloat16 --enforce-eager
  --num-gpus 8 --usp 8 --ring 1 --tensor-parallel-size 1
  --text-encoder-tp-size 8 --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling
  --diffusion-quantization-config '{"method":"int8","split_wide_npu":true}'
  --diffusion-offload-config '{"mode":"layer","components":["dit"]}'
  --diffusion-attention-config "$attention"
  --enable-diffusion-pipeline-profiler
)
if [[ ${1:-} == --dry-run ]]; then
  shift
  printf '%q ' "${args[@]}" "$@"
  printf '\n'
else
  exec "${args[@]}" "$@"
fi
