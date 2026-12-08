#!/bin/bash
set -eu
source /usr/local/Ascend/ascend-toolkit/set_env.sh
run=/run-h3/vdn-usp8.TQChra/lab
private="$run/K5-framework-final-tail-13011"

case "$K5_LO_POLICY" in
    uniform) overlay="$(dirname "$(realpath "$0")")/" ;;
    accepted) overlay= ;;
    *) printf 'Unexpected LO policy %s\n' "$K5_LO_POLICY" >&2; exit 2 ;;
esac
export PATH="/run-h3/vdn-usp8.TQChra/lab/results/K5-smallops-bubbles-20261208/media-probe-runtime-ubuntu2204-r2/bin:$PATH"
export PYTHONPATH="${overlay:+$overlay:}$run/runtime-init:$private/vendor:$run/K4-vdn-full-frontend-1008/model/vendor:$run/vendor:${overlay:+${overlay}../source:}$private/source:$private:$run/K5-sp8:$run:${PYTHONPATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$run/vendor/mindiesd/ops/vendors/customize_transformer:$run/vendor/mindiesd/ops/vendors/aie_ascendc:$run/vendor/mindiesd/ops/vendors/customize:$run/K4-vdn-full-frontend-1008/model/vendor/fla_npu/opp/vendors/fla_npu_transformer"
export VDN_STRICT_FP32=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VIDEO_SYNC_TIMEOUT=480
export K5_VDN_NPU_PROVIDER=eagle_bsa HCCL_NPU_SOCKET_PORT_RANGE=auto
export HCCL_OP_EXPANSION_MODE=AIV
unset HCCL_DETERMINISTIC
export MASTER_PORT=29685 OMP_NUM_THREADS=8 VDN_SP_SERIAL=0
export TRITON_CACHE_DIR="$run/cache/triton" TORCH_EXTENSIONS_DIR="$run/cache/torch-extensions" ASCEND_CACHE_PATH="$run/cache/ascend"
mkdir -p "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$ASCEND_CACHE_PATH"
cd "$run/K5-sp8"
python3 -u -c 'import vllm_omni, rsi_observe; from importlib.util import find_spec; print("K5_PINNED_SOURCE", vllm_omni.__file__, rsi_observe.__file__, find_spec("k5_formal_install").origin, flush=True)'
exec vllm-omni serve /models/MiniMax-H3 --omni --host 127.0.0.1 --port 19085 \
  --trust-remote-code --task-type ref2va --dtype bfloat16 --num-gpus 8 \
  --tensor-parallel-size 1 --usp 8 --ring 1 --text-encoder-tp-size 8 \
  --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size 8 \
  --enforce-eager --enable-diffusion-pipeline-profiler \
  --lora-path "$run/weights/vdn-minimax-h3/stage-dmd-step-250" \
  --diffusion-attention-config '{"per_role":{"minimax_h3.dit":{"backend":"VDNH3_ATTN","vdn_npu_provider":"eagle_bsa","vdn_npu_sparsity":0.8}}}'
