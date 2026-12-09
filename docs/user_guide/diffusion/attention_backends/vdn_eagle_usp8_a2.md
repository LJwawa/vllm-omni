# 在 Ascend A2 复现 VDN USP8 与 Eagle BSA

本配方使用原生 MiniMax-H3 Ref2VA 权重和 OpenVDN 八步 adapter。DiT
使用 **USP8、Ring1、TP1、BF16 激活、在线 W8A8、DiT 逐层卸载**。Attention
使用 **VDNH3_ATTN → Eagle BSA → shared paged KV**，默认块稀疏率为
**0.8**。global query 仍保留全部合法 key。配置了 dense query anchor
的首尾帧各使用一次 FlashAttention。

K5 SP8 文档的样本通过 lab overlay 使用 Laser、预制量化权重和专用
预取槽。此配方从 fork 的常规包入口执行，沿用 K5 的 Ulysses 张量布局，
在线融合 adapter、量化投影，将 DiT block 的 INT8 权重和尺度保留在 CPU。
`weight_nz` 在每层预取时把合规权重上传为 ND，再在拷贝流上转换为
`FRACTAL_NZ`。计算流等待预取和转换完成，随后普通投影走
`aclnnQuantMatmulWeightNz`。AdaLN 继续用 ND，超宽投影按不超过
32,768 的输出宽度分块。

`qbmm_swiglu` 设置 DiT AttentionSpec 的 `vdn_npu_eagle_qbmm_swiglu=true`。
未配置时默认关闭。它让 TP1 下无 bias 的 FC1 调用 MindIE-SD 的 Eagle
QBMM+SwiGLU。单开时消费 ND，和 `weight_nz` 同开时消费 NZ。融合
FC1 在 CPU 端保留逻辑形状 `[N,K]`，调用时向当前 MindIE-SD 插件传
`transpose_x2=True`。输入激活动态量化和 FC2 仍分别执行。

## 环境与启动

- 用单机八张 **Ascend 910B4**。先用 `npu-smi info` 核对卡型、空闲
  HBM 和其他进程。为 TP1 下每个 rank 的独立 CPU 权重和 pinned buffer
  预留主机内存。
- 在兼容的 Ascend vLLM-Omni 镜像中使用本分支，沿用镜像匹配的
  CANN、`torch_npu` 和 Triton Ascend。在启动 shell 中加载 CANN
  与自定义 OPP 环境。安装 [MindIE-SD PR #930](https://gitcode.com/Ascend/MindIE-SD/pull/930)
  的 NPU 插件和同版本 Eagle OPP，以及 [FLA-NPU PR #1394](https://github.com/flashserve/flash-linear-attention-npu/pull/1394)
  的 VDN 前端和算子包。K5 SP8 已验收的镜像信息见仓库
  `tools/ascend/vdn/k5-sp8-framework/README.md`。
- 在当前镜像内从 fork 安装本分支，确认 `vllm_omni` 的导入路径和
  `git rev-parse HEAD` 一致。准备已安装的 `ffmpeg` 和 `ffprobe`。

```bash
git clone -b codex/vdn-ascend-ref2va https://github.com/LJwawa/vllm-omni.git
cd vllm-omni
python -m pip install --no-build-isolation --no-deps -e .
python -c 'import vllm_omni; print(vllm_omni.__file__)'
python - <<'PY'
import torch
import torch_npu
from mindiesd.layers import _custom_ops

assert torch.npu.device_count() == 8
assert all("910B4" in torch.npu.get_device_name(i).upper() for i in range(8))
for name in ("eagle_block_sparse_attention_paged", "eagle_quant_batch_matmul_swiglu"):
    op = getattr(torch.ops.mindiesd, name).default
    assert torch._C._dispatch_has_kernel_for_dispatch_key(op.name(), "PrivateUse1")
from fla_npu.ops.vdn import vdn_forward_from_features
PY
```

匹配的 Eagle OPP 还需要通过实机调用验证。启动脚本先创建 CANN、ACL
算子编译、Triton、Inductor 和 step-4 trace 目录，再执行服务。
已有环境变量路径会被保留。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VDN_MODEL=/models/MiniMax-H3
export VDN_ADAPTER=/models/OpenVDN/vdn-minimax-h3/stage-dmd-step-250
export VDN_RUNTIME_DIR=/data/vdn-eagle-usp8/runtime
bash tools/ascend/vdn/run_eagle_usp8_a2.sh --dry-run
bash tools/ascend/vdn/run_eagle_usp8_a2.sh 2>&1 | tee "$VDN_RUNTIME_DIR/server.log"
```

## 开关

| 目的 | 配方默认 | 对照方式 |
| --- | --- | --- |
| DiT 序列切分 | `--usp 8 --ring 1 --tensor-parallel-size 1` | 单独用原 BF16 TP8 配方跑对照 |
| W8A8 特性 | `VLLM_OMNI_MINIMAX_H3_ACCELERATION_FEATURES=weight_nz,qbmm_swiglu` | 单设任一项做对照，设为空则两项都关闭 |
| DiT 权重 | `--diffusion-offload-config '{"mode":"layer","components":["dit"]}'` | `VLLM_OMNI_MINIMAX_H3_WEIGHT_NZ_MODE=cast` 在每层预取时完成 NZ 转换 |
| RF 0.8 | `VDN_EAGLE_SPARSITY=0.8` | `0.0` 走 exact window，用于验证页表和复用 |
| Paged 与 global 路由 | `vdn_npu_eagle_paged=true` 和 `vdn_npu_eagle_require_paged=true` | 严格模式遇到缺算子或超预算会报错 |
| Pack | `VDN_EAGLE_PACK_BACKEND=triton` | 用 `torch` 对照，也可比较 `torch_npsd`、`triton_page`。 `VDN_EAGLE_PACK_Q_VIEW=1` 仅命中连续 Q |
| Pool | `H3_VDN_EAGLE_POOL_BACKEND=legacy` | `head` 启用 head-contiguous NPSD Pool |
| Paged BSA 后处理 | `H3_VDN_EAGLE_POSTPROCESS=gather` | 依次 Gather 稀疏结果、写回两端 FA、乘 gate。设为 `triton` 使用 Triton 后处理 |
| Attention gate | `VDN_EAGLE_FUSED_POSTPROCESS=1` | `0` 在 attention 后单独应用 gate |
| GroupedScore | `H3_VDN_EAGLE_RF_GROUPED_SCORE=1` | `0` 用 Torch 对照 |
| Select | `H3_VDN_EAGLE_RF_SELECT=1` | `0` 用 Torch 对照 |
| Grouped Score gather | `VDN_EAGLE_SCORE_GATHER_ONCE=0` | GroupedScore 走 Torch 时，`1` 预聚合各组的 K pool gather |
| 调用计数 | `H3_OPT_ENGAGEMENT=1` | rank 0 按 denoise pass 打印 JSON |

修改以上进程环境后重启服务，每次只切一个开关。Score 使用 Triton 打包和
批量矩阵乘，Select 仍会分组调用 Softmax 和 TopK。rank 0 的 engagement
日志中，`triton_score` 和 `triton_select` 记录实际进入这两个分支的次数。
默认 Pool 使用既有 kernel，先完成正确性验收，再用 `head` 测设备耗时和 mask 一致性。

## 两次预热与第三次 step-4 profiling

最可比的输入来自 K5 案例的原始提示词、请求参数和参考媒体。下面
按该案例的 1344×768、124 帧、24 fps、8 步、seed 1000 发请求。
`EXTRA_PARAMS_FILE` 是该案例 `extra_params` 的 JSON 对象，包含
`task: ref2va`。保持四张图的顺序与原案一致。

```bash
export CASE_DIR=/data/k5-case
export EXTRA_PARAMS_FILE="$CASE_DIR/extra_params.json"
export VDN_RUNTIME_DIR=/data/vdn-eagle-usp8/runtime
profile_dir="${H3_VDN_STEP_PROFILE_DIR:-$VDN_RUNTIME_DIR/step4}"
submit_case() {
  curl --fail-with-body --silent --show-error \
    --write-out 'HTTP %{http_code}\n' \
    "http://127.0.0.1:${VDN_PORT:-19085}/v1/videos/sync" \
    --form-string "prompt=$(cat "$CASE_DIR/prompt.txt")" \
    --form-string "extra_params=$(cat "$EXTRA_PARAMS_FILE")" \
    -F width=1344 -F height=768 -F num_frames=124 -F fps=24 \
    -F num_inference_steps=8 -F seed=1000 -F flow_shift=12 \
    -F "input_references=@$CASE_DIR/refs/astronaut.png" \
    -F "input_references=@$CASE_DIR/refs/coffee.png" \
    -F "input_references=@$CASE_DIR/refs/rocket.jpg" \
    -F "input_references=@$CASE_DIR/refs/camera.png" -o "$1"
}
submit_case "$VDN_RUNTIME_DIR/warmup-1.mp4"
submit_case "$VDN_RUNTIME_DIR/warmup-2.mp4"
touch "$profile_dir/step4.request"
submit_case "$VDN_RUNTIME_DIR/profile.mp4"
ffprobe -v error -count_frames \
  -show_entries stream=codec_type,width,height,nb_read_frames,r_frame_rate \
  -of json "$VDN_RUNTIME_DIR/profile.mp4"
find "$profile_dir" -type d -name '*_ascend_pt'
```

rank 0 消费一次本地 `step4.request`，只采集该请求的第 4 个 Euler
去噪步。将输出的 `*_ascend_pt` 目录交给 TorchNPU profiler 导出后，
在 MindStudio Insight 查看 `kernel_details.csv` 和 `trace_view.json`。

```bash
PROFILE_TRACE=/path/to/rank0_ascend_pt python - <<'PY'
import os
from torch_npu.profiler import profiler

profiler.analyse(os.environ["PROFILE_TRACE"])
PY
```

验收三个请求均为 HTTP 200，并用 `ffprobe` 确认视频分辨率、帧数、
帧率和音频流。日志应显示 VDN adapter 已融合，`H3_WEIGHT_NZ_ENABLED`
和 `H3_WEIGHT_NZ_ACTUAL ... format=29`。8 步 50 层的完整 denoise pass
应记录 `qbmm_swiglu_fused=400`、`paged_fallback=0` 和
`per_window_bsa=0`。在 trace 的代表层核对一次 paged Eagle、两次 Q
长度等于单帧的 FA、Pack、Pool、Score、Select 和 Gather 后处理。
在拷贝流上核对权重 TransData，在计算流上核对普通 QBMM 和 FC1 SwiGLU
的 WeightNz 调用。开启 Pool 或 pack 新路径时，用相同输入和稀疏率检查 mask
和输出，再记录设备耗时。八卡 HCCL、NPU kernel 及完整媒体验收需在
目标 A2 环境运行。
