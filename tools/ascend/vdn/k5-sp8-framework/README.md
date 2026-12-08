# MiniMax H3 VDN K5 SP8 复现指南

本目录的运行时源码取自正式样本 `130483`。八卡采用 Ulysses 8、Ring 1、TP 1、W8A8 和 AIV 通信，DiT 的 50 层共用 NUMA 原生优先的预取策略。FFN1、QKV、FFN2 和输出投影在 CPU 侧准备 FRACTAL_NZ 权重。运行时复用 SP8 交换后的 QKV，使用三个设备权重槽并缓存槽内视图。

## 环境

- 镜像 `quay.io/ascend/vllm-omni@sha256:2e9bb04c35f590c849234e44b0d6fff09a95cdef87578b04d9bf80232bb122f5`，本地镜像 ID `sha256:479d92f182a9232c4d1e0dfc9b5690c4220e58dc41e7879a37b0a6d75965b592`。
- 使用已验收的 `K5-framework-final-tail-13011` lab 基础环境。模型挂载到 `/models/MiniMax-H3`，lab 提供 `weights/vdn-minimax-h3/stage-dmd-step-250`、已烘焙的 DiT/W8A8 权重、Laser Attention、FLA-NPU 和 CANN 运行库。基础环境的布局见 [#111 复现指南](../k5-sp8-b11-b12/README.md)。
- 启动前确认八卡 AICore 利用率为 0，且每卡空闲显存覆盖同输入的实测峰值及余量。`130483` 的预检阈值是每卡 40 GiB。API 和 HCCL 端口分别为 19085 和 29685。采集运行前、中、后的资源状态及外部进程变化，同窗对照核对算子库指纹。

## 应用源码

在宿主机执行以下命令。将发布目录叠加到 lab 内新建的 overlay。模型包从 #13011 的 `source` 继承，既有版本留在原目录。

```bash
package=/path/to/checkout/tools/ascend/vdn/k5-sp8-framework
lab=/path/to/k5-lab
variant=K5-framework-release-packed-qkv-slots-views-20261208
overlay="$lab/$variant"
mkdir "$overlay"
cp -a "$lab/K5-framework-final-tail-13011/source" "$overlay/"
cp -a "$package/$variant/." "$overlay/"
```

在容器内沿用 #13011 的 CANN、OPP、Laser Attention 和模型权重环境，将下列设置叠加到原服务配置。`lab` 在此处使用容器里的实际挂载路径。`k5_formal_install.py` 是服务加载模型时导入的 hook，负责挂载 W8A8 预取和槽复用。

```bash
lab=/path/to/mounted-k5-lab
overlay="$lab/K5-framework-release-packed-qkv-slots-views-20261208"
base="$lab/K5-framework-final-tail-13011"
export PYTHONPATH="$overlay:$lab/runtime-init:$base/vendor:$lab/K4-vdn-full-frontend-1008/model/vendor:$lab/vendor:$overlay/source:$base/source:$base:$lab/K5-sp8:$lab:${PYTHONPATH:-}"
export K5_LO_POLICY=uniform K5_CACHE_PLACEMENT=all K5_NUMA_CACHE_POLICY=native_preferred
export K5_LO_SLOTS=3 K5_CACHE_LO_VIEWS=1 K5_REUSE_SPLIT_QKV=1
export K5_HOST_PACKED_PROJECTIONS=ffn1,qkv,ffn2,out
export K5_STATIC_VDN_BOUNDS=1 K5_COALESCE_LASER_GUARDS=1 K5_LINEAR_PREP_WHILE_GUARD=0
export VDN_STRICT_FP32=1 VDN_SP_SERIAL=0 MINDIE_SD_FA_TYPE=ascend_laser_attention HCCL_OP_EXPANSION_MODE=AIV
unset HCCL_DETERMINISTIC
python3 -c 'from importlib.util import find_spec; print(find_spec("k5_formal_install").origin); print(find_spec("vllm_omni").origin)'
```

确认两个入口均指向新 overlay。服务启动设置为 `ref2va`、BF16、八卡、`--usp 8 --ring 1 --tensor-parallel-size 1`、文本编码 TP8、VAE tile 并行度 8，使用 `VDNH3_ATTN` 的 `laser` provider 并开启 `--enable-diffusion-pipeline-profiler`。

## 复现 130483

1. 用已有 lab 的 `prompt.txt`、`contract.json` 和 `refs/` 提交 `/v1/videos/sync`。历史请求为 1344×768、124 帧、24 fps、8 步、seed 1000 和 flow shift 12。依次提交 `astronaut.png`、`coffee.png`、`rocket.jpg`、`camera.png` 四张参考图，`extra_params` 沿用 `contract.json`。先预热一次，再提交同一正式请求。
2. 通过 #13011 基础环境的 `K5_CAPTURE_CONTROL` 传入本轮独立的结果编号 `attempt` 和样本标签 `label`，设置 `laser_variant` 为 `FULL`。预热使用 `profile: false`，正式请求使用 `profile: true`。沿用历史请求控制的 `midblock_native_prefetch`、`mid_tail_copy_lane`、`head_native_h2d`、`carry_first_weight`、`residual_copy`、`late_shared_lane` 均为 `1`，`verify_joint` 为 `false`。采集点是 rank0 的去噪第 4 步，代码下标为 3。
3. 核对 HTTP 200、输出音视频和八卡步耗时。完整请求取预热后的 HTTP 耗时，单步取同一步八卡中的最大值。用 `torch_npu.profiler.profiler.analyse` 导出 `step4-traces/rank0/*_ascend_pt`，核对 `ASCEND_PROFILER_OUTPUT` 下的 `ascend_pytorch_profiler_0.db`、`trace_view.json` 和 `kernel_details.csv`，再把整个 `*_ascend_pt` 目录导入 MindStudio Insight。

| 对照 | 完整请求 | 第 4 步八卡最大耗时 | 八卡 H2D 跨度 P95 | rank0 帧统计 AllReduce 最大值 |
| --- | ---: | ---: | ---: | ---: |
| 130481 → 130482 | 31.918 → 28.764 s | 3.121 → 2.658 s | 82.057 → 24.778 ms | 39.220 → 2.416 ms |
| 130484 → 130483 | 31.694 → 28.125 s | 3.093 → 2.632 s | 80.985 → 23.513 ms | 53.777 → 3.061 ms |

冻结输入重放 `130421` / `130422` 的八卡八步音视频预测共 128 份，全部逐位一致。表中耗时对应上述 124 帧请求。

## 10 秒 Ref2VA 回归

使用 `window-scene-ref2va-10s-1344x768-20261208.zip` 的原始提示词和两份参考媒体，保持媒体顺序。ZIP 的 SHA-256 为 `cf545a54e81e890c89c68994029ebf4a8c2b686ad229ef5c4aa719398f01adc0`。

沿用上述预取、NZ 排布、槽复用及 QKV 复用设置，由 lab 的通用请求路径启用 runtime AdaLN 和通用前端回退，并使用实测通过的 FFmpeg 和 ffprobe 4.4.2。请求为 1344×768、24 fps、8 步，输出校验为 243 帧（10.125 秒）。单独记录该用例的预热、正式 HTTP 时间和八卡第 4 步时间。
