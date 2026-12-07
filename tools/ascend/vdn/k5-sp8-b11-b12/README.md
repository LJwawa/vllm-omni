# K5 SP8 B11–B12 预取复现指南

本包固定正式请求系列 #111。八个 rank 都保留 B11、B12 的原生 H2D 路径，实验组为这两个 Block 单独分配 CPU 提交线程和 NPU 拷贝流，避免被前序权重提交占住队列。B11、B12 是 DiT 内部从 0 开始编号的两个 Block。B26 固定使用已有的 rank6/rank7 策略。SP8（Ulysses 8、Ring 1、TP 1）、W8A8、50 Block LO、AIV 通信、全量线性注意力前端和读出融合沿用既有配置。

## 环境

在已部署 K5 SP8 的 Ascend 主机上运行。复现使用既有的 K5 lab root 和已验收的基础 overlay。模型、量化权重、参考输入、锁页拷贝探针和前端二进制由该环境提供。发布包内的 `release-manifest.json` 记录依赖 SHA-256。容器里的模型路径为 `/models/MiniMax-H3`，量化权重使用 lab 下的 `weights/vdn-minimax-h3/stage-dmd-step-250`。

| 项目 | 固定值 |
| --- | --- |
| 容器 | `h3-nightly-prs-my3o0O` |
| 镜像 | `quay.io/ascend/vllm-omni@sha256:2e9bb04c35f590c849234e44b0d6fff09a95cdef87578b04d9bf80232bb122f5` |
| 本地镜像 ID | `sha256:479d92f182a9232c4d1e0dfc9b5690c4220e58dc41e7879a37b0a6d75965b592` |
| 请求 | K5 Ref2VA，1344×768，24 fps，8 步，seed 1000，flow shift 12 |
| 采集 | 正式 `/v1/videos/sync` 请求，去噪第 4 步（数组下标 3），全量 profiling 仅 rank0 |
| 资源 | 八卡 AICore 利用率均为 0，每卡至少 40 GiB 可用显存，19085 和 29685 端口可用 |

## 安装与采集

从本目录执行。运行前用 `docker inspect` 核对容器镜像 ID 和 lab 挂载。脚本所用的宿主机路径与容器路径分别在 `run.sh` 中固化。

```bash
package="$(pwd -P)"
lab="$(sed -n 's/^private=\(.*\)\/[^/]*$/\1/p' "$package/overlay/run.sh")"
overlay=K5-framework-formal-b11-b12-dedicated-lane-tools-01
docker inspect --format '{{.Image}} {{json .Mounts}}' h3-nightly-prs-my3o0O
python3 "$package/prepare_overlay.py" --lab-root "$lab" --install

cd "$lab"
run=K5-formal-api-step4-211
test ! -e "results/$run"
bash "$overlay/run.sh" "$run"
bash "$overlay/archive-series.sh" "$run"
bash "$overlay/archive-joint.sh" "$PWD/results/$run" "$PWD/$overlay"
```

`211` 是示例，复跑时用未使用的数字。脚本执行预热、冻结输入的第 4 步回放以及 OFF → ON → ON → OFF 的正式采集。OFF 和 ON 的区别是 B11、B12 是否分配专用提交线程和拷贝流。正式样本位于 `results/${run}1` 至 `results/${run}4`。每个样本保存 8 rank 的轻量时间戳和 rank0 的完整 profiling。用 `resources-*.txt` 核对资源干扰。需要复验同窗性能时，还应比对本轮运行前、请求中和运行后的共享库指纹。

## 导入 MindStudio Insight

从 ON 样本目录（例如 `results/${run}2`）同时回拷 `rank0-insight.tar.gz` 和 `rank0-insight.tar.gz.sha256` 到新的本地目录。使用 Python 3.12 或更新版本校验归档、逐文件哈希和采集范围。

```powershell
python .\verify_formal_insight.py D:\k5-profile\rank0-insight.tar.gz
```

将脚本输出的 `trace_directory`（`step4-traces/rank0/*_ascend_pt`）导入 MindStudio Insight。第 4 步的时间轴标记为 `VDN_RSI_DiT_step_4`。B12 帧统计通信可搜索 `hcom_allReduce__327_56_1`，并与同一 Block 的 `MEMCPY_ASYNC` 和 `EVENT_WAIT` 对齐。

## #111 验收读数

| 指标 | OFF | ON |
| --- | --- | --- |
| B11 八卡提交排队 P95 | 107.164 ms | 0.295 ms |
| B12 八卡提交排队 P95 | 43.546 ms | 0.496 ms |
| B11 AllReduce，两个正式样本 | 7.300 / 10.540 ms | 1.629 / 1.475 ms |
| B12 AllReduce，两个正式样本 | 22.815 / 6.367 ms | 2.257 / 2.289 ms |
| 第 4 步整步，两个正式样本 | 4.082 / 3.492 s | 3.411 / 3.744 s |

B12 的 ON 样本中，rank0 活跃搬运分别为 19.041 和 19.085 ms，最大搬运间隙均为 0.160 µs。冻结输入第 4 步的 128 项音视频预测逐位一致。两对整步对照一快一慢，端到端生成文件的哈希在同组内也有变化。
