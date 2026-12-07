# RoboTwin 全 50 任务训练与评测 · MT-M1+ / MT-B0+

套件提供四任务封版头、四任务精确配准的 Clean 帧、50 任务训练和评测入口。服务器配好两个 Python 环境并挂载官方资产后，`./server.sh fit` 会复用已有配准轨迹、补齐其余任务并启动 DDP。全量准备需要 50 个任务的官方 Clean 数据。预训练头可以直接独立评测。

## 上传内容

| 位置 | 用途 | 大小¹ |
|---|---|---:|
| `data_prepared/` | 四任务 HDF5 原始 JPEG、精确标签、相机、关节、清洗指令、45/5 划分和质量记录 | 89.28 MiB |
| `pretrained_heads/` | 三个锁定 checkpoint、参数和 SHA-256 | 19.61 MiB |
| `data_tools/` | 全任务索引、demo_clean 控制复放、实体发现、配准及在线增强 | 46.4 KiB |
| `policy/` | M1+ / B0+ 模型、冻结编码器与 FastWAM 推理适配 | 22.8 KiB |
| `training/` | 均衡采样、在线前向、特征缓存选项和恢复校验 | 12.8 KiB |
| `evaluation/` | Clean / Random 评测、固定版本官方指令及离线逐位校验样本 | 734.4 KiB |
| `env/` | 两份 conda/pip 清单、外部文件摘要及 cuRobo 兼容补丁 | 29.5 KiB |
| `tools/` | 外部资产校验与全目录路径审计 | 5.5 KiB |
| `validation/` | 本机执行结果与全量调度检查 | 15.1 KiB |

¹ 按目录内文件的逻辑字节相加，KiB = 1,024 字节，MiB = 1,048,576 字节。根目录另有 `config.yaml`、`kit_config.py`、`train_ddp.py`、`launch_ddp.sh`、`server.sh`、文档及逐文件完整性清单。上传范围已排除 22 GB 历史特征缓存、训练输出和闭环录像。

| 权重文件 | 可训练参数 | 配方 |
|---|---:|---|
| `M1+.pt` | 1,124,088 | 单任务封版参考 |
| `MT-M1+.pt` | 1,900,096 | 四任务主模型。顶层指令融合特征与 Qwen 视觉第 6 层 merger 前特征相加，在 24×20 潜空间内按头部、左腕、右腕分别做两层 3×3 卷积细化 |
| `MT-B0+.pt` | 1,900,096 | 四任务等参对照。对齐头输入为 Wan 图像潜变量，无 Qwen 视觉语言特征 |

两种多任务模型的损失均只计算前景权重 `1+3m` 的 MSE。MT-M1+ 在线只对 Clean 目标执行 Wan VAE 前向，跳过增强图的 `z_aug`。三头均可用随包 SHA-256 独立校验。[权重清单](pretrained_heads/locked.json) · [权重 SHA-256](pretrained_heads/SHA256SUMS)

## 1. 传输与解包

从源机的 `export/` 运行。交付物已包含归档及其摘要。需要重新生成时运行前两行。将 `REMOTE`、`REMOTE_BASE` 设为自己的 SSH 登录目标和远端已有目录。

```bash
tar --sort=name --owner=0 --group=0 --numeric-owner -I 'zstd -T0 -3' -cf vlm_wam_50task_kit.tar.zst vlm_wam_50task_kit/
sha256sum vlm_wam_50task_kit.tar.zst > vlm_wam_50task_kit.tar.zst.sha256
rsync -aP vlm_wam_50task_kit.tar.zst vlm_wam_50task_kit.tar.zst.sha256 "$REMOTE:$REMOTE_BASE/"
```

在服务器上传目录执行以下命令。

```bash
sha256sum -c vlm_wam_50task_kit.tar.zst.sha256
tar --zstd -xf vlm_wam_50task_kit.tar.zst
cd vlm_wam_50task_kit
sha256sum --quiet -c RELEASE_SHA256SUMS
```

也可直接同步目录，适合增量传输，之后同样可以在套件内验证 `RELEASE_SHA256SUMS`。

```bash
rsync -aP vlm_wam_50task_kit/ "$REMOTE:$REMOTE_BASE/vlm_wam_50task_kit/"
```

## 2. 放置外部资产，配置两个环境

默认从套件同级的 `assets/` 下读取 `FastWAM/`、`RoboTwin/`、`clean/`、`Qwen3-VL-4B-Instruct/`、`robotwin_leaderboard_fastwam/`、`backbones/`。每个 Clean 任务应有原始采集、控制轨迹、种子、场景和 seen 指令。服务器可直接复用现有挂载。FastWAM 源码与 RoboTwin 物理工作树版本、权重名、大小、完整 SHA-256 和按需 rsync 命令见[外部资产清单](EXTERNAL_ASSETS.md)。

以下命令从套件根目录执行。两个环境沿用封版的 Transformers 版本，运行时每个使用 Qwen 的 rank 通过本机管道调用独立的 Qwen 解释器。需要支持 BF16 的 NVIDIA GPU、匹配 CUDA 12.8 的驱动和可用的 NCCL。仿真还需要 NVIDIA Vulkan 渲染，编译 cuRobo 需要匹配的 nvcc 与 C++ 编译器。

```bash
conda env create -f env/policy-qwen.yml
conda env create -f env/fastwam-robotwin.yml
conda activate vlm-wam-robotwin
export VLM_WAM_FASTWAM_PYTHON="$(command -v python)"
export VLM_WAM_QWEN_PYTHON="$(conda run -n vlm-wam-qwen python -c 'import sys; print(sys.executable)')"
export CONFIG_PYTHON="$VLM_WAM_FASTWAM_PYTHON"
```

`config.yaml` 是统一默认配置。已有挂载可用 `VLM_WAM_<大写配置键>` 覆盖，也可设置 `export VLM_WAM_CONFIG="$PWD/../site.yaml"`，或传入 `--config FILE`。站点 YAML 只写要修改的键，其相对路径从站点文件所在目录计算。继承的路径从套件根目录计算。下面是放在套件同级的 `site.yaml` 示例。

```yaml
paths:
  clean_data_root: assets/clean
  robotwin_root: assets/RoboTwin
  fastwam_root: assets/FastWAM
  qwen_dir: assets/Qwen3-VL-4B-Instruct
  fastwam_checkpoint: assets/robotwin_leaderboard_fastwam/step_136320.pt
  dataset_stats: assets/robotwin_leaderboard_fastwam/dataset_stats.json
  backbone_root: assets/backbones
  prepared_dir: runs/prepared
  output_dir: runs
```

在新服务器安装随 RoboTwin 工作树提供的 cuRobo，并重新绑定已解包的机器人资产。以下示例使用已配置的 RoboTwin 路径。若使用现成且版本匹配的仿真环境，仅在搬迁工作树后执行最后一行。

```bash
ROBOTWIN_ROOT="$(python -c 'from kit_config import load_config; print(load_config()["paths"]["robotwin_root"])')"
CUROBO_ROOT="$ROBOTWIN_ROOT/envs/curobo"
if git -C "$CUROBO_ROOT" apply --check "$PWD/env/curobo-warp.patch" 2>/dev/null; then
  git -C "$CUROBO_ROOT" apply "$PWD/env/curobo-warp.patch"
fi
if [[ ! -e "$CUROBO_ROOT/.git" ]]; then
  export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO=0.0.post1.dev1
fi
python -m pip install --no-build-isolation -e "$CUROBO_ROOT"
(cd "$ROBOTWIN_ROOT" && python script/update_embodiment_config_path.py)
```

如果渲染节点的 OIDN 2.5.1 位于独立目录，设置 `ROBOTWIN_OIDN_DIR` 指向同时含 `libOpenImageDenoise_core.so.2.5.1` 和 `libOpenImageDenoise.so.2.5.1` 的目录；按节点配置选用 NVIDIA Vulkan ICD。

将随包原始四任务归档复制到可写的数据准备目录，后续补齐 50 任务时仍可单独校验发布包。第一次运行以下命令。

```bash
export VLM_WAM_PREPARED_DIR="$(python -c 'from kit_config import load_config; print(load_config()["paths"]["output_dir"] / "prepared")')"
mkdir -p "$VLM_WAM_PREPARED_DIR"
rsync -a --ignore-existing data_prepared/ "$VLM_WAM_PREPARED_DIR/"
./server.sh check --scope inference
./server.sh index --require-all
```

## 3. 一键训练、续训与扩容

单机 8 卡，在上一步已配置的 shell 中执行。首次运行从 seed 17 初始化、复用已登记的四任务轨迹，准备其余轨迹后进入训练。已有完整 prepared 数据时直接执行 `./launch_ddp.sh` 可省略复放入口。

```bash
NPROC_PER_NODE=8 ./server.sh fit --mode M1+
```

默认每任务 5,760 次曝光，50 任务总计 288,000 次。每任务恰有 1,440 次恒等和 4,320 次程序化纹理、贴片或光照增强，训练监督始终来自同一时刻的 Clean；训练管线使用 0 帧 RoboTwin Random 数据。全局 batch 32 自动跑 9,000 步，改为 64 自动跑 4,500 步。AdamW 学习率从 2e-4 经余弦退火至 2e-5，warmup 占 5%，默认每 250 步保存头及优化器。均衡采样及恢复进度以全局曝光序号为准。

以下命令各自代表独立用法。训练 `--mode M1+` 和 `--mode B0+` 均创建多任务头。需要从四任务权重继续训练时显式加 `--init_head`；断点续训使用同一 run 名、数据及超参。

```bash
NPROC_PER_NODE=8 ./launch_ddp.sh --mode M1+ --resume
NPROC_PER_NODE=8 ./launch_ddp.sh --mode B0+ --global_batch 64
NPROC_PER_NODE=8 ./launch_ddp.sh --mode M1+ --init_head 'pretrained_heads/MT-M1+.pt' --run_name mt_m1_warm
NPROC_PER_NODE=8 ./launch_ddp.sh --mode M1+ --refiner_channels 96 --ff_widths 1536 1536 --run_name mt_m1_wide
```

默认在线冻结编码，按样本流式增强。需要缓存时可加 `--feature_cache_dir "$SCRATCH/frozen_features"`。可选 `--external_bg_dir "$TEXTURE_ROOT"` 接受 DTD、COCO 等独立自然图库，按种子选择背景并保留前景；默认无此依赖。每任务实体白名单、配准质量门和数据准备命令见 [Clean 数据说明](data_tools/README.md)。

多节点先在一个节点执行一次 `./server.sh prepare`，然后在所有节点分别执行下列命令。调度器应为每个节点提供不同的 `NODE_RANK`，并提供相同的 `MASTER_ADDR`、`MASTER_PORT`。所有 rank 应能访问相同的 prepared 数据、底座、配置与训练输出目录。

```bash
NNODES=2 NODE_RANK="$NODE_RANK" MASTER_ADDR="$MASTER_ADDR" MASTER_PORT="${MASTER_PORT:-29500}" NPROC_PER_NODE=8 ./launch_ddp.sh --mode M1+
```

## 4. Clean / Random 闭环评测

先列出 50 个任务 × 2 个域的计划。评测默认每个任务每域使用 100 个专家可解种子。Clean 使用官方 seen，Random 使用官方 unseen 和仿真随机化资产。相同种子面板可供多个头配对复用。冻结动作底座为 step 136320，每次预测 32×14 动作，执行 24 步后重新规划，去噪 10 步。

```bash
./server.sh evaluate --list
# 四任务锁定头
./server.sh evaluate --mode MT-M1+ --tasks all --domains clean random --episodes 100
# 50 任务新头。此路径对应默认输出目录和 batch 32
./server.sh evaluate --mode MT-M1+ --head-checkpoint '../runs/training/M1+/checkpoints/step_009000.pt'
```

等参对照使用 `--mode MT-B0+`。多卡评测可按任务与域分片。以下示例评测 50 任务新头，失败的分片可单独重跑，已完成的种子保留。汇总会分别给出 Clean / Random 的任务宏平均和按回合合并成功率。

```bash
(
  set -e
  args=(--mode MT-M1+ --head-checkpoint '../runs/training/M1+/checkpoints/step_009000.pt' --episodes 100)
  pids=()
  for gpu in {0..7}; do
    CUDA_VISIBLE_DEVICES="$gpu" ./server.sh evaluate "${args[@]}" --num-shards 8 --shard-index "$gpu" &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  test "$failed" -eq 0
  ./server.sh evaluate "${args[@]}" --summarize
)
```

## 5. 已执行的本地校验与复验命令

| 校验 | 本机结果 |
|---|---|
| 四任务归档 | 200 集均有原 45/5 划分。199 集通过配准，训练 2,148 个三视角时刻、留出 240 个，逐帧 RGB、指令和 24×20 掩码均与封版记录一致。place_can_basket 训练集 episode 42 原边界 MAE 为 25.9，门限 18，其拒绝记录保留。归档逐集去重后共 11,223 条候选指令。 |
| 七任务解析与复放 | 7 任务、350 集、35,000 条官方 seen 输入全部解析，每集至少保留 42 个候选。另对 open_laptop 的第 0 集复放一次已归档专家控制，12 个时刻三视角掩码逐位一致，相机内外参及关节误差均为 0。 |
| 原实验离线一致性 | RTX 5090 上对 adjust_bottle 留出样本 e009/f000 在线跑冻结 Qwen、MT-M1+ 与 FastWAM。23,040 个 BF16 潜变量元素逐位一致；32×14 个 FP32 动作的字节摘要命中原实验会话。历史会话留存了动作摘要，未留存该样本的 MT 潜变量；随包潜变量参考由未改动的原实现、锁定权重及归档 BF16 顶层/浅层特征独立重建。 |
| DDP 训练与恢复 | 单卡 torchrun 执行 5 步，重启后从模型及 AdamW 第 5 步恢复，完成第 10 步。40 次在线 Qwen + 40 次 Clean VAE，增强图 VAE 前向 0 次。仅 1,900,096 参数的头收到梯度，GPU 逐步采样最高 12.26 GiB。 |
| 评测与可移植性 | 50×2 评测配置解析，85 条历史评测指令一致。扫描全目录与序列化成员中的机器路径和排除项。随包有检查工具、完整文件摘要以及原始验证报告。 |

本机执行范围为离线推理、短训练和一条专家轨迹复放。50 任务长训练、多卡 NCCL 通信和策略闭环成功率需在服务器运行；两份环境清单按实测环境导出，本次使用已有环境完成验证，未在空机重装。

[逐位结果](evaluation/bitwise_report.json) · [原参考来源](evaluation/fixture/reference.json) · [DDP 结果](validation/ddp_smoke.json) · [B0+ 与 Wan 参考对齐](validation/wan_b0_parity.json) · [评测计划](validation/evaluation_plan.json) · [七任务指令](validation/seven_clean_tasks.json) · [配准与数据](validation/packed_clean_archive.json) · [自然背景替换](validation/optional_background.json) · [路径审计](validation/portability.json)

服务器可在准备其他 46 个任务前使用随包数据复验。以下命令在已激活的 FastWAM/RoboTwin 环境中执行，独立运行目录由 `run_name` 指定；重复整组冒烟时选用新的 run 名。

```bash
python -B -m evaluation.verify_bitwise
python -B tools/audit_kit.py
(
  export VLM_WAM_PREPARED_DIR="$PWD/data_prepared" NPROC_PER_NODE=1
  args=(--mode M1+ --expected_tasks 4 --global_batch 4 --steps 10 --checkpoint_every 5 --run_name ddp_smoke_10)
  ./launch_ddp.sh "${args[@]}" --stop_after_step 5 &&
  ./launch_ddp.sh "${args[@]}" --resume &&
  python -B -m training.verify_smoke --run_name ddp_smoke_10
)
```
