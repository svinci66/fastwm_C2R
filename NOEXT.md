# V3-NoExt 单机八卡训练与配对评测

检验原 V3 的 1,606 张外部图片对 Clean → Random 的影响。NoExt 关闭桌面和墙面的外部图片替换，保留 V3 的程序纹理、三维几何干扰物、阴影、光照、三视角投影及 Clean 回放掩码。训练不使用 D1 的跨任务裁剪、Geo1 辅助监督或 Random 轨迹。原图库和历史训练目录保持原样。

## CPU 容器拉取和预检

使用原共享工作目录。需要已有的 `activate.sh`、冻结模型、`runs/prepared`、V3 A 最终权重和逐回合记录、V4 归档的固定面板，以及原 RoboTwin 评测环境。训练不需要 `assets/external_bg`。RoboTwin 自带的 Random 评测资产仍需保留。

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task/repo && git pull --ff-only origin main && bash server_scripts/run_noext_8gpu.sh --preflight
```

看到 `[noext] CPU PREFLIGHT PASSED` 后即可启动八卡作业。预检核对历史 A、Qwen、Wan VAE、FastWAM、统计量、Clean 清单和数据划分，抽查每任务 12 帧共 552 个文件，检查评测面板和 A 的 1,000 条记录。CPU 阶段不调用 OpenCV 或 GPU，也不提交作业。

## 单机 8 张 H20

只需一个容器和一条启动命令。脚本内部用 torchrun 启动 8 个训练进程。

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task/repo && bash server_scripts/run_noext_8gpu.sh
```

```bash
tail -n 60 /data/share/1919650160032350208/users/sj/vlm_wam_50task/runs/v3_noext_20261225_8gpu/run.log
```

首次运行应依次看到 `[noext] NCCL PASS ranks=8 sum=36 NVLS=0`、`[noext] QA PASSED`、`external_textures_sha256=None` 和 `step 1/10350`。脚本保留容器分配的 GPU 顺序，恢复依赖并检查通信。训练前使用真实采样器跑首个全局批次，禁止调用外部图库枚举和读取函数，并核实 16 帧原图和 48 帧增强。若通信失败，检查同目录的 `nccl_*.log`。

## 训练条件和断点

- 基于 `1d9fd57` 提取独立源码快照，训练套件与 `2602f8b` 相同。用原 V3 A 权重读取配置并校验，种子 17 从零初始化 9,929,700 参数的视觉对齐头。Qwen3-VL、Wan VAE 和 FastWAM 保持冻结。只允许历史训练配置的 `external_textures_sha256` 变为 `None`。禁用外部背景和磁盘特征缓存，保留进程内 Clean 目标缓存。
- 使用 46 项 Clean 任务，2,062 条训练轨迹、24,744 帧。每任务曝光 14,400 次，其中 3,600 次原图、10,800 次程序增强。总计 662,400 次曝光，10,350 步，八卡每卡 8，全局批量 64。历史 A 为四卡每卡 16。全局采样顺序一致，卡数和归约顺序变化可能产生数值差异。
- 沿用前景加权 MSE 和 0.05 倍空间门 BCE，正类权重 2。AdamW，学习率预热至 0.0003 后余弦退火到 0.000015，EMA 衰减上限 0.999。
- 输出目录为 `runs/v3_noext_20261225_8gpu/`。第 3,450、6,900、10,350 步永久保存，另有第 50 步和每 1,035 步的滚动恢复文件。重跑同一命令会校验快照并从 `latest.json` 恢复模型、EMA 和优化器。已有最终权重时跳过训练并验证三个检查点，写入 `verified.json`。最终 EMA 位于 `training/mt_m1_50t_v3_noext/checkpoints/step_010350.pt`。
- 复用已固定版本的评测与通信工具。部分通用面板检查日志保留 `[d1]` 前缀。训练使用原版 `CleanStream` 和 `BalancedBatches`，不构建也不加载 D1 素材库。

## 自动 Random 评测

使用最终 EMA，按历史 V3 A 的任务、种子、指令和完整步限配对，策略种子为 0。每卡 3 个评测进程，共 24 个。先出 50 × 8 的预览，再复用这 400 条补足到 50 × 20。若结果缺失或损坏，按原种子重试。保留损坏文件为 `.stale.*`，未补齐时停止汇总。修复后重跑同一 GPU 命令。

| 结果文件 | 历史 A 对照 |
| --- | --- |
| `v3_vs_noext_preview_8.json` | 189 / 400 |
| `v3_vs_noext.json` | 440 / 1,000，已见 410 / 920，未见 30 / 80 |

报告分别统计 46 个已见任务和 4 个未见任务的成功、保留、新增、丢失及共同失败，并给出 20,000 次按任务重采样的配对差区间。历史 A 缺少完整首帧记录，无法验证每次物理复位逐像素相同，另列排除两个桌面边界敏感任务的结果。此处为内部配对评测，每任务 20 回合。一次重训的差值还包含训练随机性。

## 本地回归

在包含 PyTorch、PyYAML、Pillow、NumPy 和 OpenCV 的环境中执行。第一条使用仓库的 Clean 样例、完整预算采样和合成特征检查前反向与恢复。可附加 `--reference /path/to/A.pt --manifest /path/to/full_manifest.jsonl` 验证原 A 和完整采样池。第二条可附加历史 `paired.csv` 路径回放历史对照。

```bash
python -B server_scripts/noext/test_training.py
python -B server_scripts/noext/test_panel.py
```
