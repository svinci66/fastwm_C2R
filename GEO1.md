# V3-Geo1 单机八卡训练与配对评测

沿用原版 V3 A 的初始化、数据顺序、46 项 Clean 任务和 10,350 步预算。训练时加入物体和机器人边界方向监督。推理仍使用原 V3 视觉头。

## CPU 容器

更新已有仓库，使用共享盘上已经配置的 `activate.sh` 做预检。

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task/repo && git pull --ff-only origin main && bash server_scripts/run_geo1_8gpu.sh --preflight
```

看到 `CPU PREFLIGHT PASSED` 表示已核验原 V3 权重、训练清单、抽样帧以及原先评测使用的面板、语言与逐项结果。参考应为 189/400 和 440/1,000。预检只读清单和数据文件，不加载 OpenCV 或图形库，不占用 GPU，不提交或停止其他任务。若共享环境还没有 `activate.sh`，先在仓库中运行 `python3 server_scripts/bootstrap_container.py`。

## 单机八张 H20

在同一台机器的一个 GPU 容器内执行以下命令。程序会恢复系统依赖、检查八卡通信、拟合几何读出器、训练视觉头，并自动评测最后一步的 EMA。

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task/repo && bash server_scripts/run_geo1_8gpu.sh
```

同一命令可续跑。八卡任务在 `runs/v3_geometry_20261223_8gpu/` 生成独立的脚本、源码、读出器、权重和评测结果。源码从仓库中已有的 `2602f8b` 生成，校验后只在副本内改动训练目标。原 V3 A、V4 的固定面板、既有评测和旧随机性实验目录都需要保留。

训练前默认设置 `NCCL_NVLS_ENABLE=0`，保留普通 P2P 通信。八个进程会检查每张卡的 CUDA 运算、NCCL 初始化、浮点及整数求和，预期输出 `[geo1] NCCL PASS ranks=8 sum=36 NVLS=0`。失败时训练不会启动，详细日志在八卡目录的 `nccl_*.log`。若仍报 CUDA 802，优先更换节点或联系平台检查驱动、Fabric Manager 和 NVSwitch。已有最终权重、仅续跑评测时跳过 NCCL 测试。

- 用每项任务的 64 个训练帧拟合几何读出器，另选两个训练轨迹中的 8 帧检查。两类方向误差都要低于固定位置基线，之后冻结读出器。此阶段只使用第 0 张卡。
- 正式训练使用八卡 DDP，种子 17，全局批量 64，每卡 8。相邻两个进程共享 16 个样本的物体与机器人边缘计数，保持四卡版的几何损失归一化。原有前景均方误差、门控交叉熵和 EMA 保持不变。方向损失系数为 0.039。训练日志中的 `geo` 为未加权的方向损失。
- 永久保存第 3,450、6,900、10,350 步。另有滚动恢复文件。最后的 EMA 在 `training/mt_m1_50t_v3_geo1/checkpoints/step_010350.pt`。
- 保持完整步限，每卡三个评测进程，八卡共 24 个分片。先跑 50×8，复用首批结果补到 50×20。即使分片进程都已成功退出，也会逐个检查结果文件。缺失回合按原初态重试一次，若仍不完整，保留已完成结果并停止该批汇总。
- `v3_vs_geo1_preview_8.json` 和 `v3_vs_geo1.json` 分别给出预览与完整报告，包含原成功保留、新增、丢失、按任务重采样的净增区间和 46 项已见、4 项未见的分组结果。

## 查看进度

```bash
tail -n 40 /data/share/1919650160032350208/users/sj/vlm_wam_50task/runs/v3_geometry_20261223_8gpu/run.log
```

## 原四卡任务

若需续跑四卡任务，用同一仓库中的 `bash server_scripts/run_geo1_4gpu.sh`，运行目录仍为 `runs/v3_geometry_20261223/`。旧版已拟合任务会保留原快照和读出器，外层入口会设置 `NCCL_NVLS_ENABLE=0`。旧快照沿用原有启动流程，不包含新增的 NCCL 自检。八卡任务会重新拟合读出器，不导入四卡目录的检查点或评测分片。
