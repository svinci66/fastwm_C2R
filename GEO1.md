# V3-Geo1 四卡训练与配对评测

沿用原版 V3 A 的初始化、数据顺序、46 项 Clean 任务和 10,350 步预算。训练时加入物体和机器人边界方向监督。推理仍使用原 V3 视觉头。

## CPU 容器

更新已有仓库，使用共享盘上已经配置的 `activate.sh` 做预检。

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task/repo && git pull --ff-only origin main && bash server_scripts/run_geo1_4gpu.sh --preflight
```

看到 `CPU PREFLIGHT PASSED` 表示已核验原 V3 权重、训练清单、抽样帧以及原先评测使用的面板、语言与逐项结果。参考应为 189/400 和 440/1,000。预检只读清单和数据文件，不加载 OpenCV 或图形库，不占用 GPU，不提交或停止其他任务。若共享环境还没有 `activate.sh`，先在仓库中运行 `python3 server_scripts/bootstrap_container.py`。

若旧版预检在导入 OpenCV 时提示缺少 `libGL.so.1`，重新执行上面的拉取和预检命令。启动器会核对旧版脚本的摘要，只更新尚未开始训练和拟合读出器的实验目录，保留既有日志。GPU 入口会先恢复系统依赖，再加载图像处理模块。

## 单机四张 H20

在 GPU 容器执行以下命令。程序会初始化容器、拟合几何读出器、训练视觉头，并自动评测最后一步的 EMA。

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task/repo && bash server_scripts/run_geo1_4gpu.sh
```

同一命令可续跑。启动器使用 `runs/v3_geometry_20261223/` 存放隔离的脚本、源码、权重和评测结果。源码从仓库中已有的 `2602f8b` 生成，校验后只在副本内改动训练目标。原 V3 A、V4 的固定面板、既有评测和旧随机性实验目录都需要保留。

- 用每项任务的 64 个训练帧拟合几何读出器，另选两个训练轨迹中的 8 帧检查。两类方向误差都要低于固定位置基线，之后冻结读出器。此阶段只使用第 0 张卡。
- 正式训练使用四卡 DDP，种子 17，全局批量 64。原有前景均方误差、门控交叉熵和 EMA 保持不变。方向损失系数为 0.039。训练日志中的 `geo` 为未加权的方向损失。
- 永久保存第 3,450、6,900、10,350 步。另有滚动恢复文件。最后的 EMA 在 `training/mt_m1_50t_v3_geo1/checkpoints/step_010350.pt`。
- 保持完整步限，默认每卡三个评测进程。先跑 50×8，复用首批结果补到 50×20。未完成回合按原初态重试。若仍不完整，保留已完成结果并停止该批汇总。
- `v3_vs_geo1_preview_8.json` 和 `v3_vs_geo1.json` 分别给出预览与完整报告，包含原成功保留、新增、丢失、按任务重采样的净增区间和 46 项已见、4 项未见的分组结果。

## 查看进度

```bash
tail -n 40 /data/share/1919650160032350208/users/sj/vlm_wam_50task/runs/v3_geometry_20261223/run.log
```
