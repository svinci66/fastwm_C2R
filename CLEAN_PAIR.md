# 原生 FastWAM 与 V3 A 的 Clean 配对评测

检验接入视觉对齐头后，冻结 FastWAM 在原始 Clean 场景中能保留多少成功回合。只做闭环推理。两个分支共享 FastWAM step 136320、归一化统计、文本缓存和动作生成参数。原生分支直接走发布版图像预处理与 Wan VAE，V3 分支使用 Qwen3-VL 与原始 V3 A 的 step 10350 EMA。每个任务交替执行两种顺序。

## 启动

CPU 容器拉取并校验模型、语言包、50 项任务和配置。

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task/repo && git pull --ff-only origin main && bash server_scripts/run_clean_pair_8gpu.sh --preflight
```

出现 `[clean] CPU PREFLIGHT PASSED` 后，使用单机八卡 H20 作业，单容器只执行一次以下命令。

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task/repo && bash server_scripts/run_clean_pair_8gpu.sh
```

每卡最多 3 个任务进程，按历史耗时优先分配长任务。每个进程内两版串行共享模型。先完成每项 8 对，再复用这 400 对补至每项 20 对，共 1,000 对、2,000 次策略闭环。作业锁阻止重复启动，重跑同一命令会核对配置、面板和逐对结果，仅补未完成或损坏的配对。

## 查看进度和结果

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task/runs/clean_native_vs_v3_20261228_8gpu
find pairs -type f -name '*.json' | wc -l
tail -n 30 run.log
```

- `plan.json` 记录评测配置、模型和代码校验值。`panel/` 保存专家筛选通过及拒绝的种子，`pairs/` 中一个 JSON 对应两次策略闭环。`logs/` 按阶段和任务保留工作进程输出。
- `native_vs_v3_preview_8.json` 为 400 对预览，`native_vs_v3.json` 为 1,000 对完整结果。同名的 `_tasks.csv` 和 `_pairs.csv` 分别展示每项任务和每对回合。
- 先看 `overall.loss_rate`，即原生成功中接入对齐头后失败的比例。再看 `delta_percentage_points`，即 (新增成功 − 丢失成功) / 配对总数 × 100。即使净变化接近零，也可能同时有很多丢失和新增。
- `splits.seen` 和 `splits.unseen` 根据对齐头训练覆盖区分 46 和 4 项任务，与指令类型分开。双侧精确 McNemar 检验基于不一致回合，95% 区间按任务配对重采样 20,000 次。4 个未见任务的区间只作探索参考。没有显著差异不能证明无损。

## 配对口径

使用 RoboTwin 的 `demo_clean`，按 FastWAM 发布版在两个分支均选官方 `unseen` 指令。早期项目 Clean 小样本使用 `seen`，请勿横向拼接。每任务从 100000 起依次筛选专家可解场景。策略种子 0，CPU 生成去噪初值，10 步去噪，预测 32 步、每次最多执行 24 步，以任务原始完整步限和环境成功条件判定。这是每项 20 对的内部评测，官方规模为每项 100 回合。

逐对核对任务、种子、专家场景信息、指令、三视角首帧、14 维关节状态、刚体与关节物体姿态、桌面偏移和步限。复位异常时只重试同一已登记种子。第二个分支初态核对通过才会开始动作。损坏的结果保留为 `.stale.*`，缺对时不发布对应阶段的汇总。修复环境后重跑原 GPU 命令即可。

在有 PyTorch、NumPy、PyYAML 和 Pillow 的环境中可用 `python -B -m unittest discover -s server_scripts/clean_pair -v` 运行 CPU 回归测试。
