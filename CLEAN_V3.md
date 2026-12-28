# V3 A 单独评测 Clean

只运行 V3 A 的 step 10350 EMA 对齐头和冻结 FastWAM step 136320。每个初态执行一次 V3 策略，不重跑原生视觉分支，不训练。原生 Clean 成绩取自 [RoboTwin 官方榜单](https://robotwin-platform.github.io/data/robotwin_leaderboard.json) 的 `cotrain:FastWAM` 条目，已将 2026-12-02 快照中的 [50 项 Clean 成绩](server_scripts/clean_pair/official_clean.csv) 随代码保存。

## 启动

在 CPU 容器执行以下命令。预检只核对配置、模型和任务，GPU 不需要读取 CPU 生成的计划文件。

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task/repo && git pull --ff-only origin main && bash server_scripts/run_clean_v3_8gpu.sh --preflight
```

看到 `[clean] CPU PREFLIGHT PASSED` 后，在单机八卡作业中只执行一次以下命令。

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task/repo && bash server_scripts/run_clean_v3_8gpu.sh
```

日志中应显示 `V3 A EMA 10350 only`。新目录 `runs/clean_v3_only_20261228_8gpu` 独立于旧配对目录，无需清理旧文件。GPU 主进程校验权重后保存计划，并将计划直接传给子进程。每卡最多 3 个任务进程。作业中断后可重跑同一 GPU 命令，校验已完成回合并补齐缺失回合。

## 查看结果

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task/runs/clean_v3_only_20261228_8gpu
tail -n 30 run.log
find episodes -type f -name '*.json' | wc -l
```

前 400 回合完成后生成 `clean_v3_preview_8.json`。每项再补 12 回合得到共 1,000 回合的 `clean_v3.json`，同名的 `_tasks.csv` 和 `_episodes.csv` 分别记录逐任务和逐回合结果。各阶段汇总同时打印到 `run.log`。

| 分组 | 本次 V3 回合数 | 官方 FastWAM 历史 Clean |
|---|---:|---:|
| 全部 50 项 | 1,000 | 3,888/5,000（77.76%） |
| 对齐头已见 46 项 | 920 | 3,582/4,600（77.87%） |
| 对齐头未见 4 项 | 80 | 306/400（76.50%） |

评测使用 RoboTwin `demo_clean`、官方 `unseen` 指令、任务原始步限。每项从种子 100000 开始筛选专家可解场景。策略种子为 0，10 步去噪，预测 32 步，每次最多执行 24 步。已见和未见按对齐头训练覆盖划分，与指令类型无关。

查看 `overall`、`splits.seen` 和 `splits.unseen` 的 `v3_rate`。其中 `delta_percentage_points` 表示 V3 成功率减去官方历史成功率的百分点差。官方成功数由每项 100 回合的百分数折算。缺少官方逐回合初态和指令，差值仅供描述，无法判断哪些回合由成功转为失败，也无法把差值单独归因于对齐头。
