# RoboTwin V2 / V3 闭环诊断

本次只检查 5 个任务的 24 个既有 Random 场景。核心组含 15 个 V2 独赢、6 个 V3 独赢和 3 个共同成功的场景，按第一阶段结局选取。它适合排查失败机制，不能用来估计总体胜率。清单见 [core.json](vlm_wam_50task_kit/evaluation/phase2/core.json)。

## 四卡运行

在已分配四张 GPU 的服务器容器内执行。沿用现有仓库、权重、环境及评测存档。新容器先按原流程恢复系统依赖和站点配置。此步骤会刷新项目的 `site.yaml` 和 `activate.sh`。若当前容器已经恢复好环境，可省略 bootstrap。

```bash
(
  set -e
  export SHARE_ROOT=/data/share/1919650160032350208
  export WORK_DIR="$SHARE_ROOT/users/sj/vlm_wam_50task"
  cd "$WORK_DIR/repo"
  git pull --ff-only origin main
  python3 server_scripts/bootstrap_container.py
  RUN_NAME=phase2_core REPEATS=2 bash server_scripts/run_phase2_4gpu.sh
)
```

- 默认继承 `CUDA_VISIBLE_DEVICES`，未设置时使用 0,1,2,3。需要明确指定时，在命令前加 `GPUS=0,1,2,3`，只使用集群分配给你的设备。每卡一个评测进程及一个独立 Qwen 子进程，共享该卡上的 FastWAM 和两套小头。第 i 卡取清单中从 i 起每隔 4 个的样本。
- 默认 `REPEATS=1`，共 48 个策略回合。建议设成 2，共 96 个策略回合，另计专家重置。第二轮调换两版执行顺序。两轮内模型噪声种子均为 0，测的是相同配置下的复现性。第二轮仍发生在同一批进程内，无法覆盖所有跨机器或跨环境变化。
- 断点续跑时在同一环境下重跑最后一条命令即可。也可以从一轮增至两轮。每个回合用 `done.json` 和轨迹 SHA-256 校验，缺失或损坏的轨迹会重跑。启动锁防止相同名称的并发写入。若模型、清单、评测代码或已登记的模拟器文件改变，换新 `RUN_NAME`。某卡累计三个回合报错时停止该卡，其他卡继续。缺项会导致汇总输出 INCOMPLETE 和非零退出码。
- 只重建汇总时，在仓库目录执行 `RUN_NAME=phase2_core REPEATS=2 bash server_scripts/run_phase2_4gpu.sh --summary`。这一步不加载模型和模拟器，仍需要现有的 Python 环境。

## 如何查看

```bash
D=/data/share/1919650160032350208/users/sj/vlm_wam_50task/runs/diagnostics/phase2_core
find "$D" -name done.json | wc -l
grep -hE '^\[(START|DONE)\]|Traceback|Error:' "$D"/logs/*.log | tail -20
cat "$D/summary.txt"
```

两轮完整输出为 96 个策略回合、48 对复现记录、24 个不同的任务与种子组合。需要回传时优先发 `summary.txt` 中 BEGIN 至 END 的全部文本。如果失败，附上相关分卡日志末尾的 traceback。成功后可根据汇总挑选个别样本的 `pair.json` 和 `compare.jpg`，无需先传完整轨迹。

| 相对输出路径 | 内容 |
|---|---|
| `plan.json` | 检查点路径与哈希、原始面板条目、原评测回合、关键源文件摘要 |
| `logs/shard_*.log` | 各卡每次启动的独立日志 |
| `summary.txt`、`summary.json` | 复现、初态、动作、分歧时刻、事件和错误。JSON 含所有查询的指标 |
| `<task>/<seed>/r1/` 或 `r2/` 下的 `pair.json`、`compare.jpg` | 当前配对的指标及并排画面。左列执行 V2，右列执行 V3。每个画面下方两个灰度图是该观测上的 V2、V3 门均值。最后一行是各自最后一次查询，不保证同步 |
| 每轮的 `V2/`、`V3/` | `trace.npz`、`done.json`。异常尝试另留 `error.json`，恢复后以前两者校验结果为准 |

## 如何判读

1. **先看复现。** 启动前核对两份对齐头的完整 SHA-256、两边相同的 panel 及指令、历史步限和结局。V3 加载 `model` 下的 EMA 权重。只读原评测，调用相同的 expert reset，不筛选或替换种子。V2 按存档跑至 65% 上限，V3 按存档跑至完整上限。原结局和步数分别比较，四格 WW、WF、FW、FF 均按 65% 计分，字母顺序为 V2、V3。steps 括号内是本轮控制步数减历史步数。历史存档没有首帧，初态检查限于本次复跑之间。
2. **检查初态和重置。** init 为 ok 要求首帧三路 uint8 RGB 和策略输入状态完全相等，实测关节最大差不超过 1e-5 rad，末端与物体位置差不超过 0.1 mm，四元数取正负号等价后的范数差不超过 1e-4。check 后的数值为原像素尺度 RGB MAE。expert 为 check 表示最后一次专家尝试未通过或标签与原记录不同。专家重置沿用原代码对机械臂标签和重试的容忍逻辑。只有两个检查均通过且结局复现的配对进入 matched 分组。若组很小，应单独看具体样本。
3. **再看同观测预测。** 每 24 个控制步复用同一份 RGB、指令、关节输入和 Qwen 特征，V2 使用第 5 块，V3 还使用第 2 块。FastWAM 使用原设定 CPU seed 0，执行版先算，影子版回放随机数状态，结束后恢复执行版状态。每次均预测 32 步，仅执行主动版的前 24 步或剩余步数。首帧输入相同时也比较同一头两次预测的最大绝对差。pred0 取 V2 轨迹首帧，给出两头前 24 步的 12 关节 MAE 和两夹爪跨 0.5 阈值的不同判定数，后者最大为 48。分组潜变量 MAE 和门均值按头部、左腕、右腕排序，V2 的 48 个门通道先取均值。两版门语义不同，亮度差异不能单独证明因果。
4. **定位分歧。** 第 0 帧是初态。pred 给出沿两条轨迹分别在同一观测上比较两个头，首次连续 3 个预测动作的关节 MAE ≥ 0.05 rad 或任一夹爪差 ≥ 0.25 的起始步，按动作执行后的状态编号计，连续性只在一个动作块内检查。actual 按控制步对齐两条实走轨迹，分别列出实测关节 MAE ≥ 0.05 rad、夹爪控制值最大差 ≥ 0.25、任一 TCP 距离 ≥ 2 cm、主要物体距离 ≥ 2 cm 的首次连续 3 步起点。两类时刻均截在较早终止点和短步限以内，横线表示未检出。阈值用于检索画面，不是成功判据。初态不同须先排除重置偏差。
5. **结合任务事件。** lift3cm 是首个物体中心相对初态上升 3 cm 的时刻。target 对倒垃圾为小桶高度 ≥ 1 m，对滚筒为高度 > 0.8 m，对敲击为锤头与方块功能点的 XY 各轴差 < 2 cm，对杯子为功能点 XY 距离 < 3.5 cm 且高度差 < 1.5 cm，对展示台为 XY 各轴差 < 3 cm。JSON 另含闭爪、落入高度区间的小球数、接触或对齐放开等任务相关指标。按控制步边界采样可能遗漏短暂接触。所有任务成败均以原环境判定为准。

轨迹可以用 `numpy.load(path, allow_pickle=False)` 读取。按重规划点保存 `step/rgb/state` 和两个版本的 `action_*/latent_*/gate_*`。按初始帧及每个控制步保存 `drive`（12 个驱动目标和索引 6、13 的归一化夹爪控制值）、`qpos`（12 个实测关节角）、`tcp`、`objects`（位置加四元数）、`success` 及任务特有字段。物体顺序见 `done.json`。这些额外的仿真状态仅用于分析。

## 两轮完成后的 CPU 轨迹分析

在已有两轮完整结果的服务器上执行这一行，无需分配 GPU、恢复仿真环境或再次执行闭环评测。沿用已安装 NumPy、PyYAML 和 Pillow 的 FastWAM Python。

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task/repo && git pull --ff-only origin main && source ../activate.sh && "$VLM_WAM_FASTWAM_PYTHON" -B server_scripts/analyze_phase2.py
```

默认读取 `$WORK_DIR/runs/diagnostics/phase2_core`，自定义目录可追加 `--root /path/to/run`。脚本核对计划、版本和每份轨迹 SHA-256。两轮共 96 个回合必须齐全。重复性按两轮共同可见的短步限窗口检查。主要诊断取初态匹配更完整的第二轮。摘要展示倒垃圾 6 对、放空杯 100011 和放展示台 100022。各次执行的派生文件保存在同级的 `phase2_core_detail` 下，重跑更新这两个文件。

- `summary.txt` 可直接粘贴 BEGIN 到 END 的全部内容。first5、first20 依次列出左右 TCP 和物体中心连续 3 步偏离至少 5、20 mm 的起点。query 行只比较导致物体首次持续偏离 5 mm 的动作块前缀，截止到起始步。L、R 后的编号表示单臂第几个关节，取值 1–6。rev 比较主动头新计划与前一计划剩余的重叠部分，最长 8 步。
- `detail.json.gz` 可直接作为附件回传。解压后的 JSON 含所有案例的两轮重复性、第二轮任务事件、同观测动作差、各视角门均值及 latent MAE，另有重点样本的逐步数值序列。短步限之后的结果另列在 full。文件不含 RGB、模型权重和指令。

高度按相对初始位置的毫米数计算。cycles 从抬升 30 mm 开始，回落到 15 mm 或以下并持续 3 步时结束。首段 driftLR 是物体中心在左右 TCP 局部坐标系中的位移，取首次抬升到该段最高点后下降 30 mm 或该段结束。夹爪信号是控制值，C 表示低于 0.2，O 表示高于 0.8。远离物体的手也会产生较大相对位移，需结合两手距离判断。

倒垃圾专家在小桶起始 x 为正时会先将其移到桌面中间再换手。mid 标记抬升后从历史最高点回落至少 20 mm、距中间点 (0, −100) mm 的水平距离不超过 70 mm、与初始高度差不超过 40 mm，且持续 3 步。Lnear 是此后左 TCP 距小桶中心小于 100 mm 的连续 3 步起点。up60 是此后抬升至相对初态 60 mm 的连续 3 步起点。它们都是用于回看动作的几何线索，无法单独判定交接、接触力或滑脱。
