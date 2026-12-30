# 实验 2 · 视觉接口配对消融

先交付 N 与原版 V3 A 的双域配对表，再独立训练 L、Rz、Rp。五个分支共用同一份登记面板。默认完整作业共 31,050 个训练步、10,000 次闭环，另有面板筛选、小测、计时和可能的重试。墙钟与 GPU 小时见 [预算说明](INTERFACE_BUDGET.md)。

## 在服务器启动

服务器工作目录为 `/data/share/1919650160032350208/users/sj/vlm_wam_50task`。已有 `repo/`、`activate.sh` 和 `site.yaml` 时，直接从 `repo/` 启动。大模型、数据和模拟器沿用服务器已有安装。

以下命令沿用同一个运行 ID `paper01`。已通过单文件离线包预检的工作区可保留 `interface_v1_20261230/`，切换到仓库入口后再运行一次 CPU 预检。两处入口都写入 `runs/interface_v1_paper01/`，会核对已有协议与训练输入。不要同时启动两个入口。运行中保持代码版本不变。

### CPU 容器

在服务器的 `main` 分支上拉取并预检。命令按顺序执行，任何一步失败都会停下，当前终端保留。分支不符、无法快进或有冲突时，先用 `git -C repo status -sb` 查看现场，保留本地修改。

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task &&
test "$(git -C repo branch --show-current)" = main &&
git -C repo pull --ff-only origin main &&
git -C repo log -1 --oneline &&
INTERFACE_RUN_ID=paper01 bash repo/server_scripts/run_interface_v1_8gpu.sh --preflight
```

成功标志为 `CPU PREFLIGHT PASSED all arms`。预检会读取大权重、全部训练与留出帧、1,606 张纹理、官方语言包、模拟器及历史清单。逐文件校验在共享盘上可能较慢。预检和后续启动都重新核对协议与资产。日志中的“可复用”“待补”“条件不一致”和“复位耗尽”详见 `preflight/<时间戳>.json`。新运行默认没有可复用成绩。

若只具备 N、A 的评测资产，在上面的预检命令末尾追加 `--na-only`。这会跳过完整训练文件核验，仍校验 A、Fast-WAM、VAE、Qwen、语言和评测环境。后续追加训练前执行完整预检。

### 单机八卡 GPU 容器

完整作业使用以下单条命令。它会先在第一张卡做小测，登记和锁定双域面板，完成 N、A 的 8 和 20 初态报告，检查 NCCL，依次训练三个新分支，完成其 8 和 20 初态报告，最后逐臂独占第一张卡计时。

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task && INTERFACE_RUN_ID=paper01 bash repo/server_scripts/run_interface_v1_8gpu.sh
```

如果首轮只需要 N、A，执行以下命令。它只跑双域 N、A 及两臂计时，不启动训练。之后用同一 ID 运行上方完整命令，会继续用已登记的面板和合格回合，另测五臂同机时延。

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task && INTERFACE_RUN_ID=paper01 bash repo/server_scripts/run_interface_v1_8gpu.sh --na-only
```

单独测试第一张卡可在命令末尾加 `--smoke-only`，可与 `--na-only` 合用。完整小测包含 Clean 留出单样本前反传、固定梯度恢复、每卡 8 个样本的累积检查、两域各一个专家可解场景的 N、A 完整回合及首段动作回放。仅 N、A 模式跳过训练侧检查。两种模式都会用一次性随机头验证 L、Rz、Rp 的动作接口。正式面板排除这些开发种子。

### 进度、恢复与重算

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task
INTERFACE_RUN_ID=paper01 bash repo/server_scripts/run_interface_v1_8gpu.sh --status
tail -n 40 runs/interface_v1_paper01/run.log
cat runs/interface_v1_paper01/budget.md
```

- 使用 `tail -f runs/interface_v1_paper01/run.log` 追踪阶段和训练步。逐任务、逐域的筛选和复位进度在 `logs/<阶段>_<数量>_<时间戳>/*.log`。只读状态命令会校验记录、分别显示已登记数、各臂各域的 ok、pending、missing 数及训练进度和恢复点。8 是 20 的前缀，两者不可相加。
- 中断后在相同工作目录**原样重跑 GPU 命令**。同 ID 由文件锁排他保护。面板从下一个候选或中断的登记继续。结果只有通过协议、权重、指令、初态、噪声、步限和完成状态校验才跳过。每支每初态最多 5 次复位，含中断前已占用次数。耗尽即缺失，禁止补换其他种子。策略耗尽步限记为失败。
- 训练在第 50 步、每 250 步及末步保存。通过 `training/<臂>/latest.json` 校验并恢复原始权重、EMA、AdamW、当前步和各进程样本摘要。保留两个滚动恢复文件，末步固定为 `checkpoints/step_010350.pt`。只有末步 EMA 可进入评测。训练进度日志每 50 步更新，未存盘的步会重算。
- 计时中断后只在相同主机、GPU UUID、精度与软件条件下复用已完成的同组计时。更换机器时自动另起计时目录。GPU 空闲时再恢复。不可验证独占状态时会停止计时，既有闭环与训练结果保留。
- 停机后可在 CPU 上重建已有记录的 CSV、区间、中文结论和预算。此命令不启动仿真或训练。运行中的作业持有文件锁，此时使用 `--status`。

```bash
cd /data/share/1919650160032350208/users/sj/vlm_wam_50task && INTERFACE_RUN_ID=paper01 bash repo/server_scripts/run_interface_v1_8gpu.sh --report
```

### 本机测试与可选的离线交付

在仓库根目录使用已安装实验依赖的 Python 执行测试。第二条命令在临时目录构建单文件版并测试解压、校验及失败保护。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B -m unittest discover -s server_scripts/interface_v1 -v
python3 -B server_scripts/interface_v1/offline/test_cpu_bundle.py -v
```

只有无法使用 Git 的环境才需要离线交付。从本机仓库根目录执行 `python3 -B server_scripts/interface_v1/offline/build_cpu_bundle.py "$(mktemp -d)"`，按输出路径取出 `interface_v1_cpu.sh`。将该文件放到服务器工作目录，与 `activate.sh` 同级，用 `bash interface_v1_cpu.sh` 预检。离线方式的 GPU 与状态命令把 `repo/` 换为 `interface_v1_20261230/`。

提交 `9b5e0da7b3efbcf065318a47ed4a3f690675a544` 可逐字节重建首次交付的离线包和 CPU 启动文件。压缩包包含本说明，因此文档更新也会改变压缩包摘要。单文件入口遇到内容不同的同名目录会停止，保留已有目录。已经完成离线预检并改用 Git 的工作区无需重新解压。

### 前置环境与失败处理

- 需要本人工作目录已有的 `activate.sh`、`site.yaml`、Fast-WAM 和 Qwen 两套解释器、RoboTwin 及其 unseen 背景，原生 step 136320 和统计量，Wan VAE、动作文本模型与 tokenizer、Qwen3-VL-4B-Instruct，以及 `runs/training/mt_m1_50t_v3/checkpoints/step_010350.pt`。完整作业还需要 `runs/prepared/manifest.jsonl` 及其引用帧、`assets/external_bg/`。这些是只读输入。脚本不重新配置旧仓库。
- CPU 和 GPU 容器使用相同的资产路径、解释器与 OIDN 配置。若使用外置 OIDN 2.5.1，在两边设置相同的 `ROBOTWIN_OIDN_DIR`。若 GPU 镜像缺少图形库，入口尝试从本人已有的 Ubuntu 22.04 离线包向该运行的 tmp 子目录解压运行库。无须改系统包。遇到 OIDN 渲染错误会标记该运行无效，保留原件，修复后换新 ID。
- 默认每卡 2 个评测进程。显存紧张时可在首次 CPU 预检与全部后续命令中一致设置 `INTERFACE_WORKERS=1`。训练每卡 8 个样本，默认 `INTERFACE_MICRO=2` 累积 4 次，显存紧张可预先设为 1，仍维持全局批量 64。Qwen 每卡一次处理 8 个样本。变更已登记配置需新 ID，禁止跨试验复制结果。沿用 ID 出现校验失败时先确认运行目录、版本、资源与参数是否复原。
- 历史扫描仅覆盖服务器 `runs/` 下能读取的清单和逐回合数据。符号链接、未保存记录、外部目录、无法解析或过大的非流式文件可能留下重叠。扫描的跳过原因和示例均写进预检报告。禁止从历史分数补齐本轮缺失。

## 运行清单与分析

所有新结果位于 `runs/interface_v1_paper01/`。下列路径均相对此目录。

|路径|用途|
|---|---|
|`protocol.json`、`preflight/`、`training_inputs.json`|协议、依赖校验、复用清单、原始配置和全量采样顺序摘要|
|`checks/`、`training/smoke.json`|开发面板、动作回放、小测梯度和恢复，不进入正式统计|
|`plan.json`、`plan_digest.json`、`panel/{clean,random}/`、`panel/lock.json`|事前登记、排除清单、专家接受与拒绝、物理指纹、双域锁|
|`observations/`|校验过的固定计时输入，每域每任务前两个首帧|
|`training/{L,Rz,Rp}/`、`weights/`|分支恢复点、末步 EMA、训练流摘要、留出样本与权重校验|
|`results/<臂>/<域>/<任务>/<种子>.json`|单回合身份、复位记录、指纹、动作与噪声摘要、终局|
|`reports/NA_n8/`、`reports/NA_n20/`|首批 A−N 预览及完整双域结果|
|`reports/RGB_n8/`、`reports/RGB_n20/`|L−Rz、Rz−Rp、L−Rp 三个比较|
|`timing/{NA,all}/<设备摘要>/`|各臂计时原始 JSON、timing.csv、timing.md 和 RGB 图像、范围、饱和率|
|`stages.jsonl`、`budget.md`、`budget.json`|已记录阶段和向完整五臂外推的剩余开销，即使暂时只跑 N、A 也保留后续预算|

先检查每个正式报告的 `conclusions.md` 和 `summary.json`，再查 `episodes.csv`、`pairs.csv`、`tasks.csv`。通过 pairs 表的 domain、comparison 和 outcome 可精确定位 Clean 的 retained、gained、lost 和 both_fail。split 指训练任务是否见过，所有指令均为官方 unseen。每域 50 项任务各 20 个初态，分组为训练 46 项和留出的 4 项。若需带回本地复核，保留计划、面板、结果、训练摘要与 trace、weights、报告、计时、阶段记录和相关日志。

主比较为 Random 的 L−Rz，同时分析 Clean。成功率差按左减右计算，正数表示左侧成功更多。完整数据按任务整体配对重采样 20,000 次给出 95% 区间。4 项留出任务组只做描述。缺对时先报告覆盖与原因，暂停该组差值和区间。预览不选模，单次训练的区间不包含重训波动。未指定有实际意义的差异和 Clean 非劣界值，协议登记为空，报告 1、2、5 个百分点的敏感性，保留非劣判断。

计时固定 200 个观测，batch 1。每个分支隔离加载，预热 20 次、正式查询 200 次、分段采样另 200 次。计时从三视图和指令就绪到返回 32 步动作，含进程通信、视觉预处理和动作去噪，排除仿真。动作语言使用相同的预编码缓存。N 单独计时不加载 Qwen 或对齐头。适配分支报告主进程与 Qwen 子进程各自 PyTorch 已分配显存峰值之和，两个峰值可能出现在不同时刻。分段耗时另含同步成本。耗时与闭环成绩独立解释。

## 受控变量

- N 原生调用发布版图像预处理和 Wan VAE，A 使用原版 V3 A 末步 EMA。历史 A 缺逐进程增强后字节摘要，原训练用 4 卡，无法证明与本次 8 卡逐样本实现完全一致。事前固定 A 不兼 L。RoboTwin 榜单、历史 V3 和其他头均不进入本次统计。
- 同一域内从 730000 按任务逐号筛选，排除可查历史与开发种子。Clean 用 demo_clean，Random 用 demo_randomized。RoboTwin 的杂物生成函数会原地修改默认边界，每次调用传入新的边界副本，以消除前序回合的累积偏移。专家成功后在同一任务对象上二次复位。同一初态内 N、A 交替先后，L、Rz、Rp 循环先后。策略种子 0，CPU 生成噪声并逐次核对，10 步去噪，预测 32 步最多执行 24 步，原判据和完整步限。
- 三支以 17 初始化并从零训练，RGB 解码器独立使用种子 17。冻结 Qwen、Wan 和 Fast-WAM。三路 240×320 当前 RGB 和指令产生 Qwen 顶层及块 5、2 的特征。增强样本的 Clean 参考与掩码只用于监督。46 项任务、2,062 条轨迹、24,744 帧、1,606 张外部纹理，v3 增强。每步 16 原图加 48 变体，10,350 步合计 662,400 次输入，每项任务 3,600 原图和 10,800 变体。每次保存比对 L 的有序样本、增强后像素、Clean 目标、前景和指令摘要。
- AdamW，学习率 3e−4 到 1.5e−5，预热占 5%，权重衰减 0.01，梯度范数上限 1。沿用 V3 的 EMA 初期调度，衰减上限 0.999。第 50 步与末步检查固定 Clean 留出样本。训练不读取 Random 成绩。
- L 的 9,929,700 参数头直接输出 [B,48,1,24,20]。Rz、Rp 增加相同的 98,796 参数解码器，合计 10,028,496。三路共享四级 3×3 卷积和 2× PixelShuffle，前三层 GELU，末层 tanh。头部 256×320，腕部各 128×160，拼成 BF16 浮点 RGB [B,3,384,320]，范围 [−1,1]。部署调用预先保存的原生 Wan 编码函数一次。PNG 只作展示，JSON 记载各视角范围及绝对值至少 0.99 的占比。
- L 和 Rz 对原始 Clean 的 Wan 编码做潜变量 MSE，Rz 通过冻结 VAE 回传到 RGB。Rp 改用原始 Clean 拼图像素 MSE，按三视角分别把掩码放大 16 倍。重建误差都按 1+3m 加权，整幅与三视角等权均值各半，另加 0.05 倍门 BCE，正类权重 2。Rz 多出 VAE 的输入梯度计算，Rz、Rp 部署都多出解码与重编码。Rz 的有界输出不保证自然图像质量。只有 L−Rp 领先无法单独归因于接口。本实验不声称复现 World-as-Prompt。
