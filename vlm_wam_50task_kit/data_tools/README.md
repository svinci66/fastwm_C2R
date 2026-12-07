# Clean 数据与复放

`data_prepared/splits.jsonl` 记录每条轨迹的预划分、配准结果及拒绝原因。`manifest.jsonl` 只引用通过质量门的可训练或留出帧。每个时刻的 `.npz` 都可独立读取，含官方 HDF5 中三路原始 JPEG 字节、精确实体标签、相机内外参和 14 维关节状态。视角顺序为头部、左腕、右腕。解码函数复现官方采集器的通道顺序。单帧清单提供整个文件、解码 RGB、标签张量的 SHA-256。

每集的 `episodes/<task>/eNNN/registration.json` 保存采样帧号、种子、质量指标、清洗后的 `clean_seen` 候选清单及逐帧选中的 `instructions`。封版四任务保留原配方的文本和帧号，包括 adjust_bottle 原先按阶段选取的时刻。新任务在全轨迹上均匀采样 12 帧。

| 封版任务 | 通过的训练 / 留出集数 | 三视角时刻 |
| --- | ---: | ---: |
| adjust_bottle | 45 / 5 | 600 |
| stack_blocks_two | 45 / 5 | 600 |
| open_laptop | 45 / 5 | 600 |
| place_can_basket | 44 / 5 | 588 |

留出集编号固定为 9、11、27、28、37。place_can_basket 的训练集 episode 42 在原实验的边缘像素 MAE 为 25.9，超过上限 18，划分表保留该集的拒绝记录。

## 服务器准备

在套件根目录使用 FastWAM/RoboTwin 环境的解释器。配置 `paths.clean_data_root` 指向含 `<task>/aloha-agilex_clean_50` 或 `<task>/demo_clean` 的目录；每个任务需要官方 50 个 HDF5、控制轨迹、种子、场景信息和 seen 指令。RoboTwin 模拟器需要可用的 NVIDIA Vulkan 驱动、SAPIEN 和对应的运行库。站点使用自定义 OIDN 或 Vulkan ICD 时，可在激活该环境的脚本中设置 `LD_LIBRARY_PATH`、`LD_PRELOAD` 和 `VK_ICD_FILENAMES`。本地复放验证使用 OIDN 2.5.1。

```bash
python -m data_tools.prepare index --config site.yaml --require-all
python -m data_tools.prepare replay --config site.yaml --require-all
```

`index` 在 CPU 上检查源文件、视角长度、轨迹和指令，把每个任务的清单及计数写入 `output_dir/clean_index`。七任务本地验证采用自动发现模式，省略 `--require-all` 即可。需分卡并行准备数据时，每个进程设定自己的 `CUDA_VISIBLE_DEVICES` 并使用 `--tasks task_a task_b` 指定不同任务。准备进程在每集完成后提交结果，重复执行会核对已有的轨迹元数据并续跑。进程完成各自任务后原子更新共享帧清单；分组运行时，`clean_index/summary.json` 记录最近一次完成的分组，逐任务索引单独保存。

`replay` 载入官方 demo_clean、按归档的种子和规划控制复放。RoboTwin 创建静态环境、相机和机器人后才调用任务的 `load_actors()`。脚本比较此调用前后的实体 ID，自动保留任务物体及其关节连杆，包括静态安装的开关和固定容器。标签 0、1、2、3、4 分别表示其他背景、桌、墙、交互物、机器人。需要限制交互物时，可在站点 YAML 的 `data.object_whitelists` 中按任务列出环境对象属性名或精确 SAPIEN 实体名。已有归档采用新白名单时，将 `prepared_dir` 指向新目录以保留原配准。

每集检查专家成功条件、元数据、帧数和头部首帧的物体与机器人可见性。每相机每帧的 MAE 上限为全图 3、前景 12、边界 18、目标 22，误差超过 30 的像素比例上限为 0.025。内参、外参、关节最大绝对误差上限分别为 0.001、0.003、0.00002。每任务至少须有 36 条通过配准的训练轨迹和 1 条留出轨迹。训练入口读取通过门控后的清单。可直接比较一次独立对象发现及专家复放和原封版三视角掩码：

```bash
python -m data_tools.check_replay --config site.yaml --task open_laptop --episode 0
```

## 指令和在线增强

指令只读每集官方 `seen`。通用清洗器剔除未替换的槽位和显式冲突词，识别描述机械臂、手或夹爪的左右指示；多臂指令用该集元数据、官方 seen 模板和对象描述检查角色绑定。桌面左右方位保有其空间含义。新任务沿用这套逻辑，归档四任务沿用封版选词。

训练调度为每四次曝光分配一次恒等和三次增强。增强使用固定在世界坐标的桌面纹理、立体贴片和光照，精确掩码保护机器人和任务物体轮廓。网络监督始终来自同一时刻的 Clean 图像。可在训练 CLI 加 `--external_bg_dir`，或设置 `paths.external_bg_dir`，确定性地取自然图像替换桌面材质。该目录应来自有来源记录的自然图像或纹理库，例如 DTD、COCO；目录校验会拦截已知的 RoboTwin Random 数据路径。随包归档和本地测试共使用 0 帧 RoboTwin Random。默认程序化路径无需外部图库。

本地结果见 `validation/seven_clean_tasks.json`、`validation/packed_clean_archive.json`、`validation/locked_augmentation.json` 和 `validation/clean_expert_replay.json`。四任务全部 2,388 条 RGB / 指令 / 24×20 前景权重均通过封版核对。每任务首帧的 4 个变体与原增强像素摘要一致；open_laptop 第 0 集全部 12 个三视角掩码与独立复放逐位一致。
