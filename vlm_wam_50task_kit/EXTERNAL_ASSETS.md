# 外部模型与 RoboTwin 资源

以下模型保留在上传目录外。默认目录是套件同级的 `assets/`，站点可通过 `config.yaml` 或 `VLM_WAM_*` 指向已有挂载。字节数按实际文件内容计算，1 GiB = 2³⁰ 字节。

| 文件组 | 配置项或默认相对位置 | 字节 | GiB | 文件清单 SHA-256 |
|---|---|---:|---:|---|
| Qwen3-VL-4B-Instruct | `qwen_dir` | 8,887,293,597 | 8.277 | `739d9785d0eaf116805abd990cd26a53dee049ff1aab7d9a5d453129830d4811` |
| robotwin_leaderboard_fastwam（含发布压缩包） | `../assets/robotwin_leaderboard_fastwam` | 21,695,134,562 | 20.205 | `aed6d113bba7b2093c59056f4cbc466972deab9955d27f777ec751795202c4e6` |
| Wan VAE、UMT5 编码器及 tokenizer | `backbone_root` | 12,792,700,665 | 11.914 | `7ae2df05bd520c292d14375f737f5aac8951f11475a1ef1f168e1fb3d18e441e` |

目录摘要的算法是将相对文件名排序，对每行写入小写文件 SHA-256、两个空格、相对文件名和换行，再对 UTF-8 字节流计算 SHA-256。每个文件的精确大小和哈希见 [机器清单](env/external_sha256.json)。

| 文件 | 字节 | SHA-256 | 使用阶段 |
|---|---:|---|---|
| `model-00001-of-00002.safetensors` | 4,967,229,296 | `30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9` | 在线语言视觉编码 |
| `model-00002-of-00002.safetensors` | 3,908,490,048 | `046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6` | 在线语言视觉编码 |
| `RoboTwin-cotrain-aloha_agilex-joint-0.tar.gz` | 9,653,224,747 | `18a9a92e9590fd8e8e4f4000ebd4885fa6cbb56dc2ea2e18579178886122ec73` | 可选的原始发布物 |
| `config.yaml` | 7,731 | `624def8ac93a4f8aca98c4bdf161185818117114b514405d807c64c1fea73ec1` | 可选的原始发布物 |
| `dataset_stats.json` | 88,715 | `7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095` | FastWAM 推理 |
| `step_136320.pt` | 12,041,813,369 | `f2377831e5a39a715543df0e3bfd73b748e8264c4cb78b3e787659f14f77e1bc` | FastWAM 推理 |
| `DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors` | 1,409,401,152 | `0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996` | 训练 Clean 教师、B0+ 输入、推理底座 |
| `DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors` | 11,361,845,432 | `d92de679881d38af9c89eff7bb1b6d6c9d96cb2b69831e4027e9ecabdd38eb23` | FastWAM 推理 |
| `Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/special_tokens_map.json` | 6,623 | `7b8a9f5040adb67b5805abdfd42c1f8d0f3d0e711f10726580eb3789cd0ad61d` | FastWAM 推理 |
| `Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/spiece.model` | 4,548,313 | `e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458` | FastWAM 推理 |
| `Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json` | 16,837,417 | `6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b` | FastWAM 推理 |
| `Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer_config.json` | 61,728 | `ed9a3a8b0faa71a70a32847e0435fe036e6e112d4df4edb7bb48a921e344dc05` | FastWAM 推理 |

训练 MT-M1+ 只需 Qwen 模型目录、Wan VAE 和配置的 FastWAM 源码。训练 MT-B0+ 只需 Wan VAE 和 FastWAM 源码。评测再使用 UMT5、tokenizer、发布的动作权重和 `dataset_stats.json`。推理通过 FastWAM 的 `sim_robotwin.yaml` 跳过从预训练 DiT 初始化，并从 `step_136320.pt` 恢复完整 MoT 与 proprio encoder。重复的 9,653,224,747 字节发布归档可以留在源端。

### 代码与仿真资产

- `fastwam_root` 应包含本次实际运行的 FastWAM 源码树，至少带有 `src/`、`configs/` 和 `experiments/robotwin/fastwam_policy/`。原实验以 FastWAM-main 工作树运行。清单记录 64 个源码与配置文件的摘要，可用来识别同名的其他修改版。
- `robotwin_root` 应含 RoboTwin 2.0 的 `envs/`、`script/`、`task_config/`、`description/` 与已解包的 `assets/`。本地物理环境基于提交 `bf44be51cf5717a5595ce59447f2cf5263d2aa95`，其中评测脚本和基础任务有本地修改。需要复现源机时用原工作树，清单另记录 62 个仿真与配置文件。Random 评测还需可用的 `assets/background_texture/unseen/`。物理环境与评测指令各有独立版本。
- cuRobo 源码取 `envs/curobo`，本地提交为 `0db44e5916492ad814baf2764b88cc156d22e525`，使用 `warp-lang==1.15.0`。从全新 checkout 构建时可用 [本机已验证的兼容修补](env/curobo-warp.patch)。在已有 cuRobo 工作树上先用 `git apply --check` 判断是否需要应用。GPU/CUDA 架构变化时重新编译扩展。
- `clean_data_root` 使用已解包的官方 Clean 目录，每任务有 `aloha-agilex_clean_50/{data,_traj_data,instructions,seed.txt,scene_info.json}`。服务器全量运行需要 50 个任务的数据。本机有七个任务，未假定其他 43 个任务的大小或哈希。四任务的配准后帧和划分已随套件附上。[官方数据集](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/main/dataset)

### 已有模型的校验与传输

```bash
./server.sh check --scope train       # Qwen 与冻结 VAE
./server.sh check --scope inference   # 推理必需的底座、两片 Qwen、tokenizer 和动作统计
./server.sh check --scope snapshot    # 完整原机快照，包括可选发布包和记录的源码
```

只需上传缺少的资源。以下命令从源机执行，假定已设置远端登录名、可写的远端父目录和本地资产位置，且目标 `assets/` 已存在。

```bash
rsync -aP "$QWEN_DIR/" "$REMOTE:$REMOTE_BASE/assets/Qwen3-VL-4B-Instruct/"
rsync -aP "$LEADERBOARD_DIR/step_136320.pt" "$LEADERBOARD_DIR/dataset_stats.json" "$REMOTE:$REMOTE_BASE/assets/robotwin_leaderboard_fastwam/"
rsync -aPR "$BACKBONE_ROOT/./DiffSynth-Studio/Wan-Series-Converted-Safetensors/" "$BACKBONE_ROOT/./Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/" "$REMOTE:$REMOTE_BASE/assets/backbones/"
rsync -aP --exclude '__pycache__/' "$FASTWAM_ROOT/src" "$FASTWAM_ROOT/configs" "$FASTWAM_ROOT/experiments" "$REMOTE:$REMOTE_BASE/assets/FastWAM/"
```

为减少 FastWAM 传输量，可只同步 `experiments/robotwin/fastwam_policy/` 并保留这一层级。RoboTwin 物理、机器人与背景资产可复用集群已有的资源目录。搬迁的模拟器首次使用前，在其根目录运行 `python script/update_embodiment_config_path.py`，把 cuRobo 的 URDF 和碰撞配置重新绑定到新位置。
