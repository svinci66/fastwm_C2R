# fastwm_C2R

VLM-normalized visual latent alignment (`MT-M1+` / `MT-B0+`) for RoboTwin 2.0 Clean → Random (50-task cluster kit & persistent server workflow).

All writable outputs stay strictly under `$SHARE_ROOT/users/sj/vlm_wam_50task/`. Shared and other users' directories are strictly read-only.

For the paired Fast-WAM and V3 A evaluation on Clean and Random, followed by the direct latent and RGB comparisons, use the [Interface v1 runbook](INTERFACE_V1.md) and [compute budget](INTERFACE_BUDGET.md). The runbook includes CPU preflight, eight-GPU launch, progress checks and recovery for the same run ID.

For eight-GPU evaluation of V3 A alone on Clean with the historical FastWAM reference, see [V3 Clean](CLEAN_V3.md). A separate [paired run](CLEAN_PAIR.md) executes both policies.

For the fixed 24-pair V2/V3 replay, see [Phase 2 four-GPU diagnostics](PHASE2.md). This runs independently of the training and benchmark pipelines.

For V3 training without the 1,606 external background images and paired Random evaluation on eight GPUs, see [V3-NoExt](NOEXT.md).

For V3 training with cross-task Clean distractors and paired evaluation on eight GPUs, see [V3-D1](D1.md).

For V3 training with Clean geometry supervision and full-horizon paired Random evaluation, see [V3-Geo1](GEO1.md).

For joint training of a new state-conditioned alignment head and a paired preview followed by all 1,000 Random episodes, see [V6-B](V6B.md).

For formal V5 training and full-limit evaluation in one four-GPU allocation, see [V5](V5.md). It calibrates inside the training job and reuses the first 130 updates.

For the Clean-only V5 gradient calibration and four-GPU timing run, see [V5 Phase 1](V5_PHASE1.md). It saves diagnostic reports and discards the temporary updates.

## 0. Every New Container (CPU or GPU, ~3s offline restore)

```bash
cd /data/share/*/users/sj/vlm_wam_50task/repo
git pull
python3 server_scripts/bootstrap_container.py
source ../activate.sh
```

## 1. CPU Node Preparation

```bash
# Download 50 Clean demos + FastWAM step_136320.pt (or 8-chunk fast ckpt download)
bash server_scripts/start_download.sh
# bash server_scripts/switch_to_fast_ckpt.sh

# Build isolated Qwen3-VL environment under $WORK_DIR/envs/qwen
bash server_scripts/build_qwen_env.sh

# Final CPU verification (assets SHA-256 + 50-task Clean index + DTD/COCO scan)
bash server_scripts/check_cpu_ready.sh
(cd vlm_wam_50task_kit && ./server.sh index --require-all)
```

## 2. Single-GPU Verification (~15–30 min)

Runs inference asset check → offline parity (`verify_bitwise`) → simulator replay & mask parity (`open_laptop e000`) → 10-step DDP + resume smoke → real Random closed-loop rollout on `adjust_bottle` and `stack_blocks_two` (`MT-M1+.pt`, 10 ep/task):

```bash
bash server_scripts/single_gpu_smoke.sh
```

## 3. 8-GPU Production Run (50 Tasks)

### Step A: Parallel 50-Task Clean Replay Registration (~30–60 min, once)

```bash
bash server_scripts/run_8gpu_prepare.sh
```

### Step B: Train 50-Task Models (Ordered by Impact)

```bash
# 1. Locked 1.9M baseline (global_batch 64 -> 4,500 steps)
bash server_scripts/run_8gpu_train.sh baseline

# 2. High-leverage upgrades: natural textures (DTD/COCO) + 5M widened head
EXTERNAL_BG_DIR=/path/to/textures bash server_scripts/run_8gpu_train.sh wide_bg
EXTERNAL_BG_DIR=/path/to/textures bash server_scripts/run_8gpu_train.sh bg

# 3. Equal-parameter no-VLM ablation (MT-B0+)
bash server_scripts/run_8gpu_train.sh ablation_b0
```

Add `--resume` to any command above to continue from the latest checkpoint.

### Step C: 8-GPU Sharded Closed-Loop Evaluation

Start with a fast 20-episode scan across all 50 tasks × 2 domains, then re-run with `--episodes 100` (automatically reuses the first 20 episodes):

```bash
CKPT=../runs/training/mt_m1_50t_base/checkpoints/step_004500.pt
bash server_scripts/run_8gpu_eval.sh --mode MT-M1+ --head-checkpoint "$CKPT" --episodes 20
bash server_scripts/run_8gpu_eval.sh --mode MT-M1+ --head-checkpoint "$CKPT" --episodes 100
```
