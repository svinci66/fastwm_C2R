# fastwm_C2R

VLM-normalized visual latent alignment (`MT-M1+` / `MT-B0+`) for RoboTwin 2.0 Clean → Random (50-task cluster kit & server utilities).

## Directory Layout

- `vlm_wam_50task_kit/`: Self-contained 50-task training & closed-loop evaluation kit (see `vlm_wam_50task_kit/README.md` and `EXTERNAL_ASSETS.md`).
- `server_scripts/`: Zero-dependency scripts for cluster data preparation and read-only environment inspection. All writes stay strictly under `$SHARE_ROOT/users/sj/vlm_wam_50task/`.

## Quick Start on Server (CPU or GPU Node)

```bash
# 1. Clone into your own directory on the shared drive
cd /data/share/*/users/sj
mkdir -p vlm_wam_50task && cd vlm_wam_50task
git clone https://github.com/svinci66/fastwm_C2R.git repo
cd repo

# 2. Verify kit integrity (3,264 files)
(cd vlm_wam_50task_kit && sha256sum --quiet -c RELEASE_SHA256SUMS && echo "KIT OK")

# 3. Download 50-task Clean demos (reuses existing shared zips read-only) + FastWAM step_136320.pt
bash server_scripts/start_download.sh

# Optional: switch to mirror if HuggingFace is slow
# HF_ENDPOINT=https://hf-mirror.com bash server_scripts/start_download.sh
```

Monitor progress:

```bash
tail -f /data/share/*/users/sj/vlm_wam_50task/download.log
```

Read-only check of existing conda environments and code trees (for generating `site.yaml`):

```bash
bash server_scripts/check_env.sh
```
