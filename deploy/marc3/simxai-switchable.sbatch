#!/bin/bash
# Long-running SIMXAI deployment on MaRC3 with the in-UI model switcher.
# Needs backend/frontend images that contain the switcher. Submit: sbatch deploy/marc3/simxai-switchable.sbatch
#SBATCH --job-name=simxai
#SBATCH --account=fb_12
#SBATCH --partition=owner_fb12
#SBATCH --gres=gpu:a100_80gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --output=/masc_shared/in_fb_12/ag_bach/simxai/logs/slurm-%j.out

export SIMXAI_REPO=${SLURM_SUBMIT_DIR}
exec "$SIMXAI_REPO/deploy/marc3/start-switchable.sh"
