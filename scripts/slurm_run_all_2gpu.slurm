#!/bin/bash
#SBATCH -J pc_all2gpu
#SBATCH -A 132702708605
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx:2
#SBATCH --mem=64G
#SBATCH -n 8
#SBATCH -t 2-00:00:00
#SBATCH -o /scratch/user/michael_rao/research/PC-Diffuser/logs/slurm-%j.out
#SBATCH -e /scratch/user/michael_rao/research/PC-Diffuser/logs/slurm-%j.err

set -euo pipefail
cd /scratch/user/michael_rao/research/PC-Diffuser
mkdir -p logs

echo "Host: $(hostname)"
echo "Job:  $SLURM_JOB_ID"
echo "Start: $(date)"
nvidia-smi -L || true

source /scratch/user/michael_rao/research/setup_env.sh
bash scripts/run_all_2gpu.sh

echo "End: $(date)"
echo "Summarize metrics (latest all_* dir):"
latest=$(ls -td diffusion-planner-cbf/metrics_logs/all_* 2>/dev/null | head -1 || true)
if [[ -n "${latest:-}" ]]; then
  echo "Metrics dir: $latest"
  python scripts/summarize_safety_metrics.py "$latest" || true
fi
