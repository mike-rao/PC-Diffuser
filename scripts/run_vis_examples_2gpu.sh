#!/bin/bash
# 2-GPU Grace variant of run_vis_examples.sh (original expects 5 GPUs)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export DIFFUSION_PLANNER="$REPO_ROOT/diffusion-planner-cbf"
export NUPLAN_DEVKIT_ROOT="$REPO_ROOT/nuplan-devkit"
export NUPLAN_DATA_ROOT="/scratch/user/michael_rao/nuplan/dataset"
export NUPLAN_MAPS_ROOT="$NUPLAN_DATA_ROOT/nuplan-v1.1/maps"
export NUPLAN_EXP_ROOT="$NUPLAN_DEVKIT_ROOT/exp"
export PYTHONPATH="$DIFFUSION_PLANNER${PYTHONPATH:+:$PYTHONPATH}"
export PC_DIFFUSER_METRICS=1
export PC_DIFFUSER_METRICS_DIR="$DIFFUSION_PLANNER/metrics_logs/vis_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$PC_DIFFUSER_METRICS_DIR"
echo "Safety metrics -> $PC_DIFFUSER_METRICS_DIR"

export HYDRA_FULL_ERROR=1
export VERBOSE=0
export VIZ_ENABLE=true
export CHALLENGE="closed_loop_reactive_agents"
export SPLIT="vis_example"
export SCENARIO_BUILDER="nuplan"
export DIST_ARG="worker=sequential"
export ARGS_FILE="$DIFFUSION_PLANNER/checkpoints/args.json"
export CKPT_FILE="$DIFFUSION_PLANNER/checkpoints/model.pth"
export RUN_SIM="$NUPLAN_DEVKIT_ROOT/nuplan/planning/script/run_simulation.py"
export LOG_DIR="$REPO_ROOT/logs/$(date +%-m-%-d)"
mkdir -p "$LOG_DIR" "$NUPLAN_EXP_ROOT"

# Probe which GPU ids PyTorch can actually initialize (GPU 1 previously failed).
# NOTE: must run on a GPU compute node (not login*). mapfile on empty stdout
# can yield a single empty element — filter those out.
mapfile -t _GPU_RAW < <(python - <<'PY'
import torch
ok = []
n = torch.cuda.device_count() if torch.cuda.is_available() else 0
for i in range(n):
    try:
        torch.zeros(1, device=f"cuda:{i}")
        ok.append(str(i))
    except Exception:
        pass
print("\n".join(ok))
PY
)
USABLE_GPUS=()
for g in "${_GPU_RAW[@]}"; do
  [[ -n "$g" ]] && USABLE_GPUS+=("$g")
done
if [ ${#USABLE_GPUS[@]} -eq 0 ]; then
  echo "ERROR: PyTorch sees no usable CUDA devices."
  echo "You are on $(hostname). Use a GPU node via srun/sbatch, not a login node."
  python -c 'import torch; print("cuda_available", torch.cuda.is_available(), "count", torch.cuda.device_count())'
  exit 1
fi
echo "Usable CUDA GPUs: ${USABLE_GPUS[*]}"

run_one() {
  local gpu=$1 method=$2
  local TS=$(date +%H-%M-%S)
  echo "[$(date +%H:%M:%S)] Starting $method (GPU $gpu)"
  CUDA_VISIBLE_DEVICES=$gpu bash "$REPO_ROOT/scripts/methods/${method}.sh" &> "$LOG_DIR/${TS}_${method}.log"
  echo "[$(date +%H:%M:%S)] Finished $method"
}

run_pair() {
  local g0=$1 m0=$2 g1=$3 m1=$4
  if [ ${#USABLE_GPUS[@]} -lt 2 ]; then
    run_one "${USABLE_GPUS[0]}" "$m0"
    run_one "${USABLE_GPUS[0]}" "$m1"
    return
  fi
  local TS=$(date +%H-%M-%S)
  echo "[$(date +%H:%M:%S)] Starting $m0 (GPU $g0) + $m1 (GPU $g1)"
  CUDA_VISIBLE_DEVICES=$g0 bash "$REPO_ROOT/scripts/methods/${m0}.sh" &> "$LOG_DIR/${TS}_${m0}.log" &
  local p0=$!
  CUDA_VISIBLE_DEVICES=$g1 bash "$REPO_ROOT/scripts/methods/${m1}.sh" &> "$LOG_DIR/${TS}_${m1}.log" &
  local p1=$!
  wait $p0 $p1
  echo "[$(date +%H:%M:%S)] Finished $m0 + $m1"
}

run_pair 0 vanilla 1 mpc_cbf
run_pair 0 safe_diffuser 1 guidance_demo
run_one "${USABLE_GPUS[0]}" pc_diffuser
echo "All vis methods finished. Logs in $LOG_DIR"
