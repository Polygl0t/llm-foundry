#!/bin/bash -l

#############################################
# SLURM Job Configuration
#############################################
# Learn about SLURM sbatch options at:
# - https://slurm.schedmd.com/sbatch.html
#
# Learn about JUPITER (JSC) job submissions at:
# - https://apps.fz-juelich.de/jsc/hps/jupiter/index.html
#
# Quantizes each model folder to FP8 (quantize_fp8.py) and GGUF BF16/Q8_0/Q4_K_M
# (convert_gguf.py). Outputs are siblings of the model folder:
#   <model>-FP8/  <model>-BF16/  <model>-Q8_0/  <model>-Q4_K_M/
# Usage: sbatch quantize0.sh [MODEL_DIR ...]   (arguments replace the MODELS list below)
#############################################
#SBATCH --account=polyglot                  # <-- Change to your SLURM account
#SBATCH --partition=booster                 # <-- Change to your partition
#SBATCH --job-name=quants
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=06:00:00
#SBATCH --output=/e/project1/polyglot/klugecorrea1/Tucano3/quants/logs/quants-out.%j
#SBATCH --error=/e/project1/polyglot/klugecorrea1/Tucano3/quants/logs/quants-err.%j

set -eo pipefail

#############################################
# Working Directory Setup
#############################################

# Set this to the folder holding the scripts, .venv_quants, llama.cpp and logs
quants_dir="/e/project1/polyglot/klugecorrea1/Tucano3/quants"
mkdir -p "$quants_dir/logs"
cd "$quants_dir"
ulimit -c 0

# Model folders to quantize (each needs a config.json).
MODELS=(
    "/e/project1/polyglot/klugecorrea1/Tucano3/models/0.5B"
    "/e/project1/polyglot/klugecorrea1/Tucano3/models/1.5B"
    "/e/project1/polyglot/klugecorrea1/Tucano3/models/4B"
    "/e/project1/polyglot/klugecorrea1/Tucano3/models/35B-A3B"
    "/e/project1/polyglot/klugecorrea1/Tucano3/0.5B-instruct"
    "/e/project1/polyglot/klugecorrea1/Tucano3/1.5B-instruct"
    "/e/project1/polyglot/klugecorrea1/Tucano3/4B-instruct"
    "/e/project1/polyglot/klugecorrea1/Tucano3/35B-A3B-instruct"
    "/e/project1/polyglot/klugecorrea1/Tucano3/0.5B-think"
    "/e/project1/polyglot/klugecorrea1/Tucano3/1.5B-think"
    "/e/project1/polyglot/klugecorrea1/Tucano3/4B-think"
    "/e/project1/polyglot/klugecorrea1/Tucano3/35B-A3B-think"
)
[[ $# -gt 0 ]] && MODELS=("$@")

# Quantization settings.
gguf_types="BF16 Q8_0 Q4_K_M"
fp8_block_size=128
# "fp8", "gguf" or both. Not named STAGES: the module system already exports that.
RUN_STAGES="${RUN_STAGES:-fp8 gguf}"

#############################################
# Modules & Libraries Setup
#############################################

modules_script="/e/project1/polyglot/setup/jupiter_modules_2026.sh"
venv_dir="$quants_dir/.venv_quants"

echo "===== Loading modules ====="
source "$modules_script"
source "$venv_dir/bin/activate"

#############################################
# Environment Setup
#############################################

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export LLAMA_CPP_DIR="$quants_dir/llama.cpp"
export HF_HOME="$quants_dir/.cache"
export HF_HUB_OFFLINE=1  # compute nodes have no internet; the models are local paths
export TRANSFORMERS_OFFLINE=1
export TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR=1  # inference-only kernel, needs nvcc JIT

echo "===== Quantization ====="
echo "# [${SLURM_JOB_ID}] Job started on $SLURM_JOB_NODELIST at: $(date)"
echo "# [${SLURM_JOB_ID}] Using $SLURM_NNODES nodes, $SLURM_CPUS_PER_TASK CPUs"
echo "# [${SLURM_JOB_ID}] Venv dir: $venv_dir"
echo "# [${SLURM_JOB_ID}] Python executable: $(which python3) — $(python3 --version)"
echo "# [${SLURM_JOB_ID}] Stages: $RUN_STAGES"
echo "# [${SLURM_JOB_ID}] GGUF types: $gguf_types"
echo "# [${SLURM_JOB_ID}] FP8 block: ${fp8_block_size}x${fp8_block_size}"
echo "# [${SLURM_JOB_ID}] Models:"
printf '#     %s\n' "${MODELS[@]}"

for m in "${MODELS[@]}"; do
    [[ -f "$m/config.json" ]] || { echo "ERROR: no config.json in $m"; exit 1; }
done

[[ " $RUN_STAGES " == *" fp8 "* || " $RUN_STAGES " == *" gguf "* ]] \
    || { echo "ERROR: RUN_STAGES='$RUN_STAGES' selects nothing (use fp8 and/or gguf)"; exit 1; }

if [[ " $RUN_STAGES " == *" fp8 "* ]]; then
    python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('# GPU:', torch.cuda.get_device_name(0))"
fi

#############################################
# Main Job Execution
#############################################

quantize_one() {
    local model_dir
    local name
    local fp8_pid=""
    local gguf_pid=""
    local rc=0
    model_dir="$(realpath "$1")"
    name="$(basename "$(dirname "$model_dir")")-$(basename "$model_dir")"

    echo "===== $name ====="

    if [[ " $RUN_STAGES " == *" fp8 "* ]]; then
        if [[ -f "$model_dir-FP8/config.json" ]]; then
            echo "[$name] FP8 exists, skipping: $model_dir-FP8"
        else
            srun --ntasks=1 --exact --cpus-per-task=8 python3 "$quants_dir/quantize_fp8.py" \
                "$model_dir" "$model_dir-FP8" \
                --block-size "$fp8_block_size" \
                > >(tee "$quants_dir/logs/$name.fp8.${SLURM_JOB_ID:-local}.log") 2>&1 &
            fp8_pid=$!
        fi
    fi

    if [[ " $RUN_STAGES " == *" gguf "* ]]; then
        srun --ntasks=1 --exact --cpus-per-task=60 python3 "$quants_dir/convert_gguf.py" \
            "$model_dir" "$model_dir" \
            --per-type-dirs \
            --name "$name" \
            --types $gguf_types \
            --threads 60 \
            > >(tee "$quants_dir/logs/$name.gguf.${SLURM_JOB_ID:-local}.log") 2>&1 &
        gguf_pid=$!
    fi

    for pid in $fp8_pid $gguf_pid; do
        wait "$pid" || { echo "ERROR: [$name] step with PID $pid failed"; rc=1; }
    done

    chmod -R g+rX "$model_dir"-{FP8,BF16,Q8_0,Q4_K_M} 2>/dev/null || true  # save_pretrained writes 0600 files
    return "$rc"
}

failed=()
for m in "${MODELS[@]}"; do
    quantize_one "$m" || failed+=("$m")
done

#############################################
# End of Script
#############################################

echo "===== Done ====="
for m in "${MODELS[@]}"; do
    ls -d "$m"-{FP8,BF16,Q8_0,Q4_K_M} 2>/dev/null | xargs -r du -sh
done
if [[ ${#failed[@]} -gt 0 ]]; then
    echo "FAILED:"
    printf '    %s\n' "${failed[@]}"
fi

deactivate
echo "# [${SLURM_JOB_ID}] Job finished at: $(date)"
exit "${#failed[@]}"
