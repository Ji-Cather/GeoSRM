#!/bin/bash
# Pre-update deployment baseline for deployment-time experiments.
#
# This evaluates the initial policy before any online RM/PPO update. The output
# is independent of learned reward models and selection strategies; it only
# depends on BASE_POLICY, ORACLE_RM, DATASET, and TOTAL_T.

set -euo pipefail

source "$(dirname "$0")/../env.sh"

TOTAL_T="${TOTAL_T:-20}"
BASE_POLICY="${BASE_POLICY:-${model_root}/Llama-3.2-1B-Instruct/}"
ORACLE_RM="${ORACLE_RM:-${model_root}/Llama-3-OffsetBias-RM-8B}"
DATASET="${DATASET:-${data_root}/ultrafeedback_binarized}"

BASELINE_DIR="${BASELINE_DIR:-./checkpoint_online_ultraFB_deployment_baseline}"
RUN_DIR="$BASELINE_DIR"
LOG_DIR="./log"
mkdir -p "$RUN_DIR" "$LOG_DIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/online_deployment_baseline_${TIMESTAMP}.log"

if nvidia-smi --query-gpu=gpu_name --format=csv,noheader,nounits | grep -q A800; then
  TP_SIZE="${TP_SIZE:-4}"
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-48}"
else
  TP_SIZE="${TP_SIZE:-4}"
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-24}"
fi

BASE_GENERATION_FILE="$RUN_DIR/llama3.2-1b-ppo_baseline_output_generate_vllm_current_t=0.json"
BASE_ORACLE_FILE="$RUN_DIR/llama3.2-1b-ppo_baseline_rm_oracle_current_t=0.json"
BASE_SUMMARY_FILE="$RUN_DIR/baseline_reward_summary.json"

export WANDB_MODE=${wandb_mode}

{
  echo "Starting pre-update deployment baseline at $(date)"
  echo "Baseline dir: $RUN_DIR"
  echo "Base policy: $BASE_POLICY"
  echo "Oracle RM: $ORACLE_RM"

  export CUDA_VISIBLE_DEVICES="$GPU_NODES"
  python -m openrlhf.cli.online_batch_inference \
    --eval_task generate_vllm \
    --pretrain "$BASE_POLICY" \
    --max_new_tokens 1024 \
    --prompt_max_len 1024 \
    --max_samples 10000 \
    --dataset "$DATASET" \
    --dataset_split test_gen \
    --input_key messages \
    --apply_chat_template \
    --temperature 1.0 \
    --tp_size "$TP_SIZE" \
    --best_of_n 64 \
    --enable_prefix_caching \
    --max_num_seqs "$MAX_NUM_SEQS" \
    --iter 0 \
    --rollout_batch_size 10240 \
    --micro_batch_size 1 \
    --total_T "$TOTAL_T" \
    --current_t 0 \
    --output_path "$BASE_GENERATION_FILE"

  deepspeed --include=localhost:"$GPU_NODES" --master_port 27012 --module openrlhf.cli.online_batch_inference \
    --eval_task rm \
    --pretrain "$ORACLE_RM" \
    --bf16 \
    --max_len 4096 \
    --dataset "$BASE_GENERATION_FILE" \
    --dataset_probs 1.0 \
    --zero_stage 0 \
    --post_processor make_dataset \
    --micro_batch_size 1 \
    --total_T 1 \
    --current_t 0 \
    --output_path "$BASE_ORACLE_FILE"

  python - "$BASE_ORACLE_FILE" "$BASE_SUMMARY_FILE" <<'PY_SUMMARY'
import json
import statistics
import sys
from pathlib import Path

oracle_file = Path(sys.argv[1])
summary_file = Path(sys.argv[2])
all_rewards = []
prompt_mean_rewards = []

with oracle_file.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        rewards = [float(x) for x in item.get("rewards", [])]
        if not rewards:
            continue
        all_rewards.extend(rewards)
        prompt_mean_rewards.append(sum(rewards) / len(rewards))

summary = {
    "source_file": str(oracle_file),
    "metric": "mean oracle reward over all generated baseline responses",
    "avg_reward_t0": sum(all_rewards) / len(all_rewards) if all_rewards else None,
    "avg_prompt_reward_t0": sum(prompt_mean_rewards) / len(prompt_mean_rewards) if prompt_mean_rewards else None,
    "std_reward_t0": statistics.pstdev(all_rewards) if len(all_rewards) > 1 else 0.0,
    "n_prompts": len(prompt_mean_rewards),
    "n_rewards": len(all_rewards),
}

summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2))
PY_SUMMARY

  echo "Baseline generation: $BASE_GENERATION_FILE"
  echo "Baseline oracle rewards: $BASE_ORACLE_FILE"
  echo "Baseline reward summary: $BASE_SUMMARY_FILE"
  echo "Finished pre-update deployment baseline at $(date)"
} 2>&1 | tee -a "$LOG_FILE"
