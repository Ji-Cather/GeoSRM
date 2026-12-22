#!/usr/bin/env python3
"""
Active Learning Pipeline for Nectar dataset (berkeley-nest/Nectar)
Supports multiple methods (Lee2025multiple):
  - maupo: M-AUPO active context selection (Theorem G.2)
             x_t = argmax_x f_t(x, S_K(x))
             Exact OMD with full d×d Hessian — no FD-sketch approximation.
  - fd_multiset: Algorithm 3 — Multi-Set FD with rank breaking
             Uses FD sketch approximation (sketch_size m is meaningful here).
             Passively processes ALL contexts in each batch.
  - fd_active: Algorithm 3 + M-AUPO active context selection
             Combines FD sketch approximation with active context selection.
             Scores all contexts via FD-sketch uncertainty, selects best one.
             O(m²d) per solve instead of O(d³) for full Hessian.

Usage:
  python pipeline/Nectar/qwen/online_active_rlhf_pipeline.py \
      --method maupo \
      --pretrain {model_root}/Qwen2.5-7B-Instruct \
      --wandb_key <KEY> \
      --lambda_reg 0.1 \
      --K_max 7

  python pipeline/Nectar/qwen/online_active_rlhf_pipeline.py \
      --method fd_multiset \
      --pretrain {model_root}/Qwen2.5-3B-Instruct \
      --wandb_key <KEY> \
      --sketch_size 512 \
      --lambda_reg 0.1 \
      --K_max 7

  python pipeline/Nectar/qwen/online_active_rlhf_pipeline.py \
      --method fd_active \
      --pretrain {model_root}/Qwen2.5-1.5B-Instruct \
      --wandb_key <KEY> \
      --sketch_size 384 \
      --lambda_reg 0.1 \
      --K_max 7
"""
import os
import subprocess
import argparse
from datetime import datetime
import random

data_root = os.environ.get('data_root', f'{os.environ["HOME"]}/data/online_rhf_data')
model_root = os.environ.get('model_root', f'{os.environ["HOME"]}/modelscope/hub/models')


def get_random_port():
    """Generate a random port number between 20000 and 65535"""
    return random.randint(20000, 65535)


def run_command(cmd, env=None):
    """Run a command and return its output"""
    try:
        RED = "\033[91m"
        RESET = "\033[0m"
        print(f"\n{RED}Executing command:{RESET}")
        print(f"{RED}{cmd}{RESET}\n")

        result = subprocess.run(cmd, shell=True, check=True, text=True, env=env)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"Command failed with error: {e}")
        return False



def get_model_tag(pretrain_path):
    """Extract model tag from pretrain path for naming checkpoints and wandb runs.
    e.g. {model_root}/Qwen2.5-7B-Instruct -> qwen2.5-7b-instruct
         {model_root}/Qwen2.5-1.5B-Instruct -> qwen2.5-1.5b-instruct
    """
    basename = os.path.basename(pretrain_path.rstrip('/'))
    return basename.lower()


def train_reward_model_active_maupo(gpu_nodes, train_batch_size, args):
    """Train the reward model using M-AUPO (Theorem G.2: active context selection + exact OMD-RB).
    Paper-correct implementation: no FD-sketch approximation, full d×d Hessian."""
    model_tag = get_model_tag(args.pretrain)
    save_path = args.save_path or f"./checkpoint_nectar/{model_tag}-rm-active-maupo-K{args.K_max}"
    wandb_project = args.wandb_project or f"openrlhf_RM_nectar_{model_tag}_active"

    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    deepspeed --include=localhost:{gpu_nodes} --master_port {get_random_port()} --module openrlhf.cli.active_train_rm_head_maupo \
     --save_path {save_path} \
     --save_steps -1 \
     --logging_steps 1 \
     --eval_steps 100 \
     --train_batch_size {train_batch_size} \
     --micro_train_batch_size 4 \
     --max_len 1024 \
     --max_samples {args.max_samples} \
     --max_select_samples {args.max_select_samples} \
     --lambda_reg {args.lambda_reg} \
     --K_max {args.K_max} \
     --pretrain {args.pretrain} \
     --bf16 \
     --max_epochs {args.max_epochs} \
     --zero_stage 0 \
     --learning_rate 1e-3 \
     --dataset {args.dataset} \
     --score_type maupo_uncertainty \
     --train_split train \
     --eval_split train \
     --apply_chat_template \
     --flash_attn \
     --seed {args.seed} \
     --use_wandb {args.wandb_key} \
     --wandb_run_name {model_tag}-maupo-K{args.K_max}-T{args.max_select_samples} \
     --wandb_project {wandb_project}
    """
    return run_command(cmd)


def train_reward_model_active_fd_multiset(gpu_nodes, train_batch_size, args):
    """Train the reward model using Algorithm 3: Multi-set FD with rank breaking"""
    model_tag = get_model_tag(args.pretrain)
    save_path = args.save_path or f"./checkpoint_nectar/{model_tag}-rm-active-multiset-K{args.K_max}-d{args.sketch_size}"
    wandb_project = args.wandb_project or f"openrlhf_RM_nectar_{model_tag}_active"

    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    deepspeed --include=localhost:{gpu_nodes} --master_port {get_random_port()} --module openrlhf.cli.active_train_rm_head_fd_multiset \
     --save_path {save_path} \
     --save_steps -1 \
     --logging_steps 1 \
     --eval_steps 100 \
     --train_batch_size {train_batch_size} \
     --micro_train_batch_size 4 \
     --max_len 1024 \
     --max_samples {args.max_samples} \
     --max_select_samples {args.max_select_samples} \
     --sketch_size {args.sketch_size} \
     --lambda_reg {args.lambda_reg} \
     --K_max {args.K_max} \
     --pretrain {args.pretrain} \
     --bf16 \
     --max_epochs {args.max_epochs} \
     --zero_stage 0 \
     --learning_rate 1e-3 \
     --dataset {args.dataset} \
     --score_type fd_multiset_uncertainty \
     --train_split train \
     --eval_split train \
     --apply_chat_template \
     --flash_attn \
     --seed {args.seed} \
     --use_wandb {args.wandb_key} \
     --wandb_run_name {model_tag}-fd-multiset-K{args.K_max}-d{args.sketch_size}-T{args.max_select_samples} \
     --wandb_project {wandb_project}
    """
    return run_command(cmd)


def train_reward_model_active_fd_active(gpu_nodes, train_batch_size, args):
    """Train the reward model using FD-Active: Algorithm 3 (FD sketch) + M-AUPO active context selection.
    Combines FD sketch approximation (O(m²d)) with active context selection (argmax f_t)."""
    model_tag = get_model_tag(args.pretrain)
    save_path = args.save_path or f"./checkpoint_nectar/{model_tag}-rm-active-fd-active-K{args.K_max}-d{args.sketch_size}"
    wandb_project = args.wandb_project or f"openrlhf_RM_nectar_{model_tag}_active"

    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    deepspeed --include=localhost:{gpu_nodes} --master_port {get_random_port()} --module openrlhf.cli.active_train_rm_head_fd_active \
     --save_path {save_path} \
     --save_steps -1 \
     --logging_steps 1 \
     --eval_steps 100 \
     --train_batch_size {train_batch_size} \
     --micro_train_batch_size 4 \
     --max_len 1024 \
     --max_samples {args.max_samples} \
     --max_select_samples {args.max_select_samples} \
     --sketch_size {args.sketch_size} \
     --lambda_reg {args.lambda_reg} \
     --K_max {args.K_max} \
     --pretrain {args.pretrain} \
     --bf16 \
     --max_epochs {args.max_epochs} \
     --zero_stage 0 \
     --learning_rate 1e-3 \
     --dataset {args.dataset} \
     --score_type fd_active_uncertainty \
     --train_split train \
     --eval_split train \
     --apply_chat_template \
     --flash_attn \
     --seed {args.seed} \
     --use_wandb {args.wandb_key} \
     --wandb_run_name {model_tag}-fd-active-multiset-K{args.K_max}-d{args.sketch_size}-T{args.max_select_samples} \
     --wandb_project {wandb_project}
    """
    return run_command(cmd)


def train_reward_model_active_uniform(gpu_nodes, train_batch_size, args):
    """Train the Uniform-Context+GreedyMax baseline (ablation).

    Context is selected uniformly at random. Assortment and OMD-RB update
    are identical to M-AUPO (ablation: isolates effect of context selection).
    """
    model_tag = get_model_tag(args.pretrain)
    save_path = args.save_path or f"./checkpoint_nectar/{model_tag}-rm-uniform-context-greedy-K{args.K_max}"
    wandb_project = args.wandb_project or f"openrlhf_RM_nectar_{model_tag}_active"

    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    deepspeed --include=localhost:{gpu_nodes} --master_port {get_random_port()} --module openrlhf.cli.active_train_rm_head_uniform \
     --save_path {save_path} \
     --save_steps -1 \
     --logging_steps 1 \
     --eval_steps 100 \
     --train_batch_size {train_batch_size} \
     --micro_train_batch_size 4 \
     --max_len 1024 \
     --max_samples {args.max_samples} \
     --max_select_samples {args.max_select_samples} \
     --lambda_reg {args.lambda_reg} \
     --K_max {args.K_max} \
     --pretrain {args.pretrain} \
     --bf16 \
     --max_epochs {args.max_epochs} \
     --zero_stage 0 \
     --learning_rate 1e-3 \
     --dataset {args.dataset} \
     --score_type uniform \
     --train_split train \
     --eval_split train \
     --apply_chat_template \
     --flash_attn \
     --seed {args.seed} \
     --use_wandb {args.wandb_key} \
     --wandb_run_name {model_tag}-uniform-ctx-greedy-K{args.K_max}-T{args.max_select_samples} \
     --wandb_project {wandb_project}
    """
    return run_command(cmd)


def main():
    RED = "\033[91m***"
    RESET = "\033[0m"

    parser = argparse.ArgumentParser(
        description='Active Learning Pipeline for Qwen2.5 with Nectar dataset'
    )
    parser.add_argument('--method', type=str, default='maupo',
                        choices=['maupo', 'fd_multiset', 'fd_active', 'uniform'],
                        help='Training method: M-AUPO (Thm G.2), Multi-Set FD (Algorithm 3), '
                             'FD-Active (Algorithm 3 + M-AUPO selection), '
                             'or Uniform-Context+GreedyMax ablation (random context + M-AUPO GreedyMax assortment)')
    parser.add_argument('--score_type', type=str, default=None,
                        choices=[None, 'maupo_uncertainty', 'fd_multiset_uncertainty',
                                 'fd_active_uncertainty', 'uniform', 'random'],
                        help='Scoring strategy for active learning '
                             '(auto-inferred from --method if not specified)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--wandb_key', type=str, default='XXXXX', help='Weights & Biases API key')
    parser.add_argument('--sketch_size', type=int, default=128, help='FD sketch size (m)')
    parser.add_argument('--lambda_reg', type=float, default=0.1, help='FD regularization (lambda)')
    parser.add_argument('--K_max', type=int, default=7,
                        help='Maximum assortment size K')
    # Aligned with Lee2025multiple Section 6.2: |X|=5000, T=20000
    parser.add_argument('--max_samples', type=int, default=5000,
                        help='Candidate pool size |X| (paper: 5000)')
    parser.add_argument('--max_select_samples', type=int, default=20000,
                        help='Total training rounds T (paper: 20000)')
    parser.add_argument('--max_epochs', type=int, default=4,
                        help='Max epochs: |X| × epochs ≈ T (5000 × 4 = 20000)')
    parser.add_argument('--pretrain', type=str,
                        default=f'{model_root}/Qwen2.5-7B-Instruct',
                        help='Pretrained model path')
    parser.add_argument('--dataset', type=str,
                        default='berkeley-nest/Nectar',
                        help='Dataset name or path (Nectar by default)')
    parser.add_argument('--save_path', type=str, default=None,
                        help='Checkpoint save path (auto-derived from model name if not set)')
    parser.add_argument('--wandb_project', type=str, default=None,
                        help='WandB project name (auto-derived from model name if not set)')

    args = parser.parse_args()

    # Auto-infer score_type from method if not explicitly provided
    if args.score_type is None:
        if args.method == 'maupo':
            args.score_type = 'maupo_uncertainty'
        elif args.method == 'fd_multiset':
            args.score_type = 'fd_multiset_uncertainty'
        elif args.method == 'fd_active':
            args.score_type = 'fd_active_uncertainty'
        elif args.method == 'uniform':
            args.score_type = 'uniform'

    # Get GPU configuration from environment variables (set in env.sh)
    gpu_nodes = os.environ.get("gpu_nodes", "0,1,2,3")
    train_batch_size = int(os.environ.get("train_batch_size", "32"))

    os.makedirs("./checkpoint_nectar", exist_ok=True)

    model_tag = get_model_tag(args.pretrain)
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n{current_time} {RED}Training Reward Model with Active Learning "
          f"(model={model_tag}, method={args.method}, score_type={args.score_type}, "
          f"K={args.K_max}){RESET}")

    if args.method == 'maupo':
        success = train_reward_model_active_maupo(gpu_nodes, train_batch_size, args)
    elif args.method == 'fd_multiset':
        success = train_reward_model_active_fd_multiset(gpu_nodes, train_batch_size, args)
    elif args.method == 'fd_active':
        success = train_reward_model_active_fd_active(gpu_nodes, train_batch_size, args)
    elif args.method == 'uniform':
        success = train_reward_model_active_uniform(gpu_nodes, train_batch_size, args)
    else:
        print(f"Invalid training method: {args.method}")
        return

    if not success:
        print(f"Failed to train reward model with method={args.method}")
        return


if __name__ == "__main__":
    main()
