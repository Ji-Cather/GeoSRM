#!/usr/bin/env python3
import os
import subprocess
import argparse
from datetime import datetime
from typing import List, Dict, Callable, Any, Tuple
import json

data_root = os.environ.get('data_root', f'{os.environ["HOME"]}/data/online_rhf_data')
model_root = os.environ.get('model_root', f'{os.environ["HOME"]}/modelscope/hub/models')


def run_command(cmd, env=None):
    """Run a command and return its output"""
    try:
        # Print command in red
        RED = "\033[91m"
        RESET = "\033[0m"
        print(f"\n{RED}Executing command:{RESET}")
        print(f"{RED}{cmd}{RESET}\n")

        result = subprocess.run(cmd, shell=True, check=True, text=True, env=env)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"Command failed with error: {e}")
        return False


def _checkpoint_has_head(ckpt_path, head_prefix="score"):
    """Check whether a saved checkpoint contains value-head weights.

    Supports safetensors (sharded index or single file) and legacy pytorch_model.bin.
    Returns False if the directory does not exist or no recognized checkpoint format is found.
    """
    from pathlib import Path
    ckpt = Path(ckpt_path)
    if not ckpt.is_dir():
        return False
    # safetensors shard index
    idx = ckpt / "model.safetensors.index.json"
    if idx.exists():
        with open(idx) as f:
            return f"{head_prefix}.weight" in json.load(f).get("weight_map", {})
    # single safetensors file
    st = ckpt / "model.safetensors"
    if st.exists():
        from safetensors import safe_open
        with safe_open(str(st), framework="pt") as f:
            return f"{head_prefix}.weight" in f.keys()
    # legacy pytorch bin
    bn = ckpt / "pytorch_model.bin"
    if bn.exists():
        import torch
        sd = torch.load(bn, map_location="cpu")
        return f"{head_prefix}.weight" in sd
    return False


def _get_rm_config(current_t):
    """Get reward model paths and parameters based on rm_size.

    Returns a dict with:
      pretrain_path  : SFT checkpoint (t=0) or online RM checkpoint (t>0)
      save_path      : online RM checkpoint directory for saving
      rm_name        : e.g. "qwen2.5-7b-rm"
      fd_sketch_size : default FD sketch size (= hidden_size / 4)
      ckpt_dir       : top-level online checkpoint directory
    """
    rm_size_lower = getattr(args, 'rm_size', '7b').lower()
    method = args.method
    rm_type = args.rm_type
    rm_strategy = args.rm_strategy

    # SFT initial checkpoint — use --rm_pretrain if provided, else default layout
    if getattr(args, 'rm_pretrain', None):
        sft_path = args.rm_pretrain
    else:
        sft_path = f"./checkpoint_ultraFB/qwen2.5-{rm_size_lower}-sft"

    rm_name = f"qwen2.5-{rm_size_lower}-rm"
    # Disambiguate ckpt_dir by damping strategy so runs with different f functions don't collide
    damping_strategy = getattr(args, 'rm_damping_strategy', 'linear') or 'linear'
    damping_suffix = f"_{damping_strategy}" if damping_strategy != "linear" else ""
    if method == 'dpo':
        # DPO recipe trains no online RM (oracle RM labels preferences),
        # so rm_type/damping don't apply — keep them out of the dir name
        ckpt_dir = f"./checkpoint_online_ultraFB_qwen2.5_{rm_size_lower}_dpo_{rm_strategy}"
    else:
        ckpt_dir = f"./checkpoint_online_ultraFB_qwen2.5_{rm_size_lower}_{method}_{rm_type}_{rm_strategy}{damping_suffix}"

    # Default FD sketch size = hidden_size / 4 per model architecture
    fd_sketch_size = {'1.5b': 384, '3b': 512, '7b': 896}.get(rm_size_lower, 896)

    # Optional sketch-size override: disambiguate ckpt_dir (matches wandb fd_d{m} naming)
    # so runs with different sketch sizes don't collide
    sketch_override = getattr(args, 'fd_sketch_size', None)
    if sketch_override:
        if rm_type != 'fd':
            print("Warning: --fd_sketch_size only applies to rm_type=fd, ignoring")
        else:
            fd_sketch_size = sketch_override
            ckpt_dir = f"{ckpt_dir}_d{sketch_override}"

    # Head-keep suffix: separate directory tree so headkeep runs never clobber baseline runs
    if method == "ppo" and rm_type == "fd" and getattr(args, "preserve_rm_head", False):
        ckpt_dir += "_headkeep"

    # No-init suffix: separate directory tree so no-init runs don't clobber baseline runs
    if getattr(args, "no_init_value_head", False):
        ckpt_dir += "_no_init"

    save_path = f"{ckpt_dir}/{rm_name}"

    if current_t == 0:
        pretrain_path = sft_path
    else:
        pretrain_path = save_path

    # Validate that the previous-round checkpoint actually contains a trained value head.
    # Without this check, a missing head would silently fall back to random init.
    if current_t > 0 and getattr(args, "preserve_rm_head", False):
        from pathlib import Path as _Path
        if not _Path(pretrain_path).exists():
            raise FileNotFoundError(
                f"[preserve_rm_head] t={current_t}: checkpoint not found: {pretrain_path}")
        if not _checkpoint_has_head(pretrain_path, "score"):
            raise FileNotFoundError(
                f"[preserve_rm_head] t={current_t}: no 'score.weight' in {pretrain_path}")

    return {
        'pretrain_path': pretrain_path,
        'save_path': save_path,
        'rm_name': rm_name,
        'fd_sketch_size': fd_sketch_size,
        'ckpt_dir': ckpt_dir,
        'rm_size_lower': rm_size_lower,
    }


def train_reward_model_dataset0(current_t, total_T, gpu_nodes, train_batch_size, **kwargs):
    """Train the reward model for the current iteration"""
    _rm = _get_rm_config(current_t)
    pretrain_path = _rm['pretrain_path']

    # Choose dataset based on current iteration
    # if current_t == 0:
    dataset_args = f"""--dataset {data_root}/ultrafeedback_binarized \\
     --train_split train_prefs \\
     --eval_split test_prefs \\"""
    # else:
    #     dataset_args = f"--dataset {_rm['ckpt_dir']}/llama3.2-1b-ppo_current_t={current_t - 1}_output_PPO_dataset.json \\"
    
    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    deepspeed --include=localhost:{gpu_nodes} --master_port 27009 --module openrlhf.cli.online_train_rm_head \\
     --save_path {_rm['save_path']} \\
     --save_steps -1 \\
     --logging_steps 1 \\
     --eval_steps -1 \\
     --train_batch_size 4 \\
     --micro_train_batch_size 1 \\
     --max_len 1024 \\
     --max_samples 4 \\
     --pretrain {pretrain_path} \\
     --bf16 \\
     --max_epochs 1 \\
     --zero_stage 0 \\
     --learning_rate 1e-3 \\
     {dataset_args}
     --apply_chat_template \\
     --chosen_key chosen \\
     --rejected_key rejected \\
     --flash_attn \\
     --packing_samples \\
     --wandb_project online_openrlhf_RM_ultraFB \\
     --total_T 1 \\
     --current_t 0 \\
     --t_length 1
    """
    # MLE: use all previous data to train the reward model
    return run_command(cmd)


def train_reward_model(current_t, total_T, gpu_nodes, train_batch_size, **kwargs):
    """Train the reward model for the current iteration"""
    _rm = _get_rm_config(current_t)

    for tt in range(1, current_t + 1):
        pretrain_path = _rm['pretrain_path']

        # Choose dataset based on current iteration
        if current_t == 0:
            dataset_args = f"""--dataset {data_root}/ultrafeedback_binarized \\
         --train_split train_prefs \\
         --eval_split test_prefs \\"""
        else:
            dataset_args = f"--dataset {_rm['ckpt_dir']}/llama3.2-1b-ppo_current_t={tt - 1}_output_PPO_dataset.json \\"

        cmd = f"""
        export CUDA_VISIBLE_DEVICES={gpu_nodes}
        deepspeed --include=localhost:{gpu_nodes} --master_port 27009 --module openrlhf.cli.online_train_rm_head \\
         --save_path {_rm['save_path']} \\
         --save_steps -1 \\
         --logging_steps 1 \\
         --eval_steps -1 \\
         --train_batch_size {4 if tt > 0 else 4} \\
         --micro_train_batch_size {1 if tt > 0 else 1} \\
         --max_len 1024 \\
         --max_samples {50000 if tt > 0 else 4} \\
         --pretrain {pretrain_path} \\
         --bf16 \\
         --max_epochs 1 \\
         --zero_stage 0 \\
         --learning_rate 1e-3 \\
         {dataset_args}
         --apply_chat_template \\
         --chosen_key chosen \\
         --rejected_key rejected \\
         --flash_attn \\
         --packing_samples \\
         --wandb_project online_openrlhf_RM_ultraFB \\
         --total_T 1 \\
         --current_t 0 \\
         --t_length 1
        """
    # MLE: use all previous data to train the reward model
    return run_command(cmd)


def train_reward_model_fd(current_t, total_T, gpu_nodes, train_batch_size, **kwargs):
    """Train the reward model using FD for the current iteration"""
    _rm = _get_rm_config(current_t)
    pretrain_path = _rm['pretrain_path']
    sketch_size = _rm['fd_sketch_size']
    record_approx_error_arg = ("     --record_approx_error \\\n") if getattr(args, 'record_approx_error', False) else ""

    # Head-keep: at t>0, pass --skip_value_head_init so the trained head is loaded from checkpoint
    # rather than reinitialized. At t=0, head is always randomly initialized (no prior head exists).
    keep_head = getattr(args, "preserve_rm_head", False)
    no_init_head = getattr(args, "no_init_value_head", False)
    head_init_arg = "--skip_value_head_init" if (keep_head and current_t > 0) or no_init_head else ""
    head_run_suffix = "_headkeep" if keep_head else ""
    if no_init_head:
        head_run_suffix += "_no_init"

    # Choose dataset based on current iteration
    if current_t == 0:
        dataset_args = f"""--dataset {data_root}/ultrafeedback_binarized \\
     --train_split train_prefs \\
     --eval_split test_prefs \\"""
    else:
        dataset_args = f"--dataset {_rm['ckpt_dir']}/llama3.2-1b-ppo_current_t={current_t - 1}_output_PPO_dataset.json \\"

    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    deepspeed --include=localhost:{gpu_nodes} --master_port 27009 --module openrlhf.cli.online_train_rm_head_fd \\
     --save_path {_rm['save_path']} \\
     --save_steps -1 \\
     --logging_steps 1 \\
     --eval_steps -1 \\
     --train_batch_size 4 \\
     --micro_train_batch_size 1 \\
     --max_len 1024 \\
     --max_samples {50000 if current_t > 0 else 4} \\
     --sketch_size {sketch_size} \\
     --lambda_reg 0.1 \\
     --learning_rate 1e-3 \\
     --pretrain {pretrain_path} {head_init_arg} \\
     --bf16 \\
     --max_epochs 1 \\
     --zero_stage 2 \\
{record_approx_error_arg}     {dataset_args}
     --apply_chat_template \\
     --chosen_key chosen \\
     --rejected_key rejected \\
     --flash_attn \\
     --packing_samples \\
     --wandb_project online_openrlhf_RM_ultraFB_fd \\
     --wandb_run_name train_reward_model_fd_d{sketch_size}{head_run_suffix} \\
     --total_T 1 \\
     --current_t 0
    """
    # FD: use only current data to train the reward model (no cross-round state persistence)
    return run_command(cmd)


def train_reward_model_hvp(current_t, total_T, gpu_nodes, train_batch_size, **kwargs):
    """Train the reward model using HVP for the current iteration"""
    _rm = _get_rm_config(current_t)
    pretrain_path = _rm['pretrain_path']
    always_cg_args = ("     --always_cg " + "\\\n") if args.rm_type == "hvp_always_cg" else ""
    hvp_run_suffix = "_always_cg" if args.rm_type == "hvp_always_cg" else ""
    if getattr(args, 'no_init_value_head', False):
        hvp_run_suffix += "_no_init"
    damping_strategy = getattr(args, 'rm_damping_strategy', 'linear') or 'linear'
    record_approx_error_arg = ("     --record_approx_error \\\n") if getattr(args, 'record_approx_error', False) else ""
    skip_head_init_arg = "--skip_value_head_init" if getattr(args, 'no_init_value_head', False) else ""

    # Choose dataset based on current iteration
    if current_t == 0:
        dataset_args = f"""--dataset {data_root}/ultrafeedback_binarized \\
     --train_split train_prefs \\
     --eval_split test_prefs \\"""
    else:
        dataset_args = f"--dataset {_rm['ckpt_dir']}/llama3.2-1b-ppo_current_t={current_t - 1}_output_PPO_dataset.json \\"

    # Append damping strategy to wandb_run_name for disambiguation
    wandb_suffix = f"_{damping_strategy}" if damping_strategy != "linear" else ""

    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    deepspeed --include=localhost:{gpu_nodes} --master_port 27009 --module openrlhf.cli.online_train_rm_head_hvp \\
     --save_path {_rm['save_path']} \\
     --save_steps -1 \\
     --logging_steps 1 \\
     --eval_steps -1 \\
     --train_batch_size 4 \\
     --micro_train_batch_size 1 \\
     --max_len 1024 \\
     --max_samples {50000 if current_t > 0 else 4} \\
     --damping 0.8 \\
     --damping_strategy {damping_strategy} \\
     --damping_growth_rate 100 \\
     --num_cg_steps 3 \\
     --use_hvp \\
{always_cg_args}{record_approx_error_arg}     --pretrain {pretrain_path} {skip_head_init_arg} \\
     --bf16 \\
     --max_epochs 1 \\
     --zero_stage 0 \\
     --learning_rate 1e-3 \\
     {dataset_args}
     --apply_chat_template \\
     --chosen_key chosen \\
     --rejected_key rejected \\
     --packing_samples \\
     --wandb_project online_openrlhf_RM_ultraFB_hvp \\
     --wandb_run_name train_reward_model_hvp{hvp_run_suffix}_qwen2.5-{_rm['rm_size_lower']}{wandb_suffix} \\
     --total_T 1 \\
     --current_t 0
    """
    # HVP: use only current data to train the reward model
    return run_command(cmd)


def train_reward_model_newton(current_t, total_T, gpu_nodes, train_batch_size, **kwargs):
    """Train the reward model using full Hessian (Newton) for the current iteration.

    Uses a small lambda_reg (0.01) purely for numerical stability — no lambda scheduling,
    so the update is essentially a pure Newton step: (0.01*I + 0.99*H)^{-1} (-g) ≈ H^{-1}(-g).
    """
    _rm = _get_rm_config(current_t)
    pretrain_path = _rm['pretrain_path']

    # Choose dataset based on current iteration
    if current_t == 0:
        dataset_args = f"""--dataset {data_root}/ultrafeedback_binarized \\
     --train_split train_prefs \\
     --eval_split test_prefs \\"""
    else:
        dataset_args = f"--dataset {_rm['ckpt_dir']}/llama3.2-1b-ppo_current_t={current_t - 1}_output_PPO_dataset.json \\"

    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    deepspeed --include=localhost:{gpu_nodes} --master_port 27009 --module openrlhf.cli.online_train_rm_head_newton \\
     --save_path {_rm['save_path']} \\
     --save_steps -1 \\
     --logging_steps 1 \\
     --eval_steps -1 \\
     --train_batch_size 4 \\
     --micro_train_batch_size 1 \\
     --max_len 1024 \\
     --max_samples {50000 if current_t > 0 else 4} \\
     --lambda_reg 0.01 \\
     --hessian_decay 1.0 \\
     --learning_rate 1e-3 \\
     --pretrain {pretrain_path} \\
     --bf16 \\
     --max_epochs 1 \\
     --zero_stage 2 \\
     {dataset_args}
     --apply_chat_template \\
     --chosen_key chosen \\
     --rejected_key rejected \\
     --flash_attn \\
     --packing_samples \\
     --wandb_project online_openrlhf_RM_ultraFB_newton \\
     --wandb_run_name train_reward_model_newton_qwen2.5-{_rm['rm_size_lower']} \\
     --total_T 1 \\
     --current_t 0
    """
    # Newton: use only current data, full Hessian, pure Newton update (no SGD blending)
    return run_command(cmd)


def train_dpo(gpu_nodes, train_batch_size, current_t, **kwargs):
    """Train using DPO"""
    _rm = _get_rm_config(current_t)
    pretrain_path = f"{model_root}/Llama-3.2-1B-Instruct/" if current_t == 0 else f"{_rm['ckpt_dir']}/llama3.2-1b-dpo"
    
    # Choose dataset based on current iteration
    if current_t == 0:
        dataset_args = f"""--dataset {data_root}/ultrafeedback_binarized \\
     --train_split train_prefs \\
     --eval_split test_prefs \\"""
    else:
        dataset_args = f"--dataset {_rm['ckpt_dir']}/llama3.2-1b-dpo_current_t={current_t - 1}_output_DPO_dataset.json \\"
    
    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    deepspeed --include=localhost:{gpu_nodes} --master_port 27012 --module openrlhf.cli.train_dpo \\
       --save_path {_rm['ckpt_dir']}/llama3.2-1b-dpo \\
       --save_steps -1 \\
       --logging_steps 1 \\
       --eval_steps -1 \\
       --train_batch_size 4 \\
       --micro_train_batch_size 1 \\
       --pretrain {pretrain_path} \\
       --bf16 \\
       --max_epochs 1 \\
       --max_len 1024 \\
       --zero_stage 3 \\
       --learning_rate 5e-7 \\
       --beta 0.1 \\
       {dataset_args}
       --apply_chat_template \\
       --chosen_key chosen \\
       --rejected_key rejected \\
       --max_samples {args.dpo_initial_num} \\
       --flash_attn \\
       --load_checkpoint \\
       --wandb_project online_openrlhf_DPO_ultraFB
    """
    return run_command(cmd)


def train_ppo(gpu_nodes, train_batch_size, current_t, total_T, **kwargs):
    """Train using PPO with LoRA"""
    _rm = _get_rm_config(current_t)
    pretrain_path = f"{model_root}/Llama-3.2-1B-Instruct/" if current_t == 0 else f"{_rm['ckpt_dir']}/llama3.2-1b-rlhf_lora16_merged"
    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    deepspeed --include=localhost:{gpu_nodes} --master_port 27011 --module openrlhf.cli.train_ppo_online \
      --pretrain {pretrain_path} \
      --lora_rank 16 \
      --reward_pretrain {_rm['save_path']} \
      --save_path {_rm['ckpt_dir']}/llama3.2-1b-rlhf_lora16 \
      --save_steps -1 \
      --logging_steps 1 \
      --eval_steps -1 \
      --micro_train_batch_size 1 \
      --train_batch_size 4 \
      --micro_rollout_batch_size 1 \
      --rollout_batch_size 8 \
      --max_epochs 1 \
      --prompt_max_len 1024 \
      --generate_max_len 1024 \
      --zero_stage 2 \
      --bf16 \
      --actor_learning_rate 5e-7 \
      --critic_learning_rate 9e-6 \
      --init_kl_coef 0.01 \
      --prompt_data {data_root}/ultrafeedback_binarized \
      --prompt_split test_gen \
      --input_key messages \
      --apply_chat_template \
      --max_samples 10000 \
      --normalize_reward \
      --adam_offload \
      --flash_attn \
       --wandb_project online_openrlhf_PPO_ultraFB \
      --total_T {total_T} \
      --current_t {current_t}
    """
    if not run_command(cmd):
        return False
    
    # Merge PEFT PPO Model
    merge_cmd = f"python merge_peft.py --peft_path {_rm['ckpt_dir']}/llama3.2-1b-rlhf_lora16"
    return run_command(merge_cmd)


def generate_dpo_responses(gpu_nodes, tp_size, current_t, max_num_seqs, total_T, **kwargs):
    """Generate responses using the trained model"""
    _rm = _get_rm_config(current_t)
    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    python -m openrlhf.cli.online_batch_inference \
       --eval_task generate_vllm \
       --pretrain {_rm['ckpt_dir']}/llama3.2-1b-dpo \
       --max_new_tokens 1024 \
       --prompt_max_len 1024 \
       --max_samples 10000 \
       --dataset {data_root}/ultrafeedback_binarized \
       --dataset_split test_gen \
       --input_key messages \
       --apply_chat_template \
       --temperature 1.0 \
       --tp_size {tp_size} \
       --best_of_n 2 \
       --enable_prefix_caching \
       --max_num_seqs {max_num_seqs} \
       --iter 0 \
       --rollout_batch_size 10240 \
       --micro_batch_size 1 \
       --total_T {total_T} \
       --current_t {current_t} \
       --output_path {_rm['ckpt_dir']}/llama3.2-1b-dpo_output_generate_vllm_current_t={current_t}.json
    """
    return run_command(cmd)


def generate_ppo_responses(gpu_nodes, tp_size, current_t, total_T, max_num_seqs, **kwargs):
    """Generate responses using the PPO trained model"""
    _rm = _get_rm_config(current_t)
    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    python -m openrlhf.cli.online_batch_inference \
       --eval_task generate_vllm \
       --pretrain {_rm['ckpt_dir']}/llama3.2-1b-rlhf_lora16_merged \
       --max_new_tokens 1024 \
       --prompt_max_len 1024 \
       --max_samples 10000 \
       --dataset {data_root}/ultrafeedback_binarized \
       --dataset_split test_gen \
       --input_key messages \
       --apply_chat_template \
       --temperature 1.0 \
       --tp_size {tp_size} \
       --best_of_n 64 \
       --enable_prefix_caching \
       --max_num_seqs {max_num_seqs} \
       --iter 0 \
       --rollout_batch_size 10240 \
       --micro_batch_size 1 \
       --total_T {total_T} \
       --current_t {current_t} \
       --output_path {_rm['ckpt_dir']}/llama3.2-1b-rlhf_lora16_output_generate_vllm_current_t={current_t}.json
    """
    return run_command(cmd)


# use oracle RM to generate dataset
def evaluate_dpo_responses(gpu_nodes, current_t, total_T, **kwargs):
    """Evaluate the generated responses using the oracle reward model"""
    _rm = _get_rm_config(current_t)
    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    deepspeed --include=localhost:{gpu_nodes} --master_port 27012 --module openrlhf.cli.online_batch_inference \
       --eval_task rm \
       --pretrain {model_root}/Llama-3-OffsetBias-RM-8B \
       --bf16 \
       --max_len 4096 \
       --dataset {_rm['ckpt_dir']}/llama3.2-1b-dpo_output_generate_vllm_current_t={current_t}.json  \
       --dataset_probs 1.0 \
       --zero_stage 0 \
       --post_processor make_dataset \
       --micro_batch_size 1 \
       --total_T 1 \
       --current_t 0 \
       --output_path {_rm['ckpt_dir']}/llama3.2-1b-dpo_rm_oracle_current_t={current_t}.json
    """
    return run_command(cmd)


# use oracle RM to generate dataset
def evaluate_ppo_responses(gpu_nodes, current_t, total_T, **kwargs):
    """Evaluate the PPO generated responses using the oracle reward model"""
    _rm = _get_rm_config(current_t)
    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    deepspeed --include=localhost:{gpu_nodes} --master_port 27012 --module openrlhf.cli.online_batch_inference \
       --eval_task rm \
       --pretrain {model_root}/Llama-3-OffsetBias-RM-8B \
       --bf16 \
       --max_len 4096 \
       --dataset {_rm['ckpt_dir']}/llama3.2-1b-rlhf_lora16_output_generate_vllm_current_t={current_t}.json  \
       --dataset_probs 1.0 \
       --zero_stage 0 \
       --post_processor make_dataset \
       --micro_batch_size 1 \
       --total_T 1 \
       --current_t 0 \
       --output_path {_rm['ckpt_dir']}/llama3.2-1b-ppo_rm_oracle_current_t={current_t}.json
    """
    return run_command(cmd)


def reward_dataset_ppo(gpu_nodes, current_t, total_T, **kwargs):
    """Create the dataset using PPO's generation and current reward model for the current iteration"""
    _rm = _get_rm_config(current_t)
    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    deepspeed --include=localhost:{gpu_nodes} --master_port 27012 --module openrlhf.cli.online_batch_inference \
       --eval_task rm \
       --pretrain {_rm['save_path']} \
       --bf16 \
       --max_len 1024 \
       --dataset {_rm['ckpt_dir']}/llama3.2-1b-rlhf_lora16_output_generate_vllm_current_t={current_t}.json  \
       --dataset_probs 1.0 \
       --zero_stage 0 \
       --post_processor make_dataset \
       --micro_batch_size 1 \
       --total_T 1 \
       --current_t 0 \
       --output_path {_rm['ckpt_dir']}/llama3.2-1b-ppo_rm_evaluated_current_t={current_t}.json
    """
    return run_command(cmd)


def reward_dataset_dpo(gpu_nodes, current_t, total_T, **kwargs):
    """Create the dataset using DPO's generation and current reward model for the current iteration"""
    _rm = _get_rm_config(current_t)
    cmd = f"""
    export CUDA_VISIBLE_DEVICES={gpu_nodes}
    deepspeed --include=localhost:{gpu_nodes} --master_port 27012 --module openrlhf.cli.online_batch_inference \
       --eval_task rm \
       --pretrain {model_root}/Llama-3-OffsetBias-RM-8B \
       --bf16 \
       --max_len 1024 \
       --dataset {_rm['ckpt_dir']}/llama3.2-1b-dpo_output_generate_vllm_current_t={current_t}.json  \
       --dataset_probs 1.0 \
       --zero_stage 0 \
       --post_processor make_dataset \
       --micro_batch_size 1 \
       --total_T 1 \
       --current_t 0 \
       --output_path {_rm['ckpt_dir']}/llama3.2-1b-dpo_rm_evaluated_current_t={current_t}.json
    """
    return run_command(cmd)


def collect_dpo_results(current_t, **kwargs):
    """Collect and save results from the current iteration"""
    _rm = _get_rm_config(current_t)
    cmd = f"""python -m openrlhf.utils.collect_results \
        --score_file {_rm['ckpt_dir']}/llama3.2-1b-dpo_current_t={current_t}_output_DPO_dataset.json"""
    
    # Run command and capture output
    try:
        output = subprocess.check_output(cmd, shell=True, text=True)
        # Extract mean score from output
        mean_score = float(output.strip().split(": ")[-1])
        
        # Save to results file
        results_file = f"{_rm['ckpt_dir']}/mean_scores.txt"
        with open(results_file, "a") as f:
            f.write(f"Iteration {current_t}, mean of chosen and rejected scores: {mean_score:.4f}\n")
        
        return True
    except Exception as e:
        print(f"Failed to collect results: {e}")
        return False


def collect_results(current_t, **kwargs):
    """Collect and save results from the current iteration"""
    _rm = _get_rm_config(current_t)
    cmd = f"""python -m openrlhf.utils.collect_results \
        --score_file {_rm['ckpt_dir']}/llama3.2-1b-ppo_current_t={current_t}_output_PPO_dataset.json"""
    
    # Run command and capture output
    try:
        output = subprocess.check_output(cmd, shell=True, text=True)
        # Extract mean score from output
        mean_score = float(output.strip().split(": ")[-1])
        
        # Save to results file
        results_file = f"{_rm['ckpt_dir']}/mean_scores.txt"
        with open(results_file, "a") as f:
            f.write(f"Iteration {current_t}, mean of chosen and rejected scores: {mean_score:.4f}\n")
        
        return True
    except Exception as e:
        print(f"Failed to collect results: {e}")
        return False


def generate_final_dataset_dpo(current_t, **kwargs):
    """Generate the final dataset by comparing rewards and converting to the required format"""
    _rm = _get_rm_config(current_t)
    # Compare rewards
    compare_cmd = f"""python -m openrlhf.utils.compare_rewarded_outputs \
        --eval_file {_rm['ckpt_dir']}/llama3.2-1b-dpo_rm_evaluated_current_t={current_t}.json \
        --true_file {_rm['ckpt_dir']}/llama3.2-1b-dpo_rm_oracle_current_t={current_t}.json \
        --output_file {_rm['ckpt_dir']}/llama3.2-1b-dpo_rm_current_t={current_t}_comparison.json"""
    
    if not run_command(compare_cmd):
        return False
    
    # Convert to dataset
    convert_cmd = f"""python -m openrlhf.utils.convert_to_dataset \
        --eval_file {_rm['ckpt_dir']}/llama3.2-1b-dpo_rm_evaluated_current_t={current_t}.json \
        --true_file {_rm['ckpt_dir']}/llama3.2-1b-dpo_rm_oracle_current_t={current_t}.json \
        --output_file {_rm['ckpt_dir']}/llama3.2-1b-dpo_current_t={current_t}_output_DPO_dataset.json \
        --strategy {args.rm_strategy}"""
    
    if not run_command(convert_cmd):
        return False
    
    # Collect results after dataset generation
    return collect_dpo_results(current_t)


def generate_final_dataset(current_t, **kwargs):
    """Generate the final dataset by comparing rewards and converting to the required format"""
    _rm = _get_rm_config(current_t)
    # Compare rewards
    compare_cmd = f"""python -m openrlhf.utils.compare_rewarded_outputs \
        --eval_file {_rm['ckpt_dir']}/llama3.2-1b-ppo_rm_evaluated_current_t={current_t}.json \
        --true_file {_rm['ckpt_dir']}/llama3.2-1b-ppo_rm_oracle_current_t={current_t}.json \
        --output_file {_rm['ckpt_dir']}/llama3.2-1b-ppo_rm_current_t={current_t}_comparison.json"""
    
    if not run_command(compare_cmd):
        return False
    
    # Convert to dataset
    convert_cmd = f"""python -m openrlhf.utils.convert_to_dataset \
        --eval_file {_rm['ckpt_dir']}/llama3.2-1b-ppo_rm_evaluated_current_t={current_t}.json \
        --true_file {_rm['ckpt_dir']}/llama3.2-1b-ppo_rm_oracle_current_t={current_t}.json \
        --output_file {_rm['ckpt_dir']}/llama3.2-1b-ppo_current_t={current_t}_output_PPO_dataset.json \
        --strategy {args.rm_strategy}"""
    
    if not run_command(convert_cmd):
        return False
    
    # Collect results after dataset generation
    return collect_results(current_t)


def execute_step(step_name: str, step_params: Dict[str, Any], step_functions: Dict[str, Callable]) -> bool:
    """Execute a single step in the pipeline"""
    if step_name not in step_functions:
        print(f"Unknown step: {step_name}")
        return False
    
    time_current = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    RED = "\033[91m***"
    RESET = "\033[0m"
    print(f"\n{time_current} {RED}Executing step: {step_name}{RESET}")
    
    return step_functions[step_name](**step_params)


def process_recipe(recipe: List) -> List[Dict[str, Any]]:
    """Process recipe list into a list of step configurations
    
    Args:
        recipe: Recipe in format like ["SFT", ["RM", "PPO"]*5]
    
    Returns:
        List of dicts containing step name and current_t info
    
    Example input/output:
        Input: ["SFT", ["RM", "PPO", "generate"]*2]
        Output: [
            {"name": "SFT", "current_t": 0},
            {"name": "RM", "current_t": 0},
            {"name": "PPO", "current_t": 0}, 
            {"name": "generate", "current_t": 0},
            {"name": "RM", "current_t": 1},
            {"name": "PPO", "current_t": 1},
            {"name": "generate", "current_t": 1}
        ]
    """
    processed_steps = []
    current_t = 0
    
    for step in recipe:
        if isinstance(step, list):
            # For repeated steps, add them with current_t
            for sub_step in step:
                processed_steps.append({
                    "name"     : sub_step,
                    "current_t": current_t
                })
            # Increment current_t after completing all steps in the list
            current_t += 1
        else:
            # For single steps, add them with current_t
            processed_steps.append({
                "name"     : step,
                "current_t": current_t
            })
    
    return processed_steps


def save_recipe_checkpoint(checkpoint_dir: str, recipe: List, current_step: int):
    """Save the current recipe progress to a checkpoint file"""
    checkpoint_file = os.path.join(checkpoint_dir, "recipe_checkpoint.json")
    checkpoint_data = {
        "rlhf_recipe" : recipe,
        "current_step": current_step
    }
    with open(checkpoint_file, "w") as f:
        json.dump(checkpoint_data, f, indent=2)


def load_recipe_checkpoint(checkpoint_dir: str) -> Tuple[List, int]:
    """Load the recipe progress from checkpoint file if it exists"""
    checkpoint_file = os.path.join(checkpoint_dir, "recipe_checkpoint.json")
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, "r") as f:
            checkpoint_data = json.load(f)
        return checkpoint_data["rlhf_recipe"], checkpoint_data["current_step"]
    return None, None


def run_rlhf_recipe(args, rlhf_recipe, step_functions):
    # Get GPU configuration from environment variables (set in env.sh)
    gpu_nodes = os.environ.get("gpu_nodes", "4,5,6,7")
    train_batch_size = int(os.environ.get("train_batch_size", "4"))
    tp_size = int(os.environ.get("tp_size", "4"))
    max_num_seqs = int(os.environ.get("max_num_seqs", "48"))
    
    # Create checkpoint directory if it doesn't exist
    _rm = _get_rm_config(0)
    checkpoint_dir = _rm['ckpt_dir']
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Try to load checkpoint
    saved_recipe, saved_step = load_recipe_checkpoint(checkpoint_dir)
    if saved_recipe is not None:
        if saved_recipe == rlhf_recipe:
            print(f"\nResuming from step {saved_step}")
            start_step = saved_step
        else:
            print("\nWarning: Saved recipe differs from current recipe. Starting from beginning.")
            start_step = 0
    else:
        print("\nNo checkpoint. Starting from the beginning")
        start_step = 0
    
    # Process recipe
    recipe_steps = process_recipe(rlhf_recipe)
    current_t = -1
    # print(recipe_steps)
    
    RED = "\033[91m"
    RESET = "\033[0m"
    print(f"\n{RED}Recipe Steps: {recipe_steps}{RESET}")
    for step_idx, step in enumerate(recipe_steps):
        print(step_idx, step)
    
    # Execute recipe steps
    for step_idx, step in enumerate(recipe_steps):
        # Skip steps before the saved checkpoint
        if step_idx < start_step:
            continue
        
        # Only process steps within the requested iteration range
        if args.start_t <= step["current_t"] < args.stop_t:
            # Print iteration header when starting a new iteration
            if step["current_t"] != current_t:
                current_t = step["current_t"]
                time_current = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"\n=== Starting iteration {current_t}/{args.stop_t} at {time_current} ===")
            
            # Prepare step parameters
            step_params = {
                "current_t"       : step["current_t"],
                "total_T"         : args.total_T,
                "gpu_nodes"       : gpu_nodes,
                "train_batch_size": train_batch_size,
                "tp_size"         : tp_size,
                "max_num_seqs"    : max_num_seqs
            }
            
            # Execute the step
            if not execute_step(step["name"], step_params, step_functions):
                print(f"Failed at step {step['name']} in iteration {step['current_t']}")
                return
            
            # Save checkpoint after successful step execution
            save_recipe_checkpoint(checkpoint_dir, rlhf_recipe, step_idx + 1)
            
            # Print iteration footer when all steps in the iteration are complete
            if step == recipe_steps[-1] or recipe_steps[recipe_steps.index(step) + 1]["current_t"] != current_t:
                time_current = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"\n=== Completed iteration {current_t}/{args.stop_t} at {time_current} ===")


def main():
    global args
    parser = argparse.ArgumentParser(description='Online RLHF Pipeline for LLaMA 3.2 1B with UltraFeedback')
    parser.add_argument('--total_T', type=int, default=50, help='Total number of iterations')
    parser.add_argument('--start_t', type=int, default=0, help='Starting iteration')
    parser.add_argument('--stop_t', type=int, default=30, help='Stopping iteration')
    parser.add_argument('--dpo_initial_num', type=int, default=1000, help='Initial num of samples for train dpo.')
    parser.add_argument('--method', choices=['dpo', 'ppo'], default='ppo', help='Training method (DPO or PPO)')
    parser.add_argument('--rm_type', choices=['regular', 'hvp', 'hvp_always_cg', 'fd', 'newton'], default='hvp', help='Reward model training type')
    parser.add_argument('--rm_strategy', choices=['best_worst', 'best_second', 'best_quartile', 'random'],
                        default='best_worst', help='Strategy for generating preference dataset')
    parser.add_argument('--rm_size', choices=['1.5b', '3b', '7b'], default='7b',
                        help='Reward model size (controls checkpoint paths and FD sketch size)')
    parser.add_argument('--fd_sketch_size', type=int, default=None,
                        help='Override FD sketch size m (default: hidden_size / 4 per model, '
                             'i.e. 1.5B->384, 3B->512, 7B->896). When set, ckpt_dir gets a '
                             '_d{m} suffix so runs with different sketch sizes do not collide. '
                             'Only used when rm_type is fd.')
    parser.add_argument('--rm_pretrain', type=str, default=None,
                        help='Initial RM checkpoint path (SFT). Default: ./checkpoint_ultraFB/qwen2.5-{rm_size}-sft')
    parser.add_argument('--rm_damping_strategy', type=str,
                        choices=['', 'constant', 'log', 'linear', 'square', 'cosine'],
                        default='linear',
                        help='Damping schedule f(t/T) for HVP (Section 6.1 of Li2025). '
                             'Used only when rm_type is hvp / hvp_always_cg.')
    parser.add_argument('--record_approx_error', action='store_true', default=False,
                        help='Record HVP matrix approximation error metrics (E_rel, E_sol, cosine, trace_ratio) '
                             'at every RM training step. Adds per-step full-Hessian overhead.')
    parser.add_argument('--preserve_rm_head', action='store_true', default=False,
                        help='Keep the trained value head across iterations (FD only, opt-in). '
                             'When set, ckpt_dir gets a _headkeep suffix and t>0 loads the '
                             'previous round head instead of reinitializing it.')
    parser.add_argument('--no_init_value_head', action='store_true', default=False,
                        help='Skip random re-initialization of the value head at each RM training step. '
                             'When set, passes --skip_value_head_init to the underlying training script, '
                             'so the head weights are loaded from --pretrain as-is (useful when the '
                             'checkpoint already contains a trained head).')
    args = parser.parse_args()
    
    '''
    Generate Online_RLHF_Pipeline recipe.
    
    Recipe Format:
    1. A recipe is a list that can contain two types of elements:
       - Single step: A string representing a single step (e.g., "SFT")
       - Step group: A list of strings representing a group of steps that belong to one iteration
    
    2. Recipe Processing Rules:
       - Single steps will be executed at the current iteration (current_t)
       - Step groups (list) will be executed sequentially, and current_t will increment after all steps in the group are completed
    
    3. Example Recipes:
       a) PPO + HVP:
          ["SFT"] + [["RM", "PPO", "generate", "evaluate", "rewarding", "generate_dataset", "collect_results"]] * stop_t
          - "SFT" runs at t=0
          - Each list of steps runs as a group, incrementing current_t after completion
       
       b) DPO:
          ["SFT"] + [["DPO", "generate", "evaluate", "rewarding", "generate_dataset", "collect_results"]] * stop_t
          - "SFT" runs at t=0
          - DPO groups repeat for stop_t iterations
    
    You can modify the recipe to add or remove steps easily by following this format!
    '''
    ################################################################
    if args.method == 'ppo':
        if args.rm_type == 'hvp' or args.rm_type == 'hvp_always_cg' or args.rm_type == 'fd' or args.rm_type == 'newton':
            rlhf_recipe = ["SFT"] + [["RM", "PPO", "generate", "evaluate", "rewarding", "generate_dataset", "collect_results"]] * args.stop_t
        elif args.rm_type == 'regular':
            # rlhf_recipe = ["SFT"] + [["RM", "PPO", "generate", "evaluate", "rewarding", "generate_dataset", "collect_results"]] * args.stop_t
            rlhf_recipe = ["SFT"] + \
                          [["RM0", "PPO", "generate", "evaluate", "rewarding", "generate_dataset", "collect_results"]] + \
                          [["RM0", "RM", "PPO", "generate", "evaluate", "rewarding", "generate_dataset", "collect_results"]] * (args.stop_t - 1)
        else:
            raise ValueError(f"Unknown RM type: {args.rm_type}")
    # elif args.method == 'dpo':
    #     rlhf_recipe = ["SFT"] + ["DPO"] + [["generate", "evaluate"]] * args.stop_t
    elif args.method == 'dpo':
        rlhf_recipe = ["SFT"] + [["DPO", "generate", "evaluate", "rewarding", "generate_dataset", "collect_results"]] * args.stop_t
    else:
        raise ValueError(f"Unknown method: {args.method}")
    #################################################################
    
    # print rlhf_recipe with red color:
    RED = "\033[91m"
    RESET = "\033[0m"
    print(f"\n{RED}Online RLHF Pipeline Recipe: {rlhf_recipe}{RESET}")
    
    step_functions = {
        "SFT"             : lambda **kwargs: True,  # Placeholder for SFT step (already SFT)
        "RM"              : train_reward_model_fd if args.rm_type == 'fd' else
                           (train_reward_model if args.rm_type == 'regular' else
                           (train_reward_model_newton if args.rm_type == 'newton' else 
                            train_reward_model_hvp)),
        "RM0"             : train_reward_model_dataset0,
        "PPO"             : train_ppo,
        "DPO"             : train_dpo,
        "generate"        : generate_ppo_responses if args.method == 'ppo' else generate_dpo_responses,
        "evaluate"        : evaluate_ppo_responses if args.method == 'ppo' else evaluate_dpo_responses,
        "rewarding"       : reward_dataset_ppo if args.method == 'ppo' else reward_dataset_dpo,
        "generate_dataset": generate_final_dataset if args.method == 'ppo' else generate_final_dataset_dpo,
        "collect_results" : collect_results if args.method == 'ppo' else collect_dpo_results,
    }
    
    run_rlhf_recipe(args, rlhf_recipe, step_functions)


if __name__ == "__main__":
    main()
