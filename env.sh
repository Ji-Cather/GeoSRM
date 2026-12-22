#!/bin/bash
# Environment configuration for the online_RLHF project.
# Keep credentials, hostnames, and machine-specific paths outside this file.

# GPU configuration (set these before sourcing this file when needed).
export gpu_nodes="${gpu_nodes:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"

# CUDA / DeepSpeed configuration.
export CUDA_HOME="${CUDA_HOME:-}"
export DS_SKIP_CUDA_CHECK="${DS_SKIP_CUDA_CHECK:-0}"

# Local caches.
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${TMPDIR:-/tmp}/online_rlhf/triton}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${TMPDIR:-/tmp}/online_rlhf/torch_extensions}"
mkdir -p "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" 2>/dev/null

# Optional linker paths derived from the active environment.
if [[ -n "${CONDA_PREFIX:-}" && -d "$CONDA_PREFIX/lib/python3.9/site-packages/nvidia/cudnn/lib" ]]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.9/site-packages/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if [[ -d /usr/local/cuda/lib64/stubs ]]; then
    export LIBRARY_PATH="/usr/local/cuda/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi

# Project paths (set externally).
export model_root="${model_root:-}"
export data_root="${data_root:-}"

# Weights & Biases (set WANDB_API_KEY externally; never commit it here).
export wandb_key="${WANDB_API_KEY:-}"
export wandb_mode="${wandb_mode:-${WANDB_MODE:-}}"
export WANDB_MODE="${WANDB_MODE:-${wandb_mode:-}}"

# Hugging Face (set HF_TOKEN externally; never commit it here).
export huggingface_token="${HF_TOKEN:-}"
