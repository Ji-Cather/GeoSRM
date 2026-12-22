# GeoSRM

English | [中文](README_zh.md)

Built on OpenRLHF, this project provides two experimental pipelines for active settings:

1. `pipeline/Nectar`: trains active reward models on the Nectar multi-response ranking dataset. No prior SFT stage is required; download the dataset and run the queues directly.
2. `pipeline/Ultrafeedback`: runs online RM + PPO/DPO pipelines on UltraFeedback Binarized. Run SFT for each target model before starting its queue.

Run all commands from the project root.

## 1. Environment setup

Install the dependencies:

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 \
  --extra-index-url https://download.pytorch.org/whl/cu121
MAX_JOBS=4 python -m pip install -r requirements.txt --no-build-isolation
```

PyTorch is installed first because `flash-attn` must compile against the active PyTorch/CUDA environment. Adjust `MAX_JOBS` to match the available system memory.

Configure the runtime environment. Keep paths and credentials in the current shell environment; do not write them back to `env.sh`:

```bash
export data_root=/absolute/path/to/datasets
export model_root=/absolute/path/to/models
export gpu_nodes=0,1,2,3
export CUDA_VISIBLE_DEVICES="$gpu_nodes"

# Optional: online experiment tracking and gated model downloads
export WANDB_API_KEY=your_wandb_key
export WANDB_ENTITY=your_wandb_entity
export HF_TOKEN=your_huggingface_token

source env.sh
```

Place the base models under `model_root` using the directory names expected by the scripts. For example:

```text
${model_root}/
├── Qwen2.5-1.5B-Instruct/
├── Qwen2.5-3B-Instruct/
├── Qwen2.5-7B-Instruct/
├── Llama-3.2-1B-Instruct/
└── Llama-3.2-3B-Instruct/
```

## 2. Download the datasets

The two pipelines read from the following local directories by default:

| Dataset | Hugging Face dataset | Local directory |
| --- | --- | --- |
| Nectar | [berkeley-nest/Nectar](https://huggingface.co/datasets/berkeley-nest/Nectar) | `${data_root}/Nectar` |
| UltraFeedback | [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) | `${data_root}/ultrafeedback_binarized` |

After downloading the datasets, the directory layout should be:

```text
${data_root}/
├── Nectar/
└── ultrafeedback_binarized/
```

## 3. Setting 1: Nectar active pipeline

The entry points are under `pipeline/Nectar/qwen`. This setting starts directly from Qwen2.5 Instruct base models and does not require SFT. Once the dataset is ready, run the queues directly.

### Main experiments

Each main queue runs Qwen2.5 1.5B, 3B, and 7B sequentially by default:

```bash
# FD-Active
bash pipeline/Nectar/qwen/run_nectar_fd_active_queue.sh

# M-AUPO
bash pipeline/Nectar/qwen/run_nectar_maupo_queue.sh

# Uniform baseline
bash pipeline/Nectar/qwen/run_nectar_uniform_queue.sh
```

### Ablations and analysis

```bash
# K_max ablation (7B)
bash pipeline/Nectar/qwen/run_nectar_fd_active_K_change_queue.sh

# FD sketch-size ablation (7B)
bash pipeline/Nectar/qwen/run_nectar_fd_active_sketch_size_queue.sh

# Spectral analysis (7B)
bash pipeline/Nectar/qwen/run_nectar_spectral_fd_queue.sh
bash pipeline/Nectar/qwen/run_nectar_spectral_maupo_queue.sh
bash pipeline/Nectar/qwen/run_nectar_spectral_uniform_queue.sh
```

Logs are written to `logs/nectar/` by default, and checkpoints are written to `checkpoint_nectar/`.

## 4. Setting 2: UltraFeedback active pipeline

The entry points are under `pipeline/Ultrafeedback/qwen` and `pipeline/Ultrafeedback/llama`. The required execution order is:

```text
Download UltraFeedback → run SFT for the target model → run the corresponding queue
```

You only need to run the SFT scripts for the model sizes enabled in the selected queue.

### 4.1 Qwen2.5

The main queues cover 1.5B, 3B, and 7B by default. First, create all three SFT checkpoints:

```bash
bash pipeline/Ultrafeedback/qwen/run_sft_qwen_1_5b.sh
bash pipeline/Ultrafeedback/qwen/run_sft_qwen_3b.sh
bash pipeline/Ultrafeedback/qwen/run_sft_qwen_7b.sh
```

SFT outputs:

```text
checkpoint_ultraFB/qwen2.5-1.5b-sft/
checkpoint_ultraFB/qwen2.5-3b-sft/
checkpoint_ultraFB/qwen2.5-7b-sft/
```

The current Qwen pipeline uses `${model_root}/Llama-3-OffsetBias-RM-8B/` as the oracle reward model for evaluation. Make sure this directory exists before running a queue.

Then run the active pipeline queues:

```bash
# Finite Difference
bash pipeline/Ultrafeedback/qwen/run_deployment_fd_queue.sh

# Hessian-vector product
bash pipeline/Ultrafeedback/qwen/run_deployment_hvp_queue.sh
```

Additional Qwen queues provide `best_worst`, `best_second`, and `random` sampling strategies, along with approximation-error and spectral-analysis experiments. They are available under `pipeline/Ultrafeedback/qwen/run_*queue.sh`.

### 4.2 Llama 3.2

The Llama queues cover 1B and 3B by default. Run SFT first:

```bash
bash pipeline/Ultrafeedback/llama/run_sft_llama_1b.sh
bash pipeline/Ultrafeedback/llama/run_sft_llama_3b.sh
```

SFT outputs:

```text
checkpoint_ultraFB/llama-1b-sft/
checkpoint_ultraFB/llama-3b-sft/
```

The Llama pipeline also needs an oracle reward model to evaluate responses. Set its path before running a queue:

```bash
export ORACLE_RM_PRETRAIN=/absolute/path/to/oracle-reward-model
```

Then run:

```bash
# Finite Difference
bash pipeline/Ultrafeedback/llama/run_deployment_fd_queue.sh

# Hessian-vector product
bash pipeline/Ultrafeedback/llama/run_deployment_hvp_queue.sh
```

UltraFeedback logs are written to `logs/ultrafeedback/{qwen,llama}/` by default, and online checkpoints are written under `checkpoint_online_ultraFB_*`.

## 5. Using the queues

Each queue script loads `env.sh` from the project root, runs the experiments in its `TASKS` array sequentially, and records the exit status of every task. A common runtime override is:

```bash
# Select GPUs temporarily without modifying env.sh
gpu_nodes=4,5,6,7 CUDA_VISIBLE_DEVICES=4,5,6,7 \
  bash pipeline/Nectar/qwen/run_nectar_fd_active_queue.sh
```

To run only one model size, edit the `TASKS` array in the corresponding queue script. Whether the queue continues after a failed experiment is controlled by `SKIP_ON_FAILURE` in that script.

## Acknowledgements

This project builds on and benefits from [ZinYY/Online_RLHF](https://github.com/ZinYY/Online_RLHF). We thank the authors for making their work publicly available.
