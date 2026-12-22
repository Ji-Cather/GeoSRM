# GeoSRM

[English](README.md) | 中文

本项目基于 OpenRLHF，实现两套 active setting 实验流程：

1. `pipeline/Nectar`：在 Nectar 多响应排序数据集上训练 active reward model。该流程不需要预先 SFT，下载数据后直接运行 queue。
2. `pipeline/Ultrafeedback`：在 UltraFeedback Binarized 上运行在线 RM + PPO/DPO 流程。该流程需要先为对应模型执行 SFT，再运行 queue。

所有命令均应在项目根目录执行。

## 1. 环境准备

安装依赖：

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 \
  --extra-index-url https://download.pytorch.org/whl/cu121
MAX_JOBS=4 python -m pip install -r requirements.txt --no-build-isolation
```

需要先安装 PyTorch，因为 `flash-attn` 必须基于当前 PyTorch/CUDA 环境编译。可根据机器内存调整 `MAX_JOBS`。

设置运行环境。路径和密钥只放在当前 shell 环境中，不要写回 `env.sh`：

```bash
export data_root=/absolute/path/to/datasets
export model_root=/absolute/path/to/models
export gpu_nodes=0,1,2,3
export CUDA_VISIBLE_DEVICES="$gpu_nodes"

# 可选：在线日志和受限模型下载
export WANDB_API_KEY=your_wandb_key
export WANDB_ENTITY=your_wandb_entity
export HF_TOKEN=your_huggingface_token

source env.sh
```

`model_root` 下应按脚本使用的目录名放置基础模型，例如：

```text
${model_root}/
├── Qwen2.5-1.5B-Instruct/
├── Qwen2.5-3B-Instruct/
├── Qwen2.5-7B-Instruct/
├── Llama-3.2-1B-Instruct/
└── Llama-3.2-3B-Instruct/
```

## 2. 下载数据集

两套 pipeline 默认读取以下本地目录：

| 数据集 | Hugging Face 数据集 | 本地目录 |
| --- | --- | --- |
| Nectar | [berkeley-nest/Nectar](https://huggingface.co/datasets/berkeley-nest/Nectar) | `${data_root}/Nectar` |
| UltraFeedback | [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) | `${data_root}/ultrafeedback_binarized` |


下载完成后，目录应为：

```text
${data_root}/
├── Nectar/
└── ultrafeedback_binarized/
```

## 3. Setting 1：Nectar active pipeline

入口位于 `pipeline/Nectar/qwen`。该 setting 直接使用 Qwen2.5 Instruct 基础模型，不需要 SFT；数据准备好后直接运行 queue。

### 主实验

每个主 queue 默认依次运行 Qwen2.5 1.5B、3B 和 7B：

```bash
# FD-Active
bash pipeline/Nectar/qwen/run_nectar_fd_active_queue.sh

# M-AUPO
bash pipeline/Nectar/qwen/run_nectar_maupo_queue.sh

# Uniform baseline
bash pipeline/Nectar/qwen/run_nectar_uniform_queue.sh
```

### Ablation 与分析

```bash
# K_max ablation（7B）
bash pipeline/Nectar/qwen/run_nectar_fd_active_K_change_queue.sh

# FD sketch size ablation（7B）
bash pipeline/Nectar/qwen/run_nectar_fd_active_sketch_size_queue.sh

# Spectral analysis（7B）
bash pipeline/Nectar/qwen/run_nectar_spectral_fd_queue.sh
bash pipeline/Nectar/qwen/run_nectar_spectral_maupo_queue.sh
bash pipeline/Nectar/qwen/run_nectar_spectral_uniform_queue.sh
```

日志默认写入 `logs/nectar/`，checkpoint 默认写入 `checkpoint_nectar/`。

## 4. Setting 2：UltraFeedback active pipeline

入口位于 `pipeline/Ultrafeedback/qwen` 和 `pipeline/Ultrafeedback/llama`。运行顺序必须是：

```text
下载 UltraFeedback → 对目标模型执行 SFT → 运行对应 queue
```

只需要为 queue 中实际启用的模型尺寸运行对应的 SFT 脚本。

### 4.1 Qwen2.5

主 queue 默认覆盖 1.5B、3B 和 7B，因此先生成三个 SFT checkpoint：

```bash
bash pipeline/Ultrafeedback/qwen/run_sft_qwen_1_5b.sh
bash pipeline/Ultrafeedback/qwen/run_sft_qwen_3b.sh
bash pipeline/Ultrafeedback/qwen/run_sft_qwen_7b.sh
```

SFT 输出：

```text
checkpoint_ultraFB/qwen2.5-1.5b-sft/
checkpoint_ultraFB/qwen2.5-3b-sft/
checkpoint_ultraFB/qwen2.5-7b-sft/
```

当前 Qwen pipeline 使用 `${model_root}/Llama-3-OffsetBias-RM-8B/` 作为评估用 oracle reward model，运行 queue 前需确保该目录存在。

然后运行 active pipeline queue：

```bash
# Finite Difference
bash pipeline/Ultrafeedback/qwen/run_deployment_fd_queue.sh

# Hessian-vector product
bash pipeline/Ultrafeedback/qwen/run_deployment_hvp_queue.sh
```

其他 Qwen queue 提供 `best_worst`、`best_second`、`random` 采样策略，以及 approximation error 和 spectral analysis 实验，均位于 `pipeline/Ultrafeedback/qwen/run_*queue.sh`。

### 4.2 Llama 3.2

Llama queue 默认覆盖 1B 和 3B。先运行 SFT：

```bash
bash pipeline/Ultrafeedback/llama/run_sft_llama_1b.sh
bash pipeline/Ultrafeedback/llama/run_sft_llama_3b.sh
```

SFT 输出：

```text
checkpoint_ultraFB/llama-1b-sft/
checkpoint_ultraFB/llama-3b-sft/
```

Llama pipeline 的响应评估还需要一个 oracle reward model，请在运行 queue 前提供其路径：

```bash
export ORACLE_RM_PRETRAIN=/absolute/path/to/oracle-reward-model
```

然后运行：

```bash
# Finite Difference
bash pipeline/Ultrafeedback/llama/run_deployment_fd_queue.sh

# Hessian-vector product
bash pipeline/Ultrafeedback/llama/run_deployment_hvp_queue.sh
```

UltraFeedback 日志默认写入 `logs/ultrafeedback/{qwen,llama}/`，在线 checkpoint 默认写入 `checkpoint_online_ultraFB_*`。

## 5. Queue 使用说明

Queue 脚本会从项目根目录加载 `env.sh`，串行执行脚本内 `TASKS` 列表中的实验，并记录每个任务的退出状态。常用覆盖方式：

```bash
# 临时指定 GPU，不修改 env.sh
gpu_nodes=4,5,6,7 CUDA_VISIBLE_DEVICES=4,5,6,7 \
  bash pipeline/Nectar/qwen/run_nectar_fd_active_queue.sh
```

若只想运行某个模型尺寸，可编辑对应 queue 脚本中的 `TASKS` 数组。实验失败时的继续策略由脚本中的 `SKIP_ON_FAILURE` 控制。

## 致谢

本项目基于并参考了 [ZinYY/Online_RLHF](https://github.com/ZinYY/Online_RLHF)，感谢原作者公开相关工作。
