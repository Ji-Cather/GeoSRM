# Uniform-Context+GreedyMax Baseline (Ablation)
# Random context + same exact-Hessian GreedyMax assortment as M-AUPO.
# Exact OMD with full d×d Hessian — no FD-sketch approximation.
#
# python pipeline/Nectar/qwen/online_active_rlhf_pipeline.py \
#     --method uniform --wandb_key <KEY> --lambda_reg 0.1 --K_max 7
import argparse
import math
import os
from datetime import datetime

from transformers.trainer import get_scheduler

from openrlhf.datasets.reward_dataset_multiset import RewardDatasetMultiSet
from openrlhf.models import get_llm_for_sequence_regression
from openrlhf.trainer.rm_active_trainer_head_uniform import RewardModelTrainerUniform
from openrlhf.utils import blending_datasets, get_strategy, get_tokenizer


def train(args):
    # configure strategy
    strategy = get_strategy(args)
    strategy.setup_distributed()

    # configure model
    model = get_llm_for_sequence_regression(
        args.pretrain,
        "reward",
        use_flash_attention_2=args.flash_attn,
        bf16=args.bf16,
        load_in_4bit=args.load_in_4bit,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=args.target_modules,
        lora_dropout=args.lora_dropout,
        ds_config=strategy.get_ds_train_config(is_actor=False),
        init_value_head=True,
        value_head_prefix=args.value_head_prefix,
        packing_samples=args.packing_samples,
    )

    # Freeze all parameters except the value head
    value_head_prefix = getattr(model, "value_head_prefix", "score")
    for name, param in model.named_parameters():
        if not name.startswith(value_head_prefix):
            param.requires_grad = False

    trainable_params = [name for name, param in model.named_parameters() if param.requires_grad]
    strategy.print(f"\033[91mTrainable parameters: {trainable_params}\033[0m")

    strategy.print("\033[91mAll parameter shapes:\033[0m")
    for name, param in model.named_parameters():
        strategy.print(f"{name}: {param.shape}, requires_grad: {param.requires_grad}")

    value_head = getattr(model, value_head_prefix, None)
    if value_head is not None:
        strategy.print(f"\033[91mValue head structure: {value_head}\033[0m")

    # configure tokenizer
    tokenizer = get_tokenizer(args.pretrain, model, "left", strategy, use_fast=not args.disable_fast_tokenizer)

    strategy.print(model)

    # configure optimizer
    optim = strategy.create_optimizer(model, lr=args.learning_rate, betas=args.adam_betas, weight_decay=args.l2)

    # prepare data
    train_data, eval_data = blending_datasets(
        args.dataset,
        args.dataset_probs,
        strategy,
        args.seed,
        max_count=args.max_samples,
        stopping_strategy="all_exhausted",
        train_split=args.train_split,
        eval_split=args.eval_split,
    )
    train_data = train_data.select(range(min(args.max_samples, len(train_data))))
    eval_data = eval_data.select(range(min(args.max_samples, len(eval_data))))

    # Use multi-set dataset (Nectar format: K ranked responses per prompt)
    train_dataset = RewardDatasetMultiSet(
        train_data,
        tokenizer,
        args.max_len,
        strategy,
        K=args.K_max,
        input_template=args.input_template,
    )
    eval_dataset = RewardDatasetMultiSet(
        eval_data,
        tokenizer,
        args.max_len,
        strategy,
        K=args.K_max,
        input_template=args.input_template,
    )

    train_dataloader = strategy.setup_dataloader(
        train_dataset,
        args.micro_train_batch_size,
        True,
        True,
        train_dataset.collate_fn,
    )
    eval_dataloader = strategy.setup_dataloader(
        eval_dataset,
        args.micro_train_batch_size,
        True,
        False,
        eval_dataset.collate_fn,
    )

    # scheduler
    num_update_steps_per_epoch = len(train_dataset) // args.train_batch_size
    max_steps = math.ceil(args.max_epochs * num_update_steps_per_epoch)

    scheduler = get_scheduler(
        "constant",
        optim,
        num_warmup_steps=0,
        num_training_steps=max_steps,
    )

    # gradient_checkpointing
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": args.gradient_checkpointing_use_reentrant}
        )

    # strategy prepare
    (model, optim, scheduler) = strategy.prepare((model, optim, scheduler))

    # load checkpoint
    consumed_samples = 0
    if args.load_checkpoint and os.path.exists(args.ckpt_path):
        _, states = strategy.load_ckpt(model, args.ckpt_path)
        consumed_samples = states["consumed_samples"]
        strategy.print(f"Loaded checkpoint: {args.ckpt_path}, consumed_samples: {consumed_samples}")

    os.makedirs(args.save_path, exist_ok=True)

    # Create Uniform-Context+GreedyMax trainer
    trainer = RewardModelTrainerUniform(
        model=model,
        strategy=strategy,
        optim=optim,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        scheduler=scheduler,
        tokenizer=tokenizer,
        max_norm=args.max_norm,
        max_epochs=args.max_epochs,
        loss=args.loss,
        # Active learning parameters
        max_select_samples=args.max_select_samples,
        score_type=args.score_type,
        # OMD parameters (paper-correct, no sketch)
        lambda_reg=args.lambda_reg,
        learning_rate=args.learning_rate,
        max_train_iter=args.max_train_iter,
        # Multi-set specific parameters
        K_max=args.K_max,
        rank_break=not args.no_rank_break,
        debug_config=args.debug_config,
    )

    trainer.fit(args, consumed_samples, num_update_steps_per_epoch)

    # Save value_head_prefix in config
    strategy.print("Save value_head_prefix in config")
    unwrap_model = strategy._unwrap_model(model)
    unwrap_model.config.value_head_prefix = args.value_head_prefix

    # save model checkpoint
    strategy.save_model(model, tokenizer, args.save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Checkpoint
    parser.add_argument("--save_path", type=str, default="./ckpt")
    parser.add_argument("--save_steps", type=int, default=-1)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--eval_steps", type=int, default=-1)
    parser.add_argument("--ckpt_path", type=str, default="./ckpt/checkpoints_rm")
    parser.add_argument("--max_ckpt_num", type=int, default=3)
    parser.add_argument("--max_ckpt_mem", type=float, default=1e8)
    parser.add_argument("--load_checkpoint", action="store_true", default=False)

    # DeepSpeed
    parser.add_argument("--max_norm", type=float, default=1.0, help="Gradient clipping")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--zero_stage", type=int, default=2)
    parser.add_argument("--bf16", action="store_true", default=False)
    parser.add_argument("--zpg", type=int, default=1)
    parser.add_argument("--adam_offload", action="store_true", default=False)
    parser.add_argument("--flash_attn", action="store_true", default=False)
    parser.add_argument("--grad_accum_dtype", type=str, default=None)
    parser.add_argument("--overlap_comm", action="store_true", default=False)
    parser.add_argument("--gradient_checkpointing_use_reentrant", action="store_true", default=False)
    parser.add_argument("--disable_fast_tokenizer", action="store_true", default=False)

    # Models
    parser.add_argument("--pretrain", type=str, default=None)
    parser.add_argument("--value_head_prefix", type=str, default="score")

    # Context Parallel
    parser.add_argument("--ring_attn_size", type=int, default=1)
    parser.add_argument("--ring_head_stride", type=int, default=1)

    # LoRA
    parser.add_argument("--load_in_4bit", action="store_true", default=False)
    parser.add_argument("--lora_rank", type=int, default=0)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0)
    parser.add_argument("--target_modules", type=str, nargs="*", default="all-linear")

    # RM training
    parser.add_argument("--max_epochs", type=int, default=1)
    parser.add_argument("--aux_loss_coef", type=float, default=0)
    parser.add_argument("--compute_fp32_loss", action="store_true", default=False)
    parser.add_argument("--margin_loss", action="store_true", default=False)
    parser.add_argument("--learning_rate", type=float, default=1.0, help="Step size eta for OMD Newton update")
    parser.add_argument("--lr_warmup_ratio", type=float, default=0.03)
    parser.add_argument("--micro_train_batch_size", type=int, default=1)
    parser.add_argument("--train_batch_size", type=int, default=128)
    parser.add_argument("--loss", type=str, default="sigmoid")
    parser.add_argument("--l2", type=float, default=0.0)
    parser.add_argument("--adam_betas", type=float, nargs=2, default=(0.9, 0.95))

    # packing samples
    parser.add_argument("--packing_samples", action="store_true", default=False)

    # Custom dataset
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--dataset_probs", type=str, default="1.0")
    parser.add_argument("--prompt_key", type=str, default=None)
    parser.add_argument("--chosen_key", type=str, default="chosen")
    parser.add_argument("--rejected_key", type=str, default="rejected")
    parser.add_argument("--input_template", type=str, default=None)
    parser.add_argument("--apply_chat_template", action="store_true", default=False)
    parser.add_argument("--tokenizer_chat_template", type=str, default=None)
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--eval_split", type=str, default="test")
    parser.add_argument("--max_samples", type=int, default=1e8)
    parser.add_argument("--max_len", type=int, default=512)

    # wandb
    parser.add_argument("--use_wandb", type=str, default=None)
    parser.add_argument("--wandb_org", type=str, default=None)
    parser.add_argument("--wandb_group", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default="openrlhf_RM_uniform_ctx_greedy")
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default="rm_uniform_ctx_greedy_%s" % datetime.now().strftime("%m%dT%H:%M"),
    )

    # TensorBoard
    parser.add_argument("--use_tensorboard", type=str, default=None)

    # Active learning parameters
    parser.add_argument("--max_select_samples", type=int, default=5000)
    parser.add_argument("--score_type", type=str, default="uniform")

    # OMD parameters (paper-correct, no sketch)
    parser.add_argument("--lambda_reg", type=float, default=0.1, help="Regularization coefficient (lambda) for H_1 = lambda * I_d")

    # Multi-set specific parameters (Algorithm 3 / M-AUPO)
    parser.add_argument("--K_max", type=int, default=7, help="Maximum assortment size K")
    parser.add_argument("--no_rank_break", action="store_true", default=False,
                        help="Disable rank breaking (use PL loss instead of RB loss)")

    # Debug
    parser.add_argument("--verbose", action="store_true", default=False)
    parser.add_argument("--max_train_iter", type=int, default=-1)
    parser.add_argument("--debug_config", type=str, default=None)

    args = parser.parse_args()

    if args.input_template and "{}" not in args.input_template:
        print("[Warning] {} not in input_template, set to None")
        args.input_template = None

    if args.input_template and "\\n" in args.input_template:
        print("[Warning] input_template contains \\n characters instead of newline.")

    if args.packing_samples and not args.flash_attn:
        print("[Warning] Please --flash_attn when --packing_samples is enabled.")
        args.flash_attn = True

    if args.ring_attn_size > 1:
        assert args.packing_samples, "packing_samples must be enabled when using ring attention"

    train(args)
