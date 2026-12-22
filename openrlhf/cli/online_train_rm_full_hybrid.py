"""Full-parameter hybrid RM training entry (block_fd_hvp / full_hvp_head_fd / full_hvp / block_hvp).

Unlike the ``online_train_rm_head_*`` entry points, nothing is frozen here: the
whole reward model (backbone + value head) is trainable, and the update rules are
the hybrid second-order modes of ``alg/FD_HVP_full_update_implementation_plan.md``.

First-version compute path (explicitly enforced, §8 of the plan):
single process, ZeRO-0, fp32 trainable parameters, eager attention, no packing,
no gradient checkpointing, no LoRA, and one pair per optimizer step
(``train_batch_size == micro_train_batch_size``). Unsupported configurations are
rejected loudly instead of silently running.

Head reset is controlled by ``--init_reward_head``: enable it only when starting
from a checkpoint that genuinely lacks a value head (e.g. an SFT model); resuming
from an RM checkpoint must leave the head alone (``get_llm_for_sequence_regression``
re-initializes the head unconditionally whenever ``init_value_head=True``).
"""

import argparse
import json
import math
import os
from datetime import datetime

import torch
from torch import nn

from transformers.trainer import get_scheduler

from openrlhf.datasets import RewardDataset
from openrlhf.models import get_llm_for_sequence_regression
from openrlhf.trainer.rm_trainer_full_hybrid import ALL_MODES, RewardModelTrainer
from openrlhf.utils import blending_online_datasets, get_strategy, get_tokenizer
from openrlhf.utils.head_fd import HeadFDCurvature
from openrlhf.utils.hvp_solver import ParameterRegistry

ONLINE_STATE_FILE = "online_state.pt"
COMPLETE_MARKER = "COMPLETE"


def checkpoint_has_value_head(pretrain_path: str, value_head_prefix: str) -> bool:
    """True if the HF checkpoint on disk contains `<prefix>.weight`."""
    key = f"{value_head_prefix}.weight"
    index_file = os.path.join(pretrain_path, "model.safetensors.index.json")
    if os.path.exists(index_file):
        with open(index_file) as f:
            weight_map = json.load(f).get("weight_map", {})
        return key in weight_map
    single = os.path.join(pretrain_path, "model.safetensors")
    if os.path.exists(single):
        from safetensors import safe_open
        with safe_open(single, framework="pt", device="cpu") as f:
            return key in f.keys()
    # fall back to pickle checkpoints (slow path, rare)
    for name in ("pytorch_model.bin", "pytorch_model.bin.index.json"):
        p = os.path.join(pretrain_path, name)
        if os.path.exists(p):
            if name.endswith("index.json"):
                with open(p) as f:
                    return key in json.load(f).get("weight_map", {})
            sd = torch.load(p, map_location="cpu")
            return key in sd
    return False


def load_online_state(state_dir: str, update_mode: str, registry: ParameterRegistry,
                      head_fd: HeadFDCurvature) -> dict:
    """Load the paired online state written by a previous round (strict)."""
    path = os.path.join(state_dir, ONLINE_STATE_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{state_dir} has no {ONLINE_STATE_FILE} (torn or invalid round dir). "
            "Refusing to mix 'new model + old sketch'."
        )
    if not os.path.exists(os.path.join(state_dir, COMPLETE_MARKER)):
        raise RuntimeError(
            f"{state_dir} is not marked {COMPLETE_MARKER}; the round that wrote it may be incomplete."
        )
    state = torch.load(path, map_location="cpu")
    if state.get("method") != update_mode:
        raise ValueError(
            f"online state method={state.get('method')} does not match --update_mode {update_mode}"
        )
    if list(state.get("param_names", [])) != registry.names:
        raise ValueError("online state parameter layout does not match the loaded model")
    if "head_fd" in state:
        head_fd.load_state_dict(state["head_fd"])  # raises on sketch mismatch
    return state


def save_online_state(save_path: str, state: dict) -> None:
    """Atomic write of the paired online state (model is saved separately)."""
    tmp = os.path.join(save_path, ONLINE_STATE_FILE + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, os.path.join(save_path, ONLINE_STATE_FILE))


def train(args):
    strategy = get_strategy(args)
    strategy.setup_distributed()
    if strategy.world_size != 1:
        raise RuntimeError(
            f"full_hybrid first version is single-process; got world_size={strategy.world_size}. "
            "Explicit multi-GPU sync is planned separately."
        )

    # ------------------------------------------------------------------ model
    model = get_llm_for_sequence_regression(
        args.pretrain,
        "reward",
        use_flash_attention_2=False,        # eager only (second-order path)
        bf16=False,                          # fp32 trainable parameters
        load_in_4bit=False,
        lora_rank=0,
        ds_config=strategy.get_ds_train_config(is_actor=False),
        init_value_head=args.init_reward_head,
        value_head_prefix=args.value_head_prefix,
        packing_samples=False,
    )

    if args.init_reward_head:
        strategy.print(f"\033[91m[full_hybrid] value head '{args.value_head_prefix}' "
                       f"(re-)initialized from a head-less checkpoint\033[0m")
    else:
        if not checkpoint_has_value_head(args.pretrain, args.value_head_prefix):
            raise RuntimeError(
                f"{args.pretrain} has no '{args.value_head_prefix}.weight' and --init_reward_head "
                "is off; the head would keep its constructor random init silently. "
                "Pass --init_reward_head only for genuine SFT starts."
            )
        strategy.print(f"\033[91m[full_hybrid] value head weights restored from "
                       f"{args.pretrain}\033[0m")

    tokenizer = get_tokenizer(args.pretrain, model, "left", strategy,
                              use_fast=not args.disable_fast_tokenizer)

    # ------------------------------------------------------------------- data
    train_data, eval_data = blending_online_datasets(
        args.dataset,
        args.dataset_probs,
        strategy,
        args.seed,
        max_count=args.max_samples,
        stopping_strategy="all_exhausted",
        train_split=args.train_split,
        eval_split=args.eval_split,
        current_t=args.current_t,
        total_T=args.total_T,
        t_length=args.t_length,
    )
    train_data = train_data.select(range(min(args.max_samples, len(train_data))))
    eval_data = eval_data.select(range(min(args.max_samples, len(eval_data))))
    train_dataset = RewardDataset(train_data, tokenizer, args.max_len, strategy,
                                  input_template=args.input_template,
                                  multiple_of=args.ring_attn_size)
    eval_dataset = RewardDataset(eval_data, tokenizer, args.max_len, strategy,
                                 input_template=args.input_template,
                                 multiple_of=args.ring_attn_size)
    train_dataloader = strategy.setup_dataloader(
        train_dataset, args.micro_train_batch_size, True, True, train_dataset.collate_fn)
    eval_dataloader = strategy.setup_dataloader(
        eval_dataset, args.micro_train_batch_size, True, False, eval_dataset.collate_fn)

    num_update_steps_per_epoch = len(train_dataset) // args.train_batch_size

    # ------------------------------------------------- optimizer (never stepped)
    optim = strategy.create_optimizer(model, lr=args.learning_rate,
                                      betas=args.adam_betas, weight_decay=args.l2)
    scheduler = get_scheduler(
        "constant", optim, num_warmup_steps=0,
        num_training_steps=math.ceil(args.max_epochs * num_update_steps_per_epoch))

    # ZeRO-0, single process: the engine is a passthrough wrapper. All updates
    # are the trainer's explicit no-momentum commits; DeepSpeed's optimizer step
    # is never invoked.
    (model, optim, scheduler) = strategy.prepare((model, optim, scheduler))

    # ------------------------------------------------------------- registry/fd
    unwrap_model = strategy._unwrap_model(model)
    head_module = getattr(unwrap_model, unwrap_model.value_head_prefix)
    if not (isinstance(head_module, nn.Linear) and head_module.out_features == 1
            and head_module.bias is None):
        raise RuntimeError(
            "full_hybrid requires a linear, bias-free, scalar score head "
            "(the head Hessian formula does not hold otherwise)"
        )

    registry = ParameterRegistry(unwrap_model, value_head_prefix=args.value_head_prefix)
    device = next(unwrap_model.parameters()).device
    head_fd = HeadFDCurvature(sketch_size=args.fd_sketch_size,
                              hidden_dim=unwrap_model.config.hidden_size,
                              device=device)

    optimizer_step, consumed_pairs = 0, 0
    if args.online_state_in:
        state = load_online_state(args.online_state_in, args.update_mode, registry, head_fd)
        optimizer_step = int(state.get("optimizer_step", 0))
        consumed_pairs = int(state.get("consumed_pairs", 0))
        strategy.print(
            f"\033[91m[full_hybrid] resumed online state from {args.online_state_in}: "
            f"optimizer_step={optimizer_step} consumed_pairs={consumed_pairs} "
            f"fd_rows={head_fd.num_rows()}\033[0m")

    # ----------------------------------------------------------------- trainer
    os.makedirs(args.save_path, exist_ok=True)
    trainer = RewardModelTrainer(
        model=model,
        strategy=strategy,
        tokenizer=tokenizer,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        registry=registry,
        head_fd=head_fd,
        update_mode=args.update_mode,
        learning_rate=args.learning_rate,
        current_curvature_scale=args.current_curvature_scale,
        history_scale=args.history_scale,
        head_damping=args.head_damping,
        backbone_damping=args.backbone_damping,
        gradient_mix=args.gradient_mix,
        cg_max_steps=args.cg_max_steps,
        cg_rtol=args.cg_rtol,
        cg_atol=args.cg_atol,
        cg_residual_accept_ratio=args.cg_residual_accept_ratio,
        gradient_fallback=not args.disable_gradient_fallback,
        damping_retry_limit=args.damping_retry_limit,
        damping_growth_factor=args.damping_growth_factor,
        update_max_norm=None if args.update_max_norm <= 0 else args.update_max_norm,
        max_train_iter=args.max_train_iter,
        max_epochs=args.max_epochs,
        deployment_round=args.deployment_round,
        optimizer_step=optimizer_step,
        consumed_pairs=consumed_pairs,
    )
    trainer.fit(args, consumed_samples=0, num_update_steps_per_epoch=num_update_steps_per_epoch)

    # ------------------------------------------------- paired checkpoint write
    strategy.print("Save value_head_prefix in config")
    unwrap_model = strategy._unwrap_model(model)
    unwrap_model.config.value_head_prefix = args.value_head_prefix
    strategy.save_model(model, tokenizer, args.save_path)

    if strategy.is_rank_0():
        state = trainer.online_state()
        state.update(
            schema_version=1,
            fd_history_point=args.fd_history_point,
            deployment_round=args.deployment_round,
            model_checkpoint_id=f"round{args.deployment_round:03d}-step{state['optimizer_step']}",
        )
        save_online_state(args.save_path, state)
        with open(os.path.join(args.save_path, COMPLETE_MARKER), "w") as f:
            json.dump({
                "update_mode": args.update_mode,
                "deployment_round": args.deployment_round,
                "optimizer_step": state["optimizer_step"],
                "consumed_pairs": state["consumed_pairs"],
                "finished_at": datetime.now().isoformat(),
            }, f, indent=2)
        strategy.print(f"\033[91m[full_hybrid] paired checkpoint written to "
                       f"{args.save_path} ({COMPLETE_MARKER} marker last)\033[0m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Checkpoint
    parser.add_argument("--save_path", type=str, default="./ckpt")
    parser.add_argument("--save_steps", type=int, default=-1)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--eval_steps", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local_rank", type=int, default=-1, help="local_rank for deepspeed")
    parser.add_argument("--zero_stage", type=int, default=0)

    # Models
    parser.add_argument("--pretrain", type=str, default=None)
    parser.add_argument("--value_head_prefix", type=str, default="score")
    parser.add_argument("--init_reward_head", action="store_true", default=False,
                        help="Re-initialize the value head; only for checkpoints without one (SFT starts).")

    # Online state
    parser.add_argument("--online_state_in", type=str, default=None,
                        help="Previous round dir containing online_state.pt + COMPLETE marker.")

    # RM training
    parser.add_argument("--max_epochs", type=int, default=1)
    parser.add_argument("--margin_loss", action="store_true", default=False)
    parser.add_argument("--loss", type=str, default="sigmoid")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                        help="Update step length eta (separate from curvature scaling).")
    parser.add_argument("--lr_warmup_ratio", type=float, default=0.0)
    parser.add_argument("--micro_train_batch_size", type=int, default=1)
    parser.add_argument("--train_batch_size", type=int, default=1,
                        help="Pairs per optimizer step; first version requires == micro.")
    parser.add_argument("--l2", type=float, default=0.0)
    parser.add_argument("--adam_betas", type=float, nargs=2, default=(0.9, 0.95))
    parser.add_argument("--max_norm", type=float, default=1.0)
    parser.add_argument("--disable_fast_tokenizer", action="store_true", default=False)

    # Hybrid update mode
    parser.add_argument("--update_mode", type=str, choices=list(ALL_MODES), default="full_hvp")
    parser.add_argument("--current_curvature_scale", type=float, default=1.0,
                        help="c: scale of the current loss Hessian term.")
    parser.add_argument("--history_scale", type=float, default=1.0,
                        help="rho: scale of the FD head history term (0 disables history).")
    parser.add_argument("--head_damping", type=float, default=0.8, help="lambda_w")
    parser.add_argument("--backbone_damping", type=float, default=0.8, help="lambda_phi")
    parser.add_argument("--gradient_mix", type=float, default=0.0,
                        help="Mix-in of the plain gradient into the final direction.")
    parser.add_argument("--cg_max_steps", type=int, default=3)
    parser.add_argument("--cg_rtol", type=float, default=1e-4)
    parser.add_argument("--cg_atol", type=float, default=1e-12)
    parser.add_argument("--cg_residual_accept_ratio", type=float, default=1.0,
                        help="Reject truncated-CG directions whose residual exceeds "
                             "ratio * ||rhs|| (garbage-direction quality gate).")
    parser.add_argument("--disable_gradient_fallback", action="store_true", default=False,
                        help="On retry exhaustion, skip the step instead of committing a "
                             "recorded pure-gradient fallback update (plan section 6).")
    parser.add_argument("--damping_retry_limit", type=int, default=3)
    parser.add_argument("--damping_growth_factor", type=float, default=10.0)
    parser.add_argument("--update_max_norm", type=float, default=1.0,
                        help="Global norm clip on the update direction (<=0 disables).")
    parser.add_argument("--fd_sketch_size", type=int, default=128)
    parser.add_argument("--fd_history_point", type=str, default="pre_update",
                        choices=["pre_update"], help="Rows are recorded at theta_t before the update.")
    parser.add_argument("--deployment_round", type=int, default=0,
                        help="Deployment round this training belongs to (dataset slicing is separate).")
    parser.add_argument("--max_train_iter", type=int, default=-1)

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
    parser.add_argument("--max_samples", type=int, default=int(1e8))
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--ring_attn_size", type=int, default=1)

    # wandb parameters
    parser.add_argument("--use_wandb", type=str, default=None)
    parser.add_argument("--wandb_org", type=str, default=None)
    parser.add_argument("--wandb_group", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default="online_openrlhf_RM_ultraFB_full_hybrid")
    parser.add_argument("--wandb_run_name", type=str,
                        default="rm_full_hybrid_%s" % datetime.now().strftime("%m%dT%H:%M"))
    parser.add_argument("--use_tensorboard", type=str, default=None)

    # Online training parameters (round-local dataset slicing)
    parser.add_argument("--current_t", type=int, default=0)
    parser.add_argument("--total_T", type=int, default=1)
    parser.add_argument("--t_length", type=int, default=1)

    # Accepted-but-unused compatibility flags (rejected below if enabled)
    parser.add_argument("--bf16", action="store_true", default=False)
    parser.add_argument("--flash_attn", action="store_true", default=False)
    parser.add_argument("--packing_samples", action="store_true", default=False)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=False)
    parser.add_argument("--lora_rank", type=int, default=0)
    parser.add_argument("--adam_offload", action="store_true", default=False)
    parser.add_argument("--zpg", type=int, default=1)
    parser.add_argument("--overlap_comm", action="store_true", default=False)
    parser.add_argument("--grad_accum_dtype", type=str, default=None)

    args = parser.parse_args()

    # ---- first-version compute-path guards (reject loudly, never silently) ----
    if args.zero_stage != 0:
        parser.error("first version requires --zero_stage 0")
    if args.bf16:
        parser.error("first version requires fp32 trainable parameters (no --bf16)")
    if args.flash_attn:
        parser.error("first version uses eager attention (no --flash_attn)")
    if args.packing_samples:
        parser.error("first version does not support packing samples")
    if args.gradient_checkpointing:
        parser.error("first version disables gradient checkpointing (second-order path unvalidated)")
    if args.lora_rank > 0:
        parser.error("full-hybrid RM runs do not use LoRA")
    if args.adam_offload:
        parser.error("--adam_offload is meaningless here (optimizer never steps)")
    if args.train_batch_size != args.micro_train_batch_size:
        parser.error(
            "first version requires train_batch_size == micro_train_batch_size "
            "(one pair per optimizer step); effective-batch accumulation comes later")
    if args.update_mode in ("full_hvp", "block_hvp") and args.history_scale != 0:
        print(f"[Warning] --history_scale={args.history_scale} has no effect in mode "
              f"'{args.update_mode}' (no FD history term in the operator)")
    if args.update_mode in ("block_fd_hvp", "full_hvp_head_fd") and args.history_scale == 0:
        print("[Warning] history_scale=0 degrades this FD mode to its no-history counterpart")

    if args.input_template and "{}" not in args.input_template:
        print("[Warning] {} not in args.input_template, set to None")
        args.input_template = None

    train(args)
