"""Full-parameter hybrid RM trainer (block_fd_hvp / full_hvp_head_fd / full_hvp / block_hvp).

Tensor-list refactor (2026-09-11 spec): all solve vectors are per-parameter tensor
lists aligned with the ParameterRegistry; no flat concatenation, no per-element
indices. Training order per step (plan §6, first version: one pair per step):

1. One forward at theta_t gives rewards AND head features -> per-pair rows
   ``C_t[i,:] = sqrt(omega_i / N) (h_+ - h_-)`` (never a batch mean of z or s).
2. Solve at the pre-update parameter point; nothing mutates parameters while
   solving. Negative curvature / non-finite results multiply both blocks' damping
   by 10 and restart from x=0 (shared retry policy); a residual quality gate
   rejects truncated directions with residual > ratio * ||rhs||. Exhausting the
   retries commits a RECORDED pure-gradient fallback (plan §6) unless disabled.
3. After a successful solve: release every retained graph reference, apply ONE
   joint commit ``theta <- theta - lr * scale * direction`` (scalar-only clipping;
   through FP32 master weights when configured), then append ``C_t`` to the FD
   sketch exactly once.

Precision: the pairwise loss is computed on FP32-cast rewards (graph preserved);
FD small-matrix math stays FP32 inside head_fd; solver vectors follow the
configured solver dtype (match_grad by default). Damping is only the matrix
regularizer; eta (step length) and c (current-curvature scale) are independent.
"""

import math
import time
from typing import Optional

import torch
from tqdm import tqdm

from openrlhf.models import LogExpLoss, PairWiseLoss
from openrlhf.utils.distributed_sampler import DistributedSampler
from openrlhf.utils.hvp_solver import (
    DEFAULT_CHUNK,
    ParameterRegistry,
    all_finite_list,
    apply_update_list,
    backbone_grad_slice,
    build_backbone_matvec,
    build_full_hvp_head_fd_matvec,
    build_full_hvp_matvec,
    cg_solve,
    clip_scale_for,
    dot_list,
    make_rhs,
    norm_list,
)

MODES_USE_FD = ("block_fd_hvp", "full_hvp_head_fd")
ALL_MODES = ("full_hvp", "block_hvp", "block_fd_hvp", "full_hvp_head_fd")


class RewardModelTrainer:
    def __init__(
        self,
        model,
        strategy,
        tokenizer,
        train_dataloader,
        eval_dataloader,
        registry: ParameterRegistry,
        head_fd,
        update_mode: str = "full_hvp",
        learning_rate: float = 1e-4,
        current_curvature_scale: float = 1.0,
        history_scale: float = 1.0,
        head_damping: float = 0.8,
        backbone_damping: float = 0.8,
        gradient_mix: float = 0.0,
        cg_max_steps: int = 3,
        cg_rtol: float = 1e-4,
        cg_atol: float = 1e-12,
        cg_residual_accept_ratio: float = 1.0,
        gradient_fallback: bool = True,
        damping_retry_limit: int = 3,
        damping_growth_factor: float = 10.0,
        update_max_norm: Optional[float] = 1.0,
        max_train_iter: int = -1,
        max_epochs: int = 1,
        deployment_round: int = 0,
        optimizer_step: int = 0,
        consumed_pairs: int = 0,
        solver_dtype: Optional[torch.dtype] = None,  # None = match gradient dtype
        vector_chunk_size: int = DEFAULT_CHUNK,
        master=None,  # optional MasterWeights instance (BF16 accumulation path)
    ) -> None:
        if update_mode not in ALL_MODES:
            raise ValueError(f"unknown update_mode '{update_mode}', expected one of {ALL_MODES}")
        if head_fd is None:
            raise ValueError("full_hybrid trainer requires a HeadFDCurvature instance")
        if len(registry.head_ids) != 1:
            raise ValueError(
                "the FD head math expects a single head parameter tensor "
                f"(linear bias-free scalar head); got {len(registry.head_ids)}"
            )

        self.strategy = strategy
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.epochs = max_epochs
        self.args = strategy.args

        self.registry = registry
        self.head_fd = head_fd
        self.update_mode = update_mode
        self.learning_rate = learning_rate
        self.current_curvature_scale = current_curvature_scale
        self.history_scale = history_scale
        self.head_damping = head_damping
        self.backbone_damping = backbone_damping
        self.gradient_mix = gradient_mix
        self.cg_max_steps = cg_max_steps
        self.cg_rtol = cg_rtol
        self.cg_atol = cg_atol
        self.cg_residual_accept_ratio = cg_residual_accept_ratio
        self.gradient_fallback = gradient_fallback
        self.damping_retry_limit = damping_retry_limit
        self.damping_growth_factor = damping_growth_factor
        self.update_max_norm = update_max_norm
        self.max_train_iter = max_train_iter

        self.deployment_round = deployment_round
        self.optimizer_step = optimizer_step
        self.consumed_pairs = consumed_pairs

        self.solver_dtype = solver_dtype
        self.chunk_size = vector_chunk_size
        self.master = master

        self.margin_loss = self.args.margin_loss
        if self.args.loss == "sigmoid":
            self.loss_fn = PairWiseLoss()
            self.strategy.print("LogSigmoid Loss")
        else:
            self.loss_fn = LogExpLoss()
            self.strategy.print("LogExp Loss")

        # run-level diagnostics
        self.total_hvp_calls = 0
        self.total_cg_retries = 0
        self.total_fallbacks = 0
        self.total_gradient_fallbacks = 0
        self.total_accepted = 0

        # wandb / tensorboard (same wiring as the head trainers)
        self._wandb = None
        self._tensorboard = None
        if self.strategy.args.use_wandb and self.strategy.is_rank_0():
            import wandb
            self._wandb = wandb
            if not wandb.api.api_key:
                wandb.login(key=strategy.args.use_wandb)
            wandb.init(
                entity=strategy.args.wandb_org,
                project=strategy.args.wandb_project,
                group=strategy.args.wandb_group,
                name=strategy.args.wandb_run_name,
                config=strategy.args.__dict__,
                reinit=True,
            )
            wandb.define_metric("train/global_step")
            wandb.define_metric("train/*", step_metric="train/global_step", step_sync=True)
            wandb.define_metric("eval/global_step")
            wandb.define_metric("eval/*", step_metric="eval/global_step", step_sync=True)
        if self.strategy.args.use_tensorboard and self._wandb is None and self.strategy.is_rank_0():
            from torch.utils.tensorboard import SummaryWriter
            import os
            os.makedirs(self.strategy.args.use_tensorboard, exist_ok=True)
            log_dir = os.path.join(self.strategy.args.use_tensorboard, strategy.args.wandb_run_name)
            self._tensorboard = SummaryWriter(log_dir=log_dir)

        head_param = registry.head_params[0]
        self.strategy.print(
            f"\033[91m[full_hybrid] mode={update_mode} "
            f"trainable_params={registry.num_trainable_params:,} "
            f"(head={registry.head_numel:,}, backbone={registry.backbone_numel:,}) "
            f"eta={learning_rate} c={current_curvature_scale} rho={history_scale} "
            f"lambda_w={head_damping} lambda_phi={backbone_damping} "
            f"cg_steps={cg_max_steps} mix={gradient_mix} "
            f"param_dtype={head_param.dtype} solver_dtype={solver_dtype or 'match_grad'} "
            f"master={'yes' if master is not None else 'no'}\033[0m"
        )

    # ================================================================ forward

    def concatenated_inputs(self, chosen_ids, c_mask, reject_ids, r_mask):
        def pad_to_length(tensor, length, pad_value, dim=-1):
            if tensor.size(dim) >= length:
                return tensor
            pad_size = list(tensor.shape)
            pad_size[dim] = length - tensor.size(dim)
            return torch.cat(
                [pad_value * torch.ones(*pad_size, dtype=tensor.dtype, device=tensor.device), tensor],
                dim=dim,
            )

        max_length = max(chosen_ids.shape[1], reject_ids.shape[1])
        inputs_ids = torch.cat(
            (
                pad_to_length(chosen_ids, max_length, self.tokenizer.pad_token_id),
                pad_to_length(reject_ids, max_length, self.tokenizer.pad_token_id),
            ),
            dim=0,
        )
        max_length = max(c_mask.shape[1], r_mask.shape[1])
        att_masks = torch.cat(
            (pad_to_length(c_mask, max_length, 0), pad_to_length(r_mask, max_length, 0)), dim=0
        )
        return inputs_ids, att_masks

    def forward_with_hidden(self, chosen_ids, c_mask, reject_ids, r_mask):
        """One forward pass -> rewards and per-pair head features z_i = h_+ - h_-.

        Hidden states are detached: they only feed the (detached) curvature rows,
        never the reward path of the loss.
        """
        input_ids, att_masks = self.concatenated_inputs(chosen_ids, c_mask, reject_ids, r_mask)
        all_values, output = self.model(
            input_ids,
            attention_mask=att_masks,
            return_output=True,
            return_hidden_states=True,
        )
        batch_size = chosen_ids.shape[0]
        chosen_rewards = all_values[:batch_size]
        rejected_rewards = all_values[batch_size:]
        hidden_states = output.get("hidden_states", None)
        if hidden_states is None:
            raise RuntimeError("model did not return hidden states; required for head curvature rows")
        z = (hidden_states[:batch_size] - hidden_states[batch_size:]).detach().float()
        aux_loss = output.aux_loss if "aux_loss" in output else 0
        return chosen_rewards, rejected_rewards, z, aux_loss

    def build_current_rows(self, chosen_rewards, rejected_rewards, margin, z):
        """C_t[i,:] = sqrt(omega_i / N) * z_i, per pair (never a batch mean)."""
        with torch.no_grad():
            s = chosen_rewards.detach().float() - rejected_rewards.detach().float()
            if margin is not None:
                s = s - margin.float()
            omega = torch.sigmoid(s) * (1 - torch.sigmoid(s))
            n = float(s.shape[0])
        return (torch.sqrt(omega / n).unsqueeze(-1) * z).detach().float(), omega, s

    # ================================================================= solver

    def _solve(self, grads_graph, rhs, current_rows):
        """Solve for the update direction with the shared damping-retry policy.

        Returns (direction list or None, stats). A retried attempt multiplies the
        damping of both blocks by ``damping_growth_factor`` and restarts CG from
        x=0; the block head solve is recomputed with the accepted damping too.
        """
        c = self.current_curvature_scale
        rho = self.history_scale
        chunk = self.chunk_size
        stats = {"retries": 0, "hvp_calls": 0, "damping_w": self.head_damping,
                 "damping_phi": self.backbone_damping, "cg": None, "failure": None,
                 "gradient_fallback": False}
        head_id = self.registry.head_ids[0]
        head_shape = self.registry.head_params[0].shape

        def residual_ok(cg_stats, rhs_norm):
            if not cg_stats["accepted"]:
                return False
            res = cg_stats.get("residual", 0.0)
            return res <= self.cg_residual_accept_ratio * max(rhs_norm, self.cg_atol)

        def _fail(reason: str):
            stats["failure"] = reason
            self.strategy.print(
                f"[full_hybrid] solve attempt {attempt} failed "
                f"(lambda_w={lam_w:g}, lambda_phi={lam_phi:g}): {reason}")
            torch.cuda.empty_cache()
            return None

        for attempt in range(self.damping_retry_limit + 1):
            lam_w = self.head_damping * (self.damping_growth_factor ** attempt)
            lam_phi = self.backbone_damping * (self.damping_growth_factor ** attempt)
            stats["retries"] = attempt
            stats["damping_w"], stats["damping_phi"] = lam_w, lam_phi

            direction = None
            if self.update_mode in ("full_hvp", "full_hvp_head_fd"):
                if self.update_mode == "full_hvp":
                    matvec = build_full_hvp_matvec(
                        self.registry, grads_graph, c, lam_w, lam_phi,
                        solver_dtype=self.solver_dtype, chunk_size=chunk)
                else:
                    matvec = build_full_hvp_head_fd_matvec(
                        self.registry, grads_graph, self.head_fd, c, lam_w, lam_phi, rho,
                        solver_dtype=self.solver_dtype, chunk_size=chunk)
                x, cg_stats = cg_solve(matvec, rhs, max_steps=self.cg_max_steps,
                                       rtol=self.cg_rtol, atol=self.cg_atol,
                                       chunk_size=chunk)
                stats["cg"] = cg_stats
                stats["hvp_calls"] += cg_stats["matvecs"]
                rhs_norm = norm_list(rhs, chunk)
                if x is not None and residual_ok(cg_stats, rhs_norm):
                    direction = x
                else:
                    stats["failure"] = (f"cg:{cg_stats['failure']}" if x is None
                                        else "cg:residual_too_large")
            else:  # block_fd_hvp / block_hvp
                bb_grads = backbone_grad_slice(self.registry, grads_graph)
                bb_rhs = self.registry.sub_list(rhs, "backbone")
                bb_matvec = build_backbone_matvec(
                    self.registry, bb_grads, c, lam_phi,
                    solver_dtype=self.solver_dtype)
                u_bb, cg_stats = cg_solve(bb_matvec, bb_rhs, max_steps=self.cg_max_steps,
                                          rtol=self.cg_rtol, atol=self.cg_atol,
                                          chunk_size=chunk)
                stats["cg"] = cg_stats
                stats["hvp_calls"] += cg_stats["matvecs"]
                if u_bb is None or not residual_ok(cg_stats, norm_list(bb_rhs, chunk)):
                    stats["failure"] = (f"cg:{cg_stats['failure']}" if u_bb is None
                                        else "cg:residual_too_large")
                else:
                    # head solve: history_scale = rho for block_fd_hvp, 0 for block_hvp.
                    # The head is one small tensor: internal FP32 concat is allowed.
                    head_history = rho if self.update_mode == "block_fd_hvp" else 0.0
                    g_w = rhs[head_id].detach().reshape(-1).float()
                    u_w = self.head_fd.solve_with_current(
                        g_w, current_rows, damping=lam_w,
                        current_scale=c, history_scale=head_history)
                    if not torch.isfinite(u_w).all():
                        stats["failure"] = "head_solve:nonfinite"
                    else:
                        # combine by reference: head slot + backbone slots, no flat vector
                        direction = [None] * len(self.registry.params)
                        direction[head_id] = u_w.reshape(head_shape)
                        for pos, u_bb_i in zip(self.registry.backbone_ids, u_bb):
                            direction[pos] = u_bb_i

            if direction is None:
                _fail(stats["failure"])
                continue

            # gradient mix (default 0: pure second-order direction), per tensor
            if self.gradient_mix > 0:
                m = self.gradient_mix
                for d_i, g_i in zip(direction, rhs):
                    d_i.mul_(1.0 - m).add_(g_i.to(d_i.dtype), alpha=m)
            if not all_finite_list(direction, chunk):
                _fail("direction:nonfinite")
                continue
            rhs_norm = norm_list(rhs, chunk)
            if rhs_norm > self.cg_atol:
                gTd = dot_list(rhs, direction, chunk)
                if gTd <= 0:
                    _fail("not_a_descent_direction")
                    continue
            stats["failure"] = None  # a later successful attempt clears earlier failures
            return direction, stats

        # Retries exhausted: the exact full-parameter BT Hessian is indefinite
        # (the (sigma-1) * grad^2 s term dominates on real models), so CG can fail
        # at every damping level. Plan §6 sanctions a RECORDED pure-gradient
        # fallback that still commits the update and appends history exactly once.
        if self.gradient_fallback:
            stats["gradient_fallback"] = True
            self.total_gradient_fallbacks += 1
            self.strategy.print(
                f"[full_hybrid] solve exhausted {self.damping_retry_limit + 1} attempts "
                f"(last reason: {stats['failure']}); committing a RECORDED gradient fallback step")
            return [g.detach().clone() for g in rhs], stats

        self.strategy.print(
            f"[full_hybrid] step FAILED after {self.damping_retry_limit + 1} attempts "
            f"(last reason: {stats['failure']}); skipping update and history append")
        return None, stats

    # ==================================================================== fit

    def fit(self, args, consumed_samples=0, num_update_steps_per_epoch=None):
        if args.eval_steps == -1:
            args.eval_steps = num_update_steps_per_epoch

        epoch_bar = tqdm(range(self.epochs), desc="Train epoch (full_hybrid)",
                         disable=not self.strategy.is_rank_0())

        total_iter = 0
        torch.cuda.reset_peak_memory_stats()

        for epoch in range(self.epochs):
            if isinstance(self.train_dataloader.sampler, DistributedSampler):
                self.train_dataloader.sampler.set_epoch(epoch)

            step_bar = tqdm(range(len(self.train_dataloader)),
                            desc=f"Train step of epoch {epoch}",
                            disable=not self.strategy.is_rank_0())
            self.model.train()
            acc_mean, loss_mean = 0.0, 0.0

            for data in self.train_dataloader:
                total_iter += 1
                if self.max_train_iter > 0 and total_iter > self.max_train_iter:
                    break

                torch.cuda.synchronize()
                t_start = time.time()
                torch.cuda.reset_peak_memory_stats()

                chosen_ids, c_mask, reject_ids, r_mask, margin = data
                chosen_ids = chosen_ids.squeeze(1).to(torch.cuda.current_device())
                c_mask = c_mask.squeeze(1).to(torch.cuda.current_device())
                reject_ids = reject_ids.squeeze(1).to(torch.cuda.current_device())
                r_mask = r_mask.squeeze(1).to(torch.cuda.current_device())

                # -------- 1. forward at theta_t: rewards + per-pair features
                chosen_reward, reject_reward, z, aux_loss = self.forward_with_hidden(
                    chosen_ids, c_mask, reject_ids, r_mask)
                if self.margin_loss:
                    margin_t = torch.tensor(margin).to(torch.cuda.current_device())
                else:
                    margin_t = None
                # pairwise loss on FP32-cast rewards (graph preserved, no detach)
                preference_loss = self.loss_fn(
                    chosen_reward.float(), reject_reward.float(), margin_t)
                loss = preference_loss  # aux_loss_coef == 0 in the first version

                current_rows, omega, _ = self.build_current_rows(
                    chosen_reward, reject_reward, margin_t, z)
                torch.cuda.synchronize()
                t_forward = time.time() - t_start

                # -------- 2. first-order graph + RHS at the same theta_t
                t_grad_start = time.time()
                grads_graph = torch.autograd.grad(
                    loss, self.registry.params, create_graph=True,
                    retain_graph=True, allow_unused=True)
                rhs = make_rhs(grads_graph, self.registry.params, self.solver_dtype)
                torch.cuda.synchronize()
                t_grad = time.time() - t_grad_start

                # capture scalars before any graph-holding name is released
                loss_item = preference_loss.item()
                chosen_mean = chosen_reward.mean().item()
                reject_mean = reject_reward.mean().item()
                acc = (chosen_reward > reject_reward).float().mean().item()
                acc_mean = acc_mean * 0.9 + 0.1 * acc
                loss_mean = loss_mean * 0.9 + 0.1 * loss_item
                omega_mean = omega.mean().item()

                # -------- 3. solve; no parameter mutation while solving
                t_solve_start = time.time()
                direction, solve_stats = self._solve(grads_graph, rhs, current_rows)
                torch.cuda.synchronize()
                t_solve = time.time() - t_solve_start
                self.total_hvp_calls += solve_stats["hvp_calls"]
                self.total_cg_retries += solve_stats["retries"]

                # -------- 4. release ALL graph-holding references before any write
                grads_graph = None
                rhs = None
                loss = None
                preference_loss = None
                chosen_reward = None
                reject_reward = None
                torch.cuda.empty_cache()

                if direction is None:
                    self.total_fallbacks += 1
                    logs = self._step_logs(loss_item, chosen_mean, reject_mean,
                                           None, None, solve_stats, t_forward, t_grad,
                                           t_solve, 0.0, 0.0, omega_mean,
                                           acc=acc, acc_mean=acc_mean, loss_mean=loss_mean)
                    self._log(args, self.optimizer_step, step_bar, logs, accepted=False)
                    step_bar.update()
                    continue

                # ONE joint commit; clipping is a write-time scalar only
                t_update_start = time.time()
                norm_before, scale = clip_scale_for(direction, self.update_max_norm,
                                                    self.chunk_size)
                if self.master is not None:
                    self.master.update(direction, self.learning_rate, scale, self.chunk_size)
                else:
                    apply_update_list(self.registry.params, direction,
                                      self.learning_rate, scale)
                torch.cuda.synchronize()
                t_update = time.time() - t_update_start
                norm_after = (min(norm_before, self.update_max_norm)
                              if self.update_max_norm else norm_before)

                head_dir = self.registry.sub_list(direction, "head")
                head_norm = math.sqrt(max(dot_list(head_dir, head_dir, self.chunk_size), 0.0))
                bb_dir = self.registry.sub_list(direction, "backbone")
                backbone_norm = math.sqrt(max(dot_list(bb_dir, bb_dir, self.chunk_size), 0.0))
                direction = None

                # -------- 5. append history exactly once, after the commit
                if self.update_mode in MODES_USE_FD:
                    self.head_fd.append(current_rows)

                self.optimizer_step += 1
                self.consumed_pairs += int(current_rows.shape[0])
                self.total_accepted += 1

                logs = self._step_logs(loss_item, chosen_mean, reject_mean,
                                       head_norm, backbone_norm, solve_stats, t_forward,
                                       t_grad, t_solve, t_update, norm_after, omega_mean,
                                       acc=acc, acc_mean=acc_mean, loss_mean=loss_mean)
                self._log(args, self.optimizer_step, step_bar, logs, accepted=True)
                step_bar.update()

            epoch_bar.update()
            if len(self.eval_dataloader) > 0:
                self.evaluate(self.eval_dataloader, self.optimizer_step)

        self.strategy.print(
            f"[full_hybrid] done: optimizer_steps={self.optimizer_step} "
            f"accepted={self.total_accepted} fallbacks={self.total_fallbacks} "
            f"gradient_fallbacks={self.total_gradient_fallbacks} "
            f"cg_retries={self.total_cg_retries} hvp_calls={self.total_hvp_calls}")

    def _step_logs(self, loss_item, chosen_mean, reject_mean, head_norm,
                   backbone_norm, solve_stats, t_forward, t_grad, t_solve, t_update,
                   update_norm, omega_mean, acc=None, acc_mean=None, loss_mean=None):
        cg = solve_stats.get("cg")
        logs = {
            "loss": loss_item,
            "chosen_reward": chosen_mean,
            "reject_reward": reject_mean,
            "optimizer_step": self.optimizer_step,
            "deployment_round": self.deployment_round,
            "update_norm": update_norm,
            "head_update_norm": head_norm if head_norm is not None else float("nan"),
            "backbone_update_norm": backbone_norm if backbone_norm is not None else float("nan"),
            "cg_steps": cg["steps"] if cg else 0,
            "cg_residual": cg["residual"] if cg else float("nan"),
            "cg_converged": bool(cg.get("converged")) if cg else False,
            "hvp_calls": solve_stats["hvp_calls"],
            "damping_w": solve_stats["damping_w"],
            "damping_phi": solve_stats["damping_phi"],
            "cg_retries": solve_stats["retries"],
            "step_failure": solve_stats["failure"] is not None,
            "gradient_fallback": float(bool(solve_stats.get("gradient_fallback"))),
            "total_gradient_fallbacks": self.total_gradient_fallbacks,
            "total_fallbacks": self.total_fallbacks,
            "fd_rows": self.head_fd.num_rows(),
            "fd_trace": self.head_fd.trace(),
            "mean_omega": omega_mean,
            "time_forward": t_forward,
            "time_grad": t_grad,
            "time_solve": t_solve,
            "time_update": t_update,
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        }
        if acc is not None:
            logs.update({"acc": acc, "acc_mean": acc_mean, "loss_mean": loss_mean})
        return logs

    def _log(self, args, global_step, step_bar, logs, accepted=True):
        logs = self.strategy.all_reduce(logs)
        step_bar.set_postfix(logs)
        if self._wandb is not None and self.strategy.is_rank_0() and (
                global_step % args.logging_steps == 0):
            payload = {"train/%s" % k: v for k, v in {**logs, "global_step": global_step}.items()}
            payload["train/accepted"] = float(accepted)
            self._wandb.log(payload)
        elif self._tensorboard is not None and self.strategy.is_rank_0():
            for k, v in logs.items():
                self._tensorboard.add_scalar(f"train/{k}", v, global_step)

    # ================================================================== eval

    def evaluate(self, eval_dataloader, steps=0):
        step_bar = tqdm(range(len(eval_dataloader)), desc="Eval stage of steps %d" % steps,
                        disable=not self.strategy.is_rank_0())
        self.model.eval()
        with torch.no_grad():
            acc, loss_sum = 0.0, 0.0
            rewards = []
            for data in eval_dataloader:
                chosen_ids, c_mask, reject_ids, r_mask, margin = data
                chosen_ids = chosen_ids.squeeze(1).to(torch.cuda.current_device())
                c_mask = c_mask.squeeze(1).to(torch.cuda.current_device())
                reject_ids = reject_ids.squeeze(1).to(torch.cuda.current_device())
                r_mask = r_mask.squeeze(1).to(torch.cuda.current_device())
                input_ids, att_masks = self.concatenated_inputs(chosen_ids, c_mask, reject_ids, r_mask)
                all_values, _ = self.model(input_ids, attention_mask=att_masks, return_output=True)
                chosen_reward = all_values[: chosen_ids.shape[0]]
                reject_reward = all_values[chosen_ids.shape[0]:]
                margin_t = torch.tensor(margin).to(torch.cuda.current_device()) if self.margin_loss else None
                loss = self.loss_fn(chosen_reward.float(), reject_reward.float(), margin_t)
                rewards += [chosen_reward.flatten(), reject_reward.flatten()]
                acc += (chosen_reward > reject_reward).float().mean().item()
                loss_sum += loss.item()
                step_bar.update()

            acc_mean = acc / len(eval_dataloader)
            loss_mean = loss_sum / len(eval_dataloader)
            rewards = torch.cat(rewards).float()
            rewards = self.strategy.all_gather(rewards)

            # persist mean/std for the (optional) normalize_reward inference path
            unwrap_model = self.strategy._unwrap_model(self.model)
            unwrap_model.config.mean = torch.mean(rewards).item()
            unwrap_model.config.std = torch.std(rewards).clamp(min=1e-8).item()

            logs = self.strategy.all_reduce({
                "eval_loss": loss_mean,
                "acc_mean": acc_mean,
                "reward_mean": torch.mean(rewards).item(),
                "reward_std": torch.std(rewards).item(),
            })
            step_bar.set_postfix(logs)
            if self.strategy.is_rank_0():
                if self._wandb is not None:
                    payload = {"eval/%s" % k: v for k, v in {**logs, "global_step": steps}.items()}
                    self._wandb.log(payload)
                elif self._tensorboard is not None:
                    for k, v in logs.items():
                        self._tensorboard.add_scalar(f"eval/{k}", v, steps)
        self.model.train()

    # =============================================================== state

    def online_state(self) -> dict:
        """The trainer-owned part of the paired online state."""
        state = {
            "method": self.update_mode,
            "optimizer_step": self.optimizer_step,
            "consumed_pairs": self.consumed_pairs,
            "deployment_round": self.deployment_round,
            "hyperparams": {
                "learning_rate": self.learning_rate,
                "current_curvature_scale": self.current_curvature_scale,
                "history_scale": self.history_scale,
                "head_damping": self.head_damping,
                "backbone_damping": self.backbone_damping,
                "gradient_mix": self.gradient_mix,
                "cg_max_steps": self.cg_max_steps,
                "update_max_norm": self.update_max_norm,
                "solver_dtype": str(self.solver_dtype),
                "vector_chunk_size": self.chunk_size,
            },
            "param_names": self.registry.names,
            "param_shapes": [list(p.shape) for p in self.registry.params],
            "head_names": self.registry.head_names,
        }
        state["head_fd"] = self.head_fd.state_dict()
        return state
