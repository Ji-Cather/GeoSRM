import os
import time
from abc import ABC
import torch
from torch.optim import Optimizer
from tqdm import tqdm
import copy
from typing import List, Tuple, Optional
from torch import nn
import numpy as np
import deepspeed
import json

from openrlhf.models import LogExpLoss, PairWiseLoss
from openrlhf.utils.distributed_sampler import DistributedSampler
from openrlhf.utils.rm_score_selection import fd_uncertainty_score
'''
FD-Sketched Active Reward Model Trainer

Implements Algorithm 3 from alg_ver2.pdf:
- Active data collection using FD uncertainty score: Ũ = λ^{-1}(||z||^2 - z^T S^T G S z)
- FD-Sketched one-pass update using Algorithm 1
- Efficient Woodbury formula for Hessian approximation: O(m^2 d) instead of O(d^3)
'''

class RewardModelTrainer(ABC):
    def __init__(
        self,
        model,
        strategy,
        optim: Optimizer,
        train_dataloader,
        eval_dataloader,
        scheduler,
        tokenizer,
        max_norm=0.5,
        max_epochs: int = 2,
        loss="sigmoid",
        # Active learning parameters:
        max_select_samples: int = 5000,
        score_type: str = "fd_uncertainty",
        # FD-specific parameters:
        sketch_size: int = 32,
        lambda_reg: float = 0.1,
        learning_rate: float = 1.0,
        max_train_iter: int = -1,
        debug_config: str = None
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.epochs = max_epochs
        self.max_norm = max_norm
        self.model = model
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.scheduler = scheduler
        self.optimizer = optim
        self.tokenizer = tokenizer
        self.args = strategy.args
        self.max_train_iter = max_train_iter

        # Active learning parameters
        self.max_select_samples = max_select_samples
        self.score_type = score_type

        # FD-specific parameters
        self.sketch_size = sketch_size
        self.lambda_reg = lambda_reg
        self.learning_rate = learning_rate
        self.total_steps = 0

        # Sketch matrix S (m x hidden_dim) and G matrix
        # Will be initialized during first forward pass
        self.S = None
        self.G = None  # Diagonal inverse matrix G = (λ I_m + S S^T)^{-1}
        self.hidden_dim = None

        # Parse debug config
        self.debug_config = {}
        if debug_config is not None:
            try:
                self.debug_config = json.loads(debug_config)
                self.strategy.print(f"\033[91mDebug config enabled: {self.debug_config}\033[0m")
            except json.JSONDecodeError as e:
                self.strategy.print(f"\033[91mWarning: Failed to parse debug_config JSON: {e}\033[0m")

        if max_train_iter > 0:
            self.total_T = max_train_iter
        else:
            self.total_T = len(train_dataloader) * max_epochs

        if loss == "sigmoid":
            self.loss_fn = PairWiseLoss()
            self.strategy.print("LogSigmoid Loss (FD-Sketched Active)")
        else:
            self.loss_fn = LogExpLoss()
            self.strategy.print("LogExp Loss (FD-Sketched Active)")

        self.aux_loss = self.args.aux_loss_coef > 1e-8
        self.packing_samples = strategy.args.packing_samples
        self.margin_loss = self.strategy.args.margin_loss
        self.compute_fp32_loss = self.strategy.args.compute_fp32_loss

        # wandb/tensorboard setting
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
            os.makedirs(self.strategy.args.use_tensorboard, exist_ok=True)
            log_dir = os.path.join(self.strategy.args.use_tensorboard, strategy.args.wandb_run_name)
            self._tensorboard = SummaryWriter(log_dir=log_dir)

    # ==================== FD-Specific Methods ====================

    def compute_omega(self, chosen_reward, reject_reward):
        """Compute sigmoid derivative omega_t = σ'(diff) = σ(diff)(1-σ(diff))

        Complexity: O(1)
        """
        score_diff = (chosen_reward - reject_reward).mean()  # average over batch
        prob = torch.sigmoid(score_diff)
        omega = prob * (1 - prob)  # sigmoid derivative
        return omega

    def compute_M(self):
        """Compute M = S S^T + λ I_m

        Complexity: O(m^2 d) for S S^T
        Returns: M (m x m matrix)
        """
        SS_T = self.S @ self.S.T  # (m, m)
        M = SS_T + self.lambda_reg * torch.eye(self.sketch_size, device=self.S.device)
        return M

    def woodbury_solve(self, g):
        """Solve (λ I + S^T S)^{-1} g using Woodbury formula.

        Formula: result = λ^{-1}(g - S^T M^{-1} S g)
        where M = S S^T + λ I_m

        Complexity: O(m^2 d + m^3)
        """
        # Compute S g: O(m d)
        S_g = self.S @ g  # (m,)

        # Compute M^{-1} S g using linalg.solve: O(m^3)
        M = self.compute_M()
        M_inv_S_g = torch.linalg.solve(M, S_g)  # (m,)

        # Compute S^T M^{-1} S g: O(m d)
        S_T_M_inv_S_g = self.S.T @ M_inv_S_g  # (d,)

        # Final result: λ^{-1}(g - S^T M^{-1} S g)
        result = (g - S_T_M_inv_S_g) / self.lambda_reg  # O(d)

        return result

    def newton_update_fd(self, g_t, z_t, omega, eta):
        """Compute Newton direction using FD sketch + Sherman-Morrison.

        Algorithm 1 Lines 6-8 from alg_ver2.pdf:
        - Line 6: p_t = H^{-1} g_t (Woodbury)
        - Line 7: u_t = H^{-1} z_t (Woodbury)
        - Line 8: q_t = Sherman-Morrison correction

        Complexity: O(m^2 d)
        Returns: -q_t (negative Newton direction)
        """
        # Use float32 for numerical stability
        original_dtype = g_t.dtype
        g_t = g_t.float()
        z_t = z_t.float() if z_t is not None else None

        # Line 6: p_t = H^{-1} g_t via Woodbury
        p_t = self.woodbury_solve(g_t)

        # Line 7: u_t = H^{-1} z_t via Woodbury
        u_t = self.woodbury_solve(z_t)

        # Line 8: Sherman-Morrison correction
        # q_t = p_t - (η * ω * z^T p_t) / (1 + η * ω * z^T u_t) * u_t
        z_p = torch.dot(z_t, p_t)  # O(d)
        z_u = torch.dot(z_t, u_t)  # O(d)

        # Prevent division by zero
        denominator = 1.0 + eta * omega * z_u
        if abs(denominator) < 1e-8:
            denominator = 1e-8

        coef = (eta * omega * z_p) / denominator
        q_t = p_t - coef * u_t  # O(d)

        # Return negative direction
        return (-q_t).to(original_dtype)

    def fd_update(self, V_t):
        """Frequent Directions sketch update.

        Algorithm 2 from alg_ver2.pdf:
        1. Insert V_t into S
        2. SVD: S = U Σ V^T
        3. δ = σ_m^2
        4. Truncate: Σ^+ = sqrt(max(Σ^2 - δ, 0))
        5. Reconstruct: S^+ = Σ^+ V^T

        Complexity: O(m^2 d) for SVD
        """
        m, d = self.S.shape

        # Step 1: Find first zero row or replace last row
        row_norms = torch.norm(self.S, dim=1)
        zero_rows = (row_norms < 1e-8).nonzero(as_tuple=True)[0]

        if len(zero_rows) > 0:
            insert_idx = zero_rows[0]
        else:
            insert_idx = m - 1

        # Insert V_t
        self.S[insert_idx] = V_t

        # Step 2: SVD decomposition
        U, Sigma, Vh = torch.linalg.svd(self.S, full_matrices=False)

        # Step 3: δ = σ_m^2
        delta = Sigma[-1] ** 2 if Sigma[-1] > 1e-8 else 0

        # Step 4: Truncate
        Sigma_squared = Sigma ** 2
        Sigma_plus_squared = torch.clamp(Sigma_squared - delta, min=0)
        Sigma_plus = torch.sqrt(Sigma_plus_squared)

        # Step 5: Reconstruct S^+ = Σ^+ Vh
        mask = Sigma_plus > 1e-8
        Sigma_plus_masked = Sigma_plus * mask.float()
        self.S = Sigma_plus_masked.unsqueeze(1) * Vh

        # Update G = (λ I_m + Σ^2)^{-1}
        # Since S S^T = Σ^+ Σ^+^T = diag(Σ_plus^2)
        self.G = torch.diag(1.0 / (self.lambda_reg + Sigma_plus_squared))

        return self.S

    def compute_fd_uncertainty(self, chosen_embeddings, rejected_embeddings):
        """Compute FD uncertainty score for active selection.

        Ũ = λ^{-1}(||z||^2 - z^T S^T G S z)
        Complexity: O(batch * (d + m d + m^2))
        """
        return fd_uncertainty_score(
            chosen_reward=None,
            reject_reward=None,
            chosen_embeddings=chosen_embeddings,
            rejected_embeddings=rejected_embeddings,
            margin=None,
            S=self.S,
            G=self.G,
            lambda_reg=self.lambda_reg
        )

    # ==================== Training Loop ====================

    def fit(self, args, consumed_samples=0, num_update_steps_per_epoch=None):
        """Main training loop - FD-Sketched Active implementation."""
        if args.eval_steps == -1:
            args.eval_steps = num_update_steps_per_epoch
        if args.save_steps == -1:
            args.save_steps = float("inf")

        step = consumed_samples // args.train_batch_size * self.strategy.accumulated_gradient + 1
        start_epoch = consumed_samples // args.train_batch_size // num_update_steps_per_epoch
        consumed_samples = consumed_samples % (num_update_steps_per_epoch * args.train_batch_size)

        epoch_bar = tqdm(range(start_epoch, self.epochs), desc="Train epoch (FD Active)",
                         disable=not self.strategy.is_rank_0())

        total_iter = 0
        total_trained_samples = 0

        for epoch in range(start_epoch, self.epochs):
            if isinstance(self.train_dataloader.sampler, DistributedSampler):
                self.train_dataloader.sampler.set_epoch(
                    epoch, consumed_samples=0 if epoch > start_epoch else consumed_samples
                )

            step_bar = tqdm(
                range(self.train_dataloader.__len__()),
                desc=f"Train step of epoch {epoch}",
                disable=not self.strategy.is_rank_0()
            )

            self.model.train()
            acc_mean = 0
            loss_mean = 0

            for data in self.train_dataloader:
                # Check if we've reached max_select_samples
                if total_trained_samples >= self.max_select_samples:
                    self.strategy.print(f"\033[91mReached max_select_samples ({self.max_select_samples}). Stopping training.\033[0m")
                    return

                total_iter += 1
                if self.max_train_iter > 0 and total_iter > self.max_train_iter:
                    break

                self.total_steps += 1

                # Initialize sketch on first iteration
                if self.S is None:
                    unwrap_model = self.strategy._unwrap_model(self.model)
                    self.hidden_dim = unwrap_model.config.hidden_size
                    device = next(self.model.parameters()).device
                    self.S = torch.zeros(self.sketch_size, self.hidden_dim, device=device)
                    self.G = torch.eye(self.sketch_size, device=device) / self.lambda_reg
                    self.strategy.print(f"Initialized FD sketch: S shape = {self.S.shape}")

                # === Forward pass with hidden states ===
                mem_before_forward = torch.cuda.memory_allocated()
                time_forward_start = time.time()

                if not self.packing_samples:
                    chosen_ids, c_mask, reject_ids, r_mask, margin = data
                    chosen_ids = chosen_ids.squeeze(1).to(torch.cuda.current_device())
                    c_mask = c_mask.squeeze(1).to(torch.cuda.current_device())
                    reject_ids = reject_ids.squeeze(1).to(torch.cuda.current_device())
                    r_mask = r_mask.squeeze(1).to(torch.cuda.current_device())

                    chosen_reward, reject_reward, aux_loss, chosen_embeddings, rejected_embeddings = self.concatenated_forward(
                        self.model, chosen_ids, c_mask, reject_ids, r_mask
                    )
                else:
                    packed_input_ids, packed_attention_masks, packed_seq_lens, margin = data
                    packed_input_ids, packed_attention_masks = packed_input_ids.to(
                        torch.cuda.current_device()
                    ), packed_attention_masks.to(torch.cuda.current_device())

                    chosen_reward, reject_reward, aux_loss, chosen_embeddings, rejected_embeddings = self.packed_samples_forward(
                        self.model, packed_input_ids, packed_attention_masks, packed_seq_lens
                    )

                time_forward_end = time.time()
                mem_after_forward = torch.cuda.memory_allocated()
                time_forward = time_forward_end - time_forward_start
                mem_forward_extra = mem_after_forward - mem_before_forward

                # === Active Selection: Compute FD uncertainty scores ===
                time_score_start = time.time()
                scores = self.compute_fd_uncertainty(chosen_embeddings, rejected_embeddings)
                time_score_end = time.time()
                time_score = time_score_end - time_score_start

                # Select top 25% samples from current batch
                num_select = max(1, len(scores) // 4)
                top_indices = torch.topk(scores, num_select).indices

                # Process selected samples
                if not self.packing_samples:
                    batch_chosen_ids = chosen_ids[top_indices]
                    batch_c_mask = c_mask[top_indices]
                    batch_reject_ids = reject_ids[top_indices]
                    batch_r_mask = r_mask[top_indices]
                    batch_margin = [margin[i] for i in top_indices.tolist()] if margin is not None else None

                    chosen_reward, reject_reward, aux_loss, chosen_embeddings, rejected_embeddings, z_t = self.concatenated_forward_selected(
                        self.model, batch_chosen_ids, batch_c_mask, batch_reject_ids, batch_r_mask
                    )
                else:
                    # Handle packed samples case
                    batch_size = len(packed_seq_lens) // 2
                    chosen_indices = top_indices
                    reject_indices = top_indices + batch_size

                    chosen_seq_lens = packed_seq_lens[:batch_size]
                    reject_seq_lens = packed_seq_lens[batch_size:]

                    chosen_start_positions = [sum(chosen_seq_lens[:i]) for i in range(batch_size)]
                    chosen_end_positions = [sum(chosen_seq_lens[:i + 1]) for i in range(batch_size)]
                    reject_start_positions = [sum(reject_seq_lens[:i]) + sum(chosen_seq_lens) for i in range(batch_size)]
                    reject_end_positions = [sum(reject_seq_lens[:i + 1]) + sum(chosen_seq_lens) for i in range(batch_size)]

                    selected_input_ids = []
                    selected_attention_masks = []
                    selected_seq_lens = []

                    for idx in chosen_indices:
                        start, end = chosen_start_positions[idx], chosen_end_positions[idx]
                        selected_input_ids.append(packed_input_ids[:, start:end])
                        selected_attention_masks.append(packed_attention_masks[:, start:end])
                        selected_seq_lens.append(chosen_seq_lens[idx])

                    for idx in chosen_indices:
                        start, end = reject_start_positions[idx], reject_end_positions[idx]
                        selected_input_ids.append(packed_input_ids[:, start:end])
                        selected_attention_masks.append(packed_attention_masks[:, start:end])
                        selected_seq_lens.append(reject_seq_lens[idx])

                    batch_input_ids = torch.cat(selected_input_ids, dim=1)
                    batch_attention_masks = torch.cat(selected_attention_masks, dim=1)
                    batch_seq_lens = selected_seq_lens
                    batch_margin = [margin[i] for i in chosen_indices.tolist()] if margin is not None else None

                    chosen_reward, reject_reward, aux_loss, chosen_embeddings, rejected_embeddings, z_t = self.packed_samples_forward_selected(
                        self.model, batch_input_ids, batch_attention_masks, batch_seq_lens
                    )

                # Update total trained samples counter
                total_trained_samples += num_select

                # Print progress every 100 updates
                if step % 100 == 0:
                    self.strategy.print(f"\033[94mTotal trained samples: {total_trained_samples}/{self.max_select_samples}\033[0m")

                # === Compute preference loss ===
                if self.margin_loss:
                    batch_margin = torch.tensor(batch_margin).to(torch.cuda.current_device()) if batch_margin is not None else None
                else:
                    batch_margin = None

                if self.compute_fp32_loss:
                    chosen_reward = chosen_reward.float()
                    reject_reward = reject_reward.float()

                preference_loss = self.loss_fn(chosen_reward, reject_reward, batch_margin)
                preference_loss_item = preference_loss.item()

                if not self.aux_loss:
                    aux_loss = 0

                loss = preference_loss + aux_loss * self.args.aux_loss_coef

                # === Compute gradient g_t ===
                time_grad_start = time.time()
                head_params = []
                for name, param in self.model.named_parameters():
                    if param.requires_grad:
                        head_params.append(param)

                with torch.enable_grad():
                    grads = torch.autograd.grad(loss, head_params, create_graph=True, retain_graph=True)
                g_t = torch.cat([g.reshape(-1).detach() for g in grads if g is not None])
                time_grad_end = time.time()
                time_grad = time_grad_end - time_grad_start

                del grads, loss, preference_loss
                if aux_loss != 0:
                    del aux_loss

                # === Compute omega (sigmoid derivative) ===
                omega = self.compute_omega(chosen_reward, reject_reward)
                omega = omega.detach()

                # === FD Newton update ===
                eta = self.learning_rate
                time_fd_start = time.time()
                mem_before_fd = torch.cuda.memory_allocated()

                if z_t is not None:
                    update = self.newton_update_fd(g_t, z_t, omega, eta)
                else:
                    update = -g_t

                time_fd_end = time.time()
                mem_after_fd = torch.cuda.memory_allocated()
                time_fd_newton = time_fd_end - time_fd_start
                mem_fd_peak = max(0, mem_after_fd - mem_before_fd)

                # === Update parameters ===
                time_param_update_start = time.time()
                with torch.no_grad():
                    offset = 0
                    for param in head_params:
                        param_size = param.numel()
                        param_update = update[offset:offset + param_size].reshape(param.shape)
                        param.add_(param_update, alpha=eta)
                        offset += param_size
                time_param_update_end = time.time()
                time_param_update = time_param_update_end - time_param_update_start

                # === FD sketch update ===
                time_fd_update_start = time.time()
                if z_t is not None:
                    V_t = torch.sqrt(omega) * z_t
                    self.fd_update(V_t)
                time_fd_update_end = time.time()
                time_fd_update = time_fd_update_end - time_fd_update_start

                # Logging
                acc = (chosen_reward > reject_reward).float().mean().item()
                acc_mean = acc_mean * 0.9 + 0.1 * acc
                loss_mean = loss_mean * 0.9 + 0.1 * preference_loss_item

                sketch_rank = (torch.norm(self.S, dim=1) > 1e-8).sum().item() if self.S is not None else 0

                logs_dict = {
                    "loss": preference_loss_item,
                    "acc": acc,
                    "chosen_reward": chosen_reward.mean().item(),
                    "reject_reward": reject_reward.mean().item(),
                    "loss_mean": loss_mean,
                    "acc_mean": acc_mean,
                    "lr": self.scheduler.get_last_lr()[0],
                    "omega": omega.item(),
                    "sketch_rank": sketch_rank,
                    "total_trained": total_trained_samples,
                    "max_select": self.max_select_samples,
                    # Time metrics
                    "time_forward": time_forward,
                    "time_score": time_score,
                    "time_grad": time_grad,
                    "time_fd_newton": time_fd_newton,
                    "time_param_update": time_param_update,
                    "time_fd_update": time_fd_update,
                    "time_algo_total": time_grad + time_fd_newton + time_param_update + time_fd_update,
                    "time_step_total": time_forward + time_score + time_grad + time_fd_newton + time_param_update + time_fd_update,
                    # Memory metrics
                    "mem_forward_extra": mem_forward_extra,
                    "mem_fd_peak": mem_fd_peak,
                }

                logs_dict = self.strategy.all_reduce(logs_dict)
                step_bar.set_postfix(logs_dict)
                step_bar.update()

                if step % self.strategy.accumulated_gradient == 0:
                    global_step = step // self.strategy.accumulated_gradient
                    client_states = {"consumed_samples": global_step * args.train_batch_size}
                    self.save_logs_and_checkpoints(args, global_step, step_bar, logs_dict, client_states)

                step += 1
                if step % 10 == 0:
                    torch.cuda.empty_cache()

            epoch_bar.update()

        if self._wandb is not None and self.strategy.is_rank_0():
            self._wandb.finish()
        if self._tensorboard is not None and self.strategy.is_rank_0():
            self._tensorboard.close()

    # ==================== Utility Methods ====================

    def save_logs_and_checkpoints(self, args, global_step, step_bar, logs_dict={}, client_states={}):
        if global_step % args.logging_steps == 0:
            if self._wandb is not None and self.strategy.is_rank_0():
                logs = {"train/%s" % k: v for k, v in {**logs_dict, "global_step": global_step}.items()}
                self._wandb.log(logs)
            elif self._tensorboard is not None and self.strategy.is_rank_0():
                for k, v in logs_dict.items():
                    self._tensorboard.add_scalar(f"train/{k}", v, global_step)

        if global_step % args.eval_steps == 0:
            if len(self.eval_dataloader) > 0:
                self.evaluate(self.eval_dataloader, global_step)

        if global_step % args.save_steps == 0:
            tag = f"global_step{global_step}"
            self.strategy.save_ckpt(
                self.model, args.ckpt_path, tag, args.max_ckpt_num, args.max_ckpt_mem, client_states
            )

    def evaluate(self, eval_dataloader, steps=0):
        step_bar = tqdm(
            range(eval_dataloader.__len__()),
            desc="Eval stage of steps %d" % steps,
            disable=not self.strategy.is_rank_0(),
        )
        self.model.eval()
        with torch.no_grad():
            acc = 0
            rewards = []
            loss_sum = 0
            for data in eval_dataloader:
                if not self.packing_samples:
                    chosen_ids, c_mask, reject_ids, r_mask, margin = data
                    chosen_ids = chosen_ids.squeeze(1).to(torch.cuda.current_device())
                    c_mask = c_mask.squeeze(1).to(torch.cuda.current_device())
                    reject_ids = reject_ids.squeeze(1).to(torch.cuda.current_device())
                    r_mask = r_mask.squeeze(1).to(torch.cuda.current_device())

                    chosen_reward, reject_reward, _ = self.ori_concatenated_forward(
                        self.model, chosen_ids, c_mask, reject_ids, r_mask
                    )
                else:
                    packed_input_ids, packed_attention_masks, packed_seq_lens, margin = data
                    packed_input_ids, packed_attention_masks = packed_input_ids.to(
                        torch.cuda.current_device()
                    ), packed_attention_masks.to(torch.cuda.current_device())

                    chosen_reward, reject_reward, _ = self.ori_packed_samples_forward(
                        self.model, packed_input_ids, packed_attention_masks, packed_seq_lens
                    )

                if self.margin_loss:
                    margin = torch.tensor(margin).to(torch.cuda.current_device())
                else:
                    margin = None

                loss = self.loss_fn(chosen_reward, reject_reward, margin)

                rewards += [chosen_reward.flatten(), reject_reward.flatten()]
                acc += (chosen_reward > reject_reward).float().mean().item()
                loss_sum += loss.item()
                step_bar.update()

            acc_mean = acc / self.eval_dataloader.__len__()
            loss_mean = loss_sum / self.eval_dataloader.__len__()

            rewards = torch.cat(rewards).float()
            rewards = self.strategy.all_gather(rewards)
            reward_mean = torch.mean(rewards)
            reward_std = torch.std(rewards).clamp(min=1e-8)

            self.strategy.print("Set reward mean std")
            unwrap_model = self.strategy._unwrap_model(self.model)
            unwrap_model.config.mean = reward_mean.item()
            unwrap_model.config.std = reward_std.item()

            bar_dict = {
                "eval_loss": loss_mean,
                "acc_mean": acc_mean,
                "reward_mean": reward_mean.item(),
                "reward_std": reward_std.item(),
            }
            logs = self.strategy.all_reduce(bar_dict)
            step_bar.set_postfix(logs)

            if self.strategy.is_rank_0():
                if self._wandb is not None:
                    logs = {"eval/%s" % k: v for k, v in {**logs, "global_step": steps}.items()}
                    self._wandb.log(logs)
                elif self._tensorboard is not None:
                    for k, v in logs.items():
                        self._tensorboard.add_scalar(f"eval/{k}", v, steps)
        self.model.train()

    def concatenated_forward(self, model, chosen_ids, c_mask, reject_ids, r_mask):
        """Forward pass returning rewards and embeddings for active selection."""
        input_ids, att_masks = self.concatenated_inputs(chosen_ids, c_mask, reject_ids, r_mask)
        all_values, output = model(input_ids, attention_mask=att_masks, return_output=True, return_hidden_states=True)
        chosen_rewards = all_values[: chosen_ids.shape[0]]
        rejected_rewards = all_values[chosen_ids.shape[0]:]
        aux_loss = output.aux_loss if "aux_loss" in output else []

        hidden_states = output.hidden_states.detach()
        chosen_embeddings = hidden_states[: chosen_ids.shape[0]]
        rejected_embeddings = hidden_states[chosen_ids.shape[0]:]

        return chosen_rewards, rejected_rewards, aux_loss, chosen_embeddings, rejected_embeddings

    def concatenated_forward_selected(self, model, chosen_ids, c_mask, reject_ids, r_mask):
        """Forward pass for selected samples, returning z_t for FD update."""
        input_ids, att_masks = self.concatenated_inputs(chosen_ids, c_mask, reject_ids, r_mask)
        all_values, output = model(input_ids, attention_mask=att_masks, return_output=True, return_hidden_states=True)
        chosen_rewards = all_values[: chosen_ids.shape[0]]
        rejected_rewards = all_values[chosen_ids.shape[0]:]
        aux_loss = output.aux_loss if "aux_loss" in output else []

        hidden_states = output.hidden_states.detach()
        chosen_embeddings = hidden_states[: chosen_ids.shape[0]]
        rejected_embeddings = hidden_states[chosen_ids.shape[0]:]

        # Compute z_t = chosen_hidden - rejected_hidden (mean over batch)
        z_t = (chosen_embeddings - rejected_embeddings).mean(dim=0)

        return chosen_rewards, rejected_rewards, aux_loss, chosen_embeddings, rejected_embeddings, z_t

    def concatenated_inputs(self, chosen_ids, c_mask, reject_ids, r_mask):
        """Concatenate chosen and rejected inputs."""
        def pad_to_length(tensor, length, pad_value, dim=-1):
            if tensor.size(dim) >= length:
                return tensor
            else:
                pad_size = list(tensor.shape)
                pad_size[dim] = length - tensor.size(dim)
                return torch.cat(
                    [pad_value * torch.ones(*pad_size, dtype=tensor.dtype, device=tensor.device), tensor], dim=dim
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
        att_masks = torch.cat((pad_to_length(c_mask, max_length, 0), pad_to_length(r_mask, max_length, 0)), dim=0)
        return inputs_ids, att_masks

    def packed_samples_forward(self, model, packed_input_ids, packed_attention_masks, packed_seq_lens):
        """Forward pass for packed samples returning rewards and embeddings."""
        all_values, output = model(
            packed_input_ids,
            attention_mask=packed_attention_masks,
            return_output=True,
            ring_attn_group=self.strategy.ring_attn_group,
            packed_seq_lens=packed_seq_lens,
            return_hidden_states=True,
        )
        half_len = len(packed_seq_lens) // 2
        chosen_rewards = all_values[:half_len]
        rejected_rewards = all_values[half_len:]
        aux_loss = output.aux_loss if "aux_loss" in output else []

        hidden_states = output.hidden_states.detach().squeeze(0)
        chosen_embeddings = hidden_states[:half_len]
        rejected_embeddings = hidden_states[half_len:]

        return chosen_rewards, rejected_rewards, aux_loss, chosen_embeddings, rejected_embeddings

    def packed_samples_forward_selected(self, model, packed_input_ids, packed_attention_masks, packed_seq_lens):
        """Forward pass for selected packed samples, returning z_t for FD update."""
        all_values, output = model(
            packed_input_ids,
            attention_mask=packed_attention_masks,
            return_output=True,
            ring_attn_group=self.strategy.ring_attn_group,
            packed_seq_lens=packed_seq_lens,
            return_hidden_states=True,
        )
        half_len = len(packed_seq_lens) // 2
        chosen_rewards = all_values[:half_len]
        rejected_rewards = all_values[half_len:]
        aux_loss = output.aux_loss if "aux_loss" in output else []

        hidden_states = output.hidden_states.detach().squeeze(0)
        chosen_embeddings = hidden_states[:half_len]
        rejected_embeddings = hidden_states[half_len:]

        z_t = (chosen_embeddings - rejected_embeddings).mean(dim=0)

        return chosen_rewards, rejected_rewards, aux_loss, chosen_embeddings, rejected_embeddings, z_t

    def ori_concatenated_forward(self, model, chosen_ids, c_mask, reject_ids, r_mask):
        """Standard forward pass without hidden states."""
        input_ids, att_masks = self.concatenated_inputs(chosen_ids, c_mask, reject_ids, r_mask)
        all_values, output = model(input_ids, attention_mask=att_masks, return_output=True)
        chosen_rewards = all_values[: chosen_ids.shape[0]]
        rejected_rewards = all_values[chosen_ids.shape[0]:]
        aux_loss = output.aux_loss if "aux_loss" in output else []
        return chosen_rewards, rejected_rewards, aux_loss

    def ori_packed_samples_forward(self, model, packed_input_ids, packed_attention_masks, packed_seq_lens):
        """Standard forward pass for packed samples without hidden states."""
        all_values, output = model(
            packed_input_ids,
            attention_mask=packed_attention_masks,
            return_output=True,
            ring_attn_group=self.strategy.ring_attn_group,
            packed_seq_lens=packed_seq_lens,
        )
        half_len = len(packed_seq_lens) // 2
        chosen_rewards = all_values[:half_len]
        rejected_rewards = all_values[half_len:]
        aux_loss = output.aux_loss if "aux_loss" in output else []
        return chosen_rewards, rejected_rewards, aux_loss
