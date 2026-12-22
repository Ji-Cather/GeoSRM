import time
from openrlhf.models import LogExpLoss, PairWiseLoss
from openrlhf.utils.distributed_sampler import DistributedSampler
import os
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

'''
FD-Sketched OMD for One-Pass Reward Modeling

Implements Algorithm 1 from alg_ver1.pdf:
- Uses Frequent Directions (FD) sketch to approximate Hessian
- Woodbury formula for efficient matrix inversion: O(m^2 d) instead of O(d^3)
- Sherman-Morrison correction for rank-one Hessian updates

Key insight: Bradley-Terry Hessian is rank-1: H_t = V_t V_t^T where V_t = sqrt(omega_t) * z_t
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
        # FD-specific parameters:
        sketch_size: int = 32,      # m, number of sketch rows
        lambda_reg: float = 0.1,    # lambda, regularization parameter
        learning_rate: float = 1.0, # eta, step size for Newton update
        max_train_iter: int = -1,
        debug_config: str = None,
        record_approx_error: bool = False,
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

        # FD-specific parameters
        self.sketch_size = sketch_size
        self.lambda_reg = lambda_reg
        self.learning_rate = learning_rate
        self.total_steps = 0

        # Sketch matrix S (m x hidden_dim) and diagonal G
        # Will be initialized during first forward pass
        self.S = None

        # Spectral metrics history (for Q1 analysis, saved to JSON at end of training)
        self.spectral_history = []
        self.G = None  # Diagonal of (lambda I_m + S S^T)^{-1}, stored as vector
        self.hidden_dim = None

        # === Matrix approximation error diagnostic (Task 2) ===
        self.record_approx_error = record_approx_error
        self.cumulative_hessian = None  # H_cum: accumulated rank-1 Hessians (d×d)
        if self.record_approx_error:
            self.strategy.print("\033[93m[record_approx_error] Enabled: will compute full Hessian "
                                "and record FD approximation error metrics at every step.\033[0m")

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
            self.strategy.print("LogSigmoid Loss (FD-Sketched OMD)")
        else:
            self.loss_fn = LogExpLoss()
            self.strategy.print("LogExp Loss (FD-Sketched OMD)")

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
        """Compute sigmoid derivative omega_t = sigma'(diff) = sigma(diff)(1-sigma(diff))

        Complexity: O(1)
        """
        score_diff = (chosen_reward - reject_reward).mean()  # average over batch
        prob = torch.sigmoid(score_diff)
        omega = prob * (1 - prob)  # sigmoid derivative
        return omega

    def compute_M(self):
        """Compute M = S S^T + lambda I_m

        Complexity: O(m^2 d) for S S^T, but we compute it incrementally
        Returns: M (m x m matrix)
        """
        SS_T = self.S @ self.S.T  # (m, m), complexity O(m^2 d)
        M = SS_T + self.lambda_reg * torch.eye(self.sketch_size, device=self.S.device)
        return M

    def woodbury_solve(self, g):
        """Solve (lambda I + S^T S)^{-1} g using Woodbury formula.

        Formula: result = lambda^{-1}(g - S^T M^{-1} S g)
        where M = S S^T + lambda I_m

        Complexity: O(m^2 d) for S g and S^T v, O(m^3) for linalg.solve(M, ...)
        Total: O(m^2 d + m^3) where m << d
        """
        # Compute S g: O(m d)
        S_g = self.S @ g  # (m,)

        # Compute M^{-1} S g using linalg.solve: O(m^3)
        M = self.compute_M()
        M_inv_S_g = torch.linalg.solve(M, S_g)  # (m,)

        # Compute S^T M^{-1} S g: O(m d)
        S_T_M_inv_S_g = self.S.T @ M_inv_S_g  # (d,)

        # Final result: lambda^{-1}(g - S^T M^{-1} S g)
        result = (g - S_T_M_inv_S_g) / self.lambda_reg  # O(d)

        return result

    def newton_update_fd(self, g_t, z_t, omega, eta):
        """Compute Newton direction using FD sketch + Sherman-Morrison.

        Algorithm 1 Lines 6-8 from alg_ver1.pdf:
        - Line 6: p_t = H^{-1} g_t (Woodbury)
        - Line 7: u_t = H^{-1} z_t (Woodbury)
        - Line 8: q_t = Sherman-Morrison correction

        Complexity: 2 * O(m^2 d) for Woodbury + O(d) for Sherman-Morrison
        Total: O(m^2 d)

        Returns: -q_t (negative Newton direction, consistent with NewtonStep)
                 So param.add_(update, alpha=lr) gives θ = θ - lr * H^{-1} g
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
        # q_t = p_t - (eta * omega * z^T p_t) / (1 + eta * omega * z^T u_t) * u_t
        z_p = torch.dot(z_t, p_t)  # O(d)
        z_u = torch.dot(z_t, u_t)  # O(d)

        # Prevent division by zero
        denominator = 1.0 + eta * omega * z_u
        if abs(denominator) < 1e-8:
            denominator = 1e-8

        coef = (eta * omega * z_p) / denominator
        q_t = p_t - coef * u_t  # O(d)

        # Return negative direction (consistent with NewtonStep: update = -H^{-1}g)
        return (-q_t).to(original_dtype)

    def fd_update(self, V_t):
        """Frequent Directions sketch update.

        Algorithm 2 from alg_ver1.pdf:
        1. Insert V_t into S (replace zero row or last row)
        2. SVD: S = U Sigma V^T
        3. delta = sigma_m^2 (smallest singular value squared)
        4. Truncate: Sigma^+ = sqrt(max(Sigma^2 - delta, 0))
        5. Reconstruct: S^+ = Sigma^+ V^T

        Complexity: O(m^2 d) for SVD
        """
        m, d = self.S.shape

        # Step 1: Find first zero row or replace last row
        row_norms = torch.norm(self.S, dim=1)
        zero_rows = (row_norms < 1e-8).nonzero(as_tuple=True)[0]

        if len(zero_rows) > 0:
            # Insert into first zero row
            insert_idx = zero_rows[0]
        else:
            # S is full, replace last row (will be truncated via SVD)
            insert_idx = m - 1

        # Insert V_t
        self.S[insert_idx] = V_t

        # Step 2: SVD decomposition S = U Sigma Vh
        # Complexity: O(m^2 d)
        U, Sigma, Vh = torch.linalg.svd(self.S, full_matrices=False)

        # Step 3: delta = sigma_m^2 (smallest singular value squared)
        delta = Sigma[-1] ** 2 if Sigma[-1] > 1e-8 else 0

        # Step 4: Truncate Sigma^+ = sqrt(max(Sigma^2 - delta, 0))
        Sigma_squared = Sigma ** 2
        Sigma_plus_squared = torch.clamp(Sigma_squared - delta, min=0)
        Sigma_plus = torch.sqrt(Sigma_plus_squared)

        # Step 5: Reconstruct S^+ = Sigma^+ Vh
        # Zero out rows where Sigma_plus is zero
        mask = Sigma_plus > 1e-8
        Sigma_plus_masked = Sigma_plus * mask.float()
        self.S = Sigma_plus_masked.unsqueeze(1) * Vh  # (m, d)

        return self.S

    # -----------------------------------------------------------------
    # Matrix approximation error diagnostic (Task 2)
    # -----------------------------------------------------------------
    def compute_hessian_rank1(self, z_t: torch.Tensor, chosen_reward: torch.Tensor,
                              reject_reward: torch.Tensor) -> torch.Tensor:
        """Compute the current step's BT Hessian H_t = ω z_t z_t^T.

        Returns a (d, d) matrix in float32.
        """
        logits_diff = chosen_reward - reject_reward
        probs = torch.sigmoid(logits_diff)
        omega = (probs * (1 - probs)).mean()  # scalar
        omega = omega.float()

        z = z_t.float()
        if z.dim() == 1:
            H = omega * torch.outer(z, z)
        else:
            # z is (batch, d): average the rank-1 contributions
            H = omega * (z.T @ z) / z.shape[0]
        return H

    def compute_approx_error_metrics(
        self,
        z_t: torch.Tensor,
        chosen_reward: torch.Tensor,
        reject_reward: torch.Tensor,
        flat_grad: torch.Tensor,
        fd_solution: torch.Tensor,
    ) -> dict:
        """Compute matrix-approximation-quality metrics for the FD diagnostic.

        The "true" matrix the OMD update wants to invert:
            H_true = H_cum + λ·I + H_current   (H_current = ω z_t z_t^T)
        The "approx" matrix FD actually uses:
            H_fd   = S^T S + λ·I + H_current

        Error matrix: E = S^T S - H_cum   (FD sketch vs true cumulative Hessian)

        Returns a dict of scalar metrics to log.
        """
        metrics = {}
        device = flat_grad.device

        # 1. Current Hessian via rank-1 formula: H_t = ω z_t z_t^T
        current_hessian = self.compute_hessian_rank1(z_t, chosen_reward, reject_reward).to(device)
        d = current_hessian.shape[0]
        self.hidden_dim = d

        λ = self.lambda_reg
        η = self.learning_rate

        I_d = torch.eye(d, device=device, dtype=current_hessian.dtype)

        # FD's reconstruction of cumulative Hessian: S^T S
        ST_S = (self.S.T.float() @ self.S.float()) if self.S is not None else torch.zeros_like(current_hessian)

        # True and FD Hessian matrices
        if self.cumulative_hessian is None:
            H_cum = torch.zeros_like(current_hessian)
        else:
            H_cum = self.cumulative_hessian

        # H_true for E_rel_fro: uses ω (standard definition for matrix approximation quality)
        H_true = H_cum + λ * I_d + current_hessian
        # H_true_for_solve: uses ηω (consistent with newton_update_fd's Sherman-Morrison)
        H_true_solve = H_cum + λ * I_d + η * current_hessian
        H_fd_solve = ST_S + λ * I_d + η * current_hessian

        # Error matrix: FD sketch vs true cumulative Hessian
        error_matrix = ST_S - H_cum

        # --- Metric 1: Relative Frobenius norm error ---
        err_fro = torch.linalg.norm(error_matrix, 'fro')
        true_fro = torch.linalg.norm(H_true, 'fro')
        metrics["E_rel_fro"] = (err_fro / (true_fro + 1e-8)).item()

        # --- Metric 2 & 3: Solution error + Cosine similarity ---
        # Use H_true_solve and H_fd_solve (with ηω) for consistency with newton_update_fd
        try:
            v_true = torch.linalg.solve(H_true_solve.float(), flat_grad.float().to(device))
            v_fd = fd_solution.float().to(device)
            sol_diff = torch.linalg.norm(v_true - v_fd)
            v_true_norm = torch.linalg.norm(v_true)
            v_fd_norm = torch.linalg.norm(v_fd)
            metrics["E_sol"] = (sol_diff / (v_true_norm + 1e-8)).item()
            metrics["cosine_sim"] = (torch.sum(v_true * v_fd) /
                                     ((v_true_norm + 1e-8) * (v_fd_norm + 1e-8))).item()
        except RuntimeError as e:
            self.strategy.print(f"[record_approx_error] linalg.solve failed: {e}")
            metrics["E_sol"] = float('nan')
            metrics["cosine_sim"] = float('nan')

        # --- Metric 4: Trace ratio  tr(S^T S) / tr(H_cum + λI) ---
        trace_ST_S = torch.trace(ST_S).item()
        trace_H_cum = torch.trace(H_cum).item()
        trace_denom = trace_H_cum + λ * d
        metrics["trace_ratio"] = trace_ST_S / (trace_denom + 1e-8)

        # --- Metric 5: FD solve residual ‖g - H_fd_solve · x_fd‖ ---
        # H_fd_solve = S^T S + λI + ηω z_t z_t^T (the matrix actually solved by newton_update_fd)
        H_fd_solve_x = H_fd_solve.float() @ fd_solution.float().to(device)
        fd_residual = torch.linalg.norm(flat_grad.float().to(device) - H_fd_solve_x)
        metrics["fd_residual_norm"] = fd_residual.item()

        # --- Extra bookkeeping ---
        metrics["lambda_reg"] = λ
        metrics["trace_ST_S"] = trace_ST_S
        metrics["trace_H_cum"] = trace_H_cum

        # Accumulate this step's Hessian for the NEXT step (H_cum <- H_cum + H_t)
        if self.cumulative_hessian is None:
            self.cumulative_hessian = current_hessian.detach()
        else:
            self.cumulative_hessian = self.cumulative_hessian + current_hessian.detach()

        # Free intermediate tensors
        del current_hessian, H_true, H_true_solve, H_fd_solve, error_matrix, ST_S, I_d
        torch.cuda.empty_cache()

        return metrics

    def _rank_fd_state_path(self, state_path: str):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            root, ext = os.path.splitext(state_path)
            return f"{root}.rank{self.strategy.get_rank()}{ext}"
        return state_path

    def load_fd_state(self, state_path: str):
        """Load the FD sketch from a previous online deployment step."""
        if not state_path:
            return

        rank_state_path = self._rank_fd_state_path(state_path)
        load_path = rank_state_path
        if not os.path.exists(load_path) and rank_state_path != state_path and os.path.exists(state_path):
            load_path = state_path
        if not os.path.exists(load_path):
            self.strategy.print(f"FD state not found at {rank_state_path}; starting with a fresh sketch")
            return

        state = torch.load(load_path, map_location="cpu")
        saved_sketch_size = state.get("sketch_size")
        saved_lambda_reg = state.get("lambda_reg")
        saved_hidden_dim = state.get("hidden_dim")

        if saved_sketch_size != self.sketch_size:
            self.strategy.print(
                f"FD state sketch_size={saved_sketch_size} does not match current sketch_size={self.sketch_size}; "
                "starting with a fresh sketch"
            )
            return
        if saved_lambda_reg is not None and abs(saved_lambda_reg - self.lambda_reg) > 1e-12:
            self.strategy.print(
                f"FD state lambda_reg={saved_lambda_reg} does not match current lambda_reg={self.lambda_reg}; "
                "starting with a fresh sketch"
            )
            return

        unwrap_model = self.strategy._unwrap_model(self.model)
        current_hidden_dim = unwrap_model.config.hidden_size
        if saved_hidden_dim is not None and saved_hidden_dim != current_hidden_dim:
            self.strategy.print(
                f"FD state hidden_dim={saved_hidden_dim} does not match current hidden_dim={current_hidden_dim}; "
                "starting with a fresh sketch"
            )
            return

        device = next(self.model.parameters()).device
        self.S = state["S"].to(device)
        self.hidden_dim = saved_hidden_dim or self.S.shape[1]
        self.total_steps = state.get("total_steps", 0)
        self.strategy.print(
            f"Loaded FD state from {load_path}: S shape = {self.S.shape}, total_steps = {self.total_steps}"
        )

    def save_fd_state(self, state_path: str):
        """Save the FD sketch so later deployment steps continue the same online state."""
        if not state_path or self.S is None:
            return

        rank_state_path = self._rank_fd_state_path(state_path)
        state_dir = os.path.dirname(rank_state_path)
        if state_dir:
            os.makedirs(state_dir, exist_ok=True)
        state = {
            "S": self.S.detach().cpu(),
            "sketch_size": self.sketch_size,
            "lambda_reg": self.lambda_reg,
            "hidden_dim": self.hidden_dim,
            "total_steps": self.total_steps,
        }
        torch.save(state, rank_state_path)

        if self.strategy.is_rank_0():
            if rank_state_path != state_path:
                torch.save(state, state_path)
            self.strategy.print(f"Saved FD state to {rank_state_path}: S shape = {self.S.shape}")

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

    def concatenated_forward_with_hidden(self, model, chosen_ids, c_mask, reject_ids, r_mask):
        """Forward pass that returns rewards, hidden states, and z_t.

        Key optimization: ONE forward pass to get both rewards and hidden states.

        Returns: chosen_rewards, rejected_rewards, z_t, aux_loss
        """
        input_ids, att_masks = self.concatenated_inputs(chosen_ids, c_mask, reject_ids, r_mask)

        # Single forward pass with hidden states
        all_values, output = model(
            input_ids,
            attention_mask=att_masks,
            return_output=True,
            return_hidden_states=True  # Key: enable hidden states return
        )

        # Get hidden states (model.py lines 228-239)
        hidden_states = output.get("hidden_states", None)

        # Split rewards
        batch_size = chosen_ids.shape[0]
        chosen_rewards = all_values[:batch_size]
        rejected_rewards = all_values[batch_size:]

        # Compute z_t = chosen_hidden - rejected_hidden
        if hidden_states is not None:
            # CRITICAL: detach hidden_states to prevent memory accumulation
            # hidden_states carries the entire LLM computation graph
            chosen_hidden = hidden_states[:batch_size].detach()      # (batch, hidden_dim)
            rejected_hidden = hidden_states[batch_size:].detach()    # (batch, hidden_dim)
            z_t = (chosen_hidden - rejected_hidden).mean(dim=0)  # (hidden_dim,)
        else:
            z_t = None

        # aux_loss (MoE models)
        aux_loss = output.aux_loss if "aux_loss" in output else []

        return chosen_rewards, rejected_rewards, z_t, aux_loss

    # ==================== Training Loop ====================

    def fit(self, args, consumed_samples=0, num_update_steps_per_epoch=None):
        """Main training loop - FD-Sketched OMD implementation."""
        if args.eval_steps == -1:
            args.eval_steps = num_update_steps_per_epoch
        if args.save_steps == -1:
            args.save_steps = float("inf")

        step = consumed_samples // args.train_batch_size * self.strategy.accumulated_gradient + 1
        start_epoch = consumed_samples // args.train_batch_size // num_update_steps_per_epoch
        consumed_samples = consumed_samples % (num_update_steps_per_epoch * args.train_batch_size)

        epoch_bar = tqdm(range(start_epoch, self.epochs), desc="Train epoch (FD)",
                         disable=not self.strategy.is_rank_0())

        total_iter = 0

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
                    self.strategy.print(f"Initialized FD sketch: S shape = {self.S.shape}")

                # === 记录基线显存 ===
                mem_before_forward = torch.cuda.memory_allocated()
                time_forward_start = time.time()

                if not self.packing_samples:
                    chosen_ids, c_mask, reject_ids, r_mask, margin = data
                    chosen_ids = chosen_ids.squeeze(1).to(torch.cuda.current_device())
                    c_mask = c_mask.squeeze(1).to(torch.cuda.current_device())
                    reject_ids = reject_ids.squeeze(1).to(torch.cuda.current_device())
                    r_mask = r_mask.squeeze(1).to(torch.cuda.current_device())

                    # Step 1: One forward pass to get rewards + z_t
                    chosen_reward, reject_reward, z_t, aux_loss = self.concatenated_forward_with_hidden(
                        self.model, chosen_ids, c_mask, reject_ids, r_mask
                    )
                else:
                    packed_input_ids, packed_attention_masks, packed_seq_lens, margin = data
                    packed_input_ids, packed_attention_masks = packed_input_ids.to(
                        torch.cuda.current_device()
                    ), packed_attention_masks.to(torch.cuda.current_device())

                    # Step 1: One forward pass to get rewards + z_t (packed samples)
                    chosen_reward, reject_reward, z_t, aux_loss = self.packed_samples_forward_with_hidden(
                        self.model, packed_input_ids, packed_attention_masks, packed_seq_lens
                    )

                # === 记录forward时间和显存 ===
                time_forward_end = time.time()
                mem_after_forward = torch.cuda.memory_allocated()
                time_forward = time_forward_end - time_forward_start
                mem_forward_extra = mem_after_forward - mem_before_forward

                if self.margin_loss:
                    margin = torch.tensor(margin).to(torch.cuda.current_device())
                else:
                    margin = None

                # Step 2: Compute preference loss
                if self.compute_fp32_loss:
                    chosen_reward = chosen_reward.float()
                    reject_reward = reject_reward.float()

                preference_loss = self.loss_fn(chosen_reward, reject_reward, margin)
                preference_loss_item = preference_loss.item()

                if not self.aux_loss:
                    aux_loss = 0

                loss = preference_loss + aux_loss * self.args.aux_loss_coef

                if args.verbose:
                    print(f"Step {self.total_steps}: loss = {preference_loss_item:.4f}")

                # Step 3: Compute gradient g_t
                head_params = []
                for name, param in self.model.named_parameters():
                    if param.requires_grad:
                        head_params.append(param)

                # === 记录gradient计算时间 ===
                time_grad_start = time.time()
                with torch.enable_grad():
                    grads = torch.autograd.grad(loss, head_params, create_graph=True, retain_graph=True)
                # CRITICAL: detach gradients to prevent memory accumulation
                # Similar to NewtonStep's compute_hessian which detaches all intermediate tensors
                g_t = torch.cat([g.reshape(-1).detach() for g in grads if g is not None])
                time_grad_end = time.time()
                time_grad = time_grad_end - time_grad_start

                # Clean up intermediate tensors (same as NewtonStep line 265)
                del grads, loss, preference_loss
                if aux_loss != 0:
                    del aux_loss

                # Step 4: Compute omega (sigmoid derivative)
                omega = self.compute_omega(chosen_reward, reject_reward)
                # Detach omega to ensure V_t won't carry computation graph
                omega = omega.detach()

                # Step 5: Newton direction via FD + Sherman-Morrison
                # === 记录FD Newton时间 ===
                eta = self.learning_rate
                time_fd_start = time.time()
                mem_before_fd = torch.cuda.memory_allocated()

                if z_t is not None:
                    update = self.newton_update_fd(g_t, z_t, omega, eta)
                else:
                    # Fallback to gradient descent if z_t unavailable (e.g., packing_samples)
                    update = -g_t  # Negative gradient for gradient descent

                # === 矩阵近似误差度量 (Task 2 diagnostic) ===
                # Compute BEFORE fd_update so metrics use the same S as newton_update_fd
                approx_error_metrics = {}
                if self.record_approx_error:
                    try:
                        if z_t is None:
                            self.strategy.print("[record_approx_error] z_t is None — "
                                                "skipping metric computation (packed samples not yet supported).")
                            approx_error_metrics = {"E_rel_fro": float('nan'), "E_sol": float('nan'),
                                                    "cosine_sim": float('nan'), "trace_ratio": float('nan'),
                                                    "fd_residual_norm": float('nan')}
                        else:
                            # FD solution: x_fd = H_fd^{-1} g_t = -update
                            # (update = -q_t = -H_fd^{-1} g_t, so x_fd = -update)
                            fd_solution = -update
                            approx_error_metrics = self.compute_approx_error_metrics(
                                z_t, chosen_reward, reject_reward, g_t, fd_solution
                            )
                    except Exception as e:
                        self.strategy.print(f"[record_approx_error] metric computation failed: {e}")
                        approx_error_metrics = {"E_rel_fro": float('nan'), "E_sol": float('nan'),
                                                "cosine_sim": float('nan'), "trace_ratio": float('nan'),
                                                "fd_residual_norm": float('nan')}

                time_fd_end = time.time()
                mem_after_fd = torch.cuda.memory_allocated()
                time_fd_newton = time_fd_end - time_fd_start
                mem_fd_peak = max(0, mem_after_fd - mem_before_fd)

                if args.verbose:
                    print(f"  g_t norm = {torch.norm(g_t).item():.4f}")
                    print(f"  update norm = {torch.norm(update).item():.4f}")
                    print(f"  omega = {omega.item():.4f}")

                # Step 6: Update parameters theta = theta + lr * update
                # === 记录参数更新时间 ===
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

                # Step 7: Compute V_t = sqrt(omega) * z_t
                # === 记录FD update时间 ===
                time_fd_update_start = time.time()
                if z_t is not None:
                    V_t = torch.sqrt(omega) * z_t

                    # Step 8: FD-Update sketch
                    self.fd_update(V_t)
                time_fd_update_end = time.time()
                time_fd_update = time_fd_update_end - time_fd_update_start

                # Logging
                acc = (chosen_reward > reject_reward).float().mean().item()
                acc_mean = acc_mean * 0.9 + 0.1 * acc
                loss_mean = loss_mean * 0.9 + 0.1 * preference_loss_item

                # Compute sketch statistics
                sketch_rank = (torch.norm(self.S, dim=1) > 1e-8).sum().item() if self.S is not None else 0

                # === Spectral analysis of H_hat = lambda*I + S^T S ===
                with torch.no_grad():
                    if self.S is not None:
                        S_float = self.S.float()
                        Sigma = torch.linalg.svd(S_float, full_matrices=False).S
                        sigma_sq = Sigma ** 2
                        eigs_sketch = self.lambda_reg + sigma_sq
                        d = self.hidden_dim
                        m = self.sketch_size

                        trace_H = eigs_sketch.sum().item() + (d - m) * self.lambda_reg
                        max_eig_H = eigs_sketch.max().item()
                        min_eig_H = self.lambda_reg
                        intrinsic_dim = trace_H / max_eig_H if max_eig_H > 1e-8 else float(d)

                        # Spectral mass at multiple k values
                        eigs_sorted = torch.sort(eigs_sketch, descending=True).values
                        k_values = [8, 16, 32, 64, 128, 256]
                        spectral_mass = {}
                        for k in k_values:
                            k_spectral = min(k, d)
                            if k_spectral <= m:
                                spectral_mass[k] = eigs_sorted[:k_spectral].sum().item() / trace_H
                            else:
                                spectral_mass[k] = (eigs_sorted.sum().item() + (k_spectral - m) * self.lambda_reg) / trace_H
                    else:
                        trace_H = 0.0
                        max_eig_H = 0.0
                        min_eig_H = 0.0
                        intrinsic_dim = 0.0
                        spectral_mass = {k: 0.0 for k in [8, 16, 32, 64, 128, 256]}

                    # Accumulate spectral history for JSON export
                    self.spectral_history.append({
                        "step": self.total_steps,
                        "trace_H": trace_H,
                        "max_eig_H": max_eig_H,
                        "min_eig_H": min_eig_H,
                        "intrinsic_dim": intrinsic_dim,
                        "spectral_mass_8": spectral_mass[8],
                        "spectral_mass_16": spectral_mass[16],
                        "spectral_mass_32": spectral_mass[32],
                        "spectral_mass_64": spectral_mass[64],
                        "spectral_mass_128": spectral_mass[128],
                        "spectral_mass_256": spectral_mass[256],
                    })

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
                    "trace_H": trace_H,
                    "max_eig_H": max_eig_H,
                    "min_eig_H": min_eig_H,
                    "intrinsic_dim": intrinsic_dim,
                    "spectral_mass_8": spectral_mass[8],
                    "spectral_mass_16": spectral_mass[16],
                    "spectral_mass_32": spectral_mass[32],
                    "spectral_mass_64": spectral_mass[64],
                    "spectral_mass_128": spectral_mass[128],
                    "spectral_mass_256": spectral_mass[256],
                    # === 时间指标 ===
                    "time_forward": time_forward,
                    "time_grad": time_grad,
                    "time_fd_newton": time_fd_newton,
                    "time_param_update": time_param_update,
                    "time_fd_update": time_fd_update,
                    "time_algo_total": time_grad + time_fd_newton + time_param_update + time_fd_update,  # 算法时间
                    "time_step_total": time_forward + time_grad + time_fd_newton + time_param_update + time_fd_update,  # 单步总时间
                    # === 显存指标（去除model空间） ===
                    "mem_forward_extra": mem_forward_extra,  # forward额外显存
                    "mem_fd_peak": mem_fd_peak,  # FD计算峰值显存
                }

                # === 矩阵近似误差度量 (Task 2) ===
                if self.record_approx_error and approx_error_metrics:
                    logs_dict.update(approx_error_metrics)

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

        # Save spectral history to JSON for Q1 analysis
        if self.strategy.is_rank_0() and self.spectral_history:
            import json
            spectral_save_path = os.path.join(args.save_path, "spectral_metrics.json")
            os.makedirs(args.save_path, exist_ok=True)
            with open(spectral_save_path, "w") as f:
                json.dump({
                    "method": "fd",
                    "sketch_size": self.sketch_size,
                    "lambda_reg": self.lambda_reg,
                    "hidden_dim": self.hidden_dim,
                    "total_steps": len(self.spectral_history),
                    "history": self.spectral_history,
                }, f, indent=2)
            self.strategy.print(f"\033[92mSaved spectral metrics to {spectral_save_path}\033[0m")

        if self._wandb is not None and self.strategy.is_rank_0():
            self._wandb.finish()
        if self._tensorboard is not None and self.strategy.is_rank_0():
            self._tensorboard.close()

    # ==================== Utility Methods (Reuse from NewtonStep) ====================

    def save_logs_and_checkpoints(self, args, global_step, step_bar, logs_dict={}, client_states={}):
        if global_step % args.logging_steps == 0:
            # wandb
            if self._wandb is not None and self.strategy.is_rank_0():
                logs = {"train/%s" % k: v for k, v in {**logs_dict, "global_step": global_step}.items()}
                self._wandb.log(logs)
            # TensorBoard
            elif self._tensorboard is not None and self.strategy.is_rank_0():
                for k, v in logs_dict.items():
                    self._tensorboard.add_scalar(f"train/{k}", v, global_step)

        # eval
        if global_step % args.eval_steps == 0:
            if len(self.eval_dataloader) > 0:
                self.evaluate(self.eval_dataloader, global_step)
        # save ckpt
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

                    chosen_reward, reject_reward, _ = self.concatenated_forward(
                        self.model, chosen_ids, c_mask, reject_ids, r_mask
                    )
                else:
                    packed_input_ids, packed_attention_masks, packed_seq_lens, margin = data
                    packed_input_ids, packed_attention_masks = packed_input_ids.to(
                        torch.cuda.current_device()
                    ), packed_attention_masks.to(torch.cuda.current_device())

                    chosen_reward, reject_reward, _ = self.packed_samples_forward(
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

            # save mean std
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
        """Standard forward pass (without hidden states)."""
        input_ids, att_masks = self.concatenated_inputs(chosen_ids, c_mask, reject_ids, r_mask)
        all_values, output = model(input_ids, attention_mask=att_masks, return_output=True)
        chosen_rewards = all_values[: chosen_ids.shape[0]]
        rejected_rewards = all_values[chosen_ids.shape[0]:]
        aux_loss = output.aux_loss if "aux_loss" in output else []
        return chosen_rewards, rejected_rewards, aux_loss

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

    def packed_samples_forward_with_hidden(self, model, packed_input_ids, packed_attention_masks, packed_seq_lens):
        """Forward pass for packed samples with hidden states for z_t computation.

        Key: ONE forward pass to get both rewards and hidden states.

        Returns: chosen_rewards, rejected_rewards, z_t, aux_loss
        """
        all_values, output = model(
            packed_input_ids,
            attention_mask=packed_attention_masks,
            return_output=True,
            return_hidden_states=True,  # Key: enable hidden states return
            ring_attn_group=self.strategy.ring_attn_group,
            packed_seq_lens=packed_seq_lens,
        )

        # Split rewards
        half_len = len(packed_seq_lens) // 2
        chosen_rewards = all_values[:half_len]
        rejected_rewards = all_values[half_len:]

        # Get hidden states and compute z_t
        hidden_states = output.get("hidden_states", None)
        assert hidden_states is not None, "hidden_states must be returned for z_t computation"

        # hidden_states shape: (1, num_samples, hidden_dim) for packed samples
        # Detach to prevent memory accumulation
        hidden_states = hidden_states.detach()
        chosen_hidden = hidden_states[0, :half_len]  # (half_len, hidden_dim)
        rejected_hidden = hidden_states[0, half_len:]  # (half_len, hidden_dim)
        z_t = (chosen_hidden - rejected_hidden).mean(dim=0)  # (hidden_dim,)

        aux_loss = output.aux_loss if "aux_loss" in output else []

        return chosen_rewards, rejected_rewards, z_t, aux_loss

    def packed_samples_forward(self, model, packed_input_ids, packed_attention_masks, packed_seq_lens):
        """Forward pass for packed samples (without hidden states)."""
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