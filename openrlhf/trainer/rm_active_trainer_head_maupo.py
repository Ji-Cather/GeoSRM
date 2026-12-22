"""
M-AUPO: Maximizing Average Uncertainty for Preference Optimization

Exact implementation of Algorithm 3 (M-AUPO) from Lee2025multiple,
extended to the active learning setting (Theorem G.2).

This implementation follows the paper EXACTLY — no FD-sketch approximation.
The cumulative Hessian H_t is maintained as a full d×d matrix, and all
linear systems are solved via torch.linalg.solve.

Algorithm outline (per round t):
1. Active context selection (Thm G.2): x_t = argmax_x f_t(S(x))
2. Greedy assortment selection (Eq. 12, RB loss):
       f_t(S) = (1/(2|S|)) sum_{a,a' in S} mu_dot(z^T theta_t) * ||z||^2_{H_t^{-1}}
   where mu_dot = sigma'(z^T theta_t) = sigma(z^T theta_t)(1 - sigma(z^T theta_t))
   Greedy: seed with best pair, add actions one by one maximizing marginal gain.
3. OMD-RB update (Procedure 2): for each pair (j,k) in lexicographic order:
       H_tilde^{j,k} = H_t + eta * sum_{(j',k')<=(j,k)} nabla^2 ell^{j',k'}(theta^{j',k'})
       theta^{j,k+1} = theta^{j,k} - eta * (H_tilde^{j,k})^{-1} nabla ell^{j,k}(theta^{j,k})
4. Hessian accumulation (Eq. 8):
       H_{t+1} = H_t + sum_{j<k} nabla^2 ell^{j,k}(theta^{j,k+1})
   Note: nabla^2 ell = omega * z z^T (rank-1), with omega evaluated at POST-update theta
   for H_{t+1} (per Eq. 8), and at PRE-update theta for H_tilde (per paper convention).

Theorem G.2 guarantee:
    WorstSubOpt(T) = O~(d/T * sqrt(sum_{t=1}^T 1/|S_t|) + d^2/(kappa*T))
"""

import os
import time
from abc import ABC
from itertools import combinations
from typing import List, Optional, Tuple

import deepspeed
import json
import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from tqdm import tqdm

from openrlhf.models import LogExpLoss, PairWiseLoss
from openrlhf.trainer.maupo_selection import ExactGreedyMaxMixin
from openrlhf.utils.distributed_sampler import DistributedSampler


class RewardModelTrainerMAUPO(ExactGreedyMaxMixin, ABC):
    """
    M-AUPO: Exact OMD with full d×d Hessian (Algorithm 3 + Theorem G.2).

    Based on Lee2025multiple, following the paper EXACTLY — no FD-sketch.
    Maintains full H_t = sum of rank-1 Hessians + lambda*I_d, and solves
    Newton systems via torch.linalg.solve.

    Compared to RewardModelTrainerMultiSet (fd_multiset):
    - Uses exact H^{-1} (no sketch approximation)
    - f_t(x, S) includes mu_dot weighting (paper Eq. 12)
    - Explicitly selects the best context x_t from each batch via M-AUPO scoring
    - x_t = argmax_x f_t(x, S_K(x))
    """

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
        score_type: str = "maupo_uncertainty",
        # OMD parameters (paper-correct, no sketch):
        lambda_reg: float = 0.1,
        learning_rate: float = 1.0,
        max_train_iter: int = -1,
        # Multi-set specific parameters (Algorithm 3):
        K_max: int = 7,           # Maximum assortment size
        rank_break: bool = True,  # Use rank breaking (RB loss)
        debug_config: str = None,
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

        # OMD parameters (paper-correct, no sketch)
        self.lambda_reg = lambda_reg
        self.learning_rate = learning_rate
        self.total_steps = 0

        # Multi-set specific parameters (Algorithm 3)
        self.K_max = K_max
        self.rank_break = rank_break

        # Full Hessian state (paper-correct)
        self.H = None       # H_t: cumulative d×d Hessian, initialized as lambda * I_d
        self.hidden_dim = None

        # Spectral metrics history (for Q1 analysis, saved to JSON at end of training)
        self.spectral_history = []

        # Parse debug config
        self.debug_config = {}
        if debug_config is not None:
            try:
                self.debug_config = json.loads(debug_config)
                self.strategy.print(f"\033[91mDebug config: {self.debug_config}\033[0m")
            except json.JSONDecodeError as e:
                self.strategy.print(f"\033[91mWarning: Failed to parse debug_config: {e}\033[0m")

        if max_train_iter > 0:
            self.total_T = max_train_iter
        else:
            self.total_T = len(train_dataloader) * max_epochs

        if loss == "sigmoid":
            self.loss_fn = PairWiseLoss()
            self.strategy.print("LogSigmoid Loss (M-AUPO Exact OMD, MultiSet Active)")
        else:
            self.loss_fn = LogExpLoss()
            self.strategy.print("LogExp Loss (M-AUPO Exact OMD, MultiSet Active)")

        self.aux_loss = self.args.aux_loss_coef > 1e-8
        self.compute_fp32_loss = getattr(self.args, "compute_fp32_loss", False)

        # wandb/tensorboard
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
            log_dir = os.path.join(self.strategy.args.use_tensorboard, strategy.args.wandb_run_name)
            os.makedirs(log_dir, exist_ok=True)
            self._tensorboard = SummaryWriter(log_dir=log_dir)

    # ==================== OMD Core Methods (paper-correct, no sketch) ====================

    def compute_omega(self, score_diff):
        """omega_t = sigma'(diff) = sigma(diff)(1 - sigma(diff))."""
        prob = torch.sigmoid(score_diff)
        return prob * (1 - prob)

    # ==================== M-AUPO Methods ====================

    def get_value_head_weight(self):
        """Get the value head weight vector (d,)."""
        unwrap_model = self.strategy._unwrap_model(self.model)
        value_head = getattr(unwrap_model, unwrap_model.value_head_prefix)
        return value_head.weight.data.squeeze(0)  # (d,)

    def compute_rewards_from_embeddings(self, embeddings, theta_weight):
        """
        Compute rewards r = emb @ theta^T efficiently (no forward pass needed).
        embeddings: (K, d), theta_weight: (d,)
        Returns: (K,)
        """
        return (embeddings.float() @ theta_weight.float()).to(embeddings.dtype)

    def forward_multi_response(self, model, response_ids, response_masks, batch_K_list):
        """
        Forward pass for multi-response data.
        Returns rewards and hidden states (embeddings at EOS).
        """
        all_values, output = model(
            response_ids,
            attention_mask=response_masks,
            return_output=True,
            return_hidden_states=True,
        )
        rewards = all_values
        hidden_states = output.hidden_states.detach()
        return rewards, hidden_states

    # ==================== Training Loop ====================

    def fit(self, args, consumed_samples=0, num_update_steps_per_epoch=None):
        """
        Main training loop: M-AUPO exact OMD (Theorem G.2 from Lee2025multiple).

        For each round t:
        1. Load batch of candidate contexts, forward all responses -> frozen embeddings
        2. **M-AUPO context selection** (Thm G.2): score each context x via f_t(x, S_K(x))
           (paper Eq. 12: f_t includes mu_dot weighting), select x_t = argmax_x f_t(x, S_K(x))
        3. For the selected context:
           a. Greedy assortment selection -> S_t (size <= K_max)
           b. Rank breaking -> q_t = C(K, 2) pairs
           c. OMD-RB block update (Procedure 2): for each pair p=1..q_t:
              - z_p is fixed (from frozen embeddings)
              - Recompute rewards r = emb @ theta (theta changes within block)
              - PRE-update omega: used for H_tilde (within-round accumulation)
              - Newton step: theta += eta * (-H_tilde^{-1} g)
              - POST-update omega: used for H_{t+1} accumulation (paper Eq. 8)
              - H_tilde += eta * omega_pre * z z^T  (for next pair)
           d. Commit: H_{t+1} = H_t + sum of omega_post * z z^T
        """
        if args.eval_steps == -1:
            args.eval_steps = num_update_steps_per_epoch
        if args.save_steps == -1:
            args.save_steps = float("inf")

        step = consumed_samples // args.train_batch_size * self.strategy.accumulated_gradient + 1
        start_epoch = consumed_samples // args.train_batch_size // num_update_steps_per_epoch
        consumed_samples = consumed_samples % (num_update_steps_per_epoch * args.train_batch_size)

        epoch_bar = tqdm(range(start_epoch, self.epochs), desc="Train epoch (M-AUPO Exact OMD MultiSet)",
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
                if total_trained_samples >= self.max_select_samples:
                    self.strategy.print(f"\033[91mReached max_select_samples ({self.max_select_samples}).\033[0m")
                    return

                total_iter += 1
                if self.max_train_iter > 0 and total_iter > self.max_train_iter:
                    break

                self.total_steps += 1

                # Initialize full Hessian H = lambda * I_d on first iteration (paper: H_1 = lambda I_d)
                if self.H is None:
                    unwrap_model = self.strategy._unwrap_model(self.model)
                    self.hidden_dim = unwrap_model.config.hidden_size
                    device = next(self.model.parameters()).device
                    self.H = self.lambda_reg * torch.eye(self.hidden_dim, device=device, dtype=torch.float32)
                    self.strategy.print(f"\033[91mInitialized M-AUPO exact Hessian: H shape = {self.H.shape}, "
                                        f"lambda = {self.lambda_reg}, K_max = {self.K_max}, "
                                        f"rank_break = {self.rank_break}\033[0m")

                # Parse multi-set data
                response_ids, response_masks, batch_K_list, batch_K_max = data
                response_ids = response_ids.to(torch.cuda.current_device())
                response_masks = response_masks.to(torch.cuda.current_device())

                batch_size = len(batch_K_list)

                # === Forward pass: get frozen embeddings for all responses ===
                time_forward_start = time.time()
                with torch.no_grad():
                    all_rewards, all_embeddings = self.forward_multi_response(
                        self.model, response_ids, response_masks, batch_K_list
                    )
                time_forward = time.time() - time_forward_start
                time_algo_start = time.time()

                # === M-AUPO Context Selection (Eq. 65) ===
                time_score_start = time.time()
                context_scores, selected_per_context = self.compute_maupo_scores_batch(
                    all_embeddings, batch_K_list
                )
                time_score = time.time() - time_score_start

                # Select the best context (highest M-AUPO score)
                best_ctx_idx = context_scores.argmax().item()
                best_score = context_scores[best_ctx_idx].item()

                # Get frozen embeddings for the selected context
                offset = sum(batch_K_list[:best_ctx_idx])
                K_b = batch_K_list[best_ctx_idx]
                if K_b < 2:
                    # Skip if not enough responses
                    step_bar.update()
                    step += 1
                    continue

                emb = all_embeddings[offset:offset + K_b].float()  # (K_b, d)

                # Get value head weight for efficient reward recomputation
                theta_weight = self.get_value_head_weight()  # (d,)
                head_params = [p for p in self.model.parameters() if p.requires_grad]

                # Step 1: Greedy assortment selection (Eq. 63-64)
                # Mixin already returns sorted indices; defensive sort guards against
                # future replacement of the assortment solver.
                selected_idx = sorted(selected_per_context[best_ctx_idx])
                assert selected_idx == sorted(selected_idx)
                K_sel = len(selected_idx)
                if K_sel < 2:
                    step_bar.update()
                    step += 1
                    continue

                sel_emb = emb[selected_idx]  # (K_sel, d) - frozen

                # Step 2: Rank breaking -> lexicographic pairs (Eq. 66)
                pairs = list(combinations(range(K_sel), 2))  # (i < j)
                q_t = len(pairs)

                # Step 3: OMD-RB block update (Procedure 2, paper-correct)
                # Initialize: theta_{t,0} = theta_t, H_tilde_0 = H_t (cumulative from previous rounds)
                H_work = self.H.clone()  # Working H_tilde: starts at H_t, accumulates within-round
                hessian_accum = []       # Post-update omega * z z^T for H_{t+1} (paper Eq. 8)
                eta = self.learning_rate

                block_loss = 0.0
                block_acc = 0.0

                for p_idx, (i, j) in enumerate(pairs):
                    # z_{ij} = phi_i - phi_j (frozen, fixed throughout block)
                    z_ij = (sel_emb[i] - sel_emb[j]).float()  # (d,)

                    # Re-compute current rewards (theta changes within block)
                    theta_w = self.get_value_head_weight()
                    r_i = torch.dot(sel_emb[i].float(), theta_w.float())
                    r_j = torch.dot(sel_emb[j].float(), theta_w.float())
                    score_diff = r_i - r_j

                    # PRE-update omega (used for H_tilde accumulation, per paper convention)
                    omega_pre = self.compute_omega(score_diff).detach()

                    # Loss: -log sigma(r_i - r_j)  (i is ranked better than j)
                    pair_loss = -torch.log(torch.sigmoid(score_diff) + 1e-8)

                    # Analytical gradient of BT loss at current theta: g = (sigma(z^T theta) - 1) * z
                    sig_val = torch.sigmoid(score_diff).detach()
                    g_t = (sig_val - 1.0) * z_ij

                    # Newton direction: -H_tilde^{-1} g  (H_tilde = H_work)
                    # Solve H_work x = g_t, then direction = -x
                    update = -torch.linalg.solve(H_work.float(), g_t.float()).to(g_t.dtype)

                    # Apply parameter update: theta_{t,p} = theta_{t,p-1} + eta * update
                    with torch.no_grad():
                        param_offset = 0
                        for param in head_params:
                            psize = param.numel()
                            p_update = update[param_offset:param_offset + psize].reshape(param.shape)
                            param.add_(p_update, alpha=eta)
                            param_offset += psize

                    # POST-update omega (used for H_{t+1} accumulation, per paper Eq. 8)
                    theta_w_new = self.get_value_head_weight()
                    r_i_new = torch.dot(sel_emb[i].float(), theta_w_new.float())
                    r_j_new = torch.dot(sel_emb[j].float(), theta_w_new.float())
                    omega_post = self.compute_omega(r_i_new - r_j_new).detach()
                    hessian_accum.append(omega_post * torch.outer(z_ij, z_ij))

                    # Update H_work for next pair: H_tilde += eta * omega_pre * z z^T
                    # (per paper's H_tilde definition: accumulates PRE-update Hessians within round)
                    H_work.add_(torch.outer(z_ij, z_ij), alpha=eta * omega_pre)

                    block_loss += pair_loss.item()
                    block_acc += (r_i > r_j).float().item()

                # Step 4: Commit H_{t+1} = H_t + sum of omega_post * z z^T (paper Eq. 8)
                for h in hessian_accum:
                    self.H.add_(h)

                time_algo_total = time.time() - time_algo_start

                total_trained_samples += 1

                if q_t > 0:
                    avg_loss = block_loss / q_t
                    avg_acc = block_acc / q_t
                else:
                    avg_loss = 0.0
                    avg_acc = 0.0

                acc_mean = acc_mean * 0.9 + 0.1 * avg_acc
                loss_mean = loss_mean * 0.9 + 0.1 * avg_loss

                # Diagnostic: spectral analysis of full Hessian H
                with torch.no_grad():
                    if self.H is not None:
                        eigs = torch.linalg.eigvalsh(self.H.float())
                        eigs_sorted = torch.sort(eigs, descending=True).values
                        trace_H = eigs.sum().item()
                        max_eig_H = eigs_sorted[0].item()
                        min_eig_H = eigs_sorted[-1].item()
                        intrinsic_dim = trace_H / max_eig_H if max_eig_H > 1e-8 else float(len(eigs))

                        # Spectral mass at multiple k values
                        k_values = [8, 16, 32, 64, 128, 256]
                        spectral_mass = {}
                        for k in k_values:
                            k_spectral = min(k, len(eigs))
                            spectral_mass[k] = eigs_sorted[:k_spectral].sum().item() / trace_H if trace_H > 1e-8 else 0.0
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
                    "loss": avg_loss,
                    "acc": avg_acc,
                    "loss_mean": loss_mean,
                    "acc_mean": acc_mean,
                    "lr": self.scheduler.get_last_lr()[0],
                    "min_eig_H": min_eig_H,
                    "trace_H": trace_H,
                    "max_eig_H": max_eig_H,
                    "intrinsic_dim": intrinsic_dim,
                    "spectral_mass_8": spectral_mass[8],
                    "spectral_mass_16": spectral_mass[16],
                    "spectral_mass_32": spectral_mass[32],
                    "spectral_mass_64": spectral_mass[64],
                    "spectral_mass_128": spectral_mass[128],
                    "spectral_mass_256": spectral_mass[256],
                    "total_trained": total_trained_samples,
                    "max_select": self.max_select_samples,
                    "K_max": self.K_max,
                    "best_ctx": best_ctx_idx,
                    "best_score": best_score,
                    "K_sel": K_sel,
                    "q_t": q_t,
                    "batch_size": batch_size,
                    "time_forward": time_forward,
                    "time_score": time_score,
                    "time_algo_total": time_algo_total,
                    "time_step_total": time_forward + time_algo_total,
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

                if total_iter % 50 == 0:
                    self.strategy.print(
                        f"\033[94m[Iter {total_iter}] Trained: {total_trained_samples}/{self.max_select_samples}, "
                        f"Loss: {avg_loss:.4f}, Acc: {avg_acc:.4f}, "
                        f"Best ctx: {best_ctx_idx}, Score: {best_score:.4f}, "
                        f"K_sel: {K_sel}, q_t: {q_t}, "
                        f"min_eig(H): {min_eig_H:.6f}, trace(H): {trace_H:.2f}, "
                        f"intrinsic_dim: {intrinsic_dim:.2f}, "
                        f"sm@32: {spectral_mass[32]:.4f}, sm@128: {spectral_mass[128]:.4f}, sm@256: {spectral_mass[256]:.4f}\033[0m"
                    )

            epoch_bar.update()

        # Save spectral history to JSON for Q1 analysis
        if self.strategy.is_rank_0() and self.spectral_history:
            import json
            spectral_save_path = os.path.join(self.args.save_path, "spectral_metrics.json")
            os.makedirs(self.args.save_path, exist_ok=True)
            with open(spectral_save_path, "w") as f:
                json.dump({
                    "method": "maupo",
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
        """Evaluate pairwise accuracy: best (rank 1) vs worst (rank K) responses."""
        step_bar = tqdm(
            range(eval_dataloader.__len__()),
            desc="Eval of step %d" % steps,
            disable=not self.strategy.is_rank_0(),
        )
        self.model.eval()
        with torch.no_grad():
            acc = 0.0
            rewards_list = []
            loss_sum = 0.0
            n_eval = 0
            for data in eval_dataloader:
                response_ids, response_masks, batch_K_list, batch_K_max = data
                response_ids = response_ids.to(torch.cuda.current_device())
                response_masks = response_masks.to(torch.cuda.current_device())

                all_rewards, _ = self.forward_multi_response(
                    self.model, response_ids, response_masks, batch_K_list
                )

                offset = 0
                for K_b in batch_K_list:
                    if K_b >= 2:
                        best_r = all_rewards[offset]           # rank 1 = best
                        worst_r = all_rewards[offset + K_b - 1]  # rank K = worst
                        acc += (best_r > worst_r).float().item()
                        pair_loss = -torch.log(torch.sigmoid(best_r - worst_r) + 1e-8)
                        loss_sum += pair_loss.item()
                        n_eval += 1
                        rewards_list.extend([best_r, worst_r])
                    offset += K_b
                step_bar.update()

            acc_mean = acc / max(n_eval, 1)
            loss_mean = loss_sum / max(n_eval, 1)

            if rewards_list:
                rewards_t = torch.stack(rewards_list).float()
                rewards_t = self.strategy.all_gather(rewards_t)
                reward_mean = torch.mean(rewards_t)
                reward_std = torch.std(rewards_t).clamp(min=1e-8)
            else:
                reward_mean = torch.tensor(0.0)
                reward_std = torch.tensor(1.0)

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
