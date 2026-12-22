"""
FD-Active: Algorithm 3 (FD multiset) + M-AUPO active context selection (Theorem G.2)

Combines the best of both worlds:
- M-AUPO-style active context selection: x_t = argmax_x f_t(x, S_K(x))
  Only trains on the most uncertain context per batch → better sample efficiency
- FD sketch-based Hessian approximation: ||z||^2_{H^{-1}} via sketch S (m×d)
  O(m²d) per solve instead of O(d³) for full Hessian → computationally cheaper

Context scoring uses FD-sketch Mahalanobis norm:
    f_t^FD(x, S) = (1/(2|S|)) sum_{a,a' in S} sigma'(z^T theta_t) * ||z||^2_{H_hat^{-1}}
where ||z||^2_{H_hat^{-1}} = lambda^{-1} (||z||^2 - z^T S^T G S z)
and G = (lambda I_m + S S^T)^{-1}

After selecting the best context, the block FD update (Algorithm 3) is applied
only to that context: rank breaking → q_t pairs → proximal Newton with Woodbury.

Usage:
    python pipeline/Nectar/llama/online_active_rlhf_pipeline.py \
        --method fd_active \
        --wandb_key <KEY> \
        --sketch_size 512 \
        --lambda_reg 0.1 \
        --K_max 7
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
from openrlhf.utils.distributed_sampler import DistributedSampler


class RewardModelTrainerFDActive(ABC):
    """
    FD-Active: Algorithm 3 (FD sketch) + M-AUPO active context selection.

    Key difference from Algorithm 3 (fd_multiset):
    - Algorithm 3: processes ALL contexts in batch passively
    - FD-Active: scores all contexts, selects the BEST one (argmax f_t), trains only on it

    Key difference from M-AUPO (Theorem G.2):
    - M-AUPO: uses full d×d Hessian for Mahalanobis norm (O(d³) per solve)
    - FD-Active: uses FD sketch (m×d) for Mahalanobis norm (O(m²d) per solve)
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
        score_type: str = "fd_active_uncertainty",
        # FD-specific parameters:
        sketch_size: int = 32,
        lambda_reg: float = 0.1,
        learning_rate: float = 1.0,
        max_train_iter: int = -1,
        # Multi-set specific parameters:
        K_max: int = 7,
        rank_break: bool = True,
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

        # FD-specific parameters
        self.sketch_size = sketch_size
        self.lambda_reg = lambda_reg
        self.learning_rate = learning_rate
        self.total_steps = 0

        # Multi-set specific parameters
        self.K_max = K_max
        self.rank_break = rank_break

        # FD sketch state
        self.S = None       # B_t: (m, d) sketch matrix
        self.G = None       # (lambda I_m + S S^T)^{-1}: (m, m)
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
            self.strategy.print("LogSigmoid Loss (FD-Active: FD sketch + M-AUPO selection)")
        else:
            self.loss_fn = LogExpLoss()
            self.strategy.print("LogExp Loss (FD-Active: FD sketch + M-AUPO selection)")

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

    # ==================== FD Core Methods ====================

    def compute_M_from_S(self, S_mat):
        """M = S S^T + lambda I_m."""
        m = S_mat.shape[0]
        return S_mat @ S_mat.T + self.lambda_reg * torch.eye(m, device=S_mat.device, dtype=S_mat.dtype)

    def woodbury_solve_with_S(self, g, S_mat):
        """
        Solve (lambda I + S^T S)^{-1} g via Woodbury.
        Result = lambda^{-1}(g - S^T M^{-1} S g), M = S S^T + lambda I_m.
        """
        S_g = S_mat @ g
        M = self.compute_M_from_S(S_mat)
        M_inv_S_g = torch.linalg.solve(M, S_g)
        return (g - S_mat.T @ M_inv_S_g) / self.lambda_reg

    def woodbury_solve(self, g):
        """Solve using the frozen sketch S (= B_t)."""
        return self.woodbury_solve_with_S(g, self.S)

    def compute_omega(self, score_diff):
        """omega_t = sigma'(diff) = sigma(diff)(1 - sigma(diff))."""
        prob = torch.sigmoid(score_diff)
        return prob * (1 - prob)

    def fd_insert(self, S_mat, v):
        """
        Standard FD row insertion. Returns (updated_S, shrinkage_delta).
        1. Insert v (replace first zero row or last row)
        2. SVD
        3. delta = sigma_m^2
        4. Truncate: Sigma^+ = sqrt(max(Sigma^2 - delta, 0))
        5. Reconstruct: S^+ = Sigma^+ V^T
        """
        m, d = S_mat.shape
        row_norms = torch.norm(S_mat, dim=1)
        zero_rows = (row_norms < 1e-8).nonzero(as_tuple=True)[0]

        insert_idx = zero_rows[0].item() if len(zero_rows) > 0 else m - 1
        S_mat[insert_idx] = v

        U, Sigma, Vh = torch.linalg.svd(S_mat, full_matrices=False)
        delta = Sigma[-1] ** 2 if Sigma[-1] > 1e-8 else 0.0

        Sigma_sq = Sigma ** 2
        Sigma_plus_sq = torch.clamp(Sigma_sq - delta, min=0)
        Sigma_plus = torch.sqrt(Sigma_plus_sq)

        mask = Sigma_plus > 1e-8
        S_new = (Sigma_plus * mask.float()).unsqueeze(1) * Vh

        return S_new, delta

    def solve_history_with_correction(self, g, S_hist, U_corr):
        """
        Solve (lambda I + S_hist^T S_hist + U_corr U_corr^T)^{-1} g,
        where S_hist is the frozen historical FD sketch and U_corr
        contains exact current-round corrections from previous pairs.

        U_corr has shape (d, r), with columns
            sqrt(eta * omega_pre_j) * z_j.
        """
        original_dtype = g.dtype
        g = g.float()
        S_hist = S_hist.float()

        # A^{-1} g  where A = lambda I + S_hist^T S_hist
        A_inv_g = self.woodbury_solve_with_S(g, S_hist).float()

        if U_corr is None or U_corr.shape[1] == 0:
            return A_inv_g.to(original_dtype)

        U_corr = U_corr.float()

        # A^{-1} U  (column by column)
        A_inv_U = torch.stack(
            [
                self.woodbury_solve_with_S(U_corr[:, j], S_hist).float()
                for j in range(U_corr.shape[1])
            ],
            dim=1,
        )  # (d, r)

        # Woodbury:
        # (A + UU^T)^{-1} g = A^{-1}g - A^{-1}U (I + U^T A^{-1}U)^{-1} U^T A^{-1}g
        middle = (
            torch.eye(U_corr.shape[1], device=U_corr.device, dtype=torch.float32)
            + U_corr.T @ A_inv_U
        )
        rhs = U_corr.T @ A_inv_g
        coef = torch.linalg.solve(middle, rhs)

        result = A_inv_g - A_inv_U @ coef
        return result.to(original_dtype)

    def newton_update_fd_pair(self, g_t, S_hist, U_corr):
        """
        Compute the Newton direction using the frozen historical sketch
        and exact corrections from previously processed pairs.

        H_hat_{t,p-1} = lambda I + B_t^T B_t + eta sum_{j<p} omega_pre_j z_j z_j^T
        Returns: -H_hat^{-1} g_t
        """
        solution = self.solve_history_with_correction(g_t, S_hist, U_corr)
        return -solution

    # ==================== Utility Methods ====================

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

    def _compute_pair_mahal_sq(self, z):
        """
        Compute ||z||^2_{H_hat^{-1}} via FD sketch.
        H_hat = lambda I + S^T S
        ||z||^2_{H_hat^{-1}} = lambda^{-1} (||z||^2 - z^T S^T G S z)
        where G = (lambda I_m + S S^T)^{-1}
        """
        z_float = z.float()
        z_norm_sq = torch.dot(z_float, z_float)
        if self.S is not None:
            S_float = self.S.float()
            G_float = self.G.float()
            S_z = S_float @ z_float
            G_S_z = G_float @ S_z
            z_S_G_S_z = torch.dot(S_z, G_S_z)
            return (z_norm_sq - z_S_G_S_z) / self.lambda_reg
        return z_norm_sq / self.lambda_reg

    # ==================== M-AUPO-style Context Scoring (with FD sketch) ====================

    def compute_fd_score_context(self, emb):
        """
        Compute the FD-active context score f_t^FD(x, S_K(x)).

        Analogous to M-AUPO's compute_maupo_score_context, but uses FD sketch
        for Mahalanobis norm instead of full d×d Hessian.

        f_t^FD(S) = (1/(2|S|)) sum_{a,a' in S} mu_dot(z^T theta_t) * ||z||^2_{H_hat^{-1}}
        where:
        - mu_dot = sigma'(z^T theta_t) = compute_omega(z^T theta_t)
        - ||z||^2_{H_hat^{-1}} via FD sketch (_compute_pair_mahal_sq)

        1. Compute pairwise weights: w[i,j] = mu_dot * mahal for all pairs
        2. Greedy assortment selection (seed with best pair, extend by marginal gain)
        3. Return f_t^FD(x, S) score

        Args:
            emb: (K, d) tensor of frozen response embeddings

        Returns:
            (score, selected_indices): float score and list of selected response indices
        """
        K = emb.shape[0]
        K_target = min(K, self.K_max)
        if K_target < 2:
            return 0.0, list(range(K))

        theta_w = self.get_value_head_weight().float()  # (d,)

        # Step 1: Compute all pairwise weights
        # w[i,j] = mu_dot(z^T theta) * ||z||^2_{H_hat^{-1}}
        pair_weight = {}
        for i, j in combinations(range(K), 2):
            z = (emb[i] - emb[j]).float()
            mahal = self._compute_pair_mahal_sq(z)          # FD sketch Mahalanobis
            r_diff = torch.dot(z, theta_w)                   # z^T theta_t
            mu_dot = self.compute_omega(r_diff)              # sigma'(z^T theta_t)
            pair_weight[(i, j)] = (mu_dot * mahal).item()

        # Step 2: Greedy assortment selection
        # Seed: best pair (highest pairwise weight)
        best_pair = max(pair_weight, key=pair_weight.get)
        selected = list(best_pair)

        if K_target == 2:
            # f_t(S) = (1/(2*|S|)) * sum = (1/4) * w(best pair)
            score = pair_weight[best_pair] / 4.0
            return score, selected

        # Greedy extension: maintain running sum for efficiency
        # f_t(S) = (1/(2|S|)) * sum_{pairs in S} w
        current_sum = pair_weight[best_pair]  # sum of w for pairs in S
        current_F = current_sum / (2.0 * 2)   # f_t(S) = sum / (2|S|), |S|=2

        # Pre-compute marginal contributions for each remaining candidate
        marginals = {}
        for a in range(K):
            if a in selected:
                continue
            cross_sum = sum(pair_weight.get((min(a, i), max(a, i)), 0.0) for i in selected)
            n = len(selected)
            marginals[a] = {
                'cross_sum': cross_sum,
                'gain': (current_sum + cross_sum) / (2.0 * (n + 1)) - current_F,
            }

        for _ in range(2, K_target):
            best_a = max(marginals, key=lambda a: marginals[a]['gain'])
            if marginals[best_a]['gain'] < 0:
                break

            selected.append(best_a)
            n = len(selected)
            current_sum += marginals[best_a]['cross_sum']
            current_F = current_sum / (2.0 * n)

            for a in list(marginals.keys()):
                if a in selected:
                    del marginals[a]
                    continue
                w_new = pair_weight.get((min(a, best_a), max(a, best_a)), 0.0)
                marginals[a]['cross_sum'] += w_new
                marginals[a]['gain'] = (current_sum + marginals[a]['cross_sum']) / (2.0 * (n + 1)) - current_F

        return current_F, selected

    def compute_fd_scores_batch(self, all_embeddings, batch_K_list):
        """
        Compute FD-active scores for all contexts in a batch.

        For each context x in the batch:
        - Compute f_t^FD(x, S_K(x)) using FD sketch Mahalanobis
        - Perform greedy assortment selection to get S_K(x)

        Args:
            all_embeddings: (sum(K_b), d) tensor of frozen embeddings
            batch_K_list: list of K values per context

        Returns:
            scores: (batch_size,) tensor of f_t^FD values
            selected_per_context: list of selected response index lists
        """
        scores = []
        selected_per_context = []

        offset = 0
        for K_b in batch_K_list:
            if K_b < 2:
                scores.append(0.0)
                selected_per_context.append(list(range(K_b)))
                offset += K_b
                continue

            emb = all_embeddings[offset:offset + K_b]
            score, selected = self.compute_fd_score_context(emb)
            scores.append(score)
            selected_per_context.append(selected)
            offset += K_b

        return torch.tensor(scores, device=all_embeddings.device), selected_per_context

    # ==================== Training Loop ====================

    def fit(self, args, consumed_samples=0, num_update_steps_per_epoch=None):
        """
        Main training loop: FD-Active (Algorithm 3 + M-AUPO context selection).

        For each round t:
        1. Load batch, forward all responses -> get frozen embeddings
        2. **Active context selection** (M-AUPO-style, FD-sketch scoring):
           Score each context x via f_t^FD(x, S_K(x)), select x_t = argmax_x f_t^FD
        3. For the selected context ONLY:
           a. Greedy assortment selection -> S_t (size <= K_max)
           b. Rank breaking -> q_t = C(K, 2) pairs
           c. Block FD update: for each pair p=1..q_t:
              - z_p is fixed (from frozen embeddings)
              - Recompute rewards r = emb @ theta (theta changes)
              - Form H_tilde (frozen B_t + pre-update curvature rows)
              - Compute theta_{t,p} via proximal Newton step (Woodbury + Sherman-Morrison)
              - Insert psi = sqrt(omega) * z into working sketch B^+
           d. Commit: B_{t+1} = B^+_{t,q_t}
        """
        if args.eval_steps == -1:
            args.eval_steps = num_update_steps_per_epoch
        if args.save_steps == -1:
            args.save_steps = float("inf")

        step = consumed_samples // args.train_batch_size * self.strategy.accumulated_gradient + 1
        start_epoch = consumed_samples // args.train_batch_size // num_update_steps_per_epoch
        consumed_samples = consumed_samples % (num_update_steps_per_epoch * args.train_batch_size)

        epoch_bar = tqdm(range(start_epoch, self.epochs), desc="Train epoch (FD-Active)",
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

                # Initialize FD sketch on first iteration
                if self.S is None:
                    unwrap_model = self.strategy._unwrap_model(self.model)
                    self.hidden_dim = unwrap_model.config.hidden_size
                    device = next(self.model.parameters()).device
                    self.S = torch.zeros(self.sketch_size, self.hidden_dim, device=device)
                    self.G = torch.eye(self.sketch_size, device=device) / self.lambda_reg
                    self.strategy.print(f"\033[91mInitialized FD-Active sketch: S shape = {self.S.shape}, "
                                        f"K_max = {self.K_max}, rank_break = {self.rank_break}\033[0m")

                # Parse multi-set data
                response_ids, response_masks, batch_K_list, batch_K_max = data
                response_ids = response_ids.to(torch.cuda.current_device())
                response_masks = response_masks.to(torch.cuda.current_device())

                batch_size = len(batch_K_list)

                # === Forward pass: get frozen embeddings for all responses ===
                time_forward_start = time.time()
                all_rewards, all_embeddings = self.forward_multi_response(
                    self.model, response_ids, response_masks, batch_K_list
                )
                time_forward = time.time() - time_forward_start
                time_algo_start = time.time()

                # === Active Context Selection (M-AUPO-style, FD-sketch scoring) ===
                time_score_start = time.time()
                context_scores, selected_per_context = self.compute_fd_scores_batch(
                    all_embeddings, batch_K_list
                )
                time_score = time.time() - time_score_start

                # Select the best context (highest FD-uncertainty score)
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

                # Step 1: Greedy assortment selection (from scoring phase)
                # Sort to restore Nectar's original response ranking before rank breaking.
                selected_idx = sorted(selected_per_context[best_ctx_idx])
                K_sel = len(selected_idx)
                if K_sel < 2:
                    step_bar.update()
                    step += 1
                    continue

                sel_emb = emb[selected_idx]  # (K_sel, d) - frozen

                # Step 2: Rank breaking -> lexicographic pairs
                pairs = list(combinations(range(K_sel), 2))  # (i < j)
                q_t = len(pairs)

                # Step 3: Block FD update — aligned with M-AUPO
                # Freeze historical sketch B_t for the entire round
                S_hist = self.S.clone()

                # Exact current-round corrections (pre-update):
                # columns are sqrt(eta * omega_pre_j) * z_j
                current_corrections = []

                # Historical curvature committed after the round (post-update):
                # rows are sqrt(omega_post_j) * z_j
                historical_rows = []

                eta = self.learning_rate

                block_loss = 0.0
                block_acc = 0.0

                for p_idx, (i, j) in enumerate(pairs):
                    # z_{ij} = phi_i - phi_j (frozen, fixed throughout block)
                    z_ij = (sel_emb[i] - sel_emb[j]).float()  # (d,)

                    # Current rewards at theta_{t,p-1}
                    theta_w = self.get_value_head_weight()
                    r_i = torch.dot(sel_emb[i].float(), theta_w.float())
                    r_j = torch.dot(sel_emb[j].float(), theta_w.float())
                    score_diff = r_i - r_j

                    # Pre-update curvature weight
                    omega_pre = self.compute_omega(score_diff).detach()

                    # Loss: -log sigma(r_i - r_j)
                    pair_loss = -torch.log(torch.sigmoid(score_diff) + 1e-8)

                    # Analytical gradient of BT loss at theta_{t,p-1}
                    sig_val = torch.sigmoid(score_diff).detach()
                    g_t = (sig_val - 1.0) * z_ij

                    # Build U_corr from pairs 1,...,p-1 only
                    if len(current_corrections) == 0:
                        U_corr = None
                    else:
                        U_corr = torch.stack(current_corrections, dim=1)  # (d, p-1)

                    # Newton direction:
                    # -(lambda I + B_t^T B_t + eta sum_{j<p} omega_pre_j z_j z_j^T)^{-1} g_t
                    update = self.newton_update_fd_pair(g_t, S_hist, U_corr)

                    # Apply parameter update: theta_{t,p} = theta_{t,p-1} + eta * update
                    with torch.no_grad():
                        param_offset = 0
                        for param in head_params:
                            psize = param.numel()
                            p_update = update[param_offset:param_offset + psize].reshape(param.shape)
                            param.add_(p_update, alpha=eta)
                            param_offset += psize

                    # Post-update curvature weight (at theta_{t,p})
                    theta_w_new = self.get_value_head_weight()
                    r_i_new = torch.dot(sel_emb[i].float(), theta_w_new.float())
                    r_j_new = torch.dot(sel_emb[j].float(), theta_w_new.float())
                    omega_post = self.compute_omega(r_i_new - r_j_new).detach()

                    # Correction for subsequent pairs: eta * omega_pre * z z^T
                    current_corrections.append(
                        torch.sqrt(torch.clamp(eta * omega_pre, min=0.0)) * z_ij
                    )

                    # For historical Hessian H_{t+1}: omega_post * z z^T (no eta)
                    historical_rows.append(
                        torch.sqrt(torch.clamp(omega_post, min=0.0)) * z_ij
                    )

                    block_loss += pair_loss.item()
                    block_acc += (r_i > r_j).float().item()

                # Step 4: Commit post-update Hessians to the historical FD sketch
                # B_{t+1} = FD(B_t; {sqrt(omega_post_p) * z_p})
                S_next = S_hist.clone()
                for psi_post in historical_rows:
                    S_next, _ = self.fd_insert(S_next, psi_post)
                self.S = S_next

                # Recompute G = (lambda I_m + S S^T)^{-1} via solve (more robust than SVD-based)
                m = self.S.shape[0]
                M = (
                    self.S.float() @ self.S.float().T
                    + self.lambda_reg * torch.eye(m, device=self.S.device, dtype=torch.float32)
                )
                self.G = torch.linalg.solve(M, torch.eye(m, device=self.S.device, dtype=torch.float32))
                time_algo_total = time.time() - time_algo_start
                # === Spectral analysis of H_hat = lambda*I + S^T S ===
                # Eigenvalues from SVD of S (m x d):
                #   - m non-trivial: lambda + sigma_i^2  (i = 1..m)
                #   - (d - m) null-space: lambda
                with torch.no_grad():
                    S_float = self.S.float()
                    Sigma = torch.linalg.svd(S_float, full_matrices=False).S  # (m,) singular values
                    sigma_sq = Sigma ** 2
                    eigs_sketch = self.lambda_reg + sigma_sq  # (m,) non-trivial eigenvalues
                    d = self.hidden_dim

                    trace_H = eigs_sketch.sum().item() + (d - m) * self.lambda_reg
                    max_eig_H = eigs_sketch.max().item()
                    min_eig_H = self.lambda_reg  # null-space eigenvalue is always lambda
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

                

                total_trained_samples += 1

                if q_t > 0:
                    avg_loss = block_loss / q_t
                    avg_acc = block_acc / q_t
                else:
                    avg_loss = 0.0
                    avg_acc = 0.0

                acc_mean = acc_mean * 0.9 + 0.1 * avg_acc
                loss_mean = loss_mean * 0.9 + 0.1 * avg_loss

                sketch_rank = (torch.norm(self.S, dim=1) > 1e-8).sum().item() if self.S is not None else 0

                logs_dict = {
                    "loss": avg_loss,
                    "acc": avg_acc,
                    "loss_mean": loss_mean,
                    "acc_mean": acc_mean,
                    "lr": self.scheduler.get_last_lr()[0],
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
                        f"Best ctx: {best_ctx_idx}, Score: {best_score:.2f}, "
                        f"K_sel: {K_sel}, Sketch rank: {sketch_rank}, "
                        f"trace(H): {trace_H:.2f}, max_eig: {max_eig_H:.4f}, "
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
                    "method": "fd_active",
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

    # ==================== Logging & Evaluation ====================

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
