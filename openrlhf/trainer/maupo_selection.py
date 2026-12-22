"""Shared exact-Hessian GreedyMax selection for M-AUPO baselines.

Provides ExactGreedyMaxMixin, which implements the greedy assortment
selection from Lee2025multiple Eq. 11-12 (RB loss).  Both the M-AUPO and
Uniform-Context+GreedyMax trainers inherit this mixin so that they call
exactly the same selection code — the only algorithmic difference between
the two methods is context selection (argmax vs uniform random).
"""

from itertools import combinations

import torch


class ExactGreedyMaxMixin:
    """Exact-Hessian assortment selection shared by Uniform and M-AUPO.

    The host trainer must define:

    - ``self.H``: current full historical Hessian;
    - ``self.K_max``: maximum assortment size;
    - ``self.get_value_head_weight()``;
    - ``self.compute_omega(score_diff)``.
    """

    def compute_mahal_sq(self, z):
        """Compute z^T H^{-1} z using an exact linear solve."""
        z_float = z.float()
        solution = torch.linalg.solve(self.H.float(), z_float)
        return torch.dot(z_float, solution)

    def compute_mahal_sq_batch(self, z_batch):
        """Compute z_i^T H^{-1} z_i for a batch of row vectors."""
        z_float = z_batch.float()
        solutions = torch.linalg.solve(self.H.float(), z_float.T).T
        return torch.sum(z_float * solutions, dim=-1)

    def compute_maupo_score_context(self, emb):
        """Run exact-Hessian GreedyMax for one context.

        Implements Eq. 11-12 (RB loss) from Lee2025multiple:
            f_t(S) = (1/(2|S|)) sum_{a,a' in S} mu_dot(z^T theta_t) * ||z||^2_{H_t^{-1}}
        Greedy: seed with best pair, add actions one by one maximizing marginal gain.

        Args:
            emb: Frozen response representations with shape ``(A, d)``.

        Returns:
            ``(score, selected_idx)``. ``selected_idx`` is sorted according to
            the original Nectar response order before being returned so that
            rank breaking never mistakes greedy insertion order for preference
            order.
        """
        num_actions = emb.shape[0]
        target_size = min(num_actions, self.K_max)

        if target_size < 2:
            return 0.0, list(range(num_actions))

        theta = self.get_value_head_weight().float()
        pair_weight = {}

        for i, j in combinations(range(num_actions), 2):
            z_ij = (emb[i] - emb[j]).float()
            mahal_sq = self.compute_mahal_sq(z_ij)
            score_diff = torch.dot(z_ij, theta)
            omega = self.compute_omega(score_diff)
            pair_weight[(i, j)] = (omega * mahal_sq).item()

        # Initialize GreedyMax with the most informative pair.
        best_pair = max(pair_weight, key=pair_weight.get)
        selected = list(best_pair)

        if target_size == 2:
            score = pair_weight[best_pair] / 4.0
            return score, sorted(selected)

        current_sum = pair_weight[best_pair]
        current_score = current_sum / (2.0 * len(selected))

        marginals = {}
        for action in range(num_actions):
            if action in selected:
                continue

            cross_sum = sum(
                pair_weight[(min(action, chosen), max(action, chosen))]
                for chosen in selected
            )
            new_size = len(selected) + 1
            marginals[action] = {
                "cross_sum": cross_sum,
                "gain": (
                    (current_sum + cross_sum) / (2.0 * new_size)
                    - current_score
                ),
            }

        for _ in range(2, target_size):
            if not marginals:
                break

            best_action = max(
                marginals,
                key=lambda action: marginals[action]["gain"],
            )

            if marginals[best_action]["gain"] < 0:
                break

            current_sum += marginals[best_action]["cross_sum"]
            selected.append(best_action)
            current_score = current_sum / (2.0 * len(selected))

            del marginals[best_action]

            for action in marginals:
                new_weight = pair_weight[
                    (min(action, best_action), max(action, best_action))
                ]
                marginals[action]["cross_sum"] += new_weight
                new_size = len(selected) + 1
                marginals[action]["gain"] = (
                    (
                        current_sum
                        + marginals[action]["cross_sum"]
                    )
                    / (2.0 * new_size)
                    - current_score
                )

        # Greedy insertion order is not a preference ranking. Nectar responses
        # are stored from best to worst, so restore their original order before
        # rank breaking.
        return current_score, sorted(selected)

    def compute_maupo_scores_batch(self, all_embeddings, batch_K_list):
        """Compute GreedyMax scores and assortments for all batch contexts."""
        scores = []
        selected_per_context = []
        offset = 0

        for num_actions in batch_K_list:
            if num_actions < 2:
                scores.append(0.0)
                selected_per_context.append(list(range(num_actions)))
                offset += num_actions
                continue

            emb = all_embeddings[offset : offset + num_actions]
            score, selected = self.compute_maupo_score_context(emb)
            scores.append(score)
            selected_per_context.append(selected)
            offset += num_actions

        return (
            torch.tensor(scores, device=all_embeddings.device),
            selected_per_context,
        )
