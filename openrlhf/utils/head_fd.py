"""Head-space Frequent-Directions curvature state for hybrid full-parameter updates.

Implements :class:`HeadFDCurvature` from ``alg/FD_HVP_full_update_implementation_plan.md``
(§2, §5): a sketch ``B`` (``[<=ell, d]`` rows, float32) that tracks the cumulative
head-space Hessian ``sum_s C_s^T C_s`` of the Bradley-Terry loss, where the current
round's rows are

    ``C_t[i, :] = sqrt(omega_i / N) * (h_+(x_i) - h_-(x_i))``

for a linear, bias-free scalar score head (``d = hidden_size``). Rows are recorded
at the pre-update parameter point and appended exactly once per accepted optimizer
step, after the joint parameter commit.

The stored buffer always holds *all* logically valid history rows: uncompressed
pending rows and compressed rows live in the same tensor, so ``history_matvec``
never silently drops the most recent history. Compression is the standard FD
truncation (insert rows, SVD, shrink singular values by ``sigma_ell^2``) done in
float32. ``state_dict``/``load_state_dict`` persist the full buffer plus counters;
configuration mismatches raise instead of falling back to a fresh sketch.
"""

from typing import Dict, Optional
import math

import torch

__all__ = ["HeadFDCurvature"]


class HeadFDCurvature:
    """FD sketch of the cumulative head-space curvature ``sum C_s^T C_s``."""

    def __init__(self, sketch_size: int, hidden_dim: int,
                 device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32):
        if sketch_size <= 0:
            raise ValueError(f"sketch_size must be positive, got {sketch_size}")
        self.sketch_size = sketch_size
        self.hidden_dim = hidden_dim
        self.device = device
        self.dtype = dtype
        self._rows: Optional[torch.Tensor] = None  # [k, d], k <= sketch_size
        self.compress_count = 0
        self.total_appends = 0

    # ------------------------------------------------------------------ state

    def rows(self) -> Optional[torch.Tensor]:
        """The full logical history buffer (may have fewer than ell rows)."""
        return self._rows

    def num_rows(self) -> int:
        return 0 if self._rows is None else self._rows.shape[0]

    def rank(self) -> int:
        if self._rows is None:
            return 0
        sigma = torch.linalg.svdvals(self._rows.double())
        return int((sigma > 1e-8).sum().item())

    def trace(self) -> float:
        """trace(B^T B) = sum of squared singular values."""
        if self._rows is None:
            return 0.0
        sigma = torch.linalg.svdvals(self._rows.double())
        return float((sigma ** 2).sum().item())

    # ---------------------------------------------------------------- append

    def append(self, rows: torch.Tensor) -> None:
        """Append one step's rows ``C_t`` (``[n, d]`` or ``[d]``, fp32-ified).

        The buffer is the logical history: if it overflows ``ell`` rows, an FD
        compression (truncated SVD shrinking by ``sigma_ell^2``) brings it back
        to ``ell`` rows. No row is dropped before compression.
        """
        rows = rows.detach().to(device=self._device_of(rows), dtype=self.dtype)
        if rows.dim() == 1:
            rows = rows.unsqueeze(0)
        if rows.shape[1] != self.hidden_dim:
            raise ValueError(
                f"row width {rows.shape[1]} does not match hidden_dim {self.hidden_dim}"
            )

        combined = rows if self._rows is None else torch.cat([self._rows, rows], dim=0)
        if combined.shape[0] <= self.sketch_size:
            self._rows = combined
        else:
            self._rows = self._compress(combined)
            self.compress_count += 1
        self.total_appends += 1

    def _compress(self, combined: torch.Tensor) -> torch.Tensor:
        """FD truncation of ``combined [k+j, d]`` to ``ell`` rows (float32)."""
        ell = self.sketch_size
        # SVD on float64 for numerical headroom, stored back as float32.
        U, Sigma, Vh = torch.linalg.svd(combined.double(), full_matrices=False)
        delta = Sigma[ell - 1] ** 2 if Sigma.numel() >= ell and Sigma[ell - 1] > 1e-12 else 0.0
        Sigma_plus = torch.sqrt(torch.clamp(Sigma[:ell] ** 2 - delta, min=0.0))
        return (Sigma_plus.unsqueeze(1) * Vh[:ell]).to(self.dtype)

    def _device_of(self, tensor: torch.Tensor) -> torch.device:
        if self.device is None:
            self.device = tensor.device
        return self.device

    # ---------------------------------------------------------------- matvec

    def history_matvec(self, head_vector: torch.Tensor) -> torch.Tensor:
        """``B^T (B v)`` — the head block of ``B^T B`` applied to ``v``.

        Returns zeros when the history is empty.

        Precision boundary: the input is cast to FP32 for the small-matrix math
        and the result is returned in the input's dtype. The sketch state itself
        is never lowered to BF16.
        """
        if self._rows is None or self._rows.shape[0] == 0:
            return torch.zeros_like(head_vector)
        rows = self._rows.to(head_vector.device)
        v = head_vector.detach().to(self.dtype)
        return ((rows @ v) @ rows).to(head_vector.dtype)

    # ----------------------------------------------------------------- solve

    def solve_with_current(self, grad_head: torch.Tensor, current_rows: torch.Tensor,
                           damping: float, current_scale: float = 1.0,
                           history_scale: float = 1.0) -> torch.Tensor:
        """Solve ``(lambda I + rho B^T B + c C^T C) u = g`` for the head block.

        Woodbury form with ``U = [sqrt(rho) B; sqrt(c) C]``::

            u = lambda^{-1} (g - U^T (lambda I + U U^T)^{-1} U g)

        The current rows enter the solve only; they are *not* inserted into the
        history here (append happens once, after the joint parameter commit).
        ``history_scale = 0`` reduces to the no-history head solve.

        Precision boundary: all internal math is FP32 (Cholesky on the small
        ``[k, k]`` system); the result is returned in ``grad_head``'s dtype.
        """
        if damping <= 0:
            raise ValueError(f"head damping must be positive, got {damping}")

        g = grad_head.detach().to(device=self._device_of(grad_head), dtype=torch.float32)
        C = current_rows.detach().to(self._device_of(grad_head), dtype=torch.float32)
        if C.dim() == 1:
            C = C.unsqueeze(0)

        blocks = []
        if history_scale > 0 and self._rows is not None and self._rows.shape[0] > 0:
            blocks.append(math.sqrt(history_scale) * self._rows.to(g.device))
        if current_scale > 0:
            blocks.append(math.sqrt(current_scale) * C)
        if blocks:
            U = torch.cat(blocks, dim=0)
            U_g = U @ g                                   # [k]
            M = U @ U.T                                   # [k, k]
            M.diagonal().add_(damping)                    # + lambda I
            # Damped by construction (lambda > 0, U U^T PSD): Cholesky with a
            # dense-solve fallback for borderline numerics.
            try:
                L = torch.linalg.cholesky(M)
                M_inv_U_g = torch.cholesky_solve(U_g.unsqueeze(1), L).squeeze(1)
            except Exception:
                M_inv_U_g = torch.linalg.solve(M, U_g)
            u = (g - U.T @ M_inv_U_g) / damping
        else:
            u = g / damping
        return u.to(grad_head.dtype)

    # ------------------------------------------------------------ persistence

    def state_dict(self) -> Dict:
        return {
            "sketch_size": self.sketch_size,
            "hidden_dim": self.hidden_dim,
            "rows": None if self._rows is None else self._rows.detach().cpu().clone(),
            "compress_count": self.compress_count,
            "total_appends": self.total_appends,
        }

    def load_state_dict(self, state: Dict) -> None:
        if state.get("sketch_size") != self.sketch_size:
            raise ValueError(
                f"FD state sketch_size={state.get('sketch_size')} does not match "
                f"current sketch_size={self.sketch_size}"
            )
        if state.get("hidden_dim") != self.hidden_dim:
            raise ValueError(
                f"FD state hidden_dim={state.get('hidden_dim')} does not match "
                f"current hidden_dim={self.hidden_dim}"
            )
        rows = state.get("rows")
        if rows is not None:
            if rows.dim() != 2 or rows.shape[1] != self.hidden_dim:
                raise ValueError(f"FD state rows have invalid shape {tuple(rows.shape)}")
            if rows.shape[0] > self.sketch_size:
                raise ValueError(
                    f"FD state has {rows.shape[0]} rows > sketch_size {self.sketch_size}"
                )
            rows = rows.to(device=self.device or rows.device, dtype=self.dtype)
        self._rows = rows
        self.compress_count = int(state.get("compress_count", 0))
        self.total_appends = int(state.get("total_appends", 0))
