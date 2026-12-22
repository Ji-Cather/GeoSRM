"""Tensor-list HVP/CG utilities and parameter registry for full-parameter hybrid updates.

Memory-and-precision refactor per the 2026-09-11 spec ("三个 full-update task 的显存与精度修改方案"):

- No per-element int64 indices (the old head/backbone index caches cost ~12 GiB at
  1.5B parameters) and no full-parameter ``torch.cat``/``index_select`` copies.
  Every solve vector is a *list of per-parameter tensors*, aligned with the
  registry's parameter order. Sub-blocks are lists of references.
- HVP uses ``autograd.grad(outputs=grads, inputs=params, grad_outputs=direction)``
  directly (no flat gradient, no flat ``g*v``, no cat output).
- CG uses one global alpha/beta per solve, computed from chunked dot products:
  fixed-size chunks are converted to FP32 *before* multiplying, with an FP64
  accumulator. Never ``sum(a*b, dtype=float64)`` on BF16 inputs — that loses the
  product to BF16 rounding before the reduction.
- Precision policy: ``solver_dtype=None`` means "match the gradient dtype"
  (BF16 model -> BF16 solver vectors); ``torch.float32`` forces an FP32 solver
  over BF16 gradients (boundary conversions are real copies and are on purpose).
  FD sketch / head small-matrix math stays FP32 inside ``head_fd.py``.

The three mode operators (block_fd_hvp / full_hvp_head_fd / full_hvp) keep their
mathematical definitions; only the container changed.
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

__all__ = [
    "ParameterRegistry",
    "hvp_list",
    "cg_solve",
    "dot_list",
    "norm_list",
    "all_finite_list",
    "make_rhs",
    "zeros_like_list",
    "clip_scale_for",
    "apply_update_list",
    "backbone_grad_slice",
    "build_full_hvp_matvec",
    "build_full_hvp_head_fd_matvec",
    "build_backbone_matvec",
]

DEFAULT_CHUNK = 1_048_576

SolveResult = Tuple[Optional[List[torch.Tensor]], Dict]


# --------------------------------------------------------------------- #
# Chunked reductions: FP32 product chunks, FP64 accumulator.
# --------------------------------------------------------------------- #


def _flat(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1)


def dot_list(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor],
             chunk_size: int = DEFAULT_CHUNK) -> float:
    """sum_i a_i . b_i with FP32 chunk products and an FP64 accumulator."""
    acc = None
    for a_i, b_i in zip(a, b):
        if a_i.numel() == 0:
            continue
        fa, fb = _flat(a_i), _flat(b_i)
        for s in range(0, fa.numel(), chunk_size):
            e = s + chunk_size
            product = fa[s:e].float() * fb[s:e].float()
            part = torch.sum(product, dtype=torch.float64)
            acc = part if acc is None else acc + part
    return float(acc) if acc is not None else 0.0


def norm_list(a: Sequence[torch.Tensor], chunk_size: int = DEFAULT_CHUNK) -> float:
    return math.sqrt(max(dot_list(a, a, chunk_size), 0.0))


def all_finite_list(a: Sequence[torch.Tensor], chunk_size: int = DEFAULT_CHUNK) -> bool:
    for t in a:
        f = _flat(t)
        for s in range(0, f.numel(), chunk_size):
            if not bool(torch.isfinite(f[s:s + chunk_size]).all()):
                return False
    return True


def zeros_like_list(ref: Sequence[torch.Tensor]) -> List[torch.Tensor]:
    return [torch.zeros_like(t) for t in ref]


def clone_list(ref: Sequence[torch.Tensor]) -> List[torch.Tensor]:
    return [t.detach().clone() for t in ref]


def make_rhs(grads_graph: Sequence[Optional[torch.Tensor]],
             params: Sequence[nn.Parameter],
             solver_dtype: Optional[torch.dtype]) -> List[torch.Tensor]:
    """Detached RHS aligned with ``params``.

    ``solver_dtype=None`` (match_grad): shares storage with the gradient tensors,
    zero-filling ``None`` positions in the parameter's own dtype. A concrete
    dtype converts (real copies; necessary only for the FP32-over-BF16 control).
    The result must be treated as read-only by callers.
    """
    rhs = []
    for g, p in zip(grads_graph, params):
        if g is None:
            ref_dtype = solver_dtype if solver_dtype is not None else p.dtype
            rhs.append(torch.zeros(p.shape, device=p.device, dtype=ref_dtype))
        elif solver_dtype is None:
            rhs.append(g.detach())
        else:
            rhs.append(g.detach().to(solver_dtype))
    return rhs


# --------------------------------------------------------------------- #
# Registry: parameter-tensor granularity only.
# --------------------------------------------------------------------- #


class ParameterRegistry:
    """Stable name/shape/order mapping between per-parameter tensor lists and
    the (head, backbone) blocks of a reward model.

    Head identification is by parameter-object identity against the value-head
    module. Only parameter-*tensor* ids are kept (``head_ids``/``backbone_ids``);
    per-element indices and full-model flat vectors are intentionally absent.
    """

    def __init__(self, model: nn.Module, value_head_prefix: str = "score"):
        self.model = model
        self.value_head_prefix = getattr(model, "value_head_prefix", value_head_prefix)
        head_module = getattr(model, self.value_head_prefix, None)
        if head_module is None:
            raise ValueError(
                f"Model has no attribute '{self.value_head_prefix}'; cannot identify the value head."
            )
        head_param_ids = {id(p) for _, p in head_module.named_parameters()}
        if not head_param_ids:
            raise ValueError(f"Value head '{self.value_head_prefix}' has no parameters.")

        self.names: List[str] = []
        self.params: List[nn.Parameter] = []
        self.is_head: List[bool] = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            self.names.append(name)
            self.params.append(param)
            self.is_head.append(id(param) in head_param_ids)

        trainable_ids = {id(p) for p in self.params}
        if head_param_ids - trainable_ids:
            raise ValueError(
                "Some value-head parameter(s) are not in the trainable set; the registry "
                "must cover every trainable parameter exactly once."
            )

        self.head_ids = [i for i, h in enumerate(self.is_head) if h]
        self.backbone_ids = [i for i, h in enumerate(self.is_head) if not h]
        self.head_params = [self.params[i] for i in self.head_ids]
        self.backbone_params = [self.params[i] for i in self.backbone_ids]
        self.head_names = [self.names[i] for i in self.head_ids]

        self.total_numel = sum(p.numel() for p in self.params)
        self.head_numel = sum(p.numel() for p in self.head_params)
        self.backbone_numel = self.total_numel - self.head_numel

    # ------------------------------------------------------------------ info

    @property
    def num_trainable_params(self) -> int:
        return self.total_numel

    def sub_list(self, values: Sequence[torch.Tensor], block: str) -> List[torch.Tensor]:
        """References to a block's tensors (no copy)."""
        ids = self.head_ids if block == "head" else self.backbone_ids
        return [values[i] for i in ids]


# --------------------------------------------------------------------- #
# HVP via grad_outputs: no flat vectors, no cat.
# --------------------------------------------------------------------- #


def hvp_list(grads_graph: Sequence[Optional[torch.Tensor]],
             params: Sequence[nn.Parameter],
             direction: Sequence[torch.Tensor]) -> List[torch.Tensor]:
    """Hessian-vector product ``H @ v`` as a per-parameter tensor list.

    ``grads_graph`` holds the first-order gradients of the loss w.r.t. ``params``
    obtained with ``create_graph=True``. ``direction`` is a detached list in the
    same order (solver dtype). Gradient entries that are ``None`` or that do not
    require grad (constant in theta) contribute zero and are skipped as outputs;
    resulting ``None`` slots are zero tensors following the direction's dtype.
    """
    active = [(g, v) for g, v in zip(grads_graph, direction)
              if g is not None and g.requires_grad]
    if not active:
        return zeros_like_list(direction)

    hv = torch.autograd.grad(
        outputs=[g for g, _ in active],
        inputs=list(params),
        grad_outputs=[v.detach().to(g.dtype) for g, v in active],
        retain_graph=True,
        allow_unused=True,
    )
    return [h if h is not None else torch.zeros_like(v)
            for h, v in zip(hv, direction)]


def backbone_grad_slice(registry: "ParameterRegistry",
                        grads_graph: Sequence[Optional[torch.Tensor]]) -> List[Optional[torch.Tensor]]:
    """First-order gradient graph restricted to the backbone (order preserved)."""
    return [grads_graph[i] for i in registry.backbone_ids]


# --------------------------------------------------------------------- #
# CG over tensor lists with global scalars.
# --------------------------------------------------------------------- #


def cg_solve(matvec, rhs: Sequence[torch.Tensor], max_steps: int = 3,
             rtol: float = 1e-4, atol: float = 1e-12,
             chunk_size: int = DEFAULT_CHUNK) -> SolveResult:
    """CG on an implicitly represented (expected SPD) operator, tensor-list form.

    Stopping: ``||r|| <= max(atol, rtol * ||rhs||)``. Reaching ``max_steps``
    without tolerance is accepted-but-not-converged. Failures (return ``None``):
    non-finite matvec or ``p^T A p <= 0`` — reported, never masked. Zero rhs
    short-circuits to the zero direction. ``rhs`` is read-only here; x/r/p own
    their storage.
    """
    stats = {"steps": 0, "matvecs": 0, "residual": 0.0, "converged": False,
             "accepted": False, "failure": None}
    rhs_norm = norm_list(rhs, chunk_size)
    tol = max(atol, rtol * rhs_norm)
    if rhs_norm <= atol:
        stats.update(accepted=True, converged=True)
        return zeros_like_list(rhs), stats

    x = zeros_like_list(rhs)
    r = clone_list(rhs)
    p = clone_list(r)
    rr = dot_list(r, r, chunk_size)

    for k in range(max_steps):
        Ap = matvec(p)
        stats["matvecs"] += 1
        if not all_finite_list(Ap, chunk_size):
            stats.update(failure="nonfinite", steps=k)
            return None, stats
        pAp = dot_list(p, Ap, chunk_size)
        if not math.isfinite(pAp) or pAp <= 0:
            stats.update(failure="negative_curvature", steps=k)
            return None, stats

        # One global alpha per solve; per-tensor in-place updates.
        alpha = rr / pAp
        for x_i, p_i, r_i, Ap_i in zip(x, p, r, Ap):
            x_i.add_(p_i, alpha=alpha)
            r_i.sub_(Ap_i, alpha=alpha)
        del Ap
        rr_new = dot_list(r, r, chunk_size)
        stats["steps"] = k + 1

        if math.sqrt(rr_new) <= tol:
            stats.update(residual=math.sqrt(rr_new), converged=True, accepted=True)
            return x, stats

        beta = rr_new / rr  # corrected Fletcher-Reeves (never the legacy beta==1)
        for p_i, r_i in zip(p, r):
            p_i.mul_(beta).add_(r_i)
        rr = rr_new

    stats.update(residual=math.sqrt(rr), accepted=True, converged=False)
    return x, stats


# --------------------------------------------------------------------- #
# Mode operators (tensor-list form).
# --------------------------------------------------------------------- #


def _to_solver(t: torch.Tensor, solver_dtype: Optional[torch.dtype]) -> torch.Tensor:
    return t if solver_dtype is None or t.dtype == solver_dtype else t.to(solver_dtype)


def build_full_hvp_matvec(registry: "ParameterRegistry",
                          grads_graph: Sequence[Optional[torch.Tensor]],
                          current_scale: float, head_damping: float,
                          backbone_damping: float,
                          solver_dtype: Optional[torch.dtype] = None,
                          chunk_size: int = DEFAULT_CHUNK):
    """``A v = c * H v + Lambda v`` over all parameters (mode ``full_hvp``)."""

    def matvec(v: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        hv = hvp_list(grads_graph, registry.params, v)
        out = []
        for h_i, v_i, is_head in zip(hv, v, registry.is_head):
            h_i = _to_solver(h_i, solver_dtype)
            lam = head_damping if is_head else backbone_damping
            # in place on the freshly produced h_i: no full-size temporaries
            out.append(h_i.mul_(current_scale).add_(v_i.to(h_i.dtype), alpha=lam))
        return out

    return matvec


def build_full_hvp_head_fd_matvec(registry: "ParameterRegistry",
                                  grads_graph: Sequence[Optional[torch.Tensor]],
                                  head_fd, current_scale: float, head_damping: float,
                                  backbone_damping: float, history_scale: float,
                                  solver_dtype: Optional[torch.dtype] = None,
                                  chunk_size: int = DEFAULT_CHUNK):
    """``A v = c * H v + Lambda v + rho * E_w B^T B E_w^T v`` (mode ``full_hvp_head_fd``).

    The head correction is computed only on the head's small tensors and added in
    place — no model-sized correction vector is ever formed. The current head
    curvature is already inside the exact Hessian term (no double counting). With
    an empty sketch or ``history_scale = 0`` this degenerates to ``full_hvp``.
    """

    def matvec(v: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        hv = hvp_list(grads_graph, registry.params, v)
        out = []
        for idx, (h_i, v_i, is_head) in enumerate(zip(hv, v, registry.is_head)):
            h_i = _to_solver(h_i, solver_dtype)
            lam = head_damping if is_head else backbone_damping
            o_i = h_i.mul_(current_scale).add_(v_i.to(h_i.dtype), alpha=lam)
            if is_head and history_scale != 0:
                v_w = v_i.detach().reshape(-1).float()          # head boundary -> FP32
                correction = head_fd.history_matvec(v_w)          # FP32, head-sized
                o_i.reshape(-1).add_(correction, alpha=history_scale)
            out.append(o_i)
        return out

    return matvec


def build_backbone_matvec(registry: "ParameterRegistry",
                          backbone_grads: Sequence[Optional[torch.Tensor]],
                          current_scale: float, backbone_damping: float,
                          solver_dtype: Optional[torch.dtype] = None):
    """``A_phi v = c * H_phiphi v + lambda_phi v`` on the backbone sub-list
    (modes ``block_fd_hvp`` / ``block_hvp``). Restricting both the dot products
    (via grad_outputs) and the second derivative to backbone parameters is what
    excludes the cross-block Hessian terms."""

    def matvec(v_bb: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        hv = hvp_list(backbone_grads, registry.backbone_params, v_bb)
        out = []
        for h_i, v_i in zip(hv, v_bb):
            h_i = _to_solver(h_i, solver_dtype)
            out.append(h_i.mul_(current_scale).add_(v_i.to(h_i.dtype), alpha=backbone_damping))
        return out

    return matvec


# --------------------------------------------------------------------- #
# Commit: scalar-only clipping, per-tensor write.
# --------------------------------------------------------------------- #


def clip_scale_for(direction: Sequence[torch.Tensor], max_norm: Optional[float],
                   chunk_size: int = DEFAULT_CHUNK):
    """Global-norm clip as a write-time scalar (no scaled copy of the direction)."""
    n = norm_list(direction, chunk_size)
    if max_norm is not None and n > max_norm and n > 0:
        return n, max_norm / n
    return n, 1.0


def apply_update_list(params: Sequence[nn.Parameter],
                      direction: Sequence[torch.Tensor],
                      learning_rate: float, scale: float = 1.0) -> None:
    """``theta <- theta - lr * scale * direction`` per parameter, in place."""
    with torch.no_grad():
        for p, d in zip(params, direction):
            p.add_(d.to(p.dtype), alpha=-learning_rate * scale)
