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

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List, Tuple
'''
Only update the head layer of the reward model
'''

def plot_eigenvalue_cumulative_distribution(
    eigenvalues: np.ndarray,
    sketch_sizes: List[int] = None,
    hidden_dim: int = None,
    title: str = "Eigenvalue Cumulative Distribution",
    save_path: Optional[str] = None,
    show: bool = True,
):
    """
    绘制特征值累积分布图，标注不同 sketch size (m) 对应的累积占比

    Args:
        eigenvalues: 特征值数组（已按降序排列）
        sketch_sizes: 要标注的 sketch size 列表，如 [20, 50, 100, 200]
        hidden_dim: 隐藏层维度 d，用于在图上标注
        title: 图标题
        save_path: 保存路径，如果为 None 则不保存
        show: 是否显示图形
    """
    # 确保特征值非负（数值误差可能导致小的负值）
    eigenvalues = np.maximum(eigenvalues, 0)
    # 按降序排列
    eigenvalues = np.sort(eigenvalues)[::-1]

    d = len(eigenvalues)  # 特征值数量
    total_sum = np.sum(eigenvalues)

    if total_sum <= 0:
        print("Warning: Total eigenvalue sum is non-positive, skipping plot")
        return None, None

    cumsum = np.cumsum(eigenvalues)
    cumulative_ratio = cumsum / total_sum  # 累积占比，最大为1

    # 默认 sketch sizes
    if sketch_sizes is None:
        sketch_sizes = [20, 50, 100, 200, 500]

    # 过滤掉超过 d 的 sketch sizes
    sketch_sizes = [m for m in sketch_sizes if m < d]

    fig, ax = plt.subplots(figsize=(10, 6))

    # 绘制累积分布曲线
    x_axis = np.arange(1, d + 1) / d  # 横轴：归一化的索引占比
    ax.plot(x_axis, cumulative_ratio * 100, 'b-', linewidth=2, label='Cumulative Energy')

    # 标注特定 sketch size 对应的点
    colors = plt.cm.rainbow(np.linspace(0, 1, len(sketch_sizes)))

    for m, color in zip(sketch_sizes, colors):
        if m < d:
            x_pos = m / d  # 横轴位置：m 占 d 的比例
            y_pos = cumulative_ratio[m - 1] * 100  # 对应的累积占比

            # 绘制垂直虚线
            ax.axvline(x=x_pos, color=color, linestyle='--', alpha=0.5, linewidth=1)

            # 标注点
            ax.scatter([x_pos], [y_pos], color=color, s=80, zorder=5)

            # 添加文本标注
            ax.annotate(
                f'm={m}\n({x_pos:.1%} of d)\n{y_pos:.1f}% energy',
                xy=(x_pos, y_pos),
                xytext=(x_pos + 0.03, y_pos - 5),
                fontsize=9,
                color=color,
                arrowprops=dict(arrowstyle='->', color=color, alpha=0.7),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8)
            )

    # 添加 99% 和 95% 的水平参考线
    ax.axhline(y=99, color='red', linestyle=':', alpha=0.5, label='99% threshold')
    ax.axhline(y=95, color='orange', linestyle=':', alpha=0.5, label='95% threshold')

    # 设置坐标轴
    ax.set_xlabel(f'Fraction of Eigenvalues (index / d, d={d})', fontsize=12)
    ax.set_ylabel('Cumulative Energy (%)', fontsize=12)
    ax.set_title(title, fontsize=14)

    # 设置坐标范围 - 限制在100%以内
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 100.5)

    # 添加网格
    ax.grid(True, alpha=0.3)

    # 添加图例
    ax.legend(loc='lower right', fontsize=10)

    # 添加 hidden_dim 信息
    if hidden_dim is not None:
        ax.text(0.02, 0.98, f'Hidden dim: d={hidden_dim}',
                transform=ax.transAxes, fontsize=10,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, ax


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
        lambda_reg: float = 0.1,
        max_train_iter: int = -1,
        lambda_strategy: str = "linear",
        lambda_growth_rate: float = 20.0,
        hessian_decay: float = 1.0,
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

        self.lambda_reg = lambda_reg
        self.lambda_strategy = lambda_strategy
        self.lambda_growth_rate = lambda_growth_rate
        self.hessian_decay = hessian_decay
        self.total_steps = 0

        # Parse debug config
        self.debug_config = {}
        if debug_config is not None:
            try:
                self.debug_config = json.loads(debug_config)
                self.strategy.print(f"\033[91mDebug config enabled: {self.debug_config}\033[0m")
            except json.JSONDecodeError as e:
                self.strategy.print(f"\033[91mWarning: Failed to parse debug_config JSON: {e}\033[0m")

        # Track cumulative eigenvalue statistics for debug
        self.cumulative_eigenvalue_sum = None
        self.cumulative_eigenvalue_count = 0

        if max_train_iter > 0:
            self.total_T = max_train_iter
        else:
            self.total_T = len(train_dataloader) * max_epochs

        self.head_dim = None
        self.cumulative_hessian = None
        
        if loss == "sigmoid":
            self.loss_fn = PairWiseLoss()
            self.strategy.print("LogSigmoid Loss")
        else:
            self.loss_fn = LogExpLoss()
            self.strategy.print("LogExp Loss")
        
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
    
    def compute_hessian(self, params: List[nn.Parameter], loss: torch.Tensor) -> torch.Tensor:
        grads = torch.autograd.grad(loss, params, create_graph=True, retain_graph=True)
        flat_grad = torch.cat([g.reshape(-1) for g in grads if g is not None])
        
        hessian = []
        for i in range(len(flat_grad)):
            grad_i = torch.autograd.grad(flat_grad[i], params, retain_graph=True)
            hessian_row = torch.cat([g.reshape(-1) for g in grad_i if g is not None])
            hessian.append(hessian_row.detach())
        
        return torch.stack(hessian)
    
    def get_current_lambda(self) -> float:
        base_lambda = self.lambda_reg
        t = self.total_steps / self.total_T
        
        if self.lambda_strategy == "constant":
            return 1.0 if t * self.lambda_growth_rate >= 1.0 else base_lambda
        
        elif self.lambda_strategy == "linear":
            return min((1.0 - base_lambda) * t * self.lambda_growth_rate + base_lambda, 1.0)
        
        elif self.lambda_strategy == "log":
            return min(base_lambda * (1 + np.log(1 + self.lambda_growth_rate * t)), 1.0)
        
        elif self.lambda_strategy == "square":
            return min(base_lambda * (1 + (self.lambda_growth_rate * t) ** 2), 1.0)
        
        elif self.lambda_strategy == "cosine":
            return min(base_lambda * (2 - np.cos(self.lambda_growth_rate * np.pi * t)), 1.0)
        
        else:
            return base_lambda

    def newton_update(self, current_grad: torch.Tensor) -> torch.Tensor:
        current_lambda = self.get_current_lambda()
        
        if current_lambda < 1.0:
            total_hessian = current_lambda * torch.eye(self.head_dim, device=current_grad.device) + (1 - current_lambda) * self.cumulative_hessian
            
            original_dtype = current_grad.dtype
            
            current_grad = current_grad.float()
            total_hessian = total_hessian.float()
            
            try:
                update = torch.linalg.solve(total_hessian, -current_grad)
            
            except RuntimeError:
                total_hessian += 1e-4 * torch.eye(self.head_dim, device=current_grad.device)
                update = torch.linalg.solve(total_hessian, -current_grad)
            
            update = update.to(original_dtype)
        else:
            update = -current_grad
        
        return update
    
    def fit(self, args, consumed_samples=0, num_update_steps_per_epoch=None):
        if args.eval_steps == -1:
            args.eval_steps = num_update_steps_per_epoch
        if args.save_steps == -1:
            args.save_steps = float("inf")
        
        step = consumed_samples // args.train_batch_size * self.strategy.accumulated_gradient + 1
        start_epoch = consumed_samples // args.train_batch_size // num_update_steps_per_epoch
        consumed_samples = consumed_samples % (num_update_steps_per_epoch * args.train_batch_size)
        
        epoch_bar = tqdm(range(start_epoch, self.epochs), desc="Train epoch",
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
            # 存储eigenvalue历史用于绘图
            self.spectral_history = []

            for data in self.train_dataloader:
                total_iter += 1
                if self.max_train_iter > 0 and total_iter > self.max_train_iter:
                    break

                self.total_steps += 1

                # === 记录基线显存（去除model空间） ===
                mem_before_forward = torch.cuda.memory_allocated()
                time_forward_start = time.time()

                if not self.packing_samples:
                    chosen_ids, c_mask, reject_ids, r_mask, margin = data
                    chosen_ids = chosen_ids.squeeze(1).to(torch.cuda.current_device())
                    c_mask = c_mask.squeeze(1).to(torch.cuda.current_device())
                    reject_ids = reject_ids.squeeze(1).to(torch.cuda.current_device())
                    r_mask = r_mask.squeeze(1).to(torch.cuda.current_device())

                    chosen_reward, reject_reward, aux_loss = self.concatenated_forward(
                        self.model, chosen_ids, c_mask, reject_ids, r_mask
                    )
                else:
                    packed_input_ids, packed_attention_masks, packed_seq_lens, margin = data
                    packed_input_ids, packed_attention_masks = packed_input_ids.to(
                        torch.cuda.current_device()
                    ), packed_attention_masks.to(torch.cuda.current_device())

                    chosen_reward, reject_reward, aux_loss = self.packed_samples_forward(
                        self.model, packed_input_ids, packed_attention_masks, packed_seq_lens
                    )

                # === 记录forward时间和显存 ===
                time_forward_end = time.time()
                mem_after_forward = torch.cuda.memory_allocated()
                time_forward = time_forward_end - time_forward_start
                mem_forward_extra = mem_after_forward - mem_before_forward  # forward额外显存

                if self.margin_loss:
                    margin = torch.tensor(margin).to(torch.cuda.current_device())
                else:
                    margin = None

                # loss function
                if self.compute_fp32_loss:
                    chosen_reward = chosen_reward.float()
                    reject_reward = reject_reward.float()

                preference_loss = self.loss_fn(chosen_reward, reject_reward, margin)
                preference_loss_item = preference_loss.item()
                # mixtral
                if not self.aux_loss:
                    aux_loss = 0

                loss = preference_loss + aux_loss * self.args.aux_loss_coef
                del preference_loss, aux_loss

                if self.args.verbose:
                    print("1 loss", loss)

                head_params = []
                for name, param in self.model.named_parameters():
                    if param.requires_grad:
                        head_params.append(param)

                # === 记录gradient计算时间 ===
                time_grad_start = time.time()
                with torch.enable_grad():
                    grads = torch.autograd.grad(loss, head_params, create_graph=True, retain_graph=True)
                current_grad = torch.cat([g.reshape(-1) for g in grads if g is not None])
                time_grad_end = time.time()
                time_grad = time_grad_end - time_grad_start

                # === 记录Hessian计算时间和显存 ===
                time_hessian = 0.0
                mem_hessian_peak = 0
                eigenvalues_log = None
                mem_before_hessian = torch.cuda.memory_allocated()

                if self.get_current_lambda() < 1.0:
                    time_hessian_start = time.time()
                    current_hessian = self.compute_hessian(head_params, loss)
                    time_hessian_end = time.time()
                    time_hessian = time_hessian_end - time_hessian_start

                    if self.cumulative_hessian is None:
                        self.head_dim = current_hessian.shape[0]
                        self.cumulative_hessian = current_hessian.detach()
                    else:
                        self.cumulative_hessian = self.hessian_decay * self.cumulative_hessian + current_hessian.detach()

                    # === Spectral analysis of cumulative Hessian ===
                    with torch.no_grad():
                        try:
                            eigs = torch.linalg.eigvalsh(self.cumulative_hessian.float())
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
                        except RuntimeError as e:
                            self.strategy.print(f"Warning: Spectral computation failed: {e}")
                            trace_H = 0.0
                            max_eig_H = 0.0
                            min_eig_H = 0.0
                            intrinsic_dim = 0.0
                            spectral_mass = {k: 0.0 for k in [8, 16, 32, 64, 128, 256]}


                # === 记录Newton update时间 ===
                time_newton_start = time.time()
                update = self.newton_update(current_grad)
                time_newton_end = time.time()
                time_newton = time_newton_end - time_newton_start

                mem_after_hessian = torch.cuda.memory_allocated()
                mem_hessian_peak = max(0, mem_after_hessian - mem_before_hessian)
                
                # # === 计算eigenvalue（每10步计算一次以减少开销） ===
                # if self.total_steps % 10 == 1:
                #     try:
                #         def effective_rank_energy(eigvals, eps=0.05):
                #             """计算有效秩（基于能量占比）- torch版本"""
                #             eigvals = torch.clamp(eigvals, min=0)  # 确保非负
                #             eigvals, _ = torch.sort(eigvals, descending=True)
                #             total = eigvals.sum()
                #             csum = torch.cumsum(eigvals, dim=0)
                #             # 找到累积和超过 (1-eps)*total 的索引
                #             k = torch.searchsorted(csum, (1 - eps) * total) + 1
                #             return k.item()

                #         eigenvalues = torch.linalg.eigvalsh(self.cumulative_hessian.float())
                #         eigenvalues = torch.sort(eigenvalues, descending=True).values
                #         # plot_eigenvalue_cumulative_distribution(
                #         #     eigenvalues.cpu().numpy(),
                #         #     sketch_sizes=[5,10,50],
                #         #     hidden_dim=self.cumulative_hessian.shape[0],
                #         #     title="Eigenvalues of Cumulative Hessian",
                #         #     save_path="figures/eigenvalue_cumulative_distribution.png",
                #         # )
                #         eigenvalues_log = {
                #             "step": self.total_steps,
                #             "eigenvalues": eigenvalues.cpu().numpy(),
                #             "top1": eigenvalues[0].item(),
                #             "top5_sum": eigenvalues[:5].sum().item(),
                #             "top10_sum": eigenvalues[:10].sum().item(),
                #             "total_sum": eigenvalues.sum().item(),
                #             "rank_approx_eps0.05": effective_rank_energy(eigenvalues, eps=0.05),
                #         }
                #         self.eigenvalue_history.append(eigenvalues_log)
                #     except RuntimeError as e:
                #         self.strategy.print(f"Warning: Eigenvalue computation failed: {e}")

                if self.args.verbose:
                    print('4.5 current_grad norm', torch.norm(current_grad, p=1))
                    print('4.5 update norm', torch.norm(update, p=1))
                
                # # dynamic scaling:
                # scale_factor = torch.norm(current_grad, p=1) / (torch.norm(update, p=1) + 1e-5)
                
                with torch.no_grad():
                    offset = 0
                    for param in head_params:
                        param_size = param.numel()
                        param_update = update[offset:offset + param_size].reshape(param.shape)
                        param.add_(param_update, alpha=args.learning_rate)
                        offset += param_size
                
                if self.args.verbose:
                    print("5 update")
                acc = (chosen_reward > reject_reward).float().mean().item()
                acc_mean = acc_mean * 0.9 + 0.1 * acc
                loss_mean = loss_mean * 0.9 + 0.1 * preference_loss_item
                if self.args.verbose:
                    print("6 acc", acc)
                # self.scheduler.step()
                
                logs_dict = {
                    "loss"         : preference_loss_item,
                    "acc"          : acc,
                    "chosen_reward": chosen_reward.mean().item(),
                    "reject_reward": reject_reward.mean().item(),
                    "loss_mean"    : loss_mean,
                    "acc_mean"     : acc_mean,
                    "lr"           : self.scheduler.get_last_lr()[0],
                    "current_lambda": self.get_current_lambda(),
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
                    # === 时间指标（去除model infer时间） ===
                    "time_grad"    : time_grad,
                    "time_hessian" : time_hessian,
                    "time_newton"  : time_newton,
                    "time_algo_total": time_grad + time_hessian + time_newton,  # 算法总时间
                    # === 显存指标（去除model空间） ===
                    "mem_forward_extra": mem_forward_extra,  # forward额外显存
                    "mem_hessian_peak": mem_hessian_peak,    # hessian计算峰值显存
                }

                # # Add eigenvalue debug logs if available
                # if eigenvalues_log is not None:
                #     logs_dict["eigenvalue_top1"] = eigenvalues_log["top1"]
                #     logs_dict["eigenvalue_top5_sum"] = eigenvalues_log["top5_sum"]
                #     logs_dict["eigenvalue_top10_sum"] = eigenvalues_log["top10_sum"]
                #     logs_dict["eigenvalue_total_sum"] = eigenvalues_log["total_sum"]
                #     logs_dict["eigenvalue_rank_approx_eps0.05"] = eigenvalues_log["rank_approx_eps0.05"]
                # if self.aux_loss:
                #     logs_dict["aux_loss"] = aux_loss.item()
                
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
            spectral_save_path = os.path.join(self.args.save_path, "spectral_metrics.json")
            os.makedirs(self.args.save_path, exist_ok=True)
            with open(spectral_save_path, "w") as f:
                json.dump({
                    "method": "newton",
                    "lambda_reg": self.lambda_reg,
                    "head_dim": self.head_dim,
                    "total_steps": len(self.spectral_history),
                    "history": self.spectral_history,
                }, f, indent=2)
            self.strategy.print(f"\033[92mSaved spectral metrics to {spectral_save_path}\033[0m")

        if self._wandb is not None and self.strategy.is_rank_0():
            self._wandb.finish()
        if self._tensorboard is not None and self.strategy.is_rank_0():
            self._tensorboard.close()
    
    # logs/checkpoints/evaluate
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
            # do eval when len(dataloader) > 0, avoid zero division in eval.
            if len(self.eval_dataloader) > 0:
                self.evaluate(self.eval_dataloader, global_step)
        # save ckpt
        # TODO: save best model on dev, use loss/perplexity on whole dev dataset as metric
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
                "eval_loss"  : loss_mean,
                "acc_mean"   : acc_mean,
                "reward_mean": reward_mean.item(),
                "reward_std" : reward_std.item(),
            }
            logs = self.strategy.all_reduce(bar_dict)
            step_bar.set_postfix(logs)
            
            histgram = torch.histogram(rewards.cpu(), bins=10, range=(-10, 10), density=True) * 2
            self.strategy.print("histgram")
            self.strategy.print(histgram)
            
            if self.strategy.is_rank_0():
                if self._wandb is not None:
                    logs = {"eval/%s" % k: v for k, v in {**logs, "global_step": steps}.items()}
                    self._wandb.log(logs)
                elif self._tensorboard is not None:
                    for k, v in logs.items():
                        self._tensorboard.add_scalar(f"eval/{k}", v, steps)
        self.model.train()  # reset model state
    
    def concatenated_forward(self, model, chosen_ids, c_mask, reject_ids, r_mask):
        """Run the given model on the given batch of inputs, concatenating the chosen and rejected inputs together.

        We do this to avoid doing two forward passes, because it's faster for FSDP.
        """
        input_ids, att_masks = self.concatenated_inputs(chosen_ids, c_mask, reject_ids, r_mask)
        all_values, output = model(input_ids, attention_mask=att_masks, return_output=True)
        chosen_rewards = all_values[: chosen_ids.shape[0]]
        rejected_rewards = all_values[chosen_ids.shape[0]:]
        aux_loss = output.aux_loss if "aux_loss" in output else []
        return chosen_rewards, rejected_rewards, aux_loss
    
    def concatenated_inputs(self, chosen_ids, c_mask, reject_ids, r_mask):
        """Concatenate the chosen and rejected inputs into a single tensor.

        Args:
            batch: A batch of data. Must contain the keys 'chosen_input_ids' and 'rejected_input_ids', which are tensors of shape (batch_size, sequence_length).

        Returns:
            A dictionary containing the concatenated inputs under the key 'concatenated_input_ids'.
        """
        
        def pad_to_length(tensor, length, pad_value, dim=-1):
            if tensor.size(dim) >= length:
                return tensor
            else:
                pad_size = list(tensor.shape)
                pad_size[dim] = length - tensor.size(dim)
                # left pad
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
