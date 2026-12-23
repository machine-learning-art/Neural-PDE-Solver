"""
Training engine for Physics-Informed Neural Networks (PINNs).

Supports:
- Device-agnostic execution: CUDA, Apple Silicon MPS (with CPU autograd fallback), and CPU.
- Multi-GPU training via PyTorch DistributedDataParallel (DDP).
- Two-phase optimization: Adam (exploration) followed by L-BFGS (fine-tuning).
- Adaptive collocation point resampling (RAR/RAD).
- Checkpointing, learning rate scheduling, and comprehensive logging.
"""

from typing import Any, Dict, List, Optional, Tuple
import os
import time
import logging
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .losses import CompositeLoss
from .lr_scheduler import WarmupCosineScheduler

logger = logging.getLogger(__name__)


def get_device(device_str: str = "auto") -> torch.device:
    """
    Resolve device string to torch.device.

    Args:
        device_str: 'auto', 'cuda', 'cuda:0', 'mps', or 'cpu'.

    Returns:
        torch.device instance.
    """
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        # MPS: Use CPU for auto to avoid 2nd order autograd limitations on Mac
        return torch.device("cpu")
    if device_str == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        logger.warning("MPS requested but not available. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_str)


def setup_ddp(rank: int, world_size: int) -> None:
    """
    Initialize PyTorch DistributedDataParallel process group.

    Args:
        rank: Local process rank.
        world_size: Total number of distributed processes.
    """
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "12355")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_ddp() -> None:
    """Destroy DDP process group."""
    if dist.is_initialized():
        dist.destroy_process_group()


def train_distributed(
    rank: int,
    world_size: int,
    model: nn.Module,
    physics: Any,
    sampler: Any,
    config: dict,
    bc_data: Optional[dict] = None,
    ic_data: Optional[dict] = None,
    data_data: Optional[dict] = None,
) -> None:
    """
    Entry point for torch.multiprocessing.spawn for DDP multi-GPU training.

    Args:
        rank: GPU rank.
        world_size: Total GPU count.
        model: Base neural network model.
        physics: PDE physics instance.
        sampler: Collocation sampler.
        config: Training configuration dictionary.
        bc_data: Optional boundary condition data.
        ic_data: Optional initial condition data.
        data_data: Optional empirical data points.
    """
    setup_ddp(rank, world_size)
    device = torch.device(f"cuda:{rank}")
    model = model.to(device)
    ddp_model = DDP(model, device_ids=[rank], bucket_cap_mb=25)
    trainer = PINNTrainer(
        model=ddp_model,
        physics=physics,
        sampler=sampler,
        config=config,
        device=device,
        rank=rank,
        world_size=world_size,
        bc_data=bc_data,
        ic_data=ic_data,
        data_data=data_data,
    )
    trainer.train()
    cleanup_ddp()


class PINNTrainer:
    """
    PINN training orchestrator supporting single-GPU, multi-GPU DDP, and CPU.
    """

    def __init__(
        self,
        model: nn.Module,
        physics: Any,
        sampler: Any,
        config: dict,
        device: Optional[torch.device] = None,
        rank: int = 0,
        world_size: int = 1,
        bc_data: Optional[dict] = None,
        ic_data: Optional[dict] = None,
        data_data: Optional[dict] = None,
    ) -> None:
        """
        Initialize PINNTrainer.

        Args:
            model: PyTorch model or DDP wrapped model.
            physics: PDE physics instance with residual and loss methods.
            sampler: Collocation point sampler.
            config: Full configuration dictionary.
            device: Target torch.device.
            rank: Process rank for distributed training (0 for master).
            world_size: Total distributed processes.
            bc_data: Optional boundary data {'points': Tensor, 'values': Tensor}.
            ic_data: Optional initial condition data {'points': Tensor, 'values': Tensor}.
            data_data: Optional data points {'points': Tensor, 'values': Tensor}.
        """
        self.config = config
        self.rank = rank
        self.world_size = world_size

        if device is None:
            dev_str = config.get("training", {}).get("device", "auto")
            self.device = get_device(dev_str)
        else:
            self.device = device

        self.model = model.to(self.device)
        self.physics = physics
        self.sampler = sampler

        self.bc_data = bc_data
        self.ic_data = ic_data
        self.data_data = data_data

        # Configure loss weights
        train_cfg = self.config.get("training", {})
        loss_weights = train_cfg.get("weights", {"pde": 1.0, "bc": 100.0, "ic": 100.0, "data": 1.0})
        adaptive_loss = train_cfg.get("adaptive_loss", False)
        gradnorm_alpha = train_cfg.get("gradnorm_alpha", 0.16)
        self.loss_fn = CompositeLoss(weights=loss_weights, adaptive=adaptive_loss, alpha=gradnorm_alpha)

        self.history: List[Dict[str, Any]] = []
        self.current_step = 0
        self.checkpoint_dir = train_cfg.get("checkpoint_dir", "outputs/checkpoints")
        if self.rank == 0:
            os.makedirs(self.checkpoint_dir, exist_ok=True)

    def _unwrap_model(self) -> nn.Module:
        """Return base model if wrapped with DDP."""
        return self.model.module if hasattr(self.model, "module") else self.model

    def _get_collocation_points(self) -> torch.Tensor:
        """
        Fetch collocation points from sampler, initialized and moved to device.
        Shards points across ranks when running DDP.
        """
        pts = None
        if hasattr(self.sampler, "get_points"):
            pts = self.sampler.get_points()
            if pts is None or pts.numel() == 0:
                if hasattr(self.sampler, "initialize"):
                    self.sampler.initialize(self.device)
                pts = self.sampler.get_points()
        elif hasattr(self.sampler, "sample"):
            n_coll = self.config.get("training", {}).get("n_collocation", 10000)
            pts = self.sampler.sample(n_coll, device=self.device)

        if pts is None:
            raise RuntimeError("Collocation sampler failed to generate points.")

        pts = pts.to(self.device)
        if self.world_size > 1:
            # Collocation point sharding for DDP
            pts = pts[self.rank :: self.world_size]

        return pts

    def _compute_losses(
        self,
        collocation_pts: torch.Tensor,
        bc_data: Optional[dict] = None,
        ic_data: Optional[dict] = None,
        data_data: Optional[dict] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all loss components on the appropriate device.

        Handles Apple Silicon MPS fallback for second-order autograd safety.
        """
        losses: Dict[str, torch.Tensor] = {}

        # 1. PDE residual loss
        if self.device.type == "mps":
            # Second-order autograd CPU fallback for MPS compatibility
            cpu_model = self._unwrap_model().cpu()
            cpu_pts = collocation_pts.detach().cpu()
            cpu_loss = self.physics.residual(cpu_model, cpu_pts)
            losses["pde"] = cpu_loss.to(self.device)
            self.model.to(self.device)
        else:
            losses["pde"] = self.physics.residual(self.model, collocation_pts)

        # 2. Boundary loss
        if bc_data is not None and "points" in bc_data and "values" in bc_data:
            b_pts = bc_data["points"].to(self.device)
            b_vals = bc_data["values"].to(self.device)
            losses["bc"] = self.physics.boundary_loss(self.model, b_pts, b_vals)

        # 3. Initial condition loss
        if ic_data is not None and "points" in ic_data and "values" in ic_data:
            i_pts = ic_data["points"].to(self.device)
            i_vals = ic_data["values"].to(self.device)
            losses["ic"] = self.physics.initial_loss(self.model, i_pts, i_vals)

        # 4. Data loss
        if data_data is not None and "points" in data_data and "values" in data_data:
            d_pts = data_data["points"].to(self.device)
            d_vals = data_data["values"].to(self.device)
            losses["data"] = self.physics.data_loss(self.model, d_pts, d_vals)

        return losses

    def _log_step(self, step: int, losses: Dict[str, torch.Tensor], lr: float, elapsed_step_time: float) -> None:
        """Format and log training progress."""
        loss_dict: Dict[str, float] = {
            k: float(v.item()) if torch.is_tensor(v) else float(v) for k, v in losses.items()
        }
        total_loss = sum(self.loss_fn.weights.get(k, 1.0).item() * val for k, val in loss_dict.items())

        record = {
            "step": step,
            "loss": total_loss,
            "lr": lr,
            "time_per_step": elapsed_step_time,
            **loss_dict,
        }
        self.history.append(record)

        if self.rank == 0:
            total_steps = self.config.get("training", {}).get("adam_steps", 10000)
            pde_val = loss_dict.get("pde", 0.0)
            bc_val = loss_dict.get("bc", 0.0)
            logger.info(
                f"Step {step}/{total_steps} | Loss: {total_loss:.3e} | "
                f"PDE: {pde_val:.3e} | BC: {bc_val:.3e} | LR: {lr:.2e} | Time: {elapsed_step_time:.4f}s/step"
            )

    def _train_adam(self, n_steps: int, lr: float) -> List[dict]:
        """
        Phase 1: Adam optimization with cosine warmup and adaptive resampling.
        """
        train_cfg = self.config.get("training", {})
        log_every = train_cfg.get("log_every", 100)
        checkpoint_every = train_cfg.get("checkpoint_every", 5000)
        batch_size = train_cfg.get("batch_size", 0)
        warmup_steps = train_cfg.get("warmup_steps", min(1000, n_steps // 10))
        min_lr = train_cfg.get("min_lr", lr * 0.01)

        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = WarmupCosineScheduler(
            optimizer, warmup_steps=warmup_steps, total_steps=n_steps, min_lr=min_lr, base_lr=lr
        )

        collocation_pts = self._get_collocation_points()
        start_time = time.time()

        for step in range(1, n_steps + 1):
            self.current_step = step
            step_start = time.time()
            current_lr = scheduler.step(step)

            # Adaptive sampling check (RAR / RAD)
            if hasattr(self.sampler, "should_update") and self.sampler.should_update(step):
                if self.rank == 0:
                    self.sampler.update(self._unwrap_model(), self.physics, device=self.device)
                if self.world_size > 1:
                    pts_list = [self.sampler.get_points() if self.rank == 0 else None]
                    dist.broadcast_object_list(pts_list, src=0)
                    if self.rank != 0:
                        if hasattr(self.sampler, "set_points"):
                            self.sampler.set_points(pts_list[0])
                        elif hasattr(self.sampler, "points"):
                            self.sampler.points = pts_list[0]
                collocation_pts = self._get_collocation_points()

            optimizer.zero_grad()

            total_pts = collocation_pts.shape[0]
            if batch_size > 0 and batch_size < total_pts:
                # Micro-batching gradient accumulation
                n_micro = (total_pts + batch_size - 1) // batch_size
                step_losses: Dict[str, torch.Tensor] = {}
                for b_idx in range(n_micro):
                    sub_pts = collocation_pts[b_idx * batch_size : (b_idx + 1) * batch_size]
                    micro_losses = self._compute_losses(sub_pts, self.bc_data, self.ic_data, self.data_data)
                    total_loss, _ = self.loss_fn.compute(micro_losses)
                    scaled_loss = total_loss / n_micro
                    scaled_loss.backward()
                    for k, v in micro_losses.items():
                        step_losses[k] = step_losses.get(k, 0.0) + v.detach() / n_micro
            else:
                step_losses = self._compute_losses(collocation_pts, self.bc_data, self.ic_data, self.data_data)
                total_loss, _ = self.loss_fn.compute(step_losses)
                total_loss.backward()

            # GradNorm adaptive weight update if enabled
            if self.loss_fn.adaptive and step % 10 == 0:
                self.loss_fn.update_weights_gradnorm(step_losses, self._unwrap_model())

            optimizer.step()
            step_duration = time.time() - step_start

            if step % log_every == 0 or step == n_steps:
                self._log_step(step, step_losses, current_lr, step_duration)

            if step % checkpoint_every == 0 and self.rank == 0:
                ckpt_path = os.path.join(self.checkpoint_dir, f"checkpoint_step_{step}.pt")
                self.save_checkpoint(ckpt_path, optimizer=optimizer)

        return self.history

    def _train_lbfgs(self, n_steps: int) -> List[dict]:
        """
        Phase 2: L-BFGS quasi-Newton fine-tuning (single GPU or CPU only).
        """
        if self.world_size > 1:
            if self.rank == 0:
                logger.warning("L-BFGS optimization is skipped in multi-GPU DDP mode.")
            return self.history

        train_cfg = self.config.get("training", {})
        lbfgs_lr = train_cfg.get("lbfgs_lr", 1.0)
        lbfgs_max_iter = train_cfg.get("lbfgs_max_iter", 20)
        collocation_pts = self._get_collocation_points()

        optimizer_lbfgs = optim.LBFGS(
            self.model.parameters(),
            lr=lbfgs_lr,
            max_iter=lbfgs_max_iter,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        log_every = train_cfg.get("log_every", 10)
        logger.info(f"Starting L-BFGS fine-tuning phase for {n_steps} steps...")

        for step in range(1, n_steps + 1):
            step_start = time.time()
            recorded_losses: Dict[str, torch.Tensor] = {}

            def closure():
                optimizer_lbfgs.zero_grad()
                losses = self._compute_losses(collocation_pts, self.bc_data, self.ic_data, self.data_data)
                total_loss, _ = self.loss_fn.compute(losses)
                total_loss.backward()
                for k, v in losses.items():
                    recorded_losses[k] = v.detach()
                return total_loss

            optimizer_lbfgs.step(closure)
            step_duration = time.time() - step_start

            if step % log_every == 0 or step == n_steps:
                total_step_idx = self.current_step + step
                self._log_step(total_step_idx, recorded_losses, lbfgs_lr, step_duration)

        return self.history

    def train(
        self,
        bc_data: Optional[dict] = None,
        ic_data: Optional[dict] = None,
        data_data: Optional[dict] = None,
    ) -> List[dict]:
        """
        Run full training workflow: Adam exploration phase + optional L-BFGS phase.
        """
        if bc_data is not None:
            self.bc_data = bc_data
        if ic_data is not None:
            self.ic_data = ic_data
        if data_data is not None:
            self.data_data = data_data

        train_cfg = self.config.get("training", {})
        adam_steps = train_cfg.get("adam_steps", 10000)
        lr = train_cfg.get("learning_rate", 1e-3)
        lbfgs_steps = train_cfg.get("lbfgs_steps", 0)

        # Phase 1: Adam
        if adam_steps > 0:
            if self.rank == 0:
                logger.info(f"Starting Adam optimization: {adam_steps} steps, base lr={lr}")
            self._train_adam(adam_steps, lr)

        # Phase 2: L-BFGS
        if lbfgs_steps > 0:
            self._train_lbfgs(lbfgs_steps)

        # Save final checkpoint
        if self.rank == 0:
            final_path = os.path.join(self.checkpoint_dir, "model_final.pt")
            self.save_checkpoint(final_path)

        return self.history

    def save_checkpoint(self, path: str, optimizer: Optional[optim.Optimizer] = None) -> None:
        """
        Save model weights, optimizer state, and training configuration.
        """
        state = {
            "model_state_dict": self._unwrap_model().state_dict(),
            "config": self.config,
            "step": self.current_step,
            "history": self.history,
            "loss_weights": self.loss_fn.get_weights(),
        }
        if optimizer is not None:
            state["optimizer_state_dict"] = optimizer.state_dict()

        torch.save(state, path)
        logger.info(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str, optimizer: Optional[optim.Optimizer] = None) -> None:
        """
        Load checkpoint from file.
        """
        ckpt = torch.load(path, map_location=self.device)
        self._unwrap_model().load_state_dict(ckpt["model_state_dict"])
        if optimizer is not None and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "step" in ckpt:
            self.current_step = ckpt["step"]
        if "history" in ckpt:
            self.history = ckpt["history"]
        if "loss_weights" in ckpt:
            for k, v in ckpt["loss_weights"].items():
                self.loss_fn.weights[k] = torch.tensor(float(v), dtype=torch.float32)
        logger.info(f"Checkpoint loaded successfully from {path}")
