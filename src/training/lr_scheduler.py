"""
Custom learning rate schedulers for PINN training.

Pure PyTorch and standard library implementation without external dependencies.
"""

import math
from typing import List
import torch.optim as optim


class WarmupCosineScheduler:
    """
    Linear warmup followed by cosine annealing learning rate scheduler.

    Operates directly on standard PyTorch optimizers without requiring
    external libraries or PyTorch lr_scheduler wrappers.
    """

    def __init__(
        self,
        optimizer: optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 1e-6,
        base_lr: float = 1e-3,
    ) -> None:
        """
        Initialize WarmupCosineScheduler.

        Args:
            optimizer: PyTorch optimizer whose parameter groups will be updated.
            warmup_steps: Number of initial linear warmup steps.
            total_steps: Total number of training steps for the cosine schedule.
            min_lr: Minimum learning rate floor after cosine decay.
            base_lr: Peak learning rate reached at the end of warmup.
        """
        self.optimizer = optimizer
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.min_lr = float(min_lr)
        self.base_lr = float(base_lr)
        self.current_step = 0

    def step(self, current_step: int) -> float:
        """
        Update learning rate for all parameter groups in the optimizer.

        Args:
            current_step: Current training step (0-indexed or 1-indexed).

        Returns:
            Current learning rate float value.
        """
        self.current_step = current_step
        if current_step < self.warmup_steps:
            # Linear warmup from min_lr or 0 towards base_lr
            lr = self.base_lr * max(1, current_step) / max(1, self.warmup_steps)
            lr = max(self.min_lr, lr)
        else:
            steps_after_warmup = max(1, self.total_steps - self.warmup_steps)
            progress = (current_step - self.warmup_steps) / steps_after_warmup
            progress = min(max(progress, 0.0), 1.0)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        return lr

    def get_lr(self) -> float:
        """
        Retrieve the current learning rate of the first parameter group.

        Returns:
            Current learning rate.
        """
        return float(self.optimizer.param_groups[0]["lr"])
