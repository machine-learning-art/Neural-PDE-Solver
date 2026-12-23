"""Training loop, loss formulations, and learning rate schedules."""

try:
    from .trainer import PINNTrainer, get_device, train_distributed
    from .losses import CompositeLoss
    from .lr_scheduler import WarmupCosineScheduler
    __all__ = ["PINNTrainer", "CompositeLoss", "WarmupCosineScheduler", "get_device", "train_distributed"]
except ImportError:
    # Modules will be populated in subsequent phases
    __all__ = ["PINNTrainer", "CompositeLoss", "WarmupCosineScheduler", "get_device", "train_distributed"]
