"""Utility functions, error metrics, visualization, and domain definitions."""

try:
    from .geometry import RectangularDomain, load_config
    from .metrics import relative_l2_error, pde_residual_norm, print_metrics_table
    from .viz import Visualizer
    __all__ = [
        "RectangularDomain",
        "load_config",
        "print_metrics_table",
        "relative_l2_error",
        "pde_residual_norm"
    ]
except ImportError:
    # Modules will be populated in subsequent phases
    __all__ = [
        "RectangularDomain",
        "load_config",
        "print_metrics_table",
        "relative_l2_error",
        "pde_residual_norm"
    ]
