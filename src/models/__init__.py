"""Neural network models for Physics-Informed Neural Networks."""

from typing import Any, Dict

import torch.nn as nn

from .fourier_net import FourierFeatureNet
from .mlp import MLP
from .modified_mlp import ModifiedMLP

__all__ = ["MLP", "FourierFeatureNet", "ModifiedMLP", "build_model"]


def build_model(config: Dict[str, Any], in_dim: int, out_dim: int) -> nn.Module:
    """Factory function: builds model from config dict.

    Parameters
    ----------
    config : dict
        Model configuration dictionary with options:
        - 'type': 'mlp', 'fourier', or 'modified' (default: 'fourier')
        - 'hidden_dim': int (default: 256)
        - 'n_layers': int (default: 6)
        - 'activation': str (default: 'tanh')
        - 'fourier_features': int (default: 128)
        - 'fourier_sigma': float (default: 5.0)
    in_dim : int
        Dimensionality of input features.
    out_dim : int
        Dimensionality of output targets.

    Returns
    -------
    nn.Module
        Instantiated neural network model.
    """
    model_type = config.get("type", "fourier")
    hidden_dim = config.get("hidden_dim", 256)
    n_layers = config.get("n_layers", 6)
    activation = config.get("activation", "tanh")

    if model_type == "mlp":
        return MLP(in_dim, out_dim, hidden_dim, n_layers, activation)
    elif model_type == "fourier":
        return FourierFeatureNet(
            in_dim,
            out_dim,
            n_fourier=config.get("fourier_features", 128),
            sigma=config.get("fourier_sigma", 5.0),
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            activation=activation,
        )
    elif model_type == "modified":
        return ModifiedMLP(in_dim, out_dim, hidden_dim, n_layers, activation)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
