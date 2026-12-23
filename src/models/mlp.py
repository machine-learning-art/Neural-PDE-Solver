"""Multi-Layer Perceptron (MLP) architecture for PINNs."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class Sine(nn.Module):
    """Sine activation function with optional frequency scaling (SIREN).

    Applies f(x) = sin(omega * x).

    Parameters
    ----------
    omega : float, default=1.0
        Frequency multiplier applied before the sine function.
    """

    def __init__(self, omega: float = 1.0) -> None:
        super().__init__()
        self.omega = float(omega)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply sine activation to input tensor."""
        if self.omega == 1.0:
            return torch.sin(x)
        return torch.sin(self.omega * x)

    def extra_repr(self) -> str:
        return f"omega={self.omega}"


class MLP(nn.Module):
    """Multi-Layer Perceptron for Physics-Informed Neural Networks.

    Supports smooth activations ('tanh', 'gelu', 'sin') suitable for
    second-order PDE residuals. ReLU is prohibited due to having zero
    second-order derivative.

    Parameters
    ----------
    in_dim : int
        Dimensionality of input features (e.g. 2 for (x, y) or 3 for (x, y, t)).
    out_dim : int
        Dimensionality of output targets (e.g. 3 for (u, v, p)).
    hidden_dim : int, default=256
        Number of hidden units in each intermediate layer.
    n_layers : int, default=6
        Number of hidden layers.
    activation : str, default='tanh'
        Activation function. Options: 'tanh', 'gelu', 'sin'.
    omega : float, default=30.0
        SIREN frequency scaling factor used for initialization when activation='sin'.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 256,
        n_layers: int = 6,
        activation: str = "tanh",
        omega: float = 30.0,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.omega = float(omega)
        self.activation_name = activation.lower()

        # Build activation module
        if self.activation_name == "tanh":
            self.activation_fn: nn.Module = nn.Tanh()
        elif self.activation_name == "gelu":
            self.activation_fn = nn.GELU()
        elif self.activation_name == "sin":
            self.activation_fn = Sine(omega=1.0)
        else:
            raise ValueError(
                f"Unsupported activation '{activation}'. Must be one of 'tanh', 'gelu', 'sin'. "
                f"Note: ReLU is prohibited in PINNs because its second derivative is zero."
            )

        # Build layers: n_layers hidden layers followed by linear output
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(in_dim, hidden_dim))
        for _ in range(1, n_layers):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        self.output_layer = nn.Linear(hidden_dim, out_dim)

        # Input normalization buffers
        self.register_buffer("x_mean", None)
        self.register_buffer("x_std", None)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights with Xavier normal or SIREN uniform scheme."""
        if self.activation_name == "sin":
            # SIREN initialization (Sitzmann et al., 2020)
            # First layer: scaled by sqrt(6 / in_features)
            bound_first = math.sqrt(6.0 / self.in_dim)
            nn.init.uniform_(self.layers[0].weight, -bound_first, bound_first)
            if self.layers[0].bias is not None:
                nn.init.zeros_(self.layers[0].bias)

            # Subsequent hidden layers: scaled by sqrt(6 / in_features) / omega
            bound_subsequent = math.sqrt(6.0 / self.hidden_dim) / self.omega
            for i in range(1, self.n_layers):
                nn.init.uniform_(self.layers[i].weight, -bound_subsequent, bound_subsequent)
                if self.layers[i].bias is not None:
                    nn.init.zeros_(self.layers[i].bias)

            # Output layer
            bound_out = math.sqrt(6.0 / self.hidden_dim) / self.omega
            nn.init.uniform_(self.output_layer.weight, -bound_out, bound_out)
            if self.output_layer.bias is not None:
                nn.init.zeros_(self.output_layer.bias)
        else:
            # Xavier normal initialization for non-SIREN activations
            for layer in self.layers:
                nn.init.xavier_normal_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            nn.init.xavier_normal_(self.output_layer.weight)
            if self.output_layer.bias is not None:
                nn.init.zeros_(self.output_layer.bias)

    def set_normalization(
        self,
        x_mean: Union[torch.Tensor, Sequence[float]],
        x_std: Union[torch.Tensor, Sequence[float]],
    ) -> None:
        """Set input normalization mean and standard deviation buffers.

        Parameters
        ----------
        x_mean : torch.Tensor or Sequence[float]
            Mean vector of length in_dim.
        x_std : torch.Tensor or Sequence[float]
            Standard deviation vector of length in_dim.
        """
        if not isinstance(x_mean, torch.Tensor):
            x_mean_t = torch.tensor(x_mean, dtype=torch.float32)
        else:
            x_mean_t = x_mean.detach().clone().float()

        if not isinstance(x_std, torch.Tensor):
            x_std_t = torch.tensor(x_std, dtype=torch.float32)
        else:
            x_std_t = x_std.detach().clone().float()

        x_mean_t = x_mean_t.view(-1)
        x_std_t = x_std_t.view(-1)

        if x_mean_t.numel() != self.in_dim:
            raise ValueError(
                f"x_mean length ({x_mean_t.numel()}) does not match in_dim ({self.in_dim})"
            )
        if x_std_t.numel() != self.in_dim:
            raise ValueError(
                f"x_std length ({x_std_t.numel()}) does not match in_dim ({self.in_dim})"
            )

        eps = 1e-8
        x_std_t = torch.where(x_std_t.abs() < eps, torch.full_like(x_std_t, eps), x_std_t)

        self.register_buffer("x_mean", x_mean_t)
        self.register_buffer("x_std", x_std_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input coordinates tensor of shape (..., in_dim).

        Returns
        -------
        torch.Tensor
            Output predictions tensor of shape (..., out_dim).
        """
        if self.x_mean is not None and self.x_std is not None:
            mean = self.x_mean.to(device=x.device, dtype=x.dtype)
            std = self.x_std.to(device=x.device, dtype=x.dtype)
            x = (x - mean) / std

        for layer in self.layers:
            x = self.activation_fn(layer(x))

        return self.output_layer(x)

    def get_num_params(self, trainable_only: bool = True) -> int:
        """Return total parameter count.

        Parameters
        ----------
        trainable_only : bool, default=True
            If True, only count parameters with requires_grad=True.

        Returns
        -------
        int
            Total parameter count.
        """
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
