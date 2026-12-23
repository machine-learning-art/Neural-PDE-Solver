"""Fourier Feature Network for Physics-Informed Neural Networks."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from .mlp import MLP


class FourierFeatureNet(nn.Module):
    """Fourier Feature Network with random Gaussian embeddings (Tancik et al., 2020).

    Maps low-dimensional input coordinates into high-dimensional sinusoidal features:
        gamma(x) = [sin(2 * pi * x @ B), cos(2 * pi * x @ B)]
    where B is randomly drawn from N(0, sigma^2) and frozen.
    The embedded representations are processed by an MLP backbone.

    Parameters
    ----------
    in_dim : int
        Dimensionality of input coordinates.
    out_dim : int
        Dimensionality of output targets.
    n_fourier : int, default=128
        Number of random Fourier projection frequencies (embedding dimension is 2 * n_fourier).
    sigma : float, default=5.0
        Standard deviation of Gaussian distribution used to sample matrix B.
    hidden_dim : int, default=256
        Number of units in each hidden layer of the MLP backbone.
    n_layers : int, default=6
        Number of hidden layers in the MLP backbone.
    activation : str, default='tanh'
        Activation function for the MLP backbone ('tanh', 'gelu', 'sin').
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_fourier: int = 128,
        sigma: float = 5.0,
        hidden_dim: int = 256,
        n_layers: int = 6,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_fourier = n_fourier
        self.sigma = float(sigma)
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.activation_name = activation

        # Sample projection matrix B ~ N(0, sigma^2) with shape (in_dim, n_fourier)
        # Registered as non-trainable buffer
        B = torch.randn(in_dim, n_fourier) * self.sigma
        self.register_buffer("B", B, persistent=True)

        # Normalization buffers for input coordinates before embedding
        self.register_buffer("x_mean", None)
        self.register_buffer("x_std", None)

        # MLP backbone processing 2 * n_fourier dimensional embedding
        self.mlp = MLP(
            in_dim=2 * n_fourier,
            out_dim=out_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            activation=activation,
        )

    def set_normalization(
        self,
        x_mean: Union[torch.Tensor, Sequence[float]],
        x_std: Union[torch.Tensor, Sequence[float]],
    ) -> None:
        """Set input normalization mean and standard deviation buffers.

        Normalization is applied to input coordinates before Fourier feature embedding.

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
        """Forward pass: normalize -> Fourier embed -> MLP layers.

        Parameters
        ----------
        x : torch.Tensor
            Input coordinates tensor of shape (..., in_dim).

        Returns
        -------
        torch.Tensor
            Output predictions tensor of shape (..., out_dim).
        """
        # 1. Normalize
        if self.x_mean is not None and self.x_std is not None:
            mean = self.x_mean.to(device=x.device, dtype=x.dtype)
            std = self.x_std.to(device=x.device, dtype=x.dtype)
            x = (x - mean) / std

        # 2. Fourier embed: [sin(2 * pi * x @ B), cos(2 * pi * x @ B)]
        b_matrix = self.B.to(device=x.device, dtype=x.dtype)
        proj = 2.0 * math.pi * torch.matmul(x, b_matrix)
        fourier_features = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

        # 3. MLP layers
        return self.mlp(fourier_features)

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
        return self.mlp.get_num_params(trainable_only=trainable_only)
