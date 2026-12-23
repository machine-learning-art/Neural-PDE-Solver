"""Modified MLP architecture with gating mechanism (Wang et al., 2021/2022)."""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from .mlp import Sine


class ModifiedMLP(nn.Module):
    """Modified Multi-Layer Perceptron architecture (Wang et al., 2021/2022).

    This architecture introduces two encoder branches U and V that project the input
    features into hidden space. Each hidden layer updates the state via a gating
    mechanism:
        x = H * U + (1 - H) * V
    where H = activation(W * x + b).
    This design mitigates gradient pathologies and improves trainability across
    stiff PDE regimes.

    Parameters
    ----------
    in_dim : int
        Dimensionality of input features.
    out_dim : int
        Dimensionality of output targets.
    hidden_dim : int, default=256
        Number of hidden units in each layer.
    n_layers : int, default=6
        Number of hidden layers.
    activation : str, default='tanh'
        Activation function ('tanh', 'gelu', 'sin').
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 256,
        n_layers: int = 6,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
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

        # Two encoder branches mapping in_dim -> hidden_dim
        self.encoder_u = nn.Linear(in_dim, hidden_dim)
        self.encoder_v = nn.Linear(in_dim, hidden_dim)

        # Hidden layers
        # First hidden layer maps in_dim -> hidden_dim
        # Subsequent hidden layers map hidden_dim -> hidden_dim
        self.hidden_layers = nn.ModuleList()
        self.hidden_layers.append(nn.Linear(in_dim, hidden_dim))
        for _ in range(1, n_layers):
            self.hidden_layers.append(nn.Linear(hidden_dim, hidden_dim))

        # Output linear layer
        self.output_layer = nn.Linear(hidden_dim, out_dim)

        # Input normalization buffers
        self.register_buffer("x_mean", None)
        self.register_buffer("x_std", None)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize all layers using Xavier normal initialization."""
        nn.init.xavier_normal_(self.encoder_u.weight)
        if self.encoder_u.bias is not None:
            nn.init.zeros_(self.encoder_u.bias)

        nn.init.xavier_normal_(self.encoder_v.weight)
        if self.encoder_v.bias is not None:
            nn.init.zeros_(self.encoder_v.bias)

        for layer in self.hidden_layers:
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
        """Forward pass with Wang et al. gating mechanism.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (..., in_dim).

        Returns
        -------
        torch.Tensor
            Output predictions tensor of shape (..., out_dim).
        """
        if self.x_mean is not None and self.x_std is not None:
            mean = self.x_mean.to(device=x.device, dtype=x.dtype)
            std = self.x_std.to(device=x.device, dtype=x.dtype)
            x = (x - mean) / std

        # Encoder branches: U = activation(W1 * x + b1), V = activation(W2 * x + b2)
        u = self.activation_fn(self.encoder_u(x))
        v = self.activation_fn(self.encoder_v(x))

        # First hidden layer: H = activation(W * x + b)
        # Gating: x_hidden = H * U + (1 - H) * V
        h = self.activation_fn(self.hidden_layers[0](x))
        x_hidden = h * u + (1.0 - h) * v

        # Remaining hidden layers
        for layer in self.hidden_layers[1:]:
            h = self.activation_fn(layer(x_hidden))
            x_hidden = h * u + (1.0 - h) * v

        # Final linear layer
        return self.output_layer(x_hidden)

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
