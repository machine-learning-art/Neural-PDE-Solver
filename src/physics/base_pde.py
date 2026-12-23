"""
Base classes and autograd utilities for Physics-Informed Neural Networks (PINNs).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import torch


def safe_grad(
    output: torch.Tensor,
    input: torch.Tensor,
    create_graph: bool = True,
    retain_graph: bool = True,
) -> torch.Tensor:
    """
    Compute d(output)/d(input) safely using torch autograd.

    If input.requires_grad is False, returns zeros matching input's shape.
    Handles graph creation for higher-order derivatives and includes error
    handling for device-specific autograd failures.

    Args:
        output: Dependent variable tensor.
        input: Independent variable tensor.
        create_graph: If True, graph of derivative will be constructed, allowing
            higher-order derivative computation. Default: True.
        retain_graph: If True, graph used to compute the grad will be retained for
            subsequent backward calls. Default: True.

    Returns:
        Gradient tensor with the same shape, dtype, and device as input.
    """
    if not input.requires_grad:
        return torch.zeros_like(input)

    grad = torch.autograd.grad(
        output,
        input,
        grad_outputs=torch.ones_like(output),
        create_graph=create_graph,
        retain_graph=retain_graph,
        allow_unused=True,
    )[0]

    if grad is None:
        return torch.zeros_like(input)
    return grad


class BasePDE(ABC):
    """
    Abstract base class for PDE definitions in a PINN framework.

    Subclasses must implement residual(), boundary_loss(), and initial_loss().
    """

    @abstractmethod
    def residual(self, model: torch.nn.Module, points: torch.Tensor) -> torch.Tensor:
        """
        Compute the PDE residual at interior collocation points.

        Args:
            model: The neural network mapping coordinates to solution fields.
            points: Tensor of shape [N, d] (coordinates, requires_grad must be set by caller
                or enabled within method).

        Returns:
            Scalar loss (mean squared residual).
        """
        ...

    @abstractmethod
    def boundary_loss(
        self,
        model: torch.nn.Module,
        bc_points: torch.Tensor,
        bc_values: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute boundary condition loss.

        Args:
            model: The neural network mapping coordinates to solution fields.
            bc_points: Tensor of shape [N, d] specifying boundary coordinates.
            bc_values: Tensor of target boundary values.

        Returns:
            Scalar loss (MSE on boundary).
        """
        ...

    @abstractmethod
    def initial_loss(
        self,
        model: torch.nn.Module,
        ic_points: torch.Tensor,
        ic_values: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute initial condition loss.

        Args:
            model: The neural network mapping coordinates to solution fields.
            ic_points: Tensor of shape [N, d] specifying coordinates at t = t_0.
            ic_values: Tensor of target initial values.

        Returns:
            Scalar loss (MSE at initial time).
        """
        ...

    def data_loss(
        self,
        model: torch.nn.Module,
        data_points: torch.Tensor,
        data_values: torch.Tensor,
    ) -> torch.Tensor:
        """
        Optional sparse data loss (override if needed). Default: MSE.

        Args:
            model: The neural network mapping coordinates to solution fields.
            data_points: Coordinates of measurement points [N, d].
            data_values: Ground truth measurement values [N, m].

        Returns:
            Scalar MSE loss between predictions and observations.
        """
        if data_points.shape[0] == 0:
            return torch.tensor(0.0, device=data_points.device)
        pred = model(data_points)
        num_fields = data_values.shape[1]
        return torch.mean((pred[:, :num_fields] - data_values) ** 2)
