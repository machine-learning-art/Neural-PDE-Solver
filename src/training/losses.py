"""
Loss functions and adaptive weighting for Physics-Informed Neural Networks (PINNs).

This module implements:
- CompositeLoss: Handles weighted combination of PDE, boundary, initial, and data losses.
- GradNorm: Adaptive loss balancing mechanism to prevent any single loss term
  from dominating network gradient dynamics.
"""

from typing import Dict, Optional, Tuple, Any
import logging
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class CompositeLoss:
    """
    Composite PINN loss:
        L = w_pde * L_pde + w_bc * L_bc + w_ic * L_ic + w_data * L_data

    Supports:
    - Static weights specified in configuration.
    - GradNorm adaptive weight balancing across loss components.
    - Loss history logging and tracking.
    """

    def __init__(
        self,
        weights: Dict[str, float],
        adaptive: bool = False,
        alpha: float = 0.16,
    ) -> None:
        """
        Initialize CompositeLoss.

        Args:
            weights: Dictionary mapping loss key (e.g., 'pde', 'bc', 'ic', 'data')
                     to initial weight values.
            adaptive: If True, enable GradNorm adaptive weight balancing.
            alpha: GradNorm hyperparameter controlling restoring force strength.
        """
        self.weights: Dict[str, torch.Tensor] = {
            k: torch.tensor(float(v), dtype=torch.float32, requires_grad=False)
            for k, v in weights.items()
        }
        self.adaptive = adaptive
        self.alpha = float(alpha)
        self._initial_weights_sum = sum(float(v) for v in weights.values())
        self._loss_history: Dict[str, list] = {k: [] for k in weights}
        self._initial_losses: Dict[str, float] = {}

    def compute(self, losses: Dict[str, Optional[torch.Tensor]]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute total weighted loss and dictionary of individual weighted losses.

        Args:
            losses: Dictionary with keys such as 'pde', 'bc', 'ic', 'data'
                    containing scalar loss tensors.

        Returns:
            Tuple of (total_loss, weighted_losses_dict).
        """
        weighted: Dict[str, torch.Tensor] = {}
        # Identify common device
        device = torch.device("cpu")
        for v in losses.values():
            if torch.is_tensor(v):
                device = v.device
                break

        total = torch.tensor(0.0, dtype=torch.float32, device=device, requires_grad=True)

        for k, v in losses.items():
            if v is None:
                continue
            if k not in self.weights:
                self.weights[k] = torch.tensor(1.0, dtype=torch.float32, device=device, requires_grad=False)
            w = self.weights[k].to(device)
            w_loss = w * v
            weighted[k] = w_loss
            total = total + w_loss

        return total, weighted

    def update_weights_gradnorm(
        self,
        losses: Dict[str, torch.Tensor],
        model: nn.Module,
        shared_layer: Optional[nn.Module] = None,
        lr: float = 0.025,
    ) -> None:
        """
        Update loss weights using GradNorm algorithm.

        GradNorm balances the training pace of distinct loss terms by equalizing
        the gradient norms with respect to shared network parameters.

        Args:
            losses: Current unweighted loss values for active components.
            model: Neural network model.
            shared_layer: Module whose parameters are used to compute gradient norms.
                          If None, the first or last shared linear weight is selected.
            lr: Learning rate for weight updates.
        """
        if not self.adaptive:
            return

        active_keys = [k for k, v in losses.items() if v is not None and torch.is_tensor(v) and v.requires_grad]
        if len(active_keys) <= 1:
            return

        # Determine target parameters for gradient norm
        shared_params = []
        if shared_layer is not None:
            shared_params = [p for p in shared_layer.parameters() if p.requires_grad]
        if not shared_params:
            # Fallback to the last available parameter in the model
            shared_params = [p for p in model.parameters() if p.requires_grad]
            if shared_params:
                shared_params = [shared_params[-1]]

        if not shared_params:
            return

        # Initialize initial loss values L_i(0) if not yet set
        for k in active_keys:
            val = float(losses[k].detach().item())
            if k not in self._initial_losses or self._initial_losses[k] <= 0.0:
                self._initial_losses[k] = max(val, 1e-8)

        # Compute gradient norms G_i for each loss term
        norms: Dict[str, torch.Tensor] = {}
        for k in active_keys:
            w = self.weights[k].to(losses[k].device)
            weighted_term = w * losses[k]
            grads = torch.autograd.grad(
                weighted_term,
                shared_params,
                retain_graph=True,
                create_graph=False,
                allow_unused=True,
            )
            grad_norm = torch.tensor(0.0, device=losses[k].device)
            for g in grads:
                if g is not None:
                    grad_norm = grad_norm + torch.sum(g ** 2)
            norms[k] = torch.sqrt(grad_norm + 1e-12)

        mean_norm = torch.stack(list(norms.values())).mean().detach()

        # Compute relative inverse training rates r_i
        loss_ratios = {}
        for k in active_keys:
            current_val = float(losses[k].detach().item())
            init_val = self._initial_losses[k]
            loss_ratios[k] = current_val / max(init_val, 1e-8)

        mean_ratio = sum(loss_ratios.values()) / len(loss_ratios)
        rel_rates = {k: loss_ratios[k] / max(mean_ratio, 1e-8) for k in active_keys}

        # Update weights: drive G_i towards target G_target = mean_norm * (r_i ** alpha)
        for k in active_keys:
            target_norm = mean_norm * (rel_rates[k] ** self.alpha)
            current_norm = norms[k].detach()
            # Directional update
            diff = (current_norm - target_norm).item()
            new_w = float(self.weights[k].item()) - lr * diff
            self.weights[k] = torch.tensor(max(new_w, 1e-4), dtype=torch.float32)

        # Renormalize weights so their sum remains consistent with initial sum
        active_sum = sum(float(self.weights[k].item()) for k in active_keys)
        if active_sum > 0:
            scale = self._initial_weights_sum / active_sum
            for k in active_keys:
                scaled = float(self.weights[k].item()) * scale
                self.weights[k] = torch.tensor(max(scaled, 1e-4), dtype=torch.float32)

    def get_weights(self) -> Dict[str, float]:
        """
        Return dictionary of current loss weights as python floats.
        """
        return {k: float(v.item()) for k, v in self.weights.items()}

    def log_losses(
        self,
        losses: Dict[str, Any],
        step: int,
        logger_instance: Optional[logging.Logger] = None,
    ) -> None:
        """
        Log loss values to internal history and optionally to a logging.Logger.

        Args:
            losses: Dictionary of loss values (float or Tensor).
            step: Current training step.
            logger_instance: Optional logger instance.
        """
        log_parts = [f"Step {step}"]
        for k, v in losses.items():
            if v is None:
                continue
            val = float(v.item()) if torch.is_tensor(v) else float(v)
            if k not in self._loss_history:
                self._loss_history[k] = []
            self._loss_history[k].append(val)
            log_parts.append(f"{k.upper()}: {val:.3e}")

        if logger_instance is not None:
            logger_instance.info(" | ".join(log_parts))
