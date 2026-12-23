"""
Evaluation metrics and verification utilities for PINN solutions.

Computes:
- Relative L2 errors for velocity components and pressure.
- PDE residual norms (continuity and momentum equations).
- Formatted metrics display table.
"""

from typing import Any, Dict, Optional, Union
import torch
import torch.nn as nn
import numpy as np


def relative_l2_error(
    pred: Union[torch.Tensor, np.ndarray],
    true: Union[torch.Tensor, np.ndarray],
) -> float:
    """
    Compute relative L2 error: ||pred - true||_2 / (||true||_2 + 1e-10)

    Args:
        pred: Predicted tensor or numpy array.
        true: Ground-truth reference tensor or numpy array.

    Returns:
        Scalar relative L2 error as Python float.
    """
    if isinstance(pred, np.ndarray):
        pred = torch.from_numpy(pred)
    if isinstance(true, np.ndarray):
        true = torch.from_numpy(true)

    pred = pred.to(dtype=torch.float32)
    true = true.to(dtype=torch.float32, device=pred.device)

    with torch.no_grad():
        diff_norm = torch.norm(pred - true)
        ref_norm = torch.norm(true)
        if ref_norm.item() < 1e-12:
            return diff_norm.item()
        return (diff_norm / (ref_norm + 1e-10)).item()


def pde_residual_norm(
    physics: Any,
    model: nn.Module,
    test_points: torch.Tensor,
) -> Dict[str, float]:
    """
    Compute PDE residual RMS norms on test points.

    Args:
        physics: NavierStokesPDE physics instance.
        model: Neural network model approximating the solution.
        test_points: Spatial or spatio-temporal coordinates tensor [N, dim].

    Returns:
        Dictionary containing 'continuity', 'momentum_x', 'momentum_y', and 'total' norms.
    """
    model.eval()
    pts = test_points.clone().detach().requires_grad_(True)

    if hasattr(physics, "residual_values"):
        with torch.enable_grad():
            res_dict = physics.residual_values(model, pts)
        cont = res_dict.get("continuity", torch.zeros(1))
        mom_x = res_dict.get("momentum_x", torch.zeros(1))
        mom_y = res_dict.get("momentum_y", torch.zeros(1))

        norm_cont = torch.sqrt(torch.mean(cont**2)).item()
        norm_mom_x = torch.sqrt(torch.mean(mom_x**2)).item()
        norm_mom_y = torch.sqrt(torch.mean(mom_y**2)).item()
        norm_total = torch.sqrt(torch.mean(cont**2 + mom_x**2 + mom_y**2)).item()

        return {
            "continuity": norm_cont,
            "momentum_x": norm_mom_x,
            "momentum_y": norm_mom_y,
            "total": norm_total,
        }
    else:
        with torch.enable_grad():
            res_loss = physics.residual(model, pts)
        res_val = torch.sqrt(res_loss).item() if torch.is_tensor(res_loss) else float(res_loss)
        return {
            "continuity": res_val,
            "momentum_x": res_val,
            "momentum_y": res_val,
            "total": res_val,
        }


def compute_all_metrics(
    model: nn.Module,
    physics: Any,
    test_data: Dict[str, Any],
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """
    Compute comprehensive evaluation metrics including field errors and residual norms.

    Args:
        model: Neural network model.
        physics: NavierStokesPDE physics object.
        test_data: Dictionary containing 'points' and ground-truth fields ('u', 'v', 'p').
        device: Device to run evaluation on.

    Returns:
        Dictionary mapping metric names to float values.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    pts_raw = test_data["points"]
    if isinstance(pts_raw, np.ndarray):
        pts = torch.from_numpy(pts_raw).to(dtype=torch.float32, device=device)
    else:
        pts = pts_raw.to(dtype=torch.float32, device=device)

    with torch.no_grad():
        preds = model(pts)
        pred_u = preds[:, 0:1]
        pred_v = preds[:, 1:2]
        pred_p = preds[:, 2:3] if preds.shape[1] > 2 else torch.zeros_like(pred_u)

    metrics: Dict[str, float] = {}

    if "u" in test_data:
        metrics["l2_error_u"] = relative_l2_error(pred_u, test_data["u"])
    if "v" in test_data:
        metrics["l2_error_v"] = relative_l2_error(pred_v, test_data["v"])
    if "p" in test_data:
        metrics["l2_error_p"] = relative_l2_error(pred_p, test_data["p"])

    if "u" in test_data and "v" in test_data:
        pred_vel = torch.sqrt(pred_u**2 + pred_v**2)
        true_u = test_data["u"] if torch.is_tensor(test_data["u"]) else torch.from_numpy(test_data["u"])
        true_v = test_data["v"] if torch.is_tensor(test_data["v"]) else torch.from_numpy(test_data["v"])
        true_vel = torch.sqrt(true_u.to(device)**2 + true_v.to(device)**2)
        metrics["l2_error_vel"] = relative_l2_error(pred_vel, true_vel)

    # Compute PDE residuals
    res_norms = pde_residual_norm(physics, model, pts)
    for k, v in res_norms.items():
        metrics[f"res_{k}"] = v

    return metrics


def print_metrics_table(metrics: Dict[str, float]) -> None:
    """
    Print formatted ASCII table of evaluation metrics.

    Args:
        metrics: Dictionary mapping metric names to numeric values.
    """
    col1_width = max(len("Metric"), max((len(k) for k in metrics.keys()), default=20)) + 2
    col2_width = 16

    header_border = f"+{'-' * col1_width}+{'-' * col2_width}+"
    print(header_border)
    print(f"| {'Metric'.ljust(col1_width - 2)} | {'Value'.rjust(col2_width - 2)} |")
    print(header_border)

    for k, v in metrics.items():
        val_str = f"{v:.4e}" if isinstance(v, (int, float)) else str(v)
        print(f"| {k.ljust(col1_width - 2)} | {val_str.rjust(col2_width - 2)} |")

    print(header_border)
