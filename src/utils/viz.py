"""
Visualization tools for PINN solutions and convergence histories.

Matplotlib is optional; all numpy-based serialization functions operate independently
without external visualization libraries.
"""

from typing import Any, Dict, List, Optional, Union
import os
import numpy as np
import torch

try:
    import matplotlib.pyplot as plt
    import matplotlib.tri as tri
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def _check_matplotlib() -> bool:
    """Check if matplotlib is available in the environment."""
    if not HAS_MATPLOTLIB:
        print("[viz] matplotlib not available. Install matplotlib to enable visualization.")
        return False
    return True


def _to_numpy(arr: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    """Helper to convert tensor or array to flat or structured numpy array."""
    if torch.is_tensor(arr):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


class Visualizer:
    """
    Visualization and export suite for fluid velocity, pressure, residuals, and losses.
    """

    def __init__(self, output_dir: str = "outputs") -> None:
        """
        Initialize Visualizer.

        Args:
            output_dir: Directory where plots and solution files are saved.
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def plot_velocity_field(
        self,
        x: Union[torch.Tensor, np.ndarray],
        y: Union[torch.Tensor, np.ndarray],
        u: Union[torch.Tensor, np.ndarray],
        v: Union[torch.Tensor, np.ndarray],
        title: str = "Velocity Field",
        filename: Optional[str] = "velocity_field.png",
    ) -> None:
        """
        Generate quiver / vector plot of velocity field (u, v).
        """
        if not _check_matplotlib():
            return

        x_np = _to_numpy(x).squeeze()
        y_np = _to_numpy(y).squeeze()
        u_np = _to_numpy(u).squeeze()
        v_np = _to_numpy(v).squeeze()

        speed = np.sqrt(u_np**2 + v_np**2)

        fig, ax = plt.subplots(figsize=(8, 6))
        if x_np.ndim == 1 and y_np.ndim == 1 and x_np.shape == y_np.shape:
            # Scatter quiver or tricontourf
            sc = ax.scatter(x_np, y_np, c=speed, cmap="viridis", s=10)
            plt.colorbar(sc, ax=ax, label="Velocity Magnitude")
            ax.quiver(x_np[::10], y_np[::10], u_np[::10], v_np[::10], color="black", alpha=0.6)
        else:
            cf = ax.contourf(x_np, y_np, speed, levels=50, cmap="viridis")
            plt.colorbar(cf, ax=ax, label="Velocity Magnitude")
            ax.streamplot(x_np, y_np, u_np, v_np, color="white", density=1.0)

        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")

        save_path = os.path.join(self.output_dir, filename if filename else "velocity_field.png")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close(fig)

    def plot_pressure_field(
        self,
        x: Union[torch.Tensor, np.ndarray],
        y: Union[torch.Tensor, np.ndarray],
        p: Union[torch.Tensor, np.ndarray],
        title: str = "Pressure Field",
        filename: Optional[str] = "pressure_field.png",
    ) -> None:
        """
        Generate contour plot of pressure field p.
        """
        if not _check_matplotlib():
            return

        x_np = _to_numpy(x).squeeze()
        y_np = _to_numpy(y).squeeze()
        p_np = _to_numpy(p).squeeze()

        fig, ax = plt.subplots(figsize=(8, 6))
        if x_np.ndim == 1 and y_np.ndim == 1 and x_np.shape == y_np.shape:
            sc = ax.scatter(x_np, y_np, c=p_np, cmap="coolwarm", s=10)
            plt.colorbar(sc, ax=ax, label="Pressure")
        else:
            cf = ax.contourf(x_np, y_np, p_np, levels=50, cmap="coolwarm")
            plt.colorbar(cf, ax=ax, label="Pressure")

        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")

        save_path = os.path.join(self.output_dir, filename if filename else "pressure_field.png")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close(fig)

    def plot_loss_history(
        self,
        history: List[Dict[str, Any]],
        filename: Optional[str] = "loss_history.png",
    ) -> None:
        """
        Plot training loss curves across training iterations.
        """
        if not _check_matplotlib() or not history:
            return

        steps = [entry.get("step", i) for i, entry in enumerate(history)]
        total_loss = [entry.get("loss", 0.0) for entry in history]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.semilogy(steps, total_loss, label="Total Loss", linewidth=2.0)

        for key in ["pde", "bc", "ic", "data"]:
            vals = [entry.get(key) for entry in history]
            if any(v is not None for v in vals):
                clean_vals = [v if v is not None else 0.0 for v in vals]
                ax.semilogy(steps, clean_vals, label=f"Loss: {key.upper()}", linestyle="--", alpha=0.8)

        ax.set_title("Training Loss Convergence")
        ax.set_xlabel("Iteration / Step")
        ax.set_ylabel("Loss (log scale)")
        ax.grid(True, which="both", ls="--", alpha=0.5)
        ax.legend()

        save_path = os.path.join(self.output_dir, filename if filename else "loss_history.png")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close(fig)

    def plot_error_map(
        self,
        x: Union[torch.Tensor, np.ndarray],
        y: Union[torch.Tensor, np.ndarray],
        pred: Union[torch.Tensor, np.ndarray],
        true: Union[torch.Tensor, np.ndarray],
        field_name: str = "u",
        filename: Optional[str] = None,
    ) -> None:
        """
        Generate pointwise absolute error map |pred - true|.
        """
        if not _check_matplotlib():
            return

        x_np = _to_numpy(x).squeeze()
        y_np = _to_numpy(y).squeeze()
        pred_np = _to_numpy(pred).squeeze()
        true_np = _to_numpy(true).squeeze()
        error = np.abs(pred_np - true_np)

        fig, ax = plt.subplots(figsize=(8, 6))
        if x_np.ndim == 1 and y_np.ndim == 1 and x_np.shape == y_np.shape:
            sc = ax.scatter(x_np, y_np, c=error, cmap="inferno", s=10)
            plt.colorbar(sc, ax=ax, label=f"Absolute Error |{field_name}_pred - {field_name}_true|")
        else:
            cf = ax.contourf(x_np, y_np, error, levels=50, cmap="inferno")
            plt.colorbar(cf, ax=ax, label=f"Absolute Error |{field_name}_pred - {field_name}_true|")

        ax.set_title(f"Error Distribution ({field_name})")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")

        fname = filename if filename else f"error_map_{field_name}.png"
        save_path = os.path.join(self.output_dir, fname)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close(fig)

    def plot_collocation_points(
        self,
        points: Union[torch.Tensor, np.ndarray],
        title: str = "Collocation Points",
        filename: Optional[str] = "collocation_points.png",
    ) -> None:
        """
        Scatter plot of spatial collocation points (useful for verifying RAR/RAD distributions).
        """
        if not _check_matplotlib():
            return

        pts_np = _to_numpy(points)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(pts_np[:, 0], pts_np[:, 1], s=4, alpha=0.5, color="navy")
        ax.set_title(f"{title} (N={pts_np.shape[0]})")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
        ax.grid(True, ls=":", alpha=0.4)

        save_path = os.path.join(self.output_dir, filename if filename else "collocation_points.png")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close(fig)

    def save_solution_numpy(
        self,
        x: Union[torch.Tensor, np.ndarray],
        y: Union[torch.Tensor, np.ndarray],
        u: Union[torch.Tensor, np.ndarray],
        v: Union[torch.Tensor, np.ndarray],
        p: Union[torch.Tensor, np.ndarray],
        filename: str = "solution.npz",
    ) -> None:
        """
        Save fluid flow solutions into a portable .npz compressed archive.
        Requires only numpy; no external visualization dependencies needed.
        """
        save_path = os.path.join(self.output_dir, filename)
        np.savez_compressed(
            save_path,
            x=_to_numpy(x),
            y=_to_numpy(y),
            u=_to_numpy(u),
            v=_to_numpy(v),
            p=_to_numpy(p),
        )
