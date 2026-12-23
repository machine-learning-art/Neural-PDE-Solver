"""
Evaluation and benchmark script for trained Neural PDE Solver models.

Usage:
    python scripts/evaluate.py --checkpoint outputs/checkpoints/model_final.pt --benchmark poiseuille
    python scripts/evaluate.py --checkpoint outputs/checkpoints/model_final.pt --benchmark taylor_green --visualize
    python scripts/evaluate.py --checkpoint outputs/checkpoints/model_final.pt --benchmark lid_cavity --visualize
"""

import argparse
import math
import os
import sys
import torch
import numpy as np

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import build_model
from src.physics import NavierStokesPDE
from src.utils import RectangularDomain, Visualizer, load_config, print_metrics_table
from src.utils.metrics import compute_all_metrics, pde_residual_norm


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate PINN Navier-Stokes Model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint file")
    parser.add_argument("--config", type=str, default=None, help="Config JSON (uses checkpoint config if omitted)")
    parser.add_argument("--output-dir", type=str, default="outputs/eval", help="Where to save evaluation outputs")
    parser.add_argument("--visualize", action="store_true", help="Generate matplotlib figures if available")
    parser.add_argument(
        "--benchmark",
        type=str,
        default="lid_cavity",
        choices=["poiseuille", "taylor_green", "lid_cavity"],
        help="Benchmark problem type to evaluate",
    )
    return parser.parse_args()


def generate_evaluation_grid(domain: RectangularDomain, nx: int = 50, ny: int = 50, nt: int = 10) -> tuple:
    """Generate structured test coordinate grid."""
    xs = np.linspace(domain.x_range[0], domain.x_range[1], nx)
    ys = np.linspace(domain.y_range[0], domain.y_range[1], ny)
    X, Y = np.meshgrid(xs, ys)

    if domain.t_range is not None:
        t_val = domain.t_range[1]  # evaluate at end time
        T = np.full_like(X, t_val)
        pts_np = np.stack([X.ravel(), Y.ravel(), T.ravel()], axis=1)
    else:
        pts_np = np.stack([X.ravel(), Y.ravel()], axis=1)

    pts_tensor = torch.from_numpy(pts_np).to(dtype=torch.float32)
    return X, Y, pts_np, pts_tensor


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading checkpoint from {args.checkpoint}...")
    ckpt = torch.load(args.checkpoint, map_location="cpu")

    config = load_config(args.config) if args.config else ckpt.get("config", {})

    dom_cfg = config.get("domain", {"x": [0.0, 1.0], "y": [0.0, 1.0]})
    domain = RectangularDomain(
        x_range=dom_cfg["x"],
        y_range=dom_cfg["y"],
        t_range=dom_cfg.get("t"),
    )

    # Reconstruct model and load parameters
    model_cfg = config.get("model", {"type": "mlp", "hidden_dim": 64, "n_layers": 4, "activation": "tanh"})
    model = build_model(model_cfg, in_dim=domain.dim, out_dim=3)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Physics instance
    nu = config.get("physics", {}).get("nu", 0.01)
    rho = config.get("physics", {}).get("rho", 1.0)
    physics = NavierStokesPDE(nu=nu, rho=rho)

    # Generate spatial test grid
    X, Y, pts_np, pts_tensor = generate_evaluation_grid(domain)

    with torch.no_grad():
        preds = model(pts_tensor)
        pred_u = preds[:, 0:1]
        pred_v = preds[:, 1:2]
        pred_p = preds[:, 2:3]

    pred_u_grid = pred_u.numpy().reshape(X.shape)
    pred_v_grid = pred_v.numpy().reshape(X.shape)
    pred_p_grid = pred_p.numpy().reshape(X.shape)

    test_data = {"points": pts_tensor}

    # Benchmark-specific ground truth comparisons
    if args.benchmark == "poiseuille":
        H = (domain.y_range[1] - domain.y_range[0]) / 2.0
        dp_dx = config.get("physics", {}).get("dp_dx", -2.0)
        u_exact, v_exact, p_exact = NavierStokesPDE.poiseuille_solution(
            pts_tensor[:, 0:1], pts_tensor[:, 1:2], nu=nu, dp_dx=dp_dx, H=H
        )
        test_data["u"] = u_exact
        test_data["v"] = v_exact
        test_data["p"] = p_exact

    elif args.benchmark == "taylor_green":
        t_eval = domain.t_range[1] if domain.t_range else 0.0
        t_tensor = pts_tensor[:, 2:3] if domain.dim == 3 else torch.full_like(pts_tensor[:, 0:1], t_eval)
        u_exact, v_exact, p_exact = NavierStokesPDE.taylor_green_solution(
            pts_tensor[:, 0:1], pts_tensor[:, 1:2], t_tensor, nu=nu
        )
        test_data["u"] = u_exact
        test_data["v"] = v_exact
        test_data["p"] = p_exact

    # Compute evaluation metrics
    print(f"Computing metrics for {args.benchmark} benchmark...")
    if "u" in test_data:
        metrics = compute_all_metrics(model, physics, test_data)
    else:
        metrics = pde_residual_norm(physics, model, pts_tensor)

    print_metrics_table(metrics)

    # Visualizations and numpy solution exports
    viz = Visualizer(output_dir=args.output_dir)
    viz.save_solution_numpy(
        x=X,
        y=Y,
        u=pred_u_grid,
        v=pred_v_grid,
        p=pred_p_grid,
        filename=f"solution_{args.benchmark}.npz",
    )
    print(f"Solution exported to {os.path.join(args.output_dir, f'solution_{args.benchmark}.npz')}")

    if args.visualize:
        print("Generating diagnostic solution plots...")
        viz.plot_velocity_field(X, Y, pred_u_grid, pred_v_grid, title=f"Velocity Field ({args.benchmark})")
        viz.plot_pressure_field(X, Y, pred_p_grid, title=f"Pressure Field ({args.benchmark})")

        if "u" in test_data:
            u_true_grid = test_data["u"].reshape(X.shape)
            viz.plot_error_map(X, Y, pred_u_grid, u_true_grid, field_name="u")

        if "history" in ckpt:
            viz.plot_loss_history(ckpt["history"])

    print("Evaluation completed successfully.")


if __name__ == "__main__":
    main()
