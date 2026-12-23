"""
Main training entrypoint for the Physics-Informed Neural Network (PINN) solver.

Usage:
    python scripts/train.py --config configs/default.json
    python scripts/train.py --config configs/default.json --experiment configs/experiments/lid_driven_cavity.json
    python scripts/train.py --config configs/default.json --ddp --n-gpus 2
"""

import argparse
import logging
import os
import sys
import torch

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import build_model
from src.physics import NavierStokesPDE
from src.sampling import build_sampler
from src.training import PINNTrainer, get_device, train_distributed
from src.utils import RectangularDomain, load_config, print_metrics_table
from src.utils.metrics import compute_all_metrics, pde_residual_norm


def parse_args():
    parser = argparse.ArgumentParser(description="Neural PDE Solver - PINN Navier-Stokes Training")
    parser.add_argument("--config", type=str, required=True, help="Path to base JSON configuration file")
    parser.add_argument("--experiment", type=str, default=None, help="Path to experiment JSON config (overrides base)")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto|cpu|cuda|cuda:0|mps (default: auto)")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory (default: outputs)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--ddp", action="store_true", help="Enable multi-GPU DistributedDataParallel (requires CUDA)")
    parser.add_argument("--n-gpus", type=int, default=None, help="Number of GPUs for DDP (default: all available)")
    return parser.parse_args()


def setup_logger(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    log_format = "%(asctime)s | %(levelname)s | %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(os.path.join(output_dir, "train.log"), mode="w"),
        ],
    )
    return logging.getLogger("train")


def main():
    args = parse_args()
    logger = setup_logger(args.output_dir)

    logger.info(f"Loading configuration from {args.config}...")
    config = load_config(args.config)
    if args.experiment:
        logger.info(f"Applying experiment overrides from {args.experiment}...")
        exp_cfg = load_config(args.experiment)
        from src.utils.geometry import _deep_update
        _deep_update(config, exp_cfg)

    # CLI parameter overrides
    config.setdefault("training", {})
    if args.device != "auto":
        config["training"]["device"] = args.device
    config["training"]["output_dir"] = args.output_dir
    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    config["training"]["checkpoint_dir"] = ckpt_dir
    os.makedirs(ckpt_dir, exist_ok=True)

    # 1. Domain Geometry
    dom_cfg = config.get("domain", {"x": [0.0, 1.0], "y": [0.0, 1.0]})
    domain = RectangularDomain(
        x_range=dom_cfg["x"],
        y_range=dom_cfg["y"],
        t_range=dom_cfg.get("t"),
    )
    logger.info(f"Configured domain: spatial=[{domain.x_range}, {domain.y_range}], time={domain.t_range}, dim={domain.dim}")

    # 2. Physics Formulation
    phys_cfg = config.get("physics", {})
    nu = phys_cfg.get("nu", 0.01)
    rho = phys_cfg.get("rho", 1.0)
    physics = NavierStokesPDE(nu=nu, rho=rho)
    logger.info(f"Initialized NavierStokesPDE with nu={nu}, rho={rho}")

    # 3. Model Architecture
    model_cfg = config.get("model", {"type": "mlp", "hidden_dim": 64, "n_layers": 4, "activation": "tanh"})
    model = build_model(model_cfg, in_dim=domain.dim, out_dim=3)
    logger.info(f"Constructed model: {model_cfg.get('type', 'mlp')} with in_dim={domain.dim}, out_dim=3")

    # 4. Collocation Sampler
    sampling_cfg = config.get("sampling", {"type": "uniform"})
    sampler = build_sampler(sampling_cfg, domain.to_dict())
    logger.info(f"Initialized sampler: {sampling_cfg.get('type', 'uniform')}")

    # 5. Boundary and Initial Conditions
    n_boundary = sampling_cfg.get("n_boundary", 1000)
    boundary_points = domain.get_boundary_points(n_per_wall=n_boundary // 4)
    problem_type = config.get("problem", phys_cfg.get("type", "lid_driven")).lower()

    if "lid" in problem_type or "cavity" in problem_type:
        lid_vel = phys_cfg.get("lid_velocity", 1.0)
        bc_dict = domain.get_boundary_conditions_lid_driven(boundary_points, lid_velocity=lid_vel)
    else:
        bc_dict = domain.get_boundary_conditions_no_slip(boundary_points)

    bc_data = domain.combine_boundary_conditions(bc_dict)

    ic_data = None
    if domain.t_range is not None:
        n_initial = sampling_cfg.get("n_initial", 1000)
        ic_data = domain.get_initial_condition_zeros(n=n_initial)
        logger.info(f"Generated initial conditions at t_0: N={n_initial}")

    # 6. Training Execution
    if args.ddp:
        if not torch.cuda.is_available():
            raise RuntimeError("DDP training requested but CUDA is not available.")
        n_gpus = args.n_gpus if args.n_gpus is not None else torch.cuda.device_count()
        logger.info(f"Launching distributed DDP training across {n_gpus} GPUs...")
        torch.multiprocessing.spawn(
            train_distributed,
            args=(n_gpus, model, physics, sampler, config, bc_data, ic_data, None),
            nprocs=n_gpus,
            join=True,
        )
    else:
        device = get_device(config["training"].get("device", "auto"))
        logger.info(f"Training on device: {device}")
        trainer = PINNTrainer(
            model=model,
            physics=physics,
            sampler=sampler,
            config=config,
            device=device,
            bc_data=bc_data,
            ic_data=ic_data,
        )

        if args.resume:
            logger.info(f"Resuming training from checkpoint: {args.resume}")
            trainer.load_checkpoint(args.resume)

        trainer.train()

        # Final evaluation metrics
        logger.info("Computing final evaluation metrics...")
        test_pts = sampler.sample(2000, device=device) if hasattr(sampler, "sample") else domain.get_boundary_points(250)["left"]
        metrics = pde_residual_norm(physics, model, test_pts)
        print_metrics_table(metrics)


if __name__ == "__main__":
    main()
