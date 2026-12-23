# Neural PDE Solver

A Physics-Informed Neural Network (PINN) framework for solving partial differential equations, specifically focused on the Navier-Stokes equations.

## Overview

This project implements a neural PDE solver that uses deep learning models to approximate solutions to fluid dynamics equations. It supports various sampling strategies, including adaptive sampling, and provides tools for training, evaluation, and visualization.

## Features

- **Physics-Informed Neural Networks (PINNs)**: Leverages neural networks to solve Navier-Stokes equations.
- **Flexible Architectures**: Includes standard MLPs and Fourier Neural Operators (FNO) via `fourier_net.py`.
- **Adaptive Sampling**: Supports both uniform and adaptive sampling strategies for efficient training.
- **Experiment Management**: Easy configuration of experiments using JSON files in the `configs/` directory.
- **Visualization**: Built-in utilities for visualizing velocity fields, pressure fields, and loss history.

## Installation

1. Clone the repository.
2. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
3. Install the package in editable mode:
   ```bash
   pip install -e .
   ```
4. (Optional) Install development dependencies:
   ```bash
   pip install -e ".[dev]"
   ```

## Project Structure

```text
neural_pde_solver/
├── configs/            # Experiment configurations (JSON)
├── outputs/            # Training logs, checkpoints, and evaluation results
├── scripts/            # Entry points for training and evaluation
│   ├── train.py        # Main training script
│   └── evaluate.py     # Script for evaluating trained models
├── src/                # Core library code
│   ├── models/         # Neural network architectures
│   ├── physics/        # PDE definitions (e.g., Navier-Stokes)
│   ├── sampling/       # Data sampling strategies
│   ├── training/       # Training loops and loss functions
│   └── utils/          # Geometry, metrics, and visualization utilities
└── tests/              # Unit tests
```

## Usage

### Training

To start a training session, use the `scripts/train.py` script and provide a configuration file:

```bash
python scripts/train.py --config configs/experiments/taylor_green.json
```

### Evaluation

After training, you can evaluate the model using the `scripts/evaluate.py` script:

```bash
python scripts/evaluate.py --config configs/experiments/taylor_green.json --checkpoint outputs/checkpoints/checkpoint_step_2000.pt
```

## Configuration

Experiments are configured using JSON files located in `configs/experiments/`. These files define parameters such as:
- Model architecture
- Learning rate
- Number of training steps
- PDE parameters
- Sampling settings

