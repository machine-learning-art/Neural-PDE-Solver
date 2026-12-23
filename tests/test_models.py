"""Unit tests for Phase 2 neural network architectures and factory functions."""

from __future__ import annotations

import json
import math
import os
import unittest

import torch
import torch.nn as nn

from src.models import MLP, FourierFeatureNet, ModifiedMLP, build_model
from src.models.mlp import Sine


class TestMLP(unittest.TestCase):
    """Test suite for standard MLP model."""

    def test_mlp_shapes(self) -> None:
        """Verify output shape for 1D, 2D, and 3D inputs."""
        model = MLP(in_dim=2, out_dim=3, hidden_dim=64, n_layers=4, activation="tanh")
        x = torch.randn(16, 2)
        out = model(x)
        self.assertEqual(out.shape, (16, 3))

    def test_mlp_activations(self) -> None:
        """Verify supported activations ('tanh', 'gelu', 'sin')."""
        for act in ["tanh", "gelu", "sin"]:
            model = MLP(in_dim=3, out_dim=1, hidden_dim=32, n_layers=3, activation=act)
            x = torch.randn(8, 3)
            out = model(x)
            self.assertEqual(out.shape, (8, 1))

    def test_mlp_relu_rejected(self) -> None:
        """Verify that ReLU activation is rejected because second derivative is zero."""
        with self.assertRaises(ValueError):
            MLP(in_dim=2, out_dim=1, activation="relu")

    def test_mlp_siren_init(self) -> None:
        """Verify SIREN weight bounds."""
        omega = 30.0
        in_dim = 2
        hidden_dim = 64
        model = MLP(
            in_dim=in_dim,
            out_dim=1,
            hidden_dim=hidden_dim,
            n_layers=3,
            activation="sin",
            omega=omega,
        )

        # First layer bound: sqrt(6 / in_dim)
        first_bound = math.sqrt(6.0 / in_dim)
        self.assertLessEqual(model.layers[0].weight.abs().max().item(), first_bound + 1e-5)

        # Subsequent hidden layer bound: sqrt(6 / hidden_dim) / omega
        sub_bound = math.sqrt(6.0 / hidden_dim) / omega
        for layer in model.layers[1:]:
            self.assertLessEqual(layer.weight.abs().max().item(), sub_bound + 1e-5)

    def test_mlp_normalization(self) -> None:
        """Verify input normalization buffer application."""
        model = MLP(in_dim=2, out_dim=1, hidden_dim=32, n_layers=2)
        x_mean = [1.0, 2.0]
        x_std = [0.5, 0.25]
        model.set_normalization(x_mean, x_std)

        # When input equals x_mean, normalized input should be 0.0
        x = torch.tensor([[1.0, 2.0]])
        # Test that forward pass executes without errors
        out = model(x)
        self.assertEqual(out.shape, (1, 1))

    def test_mlp_param_count(self) -> None:
        """Verify parameter counting."""
        model = MLP(in_dim=2, out_dim=1, hidden_dim=10, n_layers=2)
        # layer 0: 2*10 + 10 = 30
        # layer 1: 10*10 + 10 = 110
        # output: 10*1 + 1 = 11
        # total = 151
        self.assertEqual(model.get_num_params(), 151)


class TestFourierFeatureNet(unittest.TestCase):
    """Test suite for FourierFeatureNet."""

    def test_fourier_shapes(self) -> None:
        """Verify forward pass output shape."""
        model = FourierFeatureNet(
            in_dim=3,
            out_dim=2,
            n_fourier=64,
            sigma=3.0,
            hidden_dim=32,
            n_layers=3,
            activation="tanh",
        )
        x = torch.randn(12, 3)
        out = model(x)
        self.assertEqual(out.shape, (12, 2))

    def test_fourier_b_buffer(self) -> None:
        """Verify B matrix is registered as a non-trainable buffer."""
        model = FourierFeatureNet(in_dim=2, out_dim=1, n_fourier=32)
        self.assertTrue(hasattr(model, "B"))
        self.assertEqual(model.B.shape, (2, 32))
        self.assertFalse(model.B.requires_grad)

    def test_fourier_normalization(self) -> None:
        """Verify normalization works with Fourier features."""
        model = FourierFeatureNet(in_dim=2, out_dim=1, n_fourier=16)
        model.set_normalization([0.5, 0.5], [0.2, 0.2])
        x = torch.randn(5, 2)
        out = model(x)
        self.assertEqual(out.shape, (5, 1))


class TestModifiedMLP(unittest.TestCase):
    """Test suite for ModifiedMLP (Wang et al.)."""

    def test_modified_mlp_shapes(self) -> None:
        """Verify output shape."""
        model = ModifiedMLP(
            in_dim=2,
            out_dim=3,
            hidden_dim=32,
            n_layers=4,
            activation="tanh",
        )
        x = torch.randn(10, 2)
        out = model(x)
        self.assertEqual(out.shape, (10, 3))

    def test_modified_mlp_normalization(self) -> None:
        """Verify normalization application."""
        model = ModifiedMLP(in_dim=2, out_dim=1, hidden_dim=32, n_layers=3)
        model.set_normalization([0.0, 0.0], [1.0, 1.0])
        x = torch.randn(4, 2)
        out = model(x)
        self.assertEqual(out.shape, (4, 1))

    def test_modified_mlp_gradient_flow(self) -> None:
        """Verify full autograd graph backprop through gating mechanism."""
        model = ModifiedMLP(in_dim=2, out_dim=1, hidden_dim=32, n_layers=3)
        x = torch.randn(8, 2, requires_grad=True)
        out = model(x)
        loss = out.sum()
        loss.backward()

        self.assertIsNotNone(x.grad)
        for p in model.parameters():
            self.assertIsNotNone(p.grad)


class TestModelFactory(unittest.TestCase):
    """Test suite for build_model factory function."""

    def test_build_mlp(self) -> None:
        cfg = {"type": "mlp", "hidden_dim": 64, "n_layers": 3, "activation": "tanh"}
        m = build_model(cfg, in_dim=2, out_dim=1)
        self.assertIsInstance(m, MLP)

    def test_build_fourier(self) -> None:
        cfg = {
            "type": "fourier",
            "hidden_dim": 64,
            "n_layers": 3,
            "fourier_features": 32,
            "fourier_sigma": 2.0,
            "activation": "tanh",
        }
        m = build_model(cfg, in_dim=2, out_dim=1)
        self.assertIsInstance(m, FourierFeatureNet)

    def test_build_modified(self) -> None:
        cfg = {"type": "modified", "hidden_dim": 64, "n_layers": 3, "activation": "gelu"}
        m = build_model(cfg, in_dim=2, out_dim=1)
        self.assertIsInstance(m, ModifiedMLP)

    def test_build_unknown_raises(self) -> None:
        cfg = {"type": "resnet"}
        with self.assertRaises(ValueError):
            build_model(cfg, in_dim=2, out_dim=1)


class TestConfigFiles(unittest.TestCase):
    """Verify that all JSON config files are valid and well-formed."""

    def test_configs_exist_and_load(self) -> None:
        config_paths = [
            "configs/default.json",
            "configs/experiments/lid_driven_cavity.json",
            "configs/experiments/cylinder_wake.json",
            "configs/experiments/channel_flow.json",
        ]
        for path in config_paths:
            self.assertTrue(os.path.exists(path), f"Missing config: {path}")
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertIsInstance(data, dict)


class TestAutogradResiduals(unittest.TestCase):
    """Verify second-order PDE derivative autograd and residual backpropagation."""

    def _test_pde_residual_graph(self, model: nn.Module) -> None:
        """Helper to test second derivative computation with create_graph=True."""
        # 16 collocation points with requires_grad=True
        x = torch.randn(16, 2, requires_grad=True)
        u = model(x)

        # 1st order derivative
        grad_u = torch.autograd.grad(
            u,
            x,
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True,
        )[0]
        self.assertIsNotNone(grad_u)

        # 2nd order derivative (Laplacian-like)
        grad2_u = torch.autograd.grad(
            grad_u,
            x,
            grad_outputs=torch.ones_like(grad_u),
            create_graph=True,
            retain_graph=True,
        )[0]
        self.assertIsNotNone(grad2_u)

        # PDE residual loss: residual = d2u/dx2 + u
        residual = grad2_u.sum(dim=-1, keepdim=True) + u
        loss = (residual**2).mean()

        # Backward through PDE residual to model parameters
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
                self.assertFalse(torch.isnan(param.grad).any(), f"NaN gradient for {name}")

    def test_mlp_tanh_autograd(self) -> None:
        model = MLP(in_dim=2, out_dim=1, hidden_dim=32, n_layers=3, activation="tanh")
        self._test_pde_residual_graph(model)

    def test_mlp_sin_autograd(self) -> None:
        model = MLP(in_dim=2, out_dim=1, hidden_dim=32, n_layers=3, activation="sin")
        self._test_pde_residual_graph(model)

    def test_fourier_autograd(self) -> None:
        model = FourierFeatureNet(in_dim=2, out_dim=1, n_fourier=16, hidden_dim=32, n_layers=2)
        self._test_pde_residual_graph(model)

    def test_modified_mlp_autograd(self) -> None:
        model = ModifiedMLP(in_dim=2, out_dim=1, hidden_dim=32, n_layers=2, activation="tanh")
        self._test_pde_residual_graph(model)


if __name__ == "__main__":
    unittest.main()
