import unittest
import torch
import torch.nn as nn
from src.models import MLP
from src.physics import NavierStokesPDE
from src.sampling import UniformSampler
from src.training import CompositeLoss, WarmupCosineScheduler, PINNTrainer, get_device
from src.utils import RectangularDomain


class TestTraining(unittest.TestCase):

    def test_composite_loss_static(self):
        weights = {"pde": 1.0, "bc": 10.0, "ic": 5.0}
        loss_fn = CompositeLoss(weights, adaptive=False)
        losses = {
            "pde": torch.tensor(2.0, requires_grad=True),
            "bc": torch.tensor(3.0, requires_grad=True),
            "ic": torch.tensor(4.0, requires_grad=True),
        }
        total, weighted = loss_fn.compute(losses)
        # 1.0*2.0 + 10.0*3.0 + 5.0*4.0 = 2 + 30 + 20 = 52.0
        self.assertAlmostEqual(total.item(), 52.0, places=4)
        self.assertEqual(len(weighted), 3)

    def test_composite_loss_gradnorm_update(self):
        weights = {"pde": 1.0, "bc": 10.0}
        loss_fn = CompositeLoss(weights, adaptive=True, alpha=0.16)
        model = MLP(3, 3, hidden_dim=16, n_layers=2)
        losses = {
            "pde": torch.tensor(2.0, requires_grad=True),
            "bc": torch.tensor(3.0, requires_grad=True),
        }
        # Backward call on dummy parameters to ensure grad exists
        loss_fn.update_weights_gradnorm(losses, model)
        updated_weights = loss_fn.get_weights()
        self.assertIn("pde", updated_weights)
        self.assertIn("bc", updated_weights)

    def test_warmup_cosine_scheduler(self):
        model = nn.Linear(10, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scheduler = WarmupCosineScheduler(
            optimizer, warmup_steps=100, total_steps=1000, min_lr=1e-6, base_lr=1e-3
        )

        # Step 50: middle of warmup
        lr_50 = scheduler.step(50)
        self.assertAlmostEqual(lr_50, 5e-4, delta=1e-4)

        # Step 100: end of warmup
        lr_100 = scheduler.step(100)
        self.assertAlmostEqual(lr_100, 1e-3, places=5)

        # Step 1000: end of total steps
        lr_1000 = scheduler.step(1000)
        self.assertAlmostEqual(lr_1000, 1e-6, places=5)

    def test_pinn_trainer_small_run(self):
        domain = RectangularDomain([0.0, 1.0], [0.0, 1.0])
        model = MLP(2, 3, hidden_dim=16, n_layers=2)
        physics = NavierStokesPDE(nu=0.1)
        sampler = UniformSampler(domain.to_dict())

        config = {
            "training": {
                "device": "cpu",
                "adam_steps": 5,
                "learning_rate": 1e-3,
                "lbfgs_steps": 2,
                "log_every": 2,
                "checkpoint_every": 100,
                "n_collocation": 50,
            }
        }

        boundary_pts = domain.get_boundary_points(10)
        bc_dict = domain.get_boundary_conditions_no_slip(boundary_pts)
        bc_data = domain.combine_boundary_conditions(bc_dict)

        trainer = PINNTrainer(
            model=model,
            physics=physics,
            sampler=sampler,
            config=config,
            device=torch.device("cpu"),
            bc_data=bc_data,
        )

        history = trainer.train()
        self.assertGreater(len(history), 0)


if __name__ == "__main__":
    unittest.main()
