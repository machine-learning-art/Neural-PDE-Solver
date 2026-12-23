import unittest
import torch
import numpy as np
from src.sampling import UniformSampler, LHSSampler, RARSampler, RADSampler


class TestSampling(unittest.TestCase):

    def setUp(self):
        self.domain = {"x": [0.0, 1.0], "y": [0.0, 1.0], "t": [0.0, 1.0]}

    def test_uniform_sampler_shape(self):
        sampler = UniformSampler(self.domain)
        pts = sampler.sample(500)
        self.assertEqual(pts.shape, (500, 3))

    def test_uniform_sampler_bounds(self):
        sampler = UniformSampler(self.domain)
        pts = sampler.sample(1000)
        self.assertTrue((pts[:, 0] >= 0.0).all() and (pts[:, 0] <= 1.0).all())
        self.assertTrue((pts[:, 1] >= 0.0).all() and (pts[:, 1] <= 1.0).all())

    def test_lhs_sampler_shape(self):
        sampler = LHSSampler(self.domain)
        pts = sampler.sample(200)
        self.assertEqual(pts.shape, (200, 3))

    def test_boundary_sampling(self):
        sampler = UniformSampler(self.domain)
        boundaries = sampler.sample_all_boundaries(100)
        self.assertIn("left", boundaries)
        self.assertIn("right", boundaries)
        self.assertIn("bottom", boundaries)
        self.assertIn("top", boundaries)

    def test_rad_sampler_fixed_budget(self):
        """RAD should maintain fixed collocation count after update."""
        from src.physics import NavierStokesPDE
        from src.models import MLP

        n = 200
        sampler = RADSampler(self.domain, n_collocation=n, n_candidate=500, resample_every=1)
        sampler.initialize()
        sampler_points_before = sampler.get_points().shape[0]

        model = MLP(3, 3, hidden_dim=16, n_layers=2)
        physics = NavierStokesPDE(nu=0.01)
        sampler.update(model, physics)

        sampler_points_after = sampler.get_points().shape[0]
        self.assertEqual(
            sampler_points_after,
            n,
            f"RAD should maintain {n} points, got {sampler_points_after}",
        )


    def test_sample_boundary_cycling(self):
        """Test sample_boundary cycles sequentially through left, right, bottom, top."""
        sampler = UniformSampler(self.domain)
        walls = []
        for _ in range(8):
            pts, wall = sampler.sample_boundary(10)
            walls.append(wall)
            self.assertEqual(pts.shape, (10, 3))
        self.assertEqual(
            walls,
            ["left", "right", "bottom", "top", "left", "right", "bottom", "top"],
        )

    def test_sample_initial(self):
        """Test initial condition sampling has t=t_min."""
        sampler = UniformSampler(self.domain)
        ic_pts = sampler.sample_initial(50)
        self.assertEqual(ic_pts.shape, (50, 3))
        self.assertTrue(torch.allclose(ic_pts[:, 2], torch.tensor(0.0)))

    def test_rar_sampler_workflow(self):
        """RAR should expand active collocation count by n_add after update."""
        from src.physics import NavierStokesPDE
        from src.models import MLP

        n_initial = 100
        n_add = 25
        sampler = RARSampler(
            self.domain,
            n_initial=n_initial,
            n_add=n_add,
            n_candidate=300,
            resample_every=10,
            eval_batch_size=100,
        )
        sampler.initialize()
        self.assertEqual(sampler.get_points().shape[0], n_initial)
        self.assertFalse(sampler.should_update(5))
        self.assertTrue(sampler.should_update(10))

        model = MLP(3, 3, hidden_dim=16, n_layers=2)
        physics = NavierStokesPDE(nu=0.01)
        sampler.update(model, physics)

        self.assertEqual(sampler.get_points().shape[0], n_initial + n_add)
        self.assertEqual(sampler.points.shape[0], n_initial + n_add)

    def test_build_sampler_factory(self):
        """Test build_sampler factory constructs all sampler types."""
        from src.sampling import build_sampler

        s_u = build_sampler({"strategy": "uniform"}, self.domain)
        self.assertIsInstance(s_u, UniformSampler)

        s_lhs = build_sampler({"strategy": "lhs"}, self.domain)
        self.assertIsInstance(s_lhs, LHSSampler)

        s_rar = build_sampler({"strategy": "rar", "n_collocation": 100, "n_add": 20}, self.domain)
        self.assertIsInstance(s_rar, RARSampler)
        self.assertEqual(s_rar.n_initial, 100)
        self.assertEqual(s_rar.n_add, 20)

        s_rad = build_sampler(
            {"strategy": "rad", "n_collocation": 150, "rad_beta": 2.0, "rad_c": 1e-4},
            self.domain,
        )
        self.assertIsInstance(s_rad, RADSampler)
        self.assertEqual(s_rad.n_collocation, 150)
        self.assertEqual(s_rad.beta, 2.0)
        self.assertEqual(s_rad.c, 1e-4)

        with self.assertRaises(ValueError):
            build_sampler({"strategy": "unknown_strategy"}, self.domain)


if __name__ == "__main__":
    unittest.main()

