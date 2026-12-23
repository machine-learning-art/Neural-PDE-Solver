import unittest
import torch
import numpy as np


class TestNavierStokesResiduals(unittest.TestCase):

    def test_poiseuille_residual_is_zero(self):
        """
        Poiseuille flow is an exact solution to NS.
        A network that perfectly represents the Poiseuille solution
        should give near-zero residuals.
        Use Method of Manufactured Solutions (MMS):
        create a model that directly returns Poiseuille values.
        """
        from src.physics.navier_stokes import NavierStokesPDE

        nu = 0.1
        dp_dx = -2.0
        H = 1.0
        physics = NavierStokesPDE(nu=nu, rho=1.0)

        # Create a model that exactly computes Poiseuille: u = (dp_dx/(2*nu))*(y^2 - H^2)
        class PoiseuilleMockModel(torch.nn.Module):
            def forward(self, x):
                # x: [N, 3] -> (x, y, t)
                y = x[:, 1:2]
                u = (dp_dx / (2 * nu)) * (y**2 - H**2)
                v = torch.zeros_like(u)
                p = dp_dx * x[:, 0:1]
                return torch.cat([u, v, p], dim=1)

        model = PoiseuilleMockModel()

        # Sample interior points
        N = 200
        pts = torch.rand(N, 3)  # x in [0,1], y in [0,1], t in [0,1]
        pts[:, 1] = pts[:, 1] * 2 - 1  # y in [-1, 1]

        with torch.enable_grad():
            loss = physics.residual(model, pts)

        self.assertLess(
            loss.item(),
            1e-5,
            f"Poiseuille residual should be ~0, got {loss.item()}",
        )

    def test_taylor_green_residual(self):
        """Taylor-Green vortex should satisfy NS with known nu."""
        from src.physics.navier_stokes import NavierStokesPDE
        import math

        nu = 0.01
        physics = NavierStokesPDE(nu=nu, rho=1.0)

        class TaylorGreenMockModel(torch.nn.Module):
            def __init__(self, nu):
                super().__init__()
                self.nu = nu

            def forward(self, pts):
                x = pts[:, 0:1]
                y = pts[:, 1:2]
                t = pts[:, 2:3]
                F = torch.exp(-2 * self.nu * t)
                u = torch.cos(x) * torch.sin(y) * F
                v = -torch.sin(x) * torch.cos(y) * F
                p = -(torch.cos(2 * x) + torch.cos(2 * y)) * F**2 / 4
                return torch.cat([u, v, p], dim=1)

        model = TaylorGreenMockModel(nu)

        pts = torch.rand(100, 3) * (2 * math.pi)  # [0, 2pi]^3
        pts[:, 2] = pts[:, 2] * 0.1  # small t

        with torch.enable_grad():
            loss = physics.residual(model, pts)

        self.assertLess(
            loss.item(),
            1e-5,
            f"Taylor-Green residual should be ~0, got {loss.item()}",
        )

    def test_boundary_loss_no_slip(self):
        """Test boundary loss on zero BC."""
        from src.physics.navier_stokes import NavierStokesPDE
        from src.models import MLP

        physics = NavierStokesPDE(nu=0.01)
        model = MLP(3, 3, hidden_dim=32, n_layers=3)

        bc_pts = torch.zeros(50, 3)  # all at x=0, y=0, t=0
        bc_vals = torch.zeros(50, 2)  # u=0, v=0

        loss = physics.boundary_loss(model, bc_pts, bc_vals)
        self.assertIsInstance(loss.item(), float)
        self.assertGreaterEqual(loss.item(), 0.0)


    def test_safe_grad(self):
        """Test safe_grad with requires_grad=False and higher-order derivatives."""
        from src.physics.base_pde import safe_grad

        x_no_grad = torch.tensor([[1.0, 2.0]], requires_grad=False)
        self.assertTrue(torch.equal(safe_grad(x_no_grad * 2, x_no_grad), torch.zeros_like(x_no_grad)))

        x = torch.tensor([[3.0]], requires_grad=True)
        y = x**3
        dy_dx = safe_grad(y, x, create_graph=True)
        self.assertTrue(torch.allclose(dy_dx, torch.tensor([[27.0]])))
        d2y_dx2 = safe_grad(dy_dx, x, create_graph=True)
        self.assertTrue(torch.allclose(d2y_dx2, torch.tensor([[18.0]])))

    def test_residual_values_dict(self):
        """Test residual_values returns dictionary of individual residual components."""
        from src.physics.navier_stokes import NavierStokesPDE

        physics = NavierStokesPDE(nu=0.01)

        class DummyModel(torch.nn.Module):
            def forward(self, pts):
                return torch.zeros(pts.shape[0], 3)

        model = DummyModel()
        pts = torch.rand(20, 2)
        res_dict = physics.residual_values(model, pts)
        self.assertIn("continuity", res_dict)
        self.assertIn("momentum_x", res_dict)
        self.assertIn("momentum_y", res_dict)
        self.assertEqual(res_dict["continuity"].shape, (20, 1))

    def test_pressure_reference(self):
        """Test setting pressure reference point and its contribution to boundary loss."""
        from src.physics.navier_stokes import NavierStokesPDE

        physics = NavierStokesPDE(nu=0.01)
        physics.set_pressure_reference(torch.tensor([0.0, 0.0]), p_ref=0.0)

        class ConstantModel(torch.nn.Module):
            def forward(self, pts):
                # Returns u=0, v=0, p=2.0
                return torch.cat(
                    [
                        torch.zeros(pts.shape[0], 2),
                        torch.full((pts.shape[0], 1), 2.0),
                    ],
                    dim=1,
                )

        model = ConstantModel()
        bc_pts = torch.zeros(10, 2)
        bc_vals = torch.zeros(10, 2)
        loss = physics.boundary_loss(model, bc_pts, bc_vals)
        # Pressure penalty is (2.0 - 0.0)^2 = 4.0, bc loss is 0.0
        self.assertAlmostEqual(loss.item(), 4.0, places=4)

    def test_initial_and_data_loss(self):
        """Test initial condition loss and data loss."""
        from src.physics.navier_stokes import NavierStokesPDE

        physics = NavierStokesPDE(nu=0.01)

        class SimpleModel(torch.nn.Module):
            def forward(self, pts):
                return pts[:, :3]

        model = SimpleModel()
        ic_pts = torch.tensor([[1.0, 2.0, 3.0]])
        ic_vals = torch.tensor([[1.0, 2.0, 3.0]])
        self.assertAlmostEqual(physics.initial_loss(model, ic_pts, ic_vals).item(), 0.0)

        data_pts = torch.tensor([[1.0, 2.0, 3.0]])
        data_vals = torch.tensor([[2.0, 2.0, 3.0]])
        self.assertAlmostEqual(physics.data_loss(model, data_pts, data_vals).item(), 1.0)

    def test_analytical_solutions_static(self):
        """Test static poiseuille_solution and taylor_green_solution."""
        from src.physics.navier_stokes import NavierStokesPDE

        u, v, p = NavierStokesPDE.poiseuille_solution(x=0.5, y=0.0, nu=0.02, dp_dx=-2.0, H=1.0)
        self.assertAlmostEqual(float(u), 50.0)
        self.assertAlmostEqual(float(v), 0.0)
        self.assertAlmostEqual(float(p), -1.0)

        u_tg, v_tg, p_tg = NavierStokesPDE.taylor_green_solution(x=0.0, y=0.0, t=0.0, nu=0.01)
        self.assertAlmostEqual(float(u_tg), 0.0)
        self.assertAlmostEqual(float(v_tg), 0.0)
        self.assertAlmostEqual(float(p_tg), -0.5)


if __name__ == "__main__":
    unittest.main()

