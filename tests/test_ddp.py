import unittest
import torch


class TestDDPAvailability(unittest.TestCase):

    def test_cuda_not_required_for_cpu_training(self):
        """Training should work on CPU without CUDA."""
        from src.models import MLP
        from src.physics import NavierStokesPDE

        model = MLP(3, 3, hidden_dim=16, n_layers=2)
        physics = NavierStokesPDE(nu=0.01)

        pts = torch.rand(20, 3, requires_grad=True)
        with torch.enable_grad():
            loss = physics.residual(model, pts)
        self.assertIsInstance(loss.item(), float)

    def test_ddp_imports(self):
        """DDP imports should succeed even without CUDA."""
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP

        self.assertTrue(True)  # just test imports

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_single_gpu_forward(self):
        """Test forward pass on GPU if available."""
        from src.models import FourierFeatureNet
        from src.physics import NavierStokesPDE

        device = torch.device("cuda:0")
        model = FourierFeatureNet(
            3, 3, n_fourier=32, sigma=5.0, hidden_dim=64, n_layers=4
        ).to(device)
        physics = NavierStokesPDE(nu=0.01)

        pts = torch.rand(100, 3, device=device)
        with torch.enable_grad():
            loss = physics.residual(model, pts)
        self.assertIsInstance(loss.item(), float)


if __name__ == "__main__":
    unittest.main()
