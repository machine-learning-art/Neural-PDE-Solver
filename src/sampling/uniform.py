"""
Uniform and Latin Hypercube sampling strategies for PINNs.
"""

from __future__ import annotations

import numpy as np
import torch


class UniformSampler:
    """
    Uniform random sampler over spatial and spatio-temporal rectangular domains.

    Supports 2D steady-state domains:
      {'x': [xmin, xmax], 'y': [ymin, ymax]}
    and 2D time-dependent domains:
      {'x': [xmin, xmax], 'y': [ymin, ymax], 't': [tmin, tmax]}
    """

    def __init__(self, domain: dict[str, list[float] | tuple[float, float]]) -> None:
        """
        Initialize the uniform sampler with domain bounds.

        Args:
            domain: Dictionary mapping coordinate names ('x', 'y', optional 't')
                to [min_val, max_val].
        """
        if "x" not in domain or "y" not in domain:
            raise ValueError("Domain must specify at least 'x' and 'y' bounds.")

        # Canonical ordering: x, y, then t (if present), followed by any others
        standard_keys = [k for k in ["x", "y", "t"] if k in domain]
        extra_keys = [k for k in domain if k not in standard_keys]
        self.keys = standard_keys + extra_keys
        self.dim = len(self.keys)

        self.bounds = {
            k: (float(domain[k][0]), float(domain[k][1])) for k in self.keys
        }
        self.domain = {k: [self.bounds[k][0], self.bounds[k][1]] for k in self.keys}

        self._wall_names = ["left", "right", "bottom", "top"]
        self._wall_idx = 0

    def sample(self, n: int, device: str | torch.device = "cpu") -> torch.Tensor:
        """
        Sample n points uniformly distributed across the domain interior.

        Args:
            n: Number of interior collocation points to sample.
            device: PyTorch device to allocate the output tensor on.

        Returns:
            Tensor of shape [n, d] where d is domain dimensionality (2 or 3).
        """
        if n <= 0:
            return torch.empty((0, self.dim), dtype=torch.float32, device=device)

        pts = torch.empty((n, self.dim), dtype=torch.float32, device=device)
        for i, key in enumerate(self.keys):
            low, high = self.bounds[key]
            pts[:, i] = low + (high - low) * torch.rand(n, device=device)
        return pts

    def _sample_wall(
        self, wall_name: str, n: int, device: str | torch.device = "cpu"
    ) -> torch.Tensor:
        """
        Sample n points on a specific named rectangular boundary wall.

        Args:
            wall_name: One of 'left', 'right', 'bottom', 'top'.
            n: Number of boundary points to sample.
            device: PyTorch device.

        Returns:
            Tensor of shape [n, d] on the specified boundary.
        """
        if n <= 0:
            return torch.empty((0, self.dim), dtype=torch.float32, device=device)

        xmin, xmax = self.bounds["x"]
        ymin, ymax = self.bounds["y"]

        if wall_name == "left":
            x_vals = torch.full((n,), xmin, dtype=torch.float32, device=device)
            y_vals = ymin + (ymax - ymin) * torch.rand(n, device=device)
        elif wall_name == "right":
            x_vals = torch.full((n,), xmax, dtype=torch.float32, device=device)
            y_vals = ymin + (ymax - ymin) * torch.rand(n, device=device)
        elif wall_name == "bottom":
            x_vals = xmin + (xmax - xmin) * torch.rand(n, device=device)
            y_vals = torch.full((n,), ymin, dtype=torch.float32, device=device)
        elif wall_name == "top":
            x_vals = xmin + (xmax - xmin) * torch.rand(n, device=device)
            y_vals = torch.full((n,), ymax, dtype=torch.float32, device=device)
        else:
            raise ValueError(
                f"Unknown wall '{wall_name}'. Expected one of {self._wall_names}"
            )

        cols = [x_vals, y_vals]
        for key in self.keys[2:]:
            low, high = self.bounds[key]
            val = low + (high - low) * torch.rand(n, device=device)
            cols.append(val)

        return torch.stack(cols, dim=1)

    def sample_boundary(
        self, n: int, device: str | torch.device = "cpu"
    ) -> tuple[torch.Tensor, str]:
        """
        Sample n points on one of the 4 rectangular domain walls, cycling sequentially.

        Sequential order: 'left' -> 'right' -> 'bottom' -> 'top' -> repeat.

        Args:
            n: Number of boundary points to sample.
            device: PyTorch device.

        Returns:
            Tuple of (points, wall_name) where points has shape [n, d].
        """
        wall_name = self._wall_names[self._wall_idx % len(self._wall_names)]
        self._wall_idx += 1
        points = self._sample_wall(wall_name, n, device=device)
        return points, wall_name

    def sample_all_boundaries(
        self, n_per_wall: int, device: str | torch.device = "cpu"
    ) -> dict[str, torch.Tensor]:
        """
        Sample points on all 4 rectangular domain boundaries simultaneously.

        Args:
            n_per_wall: Number of points to sample per wall.
            device: PyTorch device.

        Returns:
            Dictionary with keys 'left', 'right', 'bottom', 'top', each containing
            a tensor of shape [n_per_wall, d].
        """
        return {
            wall: self._sample_wall(wall, n_per_wall, device=device)
            for wall in self._wall_names
        }

    def sample_initial(
        self, n: int, device: str | torch.device = "cpu"
    ) -> torch.Tensor:
        """
        Sample n points at initial time t = t_min.

        Args:
            n: Number of initial points to sample.
            device: PyTorch device.

        Returns:
            Tensor of shape [n, d] where coordinate t is set to t_min.
        """
        if n <= 0:
            return torch.empty((0, self.dim), dtype=torch.float32, device=device)

        xmin, xmax = self.bounds["x"]
        ymin, ymax = self.bounds["y"]
        x_vals = xmin + (xmax - xmin) * torch.rand(n, device=device)
        y_vals = ymin + (ymax - ymin) * torch.rand(n, device=device)

        cols = [x_vals, y_vals]
        if "t" in self.bounds:
            tmin = self.bounds["t"][0]
            t_vals = torch.full((n,), tmin, dtype=torch.float32, device=device)
            cols.append(t_vals)

        for key in self.keys[3:]:
            low, high = self.bounds[key]
            cols.append(low + (high - low) * torch.rand(n, device=device))

        return torch.stack(cols, dim=1)


class LHSSampler(UniformSampler):
    """
    Latin Hypercube Sampling (LHS) for interior collocation points.

    Uses scipy.stats.qmc.LatinHypercube to generate stratified quasi-random
    points across the domain bounds. Falls back gracefully to uniform sampling
    if scipy is unavailable.
    """

    def __init__(self, domain: dict[str, list[float] | tuple[float, float]]) -> None:
        """
        Initialize Latin Hypercube sampler with domain bounds.

        Args:
            domain: Dictionary mapping coordinate names to [min_val, max_val].
        """
        super().__init__(domain)

    def sample(self, n: int, device: str | torch.device = "cpu") -> torch.Tensor:
        """
        Sample n points using Latin Hypercube Sampling scaled to domain bounds.

        Args:
            n: Number of collocation points.
            device: PyTorch device.

        Returns:
            Tensor of shape [n, d].
        """
        if n <= 0:
            return torch.empty((0, self.dim), dtype=torch.float32, device=device)

        try:
            from scipy.stats.qmc import LatinHypercube

            sampler = LatinHypercube(d=self.dim)
            unit_samples = sampler.random(n=n)
            pts_np = np.empty((n, self.dim), dtype=np.float32)
            for i, key in enumerate(self.keys):
                low, high = self.bounds[key]
                pts_np[:, i] = low + (high - low) * unit_samples[:, i]
            return torch.from_numpy(pts_np).to(device=device)
        except Exception:
            return super().sample(n, device=device)
