"""
Adaptive sampling strategies for Physics-Informed Neural Networks.

Implements:
  1. RARSampler (Residual-based Adaptive Refinement):
     Grows the collocation set by adding points with highest PDE residuals.
  2. RADSampler (Residual-based Adaptive Distribution):
     Fixed budget resampling proportional to |residual|^beta + c.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..physics.base_pde import BasePDE
from .uniform import UniformSampler


class RARSampler:
    """
    Residual-based Adaptive Refinement (RAR) sampler.

    Iteratively expands the active collocation point set by finding candidate
    locations where the PDE residual is highest and appending them to the active training set.
    """

    def __init__(
        self,
        domain: dict[str, list[float] | tuple[float, float]],
        n_initial: int = 10000,
        n_add: int = 1000,
        n_candidate: int = 50000,
        resample_every: int = 500,
        eval_batch_size: int = 5000,
    ) -> None:
        """
        Initialize RAR sampler.

        Args:
            domain: Spatial/temporal domain bounds dictionary.
            n_initial: Number of initial interior points.
            n_add: Number of top-residual points to add per update.
            n_candidate: Size of random candidate pool evaluated during refinement.
            resample_every: Interval of training steps between updates.
            eval_batch_size: Chunk size for candidate residual evaluation to avoid OOM.
        """
        self.domain = domain
        self.n_initial = int(n_initial)
        self.n_add = int(n_add)
        self.n_candidate = int(n_candidate)
        self.resample_every = int(resample_every)
        self.eval_batch_size = int(eval_batch_size)

        self._uniform_sampler = UniformSampler(domain)
        self._points: torch.Tensor | None = None

    def initialize(self, device: str | torch.device = "cpu") -> torch.Tensor:
        """
        Generate initial collocation points uniformly across the domain.

        Args:
            device: PyTorch device.

        Returns:
            Tensor of initial collocation points, shape [n_initial, d].
        """
        self._points = self._uniform_sampler.sample(self.n_initial, device=device)
        return self._points

    def get_points(self) -> torch.Tensor:
        """
        Return the current active collocation point set.

        If not yet initialized, generates initial uniform points on CPU.

        Returns:
            Tensor of active collocation points, shape [N, d].
        """
        if self._points is None:
            self.initialize()
        return self._points

    @property
    def points(self) -> torch.Tensor:
        """Active collocation points."""
        return self.get_points()

    @points.setter
    def points(self, value: torch.Tensor) -> None:
        """Set active collocation points."""
        self._points = value

    def set_points(self, points: torch.Tensor) -> None:
        """Set active collocation points."""
        self._points = points

    def should_update(self, step: int) -> bool:
        """
        Check if an adaptive update step should be triggered.

        Args:
            step: Current training step (iteration count).

        Returns:
            True if step > 0 and step is a multiple of resample_every.
        """
        return step > 0 and step % self.resample_every == 0

    def update(
        self,
        model: nn.Module,
        physics: BasePDE,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """
        Evaluate PDE residuals on candidate pool and add top-n_add points to active set.

        Args:
            model: Neural network model.
            physics: BasePDE instance providing residual_values(model, points).
            device: Target device for candidate generation and active points.

        Returns:
            Updated active collocation point tensor.
        """
        if self._points is None:
            self.initialize(device=device)

        # 1. Sample uniform candidate pool
        candidates = self._uniform_sampler.sample(self.n_candidate, device=device)

        # 2. Compute residual magnitude across candidate pool in batches
        res_mags: list[torch.Tensor] = []
        with torch.enable_grad():
            for i in range(0, len(candidates), self.eval_batch_size):
                cand_batch = candidates[i : i + self.eval_batch_size].detach().requires_grad_(True)
                res_dict = physics.residual_values(model, cand_batch)
                batch_mag = torch.zeros(
                    cand_batch.shape[0], dtype=cand_batch.dtype, device=cand_batch.device
                )
                for res_tensor in res_dict.values():
                    batch_mag = batch_mag + res_tensor.detach().squeeze(-1).abs()
                res_mags.append(batch_mag)

        res_mag = torch.cat(res_mags)
        res_mag = torch.nan_to_num(res_mag, nan=0.0, posinf=0.0, neginf=0.0)

        # 3. Select top n_add points with largest PDE residual
        k = min(self.n_add, len(candidates))
        top_indices = torch.topk(res_mag, k=k).indices
        new_points = candidates[top_indices].detach()

        # 4. Append to active set
        if self._points is None:
            self._points = new_points
        else:
            self._points = torch.cat([self._points.to(device), new_points], dim=0)

        return self._points


class RADSampler:
    """
    Residual-based Adaptive Distribution (RAD) sampler.

    Maintains a fixed collocation budget by resampling points according to a
    probability density proportional to |R(x)|^beta + c.
    """

    def __init__(
        self,
        domain: dict[str, list[float] | tuple[float, float]],
        n_collocation: int = 10000,
        n_candidate: int = 50000,
        beta: float = 1.0,
        c: float = 1e-3,
        resample_every: int = 500,
        eval_batch_size: int = 5000,
    ) -> None:
        """
        Initialize RAD sampler.

        Args:
            domain: Spatial/temporal domain bounds dictionary.
            n_collocation: Fixed number of active collocation points.
            n_candidate: Size of candidate pool for distribution construction.
            beta: Exponent applied to residual magnitude p(x) ~ |R(x)|^beta + c.
            c: Constant floor to ensure non-zero sampling probability everywhere.
            resample_every: Interval of training steps between resamplings.
            eval_batch_size: Chunk size for candidate residual evaluation.
        """
        self.domain = domain
        self.n_collocation = int(n_collocation)
        self.n_candidate = int(n_candidate)
        self.beta = float(beta)
        self.c = float(c)
        self.resample_every = int(resample_every)
        self.eval_batch_size = int(eval_batch_size)

        self._uniform_sampler = UniformSampler(domain)
        self._points: torch.Tensor | None = None

    def initialize(self, device: str | torch.device = "cpu") -> torch.Tensor:
        """
        Generate initial collocation points uniformly across the domain.

        Args:
            device: PyTorch device.

        Returns:
            Tensor of initial collocation points, shape [n_collocation, d].
        """
        self._points = self._uniform_sampler.sample(self.n_collocation, device=device)
        return self._points

    def get_points(self) -> torch.Tensor:
        """
        Return the current active collocation point set.

        If not yet initialized, generates initial uniform points on CPU.

        Returns:
            Tensor of active collocation points, shape [n_collocation, d].
        """
        if self._points is None:
            self.initialize()
        return self._points

    @property
    def points(self) -> torch.Tensor:
        """Active collocation points."""
        return self.get_points()

    @points.setter
    def points(self, value: torch.Tensor) -> None:
        """Set active collocation points."""
        self._points = value

    def set_points(self, points: torch.Tensor) -> None:
        """Set active collocation points."""
        self._points = points

    def should_update(self, step: int) -> bool:
        """
        Check if a resampling step should be performed.

        Args:
            step: Current training step (iteration count).

        Returns:
            True if step > 0 and step is a multiple of resample_every.
        """
        return step > 0 and step % self.resample_every == 0

    def update(
        self,
        model: nn.Module,
        physics: BasePDE,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """
        Resample collocation points from distribution proportional to |R(x)|^beta + c.

        1. Sample n_candidate candidate points uniformly.
        2. Compute residual magnitude |R| across all candidates.
        3. Form normalized probability distribution p ~ |R|^beta + c.
        4. Resample n_collocation points using multinomial sampling.

        Args:
            model: Neural network model.
            physics: BasePDE instance providing residual_values(model, points).
            device: Target device for candidate generation and active points.

        Returns:
            Resampled active collocation point tensor, shape [n_collocation, d].
        """
        # 1. Sample uniform candidate pool
        candidates = self._uniform_sampler.sample(self.n_candidate, device=device)

        # 2. Compute residual magnitude across candidate pool in batches
        res_mags: list[torch.Tensor] = []
        with torch.enable_grad():
            for i in range(0, len(candidates), self.eval_batch_size):
                cand_batch = candidates[i : i + self.eval_batch_size].detach().requires_grad_(True)
                res_dict = physics.residual_values(model, cand_batch)
                batch_mag = torch.zeros(
                    cand_batch.shape[0], dtype=cand_batch.dtype, device=cand_batch.device
                )
                for res_tensor in res_dict.values():
                    batch_mag = batch_mag + res_tensor.detach().squeeze(-1).abs()
                res_mags.append(batch_mag)

        res_mag = torch.cat(res_mags)
        res_mag = torch.nan_to_num(res_mag, nan=0.0, posinf=1e6, neginf=0.0)

        # 3. Build probability distribution p proportional to |R|^beta + c
        weights = (res_mag**self.beta) + self.c
        weights = torch.nan_to_num(weights, nan=self.c, posinf=1e6, neginf=self.c)
        total_weight = torch.sum(weights)

        if total_weight <= 0 or torch.isnan(total_weight):
            probs = torch.ones_like(weights) / len(weights)
        else:
            probs = weights / total_weight

        # 4. Multinomial resampling
        indices = torch.multinomial(probs, num_samples=self.n_collocation, replacement=True)
        self._points = candidates[indices].detach()

        return self._points
