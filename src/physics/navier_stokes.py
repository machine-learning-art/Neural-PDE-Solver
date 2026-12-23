"""
2D incompressible Navier-Stokes PDE implementation for PINNs.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .base_pde import BasePDE


class NavierStokesPDE(BasePDE):
    """
    2D incompressible Navier-Stokes equations for PINN solvers.

    Governing equations:
      Continuity:
        u_x + v_y = 0
      X-Momentum:
        u_t + u * u_x + v * u_y + (1 / rho) * p_x - nu * (u_xx + u_yy) = 0
      Y-Momentum:
        v_t + u * v_x + v * v_y + (1 / rho) * p_y - nu * (v_xx + v_yy) = 0

    Coordinates:
      - 2D steady-state: [x, y], shape [N, 2]
      - 2D time-dependent: [x, y, t], shape [N, 3]

    Network output:
      - [u, v, p] representing horizontal velocity, vertical velocity, and pressure.
    """

    def __init__(self, nu: float = 0.01, rho: float = 1.0) -> None:
        """
        Initialize the 2D Navier-Stokes PDE system.

        Args:
            nu: Kinematic viscosity of the fluid.
            rho: Fluid density.
        """
        super().__init__()
        self.nu = float(nu)
        self.rho = float(rho)
        self.reference_point: torch.Tensor | None = None
        self.p_ref: float = 0.0

    def set_pressure_reference(self, point: torch.Tensor, p_ref: float = 0.0) -> None:
        """
        Set a reference coordinate and pressure value for pressure pinning.

        Because incompressible Navier-Stokes equations determine pressure only
        up to an arbitrary additive constant, specifying a reference value at
        a reference location removes the gauge freedom.

        Args:
            point: Tensor of coordinates for the reference point, shape [d] or [1, d].
            p_ref: Desired pressure value at reference point (default: 0.0).
        """
        if point.ndim == 1:
            point = point.unsqueeze(0)
        self.reference_point = point.detach().clone()
        self.p_ref = float(p_ref)

    def _compute_residuals_raw(
        self, model: nn.Module, points: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """
        Evaluate Navier-Stokes residuals at points without hardware fallback wrapper.

        Args:
            model: Neural network mapping [x, y] or [x, y, t] to [u, v, p].
            points: Collocation points tensor of shape [N, 2] or [N, 3].

        Returns:
            Dictionary with keys 'continuity', 'momentum_x', 'momentum_y'
            containing tensors of shape [N, 1].
        """
        if points.shape[0] == 0:
            zeros = torch.empty((0, 1), dtype=points.dtype, device=points.device)
            return {"continuity": zeros, "momentum_x": zeros, "momentum_y": zeros}

        dim = points.shape[1]
        if dim not in (2, 3):
            raise ValueError(
                f"Expected points to have 2 or 3 coordinates, got shape {points.shape}"
            )

        points_r = (
            points
            if points.requires_grad
            else points.clone().detach().requires_grad_(True)
        )
        out = model(points_r)
        if out.shape[1] < 3:
            raise ValueError(
                f"Model output must have at least 3 channels [u, v, p], got {out.shape[1]}"
            )

        u = out[:, 0:1]
        v = out[:, 1:2]
        p = out[:, 2:3]

        def grad_wrt(field: torch.Tensor, pts: torch.Tensor, idx: int) -> torch.Tensor:
            if not field.requires_grad or not pts.requires_grad:
                return torch.zeros((pts.shape[0], 1), dtype=field.dtype, device=field.device)
            g = torch.autograd.grad(
                field,
                pts,
                grad_outputs=torch.ones_like(field),
                create_graph=True,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if g is None:
                return torch.zeros((pts.shape[0], 1), dtype=field.dtype, device=field.device)
            return g[:, idx : idx + 1]

        # First-order spatial derivatives
        u_x = grad_wrt(u, points_r, 0)
        u_y = grad_wrt(u, points_r, 1)

        v_x = grad_wrt(v, points_r, 0)
        v_y = grad_wrt(v, points_r, 1)

        p_x = grad_wrt(p, points_r, 0)
        p_y = grad_wrt(p, points_r, 1)

        # Time derivatives
        if dim == 3:
            u_t = grad_wrt(u, points_r, 2)
            v_t = grad_wrt(v, points_r, 2)
        else:
            u_t = torch.zeros_like(u)
            v_t = torch.zeros_like(v)

        # Second-order spatial derivatives (viscous diffusion)
        u_xx = grad_wrt(u_x, points_r, 0)
        u_yy = grad_wrt(u_y, points_r, 1)

        v_xx = grad_wrt(v_x, points_r, 0)
        v_yy = grad_wrt(v_y, points_r, 1)

        # Governing PDE residuals
        r_continuity = u_x + v_y
        r_momentum_x = (
            u_t
            + u * u_x
            + v * u_y
            + (1.0 / self.rho) * p_x
            - self.nu * (u_xx + u_yy)
        )
        r_momentum_y = (
            v_t
            + u * v_x
            + v * v_y
            + (1.0 / self.rho) * p_y
            - self.nu * (v_xx + v_yy)
        )

        return {
            "continuity": r_continuity,
            "momentum_x": r_momentum_x,
            "momentum_y": r_momentum_y,
        }

    def residual_values(
        self, model: nn.Module, points: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """
        Compute individual PDE residual components at collocation points.

        Args:
            model: Neural network mapping coordinates to [u, v, p].
            points: Tensor of shape [N, 2] (x, y) or [N, 3] (x, y, t).

        Returns:
            Dictionary with keys 'continuity', 'momentum_x', 'momentum_y'
            containing unsquared residual tensors of shape [N, 1].
        """
        device = points.device
        if device.type == "mps":
            try:
                return self._compute_residuals_raw(model, points)
            except (RuntimeError, NotImplementedError):
                # Fallback to CPU execution on MPS autograd limitations
                model_device = (
                    next(model.parameters()).device
                    if any(model.parameters())
                    else device
                )
                points_cpu = points.detach().cpu().requires_grad_(True)
                model_cpu = model.to("cpu")
                try:
                    res_cpu = self._compute_residuals_raw(model_cpu, points_cpu)
                finally:
                    model.to(model_device)
                return {k: v.to(device) for k, v in res_cpu.items()}

        return self._compute_residuals_raw(model, points)

    def residual(self, model: nn.Module, points: torch.Tensor) -> torch.Tensor:
        """
        Compute the scalar mean-squared PDE residual loss.

        Args:
            model: Neural network mapping coordinates to [u, v, p].
            points: Tensor of shape [N, 2] or [N, 3].

        Returns:
            Scalar loss = mean(continuity^2) + mean(momentum_x^2) + mean(momentum_y^2).
        """
        if points.shape[0] == 0:
            return torch.tensor(0.0, device=points.device)

        device = points.device
        if device.type == "mps":
            try:
                res = self._compute_residuals_raw(model, points)
                return (
                    torch.mean(res["continuity"] ** 2)
                    + torch.mean(res["momentum_x"] ** 2)
                    + torch.mean(res["momentum_y"] ** 2)
                )
            except (RuntimeError, NotImplementedError):
                # Fallback path for MPS second-order autograd limitations
                model_device = (
                    next(model.parameters()).device
                    if any(model.parameters())
                    else device
                )
                points_cpu = points.detach().cpu().requires_grad_(True)
                model_cpu = model.to("cpu")
                try:
                    res = self._compute_residuals_raw(model_cpu, points_cpu)
                    loss = (
                        torch.mean(res["continuity"] ** 2)
                        + torch.mean(res["momentum_x"] ** 2)
                        + torch.mean(res["momentum_y"] ** 2)
                    )
                finally:
                    model.to(model_device)
                return loss.to(device)

        res = self._compute_residuals_raw(model, points)
        return (
            torch.mean(res["continuity"] ** 2)
            + torch.mean(res["momentum_x"] ** 2)
            + torch.mean(res["momentum_y"] ** 2)
        )

    def boundary_loss(
        self,
        model: nn.Module,
        bc_points: torch.Tensor,
        bc_values: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute boundary condition loss for velocity fields and optional pressure pinning.

        Args:
            model: Neural network model predicting [u, v, p].
            bc_points: Boundary coordinates, shape [N, d].
            bc_values: Target boundary values for velocity [u_bc, v_bc] (shape [N, 2])
                or [u_bc, v_bc, p_bc] (shape [N, 3]).

        Returns:
            Scalar MSE boundary loss, including pressure reference penalty if set.
        """
        loss = torch.tensor(0.0, device=bc_points.device)
        if bc_points.shape[0] > 0:
            pred = model(bc_points)
            num_bc_fields = bc_values.shape[1]
            loss = torch.mean((pred[:, :num_bc_fields] - bc_values) ** 2)

        if self.reference_point is not None:
            ref_pt = self.reference_point.to(
                device=bc_points.device, dtype=bc_points.dtype
            )
            if ref_pt.ndim == 1:
                ref_pt = ref_pt.unsqueeze(0)
            p_pred_ref = model(ref_pt)[:, 2:3]
            loss = loss + torch.mean((p_pred_ref - self.p_ref) ** 2)

        return loss

    def initial_loss(
        self,
        model: nn.Module,
        ic_points: torch.Tensor,
        ic_values: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute initial condition loss.

        Args:
            model: Neural network model predicting [u, v, p].
            ic_points: Initial coordinates at t = t_0, shape [N, d].
            ic_values: Target initial values, shape [N, 3] for [u0, v0, p0]
                or [N, 2] for [u0, v0].

        Returns:
            Scalar MSE loss between model predictions and initial values.
        """
        if ic_points.shape[0] == 0:
            return torch.tensor(0.0, device=ic_points.device)
        pred = model(ic_points)
        num_ic_fields = ic_values.shape[1]
        return torch.mean((pred[:, :num_ic_fields] - ic_values) ** 2)

    @staticmethod
    def poiseuille_solution(
        x: float | np.ndarray,
        y: float | np.ndarray,
        nu: float,
        dp_dx: float = -2.0,
        H: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute analytical solution for 2D steady Poiseuille channel flow.

        The channel occupies -H <= y <= H.
        Governing profile:
          u(y) = (dp_dx / (2 * nu)) * (y^2 - H^2)
          v = 0
          p(x) = dp_dx * x

        Args:
            x: Coordinate x (float or array-like).
            y: Coordinate y (float or array-like).
            nu: Kinematic viscosity.
            dp_dx: Imposed constant pressure gradient (default: -2.0).
            H: Half-channel height (default: 1.0).

        Returns:
            Tuple of (u, v, p) numpy arrays broadcast to common shape.
        """
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if x_arr.ndim == 1 and y_arr.ndim == 1 and x_arr.shape != y_arr.shape:
            x_arr, y_arr = np.meshgrid(x_arr, y_arr, indexing="ij")
        else:
            x_arr, y_arr = np.broadcast_arrays(x_arr, y_arr)

        u = (float(dp_dx) / (2.0 * float(nu))) * (y_arr**2 - float(H) ** 2)
        v = np.zeros_like(u)
        p = float(dp_dx) * x_arr
        return u, v, p

    @staticmethod
    def taylor_green_solution(
        x: float | np.ndarray,
        y: float | np.ndarray,
        t: float | np.ndarray,
        nu: float = 0.01,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute analytical solution for 2D decaying Taylor-Green vortex.

        Exact solution to 2D incompressible Navier-Stokes with rho = 1.0:
          u(x, y, t) = -cos(x) * sin(y) * exp(-2 * nu * t)
          v(x, y, t) =  sin(x) * cos(y) * exp(-2 * nu * t)
          p(x, y, t) = -0.25 * (cos(2*x) + cos(2*y)) * exp(-4 * nu * t)

        Args:
            x: Coordinate x (float or array-like).
            y: Coordinate y (float or array-like).
            t: Time coordinate t (float or array-like).
            nu: Kinematic viscosity (default: 0.01).

        Returns:
            Tuple of (u, v, p) numpy arrays broadcast to common shape.
        """
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        t_arr = np.asarray(t, dtype=np.float64)
        if (
            x_arr.ndim == 1
            and y_arr.ndim == 1
            and t_arr.ndim == 1
            and not (x_arr.shape == y_arr.shape == t_arr.shape)
        ):
            x_arr, y_arr, t_arr = np.meshgrid(x_arr, y_arr, t_arr, indexing="ij")
        else:
            x_arr, y_arr, t_arr = np.broadcast_arrays(x_arr, y_arr, t_arr)

        decay = np.exp(-2.0 * float(nu) * t_arr)
        u = -np.cos(x_arr) * np.sin(y_arr) * decay
        v = np.sin(x_arr) * np.cos(y_arr) * decay
        p = -0.25 * (np.cos(2.0 * x_arr) + np.cos(2.0 * y_arr)) * (decay**2)
        return u, v, p
