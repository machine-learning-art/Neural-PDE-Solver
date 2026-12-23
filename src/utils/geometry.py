"""
Domain geometry and configuration management for PINN simulations.

Provides:
- RectangularDomain: Spatial and spatio-temporal boundary/initial condition generator.
- load_config: JSON configuration parser supporting hierarchical inheritance (_base).
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import os
import json
import torch


class RectangularDomain:
    """
    Rectangular 2D (+ optional time dimension) domain for fluid dynamics PDEs.
    """

    def __init__(
        self,
        x_range: Union[List[float], Tuple[float, float]],
        y_range: Union[List[float], Tuple[float, float]],
        t_range: Optional[Union[List[float], Tuple[float, float]]] = None,
    ) -> None:
        """
        Initialize RectangularDomain.

        Args:
            x_range: Spatial bounds along x-axis [x_min, x_max].
            y_range: Spatial bounds along y-axis [y_min, y_max].
            t_range: Optional temporal bounds [t_min, t_max]. None for steady state.
        """
        self.x_range = [float(x_range[0]), float(x_range[1])]
        self.y_range = [float(y_range[0]), float(y_range[1])]
        self.t_range = [float(t_range[0]), float(t_range[1])] if t_range is not None else None
        self.dim = 3 if self.t_range is not None else 2

    def to_dict(self) -> Dict[str, List[float]]:
        """
        Export domain bounds to dictionary format.
        """
        d = {"x": list(self.x_range), "y": list(self.y_range)}
        if self.t_range is not None:
            d["t"] = list(self.t_range)
        return d

    def get_boundary_points(
        self,
        n_per_wall: int,
        device: Union[str, torch.device] = "cpu",
    ) -> Dict[str, torch.Tensor]:
        """
        Sample boundary coordinates along the 4 boundaries: left, right, bottom, top.

        Args:
            n_per_wall: Number of points per wall boundary.
            device: Target torch device.

        Returns:
            Dictionary with keys 'left', 'right', 'bottom', 'top' mapping to [N, dim] tensors.
        """
        boundaries = {}
        xmin, xmax = self.x_range
        ymin, ymax = self.y_range

        def sample_t():
            if self.t_range is not None:
                tmin, tmax = self.t_range
                return torch.empty(n_per_wall, 1, device=device).uniform_(tmin, tmax)
            return None

        # Left wall (x = xmin)
        x_left = torch.full((n_per_wall, 1), xmin, device=device)
        y_left = torch.empty(n_per_wall, 1, device=device).uniform_(ymin, ymax)
        t_left = sample_t()
        boundaries["left"] = torch.cat([x_left, y_left, t_left], dim=1) if t_left is not None else torch.cat([x_left, y_left], dim=1)

        # Right wall (x = xmax)
        x_right = torch.full((n_per_wall, 1), xmax, device=device)
        y_right = torch.empty(n_per_wall, 1, device=device).uniform_(ymin, ymax)
        t_right = sample_t()
        boundaries["right"] = torch.cat([x_right, y_right, t_right], dim=1) if t_right is not None else torch.cat([x_right, y_right], dim=1)

        # Bottom wall (y = ymin)
        x_bot = torch.empty(n_per_wall, 1, device=device).uniform_(xmin, xmax)
        y_bot = torch.full((n_per_wall, 1), ymin, device=device)
        t_bot = sample_t()
        boundaries["bottom"] = torch.cat([x_bot, y_bot, t_bot], dim=1) if t_bot is not None else torch.cat([x_bot, y_bot], dim=1)

        # Top wall (y = ymax)
        x_top = torch.empty(n_per_wall, 1, device=device).uniform_(xmin, xmax)
        y_top = torch.full((n_per_wall, 1), ymax, device=device)
        t_top = sample_t()
        boundaries["top"] = torch.cat([x_top, y_top, t_top], dim=1) if t_top is not None else torch.cat([x_top, y_top], dim=1)

        return boundaries

    def get_boundary_conditions_no_slip(
        self,
        boundary_points: Dict[str, torch.Tensor],
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Apply stationary no-slip boundary conditions (u=0, v=0) on all boundaries.

        Returns:
            Dictionary: {wall: {'points': tensor, 'values': tensor of zeros [N, 2]}}
        """
        bc = {}
        for wall, pts in boundary_points.items():
            vals = torch.zeros((pts.shape[0], 2), dtype=torch.float32, device=pts.device)
            bc[wall] = {"points": pts, "values": vals}
        return bc

    def get_boundary_conditions_lid_driven(
        self,
        boundary_points: Dict[str, torch.Tensor],
        lid_velocity: float = 1.0,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Apply lid-driven cavity boundary conditions:
        - Top wall: moving lid with u = lid_velocity, v = 0.
        - Left, right, bottom walls: stationary no-slip (u = 0, v = 0).

        Returns:
            Dictionary: {wall: {'points': tensor, 'values': tensor [N, 2]}}
        """
        bc = {}
        for wall, pts in boundary_points.items():
            vals = torch.zeros((pts.shape[0], 2), dtype=torch.float32, device=pts.device)
            if wall == "top":
                vals[:, 0] = float(lid_velocity)
            bc[wall] = {"points": pts, "values": vals}
        return bc

    def combine_boundary_conditions(
        self,
        bc_dict: Dict[str, Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """
        Merge per-wall boundary conditions into unified 'points' and 'values' tensors.

        Returns:
            Dict with 'points': [N_total, dim] and 'values': [N_total, 2].
        """
        pts_list = [v["points"] for v in bc_dict.values()]
        vals_list = [v["values"] for v in bc_dict.values()]
        return {
            "points": torch.cat(pts_list, dim=0),
            "values": torch.cat(vals_list, dim=0),
        }

    def get_initial_condition_zeros(
        self,
        n: int,
        device: Union[str, torch.device] = "cpu",
    ) -> Dict[str, torch.Tensor]:
        """
        Generate zero initial condition at t = t_start: u=0, v=0, p=0.

        Returns:
            Dictionary {'points': tensor [N, dim], 'values': tensor [N, 3]}.
        """
        if self.t_range is None:
            return {
                "points": torch.empty((0, self.dim), device=device),
                "values": torch.empty((0, 3), device=device),
            }

        t_start = self.t_range[0]
        xmin, xmax = self.x_range
        ymin, ymax = self.y_range

        x = torch.empty(n, 1, device=device).uniform_(xmin, xmax)
        y = torch.empty(n, 1, device=device).uniform_(ymin, ymax)
        t = torch.full((n, 1), t_start, device=device)

        pts = torch.cat([x, y, t], dim=1)
        vals = torch.zeros((n, 3), dtype=torch.float32, device=device)

        return {"points": pts, "values": vals}

    def volume(self) -> float:
        """
        Compute domain hypervolume (area * time span).
        """
        area = (self.x_range[1] - self.x_range[0]) * (self.y_range[1] - self.y_range[0])
        if self.t_range is not None:
            time_span = self.t_range[1] - self.t_range[0]
            return float(area * time_span)
        return float(area)


def _deep_update(base: dict, update: dict) -> dict:
    """
    Recursively update nested dictionary base with values from update.
    """
    for k, v in update.items():
        if isinstance(v, dict) and k in base and isinstance(base[k], dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str) -> dict:
    """
    Load a JSON config file supporting hierarchical inheritance via '_base'.

    If the config contains a '_base' key, the base configuration is loaded first
    and recursively merged with the current configuration values.

    Args:
        path: Path to the JSON configuration file.

    Returns:
        Consolidated configuration dictionary.
    """
    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)

    if "_base" in config:
        base_rel_path = config.pop("_base")
        base_full_path = os.path.join(os.path.dirname(path), base_rel_path)
        base_config = load_config(base_full_path)
        _deep_update(base_config, config)
        return base_config

    return config
