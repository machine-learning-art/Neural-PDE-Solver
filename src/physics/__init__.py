"""Physics PDE formulations and Navier-Stokes equations."""

try:
    from .base_pde import BasePDE
    from .navier_stokes import NavierStokesPDE
    __all__ = ["BasePDE", "NavierStokesPDE"]
except ImportError:
    # Modules will be populated in subsequent phases
    __all__ = ["BasePDE", "NavierStokesPDE"]
