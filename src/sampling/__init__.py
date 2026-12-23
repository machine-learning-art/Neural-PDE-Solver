"""
Collocation and boundary sampling strategies for PINNs.
"""

from typing import Any, Dict
from .uniform import UniformSampler, LHSSampler
from .adaptive import RARSampler, RADSampler


def build_sampler(config: Dict[str, Any], domain: Dict[str, Any]) -> Any:
    """
    Factory function to construct samplers based on configuration.

    Args:
        config: Sampler configuration dictionary (containing 'type' and parameters).
        domain: Domain bounds dictionary {'x': [...], 'y': [...], 't': [...]}.

    Returns:
        Sampler instance (UniformSampler, LHSSampler, RARSampler, or RADSampler).
    """
    strategy = config.get("strategy", config.get("type", "uniform")).lower()
    n_col = config.get("n_collocation", 10000)
    n_cand = config.get("n_candidate", 50000)
    resample_every = config.get("resample_every", 500)

    if strategy == "uniform":
        return UniformSampler(domain)
    elif strategy == "lhs":
        return LHSSampler(domain)
    elif strategy == "rar":
        return RARSampler(
            domain,
            n_initial=config.get("n_initial", n_col),
            n_add=config.get("n_add", 1000),
            n_candidate=n_cand,
            resample_every=resample_every,
            eval_batch_size=config.get("eval_batch_size", 5000),
        )
    elif strategy == "rad":
        return RADSampler(
            domain,
            n_collocation=n_col,
            n_candidate=n_cand,
            beta=config.get("rad_beta", config.get("beta", 1.0)),
            c=config.get("rad_c", config.get("c", 1e-3)),
            resample_every=resample_every,
            eval_batch_size=config.get("eval_batch_size", 5000),
        )
    else:
        raise ValueError(f"Unknown sampling strategy: {strategy}")


__all__ = [
    "UniformSampler",
    "LHSSampler",
    "RARSampler",
    "RADSampler",
    "build_sampler",
]
