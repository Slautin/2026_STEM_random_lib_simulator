from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class RealSpace:
    size_mu: float = 20e-9
    size_sigma: float = 10e-9
    distr: str = "uniform"
    distr_mu: float = 0.0
    distr_sigma: float = 1e-2
    radius: float = 1e-2
    half_size: float = 0.5e-2

@dataclass
class CombSpace:
    sampling: str = "grid"
    step: float = 0.1
    alpha: Optional[np.ndarray] = None
    # spatial mode
    spatial_scale: float = 30e-6    # correlation length of composition regions (m)
    spatial_K: int = 8              # Gaussian bumps per element (more = more complex structure)
    spatial_strength: float = 1.5   # contrast between regions (0 = fully random)
    spatial_conc: float = 8.0       # Dirichlet concentration: how tightly particles follow local mean
    alpha_floor: float = 0.3        # keeps every element present everywhere