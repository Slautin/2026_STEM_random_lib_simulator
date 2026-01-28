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