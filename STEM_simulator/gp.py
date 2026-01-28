# stem_sim/gp.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Union

import numpy as np
import torch
from math import erf, sqrt, pi, exp

from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood


ArrayLike = Union[np.ndarray, torch.Tensor]


@dataclass(frozen=True)
class GPPredict:
    """Convenience bundle for downstream code (notebook-style)."""
    gp: SingleTaskGP
    mean: np.ndarray          # (M,)
    std: np.ndarray           # (M,)
    lengthscale: np.ndarray   # (d,) or flattened


def _as_2d_np(x: ArrayLike, dtype=float) -> np.ndarray:
    x = np.asarray(x, dtype=dtype)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    return x


def _as_1d_np(y: ArrayLike, dtype=float) -> np.ndarray:
    y = np.asarray(y, dtype=dtype)
    return y.reshape(-1)


def _torch(x: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(x, device=device, dtype=dtype)


def get_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device) if isinstance(device, str) else device


def evaluate_gp(
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_test: ArrayLike,
    *,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.double,
    standardize_y: bool = True,
) -> Tuple[SingleTaskGP, np.ndarray, np.ndarray, np.ndarray]:
    """
    Notebook-compatible API:
        gp, mean_np, std_np, lengthscale_np = evaluate_gp(...)

    Fits a SingleTaskGP and returns posterior mean/std on X_test.

    Shapes
    ------
    X_train: (N, d)
    y_train: (N,) or (N,1)
    X_test : (M, d)
    """
    dev = get_device(device)

    Xtr = _as_2d_np(X_train, dtype=float)
    Xte = _as_2d_np(X_test, dtype=float)
    ytr = _as_1d_np(y_train, dtype=float)

    if Xtr.shape[0] != ytr.shape[0]:
        raise ValueError(f"X_train has {Xtr.shape[0]} rows but y_train has {ytr.shape[0]} elements.")

    # optional standardization of y (helps GP stability)
    if standardize_y:
        y_mean = float(ytr.mean())
        y_std = float(ytr.std())
        if y_std < 1e-12:
            y_std = 1.0
        ytr_s = (ytr - y_mean) / y_std
    else:
        y_mean, y_std = 0.0, 1.0
        ytr_s = ytr

    Xt = _torch(Xtr, dev, dtype)
    yt = _torch(ytr_s.reshape(-1, 1), dev, dtype)  # GP expects (N,1)

    gp = SingleTaskGP(Xt, yt).to(device=dev, dtype=dtype)
    mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
    fit_gpytorch_mll(mll)

    Xq = _torch(Xte, dev, dtype)
    post = gp.posterior(Xq)

    mean = post.mean.detach().cpu().numpy().reshape(-1)
    std = post.variance.sqrt().detach().cpu().numpy().reshape(-1)

    # un-standardize to original y units
    mean = mean * y_std + y_mean
    std = std * y_std

    # lengthscale extraction (robust to kernel nesting)
    try:
        ls = gp.covar_module.lengthscale
    except AttributeError:
        ls = gp.covar_module.base_kernel.lengthscale
    lengthscale = ls.detach().cpu().numpy().reshape(-1)

    return gp, mean, std, lengthscale


def posterior_mean_std(
    gp: SingleTaskGP,
    X: ArrayLike,
    *,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.double,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience helper used in acquisition loops:
        mean, std = posterior_mean_std(gp, X)

    X can be (M,d) or (d,).
    """
    dev = get_device(device)
    Xnp = _as_2d_np(X, dtype=float)
    Xt = _torch(Xnp, dev, dtype)

    post = gp.posterior(Xt)
    mean = post.mean.detach().cpu().numpy().reshape(-1)
    std = post.variance.sqrt().detach().cpu().numpy().reshape(-1)
    return mean, std


def make_norm(arr: ArrayLike, eps: float = 1e-12) -> Callable[[ArrayLike], np.ndarray]:
    """
    Returns a function that maps values to [0,1] using min/max of arr.
    """
    a = np.asarray(arr, dtype=float).reshape(-1)
    lo, hi = float(a.min()), float(a.max())
    denom = hi - lo

    if abs(denom) < eps:
        return lambda x: np.zeros_like(np.asarray(x, dtype=float))

    def _norm(x: ArrayLike) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return (x - lo) / (denom + eps)

    return _norm


#----------
# acquisition
#----------
def acq_from_gp(gp, X, kind="ucb", best_f=None, beta=2.0, xi=0.0, device=None, dtype=torch.double):
    mean, std = posterior_mean_std(gp, X, device=device, dtype=dtype)
    if kind == "ucb":
        return acquisition_ucb(mean, std, beta=beta), mean, std
    if kind == "pi":
        if best_f is None:
            raise ValueError("best_f is required for PI")
        return acquisition_pi(mean, std, best_f=best_f, xi=xi), mean, std
    if kind == "ei":
        if best_f is None:
            raise ValueError("best_f is required for EI")
        return acquisition_ei(mean, std, best_f=best_f, xi=xi), mean, std
    if kind == "mu":
        return acquisition_mu(std, use_variance=False), mean, std
    raise ValueError(f"Unknown kind='{kind}'")

def _norm_pdf(z):
    return (1.0 / sqrt(2.0 * pi)) * np.exp(-0.5 * z**2)


def _norm_cdf(z):
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def safe_std(std, min_std=1e-12):
    """Avoid division by zero / exploding z-scores."""
    std = np.asarray(std, dtype=float)
    return np.maximum(std, min_std)


def acquisition_ucb(mean, std, beta=2.0):
    """
    Upper Confidence Bound.
    Works for maximization.
    """
    mean = np.asarray(mean, dtype=float)
    std = safe_std(std)
    return mean + beta * std


def acquisition_pi(mean, std, best_f, xi=0.0):
    """
    Probability of Improvement (maximization).
    """
    mean = np.asarray(mean, dtype=float)
    std = safe_std(std)
    z = (mean - best_f - xi) / std
    return _norm_cdf(z)


def acquisition_ei(mean, std, best_f, xi=0.0):
    """
    Expected Improvement (maximization).
    """
    mean = np.asarray(mean, dtype=float)
    std = safe_std(std)
    z = (mean - best_f - xi) / std
    return (mean - best_f - xi) * _norm_cdf(z) + std * _norm_pdf(z)


def acquisition_mu(std, use_variance=False):
    """
    Uncertainty sampling.
    Parameters
    ----------
    std : array-like (N,)
        Posterior std at candidates.
    use_variance : bool
        If True, uses variance (= std^2).
    """
    std = np.asarray(std, dtype=float)
    if use_variance:
        return std**2
    return std

def posterior_mean_std_blur(
    gp: SingleTaskGP,
    X_samples: ArrayLike,   # (K, d) samples for ONE particle
    *,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.double,
) -> Tuple[float, float]:
    """
    Blur-aware scalar (mean, std) for ONE particle by marginalizing over
    composition uncertainty using law of total variance.

    Parameters
    ----------
    X_samples : (K, d)
        Composition samples representing EDS uncertainty for ONE particle.

    Returns
    -------
    mean_total : float
    std_total  : float
    """
    m, s = posterior_mean_std(gp, X_samples, device=device, dtype=dtype)  # (K,), (K,)
    # total mean
    mean_total = float(np.mean(m))
    # law of total variance: Var(Y) = E[Var(Y|X)] + Var(E[Y|X])
    var_total = float(np.mean(s**2) + np.var(m))
    return mean_total, float(np.sqrt(max(var_total, 0.0)))



