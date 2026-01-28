# stem_sim/viz.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# ----------------------------
# Color helpers
# ----------------------------

def _renorm_rows_to_simplex(C: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Make rows nonnegative and sum to 1 (safe for visualization)."""
    C = np.asarray(C, float)
    C = np.clip(C, 0.0, None)
    s = C.sum(axis=1, keepdims=True)
    s = np.where(s <= eps, 1.0, s)
    return C / s

def composition_entropy(C: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Shannon entropy of compositions (scalar), safe for zeros."""
    P = _renorm_rows_to_simplex(C, eps=eps)
    P = np.clip(P, eps, 1.0)
    return -np.sum(P * np.log(P), axis=1)

def composition_to_rgb(C: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Convert D=3 compositions to RGB colors in [0,1].
    If C is not normalized, it is renormalized.
    """
    P = _renorm_rows_to_simplex(C, eps=eps)
    if P.shape[1] != 3:
        raise ValueError("composition_to_rgb expects shape (N,3).")
    return np.clip(P, 0.0, 1.0)

def composition_to_color(
    C: np.ndarray,
    *,
    mode: str = "auto",
    eps: float = 1e-12
) -> Union[np.ndarray, np.ndarray]:
    """
    Return a Matplotlib-safe color input for scatter.

    mode:
      - "auto": if D==3 -> RGB, else -> entropy scalar
      - "rgb":  D must be 3
      - "entropy": scalar
    """
    C = np.asarray(C, float)
    D = C.shape[1]
    mode = mode.lower().strip()

    if mode == "auto":
        mode = "rgb" if D == 3 else "entropy"

    if mode == "rgb":
        return composition_to_rgb(C, eps=eps)  # (N,3) in [0,1]
    elif mode == "entropy":
        return composition_entropy(C, eps=eps)  # (N,)
    else:
        raise ValueError("mode must be 'auto', 'rgb', or 'entropy'.")


# ----------------------------
# Plot primitives
# ----------------------------

def scatter_particles(
    ax,
    xy: np.ndarray,
    *,
    c=None,
    s: Optional[Union[float, np.ndarray]] = 10,
    alpha: float = 0.7,
    edgecolors: Optional[str] = None,
    linewidths: float = 0.0,
    cmap: Optional[str] = None,
    vmin=None,
    vmax=None,
    zorder: int = 2,
):
    """
    Safe scatter wrapper.
    - If c is Nx3 or Nx4, it must already be in [0,1].
    - If c is 2D with shape (N,D) and D not 3/4, user probably passed compositions by accident.
    """
    xy = np.asarray(xy, float)
    if c is not None:
        c = np.asarray(c)
        if c.ndim == 2 and c.shape[1] not in (3, 4):
            # Likely a mistake: user passed compositions directly
            raise ValueError(
                "scatter_particles got a 2D `c` array that is not RGB/RGBA. "
                "If you meant compositions, convert via composition_to_color(...)."
            )

    return ax.scatter(
        xy[:, 0], xy[:, 1],
        c=c, s=s, alpha=alpha,
        edgecolors=edgecolors, linewidths=linewidths,
        cmap=cmap, vmin=vmin, vmax=vmax,
        zorder=zorder
    )

def draw_particle_radii(
    ax,
    xy: np.ndarray,
    radii: np.ndarray,
    *,
    scale: float = 1.0,
    color: str = "k",
    linewidth: float = 0.2,
    alpha: float = 0.8,
    zorder: int = 3,
):
    """Draw circles (unfilled) for particle radii."""
    xy = np.asarray(xy, float)
    radii = np.asarray(radii, float) * float(scale)

    for (x, y), r in zip(xy, radii):
        if not np.isfinite(r) or r <= 0:
            continue
        ax.add_patch(Circle((x, y), r, fill=False, linewidth=linewidth, edgecolor=color, alpha=alpha, zorder=zorder))

# ----------------------------
# High-level plots (notebook compatible)
# ----------------------------

def plot_triplex(
    ps,
    *,
    color: Optional[np.ndarray] = None,
    color_mode: str = "auto",
    show_radii: bool = True,
    radii: Optional[np.ndarray] = None,
    xy_scale: float = 1.0,
    title_suffix: str = "",
    figsize: Tuple[float, float] = (7.5, 3.0),
):
    """
    Two-panel plot:
      Left: real space (ps.coords)
      Right: combinatorial space (ps.cs_coords)

    Color:
      - if color is None: uses compositions -> RGB for D==3 else entropy scalar
      - if color is provided:
          - if 1D: treated as scalar
          - if Nx3: treated as RGB
    """
    fig, ax = plt.subplots(1, 2, figsize=figsize)

    # Choose colors
    if color is None:
        color = composition_to_color(ps.compositions, mode=color_mode)
    else:
        color = np.asarray(color)

    # Left: real space
    xy = np.asarray(ps.coords, float) * float(xy_scale)
    scatter_particles(ax[0], xy, c=color, s=10, alpha=0.6, edgecolors=None, linewidths=0.0)
    ax[0].set_aspect(1)
    ax[0].grid(True, linewidth=0.3)
    ax[0].set_title(f"Real space{title_suffix}", y=1.03)

    # radii overlay
    if show_radii:
        if radii is None:
            radii = getattr(ps, "sizes", None)
        if radii is not None:
            draw_particle_radii(ax[0], xy, np.asarray(radii, float), scale=xy_scale, linewidth=0.2)

    # Right: combinatorial space
    cs_xy = np.asarray(ps.cs_coords, float)
    scatter_particles(ax[1], cs_xy, c=color, s=10, alpha=0.8, edgecolors=None, linewidths=0.0)
    ax[1].set_aspect(1)
    ax[1].set_title(f"Combinatorial space{title_suffix}", y=1.03)

    # ternary frame (if D==3)
    if len(ps.elements) == 3:
        tri = np.array([[1, 0], [0, 0], [0.5, np.sqrt(3)/2], [1, 0]])
        ax[1].plot(tri[:, 0], tri[:, 1], "k-", linewidth=1.2)
        ax[1].text(1.02, 0.00, ps.elements[0], fontsize=11)
        ax[1].text(-0.10, 0.00, ps.elements[1], fontsize=11)
        ax[1].text(0.48, np.sqrt(3)/2 + 0.05, ps.elements[2], fontsize=11)
        ax[1].set_axis_off()
    else:
        ax[1].set_xlabel("PCA_0 (viz)")
        ax[1].set_ylabel("PCA_1 (viz)")

    return fig, ax

def plot_gp_results(
    ps,
    *,
    loc: Optional[np.ndarray] = None,
    meas_comp: Optional[np.ndarray] = None,
    X_train: Optional[np.ndarray] = None,
    X_test: Optional[np.ndarray] = None,
    mean_test: Optional[np.ndarray] = None,
    std_test: Optional[np.ndarray] = None,
    total_acq: Optional[np.ndarray] = None,
    next_idx: Optional[int] = None,
    measured_mask: Optional[np.ndarray] = None,
    xy_scale: float = 1e3,  # your notebook often uses mm
    color_mode: str = "auto",
    figsize: Tuple[float, float] = (6, 5),
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Notebook-style figure for GP:
      - real space scatter of particles
      - indicates current loc and next_idx
      - uses measured compositions as colors if provided

    Note:
      This function does NOT reconstruct 2D GP maps in comp space for D>3.
      It focuses on your existing workflow diagnostics.
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # choose colors for particles
    if meas_comp is None:
        C = ps.compositions
    else:
        C = np.asarray(meas_comp, float)

    # if measured_mask is provided, fall back to true compositions for unmeasured (so colors are valid)
    if measured_mask is not None and meas_comp is not None:
        measured_mask = np.asarray(measured_mask, bool)
        C_plot = np.array(ps.compositions, copy=True)
        C_plot[measured_mask] = C[measured_mask]
        C = C_plot

    c = composition_to_color(C, mode=color_mode)

    if loc is not None:
        loc = np.asarray(loc, float).reshape(2,)
        ax.scatter(*(loc * float(xy_scale)), marker="x", color="black", s=60, zorder=10)

    xy = np.asarray(ps.coords, float) * float(xy_scale)
    scatter_particles(ax, xy, c=c, s=18, alpha=0.35, edgecolors=None)

    if next_idx is not None:
        p = ps.coords[int(next_idx)] * float(xy_scale)
        ax.scatter(p[0], p[1], marker="o", facecolors="none", edgecolors="black", s=100, linewidths=1.0, zorder=11)

    ax.set_aspect(1)
    ax.grid(True, linewidth=0.3)
    ax.set_title("GP diagnostics (real space)")

    # optional: show a small text box with errors/uncertainty
    lines = []
    if mean_test is not None:
        lines.append(f"mean_test: {np.nanmean(mean_test):.3g}")
    if std_test is not None:
        lines.append(f"std_test:  {np.nanmean(std_test):.3g}")
    if total_acq is not None:
        lines.append(f"acq:       max={np.nanmax(total_acq):.3g}")
    if lines:
        ax.text(
            0.02, 0.98, "\n".join(lines),
            transform=ax.transAxes,
            va="top", ha="left",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8", alpha=0.9),
        )

    return fig, ax

def plot_acquisition_maps(
    ps,
    *,
    loc: Optional[np.ndarray] = None,
    comp_uncertainty: Optional[np.ndarray] = None,
    cost_f: Optional[np.ndarray] = None,
    total_acq: Optional[np.ndarray] = None,
    next_idx: Optional[int] = None,
    measured_mask: Optional[np.ndarray] = None,
    xy_scale: float = 1e3,
    figsize: Tuple[float, float] = (12, 5),
) -> Tuple[plt.Figure, np.ndarray]:
    """
    3-panel acquisition visualization over real space (like your notebook):
      [0] total_acq
      [1] cost_f
      [2] comp_uncertainty (or measured_mask if provided)

    All are shown as scatter-colormaps over ps.coords.
    """
    fig, ax = plt.subplots(1, 3, figsize=figsize)

    xy = np.asarray(ps.coords, float) * float(xy_scale)

    def _panel(a, values, title):
        if values is None:
            a.axis("off")
            a.set_title(f"{title} (None)")
            return
        v = np.asarray(values, float).ravel()
        sc = a.scatter(xy[:, 0], xy[:, 1], c=v, s=16, alpha=0.8)
        fig.colorbar(sc, ax=a, fraction=0.046, pad=0.02)
        a.set_title(title)
        a.set_aspect(1)
        a.grid(True, linewidth=0.3)

    _panel(ax[0], total_acq, "acquisition / cost")
    _panel(ax[1], cost_f, "stage cost")

    if comp_uncertainty is not None:
        _panel(ax[2], comp_uncertainty, "composition uncertainty")
    elif measured_mask is not None:
        _panel(ax[2], measured_mask.astype(float), "measured mask")
    else:
        ax[2].axis("off")
        ax[2].set_title("aux (None)")

    # overlay loc / next
    for a in ax:
        if loc is not None:
            loc2 = np.asarray(loc, float).reshape(2,)
            a.scatter(*(loc2 * float(xy_scale)), marker="x", color="black", s=60, zorder=10)
        if next_idx is not None:
            p = ps.coords[int(next_idx)] * float(xy_scale)
            a.scatter(p[0], p[1], marker="o", facecolors="none", edgecolors="black", s=120, linewidths=1.0, zorder=11)
    plt.tight_layout()
    return fig, ax

# ----------------------------
# Convenience: plot from res_dict
# ----------------------------

def plot_from_results_triplex(
    ps,
    res: Dict[str, Any],
    *,
    color_mode: str = "auto",
    show_radii: bool = True,
    figsize: Tuple[float, float] = (7.5, 3.0),
):
    """Convenience wrapper: uses res['eds']['meas_comp'] if available, else ps.compositions."""
    meas_comp = None
    measured_mask = None

    if isinstance(res, dict):
        eds = res.get("eds", {})
        meas_comp = eds.get("meas_comp", None)
        measured_mask = res.get("measured_mask", None)

    if meas_comp is None:
        color = None
    else:
        # fall back to true compositions for unmeasured so colors are valid
        if measured_mask is not None:
            mm = np.asarray(measured_mask, bool)
            C_plot = np.array(ps.compositions, copy=True)
            C_plot[mm] = np.asarray(meas_comp, float)[mm]
            color = composition_to_color(C_plot, mode=color_mode)
        else:
            color = composition_to_color(meas_comp, mode=color_mode)

    return plot_triplex(ps, color=color, color_mode=color_mode, show_radii=show_radii, figsize=figsize)

def plot_from_results_gp(
    ps,
    res: Dict[str, Any],
    *,
    xy_scale: float = 1e3,
    color_mode: str = "auto",
    figsize: Tuple[float, float] = (6, 5),
):
    """Convenience wrapper for plot_gp_results using a results dict."""
    eds = res.get("eds", {}) if isinstance(res, dict) else {}
    return plot_gp_results(
        ps,
        loc=res.get("ref_loc", None)[-1] if isinstance(res.get("ref_loc", None), (list, np.ndarray)) else None,
        meas_comp=eds.get("meas_comp", None),
        total_acq=res.get("seed", {}).get("total_acq", None),
        next_idx=int(res.get("idx", [])[-1]) if len(res.get("idx", [])) else None,
        measured_mask=res.get("measured_mask", None),
        xy_scale=xy_scale,
        color_mode=color_mode,
        figsize=figsize,
    )

import matplotlib.pyplot as plt
import numpy as np


