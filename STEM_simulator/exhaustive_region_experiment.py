# stem_sim/exhaustive_region_experiment.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Union

import numpy as np
import warnings

from .gp import (
    evaluate_gp,
    make_norm,
    acquisition_ei,
    acquisition_mu,
    acquisition_ucb,
    posterior_mean_std,  # NOTE: your gp.py exports posterior_mean_std (per-point posterior)
)

from .utils import default_comp_test, _as_idx, tile_field_from_first_center

@dataclass
class ExperimentExhaustiveRegionConfig:
    n_iter: int
    n_seeds: int
    t_eds: float
    t_eels: float
    alpha: float

    #cost parameters
    cost_coef: float = 1.0
    t0_stage: float = 5.0
    stage_model: str = "time"
    stage_limit: float = 1e-3,

    free_move_threshold: float = 1
    free_d: float = 15e-6,
    deprioritize_factor: float = 0.1

    # --- region / patch logic ---
    region_half_size: float = 15e-6  # same units as ps.coords (meters in your code)
    region_min_points: int = 10   # if ROI too small, expand / fallback
    merge_regions: bool = False    # True: union of regions; False: replace active set

    #acq
    acq_name: str = "mu"   # "mu" | "mv" - max variance | "ucb" | "ei"
    normalize_acq: bool = False
    ucb_beta: float = 2.0
    ei_xi: float = 0.0

    device: Optional[str] = None


class ExhaustiveRegionExperiment:
    """
    BO within a single FOV until *every* particle in that FOV has been measured
    (visited by the BO loop), then move the stage to the *nearest unvisited
    neighbouring* tile. If all neighbouring tiles are already visited, jump to
    the nearest unvisited tile anywhere on the stage. When no unvisited tiles
    remain, the experiment is marked finished.

    Differences vs ExplorationRegionExperiment:
      - No V_switch / score_stage_regions: the FOV change is triggered purely
        by exhaustion of the current FOV, and the destination is chosen
        geometrically (nearest neighbour), not by expected value.
    """

    def __init__(
            self,
            ps,
            microscope,
            f_xyz: Callable[[np.ndarray], np.ndarray],
            loc: np.ndarray,
            config: ExperimentExhaustiveRegionConfig,
            comp_test: Optional[np.ndarray] = None,
        ):

        self.ps = ps
        self.m = microscope
        self.f_xyz = f_xyz
        self.cfg = config

        self.loc0 = np.asarray(loc, float).reshape(2,)
        self.comp_test = comp_test if comp_test is not None else default_comp_test(ps)

        #centers, sizes of the stage local regions
        _bbox = np.array([-self.cfg.stage_limit, -self.cfg.stage_limit,
                          self.cfg.stage_limit, self.cfg.stage_limit])
        _center, _areas, _mask = tile_field_from_first_center(field = _bbox,
                                                              first_center = self.loc0,
                                                              half_size = self.cfg.region_half_size)

        self.stage_centers = _center
        self.stage_areas = _areas
        self.stage_mask = _mask          # True = tile already visited (starts with the reference tile)

        # index (into stage_centers) of the tile currently under the beam
        self.current_tile: int = int(np.where(_mask)[0][0])

        # set True when every tile has been visited and exhausted
        self.finished: bool = False

        # --- caches / state ---
        self.meas_comp: Optional[np.ndarray] = None   # (M,D) with NaNs for unmeasured
        self.meas_std: Optional[np.ndarray] = None    # (M,D) with NaNs for unmeasured
        self.measured_mask: Optional[np.ndarray] = None  # (M,)

        self.active_idx: Optional[np.ndarray] = None  # indices currently allowed for selection
        self.idx: Optional[np.ndarray] = None         # visited indices in order

        self.loc = None
        self.ref_loc = None
        self.cost_f = None

        self.X_test = None
        self.y_gt = None

        self.X_train = None
        self.y_train = None

        self.gp = None
        self.mean_test = None
        self.std_test = None
        self.lengthscale = None

        self.norm_unc = None
        self.total_acq = None
        self.next_idx = None

        self.results: Dict = {}

    # --------------------------
    # Measurement helpers
    # --------------------------
    def _ensure_measurement_arrays(self):
        if self.meas_comp is None:
            M, D = len(self.ps.compositions), len(self.ps.elements)
            self.meas_comp = np.full((M, D), np.nan, dtype=float)
            self.meas_std = np.full((M, D), np.nan, dtype=float)
            self.measured_mask = np.zeros(M, dtype=bool)

    def measure_eds_indices(self, idx: Union[np.ndarray, Sequence[int]]):
        """
        Measure EDS selected particle indices only (cached).
        """
        self._ensure_measurement_arrays()

        idx = _as_idx(idx)
        idx = idx[(idx >= 0) & (idx < len(self.ps.compositions))]
        if idx.size == 0:
            return

        idx_new = idx[~self.measured_mask[idx]]
        if idx_new.size == 0:
            return

        comps = self.ps.compositions[idx_new]  # (K,D)
        comp_meas, unc_meas = self.m.measure_eds(comps, t=self.cfg.t_eds)
        comp_meas, unc_meas = self.m.renormalize_worst_component(comp_meas, unc_meas)

        self.meas_comp[idx_new] = comp_meas
        self.meas_std[idx_new] = unc_meas
        self.measured_mask[idx_new] = True

    # --------------------------
    # Region logic
    # --------------------------
    def select_region_by_radius(self, center_xy: np.ndarray, radius: float) -> np.ndarray:
        center_xy = np.asarray(center_xy, float).reshape(1, 2)
        d = np.linalg.norm(self.ps.coords - center_xy, axis=1)
        return np.where(d <= radius)[0]

    def select_region_by_bbox(self, center_xy: np.ndarray, half_size: float) -> np.ndarray:
        center_xy = np.asarray(center_xy, float).reshape(1, 2)
        dx = np.abs(self.ps.coords[:, 0] - center_xy[0, 0])
        dy = np.abs(self.ps.coords[:, 1] - center_xy[0, 1])

        return np.where((dx <= half_size) & (dy <= half_size))[0]

    def activate_region(self, region_idx: Union[np.ndarray, Sequence[int]], measure: bool = True):
        """
        Add/replace active set with region indices (depending on cfg.merge_regions),
        and optionally measure them now.
        """
        region_idx = _as_idx(region_idx)
        region_idx = region_idx[(region_idx >= 0) & (region_idx < len(self.ps.compositions))]
        if region_idx.size == 0:
            raise ValueError("activate_region received an empty region_idx.")

        if self.active_idx is None or (not self.cfg.merge_regions):
            self.active_idx = np.unique(region_idx)
        else:
            self.active_idx = np.unique(np.concatenate([self.active_idx, region_idx]))

        if measure:
            self.measure_eds_indices(region_idx)

    def move_to_new_region(
        self,
        center_xy: Optional[np.ndarray] = None,
        half_size: Optional[float] = None,
        *,
        region_type: str = "bbox",          # "bbox" or "circle"
        measure: bool = True,
        on_small_region: str = "warn",      # "warn" or "error" or "ignore"
    ):

        if center_xy is None:
            center_xy = self.loc if self.loc is not None else self.loc0
        center_xy = np.asarray(center_xy, float).reshape(2,)

        if half_size is None:
            half_size = float(self.cfg.region_half_size)
        else:
            half_size = float(half_size)

        region_type = region_type.lower().strip()
        if region_type == "circle":
            region_idx = self.select_region_by_radius(center_xy, half_size)
        elif region_type == "bbox":
            region_idx = self.select_region_by_bbox(center_xy, half_size)  # radius treated as half_size
        else:
            raise ValueError("region_type must be 'bbox' or 'circle'.")

        n = int(region_idx.size)
        min_n = int(getattr(self.cfg, "region_min_points", 0))

        if min_n > 0 and n < min_n:
            msg = (
                f"ROI too small: selected {n} particles (< {min_n}) "
                f"for {region_type} with size={half_size:.3g} at center={center_xy}."
            )
            if on_small_region == "error":
                raise ValueError(msg)
            elif on_small_region == "warn":
                warnings.warn(msg, RuntimeWarning)
            elif on_small_region == "ignore":
                pass
            else:
                raise ValueError("on_small_region must be 'warn', 'error', or 'ignore'.")

        # Activate region according to cfg.merge_regions, and optionally measure
        self.activate_region(region_idx, measure=measure)

        return region_idx

    # --------------------------
    # FOV exhaustion / neighbour logic
    # --------------------------
    def _region_exhausted(self) -> bool:
        """
        LOGIC CHECK (exhaustion criterion):
        The current FOV is "exhausted" when every particle in the active set has
        already been visited by the BO loop, i.e. all of active_idx appears in
        self.idx. Note: activate_region() EDS-measures the *whole* FOV up front,
        so measured_mask is True for all active particles from the start —
        the meaningful exhaustion condition is therefore "visited", not "measured".
        """
        if self.active_idx is None or self.idx is None:
            return False
        return bool(np.all(np.isin(self.active_idx, self.idx)))

    def _neighbor_tiles(self, tile_ind: int) -> np.ndarray:
        """
        Indices of tiles adjacent (8-connectivity) to tile_ind.

        LOGIC CHECK (adjacency threshold):
        Full tiles have side s = 2*half_size, so adjacent full-tile centers are
        exactly s = 2h apart (per axis). Tiles clipped at the field boundary have
        centers shifted inward by up to h, so an adjacent clipped tile can sit
        anywhere in (h, 2h] per axis. Second-nearest full tiles are 2s = 4h away.
        A Chebyshev threshold of 3h therefore includes every true neighbour
        (clipped or not) and excludes all second-nearest tiles.
        """
        c0 = self.stage_centers[tile_ind]
        d = np.abs(self.stage_centers - c0[None, :])          # (N,2) per-axis distances
        cheb = np.max(d, axis=1)                              # Chebyshev distance
        thr = 3.0 * float(self.cfg.region_half_size)
        is_nb = (cheb <= thr) & (cheb > 1e-12 * thr)          # exclude the tile itself
        return np.where(is_nb)[0]

    def _advance_to_next_tile(self) -> bool:
        """
        Move the FOV after the current one is exhausted.

        Priority:
          1) nearest *unvisited* neighbouring tile (by center distance),
          2) fallback: nearest unvisited tile anywhere on the stage,
          3) nothing left -> mark experiment finished, return False.
        """
        c0 = self.stage_centers[self.current_tile]

        # 1) unvisited neighbours of the current tile
        nb = self._neighbor_tiles(self.current_tile)
        cand = nb[~self.stage_mask[nb]]

        # 2) fallback: any unvisited tile on the stage
        if cand.size == 0:
            cand = np.where(~self.stage_mask)[0]

        # 3) fully explored stage -> finished
        if cand.size == 0:
            self.finished = True
            warnings.warn("All stage tiles visited and current FOV exhausted; experiment finished.",
                          RuntimeWarning)
            return False

        # nearest candidate by Euclidean center distance (deterministic tie-break: argmin -> first)
        d = np.linalg.norm(self.stage_centers[cand] - c0[None, :], axis=1)
        new_tile = int(cand[int(np.argmin(d))])

        self.move_to_new_region(center_xy=self.stage_centers[new_tile],
                                half_size=self.cfg.region_half_size)
        self.stage_mask[new_tile] = True
        self.ref_loc = self.stage_centers[new_tile].copy()
        self.current_tile = new_tile

        # LOGIC CHECK (cost refresh):
        # ref_loc changed after the stage move, so stage costs to all particles
        # must be recomputed from the current loc with the new reference point.
        # Otherwise _select_next() would rank the new FOV with stale costs.
        _, self.cost_f = self.m.stage_cost(
            self.loc if self.loc is not None else self.loc0,
            self.ps.coords,
            model=self.cfg.stage_model,
            alpha=self.cfg.alpha,
            t0=self.cfg.t0_stage,
            free_d = self.cfg.free_d,
            ref_point=self.ref_loc,
        )
        return True

    # --------------------------
    # Initialization
    # --------------------------

    def initialize(self, seed_selector=None):
        # evaluation grid
        self.X_test = self.comp_test
        self.y_gt = np.asarray(self.f_xyz(self.comp_test), float).reshape(-1)

        # prepare measurement arrays
        self._ensure_measurement_arrays()

        self.move_to_new_region(center_xy=self.loc0, half_size=self.cfg.region_half_size)

        # seeds must come from active set
        if seed_selector is None:
            seed_selector = self._default_seed_selector

        idx_seed = seed_selector(self.loc0, self.ps.coords, self.cfg.n_seeds, allowed_idx=self.active_idx)
        idx_seed = _as_idx(idx_seed)

        if idx_seed.size == 0:
            raise RuntimeError("Seed selector returned empty seed list.")

        self.idx = idx_seed.copy()
        self.loc = self.ps.coords[self.idx[-1]].copy()
        self.ref_loc = self.loc0.copy()

        # stage costs from current loc
        _, self.cost_f = self.m.stage_cost(
            self.loc,
            self.ps.coords,
            model=self.cfg.stage_model,
            alpha=self.cfg.alpha,
            t0=self.cfg.t0_stage,
            free_d = self.cfg.free_d,
            ref_point=self.ref_loc,
        )

        # training set from measured comps at seeds
        comp_train = self.meas_comp[self.idx]
        if np.any(~np.isfinite(comp_train)):
            raise RuntimeError("Some seed compositions are not measured (NaNs). Check region activation / measurement.")

        self.X_train = comp_train
        self.y_train = np.asarray(self.f_xyz(comp_train), float).reshape(-1)

        self._fit_gp_and_update_norm()

        # LOGIC CHECK (edge case at init):
        # if the seeds already cover the entire first FOV (tiny region),
        # the FOV is exhausted before the first BO pick -> advance immediately.
        if self._region_exhausted():
            self._advance_to_next_tile()

        # BO pick in the current active region
        self._select_next()

        self.idx = np.append(self.idx, self.next_idx)

        self._init_results_container()
        self._snapshot(seed_stage=True)

    def _default_seed_selector(self, loc, coords, n_seeds, allowed_idx=None):
        """
        Nearest seeds within allowed_idx (active set). If allowed_idx is None -> all.
        """
        loc = np.asarray(loc, float).reshape(1, 2)
        coords = np.asarray(coords, float)

        if allowed_idx is None:
            allowed_idx = np.arange(coords.shape[0])
        allowed_idx = _as_idx(allowed_idx)

        d = np.linalg.norm(coords[allowed_idx] - loc, axis=1)
        order = np.argsort(d)[:n_seeds]
        return allowed_idx[order]

    def _fit_gp_and_update_norm(self):
        self.gp, self.mean_test, self.std_test, self.lengthscale = evaluate_gp(
            self.X_train, self.y_train, self.X_test, device=self.cfg.device
        )
        self.norm_unc = make_norm(self.std_test)

    def _select_next(self):
        if self.active_idx is None or len(self.active_idx) == 0:
            raise RuntimeError("active_idx is empty. Activate a region first.")

        active = np.asarray(self.active_idx, dtype=int)

        # If you want to only choose among measured particles:
        if self.measured_mask is not None:
            active = active[self.measured_mask[active]]

        if active.size == 0:
            raise RuntimeError("No measured candidates in active_idx. Measure/activate a region first.")

        # Candidate compositions in composition space (D dims)
        X_cand = self.meas_comp[active]  # (K, D)
        if np.any(~np.isfinite(X_cand)):
            raise RuntimeError("Candidates contain NaNs in meas_comp. Did you measure them?")

        # GP posterior on candidates
        mean_cand, std_cand = posterior_mean_std(self.gp, X_cand)  # both (K,)

            # ----- acquisition -----
        # choose which acquisition to use
        acq_name = getattr(self.cfg, "acq_name", "mu")
        if acq_name == "mu":
            acq = acquisition_mu(std_cand, use_variance=False)
        elif acq_name == "mv":
            acq = acquisition_mu(std_cand, use_variance=True)
        elif acq_name == "ucb":
            beta = float(getattr(self.cfg, "ucb_beta", 2.0))
            acq = acquisition_ucb(mean_cand, std_cand, beta=beta)
        elif acq_name == "ei":
            # if you have EI implemented; needs best observed value
            y_best = float(np.max(self.y_train))
            xi = float(getattr(self.cfg, "ei_xi", 0.0))
            acq = acquisition_ei(mean_cand, std_cand, y_best=y_best, xi=xi)
        else:
            raise ValueError(f"Unknown acq_name='{acq_name}'")

        # optional normalization (your earlier style)
        if getattr(self.cfg, "normalize_acq", True):
            norm_fn = make_norm(acq)
            acq = norm_fn(acq)

        # ----- cost-aware score -----
        cost = np.asarray(self.cost_f, float)[active]  # (K,)
        score = acq / (self.cfg.cost_coef * (cost + 1e-12))

        # exclude visited
        visited = np.asarray(self.idx, dtype=int) if self.idx is not None else np.array([], dtype=int)
        # create allowed mask in candidate space
        if visited.size:
            not_visited = ~np.isin(active, visited)
            # LOGIC CHECK (should not happen here):
            # exhaustion is checked *before* every _select_next() call, so at least
            # one unvisited candidate must exist unless the experiment is finished.
            if not np.any(not_visited):
                 print("All active candidates are already visited.")
            score = np.where(not_visited, score, -np.inf)

        # pick best candidate index (in global indexing)
        j = int(np.argmax(score))
        self.total_acq = np.full(len(self.ps.compositions), -np.inf, dtype=float)
        self.total_acq[active] = score  # nice for plotting/debug
        self.next_idx = int(active[j])

    def step(self):
        # LOGIC CHECK (finished guard): once every tile is visited and exhausted,
        # step() becomes a no-op instead of picking already-visited particles.
        if self.finished:
            warnings.warn("Experiment already finished; step() ignored.", RuntimeWarning)
            return

        # move
        self.loc = self.ps.coords[self.next_idx].copy()

        # stage costs from new loc
        _, self.cost_f = self.m.stage_cost(
            self.loc,
            self.ps.coords,
            model=self.cfg.stage_model,
            alpha=self.cfg.alpha,
            t0=self.cfg.t0_stage,
            free_d = self.cfg.free_d,
            ref_point=self.ref_loc,
        )

        #update ref point on expensive move (kept like your notebook)
        if self.cost_f[self.next_idx] > self.cfg.free_move_threshold:
            self.ref_loc = self.loc.copy()

        # add new training point
        next_comp = self.meas_comp[self.next_idx]
        next_x = next_comp.reshape(1, -1)
        self.X_train = np.append(self.X_train, next_x, axis=0)

        y_next = np.asarray(self.f_xyz(next_comp[None, :]), float).reshape(-1)[0]
        self.y_train = np.append(self.y_train, y_next)

        self._fit_gp_and_update_norm()

        # LOGIC CHECK (FOV switch trigger):
        # self.idx already contains next_idx (appended at the end of the previous
        # step / initialize), so after measuring it the exhaustion test sees the
        # complete visit history. We switch FOV *only* when every particle of the
        # current FOV has been visited — never earlier (no value-based switching).
        if self._region_exhausted():
            moved = self._advance_to_next_tile()
            if not moved:
                # nothing left anywhere: snapshot the final GP state and stop
                self._snapshot(seed_stage=False)
                return

        # BO pick in the (possibly new) active region
        self._select_next()

        self.idx = np.append(self.idx, self.next_idx)

        self._snapshot(seed_stage=False)

    # --------------------------
    # Results (notebook-friendly)
    # --------------------------
    def _init_results_container(self):
        self.results = {
            "coords": self.ps.coords,
            "cs_coords": getattr(self.ps, "cs_coords", None),
            "compositions": self.ps.compositions,
            "test_compositions": self.comp_test,
            "elements": self.ps.elements,
            "n_iter": self.cfg.n_iter,
            "t_eds": self.cfg.t_eds,
            "t_eels": self.cfg.t_eels,
            "t0_stage":self.cfg.t0_stage,
            "stage_speed": self.m.stage_speed,
            "n_seeds": self.cfg.n_seeds,
            "idx": self.idx.copy(),
            "active_idx": self.active_idx.copy() if self.active_idx is not None else None,
            "measured_mask": self.measured_mask.copy() if self.measured_mask is not None else None,
            "eds": {
                "meas_comp": self.meas_comp,  # full arrays; NaNs for unmeasured
                "meas_std": self.meas_std,
            },
            "pred_gt": np.array([], dtype=float),
            "mean_unc": np.array([], dtype=float),
            "ref_loc": np.empty((0, 2), dtype=float),
            # per-snapshot tile under the beam (lets you see exactly when FOV switched)
            "tile_history": np.array([], dtype=int),
        }

    def _snapshot(self, seed_stage: bool):
        # keep idx / active updated
        self.results["idx"] = self.idx.copy()
        self.results["active_idx"] = self.active_idx.copy() if self.active_idx is not None else None
        self.results["measured_mask"] = self.measured_mask.copy() if self.measured_mask is not None else None

        # metrics on test set
        pred_gt = float(np.mean(np.abs(self.y_gt - self.mean_test)))
        mean_unc = float(np.mean(self.std_test))

        self.results["pred_gt"] = np.append(self.results["pred_gt"], pred_gt)
        self.results["mean_unc"] = np.append(self.results["mean_unc"], mean_unc)
        self.results["ref_loc"] = np.vstack([self.results["ref_loc"], self.ref_loc.reshape(1, 2)])
        self.results["tile_history"] = np.append(self.results["tile_history"], self.current_tile)

        payload = {
            "test_mean": self.mean_test,
            "test_std": self.std_test,
            "lengthscale": self.lengthscale,
            "total_acq": self.total_acq,
            "current_tile": self.current_tile,
            "stage_mask": self.stage_mask.copy(),
            "active_idx": self.active_idx.copy() if self.active_idx is not None else None,

        }
        if seed_stage:
            self.results["seed"] = payload
        else:
            # match your notebook pattern: store per-iter dicts with string keys "0","1",...
            k = str(len(self.results["pred_gt"]) - 2)  # after seed snapshot, first iter is "0"
            self.results[k] = payload
