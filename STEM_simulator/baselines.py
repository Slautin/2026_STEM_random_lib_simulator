# stem_sim/baselines.py
"""
Extension module for method comparison (does NOT modify existing code).

Provides:
- TimedRegionExperiment      : the existing cost-aware method + wall-time accounting
- SimpleBORegionExperiment   : cost-UNaware BO (score = acquisition only),
                               region switch on exhaustion
- RandomRegionExperiment     : uniform random selection among unvisited measured
                               particles, region switch on exhaustion
- make_gaussian_property_function : ground-truth property landscape
                               (copied from simulator.ipynb, regional-policy section)
- summarize_run              : flat dict of per-snapshot arrays for saving/plotting

Time model (seconds), following the manuscript:
    move outside FOV : t0_stage + distance / stage_speed
                       (stage motion at 10 um/s + 5 s retuning/realignment
                       after changing the local region)
    move inside FOV  : t_fov (beam repositioning is negligible; this is the
                       data-transfer/processing/control overhead, 10-30 ms
                       per action, default 0.02 s. The library's stage_cost
                       uses a unitless 1.0 here, which we do NOT sum into
                       physical time)
    EDX  : t_eds PER FRAME - one compositional map per activated region/FOV
                       (10 s per frame), NOT per particle
    EELS : t_eels per visited particle (one per step, n_seeds at init)

Changing these constants affects the absolute switching frequency and
convergence rate, but not the logic: the method still balances local
information gain against real-space access cost.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .region_experiment import ExplorationRegionExperiment
from .gp import (
    posterior_mean_std,
    make_norm,
    acquisition_ei,
    acquisition_mu,
    acquisition_ucb,
)


def _cfg_float(x) -> float:
    """Coerce config values that may be tuples due to dataclass trailing commas
    (e.g. `stage_limit: float = 1e-3,`)."""
    return float(np.atleast_1d(np.asarray(x, dtype=float))[0])


# ---------------------------------------------------------------------------
# Ground truth (copied from simulator.ipynb so the notebook can import it)
# ---------------------------------------------------------------------------
def sample_random_peak_centers(N, K, rng):
    x = rng.random((K, N))
    return x / x.sum(axis=1, keepdims=True)


def property_f_vectorized(C, mus, amplitudes, sigma, noise_std=0.0, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    diff = C[:, None, :] - mus[None, :, :]
    dist2 = np.sum(diff ** 2, axis=2)
    gauss = np.exp(-0.5 * dist2 / sigma ** 2)
    values = gauss @ amplitudes
    if noise_std > 0:
        values += rng.normal(0, noise_std, size=C.shape[0])
    return values


def make_gaussian_property_function(N, K=50, sigma=0.1, amp_scale=1.0,
                                    noise_std=0.0, seed=None):
    rng = np.random.default_rng(seed)
    mus = sample_random_peak_centers(N, K, rng)
    amplitudes = rng.uniform(-amp_scale, amp_scale, size=K)
    rng_noise = np.random.default_rng(seed + 123 if seed is not None else None)

    def f(C):
        C = np.asarray(C, float)
        return property_f_vectorized(C, mus=mus, amplitudes=amplitudes,
                                     sigma=sigma, noise_std=noise_std,
                                     rng=rng_noise)
    return f


# ---------------------------------------------------------------------------
# 1) Cost-aware method + time accounting
# ---------------------------------------------------------------------------
class TimedRegionExperiment(ExplorationRegionExperiment):
    """
    Behaviour identical to ExplorationRegionExperiment (the cost-aware method);
    additionally reconstructs elapsed experimental time per snapshot.

    time_log entries are aligned with results["pred_gt"]:
    entry 0 = initialization (seeds), entry k = k-th step.
    """

    def __init__(self, *args, t_fov: float = 0.02, **kwargs):
        super().__init__(*args, **kwargs)
        self.t_fov = float(t_fov)
        self.time_log = {
            "t_move": [], "t_eds": [], "t_eels": [], "t_step": [], "t_cum": [],
            "n_measured": [], "n_visited": [], "n_regions": [],
            "mse": [], "rmse": [], "mae": [], "mean_unc": [],
        }
        self._cum_time = 0.0

    # -- physical move time (seconds) --
    def _move_time(self, p_from, p_to, ref) -> float:
        p_from = np.asarray(p_from, float).reshape(2,)
        p_to = np.asarray(p_to, float).reshape(2,)
        ref = np.asarray(ref, float).reshape(2,)
        free_d = _cfg_float(self.cfg.free_d)
        if np.all(np.abs(p_to - ref) <= free_d):
            return self.t_fov
        d = float(np.linalg.norm(p_to - p_from))
        return float(self.cfg.t0_stage) + d / float(self.m.stage_speed)

    def _log_snapshot(self, t_move: float, t_eds: float, t_eels: float):
        t_step = t_move + t_eds + t_eels
        self._cum_time += t_step
        lg = self.time_log
        lg["t_move"].append(float(t_move))
        lg["t_eds"].append(float(t_eds))
        lg["t_eels"].append(float(t_eels))
        lg["t_step"].append(float(t_step))
        lg["t_cum"].append(float(self._cum_time))
        lg["n_measured"].append(int(self.measured_mask.sum()))
        lg["n_visited"].append(int(len(self.idx)))
        lg["n_regions"].append(int(np.sum(self.stage_mask)))
        resid = self.y_gt - self.mean_test
        lg["mse"].append(float(np.mean(resid ** 2)))
        lg["rmse"].append(float(np.sqrt(np.mean(resid ** 2))))
        lg["mae"].append(float(np.mean(np.abs(resid))))
        lg["mean_unc"].append(float(np.mean(self.std_test)))

    # -- wrapped lifecycle --
    def initialize(self, seed_selector=None):
        super().initialize(seed_selector)

        # one EDX frame per activated region (stage_mask starts with the
        # initial tile True; the optional init switch adds one more)
        n_frames = int(np.sum(self.stage_mask))
        t_eds = n_frames * float(self.cfg.t_eds)
        t_eels = int(self.cfg.n_seeds) * float(self.cfg.t_eels)

        # moves: loc0 -> seed_1 -> ... -> seed_n (within initial FOV normally)
        t_move = 0.0
        p = self.loc0
        for q in self.ps.coords[np.asarray(self.idx[: int(self.cfg.n_seeds)], int)]:
            t_move += self._move_time(p, q, self.loc0)
            p = q
        # possible region switch during initialize()
        if not np.allclose(self.ref_loc, self.loc0):
            t_move += self._move_time(p, self.ref_loc, self.loc0)

        self._log_snapshot(t_move, t_eds, t_eels)

    def _core_step(self):
        """The decision/measurement mechanics. Subclasses override this."""
        ExplorationRegionExperiment.step(self)

    def step(self):
        loc_prev = (self.loc if self.loc is not None else self.loc0).copy()
        ref_prev = self.ref_loc.copy()
        target = self.ps.coords[int(self.next_idx)].copy()
        n_prev = int(self.measured_mask.sum())
        n_frames_prev = int(np.sum(self.stage_mask))

        self._core_step()

        # 1) move to the selected particle + EELS there
        t_move = self._move_time(loc_prev, target, ref_prev)
        t_eels = float(self.cfg.t_eels)

        # 2) EDX frames: one 10 s map per newly activated region/FOV
        n_new = int(self.measured_mask.sum()) - n_prev  # particles (for move detection)
        n_frames_new = int(np.sum(self.stage_mask)) - n_frames_prev
        t_eds = n_frames_new * float(self.cfg.t_eds)

        # 3) extra stage move if a region switch happened
        ref_changed = not np.allclose(self.ref_loc, ref_prev)
        if ref_changed and (n_new > 0 or not np.allclose(self.ref_loc, target)):
            t_move += self._move_time(target, self.ref_loc, ref_prev)

        self._log_snapshot(t_move, t_eds, t_eels)


# ---------------------------------------------------------------------------
# 2) Cost-unaware baselines: switch region on exhaustion
# ---------------------------------------------------------------------------
class ExhaustionRegionExperiment(TimedRegionExperiment):
    """
    Shares the simulator, measurement model and GP with the cost-aware method.
    Differences:
      * particle selection score defined by `_candidate_scores` (subclasses)
      * NO V_stay/V_switch region logic: a new region is opened only when all
        measured particles of the active region have been visited
      * switch_rule: "random" (default) or "nearest" unexplored stage region
    """

    def __init__(self, *args, switch_rule: str = "random",
                 policy_seed: Optional[int] = None, **kwargs):
        super().__init__(*args, **kwargs)
        if switch_rule not in ("random", "nearest"):
            raise ValueError("switch_rule must be 'random' or 'nearest'")
        self.switch_rule = switch_rule
        self._rng = np.random.default_rng(policy_seed)

    # disable the cost-aware V_switch decision used inside parent initialize()
    def score_stage_regions(self, lambda_nov=0, n_mc=200):
        return np.full(len(self.stage_centers), -np.inf, dtype=float)

    # -- selection ---------------------------------------------------------
    def _candidate_scores(self, X_cand: np.ndarray, active: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _select_next(self):
        if self.active_idx is None or len(self.active_idx) == 0:
            raise RuntimeError("active_idx is empty. Activate a region first.")

        active = np.asarray(self.active_idx, dtype=int)
        if self.measured_mask is not None:
            active = active[self.measured_mask[active]]
        if active.size == 0:
            raise RuntimeError("No measured candidates in active_idx.")

        X_cand = self.meas_comp[active]
        if np.any(~np.isfinite(X_cand)):
            raise RuntimeError("Candidates contain NaNs in meas_comp.")

        score = np.asarray(self._candidate_scores(X_cand, active), float)

        visited = np.asarray(self.idx, int) if self.idx is not None else np.array([], int)
        if visited.size:
            not_visited = ~np.isin(active, visited)
            if np.any(not_visited):
                score = np.where(not_visited, score, -np.inf)

        j = int(np.argmax(score))
        self.total_acq = np.full(len(self.ps.compositions), -np.inf, dtype=float)
        self.total_acq[active] = score
        self.next_idx = int(active[j])

    # -- region switching ---------------------------------------------------
    def _region_exhausted(self) -> bool:
        active = np.asarray(self.active_idx, int)
        active = active[self.measured_mask[active]]
        if active.size == 0:
            return True
        return bool(np.all(np.isin(active, self.idx)))

    def _pick_next_region(self) -> Optional[int]:
        cand = np.where(~self.stage_mask)[0]
        if cand.size == 0:
            return None
        if self.switch_rule == "random":
            return int(self._rng.choice(cand))
        d = np.linalg.norm(self.stage_centers[cand] - self.ref_loc[None, :], axis=1)
        return int(cand[int(np.argmin(d))])

    # -- step mechanics (mirrors parent's step(), minus V_switch) -----------
    def _core_step(self):
        # move to the selected particle
        self.loc = self.ps.coords[self.next_idx].copy()

        _, self.cost_f = self.m.stage_cost(
            self.loc,
            self.ps.coords,
            model=self.cfg.stage_model,
            alpha=self.cfg.alpha,
            t0=self.cfg.t0_stage,
            free_d=_cfg_float(self.cfg.free_d),
            ref_point=self.ref_loc,
        )
        if self.cost_f[self.next_idx] > self.cfg.free_move_threshold:
            self.ref_loc = self.loc.copy()

        # add training point (EELS at the visited particle)
        next_comp = self.meas_comp[self.next_idx]
        self.X_train = np.append(self.X_train, next_comp.reshape(1, -1), axis=0)
        y_next = np.asarray(self.f_xyz(next_comp[None, :]), float).reshape(-1)[0]
        self.y_train = np.append(self.y_train, y_next)

        self._fit_gp_and_update_norm()

        # open a new region only when the current one is exhausted
        if self._region_exhausted():
            k = self._pick_next_region()
            if k is not None:
                self.move_to_new_region(
                    center_xy=self.stage_centers[k],
                    half_size=self.cfg.region_half_size,
                )
                self.stage_mask[k] = True
                self.ref_loc = self.stage_centers[k].copy()

        self._select_next()
        self.idx = np.append(self.idx, self.next_idx)
        self._snapshot(seed_stage=False)


class SimpleBORegionExperiment(ExhaustionRegionExperiment):
    """Plain (cost-unaware) BO: score = acquisition function only."""

    def _candidate_scores(self, X_cand, active):
        mean_cand, std_cand = posterior_mean_std(self.gp, X_cand)

        acq_name = getattr(self.cfg, "acq_name", "mu")
        if acq_name == "mu":
            acq = acquisition_mu(std_cand, use_variance=False)
        elif acq_name == "mv":
            acq = acquisition_mu(std_cand, use_variance=True)
        elif acq_name == "ucb":
            beta = float(getattr(self.cfg, "ucb_beta", 2.0))
            acq = acquisition_ucb(mean_cand, std_cand, beta=beta)
        elif acq_name == "ei":
            y_best = float(np.max(self.y_train))
            xi = float(getattr(self.cfg, "ei_xi", 0.0))
            # NOTE: gp.acquisition_ei signature is (mean, std, best_f, xi)
            acq = acquisition_ei(mean_cand, std_cand, best_f=y_best, xi=xi)
        else:
            raise ValueError(f"Unknown acq_name='{acq_name}'")

        if getattr(self.cfg, "normalize_acq", True):
            acq = make_norm(acq)(acq)
        return np.asarray(acq, float)


class RandomRegionExperiment(ExhaustionRegionExperiment):
    """Uniform random choice among unvisited measured particles of the region."""

    def _candidate_scores(self, X_cand, active):
        return self._rng.random(len(active))


# ---------------------------------------------------------------------------
# Helpers for the comparison notebook
# ---------------------------------------------------------------------------
METHODS = {
    "cost_aware": TimedRegionExperiment,
    "simple_bo": SimpleBORegionExperiment,
    "random": RandomRegionExperiment,
}


def summarize_run(exp: TimedRegionExperiment) -> dict:
    """Flat, HDF5-friendly record of one run: per-snapshot metric/time arrays
    plus the full measurement state, sufficient to re-derive any plot."""
    out = {k: np.asarray(v, float) for k, v in exp.time_log.items()}
    # trajectory / state
    out["idx"] = np.asarray(exp.idx, int)
    out["ref_loc"] = np.asarray(exp.results["ref_loc"], float)
    out["measured_mask"] = np.asarray(exp.measured_mask, bool)
    out["meas_comp"] = np.asarray(exp.meas_comp, float)     # NaN = unmeasured
    out["meas_std"] = np.asarray(exp.meas_std, float)
    out["X_train"] = np.asarray(exp.X_train, float)
    out["y_train"] = np.asarray(exp.y_train, float)
    # metrics recorded by the library snapshot (MAE) for cross-checking
    out["pred_gt"] = np.asarray(exp.results["pred_gt"], float)
    out["mean_unc_results"] = np.asarray(exp.results["mean_unc"], float)
    # relative uncertainty decrease, % of the initial mean uncertainty
    unc = out["mean_unc"]
    out["unc_decrease"] = 100.0 * (unc[0] - unc) / (unc[0] + 1e-12)
    return out


def run_experiment(method: str, ps, microscope, f_xyz, loc0, cfg, comp_test=None,
                   n_iter=None, t_fov=0.02, policy_seed=None, noise_seed=None,
                   verbose_every=25):
    """
    Build, initialize and run one experiment. Returns (exp, summary).
    `noise_seed` seeds the GLOBAL numpy RNG used by Microscope.comp_meas,
    so EDS noise is reproducible.
    """
    if noise_seed is not None:
        np.random.seed(noise_seed)

    cls = METHODS[method]
    kwargs = dict(ps=ps, microscope=microscope, f_xyz=f_xyz, loc=loc0,
                  config=cfg, comp_test=comp_test)
    if method == "cost_aware":
        exp = cls(t_fov=t_fov, **kwargs)
    else:
        exp = cls(t_fov=t_fov, policy_seed=policy_seed, **kwargs)

    exp.initialize()
    n = int(cfg.n_iter if n_iter is None else n_iter)
    for it in range(n):
        exp.step()
        if verbose_every and (it + 1) % verbose_every == 0:
            lg = exp.time_log
            print(f"    [{method}] iter {it+1}/{n}  "
                  f"t={lg['t_cum'][-1]/60:.1f} min  rmse={lg['rmse'][-1]:.4f}")
    return exp, summarize_run(exp)
