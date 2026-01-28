import json
import numpy as np
from importlib import resources

from .gp import posterior_mean_std


class Microscope:
    def __init__(self, 
                 sample_system,
                 stage_speed = 10e-6,
                 free_d = 15e-6,
                 stage_t0 = 5,
                 stage_model='time',
                 stage_alpha = 1):
        
        self.sample_system = sample_system
        self.stage_speed = stage_speed
        self.stage_t0 = stage_t0
        self.free_d = free_d
        self.stage_model = stage_model
        self.stage_alpha = stage_alpha

        ESX_PATH = resources.files("STEM_simulator") / "EDX_elements_sens.json"

        with ESX_PATH.open("r") as f:
            self.eds_model = json.load(f)

        self.eds_dl = {
            row["element"]: row
            for row in self.eds_model
        }

        self._dl0 = np.array(
            [self.eds_dl[e]["STEM_DL_at_percent"] for e in self.sample_system.elements],
            dtype=float
        )
        self._t0 = np.array(
            [self.eds_dl[e]["acquisition_s"] for e in self.sample_system.elements],
            dtype=float
)

    #composition's array
    def measure_eds(self, comp, t=1.0):
        if self.sample_system is None:
            raise ValueError("Define a sample system first!")

        # detection limits / uncertainties per component (D,)
        #dl0 = np.array([self.eds_dl[e]["STEM_DL_at_percent"] for e in self.sample_system.elements], dtype=float)
        #t0  = np.array([self.eds_dl[e]["acquisition_s"]     for e in self.sample_system.elements], dtype=float)
        dl  = self._dl0 * np.sqrt(self._t0 / t)  # (D,)

        comp = np.asarray(comp, dtype=float)
        comp_2d = np.atleast_2d(comp)  # (N, D)

        comp_meas = np.zeros_like(comp_2d)
        unc_meas  = np.zeros_like(comp_2d)

        for i in range(comp_2d.shape[0]):
            cm, um = self.comp_meas(comp_2d[i], dl)   # expects (D,), (D,)
            comp_meas[i] = cm
            unc_meas[i]  = um

        comp_meas = np.clip(comp_meas, 0.0, None)
        s = comp_meas.sum(axis=1, keepdims=True)
        s = np.where(s <= 1e-12, 1.0, s)
        comp_meas = comp_meas / s

        # return shape consistent with input
        if comp.ndim == 1:
            return comp_meas[0], unc_meas[0]
        return comp_meas, unc_meas
    
    #single composition, defined by the index
    def make_eds(self, index=0, t=1.0):
        comp = self.sample_system.compositions[index]
        return self.measure_eds(comp, t=t)
    
    def measure_eds_by_index(self, indices, t=1.0):
        idx = np.atleast_1d(indices).astype(int)
        comp = self.sample_system.compositions[idx]
        return self.measure_eds(comp, t=t)
        
    
    @staticmethod
    def comp_meas(comp, dl):
        comp_meas = np.empty_like(comp)
        unc_meas  = np.empty_like(comp)

        mask_below = comp < dl
        sigma = dl / 3

        # below DL
        comp_meas[mask_below] = np.random.uniform(0, dl[mask_below])
        unc_meas[mask_below]  = dl[mask_below]

        # above DL
        comp_meas[~mask_below] = np.random.normal(comp[~mask_below], sigma[~mask_below])
        unc_meas[~mask_below]  = sigma[~mask_below]

        return comp_meas, unc_meas
    
    # def stage_cost(self, p1, p2, ref_point=None, model=None, alpha=None, t0=None, free_d=None):
    #     if ref_point is None:
    #         ref_point = p1

    #     model  = self.stage_model if model is None else model
    #     alpha  = self.stage_alpha if alpha is None else alpha
    #     t0     = self.stage_t0 if t0 is None else t0
    #     free_d = self.free_d if free_d is None else free_d
    #     v      = self.stage_speed

    #     p1 = np.asarray(p1, float)
    #     p2 = np.asarray(p2, float)
    #     if p2.ndim == 1:
    #         p2 = p2[None, :]

    #     d = np.linalg.norm(p2 - p1, axis=1)
    #     d_ref = np.linalg.norm(p2 - np.asarray(ref_point, float), axis=1)

    #     if model == "distance":
    #         cost = d*alpha
    #     elif model == "time":
    #         cost = (t0 + d / v)*alpha
    #     else:
    #         raise ValueError(f"Unknown model '{model}'")

    #     # "inside FOV": no travel penalty, but still overhead
    #     cost = np.where(d_ref <= free_d, 1, cost)

    #     # return scalar if input was single point
    #     if cost.size == 1:
    #         return float(d[0]), float(cost[0])
    #     return d, cost

    def stage_cost(self, p1, p2, ref_point=None, model=None, alpha=None, t0=None, free_d=None):
        if ref_point is None:
            ref_point = p1

        model  = self.stage_model if model is None else model
        alpha  = self.stage_alpha if alpha is None else alpha
        t0     = self.stage_t0 if t0 is None else t0
        free_d = self.free_d if free_d is None else free_d
        v      = self.stage_speed

        p1 = np.asarray(p1, float)
        p2 = np.asarray(p2, float)
        ref_point = np.asarray(ref_point, float)

        if p2.ndim == 1:
            p2 = p2[None, :]

        d = np.linalg.norm(p2 - p1, axis=1)

        if model == "distance":
            cost = d * alpha
        elif model == "time":
            cost = (t0 + d / v) * alpha
        else:
            raise ValueError(f"Unknown model '{model}'")

        # inside square FOV: half-size = free_d
        inside_square = np.all(np.abs(p2 - ref_point) <= free_d, axis=1)
        cost = np.where(inside_square, 1.0, cost)

        # return scalar if input was single point
        if cost.size == 1:
            return float(d[0]), float(cost[0])
        return d, cost
    
    @staticmethod
    def renormalize_worst_component(comp, sigma):

        comp = np.asarray(comp, float)
        sigma = np.asarray(sigma, float)

        M, N = comp.shape

        comp_new = comp.copy()
        sigma_new = sigma.copy()

        worst_idx = np.argmax(sigma, axis=1)
        all_idx = np.arange(N)

        for i in range(M):
            w = worst_idx[i]
            others = all_idx[all_idx != w]

            S = comp_new[i, others].sum()

            if S <= 1.0:
                # Normal case: recompute worst
                comp_new[i, w] = 1.0 - S
                sigma_new[i, w] = np.sqrt(np.sum(sigma_new[i, others]**2))
            else:
                # Invalid composition: scale others, set worst = 0
                comp_new[i, others] = comp_new[i, others] / S
                comp_new[i, w] = 0.0

                # Propagate uncertainties: set worst = 0 with σ=0 (boundary)
                sigma_new[i, w] = np.sqrt(np.sum(sigma_new[i, others]**2))

        return comp_new, sigma_new
    
    @staticmethod
    def V_stay(
        n_total: int,
        n_measured: int,
        acq_values_unmeasured: np.ndarray,
        *,
        batch_size: int = 1,
    ) -> float:
        """
        Development version of V_stay.
        """
        n_total = int(n_total)
        n_measured = int(n_measured)

        if n_total <= 0:
            return 0.0

        # remaining fraction
        R = (n_total - n_measured) / n_total
        R = float(np.clip(R, 0.0, 1.0))

        acq = np.asarray(acq_values_unmeasured, dtype=float)
        if acq.size == 0 or R <= 0.0:
            return 0.0

        B = int(max(1, batch_size))
        B = min(B, acq.size)

        # internal gain: best (or top-B) acquisition in current region
        if B == 1:
            G_in = float(np.max(acq))
        else:
            G_in = float(np.sum(np.sort(acq)[-B:]))

        return R * G_in
    
    @staticmethod
    def novelty_scores(comps, seen_comps, d0):
        comps = np.asarray(comps, float)
        if seen_comps is None or len(seen_comps) == 0:
            return np.ones(len(comps), dtype=float)
        
        seen = np.asarray(seen_comps, float)
        dists = np.linalg.norm(comps[:, None, :] - seen[None, :, :], axis=2)
        dmin = np.min(dists, axis=1)
        return 1.0 - np.exp(-dmin / (d0 + 1e-12))
    
    def expected_gain_new_region_mc(self,
        gp, #gp model
        *,
        acq_fn, #acqusition function
        comp_sampler, #sampling composition from the space
        area, #area of the new region
        rho, # density of particles
        d0,  # stage limits for the entire "sample"
        seen_comps=None, #composition that we already explored
        lambda_nov=0.0, #weight for te novelty
        n_mc=500, #number of MC runs
        seed=None,
    ):
        rng = np.random.default_rng() if seed is None else np.random.default_rng(seed)

        

        #sampling number of the particle in the new region
        lam = float(rho) * float(area)

        gains = []
        for _ in range(int(n_mc)):
            N = rng.poisson(lam)
            if N <= 0:
                gains.append(0.0)
                continue

            #sampling compositions
            comps = comp_sampler(N)
            mean_cand, std_cand = posterior_mean_std(gp, comps)
            acq = np.array([acq_fn(c) for c in std_cand], dtype=float)
            self.acq1 = acq
            

            if lambda_nov > 0.0:
                nov = self.novelty_scores(comps, seen_comps, d0=d0)
                acq = acq * (1.0 + lambda_nov * nov)

            gains.append(float(np.max(acq)))
        return float(np.mean(gains))

    def V_switch(
        self,
        gp,
        *,
        V_stay,
        t_meas,
        cost_move,     # np.ndarray, shape (K,)
        t_eds,
        alpha,
        acq_fn,
        comp_sampler,
        area,          # np.ndarray, shape (K,)
        rho,
        d0,
        seen_comps=None,
        lambda_nov=0.0,
        n_mc=200,
        seed = 123,
    ):
        """
        Development V_switch with multiple candidate regions.
        Returns:
            V_switch_max, best_region_index, per_region_values
        """
        #rng = np.random.default_rng() if seed is None else np.random.default_rng(seed)

        cost_move = np.asarray(cost_move, float)
        area = np.asarray(area, float)

        assert cost_move.shape == area.shape, "cost_move and area must have same shape"
        K = area.size

        V_switch_all = np.zeros(K, dtype=float)

        gain_rate_stay = float(V_stay) / max(float(t_meas), 1e-12)

        for j in range(K):
            # Expected gain for candidate region j
            E_gain_j = self.expected_gain_new_region_mc(
                gp = gp,
                acq_fn=acq_fn,
                comp_sampler=comp_sampler,
                area=area[j],
                rho=rho,
                seen_comps=seen_comps,
                lambda_nov=lambda_nov,
                d0=d0,
                n_mc=n_mc,
                seed=seed,
            )

            # Switching time for region j
            t_switch_j = float(cost_move[j]) + float(alpha) * float(t_eds)

            # Opportunity cost
            lost_gain_j = t_switch_j * gain_rate_stay

            # Final switch value for region j
            V_switch_all[j] = E_gain_j - lost_gain_j

        #best_idx = int(np.argmax(V_switch_all))
        return V_switch_all

        
        

        


        










