import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


class ParticleSystem:
    def __init__(self, elements) -> None:
        self.compositions = None
        self.cs_coords = None
        self.sizes = None
        self.coords = None
        self.elements = elements
        self.system_type = len(elements)
        self._pca2 = None

    #--------------------
    #comb. space sampling
    #--------------------
    @staticmethod
    def simplex_grid(N, step):
        k = int(round(1 / step))
        grids = np.indices((k+1,) * N)
        grid_flat = grids.reshape(N, -1).T
        mask = (grid_flat.sum(axis=1) == k)
        return grid_flat[mask] / k
    
    @staticmethod
    def simplex_random(N, n_points):
        return np.random.dirichlet(alpha=np.ones(N), size=n_points)
    
    @staticmethod
    def simplex_dirichlet(N, n_points, alpha=None):
        if alpha is None:
            alpha = np.ones(N)
        return np.random.dirichlet(alpha=alpha, size=n_points)
    
    #--------------------
    #real space sampling
    #--------------------
    @staticmethod
    def sample_uniform_circle(radius, n_points):
        theta = 2 * np.pi * np.random.rand(n_points)
        r = radius * np.sqrt(np.random.rand(n_points))
        return np.vstack([r*np.cos(theta), r*np.sin(theta)]).T

    @staticmethod
    def sample_uniform_square(half_size, n_points):
        x = np.random.uniform(-half_size, half_size, n_points)
        y = np.random.uniform(-half_size, half_size, n_points)
        return np.vstack([x, y]).T
    
    def place_nonoverlapping(self, proposal_fn, radii, max_tries=5000):
        coords = np.zeros((len(radii), 2), float)
        for i, r in enumerate(radii):
            for _ in range(max_tries):
                p = proposal_fn(1)[0]
                if i == 0:
                    coords[i] = p
                    break
                d = np.linalg.norm(coords[:i] - p, axis=1)
                if np.all(d >= (radii[:i] + r) - 1e-12):
                    coords[i] = p
                    break
            else:
                raise RuntimeError(f"Could not place particle {i} without overlap.")
        return coords

    #--------------------
    #simplex projection
    #--------------------
    def fit_projection(self, compositions=None):
        if compositions is None:
            compositions = self.compositions
        compositions = np.asarray(compositions)
        D = compositions.shape[1]
        if D <= 3:
            self._pca2 = None
            return
        self._pca2 = PCA(n_components=2).fit(compositions)

    @staticmethod
    def simplex_spatial(coords, N_el, cs):
        """Compositions correlated with real-space position via smooth random fields."""
        coords = np.asarray(coords)
        lo, hi = coords.min(0), coords.max(0)

        # one smooth field per element: sum of random Gaussian bumps
        centers = np.random.uniform(lo, hi, size=(N_el, cs.spatial_K, 2))
        widths  = np.random.uniform(0.5, 1.5, size=(N_el, cs.spatial_K)) * cs.spatial_scale
        amps    = np.random.normal(0, 1, size=(N_el, cs.spatial_K))

        d2 = np.sum((coords[:, None, None, :] - centers[None])**2, axis=-1)   # (M, N_el, K)
        g  = np.sum(amps * np.exp(-0.5 * d2 / widths**2), axis=-1)            # (M, N_el)

        # local mean composition (softmax) -> per-particle Dirichlet
        logits = cs.spatial_strength * g
        base = np.exp(logits - logits.max(1, keepdims=True))
        base /= base.sum(1, keepdims=True)
        alpha = cs.spatial_conc * base + cs.alpha_floor

        return np.vstack([np.random.dirichlet(a) for a in alpha])

    
    def project_to_2d(self, compositions=None):
        if compositions is None:
            compositions = self.compositions
        compositions = np.atleast_2d(np.asarray(compositions))
        D = compositions.shape[1]

        if D == 3:
            x, y, z = compositions[:, 0], compositions[:, 1], compositions[:, 2]
            A = np.array([1.0, 0.0])
            B = np.array([0.0, 0.0])
            C = np.array([0.5, np.sqrt(3)/2])
            return np.outer(x, A) + np.outer(y, B) + np.outer(z, C)

        if D == 2:
            return compositions

        if self._pca2 is None:
            self.fit_projection(self.compositions)
        return self._pca2.transform(compositions)
    
    #---------------
    #sampling
    #---------------
    @staticmethod
    def sample_indices(base, N):
        base = np.asarray(base)
        if N <= len(base):
            return np.random.choice(base, size=N, replace=False)
        extra = np.random.choice(base, size=N - len(base), replace=True)
        idx = np.concatenate([base, extra])
        np.random.shuffle(idx)
        return idx
    
    # def generate_library(self, real_space, comb_space, N=100):
    #     if comb_space.sampling == "grid":
    #         comps = self.simplex_grid(len(self.elements), comb_space.step)
    #         idx = self.sample_indices(np.arange(len(comps)), N)
    #         self.compositions = comps[idx]
    #     elif comb_space.sampling == "random":
    #         self.compositions = self.simplex_random(len(self.elements), N)
    #     elif comb_space.sampling == "dirichlet":
    #         self.compositions = self.simplex_dirichlet(len(self.elements), N, alpha=comb_space.alpha)
    #     else:
    #         raise ValueError("Unknown comb_space.sampling")

    #     self.fit_projection(self.compositions)
    #     self.cs_coords = self.project_to_2d(self.compositions)

    #     radii = np.random.normal(real_space.size_mu, real_space.size_sigma, N)
    #     radii = np.clip(radii, 0.0, None)

    #     if real_space.distr == "uniform":
    #         proposal_fn = lambda n: self.sample_uniform_circle(real_space.radius, n)
    #     elif real_space.distr == "uniform_square":
    #         proposal_fn = lambda n: self.sample_uniform_square(real_space.half_size, n)
    #     else:
    #         raise ValueError("Unknown real_space.distr")

    #     self.coords = self.place_nonoverlapping(proposal_fn, radii)
    #     self.sizes = radii

    def generate_library(self, real_space, comb_space, N=100):
        # --- real space FIRST (spatial mode needs coords) ---
        radii = np.clip(np.random.normal(real_space.size_mu, real_space.size_sigma, N), 0.0, None)
        if real_space.distr == "uniform":
            proposal_fn = lambda n: self.sample_uniform_circle(real_space.radius, n)
        elif real_space.distr == "uniform_square":
            proposal_fn = lambda n: self.sample_uniform_square(real_space.half_size, n)
        else:
            raise ValueError("Unknown real_space.distr")
        self.coords = self.place_nonoverlapping(proposal_fn, radii)
        self.sizes = radii

        # --- compositions ---
        if comb_space.sampling == "grid":
            comps = self.simplex_grid(len(self.elements), comb_space.step)
            self.compositions = comps[self.sample_indices(np.arange(len(comps)), N)]
        elif comb_space.sampling == "random":
            self.compositions = self.simplex_random(len(self.elements), N)
        elif comb_space.sampling == "dirichlet":
            self.compositions = self.simplex_dirichlet(len(self.elements), N, alpha=comb_space.alpha)
        elif comb_space.sampling == "spatial":
            self.compositions = self.simplex_spatial(self.coords, len(self.elements), comb_space)
        else:
            raise ValueError("Unknown comb_space.sampling")

        self.fit_projection(self.compositions)
        self.cs_coords = self.project_to_2d(self.compositions)


    # -----------------------------
    # Region queries on ground-truth coords
    # -----------------------------
    def select_region_by_bbox(self, center_xy, half_size):
        """
        Ground-truth query: indices of particles inside an axis-aligned bbox.

        Parameters
        ----------
        center_xy : array-like, shape (2,)
        half_size : float
            half side length of the box

        Returns
        -------
        idx : (M,) ndarray of int
        """
        center_xy = np.asarray(center_xy, float).reshape(1, 2)
        h = float(half_size)

        dx = np.abs(self.coords[:, 0] - center_xy[0, 0])
        dy = np.abs(self.coords[:, 1] - center_xy[0, 1])
        return np.where((dx <= h) & (dy <= h))[0]
    
    def select_region_by_radius(self, center_xy, radius):
        """
        Ground-truth query: indices of particles inside a circle.

        Parameters
        ----------
        center_xy : array-like, shape (2,)
        radius : float

        Returns
        -------
        idx : (M,) ndarray of int
        """
        center_xy = np.asarray(center_xy, float).reshape(1, 2)
        r = float(radius)
        d = np.linalg.norm(self.coords - center_xy, axis=1)
        return np.where(d <= r)[0]
    
    @staticmethod
    def get_domain_bounds(real_space):
        """
        Bounds used ONLY for proposing scan centers (planning).
        This is not "what is known"; it is the physical stage domain.

        Returns xmin, xmax, ymin, ymax.
        """
        distr = real_space.distr

        if distr == "uniform":  # circle centered at (0,0)
            R = float(real_space.radius)
            return -R, R, -R, R

        if distr in ("uniform_square", "random"):
            # 'random' gaussian has infinite support; we treat half_size as the usable stage window
            H = float(real_space.half_size)
            return -H, H, -H, H

        raise ValueError(f"Unknown real_space.distr='{distr}'")
    

    def candidate_scan_centers_grid(self, real_space, step):
        """
        Generate candidate scan centers over the stage domain.

        This is used by Experiment to choose where to move/scan NEXT,
        without using particle knowledge.

        Parameters
        ----------
        real_space : RealSpace
        step : float

        Returns
        -------
        centers : (M,2) ndarray
        """
        step = float(step)
        if step <= 0:
            raise ValueError("step must be > 0")

        xmin, xmax, ymin, ymax = self.get_domain_bounds(real_space)

        xs = np.arange(xmin, xmax + 0.5 * step, step)
        ys = np.arange(ymin, ymax + 0.5 * step, step)
        X, Y = np.meshgrid(xs, ys, indexing="xy")
        centers = np.stack([X.ravel(), Y.ravel()], axis=1)

        # If the physical domain is a circle, only allow centers inside it
        if real_space.distr == "uniform":
            R = float(real_space.radius)
            centers = centers[np.linalg.norm(centers, axis=1) <= R]

        return centers
    

