# """
# STEM_simulator
# ==============

# Simulator for random-library exploration in STEM/EDS experiments.

# Core components:
# - Particle system and spaces
# - Microscope model
# - Exploration experiment loop
# - Gaussian process surrogate
# - Visualization utilities
# """

# # ---- Core spaces & particle system ----
# from .particle_system import (
#     ParticleSystem,
#     RealSpace,
#     CombSpace,
# )

# # ---- Microscope model ----
# from .microscope import Microscope

# # ---- Experiment orchestration ----
# from .experiment import (
#     ExplorationExperiment,
#     ExperimentConfig,
# )

# # ---- Gaussian process utilities ----
# from .gp import (
#     fit_gp,
#     evaluate_gp,
# )

# # ---- Visualization helpers ----
# from .viz import (
#     plot_triplex,
#     plot_acquisition_maps,
#     plot_gp_results,
# )

# # ---- Public API ----
# __all__ = [
#     # particle_system
#     "ParticleSystem",
#     "RealSpace",
#     "CombSpace",

#     # microscope
#     "Microscope",

#     # experiment
#     "ExplorationExperiment",
#     "ExperimentConfig",

#     # gp
#     "fit_gp",
#     "evaluate_gp",

#     # viz
#     "plot_triplex",
#     "plot_acquisition_maps",
#     "plot_gp_results",
# ]

# """
# STEM_simulator package.

# Keep this file minimal while debugging imports.
# """
# __all__ = []

"""
STEM_simulator package public API.
"""

# Import submodules (NOT symbols) to avoid brittle "from .x import Y" failures
from . import particle_system as _particle_system
from . import spaces as _spaces
from . import microscope as _microscope
from . import experiment as _experiment
from . import region_experiment as _r_experiment
from . import exhaustive_region_experiment as _ex_experiment
from . import viz as _viz
from . import gp as _gp
from . import utils as _utils

# Bind public names explicitly onto the package namespace
# (these must exist inside the corresponding modules)
ParticleSystem = _particle_system.ParticleSystem

RealSpace = _spaces.RealSpace
CombSpace = _spaces.CombSpace

Microscope = _microscope.Microscope

ExplorationExperiment = _experiment.ExplorationExperiment
ExperimentConfig = _experiment.ExperimentConfig

ExperimentRegionConfig = _r_experiment.ExperimentRegionConfig
ExplorationRegionExperiment = _r_experiment.ExplorationRegionExperiment

ExperimentExhaustiveRegionConfig = _ex_experiment.ExperimentExhaustiveRegionConfig
ExhaustiveRegionExperiment = _ex_experiment.ExhaustiveRegionExperiment


plot_triplex = _viz.plot_triplex
plot_acquisition_maps = _viz.plot_acquisition_maps
plot_gp_results = _viz.plot_gp_results
plot_from_results_triplex = _viz.plot_from_results_triplex
plot_from_results_gp = _viz.plot_from_results_gp
posterior_mean_std_blur = _gp.posterior_mean_std_blur
tile_field_from_first_center = _utils.tile_field_from_first_center
default_comp_test = _utils.default_comp_test
save_dict_to_hdf5 = _utils.save_dict_to_hdf5
load_hdf5_to_dict = _utils.load_hdf5_to_dict


__all__ = [
    "ParticleSystem",
    "RealSpace",
    "CombSpace",
    "Microscope",
    "ExplorationExperiment",
    "ExperimentConfig",
    "plot_triplex",
    "plot_acquisition_maps",
    "plot_gp_results",
    "plot_from_results_triplex",
    "plot_from_results_gp",
    "posterior_mean_std_blur",
    "ExperimentRegionConfig",
    "ExplorationRegionExperiment",
    "ExperimentExhaustiveRegionConfig",
    "ExhaustiveRegionExperiment",
    "tile_field_from_first_center",
    "default_comp_test",
    "save_dict_to_hdf5",
    "load_hdf5_to_dict"
]
