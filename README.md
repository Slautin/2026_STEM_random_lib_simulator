# STEM Random Library Simulator

Simulation of autonomous STEM-EELS/EDS exploration of random nanoparticle libraries. The repo compares a FOV-constrained, cost-aware Bayesian optimization policy against an exhaustive region-by-region baseline under a realistic acquisition-time budget, mapping where active learning outperforms exhaustive measurement.



## Main notebooks

- **`notebooks/simulator.ipynb`** — main article. Library generation, microscope/time model, and exploration runs with the cost-aware BO policy.
- **`notebooks/cost_aware_VS_exhaustive.ipynb`** — supplementary. Parameter sweep (t_EDS × t_EELS × library seeds) comparing BO vs exhaustive strategies; produces the difference maps and trace figures.
-  **`notebooks/cost_aware_VS_exhaustive.ipynb`** — Google Colab notebook with the codes for the V. Experimental Feasibility section.

## Structure

```
STEM_simulator/          # core package
  particle_system.py     # nanoparticle library generation
  spaces.py              # real-space / composition-space definitions
  microscope.py          # measurement + noise model
  experiment.py          # basic BO exploration loop
  region_experiment.py   # FOV-constrained, cost-aware BO policy
  exhaustive_region_experiment.py  # exhaustive baseline
  gp.py                  # GP surrogate (BoTorch)
  viz.py, utils.py       # plotting, HDF5 I/O
notebooks/results/       # saved runs (.h5) and figures
```

## License

MIT — see [LICENSE](LICENSE).
