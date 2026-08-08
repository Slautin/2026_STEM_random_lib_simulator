# STEM Random Library Simulator

Simulation of autonomous STEM-EELS/EDS exploration of random nanoparticle libraries. The repo compares a FOV-constrained, cost-aware Bayesian optimization policy against an exhaustive region-by-region baseline under a realistic acquisition-time budget, mapping where active learning outperforms exhaustive measurement.

## Main notebooks

- **`notebooks/simulator.ipynb`** — main article. Library generation, microscope/time model, and exploration runs with the cost-aware BO policy.
- **`notebooks/cost_aware_VS_exhaustive.ipynb`** — supplementary. Parameter sweep (t_EDS × t_EELS × library seeds) comparing BO vs exhaustive strategies; produces the difference maps and trace figures.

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

## Reproducing results

1. Install dependencies:
   ```
   pip install numpy scipy matplotlib torch botorch gpytorch scikit-learn h5py imageio jupyter
   ```
2. Run `simulator.ipynb` for single-run demonstrations (main article figures).
3. Run `cost_aware_VS_exhaustive.ipynb` for the BO-vs-exhaustive sweep (supplementary figures). Full sweeps take hours; precomputed results are in `notebooks/results/`.

Libraries are regenerated from seeds, so runs are reproducible without the large `.h5` files.

## License

MIT — see [LICENSE](LICENSE).
