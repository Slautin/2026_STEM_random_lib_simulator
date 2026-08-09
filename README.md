# STEM Random Library Simulator


Supporting codes for the **"Accelerated Materials Discovery through Random-Library Exploration by Automated Scanning Transmission Electron Microscopy" **


***Boris Slautin**, Kamyar Barakati, Utkarsh Pratiush, Christopher D. Lowe, 
Catherine C. Bodinger, Brandi M. Cossairt, Mahshid Ahmadi, Austin Houston,
Timur Bazhirov, Jaehyung Lee, Kamal Choudhary, Gerd Duscher, Sergei Kalinin*


Simulation of autonomous STEM-EELS/EDS exploration of random nanoparticle libraries. The repo compares a FOV-constrained, cost-aware Bayesian optimization policy against an exhaustive region-by-region baseline under a realistic acquisition-time budget, mapping where active learning outperforms exhaustive measurement.



## Main notebooks

- **`notebooks/simulator.ipynb`** — main article. Library generation, microscope/time model, and exploration runs with the cost-aware BO policy.
- **`notebooks/cost_aware_VS_exhaustive.ipynb`** — supplementary. Parameter sweep (t_EDS × t_EELS × library seeds) comparing BO vs exhaustive strategies; produces the difference maps and trace figures.
-  **`notebooks/feasibility_identification_SAM&classification.ipynb`** — Google Colab notebook with codes for the SAM assisted particle identification and classfication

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
