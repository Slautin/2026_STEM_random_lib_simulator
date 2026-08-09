**Reviewer comment (Code and reproducibility):**

> 1. README documentation. The repository currently contains only a minimal README. It would be beneficial to include installation instructions, a description of the repository structure, the required input data, and clear guidance on how to execute the scripts and reproduce the reported results.
> 2. Dependency specification. The repository does not provide a dependency specification (e.g., requirements.txt, pyproject.toml, or a Conda environment file). Including a versioned list of the required Python packages would help ensure that the computational environment can be reproduced consistently.

**Response:**

We thank the reviewer for these suggestions and have revised the repository accordingly.

1. *README documentation.* The README has been substantially expanded. It now includes (i) step-by-step installation instructions; (ii) a description of the repository structure, with the role of each module in the `STEM_simulator` package; (iii) a section on input data, clarifying that no external data are required — nanoparticle libraries are generated programmatically from a random seed, and the only bundled data file is the per-element EDS sensitivity table shipped with the package; and (iv) explicit guidance on reproducing the reported results, indicating which notebook produces which figures. Because the full parameter sweep (48 acquisition-parameter combinations × 10 library seeds × 2 strategies × 2 composition cases) is compute-intensive, we additionally provide the precomputed sweep outputs as HDF5 files in `notebooks/results/`, so that all analysis and figure-generation cells can be executed directly, and independently verified, without re-running the sweep.

2. *Dependency specification.* The repository now includes a full dependency specification in two complementary forms: a `pyproject.toml` that makes `STEM_simulator` an installable Python package (`pip install -e .`) with its core dependencies (numpy, matplotlib, torch, gpytorch, botorch, scikit-learn, h5py) and optional extras for the notebooks and the SAM segmentation workflow; and a `requirements.txt` pinning the exact package versions (with the Python version) used to produce the reported results, ensuring the computational environment can be reproduced consistently.
