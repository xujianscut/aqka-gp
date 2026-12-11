# Active quantum kernel acquisition for Gaussian process regression

Code and data for the paper *Active quantum kernel acquisition for Gaussian process regression*
(J. Xu, A. Miroszewski, J. Paisley, D. Zeng, Q. Zhao).

AQKA-GP spends a fixed shot budget on the entries of a quantum kernel matrix in two stages: a uniform first stage
estimates how sensitive the Gaussian process is to each entry, and a Neyman rule places the remaining shots.

## Reproduce the tables and figures

```
pip install -r requirements.txt
mkdir -p out/Figures
python gen.py out          # reads the stored results, writes out/tables/*.tex and out/Figures/*.pdf
```

This takes about a minute and needs no simulation. Figure 1 is produced by `archive/fig_kernel_heatmaps.py`.

## Contents

| Files | Content |
|---|---|
| `core.py`, `data.py` | allocators, sensitivities, regularizers; synthetic, tabular and quantum problems |
| `main.py` -> `classic.json`, `quantum.json` | 40-seed runs on the six RBF problems and on simulated quantum kernels |
| `extra.py` -> `floor.json` | uniform floor and warm-up fractions |
| `curve.py` -> `curve.json` | test error against the regularizer; concentration of the sensitivity |
| `mech.py`, `mech2.py` -> `mech.json`, `mech2.json` | 100-seed controls (redrawn outcomes, independent and exact sensitivities, other weights), alignment, linearization error, decomposition of the likelihood error |
| `hyper_sweep.py` -> `hyper_sweep.json` | bandwidth learning with 100 seeds |
| `yacht.py`, `xgb.py` | heavy-tailed dataset; gradient-boosted tree reference |
| `check_props.py` | numerical check of the propositions on adaptive counts, perturbation and alignment |
| `check_qiskit.py` | check of the statevector kernels against Qiskit |
| `archive/phase0*.py`, `.npz`, `.json` | ten-seed runs with all allocators, design variants, projection and spectrum, downstream tasks |
| `archive/hw_*`, `archive/online_*`, `archive/gp_hw_*` | hardware scripts and records |

Rerun a simulation with, for example, `python main.py classic 40 classic.json` or `python mech.py 100 mech.json`.
The tabular datasets are downloaded from OpenML and scikit-learn at run time and are not redistributed here.

## Hardware records (`ibm_kawasaki`)

| Experiment | Available here |
|---|---|
| 20 training points, seeds 500-502 | shots and counts per pair for every submission, estimated and exact kernels, labels, errors |
| 80 training points, seeds 702-705 | per-seed errors and shot totals, including the uniform run of the session of seed 704 that was interrupted and then repeated in full |
| 80 training points, pilot seeds 700-701 | not archived; only the values reported in the paper |
| 50 training points, eight seeds | not archived; only the values reported in the paper |

Running the hardware scripts requires an IBM Quantum account (`QISKIT_IBM_TOKEN`, `AQKA_INSTANCE`, `AQKA_BACKEND`).

## License

MIT
