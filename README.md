# Physics-Informed Graph Attention Networks for Structural Health Monitoring

Fault detection on an aircraft wing sensor network using a hybrid **Spectral CNN + Graph Attention Network (GAT) + Physics-Informed Neural Network (PINN)** framework.

B.Tech Thesis Project, Dept. of Industrial and Systems Engineering, IIT Kharagpur
Supervisor: Prof. Jhareswar Maiti

## Overview

Traditional data-driven SHM models treat sensors independently and ignore the physics governing structural response, which limits generalization. This project models the wing's sensor network as a graph and constrains training with structural-dynamics equations.

- **Graph formulation** — sensors as nodes, with a hybrid adjacency combining geometric proximity and a learnable component
- **Spectral CNN** — extracts frequency-domain features from FFT sensor spectra
- **GAT** — attention-based multi-sensor fusion over the sensor graph
- **PINN** — physics-residual loss from `Mω²u + Ku = f`, plus graph-Laplacian smoothness regularization

## Dataset

Hawk aircraft starboard wing vibration dataset (multi-sensor, full-scale structural testing).
Classes: Healthy, CTE (crack at trailing edge), RLE (root leading edge), TLE (tip leading edge).

Drive link for dataset: https://drive.google.com/drive/folders/1lz_lqEjO5aTppZrpkxmv1OQBS_XVZfKV?usp=sharing

## Results

Leave-One-Out Cross Validation, PINN-GAT vs. GAT baseline:

| Task | Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Binary | GAT | 0.9583 | 0.9310 | 1.000 | 0.9643 |
| Binary | **PINN-GAT** | **0.9792** | 0.9643 | 1.000 | **0.9818** |
| Multi-class | GAT | 0.7917 | 0.8424 | 0.7381 | 0.7204 |
| Multi-class | **PINN-GAT** | **0.8333** | 0.7845 | 0.7778 | **0.7680** |

Physics-informed constraints improve both tasks over the purely data-driven baseline.

## Additional Analysis

- **Uncertainty estimation** — Monte Carlo Dropout over stochastic forward passes
- **Sensor importance** — adjacency-based and ablation-based ranking of sensor contribution
- **Hyperparameter tuning** — Optuna, maximizing macro F1 on the validation set

## Stack

Python · PyTorch · PyTorch Geometric · NumPy · SciPy · Optuna · Matplotlib

## Usage

The full pipeline — preprocessing, graph construction, model definitions, training, and evaluation — is in `notebook.ipynb`. Open it in Jupyter or Google Colab and run the cells in order.

```bash
pip install torch torch-geometric numpy scipy optuna matplotlib
jupyter notebook notebook.ipynb
```

## Related Work

Phase I of this thesis applied Spatio-Temporal GNNs (LSTM + GAT) to bearing fault diagnosis on the CWRU dataset, improving cross-load generalization from 78.99% to 94.90% accuracy.
