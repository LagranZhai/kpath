# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Crucial Guidelines & Research Constraints

- **Research Objective**: Investigating the capability of frozen Graph Neural Networks (GNNs) to solve the colorful $k$-path problem.
- **Core Principle**: **Do NOT modify core model architecture/code** (e.g., inside `models.py`) unless explicitly permitted. However, you are free to modify file/saving paths, training hyperparameters, early stopping patience, data generation configs, and utility functions.
- **File Exclusions**: Ignore and do not track/commit any `.pt` or `.pth` files (they represent large generated graph datasets and saved model checkpoints).

## Commonly Used Commands

- **Run GNN Experiments**:
  ```bash
  python run_experiment.py
  ```
- **Run Probe/Notebook Experiments**:
  Open and run all cells in `exp.ipynb` (which imports `probe_experiment.py` and coordinates linear probe training/evaluation).
- **Clean Workspace PyCache**:
  ```bash
  find . -type d -name "__pycache__" -exec rm -r {} +
  ```

## High-Level Architecture & Structure

This codebase facilitates comparative experiments between Frozen GNNs and fully trained GNNs, along with layer-wise representation probing on the colorful $k$-path problem.

- **`models.py`**: Custom Message-Passing Layer (`CustomGNNLayer`) and GNN model (`MyGNN`). Supports parameter freezing, weight sharing, Jumping Knowledge (JK) connections, Layer Normalization, and multi-layer perceptron (MLP) readout.
- **`dp_algorithm.py`**: Bitmask Dynamic Programming for colorful $k$-path.
  - `selfdp`: Standard bitmask DP for graph node labeling (ground truth).
  - `selfdp3`: Optimized DP with subset/color list-tracking specifically designed for linear probing.
- **`dataset.py`**: Graph generation and PyTorch Geometric `PathDataset` creation. Features a caching design that preloads all generated graphs into RAM for 100x I/O speedup.
- **`training.py`**: Training loop supporting learning rate scheduling (`ReduceLROnPlateau`), early stopping based on validation accuracy, and checkpointing of the trained/initial models, loss, and learning rate history.
- **`run_experiment.py`**: Main experiment runner configuring/running Frozen GNN vs. Train All parameters.
- **`probe_experiment.py`**: Helper functions to extract internal layer representations from `MyGNN` and train/validate linear probes to identify which color subsets are preserved in intermediate representations.
