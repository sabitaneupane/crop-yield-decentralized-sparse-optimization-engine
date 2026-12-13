# Decentralized Sparse Optimization Engine for Crop Yield Prediction

A small optimization engine, written from scratch in NumPy, that trains a neural network to predict crop yield (tons per hectare). The aim is to show the optimization itself, not to use a library optimizer. By the end, the engine:

1. trains the network with gradient steps (gradient descent, momentum, noise injection to escape saddle points),
2. makes the network **sparse** with an L1 proximal step (many weights become exactly 0),
3. trains across **4 regions (nodes) without sharing their data**, using consensus ADMM.

Course project for AIT 525 Theory of Optimization (Westcliff University), by Sabita Neupane.

## Data

[`sydniezhao/crop_yield`](https://huggingface.co/datasets/sydniezhao/crop_yield) on Hugging Face: 1,000,000 rows, 4 regions (North, South, East, West). If `data/crop_yield.csv` exists the code reads it; otherwise it downloads the same file (e.g. on Colab). The CSV (93 MB) is in `.gitignore`, so it is not pushed to GitHub.

## Model

MLP: 20 inputs → 64 ReLU → 32 ReLU → 1 output (3,457 parameters, kept in one flat vector `theta`). Loss: mean squared error, plus an L1 penalty on the weights for the sparse version.

## Project structure

```text
data/           crop_data.py         download, one-hot encode, split 70/15/15, standardize, split by region
models/         neural_network.py    MLP forward pass, MSE loss, backpropagation gradient
models/         linear_model.py      convex linear model (checks that ADMM = centralized)
optimization/   core_loop.py         gradient descent, perturbed gradient descent (saddle escape)
                gradient_check.py    finite-difference gradient check
                proximal.py          L1 soft-thresholding, proximal gradient descent (sparsity)
                distributed_admm.py  consensus ADMM over nodes: serial, threads or processes
                bayesian_opt.py      Gaussian process + Expected Improvement, random search
benchmarks/     problems.py          quadratic, Rosenbrock, Iris test problems
tests/          pytest unit tests
experiments/    weekN_*.ipynb        one notebook per week; they save to results/
results/        figures and CSV metrics
weekly-work/    weekN-*.ipynb        code notebook of each week (weeks 2-6; week 1 was the proposal only)
```

## Install and run

```bash
pip install -r requirements.txt
python -m pytest            # run the unit tests (29 tests)
jupyter lab experiments/    # open the experiment notebooks
```

On Google Colab:

```python
!git clone <this repo's GitHub link>
%cd crop-yield-decentralized-sparse-optimization-engine/experiments
```

All notebooks use seed 42. Experiment notebooks: `week4_benchmarks`, `week5_saddle_escape`, `week6_sparsity`, `week7_distributed_admm`, `week8_final_evaluation` (runtime, scalability, convergence rates, tuning).

## Weekly progress

| Week | Deliverable | Main result |
| --- | --- | --- |
| 1 | Proposal | Problem, model and plan |
| 2 | Update equations, step-size bounds | Linear reference model: converges for α < 2/L and diverges at 2.1/L. On the MLP, momentum gave the lowest MSE (0.096 vs 0.152 for plain GD) |
| 3 | Framework, gradient checks, baseline loops | Vectorized MLP; finite-difference gradient check passes |
| 4 | Core loop on benchmarks | Quadratic (148 iters), Rosenbrock (32,077 iters), Iris (1,437 iters) all converge |
| 5 | Multi-layer weights, saddle escape | From a zero start, plain GD is stuck at MSE 1.0; noise injection escapes to 0.087 |
| 6 | L1 proximal step | λ = 0.03: 97.4% of weights are exactly 0, and validation MSE improves (0.1085 → 0.0925) |
| 7 | Distributed consensus ADMM (4 nodes) | Convex check: ADMM = centralized to 1.1 × 10⁻¹³. Network: validation MSE 0.0957 (centralized 0.0925), 96.1% weights 0, no data shared; each region alone overfits (0.11–0.65) |
| 8 | Runtime, scalability, convergence rates, black-box tuning | Processes 3.1× faster than serial; 1 → 8 nodes: 89 → 22 ms per round, same answer; GD rate 0.900 (theory 0.90); ADMM convex rate 0.902 per round; 200 rounds: validation MSE 0.084 with 18 non-zero weights. Bayesian optimization did not beat random search on 2 settings |
