# Decentralized Sparse Optimization Engine for Crop-Yield Prediction

Course project for AIT 525 Theory of Optimization (Westcliff University), by Sabita Neupane.

## Project idea

Crop-yield records are held by separate regions that cannot share them. This project builds an optimization engine from scratch in NumPy that trains one shared neural network for four regions without moving any data (consensus ADMM), makes most of its weights exactly zero (L1 proximal step), and checks every step against optimization theory.

## Weekly work

| Week | Work |
| --- | --- |
| 1 | Project proposal: problem, model and plan |
| 2 | Gradient-descent update equations and step-size bounds |
| 3 | Optimization engine framework with hand-written gradients and gradient checks |
| 4 | Core training loop tested on benchmark problems |
| 5 | Multi-layer network and saddle-point escape |
| 6 | L1 proximal step for sparse weights |
| 7 | Decentralized training across four regions with consensus ADMM |
| 8 | Runtime, scalability and convergence-rate evaluation; final paper and symposium |

## Run

```bash
pip install -r requirements.txt
python -m pytest              # 42 unit tests
python examples/tour.py       # example run of every piece of the engine
```
