"""
examples/train_crop_regions.py - train the sparse crop-yield network across the 4 regions.

Each region (North, South, East, West) keeps its own training rows; only model
vectors are exchanged (consensus ADMM). Uses data/crop_yield.csv if it exists,
otherwise downloads it from Hugging Face (93 MB, once per run).

    python examples/train_crop_regions.py                      # 100 rounds, threads (paper: Table IV)
    python examples/train_crop_regions.py --rounds 200         # the 200-round model in the paper
    python examples/train_crop_regions.py --backend process    # one process per region
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the project folder

from data import crop_data                                    # noqa: E402
from models import neural_network                             # noqa: E402
from optimization import distributed_admm, proximal           # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=100, help="ADMM rounds (default 100)")
    parser.add_argument("--backend", default="thread", choices=["serial", "thread", "process"])
    parser.add_argument("--lam", type=float, default=0.03, help="L1 strength lambda (default 0.03)")
    parser.add_argument("--rho", type=float, default=1.0, help="ADMM penalty rho (default 1.0)")
    args = parser.parse_args()

    print("Loading data ...")
    nodes, (X_val, y_val), (X_test, y_test), columns = crop_data.load_crop_data_by_region()
    for region, (X, y) in nodes.items():
        print(f"  {region:5s} node: {len(y):,} training rows (they never leave the node)")

    mask = proximal.weight_mask(neural_network.layer_sizes)
    print(f"\nConsensus ADMM: lambda {args.lam}, rho {args.rho}, 10 local steps of 0.02, "
          f"{args.rounds} rounds, backend '{args.backend}'")
    start = time.perf_counter()
    z, history = distributed_admm.consensus_admm(
        nodes, neural_network.init_theta(), args.lam, mask, rho=args.rho, step_size=0.02,
        local_steps=10, rounds=args.rounds, backend=args.backend)
    seconds = time.perf_counter() - start

    print(f"\n{'round':>6} {'train MSE':>10} {'primal r':>9} {'non-zero weights':>17} {'ms / round':>11}")
    for k in sorted(set(list(range(0, args.rounds, max(1, args.rounds // 10))) + [args.rounds - 1])):
        print(f"{k + 1:>6} {history['loss'][k]:>10.4f} {history['primal_residual'][k]:>9.3f} "
              f"{history['nonzeros'][k]:>17,} {1000 * history['round_time'][k]:>11.1f}")

    # An input is still used only if a chain of non-zero weights connects it to the output (as in Week 6)
    (W1, _), (W2, _), (W3, _) = neural_network.unpack(z)
    layer2_alive = W3[:, 0] != 0
    layer1_alive = (W2[:, layer2_alive] != 0).any(axis=1)
    kept = [name for name, row in zip(columns, W1) if np.any(row[layer1_alive] != 0)]
    print(f"\nValidation MSE   {neural_network.loss_mse(z, X_val, y_val):.4f}")
    print(f"Test MSE         {neural_network.loss_mse(z, X_test, y_test):.4f}")
    print(f"Non-zero weights {history['nonzeros'][-1]} of {mask.sum():,} "
          f"({100 * (1 - history['nonzeros'][-1] / mask.sum()):.1f}% exactly zero)")
    print(f"Inputs with a path to the output ({len(kept)} of {len(columns)}): {', '.join(kept)}")
    print(f"Training time    {seconds:.1f} s ({1000 * np.median(history['round_time']):.1f} ms per round, median)")


if __name__ == "__main__":
    main()
