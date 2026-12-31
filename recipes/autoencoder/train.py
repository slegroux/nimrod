#!/usr/bin/env python
"""Train a convolutional autoencoder on Fashion-MNIST.

Runs the main train.py from the repository root with the `fashion_mnist_autoencoder` experiment. Extra arguments
are passed on as Hydra overrides, e.g.: python train.py trainer.max_epochs=2 logger=csv
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    os.chdir(ROOT) # config, data and logs paths are relative to the root
    args = sys.argv[1:]
    # next to the other overrides: Hydra rejects overrides split by a flag such as --multirun
    first = next((i for i, a in enumerate(args) if "=" in a and not a.startswith("-")), len(args))
    args.insert(first, "experiment=fashion_mnist_autoencoder")
    os.execv(sys.executable, [sys.executable, "train.py", *args])
