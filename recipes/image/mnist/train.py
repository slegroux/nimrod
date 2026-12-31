#!/usr/bin/env python
"""Train an MLP digit classifier on MNIST.

Runs the main train.py from the repository root with the `mnist_mlp` experiment. Extra arguments
are passed on as Hydra overrides, e.g.: python train.py trainer.max_epochs=2 logger=csv
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

if __name__ == "__main__":
    os.chdir(ROOT) # config, data and logs paths are relative to the root
    args = sys.argv[1:]
    # next to the other overrides: Hydra rejects overrides split by a flag such as --multirun
    first = next((i for i, a in enumerate(args) if "=" in a and not a.startswith("-")), len(args))
    args.insert(first, "experiment=mnist_mlp")
    os.execv(sys.executable, [sys.executable, "train.py", *args])
