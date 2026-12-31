#!/usr/bin/env bash

python train.py \
    data.num_workers=8 data.persistent_workers=True \
    optimizer.lr=1e-3 scheduler.max_lr=1e-3 \
    trainer.max_epochs=10 trainer.devices=1 trainer.accelerator='mps'
