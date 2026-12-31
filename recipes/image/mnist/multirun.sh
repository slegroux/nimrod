#!/usr/bin/env bash

python train.py --multirun model.nnet.n_h=16,64,256 trainer.max_epochs=5
