#!/usr/bin/env bash

# grid over batch size & dropout
python train.py --multirun project='mnist-hp' \
    trainer.max_epochs=2 \
    data.batch_size=512,2048 model.nnet.dropout=0.1,0.3 model.nnet.n_h=128
