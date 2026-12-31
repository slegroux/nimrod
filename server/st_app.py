#!/usr/bin/env python

import os
from pathlib import Path

import streamlit as st
import torch
import torchvision.transforms as transforms
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image

from nimrod.models.mlp import MLP_X

RUNS = Path(__file__).resolve().parents[1] / "logs" / "mnist-mlp" / "runs"

def find_checkpoint():
    "Best checkpoint and config of the latest MNIST MLP run, or None"
    # every experiment logs to this folder: keep only MLPs trained on MNIST
    for ckpt in sorted(RUNS.glob("*/checkpoints/epoch=*.ckpt"), key=os.path.getmtime, reverse=True):
        cfg_path = ckpt.parents[1] / ".hydra" / "config.yaml"
        if not cfg_path.exists():
            continue
        cfg = OmegaConf.load(cfg_path)
        if cfg.model._target_ == "nimrod.models.mlp.MLP_X" and cfg.data.name == "mnist":
            return ckpt, cfg
    return None

@st.cache_resource()
def load_model(ckpt, mtime): # mtime: reload when the checkpoint changes
    cfg = OmegaConf.load(Path(ckpt).parents[1] / ".hydra" / "config.yaml")
    model = MLP_X.load_from_checkpoint(ckpt, nnet=instantiate(cfg.model.nnet), map_location="cpu")
    return model.eval(), instantiate(cfg.data.transforms)

def predict(image, model, tf):
    # same preprocessing as in training, on a 28x28 grayscale image
    x = tf(transforms.Resize((28, 28))(image.convert("L")))
    with torch.no_grad():
        return model(x.flatten().unsqueeze(0)).argmax(dim=1).item() # (1, H*W)

def main():
    st.set_page_config(page_title="Digit Recognition Tutorial", page_icon=":shark:")
    st.header("Digit recognizer")

    found = find_checkpoint()
    if found is None:
        st.warning("No trained model yet. Train one from the repository root, then reload this page:")
        st.code("python train.py experiment=mnist_mlp scheduler.max_lr=0.01 logger=csv '~logger.wandb'", language="bash")
        return
    ckpt, _ = found
    model, tf = load_model(str(ckpt), ckpt.stat().st_mtime)

    st.caption("Works best on a single white digit on a black background, as in MNIST.")
    file_uploaded = st.file_uploader("Choose File", type=["png", "jpg", "jpeg"])
    if file_uploaded is not None:
        image = Image.open(file_uploaded)
        st.image(image, width=250)
        st.write("**Recognized digit:**", predict(image, model, tf))

if __name__ == "__main__":
    main()
