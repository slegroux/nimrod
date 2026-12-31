#!/usr/bin/env bash
# -u 0 gives root access to the container
# docker run -it -u 0 --rm python:3.11-slim-bookworm /bin/bash

apt-get update
apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    espeak-ng \
    ffmpeg \
    git \
    git-lfs \
    libsndfile1 \
    make \
    sudo
apt-get clean
rm -rf /var/lib/apt/lists/*

# install nimrod
git clone https://github.com/slegroux/nimrod
cd nimrod
pip install -e ".[dev]"
# alternative install from python package
# pip install slg-nimrod==0.0.11

# nbdev stuff
nbdev_install_hooks && nbdev_install_quarto
# prevent some cloud GPU providers to automatically start tmux on login
touch ~/.no_auto_tmux;