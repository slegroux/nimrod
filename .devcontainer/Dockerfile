# torch and the other versions come from settings.ini, so this image can't drift from the project
FROM docker.io/library/python:3.11-slim-bookworm
LABEL maintainer="Sylvain Le Groux <sylvain.legroux@gmail.com>"
# sudo: nbdev_install_quarto calls it
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    espeak-ng \
    ffmpeg \
    git \
    git-lfs \
    libsndfile1 \
    make \
    sudo && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -e ".[dev]"
RUN nbdev_install_quarto
