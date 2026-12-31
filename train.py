#!/usr/bin/env python

import sys
import torch
from lightning.pytorch.tuner import Tuner
from nimrod.utils import set_seed
from nimrod.models.core import lr_finder
from omegaconf import DictConfig, OmegaConf
import hydra
from hydra.utils import instantiate, get_class
from rich import print
import logging
log = logging.getLogger(__name__)

@hydra.main(version_base="1.3",config_path="config", config_name="train.yaml")
def main(cfg: DictConfig) -> dict:

    # HPARAMS
    # convert hp to dict for logging & saving
    hp = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    print(hp)

    # SEED
    set_seed(cfg.get("seed") or 42)

    # DATA
    log.info("Setup datamodule")
    datamodule = instantiate(cfg.data)
    datamodule.prepare_data()
    datamodule.setup()

    # MODEL
    log.info("Setup partial model")
    # classifiers declare num_classes in their config: size them from the data. Regressors & diffusion have none
    overrides = {"num_classes": datamodule.num_classes} if "num_classes" in cfg.model else {}
    model = instantiate(cfg.model, **overrides) # still needs optimizer & scheduler

    # OPTIMIZER
    log.info("Setup optimizer")
    optimizer = instantiate(cfg.optimizer)

    # CALLBACKS
    log.info("Setup callbacks")
    callbacks = [instantiate(cb_conf) for cb_conf in (cfg.get("callbacks") or {}).values()]

    # LOGGERS
    log.info("Setup loggers")
    loggers = []

    if cfg.get("logger"):
        for log_ in cfg.logger:
            model_name = model.func.__name__
            run_name = f"{model_name}-bs:{datamodule.batch_size}-epochs:{cfg.trainer.max_epochs}"
            if log_ == 'wandb':
                cfg['logger'][log_]['name'] = run_name
                cfg['logger'][log_]['group'] = model_name

                logger = instantiate(cfg['logger'][log_])
                # wandb requires dict not DictConfig
                logger.experiment.config.update(hp, allow_val_change=True)
                logger.config = hp
            else:
                logger = instantiate(cfg['logger'][log_])
            loggers.append(logger)
        
    # TRAINER
    log.info("Setup profiler")
    profiler = instantiate(cfg.profiler) if cfg.get("profiler") else None

    log.info("Setup trainer")
    trainer = instantiate(cfg.trainer, callbacks=callbacks, profiler=profiler, logger=loggers)

    # TUNER
    tuner = Tuner(trainer)
    if cfg.get("tune_batch_size"):
        # the tuner needs a module, not the partial (it sets datamodule.batch_size)
        tuner.scale_batch_size(model(optimizer=optimizer, scheduler=None), datamodule=datamodule, mode="power")

    if cfg.get("tune_lr"):
        log.info("Tuning learning rate")
        suggested_lr = lr_finder(model, datamodule, optimizer=optimizer, plot=cfg.get("plot_lr_tuning"))
        log.info(f"Suggested learning rate: {suggested_lr}")

        # OneCycleLR sets the learning rate from max_lr; other schedulers start from the optimizer's
        optimizer = instantiate(cfg.optimizer, lr=suggested_lr)
        if get_class(cfg.scheduler._target_) == torch.optim.lr_scheduler.OneCycleLR:
            cfg.scheduler.max_lr = suggested_lr

    # SCHEDULER
    log.info("Setup scheduler")
    # after batch size tuning: steps depend on the final batch size
    total_steps = len(datamodule.train_dataloader()) * cfg.trainer.max_epochs
    log.info(f"Total steps: {total_steps}")
    if get_class(cfg.scheduler._target_) == torch.optim.lr_scheduler.OneCycleLR:
        cfg.scheduler.total_steps = total_steps

    scheduler = instantiate(cfg.scheduler)
    model = model(optimizer=optimizer, scheduler=scheduler)

    # TRAIN
    if cfg.get("train"):
        log.info("Training model")
        # ckpt_path: checkpoint to resume from, or None
        trainer.fit(model, datamodule.train_dataloader(), datamodule.val_dataloader(), ckpt_path=cfg.get("ckpt_path"))

    ckpt_cb = trainer.checkpoint_callback # None without a checkpoint callback (e.g. callbacks=none)
    if ckpt_cb is not None:
        log.info(f"Best ckpt path: {ckpt_cb.best_model_path}")

    # TEST
    if cfg.get("test"):
        log.info("Testing model")
        # "best" needs a checkpoint: only after training, with a checkpoint callback
        use_best = cfg.get("train") and ckpt_cb is not None
        trainer.test(model, datamodule=datamodule, ckpt_path="best" if use_best else None)

    if "wandb" in sys.modules: # only when a wandb logger was created
        sys.modules["wandb"].finish()

if __name__ == "__main__":
    main()
