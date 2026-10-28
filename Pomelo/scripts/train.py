#!/usr/bin/env python3
"""Train Pomelo with Lightning (Pomelo/configs/train.yaml; logs to wandb, run `wandb login` once).

    python Pomelo/scripts/train.py                                       # 1 GPU
    python Pomelo/scripts/train.py model.backend=triton compile=true    # the Triton attention, torch.compile + CUDA graphs
    python Pomelo/scripts/train.py data.batch_size=48 data.num_workers=32
    python Pomelo/scripts/train.py hydra.run.dir=logs/train/<run>       # a fixed run directory: started again, the run resumes from its newest checkpoint
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("POMELO_ROOT", str(ROOT))

import hydra  # noqa: E402
import lightning.pytorch as L  # noqa: E402
import torch  # noqa: E402
from lightning.pytorch.callbacks import ModelCheckpoint, TQDMProgressBar  # noqa: E402
from lightning.pytorch.loggers import WandbLogger  # noqa: E402
from omegaconf import DictConfig  # noqa: E402

from Pomelo.configs import to_dict  # noqa: E402
from Pomelo.training import EMA, PomeloDataModule, PomeloLitModule  # noqa: E402
from Pomelo.training.resume import NewestCheckpoint, latest_checkpoint, wandb_online, wandb_run_id  # noqa: E402
from Pomelo.utils.precision import set_matmul_precision  # noqa: E402


class TextLog(L.Callback):
    """every `every` steps one line: the means of x_mse and smooth lDDT, the gradient norm before clipping, the time per step, the loss scale"""

    def __init__(self, every: int = 100) -> None:
        self.every, self.rows = every, []

    def on_train_start(self, trainer, module) -> None:
        self.t0, self.start = time.time(), trainer.global_step

    def on_before_optimizer_step(self, trainer, module, optimizer) -> None:
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        self.gnorm = torch.stack(torch._foreach_norm(grads)).norm().float() if grads else None

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx) -> None:
        m = trainer.callback_metrics
        nan = torch.tensor(float("nan"), device=module.device)
        val = lambda v: v.detach().float().reshape(()) if torch.is_tensor(v) else nan
        self.rows = (self.rows + [torch.stack([val(m.get("train/x_mse")), val(m.get("train/smooth_lddt")), self.gnorm if self.gnorm is not None else nan])])
        self.rows = self.rows[-self.every:] if self.every else []
        step = trainer.global_step
        if self.every and step % self.every == 0 and trainer.is_global_zero:
            h = torch.stack(self.rows).mean(0).tolist()
            scaler = getattr(trainer.precision_plugin, "scaler", None)
            scale = f"  loss scale {scaler.get_scale():.0f}" if scaler is not None and scaler.is_enabled() else ""
            print(f"step {step} x_mse {h[0]:.4f} slddt {h[1]:.4f} gnorm(pre-clip) {h[2]:.1f}  {(time.time() - self.t0) / max(1, step - self.start):.2f} s/step{scale}",
                  flush=True)


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    set_matmul_precision(cfg.matmul_precision)
    L.seed_everything(cfg.seed)
    datamodule = PomeloDataModule(features=to_dict(cfg.features), val_features=to_dict(cfg.val_features), **to_dict(cfg.data))
    module = PomeloLitModule(model=to_dict(cfg.model), loss=to_dict(cfg.loss), optim=to_dict(cfg.optim), init_from=cfg.init_from, val=to_dict(cfg.val))
    half = cfg.trainer.precision in ("16-mixed", "bf16-mixed")
    if half and cfg.model.backend != "triton":
        module.model.set_attention_backend("efficient")           # half precision: the memory-efficient SDPA kernel (no [N, N] logits)
    cuda_graphs = cfg.cuda_graphs and half                         # float32 (TF32): the capture of the backward graphs hung (torch 2.6)
    module.model.prepare_training(compile=cfg.compile, checkpoint=cfg.checkpoint_blocks, cuda_graphs=cuda_graphs)
    print(f"[train] Pomelo: {sum(p.numel() for p in module.model.parameters()) / 1e6:.1f}M parameters, {cfg.data.batch_size} structure(s) x "
          f"{cfg.model.num_augmentation_sample} noisy samples per step, lr {cfg.optim.lr}", flush=True)

    ckpt_dir = os.path.join(cfg.output_dir, "checkpoints")
    ckpt_path = latest_checkpoint(ckpt_dir) if cfg.ckpt_path == "auto" else cfg.ckpt_path
    print(f"[train] output_dir {cfg.output_dir}: " + (f"resuming {ckpt_path}" if ckpt_path else "no checkpoint, starting from scratch"), flush=True)
    logger = False
    if cfg.logger is not None:
        kwargs = to_dict(cfg.logger)
        if kwargs.get("offline") == "auto":
            kwargs["offline"] = not wandb_online()
        if kwargs.get("id") is None:                             # the same wandb run over restarts of this output directory
            kwargs["id"] = wandb_run_id(cfg.output_dir)
        kwargs.setdefault("resume", "allow")
        logger = WandbLogger(save_dir=cfg.output_dir, **kwargs)
        logger.log_hyperparams(to_dict(cfg))
    callbacks = [EMA(**to_dict(cfg.ema)), TQDMProgressBar(refresh_rate=cfg.progress_refresh), TextLog(cfg.text_log_every),
                 NewestCheckpoint(dirpath=ckpt_dir, filename="step_{step}", auto_insert_metric_name=False, **to_dict(cfg.checkpoint))]
    if cfg.keep_checkpoint_every:
        callbacks.append(ModelCheckpoint(dirpath=os.path.join(ckpt_dir, "kept"), filename="step_{step}", auto_insert_metric_name=False,
                                         every_n_train_steps=cfg.keep_checkpoint_every, save_top_k=-1))
    trainer = L.Trainer(default_root_dir=cfg.output_dir, callbacks=callbacks, logger=logger, **to_dict(cfg.trainer))
    trainer.fit(module, datamodule=datamodule, ckpt_path=ckpt_path)


if __name__ == "__main__":
    main()
