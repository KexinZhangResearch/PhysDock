"""LightningModule: training with PomeloLoss, validation = the diffusion loss + sampling metrics, Muon / AdamW with a warmup and a stepwise decay.

Logged: train/<loss terms> and train/lr every step, train/grad_norm (before clipping) every log_every_n_steps; per validation the means over the validation
systems and the DDP ranks of val/loss, val/loss_<term> and the sampling metrics val/<metric> (Pomelo.training.metrics).
"""
import lightning.pytorch as L
import torch
from torchmetrics import MeanMetric

from Pomelo.data import Sample
from Pomelo.models import Pomelo
from Pomelo.models.loss import PomeloLoss
from Pomelo.training.metrics import SAMPLE_METRICS, sample_metrics
from Pomelo.utils.io import load_state_dict

HEALTH_EVERY = 100          # steps between the checks of on_train_batch_end
SCALE_FLOOR = 1.0           # the smallest float16 loss scale


def lr_lambda(warmup_steps: int, start_decay_after: int, decay_every: int, decay_factor: float):
    """the lr factor: linear warmup, a plateau, then decay_factor every decay_every steps (AF3)"""
    def factor(step: int) -> float:
        if step <= warmup_steps:
            return step / max(1, warmup_steps)
        if step > start_decay_after:
            return decay_factor ** ((step - start_decay_after) // decay_every + 1)
        return 1.0
    return factor


class PomeloLitModule(L.LightningModule):
    """
    Args:
        model: the model config (configs/model/*.yaml)
        loss: the loss config
        optim: {optimizer (muon / adamw), muon, lr, betas, eps, weight_decay, scheduler}
        init_from: optional checkpoint to start from
        val: {num_samples, steps} of the validation sampling
    """

    def __init__(self, model: dict, loss: dict, optim: dict, init_from: str = None, val: dict = None) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.model = Pomelo(**model)
        if init_from:
            self.model.load_state_dict(load_state_dict(init_from))
        self.loss_fn = PomeloLoss(**loss)
        self.optim = optim
        self.val = val or {"num_samples": 5, "steps": 20}
        names = ["loss"] + [f"loss_{k}" for k in self.loss_fn.weights] + list(SAMPLE_METRICS)
        self.val_metrics = torch.nn.ModuleDict({k: MeanMetric() for k in names})       # synced over the ranks at the end of the epoch

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        if batch is None:
            return None
        if isinstance(batch, Sample):           # validation: features + metadata
            return Sample({k: v.to(device) for k, v in batch.features.items()}, batch.meta)
        return {k: v.to(device, non_blocking=True) for k, v in batch.items()}

    # ------------------------------------------------------------------ training
    def training_step(self, batch, batch_idx):
        if self.model.cuda_graphs:              # the compiled regions are CUDA graphs: a new step
            torch.compiler.cudagraph_mark_step_begin()
        loss, logs = self.loss_fn(self.model(batch), batch)
        self.log("train/loss", logs.pop("loss"), prog_bar=True, batch_size=1)
        self.log_dict({f"train/{k}": v for k, v in logs.items()}, batch_size=1)
        self.log("train/lr", self.trainer.optimizers[0].param_groups[0]["lr"], batch_size=1)
        return loss

    @torch.no_grad()
    def on_train_batch_end(self, outputs, batch, batch_idx) -> None:
        """every HEALTH_EVERY steps: stop at the first non-finite weight, keep the float16 loss scale at least SCALE_FLOOR (a stretch of skipped steps halves
        it towards 0, after which nothing can be learnt again)"""
        if self.global_step == 0 or self.global_step % HEALTH_EVERY:
            return
        if not torch.isfinite(torch.stack(torch._foreach_norm(list(self.model.parameters()))).sum()):
            raise RuntimeError(f"[train] step {self.global_step}: non-finite weights, stopping (restart from the last checkpoint)")
        scaler = getattr(self.trainer.precision_plugin, "scaler", None)
        if scaler is not None and scaler.is_enabled() and scaler.get_scale() < SCALE_FLOOR:
            print(f"[train] step {self.global_step}: loss scale {scaler.get_scale():.3g} raised to {SCALE_FLOOR}", flush=True)
            scaler.update(SCALE_FLOOR)

    @torch.no_grad()
    def on_before_optimizer_step(self, optimizer) -> None:
        if self.logger is None or self.global_step % self.trainer.log_every_n_steps:
            return
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        if grads:
            self.logger.log_metrics({"train/grad_norm": torch.stack(torch._foreach_norm(grads)).norm().item()}, step=self.global_step)

    # ------------------------------------------------------------------ validation
    def validation_step(self, batch, batch_idx):
        if batch is None:                       # a system that could not be featurised
            return
        f = batch.features
        _, logs = self.loss_fn(self.model(f), f)
        for k, v in logs.items():
            self.val_metrics["loss" if k == "loss" else f"loss_{k}"].update(v)
        x = self.model.sample(f, num_samples=self.val["num_samples"], steps=self.val["steps"])
        for k, v in sample_metrics(x, f).items():
            self.val_metrics[k].update(v)

    def on_validation_epoch_end(self) -> None:
        for name, metric in self.val_metrics.items():
            value = metric.compute()
            metric.reset()
            if torch.isfinite(value):           # e.g. inter_clash stays empty if every system has one chain
                self.log(f"val/{name}", value, prog_bar=name in ("loss", "lrmsd"))

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None) -> None:
        """norm clipping without Lightning's precision plugin (which refuses fused optimizers under mixed precision); 16-mixed: a non-finite norm is an
        overflow of the loss scale, the GradScaler skips the step; otherwise the update is skipped"""
        if not gradient_clip_val:
            return
        norm = torch.nn.utils.clip_grad_norm_(self.parameters(), gradient_clip_val)
        if self.trainer.precision != "16-mixed" and not torch.isfinite(norm):
            optimizer.zero_grad(set_to_none=True)
            print(f"[train] step {self.global_step}: non-finite gradient norm, update skipped", flush=True)

    def configure_optimizers(self):
        decay = self.optim.get("weight_decay", 0.0)
        kind = self.optim.get("optimizer", "muon")
        if kind == "muon":                      # Muon for the weight matrices, AdamW for the rest, one lr (Pomelo.training.muon)
            from Pomelo.training.muon import MuonAdamW, split_parameters
            mu = self.optim.get("muon", {})
            groups = split_parameters(self.model, decay, Pomelo.adamw_parameter)
            optimizer = MuonAdamW(groups, lr=self.optim["lr"], betas=tuple(self.optim["betas"]), eps=self.optim["eps"], weight_decay=decay,
                                  momentum=mu.get("momentum", 0.95), nesterov=mu.get("nesterov", True), ns_steps=mu.get("ns_steps", 5),
                                  update_scale=mu.get("update_scale", 0.2))
        elif kind == "adamw":
            params = [p for p in self.model.parameters() if p.requires_grad]
            groups = [{"params": [p for p in params if p.ndim >= 2], "weight_decay": decay}, {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}]
            optimizer = torch.optim.AdamW(groups, lr=self.optim["lr"], betas=tuple(self.optim["betas"]), eps=self.optim["eps"],
                                          fused=self.device.type == "cuda" and self.trainer.precision != "16-mixed")
        else:
            raise ValueError(f"optim.optimizer must be muon or adamw, got {kind!r}")
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(**self.optim["scheduler"]))
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
