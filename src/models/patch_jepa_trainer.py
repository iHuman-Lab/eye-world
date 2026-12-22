"""PyTorch Lightning training module for the unweighted patch JEPA."""

import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from models.jepa import encoder_frames
from models.patch_jepa import PatchJEPA


class PatchJEPATrainer(pl.LightningModule):
    def __init__(self, config, lr=3e-4, ema=0.99, reg_coeff=1.0):
        super().__init__()
        self.config = config
        self.ctx = config.get("conv_jepa_frames", 2)
        self.horizon = config.get("conv_jepa_horizon", 1)
        self.lr = lr
        self.ema = ema
        self.reg_coeff = reg_coeff

        image_size = config.get("size_x", 120)
        if config.get("size_y", 120) != image_size:
            raise ValueError("This patch encoder expects square observations.")
        if not config.get("grey_scale", True):
            raise ValueError("This version expects grayscale observations.")
        if not 0.0 <= ema <= 1.0:
            raise ValueError("ema must be in [0, 1].")

        self.model = PatchJEPA(
            ctx=self.ctx,
            horizon=self.horizon,
            dim=config.get("conv_jepa_dim", 512),
            image_size=image_size,
            patch_size=config.get("conv_jepa_patch_size", 30),
            num_actions=config.get("num_actions", 18),
            act_dim=config.get("conv_jepa_act_dim", 32),
            normalize=config.get("conv_jepa_normalize", True),
        )
        self.save_hyperparameters()

    def forward(self, context, actions):
        return self.model(context, actions)

    def unpack_batch(self, batch):
        """Preserve the original frame preprocessing and action alignment."""
        img, _, actions = batch  # The middle batch item is still unused.
        length = self.ctx + self.horizon
        frames = encoder_frames(img, length, True).squeeze(2)
        # encoder_frames must return [B, length, 1, H, W] here.
        if frames.ndim != 4 or frames.shape[1] != length:
            raise ValueError(
                f"Expected {length} grayscale frames, got {tuple(frames.shape)}."
            )

        context = frames[:, : self.ctx]
        future = frames[:, self.horizon : self.horizon + self.ctx]
        # Assumes a_t is the action from frame t to frame t+1.
        taken = actions[:, self.ctx - 1 : self.ctx - 1 + self.horizon].long()
        return context, future, taken

    @staticmethod
    def patch_loss(predicted, target):
        """MSE across features only: [B, N, D] -> [B, N]."""
        return F.mse_loss(predicted, target, reduction="none").mean(dim=-1)

    def reduce_patch_loss(self, per_patch):
        """All patches have equal importance for now.

        Later, add patch weights [B, N] here (or pass them from training_step).
        No importance-map or weighting logic is implemented yet.
        """
        return per_patch.mean()

    def training_step(self, batch, batch_idx):
        context, future, taken = self.unpack_batch(batch)

        z = self.model.encode(context)
        target = self.model.encode_target(future)
        predicted = self.model.predict(z, taken)

        # Keep the spatial axis until the final loss reduction.
        per_patch = self.patch_loss(predicted, target)  # [B, 16]
        loss_jepa = self.reduce_patch_loss(per_patch)

        # Retain anti-collapse regularization from the original model.
        # Compute variance across samples, separately per position/feature.
        between = z.float().std(dim=0, unbiased=False)  # [N, D]
        loss_reg = F.relu(1.0 - between).mean()
        loss = loss_jepa + self.reg_coeff * loss_reg

        with torch.no_grad():
            copy_loss = self.patch_loss(z.detach(), target).mean()

        log = dict(on_step=False, on_epoch=True, batch_size=z.shape[0])
        self.log("loss/jepa", loss_jepa, prog_bar=True, **log)
        self.log("loss/reg", loss_reg, **log)
        self.log("loss/total", loss, **log)
        self.log("loss/copy_baseline", copy_loss, prog_bar=True, **log)
        self.log("rep/between_std", between.mean(), **log)

        # A singleton batch cannot provide a shuffled-action baseline.
        if z.shape[0] > 1:
            with torch.no_grad():
                wrong_pred = self.model.predict(z.detach(), taken.roll(1, dims=0))
                wrong_loss = self.patch_loss(wrong_pred, target).mean()
            self.log("loss/jepa_wrong_actions", wrong_loss, prog_bar=True, **log)

        return loss

    def optimizer_step(self, *args, **kwargs):
        # Update EMA once per optimizer step, not every gradient accumulation batch.
        super().optimizer_step(*args, **kwargs)
        self.model.update_target(self.ema)

    def configure_optimizers(self):
        # The teacher is frozen and excluded from the optimizer.
        return torch.optim.AdamW(
            (p for p in self.model.parameters() if p.requires_grad),
            lr=self.lr,
            weight_decay=1e-4,
        )
