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

        self.use_gaze = config.get("patch_jepa_use_gaze", False)
        self.gaze_alpha = float(config.get("patch_jepa_gaze_alpha", 0.5))
        self.patch_size = int(config.get("conv_jepa_patch_size", 30))

        if not 0.0 <= self.gaze_alpha <= 1.0:
            raise ValueError("gaze_alpha must be in [0, 1].")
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

    '''def unpack_batch(self, batch):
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
        return context, future, taken'''

    def unpack_batch(self, batch):
        img, gaze, actions = batch

        length = self.ctx + self.horizon

        frames = encoder_frames(img, length, True).squeeze(2)

        if frames.ndim != 4 or frames.shape[1] != length:
            raise ValueError(
                f"Expected {length} grayscale frames, got {tuple(frames.shape)}."
            )

        context = frames[:, : self.ctx]

        future = frames[:, self.horizon : self.horizon + self.ctx]

        taken = actions[:, self.ctx - 1 : self.ctx - 1 + self.horizon].long()

        target_gaze = None

        if self.use_gaze:
            if gaze.ndim != 4 or gaze.shape[1] != length:
                raise ValueError(
                    f"Expected gaze [B, {length}, H, W], got {tuple(gaze.shape)}."
                )

            # Gaze associated with the newest target frame.
            target_gaze = gaze[:, -1].float()

        return context, future, taken, target_gaze

    def gaze_to_patch_weights(self, gaze):
        """
        Input:
            gaze: [B, H, W]

        Output:
            weights: [B, N]

        Every sample has a mean patch weight of 1.
        """

        gaze = gaze.float().clamp_min(0)

        # [B, H, W] -> [B, 1, H, W]
        gaze = gaze.unsqueeze(1)

        # Pool each spatial patch.
        patch_gaze = F.avg_pool2d(
            gaze,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

        # [B, 1, 4, 4] -> [B, 16]
        patch_gaze = patch_gaze.flatten(1)

        num_patches = patch_gaze.shape[1]

        gaze_sum = patch_gaze.sum(dim=1, keepdim=True)

        # Avoid division by zero.
        valid = gaze_sum > 0

        safe_sum = torch.where(
            valid,
            gaze_sum,
            torch.ones_like(gaze_sum),
        )

        # Normalize gaze weights so their mean is 1.
        gaze_weights = (patch_gaze / safe_sum) * num_patches

        # Missing gaze falls back to uniform weighting.
        gaze_weights = torch.where(
            valid,
            gaze_weights,
            torch.ones_like(gaze_weights),
        )

        # Mix uniform weighting with gaze weighting.
        weights = (1.0 - self.gaze_alpha) + self.gaze_alpha * gaze_weights

        return weights

    @staticmethod
    def patch_loss(predicted, target):
        """MSE across features only: [B, N, D] -> [B, N]."""
        return F.mse_loss(predicted, target, reduction="none").mean(dim=-1)

    '''def reduce_patch_loss(self, per_patch):
        """All patches have equal importance for now.

        Later, add patch weights [B, N] here (or pass them from training_step).
        No importance-map or weighting logic is implemented yet.
        """
        return per_patch.mean()'''

    def reduce_patch_loss(self, per_patch, weights=None):
        """
        per_patch: [B, N]
        weights:   [B, N] or None
        """

        if weights is None:
            return per_patch.mean()

        if weights.shape != per_patch.shape:
            raise ValueError(
                f"Weights shape {weights.shape} does not "
                f"match patch loss shape {per_patch.shape}."
            )

        return (per_patch * weights).mean()

    """def training_step(self, batch, batch_idx):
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

        return loss"""

    def training_step(self, batch, batch_idx):

        context, future, taken, target_gaze = self.unpack_batch(batch)

        # Encode context and target.
        z = self.model.encode(context)
        target = self.model.encode_target(future)
        predicted = self.model.predict(z, taken)

        # [B, N, D] -> [B, N]
        per_patch = self.patch_loss(predicted, target)

        weights = None

        if self.use_gaze:
            weights = self.gaze_to_patch_weights(target_gaze)

        # Gaze-weighted or uniform JEPA loss.
        loss_jepa = self.reduce_patch_loss(per_patch, weights)

        # Retain original anti-collapse regularization.
        between = z.float().std(dim=0, unbiased=False)

        loss_reg = F.relu(1.0 - between).mean()

        loss = loss_jepa + self.reg_coeff * loss_reg

        # Apply the same patch weights to the copy baseline.
        with torch.no_grad():
            copy_per_patch = self.patch_loss(z.detach(), target)

            copy_loss = self.reduce_patch_loss(copy_per_patch, weights)

        log = dict(
            on_step=False,
            on_epoch=True,
            batch_size=z.shape[0],
        )

        self.log("loss/jepa", loss_jepa, prog_bar=True, **log)
        self.log("loss/reg", loss_reg, **log)
        self.log("loss/total", loss, **log)
        self.log("loss/copy_baseline", copy_loss, prog_bar=True, **log)
        self.log("rep/between_std", between.mean(), **log)

        # Unweighted loss allows comparison across experiments.
        self.log(
            "loss/jepa_unweighted",
            per_patch.detach().mean(),
            **log,
        )

        # Monitor gaze weighting.
        if weights is not None:
            self.log("gaze/weight_mean", weights.mean(), **log)
            self.log("gaze/weight_max", weights.max(), **log)
            self.log("gaze/weight_min", weights.min(), **log)
            self.log("gaze/weight_std", weights.std(), **log)

        # Wrong-action baseline using identical patch weights.
        if z.shape[0] > 1:
            with torch.no_grad():
                wrong_pred = self.model.predict(
                    z.detach(),
                    taken.roll(1, dims=0),
                )

                wrong_per_patch = self.patch_loss(wrong_pred, target)

                wrong_loss = self.reduce_patch_loss(wrong_per_patch, weights)

            self.log(
                "loss/jepa_wrong_actions",
                wrong_loss,
                prog_bar=True,
                **log,
            )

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
