"""Action-conditioned patch JEPA (plain PyTorch; no training or loss code)."""

import copy

import torch
from torch import nn
from torch.nn import functional as F


class PatchEncoder(nn.Module):
    """[B, 2, 120, 120] -> [B, 16, 512] with the default settings."""

    def __init__(self, ctx=2, dim=512, image_size=120, patch_size=30):
        super().__init__()
        if image_size <= 0 or patch_size <= 0 or image_size % patch_size:
            raise ValueError("image_size must be divisible by patch_size.")
        self.ctx = ctx
        self.dim = dim
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size**2

        # The same encoder is applied to every spatial patch.
        self.net = nn.Sequential(
            nn.Conv2d(ctx, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            # For a 30x30 patch: 30 -> 15 -> 8 -> 4.
            nn.Linear(64 * ((patch_size + 7) // 8) ** 2, dim),
        )

    def patchify(self, x):
        """[B, T, H, W] -> [B, N, T, P, P], in row-major order."""
        if x.ndim != 4 or tuple(x.shape[1:]) != (
            self.ctx,
            self.image_size,
            self.image_size,
        ):
            raise ValueError(
                f"Expected [B, {self.ctx}, {self.image_size}, "
                f"{self.image_size}], got {tuple(x.shape)}."
            )

        p = self.patch_size
        # [B, T, grid_h, grid_w, P, P]
        patches = x.unfold(2, p, p).unfold(3, p, p)
        # [B, grid_h, grid_w, T, P, P] -> [B, N, T, P, P]
        return patches.permute(0, 2, 3, 1, 4, 5).reshape(
            x.shape[0], self.num_patches, self.ctx, p, p
        )

    def forward(self, x):
        patches = self.patchify(x)
        b, n, t, p, _ = patches.shape
        z = self.net(patches.reshape(b * n, t, p, p))
        return z.reshape(b, n, self.dim)


class ActionPredictor(nn.Module):
    """Predict future patch tokens using context, actions and positions."""

    def __init__(self, num_patches, dim=512, horizon=1, num_actions=18, act_dim=32):
        super().__init__()
        self.horizon = horizon
        self.num_patches = num_patches
        self.act_embed = nn.Embedding(num_actions, act_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, dim))
        nn.init.normal_(self.pos_embed, std=0.02)

        # Feature MLP based on the original ConvJEPA predictor.
        self.fuse = nn.Sequential(
            nn.Linear(dim + horizon * act_dim, 2 * dim),
            nn.GELU(),
        )

        # Mix along the patch axis so each prediction can use other patches.
        self.patch_mixer = nn.Sequential(
            nn.Linear(num_patches, 2 * num_patches),
            nn.GELU(),
            nn.Linear(2 * num_patches, num_patches),
        )
        self.out = nn.Linear(2 * dim, dim)

    def forward(self, z, actions):
        """z: [B, N, D]; actions: [B, horizon] integer action IDs."""
        if actions.ndim == 1 and self.horizon == 1:
            actions = actions.unsqueeze(1)
        if actions.shape != (z.shape[0], self.horizon):
            raise ValueError(
                f"Expected actions [B, {self.horizon}], got {tuple(actions.shape)}."
            )

        a = self.act_embed(actions.long()).flatten(1)
        a = a.unsqueeze(1).expand(-1, self.num_patches, -1)

        h = self.fuse(torch.cat([z + self.pos_embed, a], dim=-1))
        # [B, N, 2D] -> [B, 2D, N] -> [B, N, 2D].
        h = h + self.patch_mixer(h.transpose(1, 2)).transpose(1, 2)
        return self.out(h)


class PatchJEPA(nn.Module):
    """Student patch CNN, frozen EMA teacher, and action predictor."""

    def __init__(
        self,
        ctx=2,
        dim=512,
        image_size=120,
        patch_size=30,
        horizon=1,
        num_actions=18,
        act_dim=32,
        normalize=True,
    ):
        super().__init__()
        if ctx < 1 or horizon < 1:
            raise ValueError("ctx and horizon must be positive.")
        self.ctx = ctx
        self.horizon = horizon
        self.normalize = normalize
        self.encoder = PatchEncoder(ctx, dim, image_size, patch_size)
        self.target = copy.deepcopy(self.encoder).requires_grad_(False)
        self.target.eval()
        self.pred = ActionPredictor(
            self.encoder.num_patches, dim, horizon, num_actions, act_dim
        )

    def train(self, mode=True):
        super().train(mode)
        self.target.eval()
        return self

    def _normalize(self, z):
        # Preserve the base model's latent normalization, per patch token.
        return F.layer_norm(z, (z.shape[-1],)) if self.normalize else z

    def encode(self, context):
        return self._normalize(self.encoder(context))

    @torch.no_grad()
    def encode_target(self, future):
        return self._normalize(self.target(future))

    def predict(self, z, actions):
        return self.pred(z, actions)

    def forward(self, context, actions):
        """Inference only needs the current observation and candidate actions."""
        return self.predict(self.encode(context), actions)

    @torch.no_grad()
    def update_target(self, ema):
        """Call after the student optimizer step; teacher gets no gradients."""
        for student, teacher in zip(
            self.encoder.parameters(), self.target.parameters()
        ):
            teacher.mul_(ema).add_(student, alpha=1.0 - ema)
