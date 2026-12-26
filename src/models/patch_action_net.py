import torch
from torch import nn
from torch.nn import functional as F

from models.jepa import encoder_frames
from models.patch_jepa_trainer import PatchJEPATrainer


class PatchActionNet(nn.Module):
    def __init__(
        self,
        num_actions,
        jepa_checkpoint,
        freeze_encoder=True,
        use_predictor=False,
        hidden_dim=256,
    ):
        super().__init__()

        self.num_actions = num_actions
        self.freeze_encoder = freeze_encoder
        self.use_predictor = use_predictor

        # Load pretrained PatchJEPA.
        pretrained = PatchJEPATrainer.load_from_checkpoint(
            jepa_checkpoint,
            map_location="cpu",
        )

        jepa = pretrained.model

        self.ctx = jepa.ctx
        self.horizon = jepa.horizon
        self.normalize = jepa.normalize

        self.encoder = jepa.encoder

        self.num_patches = self.encoder.num_patches
        self.dim = self.encoder.dim

        flat_dim = self.num_patches * self.dim

        if self.freeze_encoder:
            self.encoder.requires_grad_(False)
            self.encoder.eval()

        if self.use_predictor:
            if self.horizon != 1:
                raise ValueError(
                    "Candidate-action scoring currently expects horizon=1."
                )

            self.predictor = jepa.pred
            self.predictor.requires_grad_(False)
            self.predictor.eval()

            if self.predictor.act_embed.num_embeddings != num_actions:
                raise ValueError("PatchJEPA and classifier action spaces must match.")

            # One scalar score for each candidate future.
            self.action_head = nn.Sequential(
                nn.Linear(flat_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )

        else:
            # Standard representation-based classifier.
            self.action_head = nn.Sequential(
                nn.Linear(flat_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, num_actions),
            )

    def train(self, mode=True):
        super().train(mode)

        if self.freeze_encoder:
            self.encoder.eval()

        if self.use_predictor:
            self.predictor.eval()

        return self

    def encode(self, images):

        context = encoder_frames(
            images,
            self.ctx,
            True,
        ).squeeze(2)

        z = self.encoder(context)

        if self.normalize:
            z = F.layer_norm(z, (z.shape[-1],))

        return z

    def score_candidate_actions(self, z):
        """
        z: [B, N, D]

        Returns:
            Action scores [B, A]
        """

        b, n, d = z.shape
        a = self.num_actions

        # Duplicate context for every candidate action.
        expanded_z = z.unsqueeze(1).expand(b, a, n, d).reshape(b * a, n, d)

        # Candidate actions 0 through A-1 for each sample.
        candidates = torch.arange(a, device=z.device).repeat(b).reshape(b * a, 1)

        # Predict the future resulting from every action.
        predicted = self.predictor(
            expanded_z,
            candidates,
        )

        # [B*A, N, D] -> [B*A, N*D]
        predicted = predicted.flatten(1)

        # Give every predicted future a scalar score.
        scores = self.action_head(predicted)

        return scores.reshape(b, a)

    def forward(self, images):

        z = self.encode(images)

        if self.use_predictor:
            logits = self.score_candidate_actions(z)

        else:
            logits = self.action_head(z.flatten(1))

        # Compatible with ActionHistoryTraining and GymManager.
        return logits.unsqueeze(1)
