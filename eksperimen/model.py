"""Small pose and motion networks for normalized 2D joint trajectories."""

import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ("cnn", "fixed", "no_turn", "no_attention", "hybrid")


def motion_signals(inputs):
    """Derive paired displacements and a soft reversal signal from [B, 3J, T]."""
    batch, channels, steps = inputs.shape
    joints = inputs.reshape(batch, channels // 3, 3, steps)
    position = joints[:, :, :2]
    mask = joints[:, :, 2]
    paired = F.pad(mask[..., 1:] * mask[..., :-1], (1, 0))
    delta = F.pad(position.diff(dim=-1), (1, 0)) * paired.unsqueeze(2)
    previous = F.pad(delta[..., :-1], (1, 0))
    speed = torch.linalg.vector_norm(delta, dim=2)
    # Only opposite directions contribute. Weight the cosine by shared motion
    # amplitude so that an almost stationary joint cannot dominate the cue.
    reversal = F.relu(-F.cosine_similarity(delta, previous, dim=2, eps=1e-6))
    reversal = reversal * torch.minimum(speed, F.pad(speed[..., :-1], (1, 0)))
    support = paired.sum(dim=1, keepdim=True).clamp_min(1)
    change = torch.cat((delta, paired.unsqueeze(2)), dim=2).flatten(1, 2)
    cues = torch.cat((
        paired.mean(dim=1, keepdim=True),
        speed.sum(dim=1, keepdim=True) / support,
        reversal.sum(dim=1, keepdim=True) / support,
    ), dim=1)
    return change, cues


class PartitionAttention(nn.Module):
    """Attend within short intervals and across matching phases of intervals."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, num_heads=4, batch_first=True)

    def forward(self, features):
        tokens = features.transpose(1, 2)
        batch, steps, width = tokens.shape
        # Each group has at most four consecutive tokens. Also support short
        # and odd-length command-line inputs without introducing padded tokens.
        length = max(size for size in range(1, 5) if steps % size == 0)
        grid = self.norm(tokens).reshape(batch, steps // length, length, width)
        local = grid.flatten(0, 1)
        distant = grid.transpose(1, 2).flatten(0, 1)
        local, _ = self.attention(local, local, local, need_weights=False)
        distant, _ = self.attention(distant, distant, distant, need_weights=False)
        distant = distant.reshape(batch, length, steps // length, width).transpose(1, 2)
        context = (local.reshape_as(grid) + distant).reshape_as(tokens) / 2
        return (tokens + context).transpose(1, 2)


class GatedMotionNet(nn.Module):
    """Fuse pose and displacement features before local/strided attention."""

    def __init__(self, channels, classes, variant="hybrid", width=48):
        super().__init__()
        if variant not in VARIANTS[1:] or channels % 3:
            raise ValueError("Model harus memakai varian hybrid dan triplet (x, y, mask).")
        self.variant = variant

        def encoder():
            return nn.Sequential(
                nn.Conv1d(channels, width, 3, padding=1, bias=False),
                nn.BatchNorm1d(width),
                nn.GELU(),
            )

        self.pose = encoder()
        self.motion = encoder()
        self.mix = nn.Sequential(
            nn.MaxPool1d(2),
            nn.Conv1d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm1d(width),
            nn.GELU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(width * 2, classes))
        if variant != "fixed":
            self.gate = nn.Sequential(
                nn.Conv1d(3, 12, 3, padding=1), nn.GELU(), nn.Conv1d(12, width, 1)
            )
        if variant != "no_attention":
            self.context = PartitionAttention(width)

    def motion_weight(self, cues):
        coverage = cues[:, :1]
        if self.variant == "fixed":
            return coverage * 0.5
        if self.variant == "no_turn":
            cues = torch.cat((cues[:, :2], torch.zeros_like(cues[:, 2:])), dim=1)
        return coverage * torch.sigmoid(self.gate(cues))

    def encode(self, inputs):
        changes, cues = motion_signals(inputs)
        weight = self.motion_weight(cues)
        fused = torch.lerp(self.pose(inputs), self.motion(changes), weight)
        features = self.mix(fused)
        if self.variant != "no_attention":
            features = self.context(features)
        return torch.cat((features.mean(dim=-1), features.amax(dim=-1)), dim=1)

    def forward(self, inputs):
        return self.head(self.encode(inputs))
