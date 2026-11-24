"""TCN autoencoder (base paper sec. 4.2).

Encoder: 3 residual blocks with dilations (1,2,4) then a pointwise conv to a latent
representation. Decoder mirrors with dilations (4,2,1) and a pointwise output conv.
Each residual block: dilated causal conv -> BN -> ReLU -> Dropout -> dilated causal
conv -> LayerNorm, plus a (1x1-projected) skip connection. MSE reconstruction loss.

Tensors are (batch, channels=features, time).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _Chomp(nn.Module):
    """Trim right padding to keep convolutions causal."""
    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., : -self.n] if self.n > 0 else x


class _ChannelLayerNorm(nn.Module):
    """LayerNorm across the channel dim at each time step (batch-independent)."""
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, dilation: int, dropout: float) -> None:
        super().__init__()
        pad = (kernel - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel, padding=pad, dilation=dilation)
        self.chomp1 = _Chomp(pad)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel, padding=pad, dilation=dilation)
        self.chomp2 = _Chomp(pad)
        self.ln = _ChannelLayerNorm(out_ch)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.out_relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dropout(self.relu(self.bn(self.chomp1(self.conv1(x)))))
        h = self.ln(self.chomp2(self.conv2(h)))
        return self.out_relu(self.skip(x) + h)


class TCNAutoencoder(nn.Module):
    def __init__(self, n_features: int, filters: int = 64, latent: int = 16,
                 kernel: int = 3, dilations: tuple[int, ...] = (1, 2, 4),
                 dropout: float = 0.1) -> None:
        super().__init__()
        enc = []
        prev = n_features
        for d in dilations:
            enc.append(ResidualBlock(prev, filters, kernel, d, dropout))
            prev = filters
        self.encoder = nn.Sequential(*enc)
        self.to_latent = nn.Conv1d(filters, latent, 1)
        self.from_latent = nn.Conv1d(latent, filters, 1)
        dec = []
        for d in reversed(dilations):
            dec.append(ResidualBlock(filters, filters, kernel, d, dropout))
        self.decoder = nn.Sequential(*dec)
        self.out = nn.Conv1d(filters, n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.relu(self.to_latent(self.encoder(x)))
        h = torch.relu(self.from_latent(z))
        return self.out(self.decoder(h))


def receptive_field(kernel: int = 3, dilations: tuple[int, ...] = (1, 2, 4),
                    convs_per_block: int = 2, include_decoder: bool = True) -> int:
    """Receptive field (in windows) of the causal stack. Each residual block applies
    `convs_per_block` dilated causal convolutions; 1x1 convolutions add nothing. With
    k = 3 and dilations (1, 2, 4) the encoder sees 1 + 2*2*(1+2+4) = 29 windows and the
    full encoder-decoder 57, both longer than the T = 16 input: the last-step
    reconstruction depends on every input window (the remainder is causal zero padding)."""
    enc = convs_per_block * (kernel - 1) * sum(dilations)
    return 1 + enc * (2 if include_decoder else 1)


def reconstruction_error(model: nn.Module, seqs: torch.Tensor, device: str | None = None,
                         batch: int = 256) -> torch.Tensor:
    """Per-feature squared error at the LAST timestep of each sequence -> (N, d)."""
    model.eval()
    device = device or next(model.parameters()).device
    errs = []
    with torch.no_grad():
        for i in range(0, seqs.shape[0], batch):
            xb = seqs[i:i + batch].to(device).transpose(1, 2)  # (B, d, T)
            xh = model(xb)
            e = (xb[..., -1] - xh[..., -1]) ** 2  # (B, d) at last step
            errs.append(e.cpu())
    return torch.cat(errs, dim=0)
