"""
ViT-based AMR model from:
  Li et al., "Adversarial Robust ViT-based Automatic Modulation Recognition in Practical
  Deep Learning-based Wireless Systems", IEEE S&P 2025.

The authors' GitHub repo only ships data loaders, so this is written from the paper text.
Comments mark what is stated in the paper [P], inferred from its tables [I], or chosen here
because the paper does not say [C].
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeFreqFeatures(nn.Module):
    """Time / frequency feature extraction, Eq. (1)-(6).

    F_T      Hankel matrix of sub-slices, [M, M], built from N = 2M-1 samples   Eq. (3)
    F_T,corr F_T F_T^T                                                           Eq. (4)
    F_F      DFT F_T^T                                                           Eq. (5)(6)

    M = 64 [P]; N = 127 therefore fits the 128-sample RML2016.10a burst.
    Output is [B, 2M, 2M] = (re/im of the 64 rows) x (64 time slices then 64 freq slices).
    The two maps are concatenated along length so that the enriched channel has the length
    of the raw signal (L = 128), as Fig. 10 requires [C: the paper only says "flatten and
    concatenate ... to match the raw signal data size"].
    """

    def __init__(self, m=64, corr='transpose'):
        super().__init__()
        if corr not in ('transpose', 'hermitian'):
            raise ValueError(f'Unknown corr: {corr}')
        self.m = m
        self.corr = corr  # 'transpose' is Eq. (4) as printed; 'hermitian' conjugates
        idx = torch.arange(m)
        self.register_buffer('hankel', idx[:, None] + idx[None, :], persistent=False)

    @property
    def out_channels(self):
        return 2 * self.m

    def forward(self, x):
        z = torch.complex(x[:, 0], x[:, 1])
        ft = z[:, self.hankel]                                   # [B, M, M]
        ft_t = ft.transpose(1, 2)
        corr = ft @ (ft_t.conj() if self.corr == 'hermitian' else ft_t) / self.m
        freq = torch.fft.fft(ft_t, dim=1, norm='ortho')          # DFT over each sub-slice
        feat = torch.cat([corr, freq], dim=2)                    # [B, M, 2M]
        return torch.cat([feat.real, feat.imag], dim=1)          # [B, 2M, 2M]


class SignalEmbedding(nn.Module):
    """Parallel Conv1D on raw / enriched channels, then a fusing Conv1D, Eq. (7)-(9)."""

    def __init__(self, dim=64, m=64, hidden=32, corr='transpose', use_feature=True):
        super().__init__()
        self.use_feature = use_feature
        self.conv_raw = nn.Conv1d(2, hidden, 3, padding=1)
        if use_feature:
            self.features = TimeFreqFeatures(m, corr)
            self.conv_en = nn.Conv1d(self.features.out_channels, hidden, 3, padding=1)
        self.fuse = nn.Conv1d(hidden * (2 if use_feature else 1), dim, 1)

    def forward(self, x):
        y = self.conv_raw(x)
        if self.use_feature:
            # complex ops have no bf16 kernels
            with torch.autocast(x.device.type, enabled=False):
                feat = self.features(x.float())
            if feat.shape[-1] != x.shape[-1]:
                feat = F.interpolate(feat, size=x.shape[-1], mode='linear')
            y = torch.cat([self.conv_en(feat), y], dim=1)
        return self.fuse(F.gelu(y)).transpose(1, 2)              # [B, L, D]


class AdaptivePositionalEmbedding(nn.Module):
    """Sinusoidal PE plus a learned linear map of the raw signal, Eq. (10)-(12), Fig. 11."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.linear = nn.Linear(2, dim)

    def forward(self, x):
        pos = torch.arange(x.shape[-1], device=x.device, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, self.dim, 2, device=x.device, dtype=torch.float32)
                        * (-math.log(10000.0) / self.dim))
        pe = torch.stack([torch.sin(pos * div), torch.cos(pos * div)], dim=2).flatten(1)
        return pe + self.linear(x.transpose(1, 2))


class EncoderBlock(nn.Module):
    """Pre-norm Transformer encoder block."""

    def __init__(self, dim, heads, mlp_ratio, drop):
        super().__init__()
        self.heads, self.drop = heads, drop
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(mlp_ratio * dim, dim))
        self.dropout = nn.Dropout(drop)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = (self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads)
                   .permute(2, 0, 3, 1, 4))
        a = F.scaled_dot_product_attention(q, k, v,
                                           dropout_p=self.drop if self.training else 0.0)
        x = x + self.dropout(self.proj(a.transpose(1, 2).reshape(b, n, d)))
        return x + self.dropout(self.mlp(self.norm2(x)))


class ViTAMR(nn.Module):
    """[B, 2, L] raw IQ -> (logits, []).

    dim = 64: Table 3 grows by 0.9K parameters from 11 to 24 classes, 13 * (dim + 1) [I].
    depth = 8, mlp_ratio = 4: gives the reported 419K parameters [I].
    One token per sample: FLOPs scale 8x from L = 128 to L = 1024 [I].
    heads, dropout, mean pooling and per-burst RMS scaling are not specified [C].

    The empty list mirrors AWN's (logits, regularisers) so the repo's attack and defense
    code can use this model unchanged. The RMS scaling is inside the model, hence attacks
    differentiate through it.
    """

    def __init__(self, num_classes=11, dim=64, depth=8, heads=4, mlp_ratio=4, drop=0.1,
                 corr='transpose', use_feature=True):
        super().__init__()
        self.embed = SignalEmbedding(dim, corr=corr, use_feature=use_feature)
        self.pos = AdaptivePositionalEmbedding(dim)
        self.dropout = nn.Dropout(drop)
        self.blocks = nn.ModuleList([EncoderBlock(dim, heads, mlp_ratio, drop)
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = x / x.pow(2).mean(dim=(1, 2), keepdim=True).add(1e-12).sqrt()
        h = self.dropout(self.embed(x) + self.pos(x))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h).mean(1)), []
