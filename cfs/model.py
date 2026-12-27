"""FC-Siam-diff: a small Siamese U-Net for change detection.

After Daudt, Le Saux and Boulch, "Fully Convolutional Siamese Networks for Change
Detection" (ICIP 2018), the paper that introduced OSCD's baselines. Both dates go
through the same encoder; the decoder sees the absolute difference of their features
at every scale. About a million parameters (970,000 at the default widths), so it trains on a laptop CPU.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _block(cin: int, cout: int, n: int, p: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(n):
        layers += [nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True), nn.Dropout2d(p)]
    return nn.Sequential(*layers)


class SiamDiff(nn.Module):
    def __init__(self, in_ch: int = 10, widths: tuple[int, ...] = (16, 32, 64, 128), p: float = 0.2):
        super().__init__()
        w1, w2, w3, w4 = widths
        self.e1 = _block(in_ch, w1, 2, p)
        self.e2 = _block(w1, w2, 2, p)
        self.e3 = _block(w2, w3, 3, p)
        self.e4 = _block(w3, w4, 3, p)
        self.u4 = nn.ConvTranspose2d(w4, w4, 3, stride=2, padding=1, output_padding=1)
        self.d4 = _block(w4 + w4, w3, 3, p)
        self.u3 = nn.ConvTranspose2d(w3, w3, 3, stride=2, padding=1, output_padding=1)
        self.d3 = _block(w3 + w3, w2, 3, p)
        self.u2 = nn.ConvTranspose2d(w2, w2, 3, stride=2, padding=1, output_padding=1)
        self.d2 = _block(w2 + w2, w1, 2, p)
        self.u1 = nn.ConvTranspose2d(w1, w1, 3, stride=2, padding=1, output_padding=1)
        self.d1 = nn.Sequential(_block(w1 + w1, w1, 1, p), nn.Conv2d(w1, 1, 3, padding=1))

    def _enc(self, x):
        s1 = self.e1(x)
        s2 = self.e2(F.max_pool2d(s1, 2))
        s3 = self.e3(F.max_pool2d(s2, 2))
        s4 = self.e4(F.max_pool2d(s3, 2))
        return s1, s2, s3, s4, F.max_pool2d(s4, 2)

    @staticmethod
    def _cat(up, skip):
        # Inputs whose sides are not multiples of 16 leave the upsampled map a pixel short.
        # Resizing to the skip's shape (a no-op when they match) also exports to ONNX
        # with dynamic sizes, which a shape-dependent pad does not.
        if torch.jit.is_tracing() or up.shape[-2:] != skip.shape[-2:]:
            up = F.interpolate(up, size=skip.shape[-2:], mode="nearest")
        return torch.cat([up, skip], 1)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a1, a2, a3, a4, a5 = self._enc(a)
        b1, b2, b3, b4, b5 = self._enc(b)
        x = self.d4(self._cat(self.u4(b5), (a4 - b4).abs()))
        x = self.d3(self._cat(self.u3(x), (a3 - b3).abs()))
        x = self.d2(self._cat(self.u2(x), (a2 - b2).abs()))
        x = self.d1(self._cat(self.u1(x), (a1 - b1).abs()))
        return x[:, 0]  # logits (N, H, W)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
