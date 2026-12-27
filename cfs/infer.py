"""Running the model: tiled inference and test-time augmentation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .model import SiamDiff


def _dihedral(x: torch.Tensor, k: int) -> torch.Tensor:
    if k >= 4:
        x = x.flip(-1)
    return torch.rot90(x, k % 4, dims=(-2, -1))


def _undo(x: torch.Tensor, k: int) -> torch.Tensor:
    x = torch.rot90(x, -(k % 4), dims=(-2, -1))
    if k >= 4:
        x = x.flip(-1)
    return x


@torch.no_grad()
def logits(model: SiamDiff, a: np.ndarray, b: np.ndarray, *, tta: int = 8, tile: int = 256, overlap: int = 32) -> np.ndarray:
    """Per-pixel logits for each TTA view: (views, H, W)."""
    model.eval()
    A = torch.from_numpy(a)[None]
    B = torch.from_numpy(b)[None]
    _, _, H, W = A.shape
    out = np.zeros((tta, H, W), np.float32)
    weight = np.zeros((H, W), np.float32)
    step = tile - overlap
    ys = list(range(0, max(1, H - overlap), step)) if H > tile else [0]
    xs = list(range(0, max(1, W - overlap), step)) if W > tile else [0]
    for y in ys:
        for x in xs:
            y0, x0 = min(y, max(0, H - tile)), min(x, max(0, W - tile))
            pa, pb = A[..., y0:y0 + tile, x0:x0 + tile], B[..., y0:y0 + tile, x0:x0 + tile]
            h, w = pa.shape[-2:]
            for k in range(tta):
                z = model(_dihedral(pa, k), _dihedral(pb, k))
                out[k, y0:y0 + h, x0:x0 + w] += _undo(z, k)[0].numpy()
            weight[y0:y0 + h, x0:x0 + w] += 1
    return out / weight


def load_model(path: str | Path) -> tuple[SiamDiff, dict]:
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {}
    model = SiamDiff(in_ch=meta.get("in_ch", 10), widths=tuple(meta.get("widths", (16, 32, 64, 128))))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model, meta


def probability(view_logits: np.ndarray, temperature: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated probability (mean logit over views / T) and the spread across views."""
    p_views = 1 / (1 + np.exp(-view_logits / temperature))
    mean = 1 / (1 + np.exp(-view_logits.mean(0) / temperature))
    return mean.astype(np.float32), p_views.std(0).astype(np.float32)
