"""Turn raw reflectance into model input.

Training images (OSCD) are top-of-atmosphere L1C; the archive we run on serves
surface-reflectance L2A. Absolute levels differ between the two, so we never feed
absolute values: each band is log-compressed and then standardised jointly over the
before and after images of one place. A global shift (haze, a different processing
level) is removed; a change between the two dates survives.
"""

from __future__ import annotations

import numpy as np


def normalise_pair(a: np.ndarray, b: np.ndarray, eps: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """a, b: (bands, H, W) reflectance x 10000, NaN for unknown. Returns float32, NaN -> 0."""
    la = np.log1p(np.clip(a, 0, None) / 1000.0)
    lb = np.log1p(np.clip(b, 0, None) / 1000.0)
    both = np.concatenate([la.reshape(la.shape[0], -1), lb.reshape(lb.shape[0], -1)], axis=1)
    mean = np.nanmean(both, axis=1)[:, None, None]
    std = np.nanstd(both, axis=1)[:, None, None] + eps
    mean = np.nan_to_num(mean)
    std = np.nan_to_num(std, nan=1.0)
    za = np.nan_to_num((la - mean) / std).astype(np.float32)
    zb = np.nan_to_num((lb - mean) / std).astype(np.float32)
    return za, zb
