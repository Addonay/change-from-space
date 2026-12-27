"""Change we find with spectral rules instead of the model.

OSCD only labels urban change, so the model knows nothing about forests or water.
These two layers come from fixed index thresholds instead, and the map says so.
Both compare median composites, so they show lasting change: a flood that came and
went inside the "after" period is averaged away.
"""

from __future__ import annotations

import numpy as np

from .bands import IDX

# Thresholds picked by eye on a handful of scenes, not trained. See README.
NDVI_WAS_GREEN = 0.45
NDVI_NOW_BARE = 0.25
NDVI_MIN_DROP = 0.25
MNDWI_WAS_DRY = 0.0
MNDWI_NOW_WET = 0.15


def _ratio(x, y):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (x - y) / (x + y)


def ndvi(img: np.ndarray) -> np.ndarray:
    return _ratio(img[IDX["B08"]], img[IDX["B04"]])


def mndwi(img: np.ndarray) -> np.ndarray:
    return _ratio(img[IDX["B03"]], img[IDX["B11"]])


def cleared(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Vegetation that is gone: green then, bare now."""
    n0, n1 = ndvi(before), ndvi(after)
    out = (n0 >= NDVI_WAS_GREEN) & (n1 <= NDVI_NOW_BARE) & (n0 - n1 >= NDVI_MIN_DROP)
    return np.nan_to_num(out, nan=False).astype(bool)


def flooded(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Ground that is now open water and was not."""
    w0, w1 = mndwi(before), mndwi(after)
    out = (w0 < MNDWI_WAS_DRY) & (w1 >= MNDWI_NOW_WET)
    return np.nan_to_num(out, nan=False).astype(bool)
