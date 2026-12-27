"""The Onera Satellite Change Detection (OSCD) dataset.

24 pairs of Sentinel-2 images (2015-2018) of cities on five continents, each with a
hand-drawn mask of urban change: new buildings and roads. 14 pairs are for training
and 10 for testing. Daudt et al., IGARSS 2018. https://rcdaudt.github.io/oscd/

Expected layout (the official zip files, unpacked into one folder):

    <root>/images/<city>/imgs_1_rect/B01.tif ... B12.tif, B8A.tif
    <root>/images/<city>/imgs_2_rect/...
    <root>/train.txt, test.txt   (comma-separated city names, from the label folders)
    <root>/train_labels/<city>/cm/cm.png  or  <city>/cm/<city>-cm.tif
    <root>/test_labels/<city>/cm/...

``scripts/fetch_oscd.py`` builds this from the archives.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from .bands import BANDS


@dataclass
class Pair:
    city: str
    a: np.ndarray  # (bands, H, W) float32 reflectance x 10000
    b: np.ndarray
    label: np.ndarray  # (H, W) uint8, 1 = change


def _split(root: Path, name: str) -> list[str]:
    f = root / f"{name}.txt"  # written by scripts/fetch_oscd.py from the label folders
    txt = (f if f.exists() else root / "images" / f"{name}.txt").read_text()
    return [c.strip() for c in txt.replace("\n", ",").split(",") if c.strip()]


def cities(root: str | Path) -> tuple[list[str], list[str]]:
    root = Path(root)
    return _split(root, "train"), _split(root, "test")


def _read_bands(folder: Path) -> np.ndarray:
    arrays = []
    shape = None
    for band in BANDS:
        f = folder / f"{band}.tif"
        if not f.exists():  # some copies name files like <city>_B02.tif
            hits = sorted(folder.glob(f"*{band}.tif"))
            if not hits:
                raise FileNotFoundError(f)
            f = hits[0]
        with rasterio.open(f) as ds:
            arr = ds.read(1).astype(np.float32)
        shape = shape or arr.shape
        if arr.shape != shape:  # the rect folders should already be on one grid
            arr = np.array(Image.fromarray(arr).resize(shape[::-1], Image.BILINEAR))
        arrays.append(arr)
    return np.stack(arrays)


def _read_label(folder: Path, city: str) -> np.ndarray:
    tifs = sorted(folder.glob("*-cm.tif")) or sorted(folder.glob("*.tif"))
    if tifs:
        with rasterio.open(tifs[0]) as ds:
            v = ds.read(1)
        return (v > 1).astype(np.uint8) if v.max() > 1 else (v > 0).astype(np.uint8)
    png = folder / "cm.png"
    v = np.array(Image.open(png).convert("L"))
    return (v > 0).astype(np.uint8)


def load(root: str | Path, city: str, split: str) -> Pair:
    root = Path(root)
    img = root / "images" / city
    a = _read_bands(img / "imgs_1_rect")
    b = _read_bands(img / "imgs_2_rect")
    label = _read_label(root / f"{split}_labels" / city / "cm", city)
    h, w = label.shape
    return Pair(city, a[:, :h, :w], b[:, :h, :w], label)
