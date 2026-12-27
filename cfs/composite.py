"""Cloud-free composites: the median of several clear looks at the same ground.

A single Sentinel-2 scene over the tropics is rarely clear everywhere. We rank the
scenes in a period by their scene-level cloud cover, check each one's scene
classification band (SCL) over our window, keep the clearest few, and take the
per-pixel median of the pixels SCL calls clear. The count of clear looks per pixel
is kept: where it is zero we have no idea what is on the ground, and the map says so.
"""

from __future__ import annotations

import datetime as dt
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

from .aoi import AOI
from .archive import GDAL_ENV, Scene, list_scenes, with_metadata
from .bands import BANDS, SCL_CLEAR
from .mgrs import candidate_tiles

log = logging.getLogger(__name__)


@dataclass
class Composite:
    image: np.ndarray  # (bands, H, W) float32, reflectance x 10000, NaN where unknown
    clear_count: np.ndarray  # (H, W) uint8
    scenes: list[Scene] = field(default_factory=list)
    tile: str = ""

    @property
    def dates(self) -> list[str]:
        return [s.date.isoformat() for s in self.scenes]


def _read(href: str, bounds, shape, resampling) -> np.ndarray:
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(href) as ds:
            b = transform_bounds(f"EPSG:{bounds[4]}", ds.crs, *bounds[:4]) if ds.crs.to_epsg() != bounds[4] else bounds[:4]
            w = from_bounds(*b, transform=ds.transform)
            return ds.read(1, window=w, out_shape=shape, resampling=resampling, boundless=True, fill_value=0)


def _safe(fn):
    def wrapped(x):
        try:
            return fn(x)
        except Exception as e:  # noqa: BLE001  archive gaps: log and move on
            log.warning("skipping %s: %s", getattr(x, "name", x), e)
            return None
    return wrapped


def tile_covers(tile: str, aoi: AOI) -> bool:
    """Whether a tile's footprint wholly contains the AOI (context included)."""
    scenes = list_scenes(tile, dt.date(2024, 1, 1), dt.date(2024, 3, 31)) or list_scenes(tile, dt.date(2019, 1, 1), dt.date(2019, 12, 31))
    if not scenes:
        return False
    with rasterio.Env(**GDAL_ENV), rasterio.open(scenes[0].vsi("SCL")) as ds:
        l, b, r, t = aoi.in_zone(int(tile[:2])).utm_bounds()
        L, B, R, T = ds.bounds
        return L <= l and B <= b and r <= R and t <= T


def pick_tile(aoi: AOI) -> str:
    for tile in candidate_tiles(aoi.lat, aoi.lon):
        try:
            if tile_covers(tile, aoi):
                return tile
        except Exception as e:  # missing tile folders are normal at the edges
            log.debug("tile %s: %s", tile, e)
    raise LookupError(f"no Sentinel-2 tile wholly covers {aoi}")


def build(aoi: AOI, start: dt.date, end: dt.date, *, tile: str | None = None, max_scenes: int = 5,
          max_candidates: int = 16, max_cloud: float = 70.0, min_clear: float = 0.25,
          workers: int = 8) -> Composite:
    tile = tile or pick_tile(aoi)
    aoi = aoi.in_zone(int(tile[:2]))  # read on the tile's own grid, no reprojection
    l, b, r, t = aoi.utm_bounds()
    shape = (int(round((t - b) / 10)), int(round((r - l) / 10)))
    bounds = (l, b, r, t, aoi.epsg)

    scenes = list_scenes(tile, start, end)
    with ThreadPoolExecutor(workers) as ex:
        scenes = [s for s in ex.map(_safe(with_metadata), scenes) if s is not None]
    scenes = [s for s in scenes if s.cloud_cover is None or s.cloud_cover <= max_cloud]
    scenes.sort(key=lambda s: (s.cloud_cover if s.cloud_cover is not None else 100.0))
    scenes = scenes[:max_candidates]
    if not scenes:
        raise LookupError(f"no scenes for {tile} between {start} and {end}")

    # Clear fraction of each candidate over our window, from the cheap SCL band.
    with ThreadPoolExecutor(workers) as ex:
        scls = list(ex.map(_safe(lambda s: _read(s.vsi("SCL"), bounds, shape, Resampling.nearest)), scenes))
    ranked = []
    for s, scl in zip(scenes, scls):
        if scl is None:  # a few scenes in the archive have missing files
            continue
        clear = np.isin(scl, SCL_CLEAR)
        ranked.append((clear.mean(), s, clear))
    if not ranked:
        raise LookupError(f"no readable scenes for {tile} between {start} and {end}")
    ranked.sort(key=lambda x: -x[0])
    chosen = [(s, c) for frac, s, c in ranked if frac >= min_clear][:max_scenes]
    if not chosen:
        chosen = [(ranked[0][1], ranked[0][2])]
    log.info("%s %s..%s: using %s", tile, start, end, [(s.date.isoformat(), round(float(c.mean()), 2)) for s, c in chosen])

    jobs = [(s, band) for s, _ in chosen for band in BANDS]
    with ThreadPoolExecutor(workers) as ex:
        arrays = list(ex.map(lambda j: _read(j[0].vsi(j[1]), bounds, shape, Resampling.bilinear), jobs))

    stack = np.empty((len(chosen), len(BANDS), *shape), np.float32)
    for k, (s, band) in enumerate(jobs):
        i, j = divmod(k, len(BANDS))
        stack[i, j] = arrays[k].astype(np.float32) + s.offset
    masks = np.stack([c for _, c in chosen])  # (n, H, W)
    masks &= (stack > 0).all(axis=1)  # zeros are no-data
    stack[~np.broadcast_to(masks[:, None], stack.shape)] = np.nan
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            image = np.nanmedian(stack, axis=0)
    return Composite(image=image.astype(np.float32), clear_count=masks.sum(0).astype(np.uint8),
                     scenes=[s for s, _ in chosen], tile=tile)
