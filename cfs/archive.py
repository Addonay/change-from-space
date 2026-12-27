"""Find and read Sentinel-2 L2A scenes from the public AWS archive.

The archive is the ``sentinel-cogs`` bucket of the AWS Registry of Open Data: every
scene is a folder of Cloud-Optimised GeoTIFFs plus a STAC item JSON, laid out as
``sentinel-s2-l2a-cogs/{zone}/{band}/{square}/{year}/{month}/{scene}/``.

We list folders with plain S3 ListObjectsV2 requests instead of a STAC search API, so
the only host we need is the bucket itself, and we read only the pixels inside the
window we care about (HTTP range requests through GDAL).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache

BUCKET_URL = os.environ.get("CFS_BUCKET_URL", "https://sentinel-cogs.s3.us-west-2.amazonaws.com")
PREFIX = "sentinel-s2-l2a-cogs"
_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

# GDAL settings that keep COG reads to a few range requests.
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "VSI_CACHE": "TRUE",
    "VSI_CACHE_SIZE": 256 * 1024 * 1024,
    "GDAL_CACHEMAX": 512,
    "GDAL_HTTP_MAX_RETRY": 4,
    "GDAL_HTTP_RETRY_DELAY": 1,
}


def _get(url: str, timeout: float = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "change-from-space/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def list_prefixes(prefix: str) -> list[str]:
    """Immediate sub-folders of a bucket prefix (handles pagination)."""
    out: list[str] = []
    token = None
    while True:
        q = {"list-type": "2", "prefix": prefix, "delimiter": "/", "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        root = ET.fromstring(_get(f"{BUCKET_URL}/?{urllib.parse.urlencode(q)}"))
        out += [p.text for p in root.findall("s3:CommonPrefixes/s3:Prefix", _NS) if p.text]
        if root.findtext("s3:IsTruncated", default="false", namespaces=_NS) != "true":
            return out
        token = root.findtext("s3:NextContinuationToken", namespaces=_NS)


def tile_path(tile: str) -> str:
    m = re.fullmatch(r"(\d{1,2})([C-X])([A-Z]{2})", tile)
    if not m:
        raise ValueError(f"not a tile id: {tile}")
    return f"{PREFIX}/{int(m[1])}/{m[2]}/{m[3]}"


@dataclass(frozen=True)
class Scene:
    tile: str
    name: str
    path: str  # bucket key prefix ending in '/'
    date: dt.date
    cloud_cover: float | None = None
    offset: int = 0  # value to add to reach harmonised reflectance x 10000

    def href(self, band: str) -> str:
        return f"{BUCKET_URL}/{self.path}{band}.tif"

    def vsi(self, band: str) -> str:
        return f"/vsicurl/{self.href(band)}"


_SCENE_RE = re.compile(r"S2[ABC]_(\w{5})_(\d{8})_(\d+)_L2A")


def list_scenes(tile: str, start: dt.date, end: dt.date) -> list[Scene]:
    """Scenes of one tile between two dates (inclusive), without metadata."""
    base = tile_path(tile)
    scenes: list[Scene] = []
    for year in range(start.year, end.year + 1):
        m0 = start.month if year == start.year else 1
        m1 = end.month if year == end.year else 12
        for month in range(m0, m1 + 1):
            for p in list_prefixes(f"{base}/{year}/{month}/"):
                name = p.rstrip("/").rsplit("/", 1)[-1]
                m = _SCENE_RE.fullmatch(name)
                if not m:
                    continue
                d = dt.datetime.strptime(m[2], "%Y%m%d").date()
                if start <= d <= end:
                    scenes.append(Scene(tile, name, p, d))
    # A datatake can appear twice (sequence _0 and a reprocessed _1): keep the newest.
    latest: dict[str, Scene] = {}
    for s in scenes:
        m = _SCENE_RE.fullmatch(s.name)
        key = s.name.rsplit("_", 2)[0]
        if key not in latest or int(m[3]) > int(_SCENE_RE.fullmatch(latest[key].name)[3]):
            latest[key] = s
    return sorted(latest.values(), key=lambda s: (s.date, s.name))


def harmonise_offset(props: dict) -> int:
    """Offset to add so values match the pre-2022 scale.

    From processing baseline 04.00 (25 January 2022) ESA adds 1000 to every L2A
    value. Earth Search removes it when it writes the COGs and records that in
    ``earthsearch:boa_offset_applied``; if a scene says otherwise we remove it here.
    Without this, every post-2022 "after" image looks brighter than its "before".
    """
    baseline = props.get("s2:processing_baseline")
    try:
        new = float(baseline) >= 4.0
    except (TypeError, ValueError):
        new = False
    if new and not props.get("earthsearch:boa_offset_applied", False):
        return -1000
    return 0


@lru_cache(maxsize=4096)
def scene_metadata(path: str) -> dict:
    name = path.rstrip("/").rsplit("/", 1)[-1]
    return json.loads(_get(f"{BUCKET_URL}/{path}{name}.json"))


def with_metadata(scene: Scene) -> Scene:
    props = scene_metadata(scene.path).get("properties", {})
    return Scene(scene.tile, scene.name, scene.path, scene.date,
                 cloud_cover=props.get("eo:cloud_cover"), offset=harmonise_offset(props))
