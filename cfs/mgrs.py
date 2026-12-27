"""Latitude/longitude to the MGRS 100 km square that names a Sentinel-2 tile.

Sentinel-2 tiles are named after MGRS grid squares (for example 37MBU over Nairobi).
This is the standard MGRS letter arithmetic on top of UTM, written out so the
pipeline has no extra dependency.
"""

from __future__ import annotations

import math

from pyproj import Transformer

_BANDS = "CDEFGHJKLMNPQRSTUVWX"  # 8 degree latitude bands from 80S, no I or O
_COL_SETS = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")
_ROW_LETTERS = "ABCDEFGHJKLMNPQRSTUV"


def utm_zone(lat: float, lon: float) -> int:
    zone = int((lon + 180) // 6) + 1
    if 56 <= lat < 64 and 3 <= lon < 12:
        return 32
    if 72 <= lat < 84:
        if 0 <= lon < 9:
            return 31
        if 9 <= lon < 21:
            return 33
        if 21 <= lon < 33:
            return 35
        if 33 <= lon < 42:
            return 37
    return min(zone, 60)


def lat_band(lat: float) -> str:
    if not -80 <= lat <= 84:
        raise ValueError("MGRS covers 80S to 84N")
    return _BANDS[min(int((lat + 80) // 8), len(_BANDS) - 1)]


def utm_epsg(lat: float, zone: int) -> int:
    return (32600 if lat >= 0 else 32700) + zone


def to_utm(lat: float, lon: float, zone: int | None = None) -> tuple[int, float, float]:
    zone = zone or utm_zone(lat, lon)
    t = Transformer.from_crs(4326, utm_epsg(lat, zone), always_xy=True)
    x, y = t.transform(lon, lat)
    return zone, x, y


def square_letters(zone: int, easting: float, northing: float, south: bool) -> str:
    """The two letters of the 100 km square holding a UTM coordinate."""
    col = _COL_SETS[(zone - 1) % 3][int(easting // 100_000) - 1]
    n = northing + (10_000_000 if south and northing < 0 else 0)
    offset = 5 if zone % 2 == 0 else 0
    row = _ROW_LETTERS[(int(n // 100_000) + offset) % 20]
    return col + row


def tile_id(lat: float, lon: float) -> str:
    """MGRS tile id such as '37MBU' for a point."""
    zone, x, y = to_utm(lat, lon)
    return f"{zone:02d}{lat_band(lat)}{square_letters(zone, x, y, lat < 0)}"


def candidate_tiles(lat: float, lon: float, margin_m: float = 2_000) -> list[str]:
    """Tile ids worth trying for a point, nearest first.

    Sentinel-2 tiles are 109.8 km wide and overlap their neighbours by 9.8 km, so a
    window near an edge may sit wholly inside the neighbour instead. We return the
    tile for the point and for points nudged by ``margin_m`` in each direction.
    """
    zone, x, y = to_utm(lat, lon)
    t = Transformer.from_crs(utm_epsg(lat, zone), 4326, always_xy=True)
    out: list[str] = []
    for dx, dy in ((0, 0), (-margin_m, 0), (margin_m, 0), (0, -margin_m), (0, margin_m),
                   (-margin_m, -margin_m), (margin_m, margin_m), (-margin_m, margin_m), (margin_m, -margin_m)):
        lo, la = t.transform(x + dx, y + dy)
        tid = f"{zone:02d}{lat_band(la)}{square_letters(zone, x + dx, y + dy, la < 0)}"
        if tid not in out:
            out.append(tid)
    # A neighbour 100 km square can also hold the window thanks to the overlap.
    for dx, dy in ((-100_000, 0), (0, 100_000)):
        xx, yy = x + dx, y + dy
        if 100_000 <= xx < 900_000:
            lo, la = t.transform(xx, yy)
            if math.isfinite(la) and -80 <= la <= 84:
                tid = f"{zone:02d}{lat_band(la)}{square_letters(zone, xx, yy, la < 0)}"
                if tid not in out:
                    out.append(tid)
    return out
