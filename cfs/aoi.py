"""Areas of interest: a square of ground around a point, on a UTM 10 m grid."""

from __future__ import annotations

from dataclasses import dataclass, replace

from pyproj import Transformer

from .mgrs import to_utm, utm_epsg, utm_zone


@dataclass(frozen=True)
class AOI:
    lat: float
    lon: float
    size_m: float = 1000.0  # side of the square we report on
    context_m: float = 1000.0  # extra ground read on every side (normalisation, receptive field)
    zone_override: int | None = None  # use the zone of the tile we read from

    @property
    def zone(self) -> int:
        return self.zone_override or utm_zone(self.lat, self.lon)

    def in_zone(self, zone: int) -> "AOI":
        return replace(self, zone_override=zone)

    @property
    def epsg(self) -> int:
        return utm_epsg(self.lat, self.zone)

    def utm_bounds(self, with_context: bool = True) -> tuple[float, float, float, float]:
        """(left, bottom, right, top) snapped to the 10 m grid Sentinel-2 uses."""
        _, x, y = to_utm(self.lat, self.lon, self.zone)
        half = self.size_m / 2 + (self.context_m if with_context else 0)
        snap = lambda v: round(v / 10) * 10  # noqa: E731
        return snap(x - half), snap(y - half), snap(x + half), snap(y + half)

    def inner_slice(self) -> tuple[slice, slice]:
        """Rows/cols of the reported square inside the context window."""
        c = int(round(self.context_m / 10))
        n = int(round(self.size_m / 10))
        return slice(c, c + n), slice(c, c + n)

    def lonlat_corners(self, with_context: bool = False) -> list[list[float]]:
        """[[lon, lat], ...] for top-left, top-right, bottom-right, bottom-left.

        MapLibre image sources take four corners, so the UTM square is drawn exactly
        (it is slightly rotated in lon/lat away from the zone's central meridian).
        """
        l, b, r, t = self.utm_bounds(with_context)
        tr = Transformer.from_crs(self.epsg, 4326, always_xy=True)
        return [list(tr.transform(x, y)) for x, y in ((l, t), (r, t), (r, b), (l, b))]
