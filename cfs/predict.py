"""Analyse one square kilometre and write the files the map reads.

    python -m cfs.predict --lat -1.2864 --lon 36.8172 --name "Nairobi CBD" \
        --before 2017 --after 2025 --out web/public/sites

For a place it writes ``<out>/<slug>/``:

- ``before.jpg``, ``after.jpg``: true-colour composites, same stretch for both
- ``layers.png``: RGBA, R = calibrated chance of new building x 255,
  G = spread of that chance across 8 flipped/rotated views x 1020 (capped),
  B = flags (1 cleared, 2 flooded, 4 no clear look before, 8 no clear look after,
  16 fewer than 2 clear looks on either date), A = 255
- ``meta.json``: corners for the map, dates, scene ids, areas, model scores
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import re
from pathlib import Path

import numpy as np
from PIL import Image

from . import rules
from .aoi import AOI
from .bands import IDX, RGB
from .composite import Composite, build, pick_tile
from .infer import load_model, logits as predict_logits, probability
from .normalize import normalise_pair

log = logging.getLogger(__name__)

FLAG_CLEARED, FLAG_FLOODED, FLAG_UNKNOWN_BEFORE, FLAG_UNKNOWN_AFTER, FLAG_THIN = 1, 2, 4, 8, 16


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def stretch(*imgs: np.ndarray) -> tuple[float, float]:
    """One brightness stretch for both dates (2nd to 99th percentile of their RGB), so
    a change in brightness on the map is a change on the ground, not in the stretch."""
    vals = np.concatenate([np.stack([im[IDX[b]] for b in RGB]).ravel() for im in imgs])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 2500.0
    lo, hi = np.percentile(vals, [2, 99])
    return float(max(0.0, lo * 0.8)), float(max(hi, lo + 500))


def true_colour(img: np.ndarray, lo: float = 0, hi: float = 2200, gamma: float = 0.85) -> np.ndarray:
    rgb = np.stack([img[IDX[b]] for b in RGB], -1)
    rgb = np.clip((np.nan_to_num(rgb, nan=0) - lo) / (hi - lo), 0, 1) ** gamma
    return (rgb * 255).astype(np.uint8)


def period(spec: str) -> tuple[dt.date, dt.date]:
    """'2017' -> whole year; '2017-2018' -> both years; '2017-06:2017-09' -> months."""
    if ":" in spec:
        a, b = spec.split(":")
        y0, m0 = map(int, a.split("-"))
        y1, m1 = map(int, b.split("-"))
        end = (dt.date(y1 + (m1 == 12), m1 % 12 + 1, 1) - dt.timedelta(days=1))
        return dt.date(y0, m0, 1), end
    if "-" in spec:
        a, b = spec.split("-")
        return dt.date(int(a), 1, 1), dt.date(int(b), 12, 31)
    return dt.date(int(spec), 1, 1), dt.date(int(spec), 12, 31)


_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def period_label(spec: str) -> str:
    """'2017-01:2017-03' -> 'Jan to Mar 2017'; '2017-11:2018-02' -> 'Nov 2017 to Feb 2018'."""
    if ":" not in spec:
        return spec.replace("-", " to ")
    a, b = spec.split(":")
    (y0, m0), (y1, m1) = (tuple(map(int, s.split("-"))) for s in (a, b))
    if y0 == y1:
        return f"{_MONTHS[m0 - 1]} to {_MONTHS[m1 - 1]} {y0}"
    return f"{_MONTHS[m0 - 1]} {y0} to {_MONTHS[m1 - 1]} {y1}"


def analyse(aoi: AOI, before: Composite, after: Composite, model, meta: dict) -> dict:
    za, zb = normalise_pair(before.image, after.image)
    z = predict_logits(model, za, zb, tta=8, tile=512)  # whole window at once, as in the browser
    prob, spread = probability(z, meta.get("temperature", 1.0))
    unknown_b = before.clear_count == 0
    unknown_a = after.clear_count == 0
    thin = (before.clear_count < 2) | (after.clear_count < 2)
    cleared = rules.cleared(before.image, after.image)
    flooded = rules.flooded(before.image, after.image)
    prob[unknown_b | unknown_a] = 0
    prob[flooded & ~unknown_b & ~unknown_a] = 0  # open water now can't be a new building
    return {"prob": prob, "spread": spread, "cleared": cleared & ~unknown_b & ~unknown_a,
            "flooded": flooded & ~unknown_b & ~unknown_a, "unknown_before": unknown_b,
            "unknown_after": unknown_a, "thin": thin}


def write_site(out: Path, name: str, aoi: AOI, before: Composite, after: Composite, res: dict, meta: dict, *,
               before_spec: str, after_spec: str, note: str = "") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = stretch(before.image, after.image)
    Image.fromarray(true_colour(before.image, lo, hi)).save(out / "before.jpg", quality=90)
    Image.fromarray(true_colour(after.image, lo, hi)).save(out / "after.jpg", quality=90)
    flags = (res["cleared"] * FLAG_CLEARED | res["flooded"] * FLAG_FLOODED | res["unknown_before"] * FLAG_UNKNOWN_BEFORE
             | res["unknown_after"] * FLAG_UNKNOWN_AFTER | res["thin"] * FLAG_THIN).astype(np.uint8)
    rgba = np.stack([
        np.round(res["prob"] * 255).astype(np.uint8),
        np.clip(np.round(res["spread"] * 1020), 0, 255).astype(np.uint8),
        flags,
        np.full(flags.shape, 255, np.uint8),
    ], -1)
    Image.fromarray(rgba, "RGBA").save(out / "layers.png", optimize=True)

    thr = meta.get("threshold", 0.5)
    rs, cs = aoi.inner_slice()
    inner = {k: v[rs, cs] for k, v in res.items()}
    known = ~(inner["unknown_before"] | inner["unknown_after"])
    ha = lambda m: round(float(m.sum()) * 100 / 10_000, 2)  # noqa: E731  10 m pixels -> hectares
    site = {
        "name": name,
        "slug": out.name,
        "lat": aoi.lat,
        "lon": aoi.lon,
        "size_m": aoi.size_m,
        "context_m": aoi.context_m,
        "corners": aoi.lonlat_corners(with_context=True),
        "inner_corners": aoi.lonlat_corners(with_context=False),
        "pixels": list(res["prob"].shape),
        "inner_slice": [rs.start, rs.stop],
        "tile": before.tile,
        "before": {"period": period_label(before_spec), "spec": before_spec, "dates": before.dates, "scenes": [s.name for s in before.scenes]},
        "after": {"period": period_label(after_spec), "spec": after_spec, "dates": after.dates, "scenes": [s.name for s in after.scenes]},
        "threshold": thr,
        "areas_ha": {
            "built": ha(inner["prob"] >= thr),
            "built_confident": ha((inner["prob"] >= 0.8) & (inner["spread"] < 0.1)),
            "cleared": ha(inner["cleared"]),
            "flooded": ha(inner["flooded"]),
        },
        "unknown_share": round(1 - float(known.mean()), 4),
        "thin_share": round(float(inner["thin"].mean()), 4),
        "note": note,
        "model": {k: meta.get(k) for k in ("arch", "params", "temperature", "threshold") if k in meta},
        "generated": dt.date.today().isoformat(),
    }
    (out / "meta.json").write_text(json.dumps(site, indent=2))
    return site


def run(lat: float, lon: float, name: str, before_spec: str, after_spec: str, out_root: Path, model_path: Path,
        size_m: float = 1000, context_m: float = 1000, note: str = "") -> dict:
    aoi = AOI(lat, lon, size_m, context_m)
    tile = pick_tile(aoi)
    aoi = aoi.in_zone(int(tile[:2]))
    model, meta = load_model(model_path)
    b = build(aoi, *period(before_spec), tile=tile)
    a = build(aoi, *period(after_spec), tile=b.tile)
    res = analyse(aoi, b, a, model, meta)
    return write_site(out_root / slugify(name), name, aoi, b, a, res, meta,
                      before_spec=before_spec, after_spec=after_spec, note=note)


def update_index(out_root: Path, order: list[str] | None = None) -> None:
    sites = []
    metas = sorted(out_root.glob("*/meta.json"))
    if order:
        rank = {s: i for i, s in enumerate(order)}
        metas.sort(key=lambda m: rank.get(m.parent.name, len(rank)))
    for m in metas:
        d = json.loads(m.read_text())
        sites.append({k: d[k] for k in ("name", "slug", "lat", "lon", "areas_ha", "note")})
    (out_root / "index.json").write_text(json.dumps(sites, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--before", default="2017")
    ap.add_argument("--after", default=str(dt.date.today().year - 1))
    ap.add_argument("--size", type=float, default=1000)
    ap.add_argument("--context", type=float, default=1000)
    ap.add_argument("--note", default="")
    ap.add_argument("--model", default="models/siamdiff.pt")
    ap.add_argument("--out", default="web/public/sites")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    site = run(args.lat, args.lon, args.name, args.before, args.after, Path(args.out), Path(args.model),
               args.size, args.context, args.note)
    update_index(Path(args.out))
    print(json.dumps(site["areas_ha"]), site["unknown_share"])


if __name__ == "__main__":
    main()
