"""Rebuild the gallery the map opens with.

    python scripts/make_gallery.py [--model models/siamdiff.pt] [--out web/public/sites]

Each place compares the same months in both years, so a wet season against a dry
one doesn't show up as "cleared".
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

from cfs.predict import run, slugify, update_index

SITES = [
    ("Eko Atlantic, Lagos", 6.4105, 3.4085, "2017-11:2018-02", "2024-11:2025-02",
     "A new district on land reclaimed from the Atlantic, filling in since 2009."),
    ("New Administrative Capital, Egypt", 30.0076, 31.7006, "2017", "2025",
     "Egypt's new capital in the desert east of Cairo, under construction since 2016."),
    ("Grand Ethiopian Renaissance Dam lake", 11.05, 35.20, "2017-01:2017-04", "2025-01:2025-04",
     "The Blue Nile valley in 2017, under the dam's reservoir since it began filling in 2020."),
    ("Novo Progresso, Pará, Brazil", -7.05, -55.45, "2017-06:2017-09", "2025-06:2025-09",
     "Farmland edging into forest along the BR-163 highway in the Amazon."),
    ("Tatu City, Kenya", -1.152, 36.889, "2017-01:2017-03", "2025-01:2025-03",
     "A planned town north of Nairobi, mostly empty plots in 2017. The model marks only a few larger "
     "buildings: most new houses are one or two pixels and show up as cleared vegetation instead."),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/siamdiff.pt")
    ap.add_argument("--out", default="web/public/sites")
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path(args.out)
    if not args.only and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, lat, lon, before, after, note in SITES:
        if args.only and args.only.lower() not in name.lower():
            continue
        site = run(lat, lon, name, before, after, out, Path(args.model), note=note)
        print(name, site["areas_ha"], "unknown", site["unknown_share"])
    update_index(out, [slugify(s[0]) for s in SITES])


if __name__ == "__main__":
    main()
