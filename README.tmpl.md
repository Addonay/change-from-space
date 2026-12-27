# What got built here?

Pick any square kilometre on Earth and see what was built, cleared or flooded since
2017. New buildings and roads come from a change-detection model trained on free
Sentinel-2 imagery; cleared land and new water come from simple spectral rules; and
every answer carries a confidence layer that says when not to trust it.

**Live: https://change-from-space.vercel.app** (needs a browser with WebGL)

![Dragging between 2017 and 2025 over Eko Atlantic, Egypt's new capital and the Grand Ethiopian Renaissance Dam lake](docs/demo.gif)

It runs entirely in the browser. When you pick a spot, the page lists scenes in the
public Sentinel-2 archive on AWS, reads only the pixels it needs from each image,
builds cloud-free composites for both dates, and runs the model with ONNX Runtime.
There is no server.

## What you are looking at

| Layer | Where it comes from | Trust it when |
| --- | --- | --- |
| **Pink: new building or road** | A Siamese U-Net trained on OSCD, calibrated | The pink is solid. Striped pink means the answer changes when the image is flipped or rotated, or rests on one cloud-free look. |
| **Orange: vegetation cleared** | A rule: NDVI was at least 0.45 and is now at most 0.25 | Both dates are from the same season (the gallery always is). |
| **Blue: new open water** | A rule: MNDWI went from below 0 to at least 0.15 | The water stayed. Composites are medians, so short floods vanish. |
| **Grey stripes: no clear look** | No cloud-free observation on one of the dates | Never: we don't know what is there. |

The slider sets how sure the model must be before a pixel turns pink. The model's
scores are temperature-scaled, which makes them roughly honest but not exact: on the
OSCD test cities, pixels it scored 75% had really changed about 57% of the time, and
pixels it scored 14% about 23% of the time (see the reliability diagram below). Read
the percentages as "more or less likely", not as exact odds.

## How well it works

Scores on the 10 OSCD test cities the model never saw during training or tuning,
per pixel, change class only:

| | Precision | Recall | F1 | IoU |
| --- | --- | --- | --- | --- |
| This model, threshold {thr} (chosen on validation cities) | {p_t} | {r_t} | **{f1_t}** | {iou_t} |
| This model, threshold 0.5 | {p_5} | {r_5} | {f1_5} | {iou_5} |

The architecture comes from the paper that introduced OSCD (Daudt et al., ICIP 2018),
but I haven't reproduced their exact setup (they use all 13 bands, I use 10), so I
don't put their numbers in this table.

Calibration (expected calibration error, lower is better): **{ece_raw}** before
temperature scaling, **{ece_cal}** after (T = {temp}).

![Reliability diagram](docs/reliability.png)

Most pixels sit near 0%, which is why the overall error is small; in the middle and
upper ranges the curve still sags below the diagonal, so high scores are somewhat
overconfident even after scaling.

F1 per test city: {per_city}.

{reading}

## Compute, and what that limited

Trained on a free GitHub Actions runner ({machine}), no GPU, in {train_minutes}
minutes: {iters} steps of 16 random 96 x 96 crops, which is why the model is small
({params} parameters) and the data augmentation is simple. A first run of 6,000 steps
reached F1 0.36; this one, 16,000 steps with more weight on the rare change pixels,
reached the scores above. Validation F1 had flattened by the end, so more of the same
training would not help much. The log is in [`docs/training/`](docs/training/). The run is reproducible:
[`.github/workflows/train.yml`](.github/workflows/train.yml) downloads the data,
trains, calibrates and exports, and commits the result to the `trained-model` branch.
With a GPU, the obvious next steps are a pretrained encoder, longer training and
more change-detection data than OSCD's 24 cities.

## Limits worth knowing

- **10 m pixels.** A small house is one or two pixels. The model sees estates, not homes.
- **OSCD labels urban change only.** That is why clearing and water use rules instead
  of the model, and why the model may also light up on quarries, fresh tarmac or
  bare earth from construction.
- **Different processing levels.** OSCD images are top-of-atmosphere (L1C); the
  archive the map reads is surface reflectance (L2A). The model never sees absolute
  brightness: each band is log-compressed and standardised jointly over the two
  dates of one place, and training jitters each band's gain. That narrows the gap;
  it does not remove it.
- **Seasons.** Comparing a wet month with a dry one makes healthy farmland look
  "cleared". The gallery compares matching months; when you pick a spot, choose
  matching months too.
- **2017 coverage.** Some places have few clear scenes in 2017 (one satellite until
  mid-2017, and archive gaps). The panel lists exactly which scenes were used.
- **Since 2022 ESA adds 1000 to L2A values.** Earth Search removes this offset when it
  writes the COGs and marks it in each scene's metadata; the code checks that flag
  so 2025 images are not brighter than 2017 ones by accident.

## Running it yourself

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -m "not network"

# Train (about 5 GB of RAM, a CPU is enough)
python scripts/fetch_oscd.py data/oscd
python -m cfs.train --data data/oscd --out models/siamdiff.pt
python -m cfs.calibrate --data data/oscd --model models/siamdiff.pt
python -m cfs.export_onnx --model models/siamdiff.pt --out web/public/model.onnx

# Analyse a place from the command line, or rebuild the gallery
python -m cfs.predict --lat -1.152 --lon 36.889 --name "Tatu City" \
    --before 2017-01:2017-03 --after 2025-01:2025-03
python scripts/make_gallery.py

# The map
cd web && npm install && npm run dev
```

## How it is put together

- `cfs/archive.py`: lists scenes straight from the `sentinel-cogs` S3 bucket (no STAC
  API needed) and reads windows from Cloud-Optimised GeoTIFFs with range requests.
- `cfs/mgrs.py`: latitude/longitude to the MGRS tile names Sentinel-2 uses, including
  tiles from the neighbouring UTM zone near zone edges.
- `cfs/composite.py`: ranks scenes by cloud cover, checks the scene classification band
  over your window, and takes per-pixel medians of the clear looks.
- `cfs/model.py`: FC-Siam-diff, after Daudt, Le Saux and Boulch (ICIP 2018).
- `cfs/train.py`, `cfs/calibrate.py`: training, temperature scaling, test scores.
- `cfs/rules.py`: the clearing and water rules.
- `web/src/live/`: the same pipeline in TypeScript for the browser (UTM maths, bucket
  listing, COG reads with geotiff.js, ONNX Runtime Web).

## Data and credits

- Imagery: Copernicus Sentinel-2 data, processed by ESA; Cloud-Optimised GeoTIFFs and
  metadata by Element 84 on the AWS Registry of Open Data.
- Training data: Onera Satellite Change Detection dataset, R. Caye Daudt, B. Le Saux,
  A. Boulch, Y. Gousseau, "Urban Change Detection for Multispectral Earth Observation
  Using Convolutional Neural Networks", IGARSS 2018. Downloaded from the copy TorchGeo
  uses, checked against its published checksums.
- Basemap: OpenFreeMap, OpenStreetMap contributors.

MIT licence for the code. The trained weights inherit whatever terms apply to OSCD.
