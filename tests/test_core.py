import json

import numpy as np
import pytest
import torch

from cfs import metrics, oscd, rules
from cfs.aoi import AOI
from cfs.archive import harmonise_offset, tile_path
from cfs.bands import BANDS, IDX
from cfs.infer import _dihedral, _undo, logits
from cfs.mgrs import candidate_tiles, tile_id
from cfs.model import SiamDiff
from cfs.normalize import normalise_pair
from cfs.predict import period, period_label


@pytest.mark.parametrize("lat,lon,tile", [
    (-1.2864, 36.8172, "37MBU"),  # Nairobi
    (48.8566, 2.3522, "31UDQ"),  # Paris
    (40.7128, -74.0060, "18TWL"),  # New York
    (-33.8688, 151.2093, "56HLH"),  # Sydney
    (60.39, 5.32, "32VKN"),  # Bergen: the Norway exception puts it in zone 32
])
def test_tile_id(lat, lon, tile):
    assert tile_id(lat, lon) == tile


def test_candidates_start_with_own_tile():
    assert candidate_tiles(-1.2864, 36.8172)[0] == "37MBU"


def test_tile_path():
    assert tile_path("37MBU") == "sentinel-s2-l2a-cogs/37/M/BU"
    assert tile_path("07VEH") == "sentinel-s2-l2a-cogs/7/V/EH"


def test_harmonise_offset():
    assert harmonise_offset({"s2:processing_baseline": "03.01"}) == 0
    assert harmonise_offset({"s2:processing_baseline": "05.11", "earthsearch:boa_offset_applied": True}) == 0
    assert harmonise_offset({"s2:processing_baseline": "04.00"}) == -1000


def test_aoi_grid():
    a = AOI(-1.2864, 36.8172)
    l, b, r, t = a.utm_bounds()
    assert (r - l, t - b) == (3000, 3000) and l % 10 == 0
    rs, cs = a.inner_slice()
    assert (rs.stop - rs.start) == 100
    assert len(a.lonlat_corners()) == 4


def test_period():
    assert period("2017")[0].isoformat() == "2017-01-01"
    assert period("2018-2019")[1].isoformat() == "2019-12-31"
    s, e = period("2024-11:2025-02")
    assert (s.isoformat(), e.isoformat()) == ("2024-11-01", "2025-02-28")


def test_normalise_removes_global_gain():
    rng = np.random.default_rng(1)
    a = rng.uniform(500, 3000, (10, 32, 32)).astype(np.float32)
    za, zb = normalise_pair(a, a.copy())
    assert np.allclose(za, zb)
    za2, zb2 = normalise_pair(a * 1.3, a * 1.3)  # brighter haze on both dates
    assert np.allclose(za2, zb2)
    a[:, 0, 0] = np.nan
    za, _ = normalise_pair(a, a)
    assert za[0, 0, 0] == 0


def test_model_shapes_and_symmetry_of_tta():
    m = SiamDiff()
    x = torch.randn(1, 10, 37, 45)
    assert m(x, x).shape == (1, 37, 45)
    y = torch.randn(1, 1, 8, 8)
    for k in range(8):
        assert torch.equal(_undo(_dihedral(y, k), k), y)
    z = logits(m, x[0].numpy(), x[0].numpy(), tta=2, tile=32, overlap=8)
    assert z.shape == (2, 37, 45) and np.isfinite(z).all()


def test_metrics():
    p = np.array([1, 1, 0, 0], bool)
    t = np.array([1, 0, 1, 0], bool)
    s = metrics.scores(metrics.confusion(p, t))
    assert s["precision"] == 0.5 and s["recall"] == 0.5 and abs(s["iou"] - 1 / 3) < 1e-9
    rel = metrics.reliability(np.array([0.1, 0.9]), np.array([0, 1]))
    assert rel["ece"] == pytest.approx(0.1)


def test_rules():
    before = np.full((len(BANDS), 2, 2), 1000.0)
    after = before.copy()
    before[IDX["B08"]] = 4000  # green
    before[IDX["B04"]] = 500
    after[IDX["B08"]], after[IDX["B04"]] = 1500, 1400  # bare
    assert rules.cleared(before, after).all()
    before[IDX["B11"]] = 2000  # dry then
    after[IDX["B03"]], after[IDX["B11"]] = 1200, 300  # water now
    assert rules.flooded(before, after).all()
    assert not rules.flooded(after, after).any()


def test_oscd_loader_and_training(fake_oscd, tmp_path):
    from cfs import calibrate, train

    tr, te = oscd.cities(fake_oscd)
    assert tr == ["alpha", "beta", "gamma"] and te == ["delta"]
    p = oscd.load(fake_oscd, "alpha", "train")
    assert p.a.shape == (10, 72, 72) and p.label.sum() == 400
    out = tmp_path / "m.pt"
    train.main(["--data", str(fake_oscd), "--out", str(out), "--iters", "4", "--batch", "2", "--crop", "48",
                "--ctx", "64", "--eval-every", "2", "--val", "gamma"])
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["val_cities"] == ["gamma"] and out.exists()
    calibrate.main(["--data", str(fake_oscd), "--model", str(out), "--tta", "2", "--plot", str(tmp_path / "r.png")])
    ev = json.loads(out.with_suffix(".eval.json").read_text())
    assert ev["temperature"] > 0 and 0 < ev["threshold"] < 1


def test_period_label():
    assert period_label("2017") == "2017"
    assert period_label("2017-01:2017-03") == "Jan to Mar 2017"
    assert period_label("2017-11:2018-02") == "Nov 2017 to Feb 2018"
