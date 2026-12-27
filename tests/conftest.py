import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin

ALL_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]


def _write_city(root, city, split, rng, size=72):
    for k in (1, 2):
        d = root / "images" / city / f"imgs_{k}_rect"
        d.mkdir(parents=True)
        for band in ALL_BANDS:
            arr = rng.integers(500, 3000, (size, size)).astype(np.uint16)
            if k == 2:
                arr[20:40, 20:40] += 2000  # a "new building"
            with rasterio.open(d / f"{band}.tif", "w", driver="GTiff", width=size, height=size, count=1,
                               dtype="uint16", transform=from_origin(0, 0, 10, 10)) as ds:
                ds.write(arr, 1)
    cm = np.zeros((size, size), np.uint8)
    cm[20:40, 20:40] = 255
    d = root / f"{split}_labels" / city / "cm"
    d.mkdir(parents=True)
    Image.fromarray(cm).save(d / "cm.png")


@pytest.fixture
def fake_oscd(tmp_path):
    rng = np.random.default_rng(0)
    for c in ("alpha", "beta", "gamma"):
        _write_city(tmp_path, c, "train", rng)
    _write_city(tmp_path, "delta", "test", rng)
    (tmp_path / "images" / "train.txt").write_text("alpha,beta,gamma")
    (tmp_path / "images" / "test.txt").write_text("delta")
    return tmp_path
