"""Download OSCD and unpack it into the layout cfs.oscd expects.

    python scripts/fetch_oscd.py data/oscd

The three official zip files, from the Hugging Face copy that TorchGeo uses (pinned
revision, checked against TorchGeo's SHA-256 sums). OSCD itself: Daudt et al.,
IGARSS 2018, https://rcdaudt.github.io/oscd/
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://huggingface.co/datasets/hkristen/oscd/resolve/4958d786c1389ede1511d91a6ecf1a75c4074933/"
FILES = {
    "Onera Satellite Change Detection dataset - Images.zip": "940b87887511058a933e67cd6d0e43e2eb825a55d8e79a50983dee7f23003656",
    "Onera Satellite Change Detection dataset - Train Labels.zip": "89fb54cd12ad0dbea6c447528139dec305b865294215434bf6dd170fb8fd3ca5",
    "Onera Satellite Change Detection dataset - Test Labels.zip": "2e195eaa1b788b99fa93ea8073e3780bc0b763000b0c49dbf70548acf1e5d67d",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, digest: str, dest: Path) -> Path:
    path = dest / name
    if path.exists() and sha256(path) == digest:
        return path
    url = BASE + urllib.parse.quote(name)
    print("downloading", name, flush=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(path, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    got = sha256(path)
    if got != digest:
        raise RuntimeError(f"{name}: sha256 {got} != {digest}")
    return path


def find_dir(root: Path, predicate) -> Path:
    for p in sorted(root.rglob("*")):
        if p.is_dir() and predicate(p):
            return p
    raise FileNotFoundError(f"nothing matching under {root}")


def has_city_labels(p: Path) -> bool:
    return any(c.is_dir() and (c / "cm").is_dir() for c in p.iterdir())


def main(dest: str) -> None:
    dest_p = Path(dest)
    raw = dest_p / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        z = download(name, digest, raw)
        out = raw / z.stem
        if not out.exists():
            with zipfile.ZipFile(z) as f:
                f.extractall(out)
    images = find_dir(raw / "Onera Satellite Change Detection dataset - Images",
                      lambda p: any((c / "imgs_1_rect").is_dir() for c in p.iterdir() if c.is_dir()))
    train_l = find_dir(raw / "Onera Satellite Change Detection dataset - Train Labels", has_city_labels)
    test_l = find_dir(raw / "Onera Satellite Change Detection dataset - Test Labels", has_city_labels)
    for src, name in ((images, "images"), (train_l, "train_labels"), (test_l, "test_labels")):
        link = dest_p / name
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            shutil.rmtree(link)
        link.symlink_to(src.resolve(), target_is_directory=True)
        print(name, "->", src)
    # The split is defined by which label folder a city's mask is in.
    for split, folder in (("train", train_l), ("test", test_l)):
        names = sorted(c.name for c in folder.iterdir() if (c / "cm").is_dir())
        listed = images / f"{split}.txt"
        print(f"{split} ({len(names)}):", ",".join(names), "| listed:", listed.read_text().strip() if listed.exists() else "-")
        (dest_p / f"{split}.txt").write_text(",".join(names))
    city = sorted(c.name for c in train_l.iterdir() if (c / "cm").is_dir())[0]
    print("sample image files:", sorted(x.name for x in (images / city / "imgs_1_rect").iterdir()))
    print("sample label files:", sorted(x.name for x in (train_l / city / "cm").iterdir()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/oscd")
