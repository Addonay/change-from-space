"""Download OSCD and unpack it into the layout cfs.oscd expects.

    python scripts/fetch_oscd.py data/oscd

Uses the copy TorchGeo keeps on Hugging Face (dataset ``torchgeo/oscd``), which holds
the three official zip files. OSCD itself: Daudt et al., IGARSS 2018,
https://rcdaudt.github.io/oscd/
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download


def find_dir(root: Path, predicate) -> Path:
    for p in sorted(root.rglob("*")):
        if p.is_dir() and predicate(p):
            return p
    raise FileNotFoundError(f"nothing matching under {root}")


def main(dest: str) -> None:
    dest_p = Path(dest)
    raw = dest_p / "raw"
    snap = Path(snapshot_download("torchgeo/oscd", repo_type="dataset", local_dir=raw / "hf"))
    zips = sorted(snap.rglob("*.zip"))
    print("archives:", [z.name for z in zips])
    for z in zips:
        out = raw / z.stem
        if not out.exists():
            with zipfile.ZipFile(z) as f:
                f.extractall(out)
    images = find_dir(raw, lambda p: (p / "train.txt").exists() and (p / "test.txt").exists())
    train_l = find_dir(raw, lambda p: "train labels" in str(p).lower() and any(c.is_dir() and (c / "cm").exists() for c in p.iterdir()))
    test_l = find_dir(raw, lambda p: "test labels" in str(p).lower() and any(c.is_dir() and (c / "cm").exists() for c in p.iterdir()))
    for src, name in ((images, "images"), (train_l, "train_labels"), (test_l, "test_labels")):
        link = dest_p / name
        if link.exists() or link.is_symlink():
            link.unlink() if link.is_symlink() else shutil.rmtree(link)
        link.symlink_to(src.resolve(), target_is_directory=True)
        print(name, "->", src)
    print("train:", (images / "train.txt").read_text().strip())
    print("test:", (images / "test.txt").read_text().strip())
    city = (images / "train.txt").read_text().replace("\n", ",").split(",")[0].strip()
    print("sample files:", sorted(x.name for x in (images / city / "imgs_1_rect").iterdir())[:14])
    print("sample label files:", sorted(x.name for x in (train_l / city / "cm").iterdir()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/oscd")
