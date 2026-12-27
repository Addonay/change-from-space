"""Train FC-Siam-diff on OSCD.

    python -m cfs.train --data data/oscd --out models/siamdiff.pt --iters 6000

Holds out two training cities to pick the best checkpoint and, later, to calibrate.
The official test cities are never looked at here.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import metrics, oscd
from .bands import BANDS
from .infer import logits as predict_logits
from .model import SiamDiff, n_params
from .normalize import normalise_pair

DEFAULT_VAL = ("abudhabi", "aguasclaras")


def _context_crop(rng, pair: oscd.Pair, ctx: int):
    _, H, W = pair.a.shape
    ch, cw = min(ctx, H), min(ctx, W)
    y = rng.integers(0, H - ch + 1)
    x = rng.integers(0, W - cw + 1)
    return pair.a[:, y:y + ch, x:x + cw], pair.b[:, y:y + ch, x:x + cw], pair.label[y:y + ch, x:x + cw]


def sample(rng, pairs: list[oscd.Pair], weights: np.ndarray, *, crop: int, ctx: int, jitter: float):
    pair = pairs[rng.choice(len(pairs), p=weights)]
    a, b, lab = _context_crop(rng, pair, ctx)
    if jitter:  # per-band, per-date gain and offset: haze, sensor and processing differences
        a = a * rng.uniform(1 - jitter, 1 + jitter, (a.shape[0], 1, 1)) + rng.normal(0, 30, (a.shape[0], 1, 1))
        b = b * rng.uniform(1 - jitter, 1 + jitter, (b.shape[0], 1, 1)) + rng.normal(0, 30, (b.shape[0], 1, 1))
    za, zb = normalise_pair(a, b)
    _, H, W = za.shape
    y = rng.integers(0, max(1, H - crop + 1))
    x = rng.integers(0, max(1, W - crop + 1))
    za, zb, lab = za[:, y:y + crop, x:x + crop], zb[:, y:y + crop, x:x + crop], lab[y:y + crop, x:x + crop]
    k = rng.integers(0, 8)
    if k >= 4:
        za, zb, lab = za[..., ::-1], zb[..., ::-1], lab[..., ::-1]
    za, zb, lab = (np.rot90(v, k % 4, axes=(-2, -1)) for v in (za, zb, lab))
    if rng.random() < 0.5:  # change is change in either direction of time
        za, zb = zb, za
    return np.ascontiguousarray(za), np.ascontiguousarray(zb), np.ascontiguousarray(lab)


def batch(rng, pairs, weights, n, **kw):
    items = [sample(rng, pairs, weights, **kw) for _ in range(n)]
    shape = min(i[2].shape for i in items)
    a = np.stack([i[0][:, :shape[0], :shape[1]] for i in items])
    b = np.stack([i[1][:, :shape[0], :shape[1]] for i in items])
    y = np.stack([i[2][:shape[0], :shape[1]] for i in items]).astype(np.float32)
    return torch.from_numpy(a), torch.from_numpy(b), torch.from_numpy(y)


def loss_fn(z, y, pos_weight):
    bce = F.binary_cross_entropy_with_logits(z, y, pos_weight=torch.tensor(pos_weight))
    p = torch.sigmoid(z)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce + dice


def evaluate(model, pairs, tta=1, threshold=0.5):
    conf = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for p in pairs:
        za, zb = normalise_pair(p.a, p.b)
        z = predict_logits(model, za, zb, tta=tta).mean(0)
        conf = metrics.add(conf, metrics.confusion(1 / (1 + np.exp(-z)) >= threshold, p.label))
    return metrics.scores(conf), conf


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/oscd")
    ap.add_argument("--out", default="models/siamdiff.pt")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=96)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--jitter", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--val", default=",".join(DEFAULT_VAL))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--pos-cap", type=float, default=20.0, help="cap on the change/no-change ratio before the square root")
    args = ap.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train_cities, _ = oscd.cities(args.data)
    val_cities = [c for c in args.val.split(",") if c]
    pairs = [oscd.load(args.data, c, "train") for c in train_cities if c not in val_cities]
    val = [oscd.load(args.data, c, "train") for c in val_cities]
    sizes = np.array([p.label.size for p in pairs], float)
    weights = sizes / sizes.sum()
    pos = sum(int(p.label.sum()) for p in pairs) / sizes.sum()
    pos_weight = float(min(args.pos_cap, (1 - pos) / max(pos, 1e-6)) ** 0.5)
    print(f"train {len(pairs)} cities, val {len(val)}; change pixels {pos:.3%}; pos_weight {pos_weight:.2f}", flush=True)

    model = SiamDiff(in_ch=len(BANDS))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iters, pct_start=0.1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    best, history, t0 = -1.0, [], time.time()
    for it in range(1, args.iters + 1):
        model.train()
        a, b, y = batch(rng, pairs, weights, args.batch, crop=args.crop, ctx=args.ctx, jitter=args.jitter)
        loss = loss_fn(model(a, b), y, pos_weight)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % args.eval_every == 0 or it == args.iters:
            s, _ = evaluate(model, val)
            history.append({"iter": it, "loss": float(loss.detach()), "val": s, "minutes": (time.time() - t0) / 60})
            print(f"it {it} loss {float(loss.detach()):.3f} val f1 {s['f1']:.3f} p {s['precision']:.3f} r {s['recall']:.3f} ({(time.time()-t0)/60:.1f} min)", flush=True)
            if s["f1"] > best:
                best = s["f1"]
                torch.save(model.state_dict(), out)
    meta = {"arch": "FC-Siam-diff", "bands": list(BANDS), "in_ch": len(BANDS), "widths": [16, 32, 64, 128],
            "params": n_params(model), "train_cities": [p.city for p in pairs], "val_cities": val_cities,
            "iters": args.iters, "batch": args.batch, "crop": args.crop, "ctx": args.ctx, "lr": args.lr,
            "jitter": args.jitter, "seed": args.seed, "pos_weight": pos_weight, "best_val_f1": best, "history": history,
            "train_minutes": (time.time() - t0) / 60, "threads": torch.get_num_threads(), "device": "cpu"}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
