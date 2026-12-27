"""Calibrate the trained model and score it on the official OSCD test split.

    python -m cfs.calibrate --data data/oscd --model models/siamdiff.pt

1. Temperature scaling (Guo et al., 2017) on the held-out validation cities: one
   number T that makes "70% sure" mean right about 70% of the time.
2. A decision threshold chosen on the same validation cities (best F1).
3. Scores on the 10 test cities at 0.5 and at that threshold, with calibration error
   before and after, and a reliability diagram.

Results go next to the model as ``<model>.eval.json`` and ``docs/reliability.png``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import metrics, oscd
from .infer import load_model, logits as predict_logits
from .normalize import normalise_pair


def _collect(model, pairs, tta):
    zs, ys, per_city = [], [], []
    for p in pairs:
        za, zb = normalise_pair(p.a, p.b)
        z = predict_logits(model, za, zb, tta=tta).mean(0)
        zs.append(z.ravel())
        ys.append(p.label.ravel())
        per_city.append((p.city, z, p.label))
    return np.concatenate(zs), np.concatenate(ys), per_city


def fit_temperature(z: np.ndarray, y: np.ndarray, max_pixels: int = 2_000_000) -> float:
    rng = np.random.default_rng(0)
    if z.size > max_pixels:
        idx = rng.choice(z.size, max_pixels, replace=False)
        z, y = z[idx], y[idx]
    Z = torch.from_numpy(z.astype(np.float32))
    Y = torch.from_numpy(y.astype(np.float32))
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z / log_t.exp(), Y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def best_threshold(p: np.ndarray, y: np.ndarray) -> float:
    best, best_t = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 37):
        f1 = metrics.scores(metrics.confusion(p >= t, y))["f1"]
        if f1 > best:
            best, best_t = f1, float(t)
    return best_t


def plot_reliability(before: dict, after: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=150)
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--", label="perfect")
    for rel, name, colour in ((before, "raw", "#d95f02"), (after, "calibrated", "#1b9e77")):
        xs = [b["conf"] for b in rel["bins"] if b["n"]]
        ys = [b["freq"] for b in rel["bins"] if b["n"]]
        ax.plot(xs, ys, marker="o", color=colour, lw=1.5, label=f"{name} (ECE {rel['ece']:.3f})")
    ax.set_xlabel("predicted chance of change")
    ax.set_ylabel("share that really changed")
    ax.set_title("OSCD test cities, per pixel", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/oscd")
    ap.add_argument("--model", default="models/siamdiff.pt")
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--plot", default="docs/reliability.png")
    args = ap.parse_args(argv)

    model, meta = load_model(args.model)
    train_cities, test_cities = oscd.cities(args.data)
    val = [oscd.load(args.data, c, "train") for c in meta["val_cities"]]
    test = [oscd.load(args.data, c, "test") for c in test_cities]

    zv, yv, _ = _collect(model, val, args.tta)
    T = fit_temperature(zv, yv)
    pv = 1 / (1 + np.exp(-zv / T))
    thr = best_threshold(pv, yv)

    zt, yt, per_city = _collect(model, test, args.tta)
    raw = 1 / (1 + np.exp(-zt))
    cal = 1 / (1 + np.exp(-zt / T))
    rel_raw, rel_cal = metrics.reliability(raw, yt), metrics.reliability(cal, yt)
    res = {
        "temperature": T,
        "threshold": thr,
        "tta": args.tta,
        "test_cities": test_cities,
        "test_at_0.5": metrics.scores(metrics.confusion(cal >= 0.5, yt)),
        "test_at_threshold": metrics.scores(metrics.confusion(cal >= thr, yt)),
        "ece_raw": rel_raw["ece"],
        "ece_calibrated": rel_cal["ece"],
        "reliability_calibrated": rel_cal["bins"],
        "change_share_test": float(yt.mean()),
        "per_city_f1": {c: metrics.scores(metrics.confusion(1 / (1 + np.exp(-z / T)) >= thr, y))["f1"] for c, z, y in per_city},
    }
    Path(args.model).with_suffix(".eval.json").write_text(json.dumps(res, indent=2))
    meta.update({"temperature": T, "threshold": thr})
    Path(args.model).with_suffix(".json").write_text(json.dumps(meta, indent=2))
    plot_reliability(rel_raw, rel_cal, Path(args.plot))
    print(json.dumps({k: v for k, v in res.items() if k != "reliability_calibrated"}, indent=2))


if __name__ == "__main__":
    main()
