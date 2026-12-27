"""Scores for a binary change map, and calibration."""

from __future__ import annotations

import numpy as np


def confusion(pred: np.ndarray, truth: np.ndarray) -> dict[str, int]:
    pred = pred.astype(bool)
    truth = truth.astype(bool)
    return {"tp": int((pred & truth).sum()), "fp": int((pred & ~truth).sum()),
            "fn": int((~pred & truth).sum()), "tn": int((~pred & ~truth).sum())}


def scores(c: dict[str, int]) -> dict[str, float]:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    acc = (tp + tn) / max(1, tp + fp + fn + tn)
    return {"precision": p, "recall": r, "f1": f1, "iou": iou, "accuracy": acc}


def add(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {k: a.get(k, 0) + b[k] for k in b}


def reliability(prob: np.ndarray, truth: np.ndarray, bins: int = 10) -> dict:
    """Expected calibration error and the per-bin table behind a reliability diagram."""
    prob = prob.ravel()
    truth = truth.ravel().astype(float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, bins - 1)
    rows = []
    ece = 0.0
    for k in range(bins):
        m = idx == k
        n = int(m.sum())
        if n == 0:
            rows.append({"lo": edges[k], "hi": edges[k + 1], "n": 0, "conf": None, "freq": None})
            continue
        conf = float(prob[m].mean())
        freq = float(truth[m].mean())
        ece += n / prob.size * abs(conf - freq)
        rows.append({"lo": float(edges[k]), "hi": float(edges[k + 1]), "n": n, "conf": conf, "freq": freq})
    return {"ece": ece, "bins": rows}
