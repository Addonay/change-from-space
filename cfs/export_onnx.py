"""Export the trained model to ONNX for the in-browser analysis.

    python -m cfs.export_onnx --model models/siamdiff.pt --out web/public/model.onnx

Also copies the scores the page shows into ``web/public/model.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .infer import load_model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/siamdiff.pt")
    ap.add_argument("--out", default="web/public/model.onnx")
    args = ap.parse_args(argv)
    model, meta = load_model(args.model)
    a = torch.randn(1, meta.get("in_ch", 10), 128, 128)
    b = torch.randn_like(a)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (a, b), str(out), input_names=["before", "after"], output_names=["logits"],
                      dynamic_axes={"before": {2: "h", 3: "w"}, "after": {2: "h", 3: "w"}, "logits": {1: "h", 2: "w"}},
                      opset_version=17, dynamo=False)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out))
    x = np.random.default_rng(0).standard_normal((2, 1, meta.get("in_ch", 10), 100, 100)).astype(np.float32)
    ref = model(torch.from_numpy(x[0]), torch.from_numpy(x[1])).detach().numpy()
    got = sess.run(None, {"before": x[0], "after": x[1]})[0]
    err = float(np.abs(ref - got).max())
    assert err < 1e-3, err
    ev_path = Path(args.model).with_suffix(".eval.json")
    ev = json.loads(ev_path.read_text()) if ev_path.exists() else {}
    page = {k: meta.get(k) for k in ("arch", "params", "bands", "temperature", "threshold", "train_minutes", "iters")}
    page.update({k: ev.get(k) for k in ("test_at_0.5", "test_at_threshold", "ece_raw", "ece_calibrated")})
    out.with_name("model.json").write_text(json.dumps(page, indent=2))
    print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB), max abs diff vs torch {err:.2e}")


if __name__ == "__main__":
    main()
