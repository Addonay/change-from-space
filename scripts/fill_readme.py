"""Fill README.md from README.tmpl.md and the training/evaluation JSON next to the model."""

import json
import sys
from pathlib import Path

model = Path(sys.argv[1] if len(sys.argv) > 1 else "models/siamdiff.pt")
meta = json.loads(model.with_suffix(".json").read_text())
ev = json.loads(model.with_suffix(".eval.json").read_text())
machine = sys.argv[2] if len(sys.argv) > 2 else "4 vCPUs, 16 GB RAM"
reading = sys.argv[3] if len(sys.argv) > 3 else ""
f = lambda x: f"{x:.2f}"  # noqa: E731
t, h = ev["test_at_threshold"], ev["test_at_0.5"]
NAMES = {"lasvegas": "Las Vegas", "brasilia": "Brasília", "rio": "Rio de Janeiro", "saclay_w": "Saclay West"}
cities = ", ".join(f"{NAMES.get(c, c.replace('_', ' ').title())} {v:.2f}" for c, v in sorted(ev["per_city_f1"].items(), key=lambda kv: -kv[1]))
vals = {
    "thr": f(ev["threshold"]), "p_t": f(t["precision"]), "r_t": f(t["recall"]), "f1_t": f(t["f1"]), "iou_t": f(t["iou"]),
    "p_5": f(h["precision"]), "r_5": f(h["recall"]), "f1_5": f(h["f1"]), "iou_5": f(h["iou"]),
    "ece_raw": f"{ev['ece_raw']:.3f}", "ece_cal": f"{ev['ece_calibrated']:.3f}", "temp": f(ev["temperature"]),
    "per_city": cities, "machine": machine, "train_minutes": f"{meta['train_minutes']:.0f}",
    "iters": f"{meta['iters']:,}", "params": f"{meta['params']:,}", "reading": reading,
}
text = Path("README.tmpl.md").read_text()
for k, v in vals.items():
    text = text.replace("{" + k + "}", v)
Path("README.md").write_text(text)
print("README.md written")
