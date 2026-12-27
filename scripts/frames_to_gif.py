"""frames/*.png -> docs/demo.gif (shared palette, 12 fps)."""

import sys
from pathlib import Path

from PIL import Image

src = Path(sys.argv[1] if len(sys.argv) > 1 else "frames")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/demo.gif")
scale = float(sys.argv[3]) if len(sys.argv) > 3 else 0.75
frames = [Image.open(p).convert("RGB") for p in sorted(src.glob("*.png"))]
frames = [f.resize((int(f.width * scale), int(f.height * scale)), Image.LANCZOS) for f in frames]
pal = frames[len(frames) // 2].quantize(colors=255, method=Image.MEDIANCUT)
q = [f.quantize(palette=pal, dither=Image.FLOYDSTEINBERG) for f in frames]
out.parent.mkdir(parents=True, exist_ok=True)
q[0].save(out, save_all=True, append_images=q[1:], duration=83, loop=0, optimize=True)
print(out, f"{out.stat().st_size / 1e6:.1f} MB, {len(q)} frames")
