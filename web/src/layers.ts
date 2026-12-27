// Paint the change layers from the packed layers.png the Python side writes.
// R = calibrated chance of new building x 255, G = spread across 8 views x 1020,
// B = flags (1 cleared, 2 flooded, 4 no clear look before, 8 after, 16 thin).

export const FLAG = { cleared: 1, flooded: 2, unknownBefore: 4, unknownAfter: 8, thin: 16 } as const;

export interface LayerOptions {
  threshold: number; // 0..1
  built: boolean;
  cleared: boolean;
  flooded: boolean;
  unsure: boolean;
  unknown: boolean;
  spreadLimit: number; // views disagree by more than this -> striped
}

const BUILT = [255, 46, 136];
const CLEARED = [255, 174, 0];
const FLOODED = [30, 136, 255];
const UNKNOWN = [120, 120, 120];

export async function loadPixels(url: string): Promise<ImageData> {
  const img = new Image();
  img.crossOrigin = "anonymous";
  img.src = url;
  await img.decode();
  const c = document.createElement("canvas");
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(img, 0, 0);
  return ctx.getImageData(0, 0, c.width, c.height);
}

export function paint(src: ImageData, o: LayerOptions): HTMLCanvasElement {
  const { width: w, height: h, data } = src;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  const out = ctx.createImageData(w, h);
  const d = out.data;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const p = data[i] / 255;
      const spread = data[i + 1] / 1020;
      const f = data[i + 2];
      const stripe = (x + y) % 4 < 2;
      let rgb: number[] | null = null;
      let a = 0;
      if (f & (FLAG.unknownBefore | FLAG.unknownAfter)) {
        if (o.unknown && stripe) { rgb = UNKNOWN; a = 170; }
      } else if (o.built && p >= o.threshold) {
        const shaky = spread > o.spreadLimit || (f & FLAG.thin) !== 0;
        if (!shaky || !o.unsure || stripe) { rgb = BUILT; a = Math.round(120 + 135 * Math.min(1, (p - o.threshold) / Math.max(0.05, 1 - o.threshold))); }
      } else if (o.flooded && f & FLAG.flooded) {
        rgb = FLOODED; a = 190;
      } else if (o.cleared && f & FLAG.cleared) {
        rgb = CLEARED; a = 170;
      }
      if (rgb) { d[i] = rgb[0]; d[i + 1] = rgb[1]; d[i + 2] = rgb[2]; d[i + 3] = a; }
    }
  }
  ctx.putImageData(out, 0, 0);
  return c;
}

export interface Areas { built: number; cleared: number; flooded: number; unknown: number }

// Hectares inside the reported square (10 m pixels: 100 per hectare).
export function areas(src: ImageData, threshold: number, inner: [number, number]): Areas {
  const { width: w, data } = src;
  const [s, e] = inner;
  let built = 0, cleared = 0, flooded = 0, unknown = 0, n = 0;
  for (let y = s; y < e; y++) for (let x = s; x < e; x++) {
    const i = (y * w + x) * 4;
    const f = data[i + 2];
    n++;
    if (f & (FLAG.unknownBefore | FLAG.unknownAfter)) { unknown++; continue; }
    if (data[i] / 255 >= threshold) built++;
    else if (f & FLAG.flooded) flooded++;
    else if (f & FLAG.cleared) cleared++;
  }
  return { built: built / 100, cleared: cleared / 100, flooded: flooded / 100, unknown: n ? unknown / n : 0 };
}
