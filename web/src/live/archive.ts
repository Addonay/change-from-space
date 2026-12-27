// Read Sentinel-2 L2A straight from the public AWS bucket in the browser.
// The bucket sends CORS headers, so listing folders, reading each scene's STAC JSON
// and range-reading COG windows all work without any server of ours.
import { fromUrl, type GeoTIFFImage } from "geotiff";

export const BUCKET = "https://sentinel-cogs.s3.us-west-2.amazonaws.com";
const PREFIX = "sentinel-s2-l2a-cogs";
export const BANDS = ["B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12"] as const;
export const SCL_CLEAR = new Set([4, 5, 6, 7, 11]);

export interface Scene { tile: string; name: string; path: string; date: string; cloud?: number; offset: number }

export async function listPrefixes(prefix: string): Promise<string[]> {
  const out: string[] = [];
  let token: string | null = null;
  do {
    const q = new URLSearchParams({ "list-type": "2", prefix, delimiter: "/", "max-keys": "1000" });
    if (token) q.set("continuation-token", token);
    const xml = new DOMParser().parseFromString(await (await fetch(`${BUCKET}/?${q}`)).text(), "application/xml");
    xml.querySelectorAll("CommonPrefixes > Prefix").forEach((p) => p.textContent && out.push(p.textContent));
    token = xml.querySelector("IsTruncated")?.textContent === "true" ? xml.querySelector("NextContinuationToken")?.textContent ?? null : null;
  } while (token);
  return out;
}

export function tilePath(tile: string): string {
  const m = /^(\d{1,2})([C-X])([A-Z]{2})$/.exec(tile);
  if (!m) throw new Error(`not a tile id: ${tile}`);
  return `${PREFIX}/${Number(m[1])}/${m[2]}/${m[3]}`;
}

const SCENE_RE = /^S2[ABC]_(\w{5})_(\d{8})_(\d+)_L2A$/;

export async function listScenes(tile: string, start: Date, end: Date): Promise<Scene[]> {
  const months: [number, number][] = [];
  for (let d = new Date(Date.UTC(start.getUTCFullYear(), start.getUTCMonth(), 1)); d <= end; d.setUTCMonth(d.getUTCMonth() + 1)) {
    months.push([d.getUTCFullYear(), d.getUTCMonth() + 1]);
  }
  const lists = await Promise.all(months.map(([y, m]) => listPrefixes(`${tilePath(tile)}/${y}/${m}/`)));
  const latest = new Map<string, Scene & { seq: number }>();
  for (const p of lists.flat()) {
    const name = p.replace(/\/$/, "").split("/").pop()!;
    const m = SCENE_RE.exec(name);
    if (!m) continue;
    const date = `${m[2].slice(0, 4)}-${m[2].slice(4, 6)}-${m[2].slice(6)}`;
    const t = new Date(`${date}T00:00:00Z`);
    if (t < start || t > end) continue;
    const key = name.split("_").slice(0, 3).join("_");
    const seq = Number(m[3]);
    if (!latest.has(key) || latest.get(key)!.seq < seq) latest.set(key, { tile, name, path: p, date, offset: 0, seq });
  }
  return [...latest.values()].sort((a, b) => a.date.localeCompare(b.date));
}

export async function withMetadata(s: Scene): Promise<Scene | null> {
  try {
    const r = await fetch(`${BUCKET}/${s.path}${s.name}.json`);
    if (!r.ok) return null;
    const p = (await r.json()).properties ?? {};
    const baseline = Number(p["s2:processing_baseline"]);
    // Baseline 04.00+ adds 1000 to every value unless Earth Search already removed it.
    const offset = baseline >= 4 && !p["earthsearch:boa_offset_applied"] ? -1000 : 0;
    return { ...s, cloud: p["eo:cloud_cover"], offset };
  } catch {
    return null;
  }
}

const imageCache = new Map<string, Promise<GeoTIFFImage>>();
function image(url: string) {
  if (!imageCache.has(url)) imageCache.set(url, fromUrl(url, { allowFullFile: false }).then((t) => t.getImage()));
  return imageCache.get(url)!;
}

export interface Grid { left: number; top: number; width: number; height: number } // 10 m grid in tile CRS

export async function tileBounds(scene: Scene): Promise<[number, number, number, number]> {
  const img = await image(`${BUCKET}/${scene.path}SCL.tif`);
  const [x0, y0] = img.getOrigin();
  const [rx, ry] = img.getResolution();
  return [x0, y0 + ry * img.getHeight(), x0 + rx * img.getWidth(), y0];
}

// Read one band onto our 10 m grid: bilinear for reflectance, nearest for SCL.
export async function readBand(scene: Scene, band: string, g: Grid, nearest = false): Promise<Float32Array> {
  const img = await image(`${BUCKET}/${scene.path}${band}.tif`);
  const [ox, oy] = img.getOrigin();
  const [res] = img.getResolution();
  const px = (x: number) => (x - ox) / res;
  const py = (y: number) => (oy - y) / res;
  const x0 = Math.max(0, Math.floor(px(g.left)) - 1);
  const y0 = Math.max(0, Math.floor(py(g.top)) - 1);
  const x1 = Math.min(img.getWidth(), Math.ceil(px(g.left + g.width * 10)) + 1);
  const y1 = Math.min(img.getHeight(), Math.ceil(py(g.top - g.height * 10)) + 1);
  const raster = (await img.readRasters({ window: [x0, y0, x1, y1], samples: [0], interleave: true })) as unknown as ArrayLike<number>;
  const w = x1 - x0, h = y1 - y0;
  const out = new Float32Array(g.width * g.height);
  for (let r = 0; r < g.height; r++) {
    const sy = py(g.top - (r + 0.5) * 10) - 0.5 - y0;
    for (let c = 0; c < g.width; c++) {
      const sx = px(g.left + (c + 0.5) * 10) - 0.5 - x0;
      if (nearest) {
        const ix = Math.min(w - 1, Math.max(0, Math.round(sx)));
        const iy = Math.min(h - 1, Math.max(0, Math.round(sy)));
        out[r * g.width + c] = raster[iy * w + ix];
        continue;
      }
      const ix = Math.min(w - 2, Math.max(0, Math.floor(sx)));
      const iy = Math.min(h - 2, Math.max(0, Math.floor(sy)));
      const fx = Math.min(1, Math.max(0, sx - ix)), fy = Math.min(1, Math.max(0, sy - iy));
      const v00 = raster[iy * w + ix], v01 = raster[iy * w + ix + 1], v10 = raster[(iy + 1) * w + ix], v11 = raster[(iy + 1) * w + ix + 1];
      // A zero neighbour is no-data: don't blend it in.
      out[r * g.width + c] = v00 && v01 && v10 && v11 ? (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy : 0;
    }
  }
  return out;
}
