// Analyse any square kilometre in the browser: the same steps as cfs/predict.py.
import * as ort from "onnxruntime-web/wasm";
import { BANDS, SCL_CLEAR, listScenes, readBand, tileBounds, withMetadata, type Grid, type Scene } from "./archive";
import { candidateTiles, fromUtm, toUtm } from "./utm";

export type Corners = [[number, number], [number, number], [number, number], [number, number]];
export interface Period { label: string; start: Date; end: Date }
export interface LiveResult {
  name: string; lat: number; lon: number; tile: string;
  corners: Corners; inner_corners: Corners; inner_slice: [number, number];
  before: { period: string; dates: string[] }; after: { period: string; dates: string[] };
  threshold: number; layers: ImageData; beforeUrl: string; afterUrl: string; seconds: number;
}
type Progress = (msg: string) => void;

const SIZE = 100, CTX = 100, N = SIZE + 2 * CTX; // pixels: 1 km square inside 3 km of context
const IDX = Object.fromEntries(BANDS.map((b, i) => [b, i])) as Record<string, number>;

async function pool<T, R>(items: T[], limit: number, fn: (t: T) => Promise<R>): Promise<R[]> {
  const out: R[] = new Array(items.length);
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (next < items.length) { const i = next++; out[i] = await fn(items[i]); }
  }));
  return out;
}

function gridFor(lat: number, lon: number, zone: number): Grid {
  const [x, y] = toUtm(lat, lon, zone);
  const half = (N * 10) / 2;
  return { left: Math.round((x - half) / 10) * 10, top: Math.round((y + half) / 10) * 10, width: N, height: N };
}

async function pickTile(lat: number, lon: number, probe: Period): Promise<string> {
  for (const tile of candidateTiles(lat, lon)) {
    const scenes = await listScenes(tile, probe.start, probe.end).catch(() => []);
    if (!scenes.length) continue;
    const g = gridFor(lat, lon, Number(tile.slice(0, 2)));
    try {
      const [L, B, R, T] = await tileBounds(scenes[scenes.length - 1]);
      if (L <= g.left && g.left + N * 10 <= R && B <= g.top - N * 10 && g.top <= T) return tile;
    } catch { /* missing files at the edges of the archive */ }
  }
  throw new Error("No Sentinel-2 tile covers this spot (it may be at sea or near a pole).");
}

interface Composite { image: Float32Array; count: Uint8Array; dates: string[] }

async function composite(tile: string, g: Grid, p: Period, say: Progress, maxScenes = 3): Promise<Composite> {
  let scenes = (await pool(await listScenes(tile, p.start, p.end), 8, withMetadata)).filter((s): s is Scene => !!s);
  scenes = scenes.filter((s) => s.cloud == null || s.cloud <= 70).sort((a, b) => (a.cloud ?? 100) - (b.cloud ?? 100)).slice(0, 12);
  if (!scenes.length) throw new Error(`No usable scenes in ${p.label}.`);
  say(`${p.label}: checking clouds over your square in ${scenes.length} scenes`);
  const scls = await pool(scenes, 4, (s) => readBand(s, "SCL", g, true).catch(() => null));
  const ranked: { s: Scene; clear: Uint8Array; frac: number }[] = [];
  scenes.forEach((s, i) => {
    const scl = scls[i];
    if (!scl) return;
    const clear = Uint8Array.from(scl, (v) => (SCL_CLEAR.has(v) ? 1 : 0));
    ranked.push({ s, clear, frac: clear.reduce((a, b) => a + b, 0) / clear.length });
  });
  ranked.sort((a, b) => b.frac - a.frac);
  if (!ranked.length) throw new Error(`Could not read any scene in ${p.label}.`);
  // Take the two clearest scenes (one look can be a bad day), then a third only while
  // some pixels still have fewer than two clear looks.
  const chosen = [ranked[0]];
  const covered = Uint8Array.from(ranked[0].clear);
  for (const r of ranked.slice(1)) {
    if (chosen.length >= maxScenes || (chosen.length >= 2 && covered.every((v) => v > 1))) break;
    if (r.frac < 0.25) continue;
    chosen.push(r);
    r.clear.forEach((v, i) => (covered[i] += v));
  }
  say(`${p.label}: reading ${chosen.length * BANDS.length} image bands`);
  const bands = await pool(chosen.flatMap((c) => BANDS.map((b) => ({ c, b }))), 6, ({ c, b }) => readBand(c.s, b, g));
  const P = N * N, B = BANDS.length;
  const image = new Float32Array(B * P).fill(NaN);
  const count = new Uint8Array(P);
  const vals: number[] = [];
  for (let i = 0; i < P; i++) {
    const ok = chosen.map((c, k) => c.clear[i] > 0 && BANDS.every((_, b) => bands[k * B + b][i] > 0));
    count[i] = ok.filter(Boolean).length;
    for (let b = 0; b < B; b++) {
      vals.length = 0;
      chosen.forEach((c, k) => ok[k] && vals.push(bands[k * B + b][i] + c.s.offset));
      if (!vals.length) continue;
      vals.sort((x, y) => x - y);
      const m = vals.length >> 1;
      image[b * P + i] = vals.length % 2 ? vals[m] : (vals[m - 1] + vals[m]) / 2;
    }
  }
  return { image, count, dates: chosen.map((c) => c.s.date) };
}

function normalisePair(a: Float32Array, b: Float32Array): [Float32Array, Float32Array] {
  const P = N * N;
  const za = new Float32Array(a.length), zb = new Float32Array(b.length);
  for (let c = 0; c < BANDS.length; c++) {
    let s = 0, s2 = 0, n = 0;
    const la = new Float32Array(P), lb = new Float32Array(P);
    for (let i = 0; i < P; i++) {
      la[i] = Math.log1p(Math.max(0, a[c * P + i]) / 1000);
      lb[i] = Math.log1p(Math.max(0, b[c * P + i]) / 1000);
      for (const v of [la[i], lb[i]]) if (Number.isFinite(v)) { s += v; s2 += v * v; n++; }
    }
    const mean = n ? s / n : 0;
    const std = (n ? Math.sqrt(Math.max(0, s2 / n - mean * mean)) : 1) + 1e-3;
    for (let i = 0; i < P; i++) {
      za[c * P + i] = Number.isFinite(la[i]) ? (la[i] - mean) / std : 0;
      zb[c * P + i] = Number.isFinite(lb[i]) ? (lb[i] - mean) / std : 0;
    }
  }
  return [za, zb];
}

// Dihedral views of a square image: index map from view pixel to source pixel.
function viewMap(k: number): Int32Array {
  const m = new Int32Array(N * N);
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    // torch: flip(-1) first if k >= 4, then rot90 k % 4 times (out[i][j] = in[j][N-1-i])
    let si = i, sj = j;
    for (let r = 0; r < k % 4; r++) [si, sj] = [sj, N - 1 - si];
    if (k >= 4) sj = N - 1 - sj;
    m[i * N + j] = si * N + sj;
  }
  return m;
}

let session: Promise<ort.InferenceSession> | null = null;
function model(base: string) {
  ort.env.wasm.wasmPaths = new URL(`${base}ort/`, location.href).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  session ??= ort.InferenceSession.create(`${base}model.onnx`, { executionProviders: ["wasm"] });
  return session;
}

async function runModel(base: string, za: Float32Array, zb: Float32Array, T: number, say: Progress) {
  const s = await model(base);
  const P = N * N, C = BANDS.length;
  const logits: Float32Array[] = [];
  for (let k = 0; k < 8; k++) {
    say(`Running the model, view ${k + 1} of 8`);
    const m = viewMap(k);
    const va = new Float32Array(C * P), vb = new Float32Array(C * P);
    for (let c = 0; c < C; c++) for (let i = 0; i < P; i++) { va[c * P + i] = za[c * P + m[i]]; vb[c * P + i] = zb[c * P + m[i]]; }
    const out = await s.run({ before: new ort.Tensor("float32", va, [1, C, N, N]), after: new ort.Tensor("float32", vb, [1, C, N, N]) });
    const z = out.logits.data as Float32Array;
    const back = new Float32Array(P);
    for (let i = 0; i < P; i++) back[m[i]] = z[i];
    logits.push(back);
  }
  const prob = new Float32Array(P), spread = new Float32Array(P);
  const sig = (x: number) => 1 / (1 + Math.exp(-x));
  for (let i = 0; i < P; i++) {
    let mean = 0, ps = 0, ps2 = 0;
    for (const z of logits) { mean += z[i] / 8; const p = sig(z[i] / T); ps += p / 8; ps2 += (p * p) / 8; }
    prob[i] = sig(mean / T);
    spread[i] = Math.sqrt(Math.max(0, ps2 - ps * ps));
  }
  return { prob, spread };
}

function rgbUrl(img: Float32Array, lo: number, hi: number): string {
  const P = N * N, c = document.createElement("canvas");
  c.width = c.height = N;
  const ctx = c.getContext("2d")!, out = ctx.createImageData(N, N);
  const ch = [IDX.B04, IDX.B03, IDX.B02];
  for (let i = 0; i < P; i++) {
    for (let k = 0; k < 3; k++) {
      const v = img[ch[k] * P + i];
      out.data[i * 4 + k] = Number.isFinite(v) ? 255 * Math.min(1, Math.max(0, (v - lo) / (hi - lo))) ** 0.85 : 0;
    }
    out.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(out, 0, 0);
  return c.toDataURL("image/jpeg", 0.9);
}

function stretch(a: Float32Array, b: Float32Array): [number, number] {
  const P = N * N, v: number[] = [];
  for (const img of [a, b]) for (const c of [IDX.B04, IDX.B03, IDX.B02]) for (let i = 0; i < P; i += 3) { const x = img[c * P + i]; if (Number.isFinite(x)) v.push(x); }
  if (!v.length) return [0, 2500];
  v.sort((x, y) => x - y);
  const lo = v[Math.floor(v.length * 0.02)], hi = v[Math.floor(v.length * 0.99)];
  return [Math.max(0, lo * 0.8), Math.max(hi, lo + 500)];
}

const ratio = (x: number, y: number) => (x - y) / (x + y);

export async function analyse(lat: number, lon: number, before: Period, after: Period, base: string, meta: { temperature: number; threshold: number }, say: Progress): Promise<LiveResult> {
  const t0 = performance.now();
  {
    say("Finding the Sentinel-2 tile");
    const tile = await pickTile(lat, lon, after);
    const zone = Number(tile.slice(0, 2));
    const south = lat < 0;
    const g = gridFor(lat, lon, zone);
    const b = await composite(tile, g, before, say);
    const a = await composite(tile, g, after, say);
    const [za, zb] = normalisePair(b.image, a.image);
    const { prob, spread } = await runModel(base, za, zb, meta.temperature, say);
    const P = N * N;
    const layers = new ImageData(N, N);
    for (let i = 0; i < P; i++) {
      const ub = b.count[i] === 0, ua = a.count[i] === 0;
      const v = (img: Float32Array, band: string) => img[IDX[band] * P + i];
      const n0 = ratio(v(b.image, "B08"), v(b.image, "B04")), n1 = ratio(v(a.image, "B08"), v(a.image, "B04"));
      const w0 = ratio(v(b.image, "B03"), v(b.image, "B11")), w1 = ratio(v(a.image, "B03"), v(a.image, "B11"));
      const known = !ub && !ua;
      const cleared = known && n0 >= 0.45 && n1 <= 0.25 && n0 - n1 >= 0.25;
      const flooded = known && w0 < 0 && w1 >= 0.15;
      const thin = b.count[i] < 2 || a.count[i] < 2;
      layers.data[i * 4] = known && !flooded ? Math.round(prob[i] * 255) : 0; // open water now can't be a new building
      layers.data[i * 4 + 1] = Math.min(255, Math.round(spread[i] * 1020));
      layers.data[i * 4 + 2] = (cleared ? 1 : 0) | (flooded ? 2 : 0) | (ub ? 4 : 0) | (ua ? 8 : 0) | (thin ? 16 : 0);
      layers.data[i * 4 + 3] = 255;
    }
    const [lo, hi] = stretch(b.image, a.image);
    const corner = (x: number, y: number) => fromUtm(x, y, zone, south) as [number, number];
    const L = g.left, T = g.top, R = L + N * 10, Bm = T - N * 10;
    const il = L + CTX * 10, it = T - CTX * 10, ir = il + SIZE * 10, ib = it - SIZE * 10;
    say(`Done in ${((performance.now() - t0) / 1000).toFixed(0)} s`);
    return {
      name: `${lat.toFixed(4)}, ${lon.toFixed(4)}`, lat, lon, tile,
      corners: [corner(L, T), corner(R, T), corner(R, Bm), corner(L, Bm)],
      inner_corners: [corner(il, it), corner(ir, it), corner(ir, ib), corner(il, ib)],
      inner_slice: [CTX, CTX + SIZE],
      before: { period: before.label, dates: b.dates }, after: { period: after.label, dates: a.dates },
      threshold: meta.threshold, layers, beforeUrl: rgbUrl(b.image, lo, hi), afterUrl: rgbUrl(a.image, lo, hi),
      seconds: (performance.now() - t0) / 1000,
    };
  }
}
