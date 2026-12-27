import type * as GeoJSON from "geojson";
import * as maplibregl from "maplibre-gl";
import type { Map as MLMap, StyleSpecification } from "maplibre-gl";
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url";
import "maplibre-gl/dist/maplibre-gl.css";
import "./style.css";
import { areas, loadPixels, paint, type LayerOptions } from "./layers";

type Corners = [[number, number], [number, number], [number, number], [number, number]];

interface SiteSummary { name: string; slug: string; lat: number; lon: number; note: string; areas_ha: Record<string, number> }
interface Site extends SiteSummary {
  corners: Corners;
  inner_corners: Corners;
  inner_slice: [number, number];
  tile: string;
  before: { period: string; dates: string[] };
  after: { period: string; dates: string[] };
  threshold: number;
  unknown_share: number;
  thin_share: number;
}

maplibregl.setWorkerUrl(workerUrl);

const BASE = import.meta.env.BASE_URL;
const STYLE_URL = "https://tiles.openfreemap.org/styles/positron";
const BLANK: StyleSpecification = {
  version: 8,
  sources: {},
  layers: [{ id: "bg", type: "background", paint: { "background-color": "#e9e7e2" } }],
};

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

async function pickStyle(): Promise<string | StyleSpecification> {
  try {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), 4000);
    const r = await fetch(STYLE_URL, { signal: ctl.signal });
    clearTimeout(t);
    if (r.ok) return STYLE_URL;
  } catch { /* offline or blocked: plain background */ }
  return BLANK;
}

function makeMap(container: string, style: string | StyleSpecification, interactive = true): MLMap {
  return new maplibregl.Map({ container, style, center: [36.89, -1.15], zoom: 13, attributionControl: false, interactive, fadeDuration: 0 });
}

function syncMaps(a: MLMap, b: MLMap) {
  let busy = false;
  const mirror = (from: MLMap, to: MLMap) => () => {
    if (busy) return;
    busy = true;
    to.jumpTo({ center: from.getCenter(), zoom: from.getZoom(), bearing: from.getBearing(), pitch: from.getPitch() });
    busy = false;
  };
  a.on("move", mirror(a, b));
  b.on("move", mirror(b, a));
}

function setupSwipe(stage: HTMLElement, after: HTMLElement, bar: HTMLElement) {
  let frac = 0.5;
  const apply = () => {
    const w = stage.clientWidth;
    bar.style.left = `${frac * w}px`;
    after.style.clipPath = `inset(0 0 0 ${frac * w}px)`;
  };
  let dragging = false;
  const move = (x: number) => {
    const r = stage.getBoundingClientRect();
    frac = Math.min(0.98, Math.max(0.02, (x - r.left) / r.width));
    apply();
  };
  bar.addEventListener("pointerdown", (e) => { dragging = true; bar.setPointerCapture(e.pointerId); });
  bar.addEventListener("pointermove", (e) => dragging && move(e.clientX));
  bar.addEventListener("pointerup", () => (dragging = false));
  window.addEventListener("resize", apply);
  apply();
  return (f: number) => { frac = f; apply(); };
}

function upsertImage(map: MLMap, id: string, url: string, coordinates: Corners, opacity = 1) {
  const src = map.getSource(id) as maplibregl.ImageSource | undefined;
  if (src) {
    src.updateImage({ url, coordinates });
    return;
  }
  map.addSource(id, { type: "image", url, coordinates });
  map.addLayer({ id, type: "raster", source: id, paint: { "raster-resampling": "nearest", "raster-fade-duration": 0, "raster-opacity": opacity } });
}

function upsertOutline(map: MLMap, corners: Corners) {
  const data: GeoJSON.Feature = { type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: [...corners, corners[0]] } };
  const src = map.getSource("km") as maplibregl.GeoJSONSource | undefined;
  if (src) { src.setData(data); return; }
  map.addSource("km", { type: "geojson", data });
  map.addLayer({ id: "km-halo", type: "line", source: "km", paint: { "line-color": "#000", "line-width": 3.5, "line-opacity": 0.35 } });
  map.addLayer({ id: "km", type: "line", source: "km", paint: { "line-color": "#fff", "line-width": 1.5, "line-dasharray": [3, 2] } });
}

const fmtHa = (v: number) => (v >= 10 ? v.toFixed(0) : v.toFixed(1));
const range = (d: string[]) => {
  const s = [...d].sort();
  return s.length ? (s[0] === s[s.length - 1] ? s[0] : `${s[0]} to ${s[s.length - 1]}`) : "none";
};

async function main() {
  const style = await pickStyle();
  const before = makeMap("map-before", style);
  const after = makeMap("map-after", style);
  syncMaps(before, after);
  after.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
  after.addControl(new maplibregl.AttributionControl({
    compact: true,
    customAttribution: "Imagery: Copernicus Sentinel-2 data, processed by ESA and Element 84 (AWS Open Data)",
  }));
  setupSwipe($("stage"), $("map-after"), $("swipe"));
  await Promise.all([before, after].map((m) => new Promise((r) => (m.loaded() ? r(null) : m.once("load", r)))));

  const [index, model] = await Promise.all([
    fetch(`${BASE}sites/index.json`).then((r) => r.json() as Promise<SiteSummary[]>),
    fetch(`${BASE}model.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null),
  ]);

  let site: Site | null = null;
  let pixels: ImageData | null = null;
  const opts = (): LayerOptions => ({
    threshold: Number($<HTMLInputElement>("thr").value) / 100,
    built: $<HTMLInputElement>("show-built").checked,
    cleared: $<HTMLInputElement>("show-cleared").checked,
    flooded: $<HTMLInputElement>("show-flooded").checked,
    unsure: $<HTMLInputElement>("show-unsure").checked,
    unknown: $<HTMLInputElement>("show-unknown").checked,
    spreadLimit: 0.15,
  });

  const redraw = () => {
    if (!site || !pixels) return;
    const o = opts();
    $("thr-val").textContent = `${Math.round(o.threshold * 100)}%`;
    upsertImage(after, "change", paint(pixels, o).toDataURL(), site.corners);
    const a = areas(pixels, o.threshold, site.inner_slice);
    $("details").innerHTML = `
      <h2>${site.name}</h2>
      ${site.note ? `<p>${site.note}</p>` : ""}
      <div class="stats">
        <div class="stat built"><b>${fmtHa(a.built)}</b><span>ha new building</span></div>
        <div class="stat cleared"><b>${fmtHa(a.cleared)}</b><span>ha cleared</span></div>
        <div class="stat flooded"><b>${fmtHa(a.flooded)}</b><span>ha new water</span></div>
      </div>
      <div class="meta">
        <p>Inside the dashed square kilometre. ${a.unknown > 0.005 ? `${Math.round(a.unknown * 100)}% of it had no cloud-free look and is left out.` : "Every pixel had at least one cloud-free look on both dates."}</p>
        <p><b>Before:</b> median of ${site.before.dates.length} clear scene${site.before.dates.length === 1 ? "" : "s"}, ${range(site.before.dates)}</p>
        <p><b>After:</b> median of ${site.after.dates.length} clear scene${site.after.dates.length === 1 ? "" : "s"}, ${range(site.after.dates)}</p>
        <p>Sentinel-2 tile ${site.tile}. One pixel is 10 m across.</p>
      </div>`;
  };

  const select = async (slug: string, fly = true) => {
    site = (await fetch(`${BASE}sites/${slug}/meta.json`).then((r) => r.json())) as Site;
    pixels = await loadPixels(`${BASE}sites/${slug}/layers.png`);
    $<HTMLInputElement>("thr").value = String(Math.round(site.threshold * 20) * 5);
    upsertImage(before, "img", `${BASE}sites/${slug}/before.jpg`, site.corners);
    upsertImage(after, "img", `${BASE}sites/${slug}/after.jpg`, site.corners);
    for (const m of [before, after]) upsertOutline(m, site.inner_corners);
    $("tag-before").textContent = `Before · ${site.before.period}`;
    $("tag-after").textContent = `After · ${site.after.period}`;
    document.querySelectorAll<HTMLButtonElement>(".site").forEach((b) => b.setAttribute("aria-current", String(b.dataset.slug === slug)));
    const lons = site.corners.map((c) => c[0]);
    const lats = site.corners.map((c) => c[1]);
    const bounds: [[number, number], [number, number]] = [[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]];
    if (fly) after.fitBounds(bounds, { padding: 20, duration: 0 });
    history.replaceState(null, "", `#${slug}`);
    redraw();
  };

  $("sites").innerHTML = index
    .map((s) => `<button class="site" data-slug="${s.slug}"><b>${s.name}</b><small>${s.note}</small></button>`)
    .join("");
  $("sites").addEventListener("click", (e) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>(".site");
    if (b?.dataset.slug) select(b.dataset.slug);
  });
  for (const id of ["thr", "show-built", "show-cleared", "show-flooded", "show-unsure", "show-unknown"]) $(id).addEventListener("input", redraw);

  const f1 = model?.test_at_threshold?.f1;
  $("about").innerHTML = `
    <h2>How sure is this?</h2>
    <p><b>Pink</b> comes from a small neural network (a Siamese U-Net) trained on the OSCD dataset of 24 hand-labelled city pairs.
    ${f1 != null ? `On the 10 test cities it never saw, it finds new building pixels with an F1 score of <b>${f1.toFixed(2)}</b> (precision ${model.test_at_threshold.precision.toFixed(2)}, recall ${model.test_at_threshold.recall.toFixed(2)}).` : ""}
    Its percentages are calibrated, so 70% should be right about 70% of the time.</p>
    <p><b>Stripes</b> mark answers that flip when the image is rotated or flipped, or rest on a single cloud-free look.</p>
    <p><b>Orange and blue</b> are fixed rules on vegetation and water indices, not the model: OSCD only labels urban change.</p>
    <p>Pixels are 10 m, so single houses are at the edge of what can be seen. <a href="https://github.com/Addonay/change-from-space">Code and full results</a>.</p>`;

  const first = location.hash.slice(1) || index[0]?.slug;
  if (first) await select(first);
  (window as unknown as { __ready: boolean }).__ready = true;
}

main();
