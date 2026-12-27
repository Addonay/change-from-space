import type * as GeoJSON from "geojson";
import * as maplibregl from "maplibre-gl";
import type { Map as MLMap, StyleSpecification } from "maplibre-gl";
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url";
import "maplibre-gl/dist/maplibre-gl.css";
import "./style.css";
import { areas, loadPixels, paint, type LayerOptions } from "./layers";
import { analyse, type Period } from "./live/analyse";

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

function showError(msg: string) {
  const el = document.getElementById("live-status");
  if (el) el.textContent = msg;
}
window.addEventListener("error", (e) => showError(`Something broke: ${e.message}`));
window.addEventListener("unhandledrejection", (e) => showError(`Something broke: ${(e.reason as Error)?.message ?? e.reason}`));

function hasWebGL(): boolean {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch {
    return false;
  }
}

async function main() {
  if (!hasWebGL()) {
    showError("This map needs WebGL, which this browser has turned off or doesn't support.");
    return;
  }
  const style = await pickStyle();
  const before = makeMap("map-before", style);
  const after = makeMap("map-after", style);
  syncMaps(before, after);
  after.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
  after.addControl(new maplibregl.AttributionControl({
    compact: true,
    customAttribution: "Imagery: Copernicus Sentinel-2 data, processed by ESA and Element 84 (AWS Open Data)",
  }));
  const setSwipe = setupSwipe($("stage"), $("map-after"), $("swipe"));
  for (const m of [before, after]) m.on("error", (e) => console.warn("map error", e.error?.message ?? e));
  await Promise.all([before, after].map((m) => new Promise((r) => {
    if (m.loaded()) return r(null);
    m.once("load", r);
    setTimeout(() => { console.warn("map load slow; going on"); r(null); }, 8000);
  })));

  const [index, model] = await Promise.all([
    fetch(`${BASE}sites/index.json`).then((r) => r.json() as Promise<SiteSummary[]>),
    fetch(`${BASE}model.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null),
  ]);

  // What is on screen: a gallery site or a place analysed in the browser.
  interface View {
    name: string; note?: string; tile: string; corners: Corners; inner_corners: Corners; inner_slice: [number, number];
    before: { period: string; dates: string[] }; after: { period: string; dates: string[] };
    threshold: number; pixels: ImageData; beforeUrl: string; afterUrl: string; extra?: string;
  }
  let view: View | null = null;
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
    if (!view) return;
    const o = opts();
    $("thr-val").textContent = `${Math.round(o.threshold * 100)}%`;
    upsertImage(after, "change", paint(view.pixels, o).toDataURL(), view.corners);
    const a = areas(view.pixels, o.threshold, view.inner_slice);
    const n = (d: string[]) => `${d.length} clear scene${d.length === 1 ? "" : "s"}`;
    $("details").innerHTML = `
      <h2>${view.name}</h2>
      ${view.note ? `<p>${view.note}</p>` : ""}
      <div class="stats">
        <div class="stat built"><b>${fmtHa(a.built)}</b><span>ha new building</span></div>
        <div class="stat cleared"><b>${fmtHa(a.cleared)}</b><span>ha cleared</span></div>
        <div class="stat flooded"><b>${fmtHa(a.flooded)}</b><span>ha new water</span></div>
      </div>
      <div class="meta">
        <p>Inside the dashed square kilometre. ${a.unknown > 0.005 ? `${Math.round(a.unknown * 100)}% of it had no cloud-free look and is left out.` : "Every pixel had a cloud-free look on both dates."}</p>
        <p><b>Before:</b> ${view.before.dates.length > 1 ? "median of " : ""}${n(view.before.dates)}, ${range(view.before.dates)}</p>
        <p><b>After:</b> ${view.after.dates.length > 1 ? "median of " : ""}${n(view.after.dates)}, ${range(view.after.dates)}</p>
        <p>Sentinel-2 tile ${view.tile}. One pixel is 10 m across.${view.extra ? " " + view.extra : ""}</p>
      </div>`;
  };

  const show = (v: View, slug: string | null) => {
    view = v;
    $<HTMLInputElement>("thr").value = String(Math.round(v.threshold * 20) * 5);
    upsertImage(before, "img", v.beforeUrl, v.corners);
    upsertImage(after, "img", v.afterUrl, v.corners);
    for (const m of [before, after]) upsertOutline(m, v.inner_corners);
    $("tag-before").textContent = `Before · ${v.before.period}`;
    $("tag-after").textContent = `After · ${v.after.period}`;
    document.querySelectorAll<HTMLButtonElement>(".site").forEach((b) => b.setAttribute("aria-current", String(b.dataset.slug === slug)));
    const lons = v.corners.map((c) => c[0]);
    const lats = v.corners.map((c) => c[1]);
    after.fitBounds([[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]], { padding: 20, duration: 0 });
    redraw();
  };

  const select = async (slug: string) => {
    const site = (await fetch(`${BASE}sites/${slug}/meta.json`).then((r) => r.json())) as Site;
    const pixels = await loadPixels(`${BASE}sites/${slug}/layers.png`);
    show({ ...site, pixels, beforeUrl: `${BASE}sites/${slug}/before.jpg`, afterUrl: `${BASE}sites/${slug}/after.jpg` }, slug);
    history.replaceState(null, "", `#${slug}`);
  };

  // Analyse a new place in the browser.
  const thisYear = new Date().getUTCFullYear();
  const lastFull = thisYear - 1;
  $("live-before").innerHTML = [2017, 2018, 2019, 2020].map((y) => `<option>${y}</option>`).join("");
  $("live-after").innerHTML = Array.from({ length: lastFull - 2020 }, (_, i) => lastFull - i).map((y) => `<option>${y}</option>`).join("");
  const periodFor = (year: number): Period => {
    const [m0, m1] = $<HTMLSelectElement>("live-season").value.split("-").map(Number);
    const wraps = m0 > m1; // Dec to Feb runs into the next year
    const start = new Date(Date.UTC(wraps ? year - 1 : year, m0 - 1, 1));
    const end = new Date(Date.UTC(year, m1, 0));
    const label = m0 === 1 && m1 === 12 ? String(year) : `${$<HTMLSelectElement>("live-season").selectedOptions[0].text} ${year}`;
    return { label, start, end };
  };
  let picking = false;
  const setPicking = (on: boolean) => {
    picking = on;
    document.body.classList.toggle("picking", on);
    $("live-pick").setAttribute("aria-pressed", String(on));
    $("live-pick").textContent = on ? "Click the map (or press here to cancel)" : "Pick a spot on the map";
  };
  $("live-pick").addEventListener("click", () => setPicking(!picking));
  const runLive = async (lat: number, lon: number) => {
    if (!model?.temperature) { $("live-status").textContent = "The trained model isn't published with this copy of the site yet."; return; }
    setPicking(false);
    const btn = $<HTMLButtonElement>("live-pick");
    btn.disabled = true;
    try {
      const r = await analyse(lat, lon, periodFor(Number($<HTMLSelectElement>("live-before").value)), periodFor(Number($<HTMLSelectElement>("live-after").value)),
        BASE, { temperature: model.temperature, threshold: model.threshold ?? 0.5 }, (m) => ($("live-status").textContent = m));
      show({ ...r, pixels: r.layers, extra: `Analysed in your browser in ${r.seconds.toFixed(0)} s.` }, null);
      history.replaceState(null, "", `#@${lat.toFixed(5)},${lon.toFixed(5)}`);
    } catch (e) {
      $("live-status").textContent = `That didn't work: ${(e as Error).message}`;
    } finally {
      btn.disabled = false;
    }
  };
  for (const m of [before, after]) m.on("click", (e) => picking && runLive(e.lngLat.lat, e.lngLat.lng));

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
    Its percentages are calibrated, but only roughly: on the test cities, pixels it scored 75% had changed about 57% of the time.</p>
    <p><b>Stripes</b> mark answers that flip when the image is rotated or flipped, or rest on a single cloud-free look.</p>
    <p><b>Orange and blue</b> are fixed rules on vegetation and water indices, not the model: OSCD only labels urban change.</p>
    <p>Pixels are 10 m, so single houses are at the edge of what can be seen. <a href="https://github.com/Addonay/change-from-space">Code and full results</a>.</p>`;

  const hash = decodeURIComponent(location.hash.slice(1));
  const at = /^@(-?[\d.]+),(-?[\d.]+)$/.exec(hash);
  if (index[0]) await select(at || !hash ? index[0].slug : hash);
  if (at) runLive(Number(at[1]), Number(at[2]));
  // Hooks for scripts/record-demo.mjs.
  Object.assign(window, { __ready: true, __setSwipe: setSwipe, __select: select, __redraw: redraw });
}

main();
