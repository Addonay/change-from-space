// WGS84 <-> UTM (Krüger series, accurate to well under a millimetre inside a zone)
// and the MGRS 100 km square letters that name Sentinel-2 tiles. Mirrors cfs/mgrs.py.

const a = 6378137;
const f = 1 / 298.257223563;
const k0 = 0.9996;
const n = f / (2 - f);
const A = (a / (1 + n)) * (1 + n * n / 4 + n ** 4 / 64);
const alpha = [n / 2 - (2 / 3) * n * n + (5 / 16) * n ** 3, (13 / 48) * n * n - (3 / 5) * n ** 3, (61 / 240) * n ** 3];
const beta = [n / 2 - (2 / 3) * n * n + (37 / 96) * n ** 3, (1 / 48) * n * n + (1 / 15) * n ** 3, (17 / 480) * n ** 3];
const delta = [2 * n - (2 / 3) * n * n - 2 * n ** 3, (7 / 3) * n * n - (8 / 5) * n ** 3, (56 / 15) * n ** 3];
const rad = Math.PI / 180;

export function utmZone(lat: number, lon: number): number {
  if (lat >= 56 && lat < 64 && lon >= 3 && lon < 12) return 32;
  if (lat >= 72 && lat < 84) {
    if (lon >= 0 && lon < 9) return 31;
    if (lon >= 9 && lon < 21) return 33;
    if (lon >= 21 && lon < 33) return 35;
    if (lon >= 33 && lon < 42) return 37;
  }
  return Math.min(60, Math.floor((lon + 180) / 6) + 1);
}

export function toUtm(lat: number, lon: number, zone: number, south = lat < 0): [number, number] {
  const phi = lat * rad;
  const lam = (lon - ((zone - 1) * 6 - 180 + 3)) * rad;
  const e2n = (2 * Math.sqrt(n)) / (1 + n);
  const t = Math.sinh(Math.atanh(Math.sin(phi)) - e2n * Math.atanh(e2n * Math.sin(phi)));
  const xi = Math.atan(t / Math.cos(lam));
  const eta = Math.atanh(Math.sin(lam) / Math.sqrt(1 + t * t));
  let x = eta, y = xi;
  for (let j = 1; j <= 3; j++) {
    x += alpha[j - 1] * Math.cos(2 * j * xi) * Math.sinh(2 * j * eta);
    y += alpha[j - 1] * Math.sin(2 * j * xi) * Math.cosh(2 * j * eta);
  }
  return [500000 + k0 * A * x, (south ? 10000000 : 0) + k0 * A * y];
}

export function fromUtm(x: number, y: number, zone: number, south: boolean): [number, number] {
  const xi = (y - (south ? 10000000 : 0)) / (k0 * A);
  const eta = (x - 500000) / (k0 * A);
  let xp = xi, ep = eta;
  for (let j = 1; j <= 3; j++) {
    xp -= beta[j - 1] * Math.sin(2 * j * xi) * Math.cosh(2 * j * eta);
    ep -= beta[j - 1] * Math.cos(2 * j * xi) * Math.sinh(2 * j * eta);
  }
  const chi = Math.asin(Math.sin(xp) / Math.cosh(ep));
  let phi = chi;
  for (let j = 1; j <= 3; j++) phi += delta[j - 1] * Math.sin(2 * j * chi);
  const lon0 = (zone - 1) * 6 - 180 + 3;
  return [lon0 + Math.atan(Math.sinh(ep) / Math.cos(xp)) / rad, phi / rad]; // [lon, lat]
}

const BANDS = "CDEFGHJKLMNPQRSTUVWX";
const COLS = ["ABCDEFGH", "JKLMNPQR", "STUVWXYZ"];
const ROWS = "ABCDEFGHJKLMNPQRSTUV";

export const latBand = (lat: number) => BANDS[Math.min(BANDS.length - 1, Math.floor((lat + 80) / 8))];

export function square(zone: number, x: number, y: number, south: boolean): string {
  const col = COLS[(zone - 1) % 3][Math.floor(x / 100000) - 1];
  const nn = y + (south && y < 0 ? 10000000 : 0);
  const row = ROWS[(Math.floor(nn / 100000) + (zone % 2 === 0 ? 5 : 0)) % 20];
  return col + row;
}

export function tileId(lat: number, lon: number, zone = utmZone(lat, lon)): string {
  const [x, y] = toUtm(lat, lon, zone);
  return `${String(zone).padStart(2, "0")}${latBand(lat)}${square(zone, x, y, lat < 0)}`;
}

// Tiles worth trying, nearest first: the point's own, nudged neighbours (tiles overlap
// by 9.8 km), then the neighbouring zones (tiles reach past zone edges).
export function candidateTiles(lat: number, lon: number, margin = 2000): string[] {
  const zone = utmZone(lat, lon);
  const south = lat < 0;
  const [x, y] = toUtm(lat, lon, zone);
  const out: string[] = [];
  const push = (t: string) => { if (!out.includes(t)) out.push(t); };
  for (const [dx, dy] of [[0, 0], [-margin, 0], [margin, 0], [0, -margin], [0, margin]]) {
    const [, la] = fromUtm(x + dx, y + dy, zone, south);
    push(`${String(zone).padStart(2, "0")}${latBand(la)}${square(zone, x + dx, y + dy, south)}`);
  }
  for (const z of [zone - 1, zone + 1]) {
    if (z < 1 || z > 60) continue;
    const [xx] = toUtm(lat, lon, z);
    if (xx >= 100000 && xx < 900000) push(tileId(lat, lon, z));
  }
  return out;
}
