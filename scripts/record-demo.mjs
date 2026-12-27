// Record docs/demo.gif from a running preview of the site.
//   (cd web && npm run build && npx vite preview --port 4173) &
//   CHROME_PATH=/path/to/chrome node scripts/record-demo.mjs http://localhost:4173/ frames/
// Writes numbered PNG frames; scripts/frames_to_gif.py turns them into the GIF.
import puppeteer from "puppeteer-core";
import { mkdirSync } from "node:fs";

const [url = "http://localhost:4173/", dir = "frames"] = process.argv.slice(2);
mkdirSync(dir, { recursive: true });
let executablePath = process.env.CHROME_PATH;
let args = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"];
if (!executablePath) {
  const chromium = (await import("@sparticuz/chromium")).default;
  executablePath = await chromium.executablePath();
  args = [...chromium.args, ...args];
}
const browser = await puppeteer.launch({ executablePath, args, headless: true });
const page = await browser.newPage();
await page.setViewport({ width: 1100, height: 640 });
await page.goto(url, { waitUntil: "networkidle0", timeout: 60000 });
await page.waitForFunction("window.__ready === true", { timeout: 60000 });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let n = 0;
const snap = async (hold = 1) => {
  for (let i = 0; i < hold; i++) await page.screenshot({ path: `${dir}/${String(n++).padStart(4, "0")}.png` });
};
const sweep = async (from, to, steps) => {
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const e = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
    await page.evaluate((f) => window.__setSwipe(f), from + (to - from) * e);
    await sleep(30);
    await snap();
  }
};
const slugs = await page.evaluate(() => [...document.querySelectorAll(".site")].map((b) => b.dataset.slug));
for (const slug of slugs.slice(0, 3)) {
  await page.evaluate((s) => window.__select(s), slug);
  await sleep(1200);
  await page.evaluate(() => window.__setSwipe(0.92));
  await sleep(300);
  await snap(4);
  await sweep(0.92, 0.08, 18);
  await snap(6);
  await sweep(0.08, 0.5, 10);
  await snap(4);
}
await browser.close();
console.log(`${n} frames in ${dir}`);
