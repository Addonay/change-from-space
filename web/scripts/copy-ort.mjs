// Copy the ONNX Runtime WebAssembly files next to the site (they are fetched at run time).
import { cpSync, mkdirSync } from "node:fs";
const src = new URL("../node_modules/onnxruntime-web/dist/", import.meta.url);
const dst = new URL("../public/ort/", import.meta.url);
mkdirSync(dst, { recursive: true });
for (const f of ["ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) cpSync(new URL(f, src), new URL(f, dst));
