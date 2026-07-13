/* =========================================================
   Lumina — FGAesQ neural engine (in-browser, onnxruntime-web)
   ---------------------------------------------------------
   Runs the actual FGAesQ model (CVPR 2026, "Fine-grained Image
   Aesthetic Assessment: Learning Discriminative Scores from
   Relative Ranks", https://yzc-ippl.github.io/FG-IAA/) fully
   client-side. The official 599 MB PyTorch checkpoint was
   exported to a 173 MB fp16 ONNX graph (max score deviation
   vs PyTorch ≈ 2e-4 on a 1–10 scale).

   Preprocessing replicates the official DiffToken pipeline's
   deterministic small-image path exactly:
     • CLIP normalisation
     • zero-pad to 16-px multiples, row-major 16×16 patch tokens
     • CLIP ViT-B/16 positional embeddings, bicubically
       interpolated (PyTorch semantics, +0.1 offset trick)
     • 512-token sequence, padding tokens masked with 9
   Images whose patch grid would exceed 512 tokens are first
   downscaled so they take this exact path (the alternative
   official path is stochastic by design).
   ========================================================= */

const FGAesQEngine = (() => {
  "use strict";

  // resolve assets relative to this script's location (works from any page)
  const ROOT = (() => {
    const src = document.currentScript && document.currentScript.src;
    return src ? new URL("..", src).href : "";
  })();
  const MODEL_PARTS = [
    ROOT + "models/fgaesq_fp16.onnx.part1",
    ROOT + "models/fgaesq_fp16.onnx.part2"
  ];
  const POS_URL = ROOT + "models/clip_pos_embed_197x768.f32";
  const ORT_WASM_PATH = ROOT + "js/lib/ort/";
  const CACHE_NAME = "fgaesq-v1";

  const SEQ = 512;          // token budget (1 CLS + 511 patches)
  const MAX_PATCHES = 505;  // keep a safety margin below 511
  const DIM = 768;
  const G = 14;             // CLIP ViT-B/16 pos-embed grid is 14×14
  const MEAN = [0.48145466, 0.4578275, 0.40821073];
  const STD = [0.26862954, 0.26130258, 0.27577711];

  // ---- state ----------------------------------------------------
  let state = "idle";      // idle → loading → ready | failed
  let backend = null;      // "webgpu" | "wasm"
  let session = null;
  let posTable = null;     // Float32Array (197*768)
  let failReason = "";
  let loadPromise = null;
  let downloadPct = 0;
  const listeners = new Set();

  function emit() {
    const s = status();
    listeners.forEach((f) => { try { f(s); } catch (e) {} });
  }
  function status() {
    return { state, backend, pct: downloadPct, reason: failReason };
  }

  // ---- model download (streamed, cached) -------------------------
  async function fetchBuffer(url, onPct) {
    let cache = null;
    try { cache = await caches.open(CACHE_NAME); } catch (e) { /* file:// etc. */ }
    if (cache) {
      const hit = await cache.match(url);
      if (hit) { if (onPct) onPct(1); return await hit.arrayBuffer(); }
    }
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
    const total = +res.headers.get("Content-Length") || 0;
    if (!res.body || !total) {
      const buf = await res.arrayBuffer();
      if (cache) await cache.put(url, new Response(buf.slice(0)));
      if (onPct) onPct(1);
      return buf;
    }
    const reader = res.body.getReader();
    const chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      if (total && onPct) onPct(Math.min(1, got / total));
    }
    const out = new Uint8Array(got);
    let offset = 0;
    for (const c of chunks) {
      out.set(c, offset);
      offset += c.length;
    }
    if (cache) { try { await cache.put(url, new Response(out.buffer.slice(0))); } catch (e) {} }
    return out.buffer;
  }

  // ---- init -------------------------------------------------------
  function load() {
    if (loadPromise) return loadPromise;
    loadPromise = (async () => {
      if (typeof ort === "undefined") { state = "failed"; failReason = "onnxruntime-web not loaded"; emit(); return status(); }
      if (location.protocol === "file:") { state = "failed"; failReason = "needs http:// (run the local server)"; emit(); return status(); }
      state = "loading"; emit();
      try {
        ort.env.wasm.wasmPaths = ORT_WASM_PATH;
        ort.env.wasm.numThreads = self.crossOriginIsolated
          ? Math.min(navigator.hardwareConcurrency || 4, 8) : 1;
        ort.env.logLevel = "fatal";

        const partProgress = MODEL_PARTS.map(() => 0);
        const [posBuf, ...modelPartBufs] = await Promise.all([
          fetchBuffer(POS_URL),
          ...MODEL_PARTS.map((url, i) => fetchBuffer(url, (p) => {
            partProgress[i] = p;
            downloadPct = partProgress.reduce((a, b) => a + b, 0) / MODEL_PARTS.length;
            emit();
          })),
        ]);
        posTable = new Float32Array(posBuf);
        if (posTable.length !== 197 * DIM) throw new Error("bad pos-embed table");

        let totalLen = 0;
        for (const b of modelPartBufs) totalLen += b.byteLength;
        const modelBuf = new Uint8Array(totalLen);
        let offset = 0;
        for (const b of modelPartBufs) {
          modelBuf.set(new Uint8Array(b), offset);
          offset += b.byteLength;
        }
        
        downloadPct = 1; emit();

        // WebGPU first, WASM fallback
        try {
          session = await ort.InferenceSession.create(modelBuf, {
            executionProviders: ["webgpu"],
            graphOptimizationLevel: "all",
            logSeverityLevel: 3
          });
          backend = "webgpu";
        } catch (e) {
          console.warn("[FGAesQ] WebGPU unavailable, falling back to WASM:", e && e.message);
          session = await ort.InferenceSession.create(modelBuf, {
            executionProviders: ["wasm"],
            graphOptimizationLevel: "all",
            logSeverityLevel: 3
          });
          backend = "wasm";
        }

        // warm-up (compiles WebGPU shaders / wasm kernels)
        await run(new Float32Array(SEQ * 3 * 16 * 16), zerosPos(), padMask(1));

        state = "ready"; emit();
      } catch (e) {
        console.error("[FGAesQ] load failed:", e);
        state = "failed"; failReason = (e && e.message) || String(e); emit();
      }
      return status();
    })();
    return loadPromise;
  }

  function zerosPos() {
    const pos = new Float32Array(SEQ * DIM);
    if (posTable) pos.set(posTable.subarray(0, DIM), 0);
    return pos;
  }
  function padMask(nTokens) {
    const m = new BigInt64Array(SEQ);
    m.fill(9n, nTokens);
    return m;
  }

  // ---- decode ------------------------------------------------------
  async function decodeBitmap(file) {
    try { return await createImageBitmap(file); }
    catch (e) {
      return await new Promise((resolve, reject) => {
        const url = URL.createObjectURL(file);
        const img = new Image();
        img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
        img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("decode failed")); };
        img.src = url;
      });
    }
  }

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  /**
   * Deterministic small-image sizing: shrink (never enlarge) so the
   * 16-px patch grid fits the 512-token budget. Mirrors the exported
   * reference implementation used for the parity fixtures.
   */
  function targetSize(w, h) {
    const gw = Math.ceil(w / 16), gh = Math.ceil(h / 16);
    if (gw * gh <= MAX_PATCHES) return [w, h];
    const sc = Math.sqrt(MAX_PATCHES / (gw * gh));
    let w2 = Math.max(16, Math.floor(w * sc));
    let h2 = Math.max(16, Math.floor(h * sc));
    while (Math.ceil(w2 / 16) * Math.ceil(h2 / 16) > MAX_PATCHES) {
      if (w2 >= h2) w2 -= 16; else h2 -= 16;
    }
    return [w2, h2];
  }

  // ---- PyTorch-exact bicubic interpolation of the pos-embed grid ----
  // F.interpolate(mode="bicubic", align_corners=False,
  //               scale_factor=(rows+0.1)/14) → src = (dst+0.5)/sf - 0.5
  function cubicWeights(t) {
    const A = -0.75;
    const w = [0, 0, 0, 0];
    let x = t + 1;
    w[0] = ((A * x - 5 * A) * x + 8 * A) * x - 4 * A;
    x = t;
    w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    x = 1 - t;
    w[2] = ((A + 2) * x - (A + 3)) * x * x + 1;
    w[3] = 1 - w[0] - w[1] - w[2];
    return w;
  }

  function axisTaps(outLen, offset) {
    // taps/weights for one axis: scale_factor = (outLen + offset) / 14
    const sf = (outLen + offset) / G;
    const taps = [];
    for (let o = 0; o < outLen; o++) {
      const src = (o + 0.5) / sf - 0.5;
      const i0 = Math.floor(src);
      const w = cubicWeights(src - i0);
      const idx = [0, 0, 0, 0];
      for (let k = 0; k < 4; k++) idx[k] = Math.min(G - 1, Math.max(0, i0 - 1 + k));
      taps.push({ idx, w });
    }
    return taps;
  }

  /** Interpolate the 14×14 CLIP pos-embed grid to rows×cols (row-major). */
  function interpPosGrid(rows, cols) {
    const ty = axisTaps(rows, 0.1);
    const tx = axisTaps(cols, 0.1);
    const out = new Float32Array(rows * cols * DIM);
    const base = DIM; // skip class row in posTable
    // gather 4x4 neighbourhood per output cell, all 768 channels
    for (let oy = 0; oy < rows; oy++) {
      const { idx: yi, w: wy } = ty[oy];
      for (let ox = 0; ox < cols; ox++) {
        const { idx: xi, w: wx } = tx[ox];
        const dst = (oy * cols + ox) * DIM;
        for (let ky = 0; ky < 4; ky++) {
          const rowOff = base + yi[ky] * G * DIM;
          const wyk = wy[ky];
          for (let kx = 0; kx < 4; kx++) {
            const w = wyk * wx[kx];
            if (w === 0) continue;
            const src = rowOff + xi[kx] * DIM;
            for (let d = 0; d < DIM; d++) out[dst + d] += w * posTable[src + d];
          }
        }
      }
    }
    return out;
  }

  // ---- Lanczos-3 resize (PIL semantics, float precision) --------------
  // Deterministic across browsers and faithful to the reference pipeline,
  // unlike canvas drawImage smoothing.
  function lanczosTaps(inLen, outLen) {
    const scale = inLen / outLen;
    const fscale = Math.max(1, scale);
    const support = 3 * fscale;
    const taps = [];
    for (let o = 0; o < outLen; o++) {
      const center = (o + 0.5) * scale;
      const lo = Math.max(0, Math.floor(center - support));
      const hi = Math.min(inLen, Math.ceil(center + support));
      const w = new Float32Array(hi - lo);
      let sum = 0;
      for (let i = lo; i < hi; i++) {
        const t = (i + 0.5 - center) / fscale;
        let v = 0;
        if (Math.abs(t) < 3) {
          v = t === 0 ? 1
            : (3 * Math.sin(Math.PI * t) * Math.sin(Math.PI * t / 3)) / (Math.PI * Math.PI * t * t);
        }
        w[i - lo] = v; sum += v;
      }
      for (let k = 0; k < w.length; k++) w[k] /= sum;
      taps.push({ lo, w });
    }
    return taps;
  }

  /** RGBA u8 (w×h) → RGB float 0..255 (w2×h2), separable Lanczos-3. */
  function lanczosResize(px, w, h, w2, h2) {
    const tx = lanczosTaps(w, w2);
    const mid = new Float32Array(h * w2 * 3);          // horizontal pass
    for (let y = 0; y < h; y++) {
      const rowIn = y * w * 4, rowOut = y * w2 * 3;
      for (let ox = 0; ox < w2; ox++) {
        const { lo, w: wt } = tx[ox];
        let r = 0, g = 0, b = 0;
        for (let k = 0; k < wt.length; k++) {
          const p = rowIn + (lo + k) * 4, wk = wt[k];
          r += wk * px[p]; g += wk * px[p + 1]; b += wk * px[p + 2];
        }
        // PIL stores uint8 between passes: round half-up + clamp
        const o = rowOut + ox * 3;
        r = Math.round(r); g = Math.round(g); b = Math.round(b);
        mid[o] = r < 0 ? 0 : r > 255 ? 255 : r;
        mid[o + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
        mid[o + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
      }
    }
    const ty = lanczosTaps(h, h2);
    const out = new Float32Array(h2 * w2 * 3);          // vertical pass
    for (let oy = 0; oy < h2; oy++) {
      const { lo, w: wt } = ty[oy];
      const rowOut = oy * w2 * 3;
      for (let ox = 0; ox < w2; ox++) {
        let r = 0, g = 0, b = 0;
        const col = ox * 3;
        for (let k = 0; k < wt.length; k++) {
          const p = (lo + k) * w2 * 3 + col, wk = wt[k];
          r += wk * mid[p]; g += wk * mid[p + 1]; b += wk * mid[p + 2];
        }
        r = Math.round(r); g = Math.round(g); b = Math.round(b);
        out[rowOut + col] = r < 0 ? 0 : r > 255 ? 255 : r;
        out[rowOut + col + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
        out[rowOut + col + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
      }
    }
    return out;
  }

  // ---- preprocess ----------------------------------------------------
  const MAX_DECODE = 2048; // official inference recommends capping the long edge at 2048

  async function preprocess(file) {
    let bmp = await decodeBitmap(file);
    let w0 = bmp.width, h0 = bmp.height;
    // pre-shrink gigantic images (matches the official 2048-long-edge practice)
    if (Math.max(w0, h0) > MAX_DECODE) {
      const s = MAX_DECODE / Math.max(w0, h0);
      const pw = Math.max(16, Math.round(w0 * s)), ph = Math.max(16, Math.round(h0 * s));
      canvas.width = pw; canvas.height = ph;
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.clearRect(0, 0, pw, ph);
      ctx.drawImage(bmp, 0, 0, pw, ph);
      if (bmp.close) bmp.close();
      bmp = null;
      w0 = pw; h0 = ph;
    } else {
      canvas.width = w0; canvas.height = h0;
      ctx.clearRect(0, 0, w0, h0);
      ctx.drawImage(bmp, 0, 0);
      if (bmp.close) bmp.close();
      bmp = null;
    }
    const srcPx = ctx.getImageData(0, 0, w0, h0).data;

    const [w, h] = targetSize(w0, h0);
    let rgb; // RGB float 0..255, w×h
    if (w === w0 && h === h0) {
      rgb = new Float32Array(w * h * 3);
      for (let i = 0, p = 0; i < w * h; i++, p += 4) {
        rgb[i * 3] = srcPx[p]; rgb[i * 3 + 1] = srcPx[p + 1]; rgb[i * 3 + 2] = srcPx[p + 2];
      }
    } else {
      rgb = lanczosResize(srcPx, w0, h0, w, h);
    }

    const rows = Math.ceil(h / 16), cols = Math.ceil(w / 16);
    const n = rows * cols;                       // patch tokens (≤ 505)

    // patches: (SEQ, 3, 16, 16), token 0 = zero placeholder for CLS
    const patches = new Float32Array(SEQ * 3 * 256);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const t = 1 + r * cols + c;
        const tOff = t * 768; // 3*16*16
        for (let py = 0; py < 16; py++) {
          const y = r * 16 + py;
          if (y >= h) continue;                  // zero pad (post-normalise 0)
          const rowOff = y * w;
          for (let pxi = 0; pxi < 16; pxi++) {
            const x = c * 16 + pxi;
            if (x >= w) continue;
            const p = (rowOff + x) * 3;
            const o = tOff + py * 16 + pxi;
            patches[o] = (rgb[p] / 255 - MEAN[0]) / STD[0];
            patches[o + 256] = (rgb[p + 1] / 255 - MEAN[1]) / STD[1];
            patches[o + 512] = (rgb[p + 2] / 255 - MEAN[2]) / STD[2];
          }
        }
      }
    }

    // pos embeds: class row + interpolated grid, zero padding
    const pos = new Float32Array(SEQ * DIM);
    pos.set(posTable.subarray(0, DIM), 0);
    pos.set(interpPosGrid(rows, cols), DIM);

    const mask = padMask(n + 1);
    return { patches, pos, mask, grid: [rows, cols] };
  }

  // ---- inference -------------------------------------------------------
  async function run(patches, pos, mask) {
    const feeds = {
      patches: new ort.Tensor("float32", patches, [1, SEQ, 3, 16, 16]),
      pos_embed: new ort.Tensor("float32", pos, [1, SEQ, DIM]),
      mask: new ort.Tensor("int64", mask, [1, SEQ]),
    };
    const res = await session.run(feeds);
    return {
      score: res.score.data[0],
      probs: Array.from(res.dist_probs.data, Number),
    };
  }

  /** Score one image file with FGAesQ → { score(1..10), probs[10], grid, ms }. */
  async function score(file) {
    if (state !== "ready") throw new Error("FGAesQ engine not ready");
    const t0 = performance.now();
    const { patches, pos, mask, grid } = await preprocess(file);
    const out = await run(patches, pos, mask);
    return { ...out, grid, ms: performance.now() - t0 };
  }

  /** Raw-tensor entry point (used by the parity test page). */
  async function scoreTensors(patches, pos, mask) {
    if (!session) throw new Error("no session");
    return run(patches, pos, mask);
  }

  function onStatus(fn) { listeners.add(fn); fn(status()); return () => listeners.delete(fn); }

  return { load, score, scoreTensors, status, onStatus, interpPosGrid: (r, c) => interpPosGrid(r, c),
           _ensurePos: async () => { if (!posTable) posTable = new Float32Array(await fetchBuffer(POS_URL)); } };
})();
