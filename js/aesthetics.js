/* =========================================================
   Lumina — Aesthetic Engine
   ---------------------------------------------------------
   A fully client-side, explainable replication of the
   fine-grained, *comparative* image-aesthetics philosophy
   behind FG-IAA (FGAesQ). Instead of judging a photo on an
   absolute scale in isolation, we measure several perceptual
   dimensions and then rank a *series* of images against one
   another to surface the single strongest frame.

   Dimensions measured (all from pixel data, no network):
     • Sharpness   — variance of the Laplacian (focus / motion blur)
     • Composition — saliency mass aligned to rule-of-thirds + balance
     • Exposure    — luminance level + highlight/shadow clipping
     • Contrast    — dynamic range / luminance spread
     • Colour      — Hasler–Süsstrunk colourfulness

   Each returns an absolute 0–100 sub-score so a single image is
   still meaningful; the app ranks by the weighted blend. No data
   ever leaves the device.
   ========================================================= */

const AestheticEngine = (() => {
  "use strict";

  // working resolution for analysis (longest side, px)
  const WORK = 480;
  // smallest side we will analyse at; tiny images are upscaled to this so the
  // 3x3 convolution kernels always have a valid interior.
  const MIN_SIDE = 16;

  // weighting of each dimension in the final blend
  const WEIGHTS = {
    sharpness:   0.30,
    composition: 0.22,
    exposure:    0.16,
    contrast:    0.14,
    colour:      0.18,
  };

  const DIMENSIONS = [
    { key: "sharpness",   label: "Focus" },
    { key: "composition", label: "Composition" },
    { key: "exposure",    label: "Exposure" },
    { key: "contrast",    label: "Contrast" },
    { key: "colour",      label: "Colour" },
  ];

  // ---- small helpers -------------------------------------------------
  const clamp = (v, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
  // smooth 0..1 ramp
  const smooth = (v) => (v <= 0 ? 0 : v >= 1 ? 1 : v * v * (3 - 2 * v));
  // gaussian-ish bump centred at `c` with width `w` (returns 0..1)
  const bump = (x, c, w) => Math.exp(-((x - c) * (x - c)) / (2 * w * w));

  // reusable offscreen canvas
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  /**
   * Decode a File/Blob into ImageData at working resolution.
   * Falls back to <img> when createImageBitmap is unavailable.
   */
  async function decode(file) {
    let bmp;
    try {
      bmp = await createImageBitmap(file);
    } catch (e) {
      bmp = await loadViaImg(file);
    }
    const w0 = bmp.width, h0 = bmp.height;
    const longest = Math.max(w0, h0), shortest = Math.min(w0, h0);
    let scale = Math.min(1, WORK / longest);          // downscale big images
    // upscale pathologically tiny images so the convolution kernels have a
    // valid interior (avoids 0/0 in the variance-of-Laplacian etc.)
    if (shortest * scale < MIN_SIDE) scale = MIN_SIDE / shortest;
    const w = Math.max(MIN_SIDE, Math.round(w0 * scale));
    const h = Math.max(MIN_SIDE, Math.round(h0 * scale));
    canvas.width = w;
    canvas.height = h;
    ctx.drawImage(bmp, 0, 0, w, h);
    if (bmp.close) bmp.close();
    return { data: ctx.getImageData(0, 0, w, h), w, h, aspect: w0 / h0 };
  }

  function loadViaImg(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("decode failed")); };
      img.src = url;
    });
  }

  // ---- core analysis -------------------------------------------------
  /**
   * Analyse one decoded image → raw measurements + 0..100 sub-scores.
   */
  function analyse({ data, w, h, aspect }) {
    const px = data.data;
    const n = w * h;
    const lum = new Float32Array(n);

    // colourfulness accumulators (Hasler–Süsstrunk)
    let sumRg = 0, sumRg2 = 0, sumYb = 0, sumYb2 = 0;
    // exposure / contrast accumulators
    let sumY = 0, sumY2 = 0, dark = 0, bright = 0;

    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const r = px[p], g = px[p + 1], b = px[p + 2];
      const y = 0.299 * r + 0.587 * g + 0.114 * b;
      lum[i] = y;
      sumY += y; sumY2 += y * y;
      if (y < 8) dark++;
      if (y > 247) bright++;

      const rg = r - g;
      const yb = 0.5 * (r + g) - b;
      sumRg += rg; sumRg2 += rg * rg;
      sumYb += yb; sumYb2 += yb * yb;
    }

    const meanY = sumY / n;
    const varY = Math.max(0, sumY2 / n - meanY * meanY);
    const stdY = Math.sqrt(varY);

    // --- Colourfulness ---
    const meanRg = sumRg / n, meanYb = sumYb / n;
    const stdRg = Math.sqrt(Math.max(0, sumRg2 / n - meanRg * meanRg));
    const stdYb = Math.sqrt(Math.max(0, sumYb2 / n - meanYb * meanYb));
    const colourfulness =
      Math.sqrt(stdRg * stdRg + stdYb * stdYb) +
      0.3 * Math.sqrt(meanRg * meanRg + meanYb * meanYb);

    // --- Sharpness: variance of Laplacian ---
    // also build a Sobel saliency map for composition.
    let lapSum = 0, lapSum2 = 0, lapCount = 0;
    const sal = new Float32Array(n);
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        const up = lum[i - w], dn = lum[i + w], le = lum[i - 1], ri = lum[i + 1];
        const lap = 4 * lum[i] - up - dn - le - ri;
        lapSum += lap; lapSum2 += lap * lap; lapCount++;

        // Sobel gradient magnitude
        const tl = lum[i - w - 1], tr = lum[i - w + 1];
        const bl = lum[i + w - 1], br = lum[i + w + 1];
        const gx = (tr + 2 * ri + br) - (tl + 2 * le + bl);
        const gy = (bl + 2 * dn + br) - (tl + 2 * up + tr);
        sal[i] = Math.sqrt(gx * gx + gy * gy);
      }
    }
    const lapMean = lapCount ? lapSum / lapCount : 0;
    const lapVar = lapCount ? Math.max(0, lapSum2 / lapCount - lapMean * lapMean) : 0;

    // --- Composition: rule of thirds + balance from saliency map ---
    const comp = analyzeComposition(sal, w, h);

    // ---------- map raw → 0..100 sub-scores ----------
    // Sharpness: lapVar typically ~5 (very blurry) to ~600+ (crisp).
    const sharpness = 100 * smooth(clamp((Math.log10(lapVar + 1) - 0.7) / 1.9));

    // Exposure: reward mid luminance, punish heavy clipping.
    const expo = bump(meanY, 124, 52);                 // 0..1, best near 124
    const clip = clamp((dark + bright) / n / 0.06);    // 6%+ clipped = bad
    const exposure = 100 * clamp(expo * (1 - 0.55 * smooth(clip)));

    // Contrast: stdY ~10 (flat) .. ~75 (punchy). Slight penalty for extreme.
    const cN = clamp((stdY - 12) / 50);
    const contrast = 100 * smooth(cN) * (stdY > 95 ? 0.9 : 1);

    // Colour: colourfulness ~0 (grey) .. ~110 (vivid).
    const colour = 100 * smooth(clamp((colourfulness - 8) / 75));

    // Composition already 0..100
    const composition = comp.score;

    const blend =
      WEIGHTS.sharpness   * sharpness +
      WEIGHTS.composition * composition +
      WEIGHTS.exposure    * exposure +
      WEIGHTS.contrast    * contrast +
      WEIGHTS.colour      * colour;

    const fin = (v) => (Number.isFinite(v) ? v : 0); // belt-and-suspenders vs NaN
    return {
      overall: fin(blend),                  // 0..100 absolute
      scores: { sharpness: fin(sharpness), composition: fin(composition), exposure: fin(exposure), contrast: fin(contrast), colour: fin(colour) },
      raw: { lapVar, meanY, stdY, colourfulness, clip: (dark + bright) / n, aspect, thirds: comp.thirds, balance: comp.balance },
    };
  }

  /**
   * Composition score from a Sobel saliency map.
   * Combines (a) how much salient energy sits near the rule-of-thirds
   * lines & power points, and (b) left/right + top/bottom balance.
   */
  function analyzeComposition(sal, w, h) {
    let total = 0, thirdsMass = 0;
    let left = 0, right = 0, top = 0, bottom = 0, cx = 0, cy = 0;

    const tx1 = w / 3, tx2 = 2 * w / 3, ty1 = h / 3, ty2 = 2 * h / 3;
    const sx = w / 8, sy = h / 8; // gaussian width around third lines

    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const s = sal[y * w + x];
        if (s <= 0) continue;
        total += s;
        cx += s * x; cy += s * y;
        if (x < w / 2) left += s; else right += s;
        if (y < h / 2) top += s; else bottom += s;

        // proximity to nearest vertical & horizontal third line
        const dxl = Math.min(Math.abs(x - tx1), Math.abs(x - tx2));
        const dyl = Math.min(Math.abs(y - ty1), Math.abs(y - ty2));
        const near = Math.max(bump(dxl, 0, sx), bump(dyl, 0, sy));
        thirdsMass += s * near;
      }
    }
    if (total <= 0) return { score: 50, thirds: 0.5, balance: 0.5 };

    const thirds = clamp(thirdsMass / total / 0.55);          // 0..1
    const balH = 1 - Math.abs(left - right) / (left + right);  // 0..1
    const balV = 1 - Math.abs(top - bottom) / (top + bottom);
    const balance = clamp((balH + balV) / 2);

    // central subject (centre of mass near middle) gets a small bonus too,
    // but we mostly reward thirds + balance.
    const score = 100 * clamp(0.62 * smooth(thirds) + 0.38 * smooth(balance));
    return { score, thirds, balance };
  }

  // ---- public: analyse a list with progress + comparative ranking ----
  /**
   * @param {Array<{id,file}>} items
   * @param {(done:number,total:number,label:string)=>void} onProgress
   * @returns {Promise<Array>} results sorted best-first
   */
  async function rankSeries(items, onProgress) {
    const labels = [
      "Decoding pixels…", "Measuring focus…", "Reading the light…",
      "Weighing composition…", "Sampling colour…", "Comparing the series…",
    ];
    const out = [];
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      try {
        const decoded = await decode(it.file);
        const res = analyse(decoded);
        out.push({ ...it, ...res, ok: true });
      } catch (e) {
        out.push({ ...it, ok: false, overall: 0, scores: {}, raw: {}, error: String(e) });
      }
      if (onProgress) onProgress(i + 1, items.length, labels[i % labels.length]);
      // yield so the UI (ring, label) can paint between images
      await new Promise((r) => setTimeout(r, 0));
    }

    // ---- comparative pass (the fine-grained / FG-IAA spirit) ----
    // express each photo relative to the series so the spread is meaningful.
    const valid = out.filter((o) => o.ok);
    if (valid.length > 1) {
      const vals = valid.map((o) => o.overall);
      const lo = Math.min(...vals), hi = Math.max(...vals);
      const span = hi - lo || 1;
      valid.forEach((o) => { o.relative = (o.overall - lo) / span; }); // 0..1 within series
    } else {
      valid.forEach((o) => { o.relative = 1; });
    }

    out.sort((a, b) => b.overall - a.overall);
    out.forEach((o, i) => { o.rank = i + 1; });
    return out;
  }

  /** Analyse a single File → { overall, scores, raw } (absolute 0–100). */
  async function analyseFile(file) {
    return analyse(await decode(file));
  }

  return { rankSeries, analyseFile, DIMENSIONS, WEIGHTS };
})();
