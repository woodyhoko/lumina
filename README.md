# Lumina — Aesthetic Curator

A static, fully client-side web app that ranks a set of photos against one another and
surfaces your single best shot — scored by the **actual FGAesQ neural network**
([FG-IAA, CVPR 2026 oral](https://yzc-ippl.github.io/FG-IAA/)), running **inside your
browser** via WebGPU (WASM fallback).

**Nothing ever leaves your device** — the model weights are downloaded once (and cached),
then every pixel is decoded, preprocessed and scored locally. No uploads, no server-side
inference, no tracking.

## The neural engine

The official 599 MB PyTorch checkpoint ([yzc002/FGAesQ](https://huggingface.co/yzc002/FGAesQ))
was exported to a **173 MB fp16 ONNX** graph and runs with onnxruntime-web:

- **Architecture**: CLIP ViT-B/16 visual transformer + DiffToken multi-scale patch
  tokenisation + a 10-bin score-distribution head (final score = expectation over bins,
  1–10).
- **Preprocessing** replicates the official DiffToken pipeline's deterministic
  small-image path exactly, in JavaScript: CLIP normalisation, zero-pad to 16-px
  multiples, row-major 16×16 patch tokens, and bicubic interpolation of the CLIP
  positional embeddings with PyTorch semantics (verified to 3e-7). Images whose patch
  grid exceeds the 512-token budget are first downscaled with a PIL-faithful Lanczos-3
  resampler (the alternative official path is stochastic by design; this one is
  deterministic and reproducible).
- **Verified parity** (see `tests/parity.html`): ONNX graph vs PyTorch ≤ 2.4e-4 (fp16,
  CPU) / ≤ 2.6e-3 (WebGPU fp16 arithmetic); full browser pipeline vs the Python
  reference ≤ 0.011 on the 1–10 scale. int8 quantisation was evaluated and rejected
  (≈0.085 drift — too coarse for fine-grained ranking).
- **Speed**: ~60 ms per image on WebGPU; the model file is cached via the Cache Storage
  API after the first visit.

The classical five-signal engine (focus / composition / exposure / contrast / colour)
still runs alongside FGAesQ as the explainability layer (radar + bars), and serves as an
automatic fallback when the neural engine can't load (e.g. over `file://`).

## Features

- 🖼️ **Add photos** by drag-and-drop, multi-select, folder scan — or hit
  **“Try a sample series”** (also reachable via `?demo`).
- 🧠 **FGAesQ neural scoring** with the full 10-bin score distribution visualised per photo.
- 🏆 **Comparative ranking** — the series is ranked best-first, the winner showcased,
  every photo explained (distribution + radar + bars).
- ⚡ Engine status pill (WebGPU/WASM) + download-progress dock; one-time model fetch.
- 🎨 Three.js aurora background, glassmorphic responsive UI, `prefers-reduced-motion` support.

## Run it

```bash
python -m http.server 8099   # then open http://localhost:8099
```

Any static file server works. (Opening `index.html` via `file://` still works but only
with the classical engine — browsers won't fetch the model over `file://`.)

To host publicly, note `models/fgaesq_fp16.onnx` was 173 MB — above GitHub Pages/Netlify
limits (100MB), so it has been split into two parts: `fgaesq_fp16.onnx.part1` and `fgaesq_fp16.onnx.part2`. Host the model file on Hugging Face / R2 / S3 and point `MODEL_URL`
in `js/fgaesq.js` at it (CORS required).

## Project structure

```
index.html                 # markup
css/styles.css             # design system & layout
js/lib/three.min.js        # vendored Three.js
js/lib/ort/                # vendored onnxruntime-web 1.24.1 (+ wasm binaries)
js/gradient-background.js  # Three.js shader background
js/fgaesq.js               # FGAesQ engine: model loading, DiffToken preprocessing, inference
js/aesthetics.js           # classical five-signal engine (explainability + fallback)
js/app.js                  # intake, progress, results, modal, interactions
models/fgaesq_fp16.onnx.part1 # FGAesQ exported to ONNX fp16 (Part 1, ~86 MB)
models/fgaesq_fp16.onnx.part2 # FGAesQ exported to ONNX fp16 (Part 2, ~86 MB)
models/clip_pos_embed_197x768.f32  # CLIP positional-embedding table
assets/demo/               # sample series (1 good frame + 5 degraded variants)
tests/parity.html          # in-browser parity suite vs PyTorch reference fixtures
```

## Reproducing the ONNX export

1. `pip install torch torchvision onnx onnxruntime git+https://github.com/openai/CLIP.git`
2. Download `FGAesQ.pt` from [yzc002/FGAesQ](https://huggingface.co/yzc002/FGAesQ) and
   clone [yzc-ippl/FG-IAA](https://github.com/yzc-ippl/FG-IAA).
3. Load the checkpoint into the official `FGAesQ` module, wrap the image-scoring path in
   a traceable module (patches/pos-embed/mask → score + distribution), export with
   `torch.onnx.export` (opset 17), then convert to fp16 with
   `onnxruntime.transformers.float16.convert_float_to_float16(keep_io_types=True)`.

## Notes & limitations

- FGAesQ's official *series* inference additionally supports SSIM-guided cross-image
  patch alignment for near-duplicate pairs; Lumina uses the official single-image
  scoring path per photo, ranked comparatively — deterministic and
  reference-image-free (the paper notes FGAesQ operates without reference comparison
  at inference while remaining competitive).
- Browsers can't silently scan your filesystem; "Scan a folder" uses the standard
  folder picker. HEIC/HEIF decoding depends on browser support; undecodable files are
  skipped gracefully.
