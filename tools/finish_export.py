"""Finish the export: verify fp16, try int8, dump JS assets + fixtures."""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "FG-IAA", "FGAesQ_Inference"))
OUT = os.path.join(HERE, "out")

# reuse helpers from the export script without re-exporting
import importlib.util
spec = importlib.util.spec_from_file_location("exp", os.path.join(HERE, "export_fgaesq.py"))

# --- can't just import (it re-exports). Re-implement the small bits instead.
from utils.FGAesQ import FGAesQ
import torch.nn.functional as F
import math
from PIL import Image

SEQ = 512
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

print("loading model (for pos-embed table + reference scores)...", flush=True)
model = FGAesQ(pretrained_path=None)
sd = torch.load(os.path.join(HERE, "FGAesQ.pt"), map_location="cpu", weights_only=False)
model.load_state_dict(sd if isinstance(sd, dict) else sd.state_dict(), strict=False)
model.eval()


def interp_pe(pe197, rows, cols, offset=0.1):
    class_pe = pe197[:, 0]
    patch_pe = pe197[:, 1:]
    s = int(math.sqrt(patch_pe.shape[1]))
    g = patch_pe.reshape(1, s, s, 768).permute(0, 3, 1, 2)
    g = F.interpolate(g, scale_factor=((rows + offset) / s, (cols + offset) / s),
                      mode="bicubic", align_corners=False)
    assert g.shape[-2] == rows and g.shape[-1] == cols
    return g.permute(0, 2, 3, 1).reshape(1, -1, 768), class_pe


def preprocess_small(img, max_patches=505):
    img = img.convert("RGB")
    w, h = img.size
    gw, gh = math.ceil(w / 16), math.ceil(h / 16)
    if gw * gh > max_patches:
        sc = math.sqrt(max_patches / (gw * gh))
        w2, h2 = max(16, int(w * sc)), max(16, int(h * sc))
        while math.ceil(w2 / 16) * math.ceil(h2 / 16) > max_patches:
            if w2 >= h2: w2 -= 16
            else: h2 -= 16
        img = img.resize((w2, h2), Image.Resampling.LANCZOS)
        w, h = img.size
    t = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0
    t = (t - torch.tensor(CLIP_MEAN).view(3, 1, 1)) / torch.tensor(CLIP_STD).view(3, 1, 1)
    t = F.pad(t, (0, (16 - w % 16) % 16, 0, (16 - h % 16) % 16))
    H, W = t.shape[1], t.shape[2]
    rows, cols = H // 16, W // 16
    n = rows * cols
    p = t.reshape(3, rows, 16, cols, 16).permute(1, 3, 0, 2, 4).reshape(n, 3, 16, 16)
    patches = torch.zeros(SEQ, 3, 16, 16); patches[1:n+1] = p
    pe197 = model.clip_model.visual.positional_embedding.detach().float().unsqueeze(0)
    grid, class_pe = interp_pe(pe197, rows, cols)
    pos = torch.zeros(SEQ, 768); pos[0] = class_pe[0]; pos[1:n+1] = grid[0]
    mask = torch.zeros(SEQ, dtype=torch.int64); mask[n+1:] = 9
    return patches.unsqueeze(0), pos.unsqueeze(0), mask.unsqueeze(0), (rows, cols)


def make_test_images():
    rng = np.random.default_rng(42)
    imgs = {}
    a = np.zeros((600, 900, 3), np.uint8)
    for y in range(600):
        a[y, :] = (30 + y * 0.25, 60 + y * 0.2, 120 + y * 0.15)
    a[380:560, 560:760] = (40, 32, 28)
    imgs["gradient"] = Image.fromarray(a)
    imgs["noise"] = Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), "RGB")
    imgs["flat"] = Image.fromarray(np.full((512, 768, 3), 128, np.uint8), "RGB")
    xx, yy = np.meshgrid(np.linspace(0, 6, 800), np.linspace(0, 4, 500))
    r = (np.sin(xx) * 127 + 128).astype(np.uint8)
    g = (np.sin(yy * 1.3 + 1) * 127 + 128).astype(np.uint8)
    bl = (np.sin(xx + yy) * 127 + 128).astype(np.uint8)
    imgs["blobs"] = Image.fromarray(np.stack([r, g, bl], -1), "RGB")
    return imgs


import onnxruntime as ort

def ort_run(path, patches, pos, mask):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"patches": patches.numpy(), "pos_embed": pos.numpy(),
                          "mask": mask.numpy()})
    return float(out[0][0][0]), [float(x) for x in out[1][0]]


imgs = make_test_images()
fixtures = {}
fp32 = os.path.join(OUT, "fgaesq_fp32.onnx")
fp16 = os.path.join(OUT, "fgaesq_fp16.onnx")
pre = {n: preprocess_small(im) for n, im in imgs.items()}

print("== fp32 vs fp16 ==", flush=True)
for n in imgs:
    patches, pos, mask, grid = pre[n]
    s32, p32 = ort_run(fp32, patches, pos, mask)
    s16, _ = ort_run(fp16, patches, pos, mask)
    print(f"  [{n}] grid={grid} fp32={s32:.6f} fp16={s16:.6f} diff={abs(s32-s16):.2e}")
    fixtures[n] = {"grid": list(grid), "score_fp32": s32, "score_fp16": s16, "probs_fp32": p32}

print("== int8 dynamic ==", flush=True)
try:
    from onnxruntime.quantization import quantize_dynamic, QuantType
    int8 = os.path.join(OUT, "fgaesq_int8.onnx")
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8)
    print("saved", int8, f"{os.path.getsize(int8)/1e6:.1f} MB")
    for n in imgs:
        patches, pos, mask, grid = pre[n]
        s8, _ = ort_run(int8, patches, pos, mask)
        print(f"  [{n}] fp32={fixtures[n]['score_fp32']:.6f} int8={s8:.6f} "
              f"diff={abs(fixtures[n]['score_fp32']-s8):.2e}")
        fixtures[n]["score_int8"] = s8
except Exception as e:
    print("int8 failed:", type(e).__name__, e)

print("== dumping assets ==", flush=True)
pe = model.clip_model.visual.positional_embedding.detach().float().numpy()
pe.astype(np.float32).tofile(os.path.join(OUT, "clip_pos_embed_197x768.f32"))
patches, pos, mask, grid = pre["gradient"]
np.save(os.path.join(OUT, "fixture_gradient_patches.npy"), patches.numpy())
np.save(os.path.join(OUT, "fixture_gradient_pos.npy"), pos.numpy())
np.save(os.path.join(OUT, "fixture_gradient_mask.npy"), mask.numpy())
for n, im in imgs.items():
    im.save(os.path.join(OUT, f"fixture_{n}.png"))
with open(os.path.join(OUT, "fixtures.json"), "w") as f:
    json.dump(fixtures, f, indent=2)
print(json.dumps(fixtures, indent=2))
print("DONE")
