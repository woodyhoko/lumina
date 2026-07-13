"""
Export FGAesQ (CVPR 2026) to ONNX for in-browser inference.

Pipeline:
  1. Load official FGAesQ weights into the official architecture.
  2. Build a clean, traceable ExportWrapper that reproduces model.forward exactly.
  3. Verify wrapper == original on real preprocessed inputs (official DiffToken).
  4. Export ONNX fp32 -> verify with onnxruntime -> convert fp16 -> verify.
  5. Dump CLIP positional-embedding table (197x768 fp32) for JS-side interpolation.
  6. Dump parity fixtures (preprocessed tensors + expected outputs) so the JS
     preprocessing can be validated bit-for-bit later.
"""
import os, sys, json, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "FG-IAA", "FGAesQ_Inference")
sys.path.insert(0, REPO)
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

from utils.FGAesQ import FGAesQ  # noqa: E402

SEQ = 512  # hidden_size = max_seq_len_from_original_res + 1
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# ---------------------------------------------------------------- load model
print("== loading FGAesQ ==", flush=True)
model = FGAesQ(pretrained_path=None)
sd = torch.load(os.path.join(HERE, "FGAesQ.pt"), map_location="cpu", weights_only=False)
if not isinstance(sd, dict):
    sd = sd.state_dict()
missing, unexpected = model.load_state_dict(sd, strict=False)
print(f"missing keys: {len(missing)} unexpected: {len(unexpected)}")
for k in list(missing)[:12]:
    print("  missing:", k)
for k in list(unexpected)[:12]:
    print("  unexpected:", k)
model.eval()

# ------------------------------------------------------------- export wrapper
class ExportWrapper(nn.Module):
    """Traceable re-implementation of FGAesQ.forward (batch=1, fixed 512 tokens).

    Inputs:
      patches   (1, 512, 3, 16, 16) float32  [index 0 is a zero placeholder]
      pos_embed (1, 512, 768)       float32  [index 0 is the class pos embed]
      mask      (1, 512)            int64    [0 coarse / 1 fine / 9 padding]
    Outputs:
      score      (1, 1)   weighted mean of the 10-bin distribution (1..10)
      dist_probs (1, 10)  softmax distribution over score bins
    """

    def __init__(self, m: FGAesQ):
        super().__init__()
        v = m.clip_model.visual
        self.conv1 = v.conv1
        self.class_embedding = nn.Parameter(v.class_embedding.data.clone())
        self.ln_pre = v.ln_pre
        self.transformer = v.transformer
        self.ln_post = v.ln_post
        self.proj = nn.Parameter(v.proj.data.clone())
        self.scale_embedding = nn.Parameter(m.scale_embedding.data.clone())
        self.mask_token = nn.Parameter(m.mask_token.data.clone())
        self.iqa_head = m.iqa_head

    def forward(self, patches, pos_embed, mask):
        b = patches.shape[0]
        actual = patches[:, 1:]                                  # (1,511,3,16,16)
        n = actual.shape[1]
        x = self.conv1(actual.reshape(-1, 3, 16, 16))            # (511,768,1,1)
        emb = x.reshape(b, n, 768)

        pad = (mask == 9)
        scale_idx = torch.where(pad, torch.zeros_like(mask), mask)  # 9 -> 0
        padf = pad[:, 1:].unsqueeze(-1).to(emb.dtype)
        emb = emb * (1.0 - padf) + self.mask_token * padf

        se = self.scale_embedding[0]                             # (2,768)
        emb = emb + se[scale_idx[:, 1:]]

        cls = self.class_embedding.to(emb.dtype).expand(b, 1, -1)
        tokens = torch.cat((cls, emb), dim=1)                    # (1,512,768)

        x = tokens + pos_embed
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        feats = self.ln_post(x[:, 0, :]) @ self.proj             # (1,512)

        logits = self.iqa_head(feats)                            # (1,10)
        probs = F.softmax(logits, dim=1)
        w = torch.arange(1, 11, dtype=probs.dtype, device=probs.device)
        score = torch.sum(probs * w.unsqueeze(0), dim=1, keepdim=True)
        return score, probs


wrapper = ExportWrapper(model).eval()

# ------------------------------------------------- reference preprocessing
def interpolate_pos_embed(pos_embed_197, rows, cols, offset=0.1):
    """Official interpolate_positional_embedding for a (rows, cols) patch grid."""
    class_pe = pos_embed_197[:, 0]
    patch_pe = pos_embed_197[:, 1:]
    N = patch_pe.shape[1]
    s = int(math.sqrt(N))
    sx = float(rows + offset) / s
    sy = float(cols + offset) / s
    g = patch_pe.reshape(1, s, s, 768).permute(0, 3, 1, 2)
    g = F.interpolate(g, scale_factor=(sx, sy), mode="bicubic", align_corners=False)
    assert g.shape[-2] == rows and g.shape[-1] == cols
    g = g.permute(0, 2, 3, 1).reshape(1, -1, 768)
    return torch.cat((class_pe.unsqueeze(0).unsqueeze(0).squeeze(0), g), dim=1) \
        if False else (g, class_pe)


def preprocess_small(img: Image.Image, max_patches=505):
    """Deterministic small-image path (the official process_small_image),
    with an aspect-preserving downscale so the grid always fits 512 tokens."""
    img = img.convert("RGB")
    w, h = img.size
    gw, gh = math.ceil(w / 16), math.ceil(h / 16)
    if gw * gh > max_patches:
        sc = math.sqrt(max_patches / (gw * gh))
        w2, h2 = max(16, int(w * sc)), max(16, int(h * sc))
        while math.ceil(w2 / 16) * math.ceil(h2 / 16) > max_patches:
            if w2 >= h2:
                w2 -= 16
            else:
                h2 -= 16
        img = img.resize((w2, h2), Image.Resampling.LANCZOS)
        w, h = img.size

    t = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(CLIP_MEAN).view(3, 1, 1)
    std = torch.tensor(CLIP_STD).view(3, 1, 1)
    t = (t - mean) / std

    ph = (16 - h % 16) % 16
    pw = (16 - w % 16) % 16
    t = F.pad(t, (0, pw, 0, ph))                    # zero pad right/bottom
    H, W = t.shape[1], t.shape[2]
    rows, cols = H // 16, W // 16
    n = rows * cols
    assert n + 1 <= SEQ

    p = t.reshape(3, rows, 16, cols, 16).permute(1, 3, 0, 2, 4).reshape(n, 3, 16, 16)
    patches = torch.zeros(SEQ, 3, 16, 16)
    patches[1:n + 1] = p

    pe197 = model.clip_model.visual.positional_embedding.detach().float().unsqueeze(0)
    grid, class_pe = interpolate_pos_embed(pe197, rows, cols)
    pos = torch.zeros(SEQ, 768)
    pos[0] = class_pe[0]
    pos[1:n + 1] = grid[0]

    mask = torch.zeros(SEQ, dtype=torch.int64)
    mask[n + 1:] = 9
    return patches.unsqueeze(0), pos.unsqueeze(0), mask.unsqueeze(0), (rows, cols)


# --------------------------------------------------------------- test images
def make_test_images():
    rng = np.random.default_rng(42)
    imgs = {}
    # smooth gradient "sky" with a dark subject block
    a = np.zeros((600, 900, 3), np.uint8)
    for y in range(600):
        a[y, :] = (30 + y * 0.25, 60 + y * 0.2, 120 + y * 0.15)
    a[380:560, 560:760] = (40, 32, 28)
    imgs["gradient"] = Image.fromarray(a)
    # noise
    imgs["noise"] = Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), "RGB")
    # flat grey
    imgs["flat"] = Image.fromarray(np.full((512, 768, 3), 128, np.uint8), "RGB")
    # colourful blobs, soft
    xx, yy = np.meshgrid(np.linspace(0, 6, 800), np.linspace(0, 4, 500))
    r = (np.sin(xx) * 127 + 128).astype(np.uint8)
    g = (np.sin(yy * 1.3 + 1) * 127 + 128).astype(np.uint8)
    bl = (np.sin(xx + yy) * 127 + 128).astype(np.uint8)
    imgs["blobs"] = Image.fromarray(np.stack([r, g, bl], -1), "RGB")
    return imgs


# ----------------------------------------- parity: wrapper vs original model
print("== parity: wrapper vs original ==", flush=True)
imgs = make_test_images()
with torch.no_grad():
    for name, im in imgs.items():
        patches, pos, mask, grid = preprocess_small(im)
        # original forward mutates mask in place -> clone; needs float mask for np.take? try int
        m2 = mask.clone()
        try:
            ref = model(patches.clone(), pos.clone(), m2)
            ref_score = float(ref.item())
        except Exception as e:
            print(f"  [{name}] original forward failed ({type(e).__name__}: {e}); retry float mask")
            m2 = mask.clone().float()
            ref = model(patches.clone(), pos.clone(), m2)
            ref_score = float(ref.item())
        s, pr = wrapper(patches, pos, mask.clone())
        print(f"  [{name}] grid={grid} original={ref_score:.6f} wrapper={float(s):.6f} "
              f"diff={abs(ref_score - float(s)):.2e}")
        assert abs(ref_score - float(s)) < 1e-4, "wrapper mismatch"

# ---------------------------------------------------------------- ONNX export
print("== exporting ONNX fp32 ==", flush=True)
patches, pos, mask, _ = preprocess_small(imgs["gradient"])
onnx_fp32 = os.path.join(OUT, "fgaesq_fp32.onnx")
torch.onnx.export(
    wrapper, (patches, pos, mask), onnx_fp32,
    input_names=["patches", "pos_embed", "mask"],
    output_names=["score", "dist_probs"],
    opset_version=17, dynamo=False,
)
print("saved", onnx_fp32, f"{os.path.getsize(onnx_fp32)/1e6:.1f} MB")

import onnxruntime as ort  # noqa: E402

def ort_score(path, patches, pos, mask, fp16=False):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    feed = {
        "patches": patches.numpy().astype(np.float16 if fp16 else np.float32),
        "pos_embed": pos.numpy().astype(np.float16 if fp16 else np.float32),
        "mask": mask.numpy(),
    }
    out = sess.run(None, feed)
    return float(out[0][0][0]), out[1][0]

print("== verifying ONNX fp32 ==", flush=True)
fixtures = {}
with torch.no_grad():
    for name, im in imgs.items():
        patches, pos, mask, grid = preprocess_small(im)
        s_t, p_t = wrapper(patches, pos, mask.clone())
        s_o, p_o = ort_score(onnx_fp32, patches, pos, mask)
        print(f"  [{name}] torch={float(s_t):.6f} onnx={s_o:.6f} diff={abs(float(s_t)-s_o):.2e}")
        assert abs(float(s_t) - s_o) < 5e-4
        fixtures[name] = {"grid": grid, "score_fp32": s_o,
                          "probs_fp32": [float(x) for x in p_o]}

# ------------------------------------------------------------------- fp16
print("== converting fp16 ==", flush=True)
import onnx  # noqa: E402
from onnxconverter_common import float16  # noqa: E402
m32 = onnx.load(onnx_fp32)
m16 = float16.convert_float_to_float16(m32, keep_io_types=True)
onnx_fp16 = os.path.join(OUT, "fgaesq_fp16.onnx")
onnx.save(m16, onnx_fp16)
print("saved", onnx_fp16, f"{os.path.getsize(onnx_fp16)/1e6:.1f} MB")

print("== verifying ONNX fp16 (io fp32) ==", flush=True)
for name, im in imgs.items():
    patches, pos, mask, grid = preprocess_small(im)
    s16, p16 = ort_score(onnx_fp16, patches, pos, mask)
    d = abs(fixtures[name]["score_fp32"] - s16)
    print(f"  [{name}] fp32={fixtures[name]['score_fp32']:.6f} fp16={s16:.6f} diff={d:.2e}")
    fixtures[name]["score_fp16"] = s16

# ------------------------------------------------------------- int8 dynamic
print("== quantizing int8 (dynamic) ==", flush=True)
try:
    from onnxruntime.quantization import quantize_dynamic, QuantType
    onnx_int8 = os.path.join(OUT, "fgaesq_int8.onnx")
    quantize_dynamic(onnx_fp32, onnx_int8, weight_type=QuantType.QInt8)
    print("saved", onnx_int8, f"{os.path.getsize(onnx_int8)/1e6:.1f} MB")
    for name, im in imgs.items():
        patches, pos, mask, grid = preprocess_small(im)
        s8, p8 = ort_score(onnx_int8, patches, pos, mask)
        d = abs(fixtures[name]["score_fp32"] - s8)
        print(f"  [{name}] fp32={fixtures[name]['score_fp32']:.6f} int8={s8:.6f} diff={d:.2e}")
        fixtures[name]["score_int8"] = s8
except Exception as e:
    print("int8 quantization failed:", e)

# ------------------------------------------- assets for the JS implementation
print("== dumping JS assets ==", flush=True)
pe = model.clip_model.visual.positional_embedding.detach().float().numpy()  # (197,768)
pe.astype(np.float32).tofile(os.path.join(OUT, "clip_pos_embed_197x768.f32"))
print("pos embed table:", pe.shape, "->", os.path.join(OUT, "clip_pos_embed_197x768.f32"))

# fixture with full input tensors for ONE image so JS preprocessing can be
# validated end-to-end (kept small: gradient image only)
patches, pos, mask, grid = preprocess_small(imgs["gradient"])
np.save(os.path.join(OUT, "fixture_gradient_patches.npy"), patches.numpy())
np.save(os.path.join(OUT, "fixture_gradient_pos.npy"), pos.numpy())
np.save(os.path.join(OUT, "fixture_gradient_mask.npy"), mask.numpy())
imgs["gradient"].save(os.path.join(OUT, "fixture_gradient.png"))
imgs["noise"].save(os.path.join(OUT, "fixture_noise.png"))
imgs["flat"].save(os.path.join(OUT, "fixture_flat.png"))
imgs["blobs"].save(os.path.join(OUT, "fixture_blobs.png"))
with open(os.path.join(OUT, "fixtures.json"), "w") as f:
    json.dump(fixtures, f, indent=2)
print(json.dumps(fixtures, indent=2))
print("DONE")
