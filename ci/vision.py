"""damage-vision: synthetic vehicle photos with pixel labels, and numpy-only inference for the trained network.

The pictures are drawn, not photographed: a stylised front half of a car (bumper, fender, door, hood, headlight) with
random colour, position, lighting, shadows and reflections, and zero to three dents or scratches. That gives exact
part and damage masks for training and scoring. A model trained on drawings says nothing about real photos.

Training needs PyTorch (`python -m ci.train_vision`); serving does not. The weights are a plain .npz and the forward
pass below is ~30 lines of numpy, so the API image stays small.
"""
import io
import pathlib

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageDraw, ImageFilter

VERSION = "damage-unet-1.0.0"
SIZE = 96
PARTS = ["background", "bumper", "fender", "door", "hood", "headlight"]
WEIGHTS = pathlib.Path(__file__).with_name("vision_weights.npz")
LOW_CONFIDENCE = 0.75
MIN_PIXELS = 12          # smaller patches are not reported as a finding
_w = None


def _blob(rng, cx, cy, r, n=9):
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    rad = r * rng.uniform(0.55, 1.0, n)
    return [(cx + a * np.cos(t), cy + a * np.sin(t)) for t, a in zip(ang, rad)]


def synth(rng, damage_on=None, n_damage=None):
    """-> (image uint8 HxWx3, part map uint8 HxW, damage mask bool HxW, truth). Drawn at 3x and reduced for smooth edges."""
    k = 3
    s = SIZE * k
    sc, dx, dy = rng.uniform(0.86, 1.1), rng.uniform(-7, 7) * k, rng.uniform(-6, 6) * k
    P = lambda pts: [((x * sc) * s + dx + (1 - sc) * s / 2, (y * sc) * s + dy + (1 - sc) * s / 2) for x, y in pts]      # noqa: E731
    shapes = {4: P([(0.10, 0.44), (0.46, 0.36), (0.56, 0.44), (0.56, 0.50), (0.10, 0.52)]),            # hood
              2: P([(0.10, 0.52), (0.56, 0.50), (0.56, 0.74), (0.44, 0.74), (0.40, 0.62), (0.26, 0.62), (0.22, 0.74), (0.12, 0.74)]),   # fender, with the wheel arch cut out
              3: P([(0.58, 0.30), (0.96, 0.30), (0.96, 0.76), (0.58, 0.76)]),                         # door
              1: P([(0.04, 0.74), (0.24, 0.74), (0.24, 0.86), (0.04, 0.86)]),                         # bumper
              5: P([(0.06, 0.55), (0.17, 0.54), (0.17, 0.62), (0.06, 0.63)])}                         # headlight
    body = tuple(int(v) for v in rng.integers(40, 215, 3))
    bg0, bg1 = rng.integers(90, 200), rng.integers(60, 170)
    img = Image.fromarray(np.repeat(np.linspace(bg0, bg1, s)[:, None, None], s, axis=1).repeat(3, axis=2).astype(np.uint8))
    d = ImageDraw.Draw(img)
    parts = Image.new("L", (s, s), 0)
    pd = ImageDraw.Draw(parts)
    for cls in (3, 4, 2, 1, 5):
        shade = rng.uniform(0.85, 1.12)
        col = (235, 235, 215) if cls == 5 else (60, 60, 64) if cls == 1 and rng.random() < 0.5 else tuple(int(min(255, v * shade)) for v in body)
        d.polygon(shapes[cls], fill=col, outline=tuple(int(v * 0.55) for v in col))
        pd.polygon(shapes[cls], fill=cls)
    wx, wy, wr = P([(0.33, 0.76)])[0] + (0.105 * sc * s,)
    d.ellipse([wx - wr, wy - wr, wx + wr, wy + wr], fill=(25, 25, 28))
    pd.ellipse([wx - wr, wy - wr, wx + wr, wy + wr], fill=0)
    d.ellipse([wx - wr * 0.5, wy - wr * 0.5, wx + wr * 0.5, wy + wr * 0.5], fill=(150, 150, 155))
    part_big = np.array(parts)
    dmg = Image.new("L", (s, s), 0)
    dd = ImageDraw.Draw(dmg)
    truth = []
    targets = damage_on if damage_on is not None else list(rng.choice([1, 2, 3, 4], int(n_damage if n_damage is not None else rng.choice([0, 1, 1, 2, 2, 3])), replace=False))
    for cls in targets:
        ys, xs = np.nonzero(part_big == cls)
        i = rng.integers(len(xs))
        cx, cy = float(xs[i]), float(ys[i])
        if rng.random() < 0.6:                                  # dent: an irregular dark patch with a lighter rim
            r = rng.uniform(0.045, 0.11) * s
            poly = _blob(rng, cx, cy, r)
            d.polygon(poly, fill=tuple(int(v * rng.uniform(0.35, 0.6)) for v in body), outline=tuple(int(min(255, v * 1.3 + 25)) for v in body))
            dd.polygon(poly, fill=255)
            kind = "dent"
        else:                                                   # scratch: a thin bright jagged line
            n, L = int(rng.integers(3, 6)), rng.uniform(0.12, 0.26) * s
            t = rng.uniform(0, np.pi)
            pts = [(cx + (j / (n - 1) - 0.5) * L * np.cos(t) + rng.normal(0, 0.012 * s), cy + (j / (n - 1) - 0.5) * L * np.sin(t) + rng.normal(0, 0.012 * s)) for j in range(n)]
            wdt = int(rng.integers(4, 8))
            d.line(pts, fill=(225, 225, 220), width=wdt)
            dd.line(pts, fill=255, width=wdt + 2)
            kind = "scratch"
        truth.append({"part": PARTS[cls], "type": kind})
    for _ in range(int(rng.integers(0, 3))):                    # distractors that are not damage: soft shadows and reflections
        cx, cy, r = rng.uniform(0.1, 0.9) * s, rng.uniform(0.3, 0.8) * s, rng.uniform(0.05, 0.12) * s
        ov = Image.new("L", (s, s), 0)
        ImageDraw.Draw(ov).ellipse([cx - r * 1.6, cy - r * 0.6, cx + r * 1.6, cy + r * 0.6], fill=int(rng.integers(40, 80)))
        ov = ov.filter(ImageFilter.GaussianBlur(r * 0.5))
        tint = Image.new("RGB", (s, s), (255, 255, 255) if rng.random() < 0.5 else (0, 0, 0))
        img = Image.composite(tint, img, ov)
    dmg_big = (np.array(dmg) > 0) & (part_big > 0)
    small = img.resize((SIZE, SIZE), Image.LANCZOS)
    arr = np.clip(np.array(small).astype(np.float32) + rng.normal(0, 4, (SIZE, SIZE, 3)), 0, 255).astype(np.uint8)
    part_small = part_big.reshape(SIZE, k, SIZE, k)[:, k // 2, :, k // 2]
    dmg_small = dmg_big.reshape(SIZE, k, SIZE, k).mean(axis=(1, 3)) > 0.5
    for tr in truth:
        cls = PARTS.index(tr["part"])
        tr["severity"] = float((dmg_small & (part_small == cls)).sum() / max(1, (part_small == cls).sum()))
    return arr, part_small, dmg_small, truth


def png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG", optimize=True)
    return buf.getvalue()


def decode(data, max_bytes=2_000_000):
    """Validate an upload and return it as a 96x96 RGB array. Only PNG and JPEG are accepted, by content, not by name."""
    if len(data) > max_bytes:
        raise ValueError("image larger than 2 MB")
    if not (data[:8] == b"\x89PNG\r\n\x1a\n" or data[:3] == b"\xff\xd8\xff"):
        raise ValueError("not a PNG or JPEG image")
    try:
        Image.open(io.BytesIO(data)).verify()
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        raise ValueError(f"image could not be decoded: {e}") from e
    if max(img.size) > 4096:
        raise ValueError("image dimensions too large")
    return np.array(img.resize((SIZE, SIZE), Image.LANCZOS))


# ---------------------------------------------------------------- numpy forward pass

def _conv(x, w, b):
    """3x3 convolution, padding 1. x: (C, H, W); w: (O, C, 3, 3)."""
    win = sliding_window_view(np.pad(x, ((0, 0), (1, 1), (1, 1))), (3, 3), axis=(1, 2))        # (C, H, W, 3, 3)
    return np.einsum("chwij,ocij->ohw", win, w, optimize=True) + b[:, None, None]


def _block(x, w, name):
    for i in (0, 1):
        x = np.maximum(_conv(x, w[f"{name}.{i}.weight"], w[f"{name}.{i}.bias"]), 0)
    return x


def _pool(x):
    c, h, wd = x.shape
    return x.reshape(c, h // 2, 2, wd // 2, 2).max(axis=(2, 4))


def _up(x):
    return x.repeat(2, axis=1).repeat(2, axis=2)


def weights():
    global _w
    if _w is None:
        _w = dict(np.load(WEIGHTS))
    return _w


def forward(img, w=None):
    """-> (part probabilities (6, H, W), damage probability (H, W)) for one uint8 RGB image."""
    w = w or weights()
    x = img.astype(np.float32).transpose(2, 0, 1) / 255.0
    e1 = _block(x, w, "e1")
    e2 = _block(_pool(e1), w, "e2")
    m = _block(_pool(e2), w, "mid")
    d2 = _block(np.concatenate([_up(m), e2]), w, "d2")
    d1 = _block(np.concatenate([_up(d2), e1]), w, "d1")
    out = np.einsum("chw,oc->ohw", d1, w["head.weight"][:, :, 0, 0]) + w["head.bias"][:, None, None]
    parts = np.exp(out[:6] - out[:6].max(axis=0))
    return parts / parts.sum(axis=0), 1 / (1 + np.exp(-out[6]))


def findings(img, w=None, threshold=0.5, min_pixels=MIN_PIXELS):
    """One finding per damaged part: severity (share of the part's area), bounding box, confidence, damage type, and the mask."""
    part_p, dmg_p = forward(img, w)
    part = part_p.argmax(axis=0)
    mask = dmg_p > threshold
    out = []
    for cls in range(1, len(PARTS)):
        m = mask & (part == cls)
        if m.sum() < min_pixels:
            continue
        ys, xs = np.nonzero(m)
        cov = np.cov(np.vstack([xs, ys])) if len(xs) > 2 else np.eye(2)
        ev = np.sort(np.linalg.eigvalsh(cov))
        out.append({"object_class": PARTS[cls], "damage_type": "scratch" if ev[1] > 6 * max(ev[0], 0.3) else "dent",
                    "severity": round(float(m.sum() / max(1, (part == cls).sum())), 4), "confidence": round(float(dmg_p[m].mean()), 3),
                    "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], "pixels": int(m.sum()), "mask": m})
    return out, part, dmg_p
