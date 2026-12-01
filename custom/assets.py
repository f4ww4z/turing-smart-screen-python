# SPDX-License-Identifier: GPL-3.0-or-later
#
# Procedural assets for the animated face: dark navy background and a seamless looping flame ring.
# Colours are sampled from res/themes/26/background.png (blue glowing ring on dark navy).
# Generated arrays are cached in custom/cache/ (git-ignored).

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = 480
CENTER = SIZE / 2
RING_FRAMES = 48
SS = 2  # supersampling for strand drawing

CACHE_DIR = Path(__file__).resolve().parent / "cache"
_CACHE_VERSION = 1

# (colour, base radius offset, line width at 1x) -- sampled from the theme 26 ring
STRANDS = [
    ((70, 190, 240), -2, 1.6),
    ((20, 130, 215), 6, 1.6),
    ((120, 215, 255), -10, 1.2),
    ((10, 90, 190), 12, 2.0),
    ((40, 160, 230), -6, 1.4),
    ((150, 225, 255), 2, 1.0),
    ((15, 110, 200), -14, 1.8),
]
R0 = 214.0


def build_background() -> np.ndarray:
    """Dark navy radial gradient with a faint, static dot texture. Returns HxWx3 uint8."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    d = np.hypot(xx - CENTER + 0.5, yy - CENTER + 0.5) / (SIZE / 2)
    t = np.clip(d, 0, 1.2)
    centre = np.array([12, 18, 62], np.float32)
    edge = np.array([6, 7, 34], np.float32)
    bg = centre + (edge - centre) * (t[..., None] ** 1.5)
    bg[d > 1.0] = edge

    rng = np.random.default_rng(26)
    n = 900
    ang = rng.uniform(0, 2 * np.pi, n)
    rad = np.sqrt(rng.uniform(0, 1, n)) * (R0 - 22)
    px = np.clip((CENTER + rad * np.cos(ang)).astype(int), 0, SIZE - 1)
    py = np.clip((CENTER + rad * np.sin(ang)).astype(int), 0, SIZE - 1)
    boost = rng.uniform(8, 26, n)[:, None] * np.array([0.35, 0.8, 1.0], np.float32)
    bg[py, px] += boost
    return np.clip(bg, 0, 255).astype(np.uint8)


def _strand_points(base, amps, ks, phis, ns, t, scale):
    th = np.linspace(0, 2 * np.pi, 720, endpoint=True)
    r = np.full_like(th, base)
    for a, k, ph, n in zip(amps, ks, phis, ns):
        r += a * np.sin(k * th + ph + 2 * np.pi * n * t / RING_FRAMES)
    c = CENTER * scale
    return [(c + rr * scale * np.cos(tt), c + rr * scale * np.sin(tt)) for rr, tt in zip(r, th)]


def build_ring_frames(n_frames: int = RING_FRAMES) -> np.ndarray:
    """Seamlessly looping flame ring, additive RGB. Returns n x H x W x 3 uint8."""
    rng = np.random.default_rng(7)
    params = []
    for _color, off, _w in STRANDS:
        ks = rng.choice([2, 3, 4, 5, 6, 7], size=3, replace=False)
        amps = [rng.uniform(3.0, 8.0) / (1 + 0.12 * k) for k in ks]
        phis = rng.uniform(0, 2 * np.pi, 3)
        ns = [int(rng.choice([-3, -2, -1, 1, 2, 3])) for _ in ks]  # integer cycles per loop -> seamless
        params.append((R0 + off, amps, ks, phis, ns))

    frames = np.empty((n_frames, SIZE, SIZE, 3), np.uint8)
    for f in range(n_frames):
        layer = Image.new("RGB", (SIZE * SS, SIZE * SS), (0, 0, 0))
        draw = ImageDraw.Draw(layer)
        for (color, _off, w), (base, amps, ks, phis, ns) in zip(STRANDS, params):
            pts = _strand_points(base, amps, ks, phis, ns, f, SS)
            draw.line(pts, fill=color, width=max(1, round(w * SS)), joint="curve")
        sharp = layer.resize((SIZE, SIZE), Image.LANCZOS)
        glow = sharp.filter(ImageFilter.GaussianBlur(5))
        wide = sharp.filter(ImageFilter.GaussianBlur(1.0))
        out = (np.asarray(sharp, np.float32) * 0.85 + np.asarray(wide, np.float32) * 0.5
               + np.asarray(glow, np.float32) * 2.2)
        frames[f] = np.clip(out, 0, 255).astype(np.uint8)
    return frames


def load_assets(rebuild: bool = False):
    """Return (background HxWx3, ring frames NxHxWx3), building and caching them on first use."""
    CACHE_DIR.mkdir(exist_ok=True)
    bg_path = CACHE_DIR / f"background_v{_CACHE_VERSION}.npy"
    ring_path = CACHE_DIR / f"ring_v{_CACHE_VERSION}.npy"
    if rebuild or not bg_path.exists():
        np.save(bg_path, build_background())
    if rebuild or not ring_path.exists():
        np.save(ring_path, build_ring_frames())
    return np.load(bg_path), np.load(ring_path)


if __name__ == "__main__":
    bg, ring = load_assets(rebuild="--rebuild" in sys.argv)
    print("background", bg.shape, bg.dtype, "ring", ring.shape, ring.dtype)
