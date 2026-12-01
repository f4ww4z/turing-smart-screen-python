#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Render the seamless looping animated background of the custom face (dark navy background + flame ring +
# sparkles, no UI) and encode it for the rev C screen's built-in video player.
#
# The video is 480x480, 30 fps, 240 frames (8 s). The ring uses integer wave cycles per loop and the sparkles are
# periodic over the loop, so the seam is invisible. The file is pre-rotated with ffmpeg because the device plays
# videos in its native orientation:
#   DISPLAY_REVERSE: true  -> transpose=1 (90 deg clockwise; confirmed upright on the device)
#   DISPLAY_REVERSE: false -> transpose=2 (90 deg counter-clockwise = the above + 180 deg; derived, not verified)
#
# Usage:
#   .venv/bin/python custom/make_face_video.py [--reverse|--no-reverse] [--out FILE] [--rebuild]
# Default output: custom/cache/face_v<N>_<rev|norev>.mp4 (git-ignored); orientation defaults to config.yaml.

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from custom.assets import CACHE_DIR, CENTER, SIZE, build_background, iter_ring_frames

FPS = 30
LOOP_FRAMES = 240
VIDEO_VERSION = 1
N_SPARKLES = 40
CRF = 25  # the device storage under /root/video/ holds only ~1.2 MB: bigger uploads are silently truncated


class LoopSparkles:
    """Deterministic twinkling particles that repeat exactly every loop. Sparkle i twinkles m_i times per loop
    (period = loop / m_i) and takes a new, precomputed position on each twinkle."""

    def __init__(self, n=N_SPARKLES, seed=5):
        rng = np.random.default_rng(seed)
        self.m = rng.integers(2, 6, n)  # twinkles per loop -> period 1.6 .. 4 s
        self.phase = rng.uniform(0, 1, n)
        self.peak = rng.uniform(0.35, 0.8, n)
        self.pos = []
        for m in self.m:
            r = np.sqrt(rng.uniform(0.02, 1.0, m)) * 205
            a = rng.uniform(0, 2 * np.pi, m)
            xs = (CENTER + r * np.cos(a)).astype(int)
            ys = (CENTER + r * np.sin(a)).astype(int)
            self.pos.append(list(zip(xs.tolist(), ys.tolist())))
        yy, xx = np.mgrid[-3:4, -3:4]
        d2 = xx ** 2 + yy ** 2
        self.sprite = np.clip(np.exp(-d2 / 3.5) * 0.35 + (d2 <= 1) * 1.0, 0, 1).astype(np.float32)
        self.color = np.array([150, 205, 255], np.float32)

    def draw(self, frame: np.ndarray, f: int):
        """Add sparkles for loop frame f (0..LOOP_FRAMES-1) to an int16 HxWx3 frame."""
        for i in range(len(self.m)):
            u = f / LOOP_FRAMES * self.m[i] + self.phase[i]
            cyc = int(u)
            ph = u - cyc
            b = np.sin(np.pi * ph) ** 2 * self.peak[i]
            if b < 0.02:
                continue
            x, y = self.pos[i][cyc % self.m[i]]
            frame[y - 3:y + 4, x - 3:x + 4] += (self.sprite[..., None] * self.color * b).astype(np.int16)


def iter_loop_frames():
    """Yield the LOOP_FRAMES upright RGB uint8 frames of the background loop."""
    bg = build_background().astype(np.int16)
    sparkles = LoopSparkles()
    for f, ring in enumerate(iter_ring_frames(LOOP_FRAMES, lively=True)):
        frame = np.minimum(bg + ring, 255).astype(np.int16)  # ring is additive
        sparkles.draw(frame, f)
        yield np.clip(frame, 0, 255).astype(np.uint8)


def rotation_filter(reverse: bool) -> str:
    return "transpose=1" if reverse else "transpose=2"


def cache_path(reverse: bool) -> Path:
    return CACHE_DIR / f"face_v{VIDEO_VERSION}_{'rev' if reverse else 'norev'}.mp4"


def encode(frames, out: Path, reverse: bool, rotate: bool = True, fps: int = FPS):
    """Pipe upright RGB frames into ffmpeg (libx264, yuv420p, +faststart)."""
    vf = (rotation_filter(reverse) + "," if rotate else "") + "format=yuv420p"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{SIZE}x{SIZE}", "-r", str(fps), "-i", "-", "-vf", vf, "-c:v", "libx264", "-profile:v", "main",
           "-pix_fmt", "yuv420p", "-crf", str(CRF), "-preset", "slow", "-g", str(fps), "-an",
           "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for fr in frames:
            p.stdin.write(np.ascontiguousarray(fr).tobytes())
    finally:
        p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed")


def ensure_video(reverse: bool, rebuild: bool = False, out: Path = None) -> Path:
    """Return the path of the encoded loop, building it if it does not exist yet."""
    out = Path(out) if out else cache_path(reverse)
    if rebuild or not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.mp4")
        encode(iter_loop_frames(), tmp, reverse)
        tmp.replace(out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--reverse", dest="reverse", action="store_true", default=None)
    g.add_argument("--no-reverse", dest="reverse", action="store_false")
    ap.add_argument("--out", help="output file (default: custom/cache/...)")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    reverse = args.reverse
    if reverse is None:
        from library import config
        reverse = bool(config.CONFIG_DATA["display"].get("DISPLAY_REVERSE", False))
    out = ensure_video(reverse, args.rebuild or bool(args.out), args.out)
    print(f"wrote {out} ({out.stat().st_size} bytes, reverse={reverse})")


if __name__ == "__main__":
    main()
