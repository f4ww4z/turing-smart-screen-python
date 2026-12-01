#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Animated custom face for the rev C 2.1" round screen (look based on theme 26):
# animated blue flame ring, faint twinkling sparkles, and three rows (CPU / GPU / RAM) with a scrolling bar history.
# Frames are drawn with numpy/PIL and pushed with the project's LcdCommRevC driver (diff-based partial updates).
#
# Usage:
#   .venv/bin/python custom/animated_face.py                   # run on the screen (config.yaml settings)
#   .venv/bin/python custom/animated_face.py --preview out.gif # render 3 s with fake load, screen untouched

import argparse
import signal
import sys
import threading
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from custom.assets import RING_FRAMES, SIZE, load_assets

ROOT = Path(__file__).resolve().parent.parent
FONT_BOLD = str(ROOT / "res/fonts/jetbrains-mono/JetBrainsMono-Bold.ttf")
FONT_REG = str(ROOT / "res/fonts/jetbrains-mono/JetBrainsMono-Medium.ttf")

SAMPLE_PERIOD = 0.5  # seconds between sensor samples (= one new bar)
N_BARS = 26
BAR_W, BAR_GAP, BAR_H = 5, 2, 48
ROWS = [("CPU", 160), ("GPU", 240), ("RAM", 320)]  # label, centre y
LABEL_X = 80
BARS_X = 140  # left edge of the bar strip
PCT_RIGHT = 404  # right edge of the percentage text
N_SPARKLES = 40
UI_BOX = (60, 120, 420, 360)  # x0, y0, x1, y1 of the area the UI layer can touch


class Sparkles:
    """Faint twinkling particles: sine twinkle, random phase/period, respawn elsewhere when faded out."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.n = N_SPARKLES
        self.x = np.zeros(self.n, int)
        self.y = np.zeros(self.n, int)
        self.period = np.zeros(self.n)
        self.t0 = np.zeros(self.n)
        self.peak = np.zeros(self.n)
        for i in range(self.n):
            self._spawn(i, 0.0, initial=True)
        yy, xx = np.mgrid[-3:4, -3:4]
        d2 = xx ** 2 + yy ** 2
        halo = np.exp(-d2 / 3.5) * 0.35
        core = (d2 <= 1) * 1.0
        self.sprite = np.clip(halo + core, 0, 1).astype(np.float32)  # 7x7 (5 px halo + 1-2 px core)
        self.color = np.array([150, 205, 255], np.float32)

    def _spawn(self, i, t, initial=False):
        r = np.sqrt(self.rng.uniform(0.02, 1.0)) * 205
        a = self.rng.uniform(0, 2 * np.pi)
        self.x[i] = int(SIZE / 2 + r * np.cos(a))
        self.y[i] = int(SIZE / 2 + r * np.sin(a))
        self.period[i] = self.rng.uniform(1.5, 4.0)
        self.t0[i] = t - (self.rng.uniform(0, self.period[i]) if initial else 0)
        self.peak[i] = self.rng.uniform(0.35, 0.8)

    def draw(self, frame: np.ndarray, t: float):
        for i in range(self.n):
            ph = (t - self.t0[i]) / self.period[i]
            if ph >= 1.0:
                self._spawn(i, t)
                ph = 0.0
            b = np.sin(np.pi * ph) ** 2 * self.peak[i]
            if b < 0.02:
                continue
            x, y = self.x[i], self.y[i]
            patch = frame[y - 3:y + 4, x - 3:x + 4]
            patch += (self.sprite[..., None] * self.color * b).astype(np.int16)


class UiLayer:
    """Labels + bar history + percentages, rendered to a premultiplied RGBA region. Redrawn on each new sample."""

    def __init__(self):
        self.f_label = ImageFont.truetype(FONT_REG, 26)
        self.f_pct = ImageFont.truetype(FONT_BOLD, 30)
        self.x0, self.y0, self.x1, self.y1 = UI_BOX
        self.w, self.h = self.x1 - self.x0, self.y1 - self.y0
        self.alpha = np.zeros((self.h, self.w, 1), np.float32)
        self.pm = np.zeros((self.h, self.w, 3), np.float32)

    @staticmethod
    def _bar_color(v):
        lo = np.array([25, 160, 230], np.float32)
        hi = np.array([200, 245, 255], np.float32)
        return tuple(int(c) for c in lo + (hi - lo) * (v / 100.0) ** 1.5)

    def render(self, histories):
        bars = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        bd = ImageDraw.Draw(bars)
        text = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        td = ImageDraw.Draw(text)
        for (label, cy), hist in zip(ROWS, histories):
            cy -= self.y0
            td.text((LABEL_X - self.x0, cy), label, font=self.f_label, fill=(170, 200, 225, 255), anchor="lm")
            vals = list(hist)
            vals = [0.0] * (N_BARS - len(vals)) + vals  # newest on the right
            for k, v in enumerate(vals):
                x = BARS_X - self.x0 + k * (BAR_W + BAR_GAP)
                bh = max(2, round(BAR_H * min(max(v, 0), 100) / 100))
                bd.rectangle([x, cy + BAR_H // 2 - bh, x + BAR_W - 1, cy + BAR_H // 2],
                             fill=self._bar_color(v) + (255,))
            cur = vals[-1]
            td.text((PCT_RIGHT - self.x0, cy), f"{round(cur)}%", font=self.f_pct, fill=(235, 245, 255, 255),
                    anchor="rm")
        glow = bars.filter(ImageFilter.GaussianBlur(3))
        glow.putalpha(glow.getchannel("A").point(lambda a: int(a * 0.8)))
        out = Image.alpha_composite(glow, bars)
        out = Image.alpha_composite(out, text)
        arr = np.asarray(out, np.float32)
        self.alpha = arr[..., 3:4] / 255.0
        self.pm = arr[..., :3] * self.alpha

    def apply(self, frame: np.ndarray):
        reg = frame[self.y0:self.y1, self.x0:self.x1].astype(np.float32)
        frame[self.y0:self.y1, self.x0:self.x1] = np.clip(reg * (1 - self.alpha) + self.pm, 0, 255).astype(np.int16)


class Face:
    def __init__(self, seed=1):
        bg, ring = load_assets()
        # ring is additive: pre-merge with the background (saturating) once, so each frame is a plain copy
        self.base = np.minimum(bg[None].astype(np.int16) + ring, 255).astype(np.int16)
        self.sparkles = Sparkles(np.random.default_rng(seed))
        self.ui = UiLayer()
        self.ui_version = None

    def render(self, t: float, ring_idx: int, histories, version) -> np.ndarray:
        if version != self.ui_version:
            self.ui.render(histories)
            self.ui_version = version
        frame = self.base[ring_idx % RING_FRAMES].copy()
        self.sparkles.draw(frame, t)
        self.ui.apply(frame)
        return np.clip(frame, 0, 255).astype(np.uint8)


class Sampler(threading.Thread):
    """Samples CPU / GPU / RAM every SAMPLE_PERIOD seconds into fixed-length histories."""

    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.hist = [deque(maxlen=N_BARS) for _ in ROWS]
        self.version = 0
        self.stop_evt = threading.Event()
        try:
            import GPUtil
            self.gputil = GPUtil
        except Exception:
            self.gputil = None
        psutil.cpu_percent(interval=None)

    def _gpu(self):
        if self.gputil is None:
            return 0.0
        try:
            gpus = self.gputil.getGPUs()
            return float(np.mean([g.load for g in gpus])) * 100 if gpus else 0.0
        except Exception:
            return 0.0

    def run(self):
        nxt = time.monotonic()
        while not self.stop_evt.is_set():
            vals = (psutil.cpu_percent(interval=None), self._gpu(), psutil.virtual_memory().percent)
            with self.lock:
                for h, v in zip(self.hist, vals):
                    h.append(v)
                self.version += 1
            nxt += SAMPLE_PERIOD
            self.stop_evt.wait(max(0, nxt - time.monotonic()))

    def snapshot(self):
        with self.lock:
            return [list(h) for h in self.hist], self.version


def fake_histories(t: float):
    """Deterministic fake load for --preview: histories as of time t (sample every SAMPLE_PERIOD)."""
    n = int(t / SAMPLE_PERIOD) + 1
    out = []
    for r in range(3):
        vals = []
        for i in range(n - N_BARS, n):
            ts = i * SAMPLE_PERIOD - 12
            v = 50 + 35 * np.sin(ts * (0.5 + 0.23 * r) + r * 2) + 12 * np.sin(ts * 2.7 + r)
            vals.append(float(np.clip(v, 3, 100)))
        out.append(vals)
    return out, n


def preview(path: str, fps: int, seconds: float, ring_step: int, png: str = None):
    face = Face()
    frames = []
    for i in range(int(fps * seconds)):
        t = i / fps
        hist, ver = fake_histories(t)
        frames.append(Image.fromarray(face.render(t, i * ring_step, hist, ver)))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=False)
    print(f"wrote {path} ({len(frames)} frames)")
    if png:
        frames[len(frames) // 2].save(png)
        print(f"wrote {png}")


def run_screen(fps: int, ring_step: int):
    from library import config
    from library.lcd.lcd_comm import Orientation
    from library.lcd.lcd_comm_rev_c import LcdCommRevC
    from library.log import logger
    from custom.rev_c_push import diff_segments, reset_count, send_segments, to_native

    cfg = config.CONFIG_DATA
    disp = cfg["display"]
    reverse = disp.get("DISPLAY_REVERSE", False)
    # Orientation: the driver rotates upright frames itself for the chosen orientation (same as theme 26: portrait
    # + DISPLAY_REVERSE -> REVERSE_PORTRAIT). Partial updates are built here from the same rotation, so the frame
    # is rotated exactly once, by to_native(), and never by the face code.
    orientation = Orientation.REVERSE_PORTRAIT if reverse else Orientation.PORTRAIT

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    lcd = LcdCommRevC(com_port=cfg["config"]["COM_PORT"], display_width=SIZE, display_height=SIZE)
    if disp.get("RESET_ON_STARTUP", True):
        lcd.Reset()
    lcd.InitializeComm()
    lcd.ScreenOn()
    lcd.SetBrightness(disp["BRIGHTNESS"])
    lcd.SetOrientation(orientation)

    face = Face()
    sampler = Sampler()
    sampler.start()
    time.sleep(0.2)

    def make_frame(t, idx):
        hist, ver = sampler.snapshot()
        return face.render(t, idx, hist, ver)

    start = time.monotonic()
    frame = make_frame(0.0, 0)
    lcd.DisplayPILImage(Image.fromarray(frame))  # first frame: full push (also sets the diff reference)
    reset_count()
    prev = to_native(frame, orientation)

    period = 1.0 / fps
    next_tick = time.monotonic() + period
    n_sent = skipped = 0
    stats_t = time.monotonic()
    try:
        while not stop.is_set():
            now = time.monotonic()
            if now > next_tick + period:  # fell behind: skip frames instead of drifting
                missed = int((now - next_tick) / period)
                skipped += missed
                next_tick += missed * period
            wait = next_tick - time.monotonic()
            if wait > 0 and stop.wait(wait):
                break
            next_tick += period
            t = time.monotonic() - start
            frame = make_frame(t, int(t * fps) * ring_step)
            native = to_native(frame, orientation)
            segs = diff_segments(prev, native)
            if sum(e - s for _, s, e in segs) > 150_000:
                lcd.DisplayPILImage(Image.fromarray(frame))
                reset_count()
            else:
                send_segments(lcd, native, segs)
            prev = native
            n_sent += 1
            if time.monotonic() - stats_t > 60:
                logger.debug(f"animated_face: {n_sent / (time.monotonic() - stats_t):.1f} fps sent, "
                             f"{skipped} frames skipped")
                n_sent = skipped = 0
                stats_t = time.monotonic()
    finally:
        sampler.stop_evt.set()
        lcd.closeSerial()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", metavar="OUT.gif", help="render a 3 s GIF with fake load instead of using the screen")
    ap.add_argument("--png", metavar="OUT.png", help="with --preview: also save one representative frame")
    ap.add_argument("--fps", type=int, default=10, help="target frame rate (default 10)")
    ap.add_argument("--ring-step", type=int, default=1, help="ring animation frames advanced per output frame")
    ap.add_argument("--seconds", type=float, default=3.0, help="preview length")
    args = ap.parse_args()
    if args.preview:
        preview(args.preview, args.fps, args.seconds, args.ring_step, args.png)
    else:
        run_screen(args.fps, args.ring_step)


if __name__ == "__main__":
    main()
