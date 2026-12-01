#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Custom face for the rev C 2.1" round screen using the screen's NATIVE video player: the animated background
# (flame ring + sparkles, see make_face_video.py) loops on the device by itself, and this script only draws the live
# CPU / GPU / RAM rows (labels, scrolling bar history, %) as small incremental video-overlay updates every 0.5 s.
#
# Usage:
#   .venv/bin/python custom/video_face.py                    # run on the screen (config.yaml: COM_PORT,
#                                                            # BRIGHTNESS, DISPLAY_REVERSE, RESET_ON_STARTUP)
#   .venv/bin/python custom/video_face.py --preview out.gif  # composite 3 s with fake load (.gif or .mp4), no screen
#
# SIGTERM / Ctrl-C: clean shutdown, the video keeps looping on the device with the last overlay.
# RESET_ON_STARTUP: the device is not rebooted; true means a soft reset (stop video/media) before starting.

import argparse
import hashlib
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from custom.animated_face import BAR_GAP, BAR_H, BAR_W, BARS_X, FONT_BOLD, FONT_REG, LABEL_X, N_BARS, PCT_RIGHT, ROWS, \
    SAMPLE_PERIOD, Sampler, fake_histories
from custom.make_face_video import FPS, LOOP_FRAMES, ensure_video, iter_loop_frames
from custom.rev_c_video import SIZE, RevCVideo, parse_status, to_native

REMOTE_DIR = "/root/video/"
REMOTE_PREFIX = "cooler_face_"
STATS_PERIOD = 60.0
ROW_BOX = (58, 422, 34)  # backing: x0, x1, half height around the row centre


def _text_layer(size, xy, text, font, color, anchor):
    """Anti-aliased text as straight-alpha RGBA (colour stays pure, only alpha carries the edge)."""
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).text(xy, text, font=font, fill=255, anchor=anchor)
    layer = Image.new("RGBA", size, color + (0,))
    layer.putalpha(mask)
    return layer


class UiLayer:
    """Upright 480x480 straight-alpha RGBA overlay: dark translucent row backing, labels, bar history, %."""

    def __init__(self):
        self.f_label = ImageFont.truetype(FONT_REG, 26)
        self.f_pct = ImageFont.truetype(FONT_BOLD, 30)
        self._backing = self._make_backing()

    @staticmethod
    def _bar_color(v):
        lo = np.array([25, 160, 230], np.float32)
        hi = np.array([200, 245, 255], np.float32)
        return tuple(int(c) for c in lo + (hi - lo) * (v / 100.0) ** 1.5)

    @staticmethod
    def _make_backing():
        im = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        x0, x1, hh = ROW_BOX
        for _label, cy in ROWS:
            d.rounded_rectangle([x0, cy - hh, x1, cy + hh], 14, fill=(3, 6, 24, 144))
        return im

    def render(self, histories) -> np.ndarray:
        im = self._backing.copy()
        d = ImageDraw.Draw(im)
        text = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
        for (label, cy), hist in zip(ROWS, histories):
            vals = list(hist)
            vals = [0.0] * (N_BARS - len(vals)) + vals  # newest on the right
            for k, v in enumerate(vals):
                x = BARS_X + k * (BAR_W + BAR_GAP)
                bh = max(2, round(BAR_H * min(max(v, 0), 100) / 100))
                d.rectangle([x, cy + BAR_H // 2 - bh, x + BAR_W - 1, cy + BAR_H // 2], fill=self._bar_color(v) + (255,))
            text = Image.alpha_composite(text, _text_layer((SIZE, SIZE), (LABEL_X, cy), label, self.f_label,
                                                           (170, 200, 225), "lm"))
            text = Image.alpha_composite(text, _text_layer((SIZE, SIZE), (PCT_RIGHT, cy), f"{round(vals[-1])}%",
                                                           self.f_pct, (235, 245, 255), "rm"))
        return np.asarray(Image.alpha_composite(im, text))


def blend(frame_rgb: np.ndarray, rgba: np.ndarray) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    return (frame_rgb * (1 - a) + rgba[..., :3] * a).astype(np.uint8)


def preview(path: str, seconds: float = 3.0):
    ui = UiLayer()
    frames = []
    for i, fr in enumerate(iter_loop_frames()):
        if i >= int(seconds * FPS):
            break
        hist, _ = fake_histories(i / FPS)
        frames.append(blend(fr, ui.render(hist)))
    if path.endswith(".mp4"):
        from custom.make_face_video import encode
        encode(iter(frames), Path(path), False, rotate=False)
    else:
        ims = [Image.fromarray(f) for f in frames]
        ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / FPS), loop=0)
    print(f"wrote {path} ({len(frames)} frames)")


def ensure_on_device(dev: RevCVideo, local: Path, log) -> str:
    """Make sure the loop video is on the device as cooler_face_<hash8>.mp4; remove older ones. Returns the path."""
    h = hashlib.sha1(local.read_bytes()).hexdigest()[:8]
    name = f"{REMOTE_PREFIX}{h}.mp4"
    dest = REMOTE_DIR + name
    for f in dev.list_dir(REMOTE_DIR):
        if (f.startswith(REMOTE_PREFIX) and f != name) or f == "claude_test.mp4":
            log(f"deleting {f} from the device")
            dev.delete(REMOTE_DIR + f)
    size = local.stat().st_size
    if dev.file_size(dest) != size:
        log(f"uploading {local.name} ({size} B) to {dest}")
        log(f"upload took {dev.upload(local, dest):.1f} s")
    else:
        log(f"{dest} already on the device")
    return dest


def run_screen():
    from library import config
    from library.log import logger
    log = logger.info

    cfg = config.CONFIG_DATA
    disp = cfg["display"]
    reverse = bool(disp.get("DISPLAY_REVERSE", False))
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    local = ensure_video(reverse)
    dev = RevCVideo(cfg["config"].get("COM_PORT"), log=log)
    dev.open()
    sampler = Sampler()
    try:
        for attempt in range(5):
            hello = dev.hello()
            if hello:
                break
            time.sleep(1)
        log(f"device: {hello!r} on {dev.port}")
        if disp.get("RESET_ON_STARTUP", True):
            dev.soft_reset()
        else:
            dev.stop_video()
        dev.set_brightness(disp.get("BRIGHTNESS", 50))
        dev.options(0, 0, 0)
        dest = ensure_on_device(dev, local, log)
        if not dev.play(dest):
            raise RuntimeError(f"could not play {dest}")
        time.sleep(1.0)

        ui = UiLayer()
        sampler.start()
        time.sleep(0.3)
        hist, ver = sampler.snapshot()
        native = to_native(ui.render(hist), reverse)
        need, rc = dev.init_overlay(native)
        log(f"overlay initialised: needReSend={need} renderCnt={rc}")

        t_stats = time.monotonic()
        n0 = dict(dev.stats)
        rc_last, rc_gain = rc, 0
        lat = []
        nxt = time.monotonic() + SAMPLE_PERIOD
        while not stop.wait(max(0, nxt - time.monotonic())):
            nxt += SAMPLE_PERIOD
            hist, ver = sampler.snapshot()
            native = to_native(ui.render(hist), reverse)
            txt, nbytes, dt, _rec = dev.update_overlay(native)
            if nbytes:
                lat.append(dt)
            need, rc = parse_status(txt)
            if rc is not None:
                if rc_last is not None and rc >= rc_last:
                    rc_gain += rc - rc_last
                rc_last = rc
            now = time.monotonic()
            if now - t_stats >= STATS_PERIOD:
                st = {k: dev.stats[k] - n0[k] for k in dev.stats}
                log(f"video_face: updates={st['updates']} failures={st['failures']} recoveries={st['recoveries']} "
                    f"replays={st['replays']} renderCnt={rc_gain / (now - t_stats):.1f}/s "
                    f"latency avg={1000 * np.mean(lat) if lat else 0:.0f} ms max={1000 * max(lat, default=0):.0f} ms")
                t_stats, n0, rc_gain, lat = now, dict(dev.stats), 0, []
    finally:
        sampler.stop_evt.set()
        dev.close()
        log("video_face: stopped (video keeps looping on the device)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", metavar="OUT.gif|OUT.mp4", help="composite 3 s with fake load, screen untouched")
    args = ap.parse_args()
    if args.preview:
        preview(args.preview)
    else:
        run_screen()


if __name__ == "__main__":
    main()
