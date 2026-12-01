#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Throughput benchmark for the rev C (2.1" round 480x480) screen: full frames vs ring-shaped partial updates.
# Stop the cooler-screen service first (it owns the serial port).

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from library.lcd.lcd_comm import Orientation
from library.lcd.lcd_comm_rev_c import LcdCommRevC
from custom.rev_c_push import reset_count, send_segments

N = 20
SIZE = 480


def ring_segments(r_in=190, r_out=235):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    d = np.hypot(xx - SIZE / 2 + 0.5, yy - SIZE / 2 + 0.5)
    mask = (d >= r_in) & (d <= r_out)
    segs = []
    for y in range(SIZE):
        xs = np.flatnonzero(mask[y])
        if xs.size:
            # a ring row crosses the mask in 1 or 2 runs
            breaks = np.flatnonzero(np.diff(xs) > 1)
            starts = np.concatenate(([xs[0]], xs[breaks + 1]))
            ends = np.concatenate((xs[breaks], [xs[-1]])) + 1
            segs.extend((y, int(s), int(e)) for s, e in zip(starts, ends))
    return segs, int(mask.sum())


def main():
    lcd = LcdCommRevC(com_port="AUTO", display_width=SIZE, display_height=SIZE)
    lcd.Reset()
    lcd.InitializeComm()
    lcd.SetBrightness(30)
    lcd.SetOrientation(Orientation.LANDSCAPE)

    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8) for _ in range(4)]

    lcd.DisplayPILImage(Image.fromarray(frames[0]))  # warm-up
    t = time.perf_counter()
    for i in range(N):
        lcd.DisplayPILImage(Image.fromarray(frames[i % 4]))
    dt = time.perf_counter() - t
    print(f"FULL frame:     {N / dt:6.2f} fps  ({dt / N * 1000:.0f} ms/frame)")

    segs, npx = ring_segments()
    reset_count()
    send_segments(lcd, frames[0], segs)  # warm-up
    t = time.perf_counter()
    for i in range(N):
        send_segments(lcd, frames[i % 4], segs)
    dt = time.perf_counter() - t
    print(f"RING partial:   {N / dt:6.2f} fps  ({dt / N * 1000:.0f} ms/frame, {npx} px, {len(segs)} segments)")

    lcd.closeSerial()


if __name__ == "__main__":
    main()
