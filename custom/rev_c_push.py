# SPDX-License-Identifier: GPL-3.0-or-later
#
# Helpers to push frames to a rev C (2.1" round, 480x480) screen using the project's LcdCommRevC driver.
# Built on top of the driver class: library/ files are not modified.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from library.lcd.lcd_comm import Orientation
from library.lcd.lcd_comm_rev_c import Command, Count, LcdCommRevC
from library.lcd.serialize import chunked

# Orientation -> number of 90-degree counter-clockwise turns the library applies to an upright frame
# (see LcdCommRevC._generate_full_image / _generate_update_image for non-8" screens)
_ROT_K = {
    Orientation.PORTRAIT: 1,
    Orientation.REVERSE_PORTRAIT: 3,
    Orientation.LANDSCAPE: 0,
    Orientation.REVERSE_LANDSCAPE: 2,
}


def to_native(frame: np.ndarray, orientation: Orientation) -> np.ndarray:
    """Rotate an upright HxWx3 uint8 RGB frame into the screen's native frame (what ends up in the segments)."""
    k = _ROT_K[orientation]
    return np.ascontiguousarray(np.rot90(frame, k)) if k else frame


def diff_segments(prev: np.ndarray, cur: np.ndarray, min_gap: int = 8):
    """Return [(row, x_start, x_end)] runs of changed pixels in native frames; runs closer than min_gap are merged."""
    d = prev != cur
    changed = d[..., 0] | d[..., 1] | d[..., 2]
    segs = []
    for y in np.flatnonzero(changed.any(axis=1)):
        xs = np.flatnonzero(changed[y])
        # split where gap between changed pixels exceeds min_gap
        breaks = np.flatnonzero(np.diff(xs) > min_gap)
        starts = np.concatenate(([xs[0]], xs[breaks + 1]))
        ends = np.concatenate((xs[breaks], [xs[-1]])) + 1
        segs.extend((int(y), int(s), int(e)) for s, e in zip(starts, ends))
    return segs


def send_segments(lcd: LcdCommRevC, native: np.ndarray, segs) -> int:
    """Send row segments (row, x0, x1) of a native-frame RGB array with the rev C partial update format (BGR).
    Returns the number of payload bytes."""
    if not segs:
        return 0
    h = lcd.display_height
    raw = bytearray()
    for y, x0, x1 in segs:
        raw += int(y * h + x0).to_bytes(3, "big")
        raw += int(x1 - x0).to_bytes(2, "big")
        raw += native[y, x0:x1, ::-1].tobytes()
    size = int(len(raw) + 2).to_bytes(3, "big")  # +2 for the trailing ef69
    payload = bytearray(Command.UPDATE_BITMAP.value)
    payload.extend(size)
    payload.extend(b"\x00" * 3)
    payload.extend(Count.Start.to_bytes(4, "big"))
    if len(raw) > 250:
        raw = bytearray(b"\x00").join(chunked(bytes(raw), 249))
    raw += b"\xef\x69"
    with lcd.update_queue_mutex:
        lcd._send_command(Command.SEND_PAYLOAD, payload=payload)
        lcd._send_command(Command.SEND_PAYLOAD, payload=raw)
        lcd._send_command(Command.QUERY_STATUS, readsize=1024)
    Count.Start += 1
    return len(raw)
