# SPDX-License-Identifier: GPL-3.0-or-later
#
# Driver for the rev C 2.1" round screen (480x480, ROM 89) using the built-in video player plus the video overlay:
# upload / play a looping video stored on the device, then draw the UI on top with small incremental overlay updates.
# Independent of library/ (raw serial protocol).
#
# Protocol credits: derived from PR #348 of mathoudebine/turing-smart-screen-python (incremental overlay updates)
# and from maylton/turing-smart-screen-video-overlay (video overlay init), both GPL-3.0; framing and count rules
# were verified on this device (see custom/README.md).
#
# All public methods take one lock, so the object can be shared between threads (one command at a time).

import re
import threading
import time
from pathlib import Path

import numpy as np
import serial
from serial.tools.list_ports import comports

from custom.rev_c_framing import chunks249, frame_update

SIZE = 480
HELLO = bytes((0x01, 0xEF, 0x69, 0, 0, 0, 1, 0, 0, 0, 0xC5, 0xD3))
CMD_LIST, CMD_DELETE, CMD_UPLOAD, CMD_FILE_SIZE, CMD_PLAY = 0x65, 0x66, 0x6F, 0x6E, 0x78
_AWAKE = (0x1D6B, (0x0121, 0x0106))


def _awake_port():
    for p in comports():
        if p.serial_number == "20080411" or (p.vid == _AWAKE[0] and p.pid in _AWAKE[1]):
            return p.device
    return None


def find_port(wake_timeout: int = 25):
    """Find the awake interface of the screen, waking it through the CT21INCH interface (1a86:ca21) if needed."""
    port = _awake_port()
    if port:
        return port
    for p in comports():
        if p.serial_number in ("CT21INCH", "USB7INCH", "CT88INCH") or (p.vid == 0x1A86 and p.pid == 0xCA21):
            try:
                serial.Serial(p.device, 115200, timeout=1, rtscts=True).close()
            except serial.SerialException:
                pass
    for _ in range(wake_timeout):
        time.sleep(1)
        port = _awake_port()
        if port:
            time.sleep(1)
            return port
    raise RuntimeError("rev C screen not found")


def pad250(b, fill=0x00) -> bytes:
    b = bytes(b)
    return b + bytes([fill]) * (-len(b) % 250)


def to_native(rgba: np.ndarray, reverse: bool) -> np.ndarray:
    """Rotate an upright image into the screen's native frame: DISPLAY_REVERSE true -> 270 deg (np.rot90 k=3,
    confirmed upright on the device); false -> 90 deg (+180)."""
    return np.ascontiguousarray(np.rot90(rgba, 3 if reverse else 1))


def runs(mask_row, min_gap: int = 1):
    """[(start, end)] of True runs in a 1-D mask; runs closer than min_gap pixels are merged."""
    xs = np.flatnonzero(mask_row)
    if xs.size == 0:
        return []
    br = np.flatnonzero(np.diff(xs) > min_gap)
    return list(zip(xs[np.concatenate(([0], br + 1))].tolist(), (xs[np.concatenate((br, [xs.size - 1]))] + 1).tolist()))


def visible_list(alpha: np.ndarray) -> bytes:
    """Runs `pos(3)=y*480+x, len(2)` of all pixels with alpha > 0 (native frame)."""
    out = bytearray()
    for y in np.flatnonzero((alpha > 0).any(axis=1)):
        for s, e in runs(alpha[y] > 0):
            out += int(y * SIZE + s).to_bytes(3, "big") + int(e - s).to_bytes(2, "big")
    return bytes(out)


def compress_px(rgba_row: np.ndarray) -> bytes:
    """3 bytes per pixel: B&0xFC | a4>>2, G&0xFC | a4&3, R with a4 = alpha>>4."""
    r, g, b, a = (rgba_row[:, i].astype(np.uint16) for i in range(4))
    a4 = a >> 4
    return np.stack([(b & 0xFC) | (a4 >> 2), (g & 0xFC) | (a4 & 3), r], axis=1).astype(np.uint8).tobytes()


def parse_status(text: str):
    """'needReSend:0|renderCnt:123' -> (need_resend: bool, render_cnt: int); (None, None) if not parseable."""
    m = re.search(r"needReSend:(\d)\|renderCnt:(\d+)", text)
    return (m.group(1) == "1", int(m.group(2))) if m else (None, None)


class RevCVideo:
    def __init__(self, port: str = None, log=print):
        self.log = log
        self.lock = threading.RLock()
        self.port = port
        self.s = None
        self._prev = None  # last overlay image shown (native RGBA)
        self._count = 0
        self._video = None  # path of the video we play
        self._rc = None  # last renderCnt
        self._rc_since = time.monotonic()
        self.stats = dict(updates=0, failures=0, recoveries=0, replays=0)

    # ---- low level
    def open(self):
        with self.lock:
            if self.port in (None, "", "AUTO"):
                self.port = find_port()
            self.s = serial.Serial(self.port, 115200, timeout=1, rtscts=True, write_timeout=10)

    def close(self):
        with self.lock:
            if self.s:
                self.s.close()
                self.s = None

    def _write(self, b, fill=0x00):
        self.s.write(pad250(b, fill))

    def _read(self, timeout=1.0, settle=0.03) -> bytes:
        end = time.monotonic() + timeout
        buf = bytearray()
        last = None
        while time.monotonic() < end:
            n = self.s.in_waiting
            if n:
                buf += self.s.read(n)
                last = time.monotonic()
            elif last and time.monotonic() - last > settle:
                break
            else:
                time.sleep(0.002)
        return bytes(buf)

    @staticmethod
    def _txt(b: bytes) -> str:
        return b.replace(b"\x00", b"").decode("ascii", "replace")

    @staticmethod
    def _path_cmd(op: int, path: str) -> bytes:
        p = path.encode()
        return bytes((op, 0xEF, 0x69, 0)) + len(p).to_bytes(3, "big") + b"\x00\x00\x00" + p

    # ---- basic commands
    def hello(self) -> str:
        with self.lock:
            self.s.reset_input_buffer()
            self._write(HELLO)
            return self._txt(self._read(1.0))

    def set_brightness(self, pct: int):
        with self.lock:
            self._write(bytes((0x7B, 0xEF, 0x69, 0, 0, 0, 1, 0, 0, 0, int(pct / 100 * 255))))

    def options(self, mode=0, flip=0, sleep=0):
        with self.lock:
            self._write(bytes((0x7D, 0xEF, 0x69, 0, 0, 0, 5, 0, 0, 0, 0x2D, mode, 0, flip, sleep)))

    def stop_video(self):
        with self.lock:
            self._write(bytes((0x79, 0xEF, 0x69, 0, 0, 0, 1)))

    def stop_media(self) -> str:
        with self.lock:
            self._write(bytes((0x96, 0xEF, 0x69, 0, 0, 0, 1)))
            return self._txt(self._read(0.5))

    def soft_reset(self):
        """Stop video and media and discard pending replies."""
        with self.lock:
            self.stop_video()
            self.stop_media()
            self._read(0.3)
            self.s.reset_input_buffer()

    # ---- files
    def list_dir(self, path: str) -> list[str]:
        """File names in a device directory. Note: listing a missing directory creates it on the device."""
        with self.lock:
            self.s.reset_input_buffer()
            self._write(self._path_cmd(CMD_LIST, path))
            t = self._txt(self._read(2.0))
        m = re.search(r"file:(.*)", t)
        return [f for f in (m.group(1).split("/") if m else []) if f]

    def file_size(self, path: str) -> int:
        with self.lock:
            self.s.reset_input_buffer()
            self._write(self._path_cmd(CMD_FILE_SIZE, path))
            t = self._txt(self._read(2.0))
        m = re.search(r"\d+", t)
        return int(m.group()) if m else 0

    def delete(self, path: str):
        with self.lock:
            self._write(self._path_cmd(CMD_DELETE, path))
            self._read(0.3)  # no reply expected

    def upload(self, local, dest: str) -> float:
        """Upload a file; returns the seconds taken. Deletes an existing file first. Waits for file_rev_done."""
        data = Path(local).read_bytes()
        with self.lock:
            if self.file_size(dest):
                self.delete(dest)
            t0 = time.monotonic()
            self._write(self._path_cmd(CMD_UPLOAD, dest) + len(data).to_bytes(4, "little"))
            blob = bytearray()
            for i in range(0, len(data), 249):
                c = data[i:i + 249]
                blob += c + bytes(250 - len(c))
            self.s.write(blob)
            self.s.flush()
            r = b""
            end = time.monotonic() + 15
            while b"file_rev_done" not in r.replace(b"\x00", b"") and time.monotonic() < end:
                r += self._read(0.5)
            time.sleep(0.5)  # img_show_<n> follows file_rev_done; make sure it does not leak into the next reply
            self._read(0.5)
            self.s.reset_input_buffer()
            dt = time.monotonic() - t0
            if self.file_size(dest) != len(data):
                self.delete(dest)  # drop the truncated file (device storage under /root/video/ is only ~1.2 MB)
                raise RuntimeError(f"upload of {dest} failed: {r!r}")
            return dt

    def play(self, path: str) -> bool:
        """Start looping a stored video. The device says success even for a missing file, so check the size first."""
        with self.lock:
            if not self.file_size(path):
                return False
            self.s.reset_input_buffer()
            self._write(self._path_cmd(CMD_PLAY, path))
            ok = "play_video_success" in self._txt(self._read(3.0))
            if ok:
                self._video = path
                self._rc = None
                self._rc_since = time.monotonic()
            return ok

    # ---- status
    def status(self):
        """Query status: (need_resend, render_cnt, raw text). need_resend is None for an empty/odd reply."""
        with self.lock:
            self.s.reset_input_buffer()
            self._write(bytes((0xCF, 0xEF, 0x69, 0, 0, 0, 1)))
            raw = self.s.read(1024)  # reply is always exactly 1024 bytes (1 s timeout if swallowed)
            txt = self._txt(raw)
            need, rc = parse_status(txt)
            return need, rc, txt

    # ---- overlay
    def init_overlay(self, native_rgba: np.ndarray):
        """Full overlay init (CA path): bitmap + visibility map. Clears needReSend and restarts the count at 0."""
        with self.lock:
            self._write(bytes((0x86, 0xEF, 0x69, 0, 0, 0, 1)))
            self._write(b"\x2c", fill=0x2C)
            self._write(bytes((0xCA, 0xEF, 0x69, 0, 0x0E, 0x10)))
            self._write(chunks249(native_rgba[..., [2, 1, 0, 3]].tobytes()))
            self._read(2.0)  # seq_png_init_sucess
            vis = bytearray(visible_list(native_rgba[..., 3]))
            if not vis:
                vis = bytearray(5)
                vis[4] = 1
            vis += b"\x00\xef\x69"
            self._write(pad250(bytes((0xD0, 0xEF, 0x69, 0)) + len(vis).to_bytes(3, "big")) + chunks249(bytes(vis)))
            self._read(0.2)
            self._prev = native_rgba.copy()
            self._count = 0
            need, rc, txt = self.status()
            self._track_rc(rc)
            return need, rc

    def _track_rc(self, rc):
        if rc is not None and rc != self._rc:
            self._rc = rc
            self._rc_since = time.monotonic()

    def update_overlay(self, native_rgba: np.ndarray, min_gap: int = 3):
        """Send only the changed pixels as an incremental overlay update.
        Returns (status_text, payload_bytes, seconds, recovered). On needReSend:1 / empty status the full overlay is
        re-initialised; if renderCnt stops increasing the video is started again."""
        with self.lock:
            t0 = time.monotonic()
            cur = native_rgba
            changed = (cur != self._prev).any(axis=2)
            nbytes = 0
            recovered = False
            if changed.any():
                rec = bytearray()
                for y in np.flatnonzero(changed.any(axis=1)):
                    for s, e in runs(changed[y], min_gap):
                        rec += (int(y * SIZE + s).to_bytes(3, "big") + int(e - s).to_bytes(2, "big")
                                + compress_px(cur[y, s:e]))
                vis = visible_list(cur[..., 3])
                hdr, body = frame_update(bytes(rec) + vis, self._count, visible_size=len(vis))
                self._write(hdr)
                self._write(body)
                nbytes = len(rec) + len(vis)
                self.stats["updates"] += 1
            need, rc, txt = self.status()
            if need is False:
                if nbytes:
                    self._count += 1
                    self._prev = cur.copy()
                self._track_rc(rc)
            else:
                self.stats["failures"] += 1
                self.log(f"overlay status {txt!r}, re-initialising overlay")
                need2, rc2 = self.init_overlay(cur)
                recovered = need2 is False
                self.stats["recoveries"] += recovered
                txt = f"recovered:{need2}|renderCnt:{rc2}"
            if self._video and time.monotonic() - self._rc_since > 3.0:
                self.log("renderCnt not increasing, restarting video")
                self.stats["replays"] += 1
                if self.play(self._video):
                    self.init_overlay(cur)
                self._rc_since = time.monotonic()
            return txt, nbytes, time.monotonic() - t0, recovered
