# Custom face for the rev C 2.1" round screen

## Preview
![Preview of the video face (rendered from code with fake load)](../res/docs/custom-video-face.gif)

Not a theme: a standalone script for the Turing / ID-COOLING rev C 480x480 screen (ROM 89). The animated background
(flame ring + sparkles) is a **video stored on the screen and decoded by the screen itself**; the host only draws the
CPU / GPU / RAM rows (labels, scrolling bar history, %) as small incremental video-overlay updates every 0.5 s.
Look based on theme 26. The rest of the project (including `library/`) is untouched.

## Files
- `video_face.py` main entry: uploads the video if needed, plays it, runs the overlay loop (`--preview out.gif|mp4`
  composites 3 s with fake load, no screen)
- `make_face_video.py` renders the seamless 8 s / 240 frame / 30 fps loop and encodes it with ffmpeg (libx264)
- `rev_c_video.py` device driver: upload / list / delete / play, full overlay init, incremental overlay updates, status
- `rev_c_framing.py` + `test_rev_c_framing.py` update framing rules and the device-free regression test
- `assets.py` procedural background and ring frames (cache in `custom/cache/`, git-ignored)
- `cooler-screen.service` copy of the systemd user unit
- Legacy raw-frame streaming path (froze the device, kept for reference): `animated_face.py`, `rev_c_push.py`,
  `bench_rev_c.py`

## Bar colours
Each bar is coloured by its own value, with solid bands and smooth blends (constants at the top of `video_face.py`):
0-50 % light blue, 50-65 % blend to yellow, 65-80 % solid yellow, 80-95 % blend to red, 95-100 % solid red.
Tweak `BLUE_UNTIL`, `YELLOW_FROM`, `YELLOW_UNTIL`, `RED_FROM` and `LOW_COLOR` / `MID_COLOR` / `HIGH_COLOR`.

## Usage
    .venv/bin/python custom/video_face.py              # config.yaml: COM_PORT, BRIGHTNESS, DISPLAY_REVERSE,
                                                       # RESET_ON_STARTUP (soft reset only; THEME/REVISION ignored)
    .venv/bin/python custom/video_face.py --preview /tmp/face.mp4
    .venv/bin/python custom/test_rev_c_framing.py      # no device needed

Needs `ffmpeg` with libx264 on the PATH (only to build the video; it is cached in `custom/cache/`). Python
dependencies are those of `requirements.txt`.

## How it works / device facts (measured on ROM 89)
- Video is uploaded to `/root/video/cooler_face_<hash8>.mp4` only if missing or of a different size; older
  `cooler_face_*.mp4` and `claude_test.mp4` are deleted. The device loops it on its own (renderCnt rises ~30/s) and
  keeps playing when the host exits.
- **Storage under `/root/video/` is only about 1.2 MB**: bigger uploads are silently truncated (no `file_rev_done`,
  file size smaller than sent). The loop is therefore encoded at CRF 25 (~1.0 MB).
- Orientation: the device plays video in its native frame. With `DISPLAY_REVERSE: true` the video is pre-rotated with
  `transpose=1` (90 deg clockwise) and overlay images with `np.rot90(upright, 3)`; both were confirmed upright by eye.
  For `DISPLAY_REVERSE: false` both get an extra 180 deg (`transpose=2`, `np.rot90(upright, 1)`): derived, not
  verified on a device.
- Update framing: the `EF 69` terminator must be chunked together with the payload (249 data bytes per 250-byte
  packet): `body = 00.join(chunks249(raw + ef69))`, size field `len(raw)+2`. The old framing froze the device for
  raw lengths of 248-250 mod 249 (`needReSend:1`, sticky).
- The update count must restart at 0 after every full frame / full overlay init and rise by exactly 1.
  `needReSend:1` is only cleared by a full frame / overlay init, which is what the driver does on any bad status.
- If `renderCnt` stops rising the video is started again.

## Service
    cp custom/cooler-screen.service ~/.config/systemd/user/
    systemctl --user daemon-reload && systemctl --user restart cooler-screen
    journalctl --user -u cooler-screen -f      # a status line is logged every 60 s

## Rollback to the stock theme 26
In `~/.config/systemd/user/cooler-screen.service` change the ExecStart to `... .venv/bin/python main.py`, then
`systemctl --user daemon-reload && systemctl --user restart cooler-screen`.

## Credits
The overlay protocol work derives from PR #348 of mathoudebine/turing-smart-screen-python (incremental overlay
updates) and from maylton/turing-smart-screen-video-overlay (video overlay init and visibility map); both GPL-3.0,
like this project.
