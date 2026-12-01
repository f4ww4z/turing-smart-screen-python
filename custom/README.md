# Animated face for the rev C 2.1" round screen

A standalone renderer (not a theme): animated blue flame ring, twinkling sparkles, and CPU / GPU / RAM rows with a
scrolling bar history (one bar per 0.5 s). Look based on theme 26. The rest of the project is untouched.

## Files
- `animated_face.py` renderer + live push (`--preview out.gif [--png out.png]` renders 3 s with fake load, no screen)
- `assets.py` procedural background and 48-frame looping ring, cached in `custom/cache/` (git-ignored)
- `rev_c_push.py` diff-based partial-update sender built on `LcdCommRevC` (library files are not modified)
- `bench_rev_c.py` throughput benchmark (stop the service first)
- `cooler-screen.service` copy of the systemd user unit

## Why partial updates
Measured on this screen: full 480x480 frame ~3 fps, ring-shaped partial update ~14 fps. The renderer therefore sends
only changed pixels (grouped in row runs) at 10 fps, and falls back to a full frame if over 150k pixels changed.

## Usage
    .venv/bin/python custom/animated_face.py            # uses config.yaml (COM_PORT, BRIGHTNESS, DISPLAY_REVERSE,
                                                        # RESET_ON_STARTUP); THEME / REVISION are ignored
    .venv/bin/python custom/animated_face.py --preview /tmp/face.gif

Orientation: the driver already rotates frames for `DISPLAY_REVERSE` (portrait -> REVERSE_PORTRAIT), and the diff
sender applies the same rotation once; do not rotate the frame yourself.

Dependencies are those of `requirements.txt` (numpy, Pillow, psutil, GPUtil). No extra packages needed.

## Service
    cp custom/cooler-screen.service ~/.config/systemd/user/
    systemctl --user daemon-reload && systemctl --user restart cooler-screen
    journalctl --user -u cooler-screen -f

## Rollback to the stock theme 26
In `~/.config/systemd/user/cooler-screen.service` change the ExecStart to `... .venv/bin/python main.py`, then
`systemctl --user daemon-reload && systemctl --user restart cooler-screen`.
