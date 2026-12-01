# SPDX-License-Identifier: GPL-3.0-or-later
#
# Device-free regression test for the rev C update framing. Run as a plain script or with pytest.
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from custom.rev_c_framing import device_parse, frame_update, legacy_body

try:
    import pytest
    parametrize = pytest.mark.parametrize
except ImportError:  # run as plain script
    parametrize = lambda *a, **k: (lambda f: f)

LENGTHS = list(range(1, 1600)) + list(range(227000, 227300))


def payload_ok(raw, body):
    return device_parse(body, len(raw) + 2) == bytes(raw) + b"\xef\x69"


@parametrize("n", LENGTHS)
def test_frame_update_terminator_survives(n):
    raw = os.urandom(n)
    _, body = frame_update(raw, 0)
    assert payload_ok(raw, body)


def test_header_layout():
    hdr, _ = frame_update(b"x" * 10, 5)
    assert hdr == bytes.fromhex("cc ef 69 00 00 00 0c 00 00 00 00 00 00 05")
    hdr, _ = frame_update(b"x" * 10, 5, visible_size=7)
    assert hdr.endswith(bytes.fromhex("00 00 00 07")) and len(hdr) == 18


def test_legacy_framing_breaks_exactly_on_observed_lengths():
    # observed on hardware: 248, 249, 250, 497, 498, 1991, 1992, 2240, 2241 -> needReSend:1 / swallowed CF
    bad = [n for n in range(1, 2300) if not payload_ok(b"\x11" * n, legacy_body(b"\x11" * n))]
    for n in (248, 249, 250, 497, 498, 1991, 1992, 2240, 2241):
        assert n in bad
    for n in (247, 251, 496, 499, 2000, 2003):
        assert n not in bad


if __name__ == "__main__":
    for n in LENGTHS:
        test_frame_update_terminator_survives(n)
    test_header_layout()
    test_legacy_framing_breaks_exactly_on_observed_lengths()
    print("all framing tests passed")
