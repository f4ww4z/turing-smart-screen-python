# SPDX-License-Identifier: GPL-3.0-or-later
#
# Framing of rev C UPDATE_BITMAP (CC) payloads, verified on ROM 89 (static and video-overlay modes).
# Rule: the device consumes 249 data bytes per 250-byte USB packet (byte 250 is a 00 separator), and the
# "ef 69" terminator is part of that data stream. So chunk raw + b"\xef\x69" together, never raw alone.
# Also: the update count must restart at 0 after every full frame / full overlay init and grow by exactly 1.


def chunks249(data: bytes) -> bytes:
    """Join 249-byte pieces of data with a 00 separator (what the device expects in a 250-byte-packet stream)."""
    return b"\x00".join(data[i:i + 249] for i in range(0, len(data), 249))


def frame_update(raw: bytes, count: int, visible_size: int = None) -> tuple[bytes, bytes]:
    """Return (header, body) for one CC update. visible_size: only in video-overlay mode (length of the visibility
    list at the end of raw). Each part must then be zero-padded to a multiple of 250 bytes."""
    hdr = bytes((0xCC, 0xEF, 0x69, 0x00)) + (len(raw) + 2).to_bytes(3, "big") + b"\x00\x00\x00" + count.to_bytes(4, "big")
    if visible_size is not None:
        hdr += visible_size.to_bytes(4, "big")
    return hdr, chunks249(bytes(raw) + b"\xef\x69")


def legacy_body(raw: bytes) -> bytes:
    """What the old custom/rev_c_push.send_segments and LcdCommRevC._generate_update_image send (buggy)."""
    raw = bytes(raw)
    if len(raw) > 250:
        raw = b"\x00".join(raw[i:i + 249] for i in range(0, len(raw), 249))
    return raw + b"\xef\x69"


def device_parse(body: bytes, size: int) -> bytes:
    """Model of the firmware: pad to 250-byte packets, keep the first 249 bytes of each, read `size` bytes."""
    if len(body) % 250:
        body += bytes(250 - len(body) % 250)
    stream = b"".join(body[i:i + 250 - 1] for i in range(0, len(body), 250))
    return stream[:size]
