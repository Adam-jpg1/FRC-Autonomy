"""Minimal WPILib DataLog (.wpilog) reader, stdlib only.

Implements the documented format: "WPILOG" magic, u16 version, u32 extra
header length and string, then records whose first byte packs the byte
widths of the entry id (1-4), payload size (1-4) and timestamp (1-8, in
microseconds). Entry 0 is the control entry (start = 0, finish = 1,
set metadata = 2). Decodes double, int64, boolean, string and double[].

Usage: wpilog.py FILE.wpilog [NAME_SUBSTRING ...]   # prints entry names, or values
"""

from __future__ import annotations

import struct
import sys


def records(path):
    data = open(path, "rb").read()
    if data[:6] != b"WPILOG":
        raise ValueError("not a wpilog file")
    (extra,) = struct.unpack_from("<I", data, 8)
    pos = 12 + extra
    entries = {}
    n = len(data)
    while pos < n:
        h = data[pos]
        pos += 1
        il, sl, tl = (h & 3) + 1, ((h >> 2) & 3) + 1, ((h >> 4) & 7) + 1
        if pos + il + sl + tl > n:
            break
        eid = int.from_bytes(data[pos:pos + il], "little"); pos += il
        size = int.from_bytes(data[pos:pos + sl], "little"); pos += sl
        ts = int.from_bytes(data[pos:pos + tl], "little"); pos += tl
        payload = data[pos:pos + size]; pos += size
        if eid == 0:
            if payload and payload[0] == 0:
                (new_id,) = struct.unpack_from("<I", payload, 1)
                (ln,) = struct.unpack_from("<I", payload, 5)
                name = payload[9:9 + ln].decode(errors="replace")
                (lt,) = struct.unpack_from("<I", payload, 9 + ln)
                typ = payload[13 + ln:13 + ln + lt].decode(errors="replace")
                entries[new_id] = (name, typ)
            continue
        if eid in entries:
            yield ts, entries[eid][0], entries[eid][1], payload


def decode(typ, payload):
    if typ == "double" and len(payload) == 8:
        return struct.unpack("<d", payload)[0]
    if typ == "int64" and len(payload) == 8:
        return struct.unpack("<q", payload)[0]
    if typ == "boolean" and len(payload) == 1:
        return bool(payload[0])
    if typ == "string":
        return payload.decode(errors="replace")
    if typ == "double[]":
        return list(struct.unpack("<%dd" % (len(payload) // 8), payload))
    return None


def series(path, name):
    return [(ts * 1e-6, decode(t, p)) for ts, n, t, p in records(path) if n == name]


if __name__ == "__main__":
    path, *names = sys.argv[1:]
    if not names:
        for name in sorted({(n, t) for _, n, t, _ in records(path)}):
            print(*name)
    else:
        for ts, n, t, p in records(path):
            if any(k in n for k in names):
                print(f"{ts * 1e-6:.6f}", n, decode(t, p))
