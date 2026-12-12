"""Localhost IPC between the perception process and the NT bridge.

WHY A BRIDGE
------------
pyntcore 2026.x publishes aarch64 wheels only for CPython 3.11-3.14, and
the Jetson's perception process runs Python 3.10 (JetPack 6.2).  So a
separate Python 3.12 process (``nt_bridge/``) owns the ONLY ntcore
connection, and the two talk over localhost UDP.  The wire format is
documented in ``docs/IPC.md``; this module is its single implementation
and is shared by both processes (stdlib only, Python 3.10 syntax).

WIRE FORMAT
-----------
One message per UDP datagram::

    [4-byte big-endian length N][N bytes of UTF-8 JSON object]

The JSON object always carries ``"v": 1`` and ``"type": <name>``.  A
datagram that fails any check is counted and dropped, never raised into
the control loop.  NaN/Infinity are refused at encode time: JSON has no
such values and a non-finite pose must never cross as a string.
"""

from __future__ import annotations

import json
import socket
import struct
from typing import Any, Dict, List, Optional

VERSION = 1
_PREFIX = struct.Struct(">I")
#: Largest datagram either side sends.  A perception status payload is a
#: few KB; 60 KB keeps under the 64 KB UDP limit with headroom.
MAX_DATAGRAM = 60_000

#: bridge -> perception
TO_PERCEPTION = frozenset({"heartbeat", "pose_samples", "alliance", "sim_truth"})
#: perception -> bridge
TO_BRIDGE = frozenset({"heartbeat", "perception_status", "table", "jetson_outputs"})
MESSAGE_TYPES = TO_PERCEPTION | TO_BRIDGE


class IPCError(ValueError):
    """A message that cannot be encoded or a datagram that cannot be decoded."""


def encode(msg_type: str, body: Dict[str, Any]) -> bytes:
    if msg_type not in MESSAGE_TYPES:
        raise IPCError(f"unknown message type {msg_type!r}")
    obj = dict(body)
    obj["v"] = VERSION
    obj["type"] = msg_type
    try:
        data = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise IPCError(f"cannot encode {msg_type}: {exc}") from exc
    if len(data) + _PREFIX.size > MAX_DATAGRAM:
        raise IPCError(f"{msg_type} is {len(data)} bytes; limit {MAX_DATAGRAM}")
    return _PREFIX.pack(len(data)) + data


def decode(datagram: bytes) -> Dict[str, Any]:
    if len(datagram) < _PREFIX.size:
        raise IPCError("datagram shorter than its length prefix")
    (length,) = _PREFIX.unpack_from(datagram)
    if length != len(datagram) - _PREFIX.size:
        raise IPCError(f"length prefix {length} != body {len(datagram) - _PREFIX.size}")
    try:
        obj = json.loads(datagram[_PREFIX.size:].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise IPCError(f"bad JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise IPCError("body is not a JSON object")
    if obj.get("v") != VERSION:
        raise IPCError(f"unsupported version {obj.get('v')!r} (expected {VERSION})")
    if obj.get("type") not in MESSAGE_TYPES:
        raise IPCError(f"unknown message type {obj.get('type')!r}")
    return obj


class Endpoint:
    """A bound, non-blocking UDP socket with one fixed peer.

    ``receive_all`` drains everything waiting and never blocks, so calling
    it from the control loop costs one syscall when nothing arrived.
    """

    def __init__(self, bind_host: str, bind_port: int, peer_host: str, peer_port: int) -> None:
        self.peer = (peer_host, int(peer_port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((bind_host, int(bind_port)))
        self.sock.setblocking(False)
        self.decode_errors = 0
        self.send_errors = 0
        self.last_error = ""

    def send(self, msg_type: str, body: Dict[str, Any]) -> bool:
        try:
            self.sock.sendto(encode(msg_type, body), self.peer)
            return True
        except (OSError, IPCError) as exc:
            # A missing peer gives ECONNREFUSED on Linux; that is normal
            # while the other process is starting and must not be raised.
            self.send_errors += 1
            self.last_error = f"send {msg_type}: {exc}"
            return False

    def receive_all(self, limit: int = 1024) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for _ in range(limit):
            try:
                data, _addr = self.sock.recvfrom(65535)
            except (BlockingIOError, InterruptedError):
                break
            except OSError as exc:  # e.g. ECONNREFUSED reported on the next recv
                self.last_error = f"recv: {exc}"
                continue
            try:
                out.append(decode(data))
            except IPCError as exc:
                self.decode_errors += 1
                self.last_error = str(exc)
        return out

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def maybe_float(value: Any) -> Optional[float]:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


__all__ = ["VERSION", "IPCError", "Endpoint", "encode", "decode", "MESSAGE_TYPES",
           "TO_BRIDGE", "TO_PERCEPTION", "MAX_DATAGRAM"]
