"""WPILib struct payloads the team's robot code publishes on NT.

``DriveState/Pose`` is a ``struct:Pose2d`` and ``DriveState/Speeds`` a
``struct:ChassisSpeeds``.  Both are three little-endian doubles:

* Pose2d = Translation2d(x m, y m) + Rotation2d(value rad), blue-origin field frame
* ChassisSpeeds = (vx m/s, vy m/s, omega rad/s), ROBOT-relative

Decoded here with :mod:`struct` so neither process needs robotpy-wpimath.
Stdlib only.
"""

from __future__ import annotations

import math
import struct
from typing import Tuple

_DDD = struct.Struct("<ddd")
POSE2D_TYPE = "struct:Pose2d"
CHASSIS_SPEEDS_TYPE = "struct:ChassisSpeeds"


class StructDecodeError(ValueError):
    pass


def _ddd(raw: bytes, what: str) -> Tuple[float, float, float]:
    data = bytes(raw)
    if len(data) != _DDD.size:
        raise StructDecodeError(f"{what} payload is {len(data)} bytes; expected {_DDD.size} (24)")
    values = _DDD.unpack(data)
    if not all(math.isfinite(v) for v in values):
        raise StructDecodeError(f"{what} contains a non-finite value: {values}")
    return values  # type: ignore[return-value]


def decode_pose2d(raw: bytes) -> Tuple[float, float, float]:
    """``(x, y, theta)`` from a 24-byte Pose2d struct."""
    return _ddd(raw, "Pose2d")


def encode_pose2d(x: float, y: float, theta: float) -> bytes:
    return _DDD.pack(float(x), float(y), float(theta))


def decode_chassis_speeds(raw: bytes) -> Tuple[float, float, float]:
    """``(vx, vy, omega)`` robot-relative from a 24-byte ChassisSpeeds struct."""
    return _ddd(raw, "ChassisSpeeds")


def encode_chassis_speeds(vx: float, vy: float, omega: float) -> bytes:
    return _DDD.pack(float(vx), float(vy), float(omega))


__all__ = ["CHASSIS_SPEEDS_TYPE", "POSE2D_TYPE", "StructDecodeError", "decode_chassis_speeds",
           "decode_pose2d", "encode_chassis_speeds", "encode_pose2d"]
