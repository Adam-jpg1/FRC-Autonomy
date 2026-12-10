"""One place that knows what a camera image actually IS.

Every consumer -- live capture, replay, calibration, preview, AprilTags
and YOLO -- goes through these functions instead of assuming "HxWx3 BGR".
Three facts drive the design:

* A mono camera may deliver a 2-D array (GREY/Y8), a 16-bit array
  (Y16), an HxWx1 array, or -- very commonly through UVC + MJPG + OpenCV
  -- an HxWx3 array whose three channels are identical.  The last case is
  grayscale even though its shape says colour, so it is DETECTED, never
  assumed from the shape.
* YOLO weights expect a fixed channel count (3 for every Ultralytics
  model this project trains).  Mono input is replicated to 3 channels;
  colour input is passed through untouched so the colour model keeps its
  colour.
* AprilTags want 8-bit single channel.

Nothing here infers ANYTHING about alliance from brightness.  A gray
image has no colour, and this module never pretends otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


class ImageFormatError(ValueError):
    """The array cannot be interpreted as a camera image."""


@dataclass(frozen=True)
class FrameFormat:
    height: int
    width: int
    #: Channels in the ARRAY (1 for a 2-D array).
    channels: int
    dtype: str
    #: True when the content is grayscale, whatever the array shape.
    is_mono: bool
    #: "mono2d" | "mono1ch" | "mono_in_3ch" | "bgr" | "bgra" | "mono16"
    layout: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "height": self.height, "width": self.width, "channels": self.channels,
            "dtype": self.dtype, "is_mono": self.is_mono, "layout": self.layout,
        }


def channels_identical(image: np.ndarray, stride: int = 7, tolerance: int = 2) -> bool:
    """Are the colour channels of an HxWxC image (effectively) identical?

    Checked on a strided subsample, so it costs microseconds on a 1280x800
    frame.  ``tolerance`` absorbs MJPG chroma noise: a gray scene through a
    colour JPEG path differs by a count or two, a real colour scene by far
    more.
    """
    sample = image[::stride, ::stride, :3].astype(np.int16)
    if sample.size == 0:
        return True
    spread = np.max(sample, axis=2) - np.min(sample, axis=2)
    # 99.5th percentile, not max: a handful of JPEG ringing pixels at a
    # sharp edge must not reclassify a gray image as colour.
    return float(np.percentile(spread, 99.5)) <= tolerance


def inspect_frame(image: Any) -> FrameFormat:
    """Describe an image array.  Raises :class:`ImageFormatError` if unusable."""
    if not isinstance(image, np.ndarray):
        raise ImageFormatError(f"expected a numpy array, got {type(image).__name__}")
    if image.ndim == 2:
        h, w = image.shape
        if image.dtype == np.uint16:
            return FrameFormat(h, w, 1, "uint16", True, "mono16")
        _require_uint8(image)
        return FrameFormat(h, w, 1, "uint8", True, "mono2d")
    if image.ndim != 3:
        raise ImageFormatError(f"unsupported image ndim {image.ndim} (shape {image.shape})")
    h, w, c = image.shape
    if c == 1:
        if image.dtype == np.uint16:
            return FrameFormat(h, w, 1, "uint16", True, "mono16")
        _require_uint8(image)
        return FrameFormat(h, w, 1, "uint8", True, "mono1ch")
    _require_uint8(image)
    if c == 3:
        mono = channels_identical(image)
        return FrameFormat(h, w, 3, "uint8", mono, "mono_in_3ch" if mono else "bgr")
    if c == 4:
        mono = channels_identical(image)
        return FrameFormat(h, w, 4, "uint8", mono, "bgra")
    raise ImageFormatError(f"unsupported channel count {c} (shape {image.shape})")


def _require_uint8(image: np.ndarray) -> None:
    if image.dtype != np.uint8:
        raise ImageFormatError(f"unsupported dtype {image.dtype}; expected uint8 or uint16 mono")


def to_gray(image: Any) -> np.ndarray:
    """8-bit, C-contiguous, 2-D grayscale -- what the tag detector needs."""
    fmt = inspect_frame(image)
    if fmt.layout == "mono16":
        plane = image if image.ndim == 2 else image[:, :, 0]
        return np.ascontiguousarray((plane >> 8).astype(np.uint8))
    if fmt.layout == "mono2d":
        return np.ascontiguousarray(image)
    if fmt.layout == "mono1ch":
        return np.ascontiguousarray(image[:, :, 0])
    if fmt.is_mono:
        return np.ascontiguousarray(image[:, :, 0])
    # Real colour: ITU-R BT.601 luma, the same weights cv2.COLOR_BGR2GRAY uses.
    bgr = image[:, :, :3].astype(np.float32)
    gray = 0.114 * bgr[:, :, 0] + 0.587 * bgr[:, :, 1] + 0.299 * bgr[:, :, 2]
    return np.ascontiguousarray(np.clip(gray + 0.5, 0, 255).astype(np.uint8))


def to_model_input(image: Any, required_channels: int = 3) -> np.ndarray:
    """The array the configured weights expect.

    * 3-channel weights + colour image -> the BGR image, untouched.
    * 3-channel weights + any mono image -> gray replicated to 3 channels
      (this is also what the training converter writes for mono datasets).
    * 1-channel weights -> 2-D gray.
    """
    if required_channels == 1:
        return to_gray(image)
    if required_channels != 3:
        raise ImageFormatError(f"unsupported model channel count {required_channels}")
    fmt = inspect_frame(image)
    if fmt.layout == "bgr":
        return image
    if fmt.layout == "bgra":
        if fmt.is_mono:
            return np.repeat(image[:, :, :1], 3, axis=2)
        return np.ascontiguousarray(image[:, :, :3])
    gray = to_gray(image)
    return np.repeat(gray[:, :, None], 3, axis=2)


def to_display_bgr(image: Any) -> np.ndarray:
    """A 3-channel uint8 image for drawing overlays on (preview tools)."""
    return to_model_input(image, 3).copy()


def check_frame_size(
    fmt: FrameFormat, expected_width: Optional[int], expected_height: Optional[int]
) -> Optional[str]:
    """None if the frame matches the calibrated size, else a reason string."""
    if expected_width is None or expected_height is None:
        return None
    if (fmt.width, fmt.height) != (expected_width, expected_height):
        return (
            f"frame is {fmt.width}x{fmt.height} but the camera is calibrated at "
            f"{expected_width}x{expected_height}"
        )
    return None


__all__ = [
    "FrameFormat",
    "ImageFormatError",
    "channels_identical",
    "check_frame_size",
    "inspect_frame",
    "to_display_bgr",
    "to_gray",
    "to_model_input",
]
