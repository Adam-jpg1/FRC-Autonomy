#!/usr/bin/env python3
"""Install the OFFICIAL WPILib 2026 REBUILT AprilTag layout, pinned and verified.

    python scripts/download_field_layout.py --variant welded
    python scripts/download_field_layout.py --variant andymark
    python scripts/download_field_layout.py --from-file ~/wpilib/2026/.../2026-rebuilt-welded.json
    python scripts/download_field_layout.py --validate-only

WHAT IS PINNED
--------------
FRC 2026 (REBUILT) has two official field builds with slightly different
dimensions, and WPILib ships one layout per build:

=========  ==========================  ====================  ====
variant    file                        field (m)             tags
=========  ==========================  ====================  ====
welded     2026-rebuilt-welded.json    16.541 x 8.069        32
andymark   2026-rebuilt-andymark.json  16.518 x 8.043        32
=========  ==========================  ====================  ====

Source: github.com/wpilibsuite/allwpilib, tag ``v2026.2.2`` (commit
``7ca35e5678cf32caec6a1a866ca51d0136c4c398``), directory
``apriltag/src/main/native/resources/edu/wpi/first/apriltag/``.  The
download URL uses the COMMIT, not ``main`` (on ``main`` the files have
moved for 2027), and the bytes must match the pinned sha256 or nothing is
written.  The v1 script guessed ``2026-reefscape-welded.json``, a file that
never existed (Reefscape was 2025).

Ask the event which build the field is; if you do not know, ``welded`` is
the common one, but the difference is ~2.3 cm in length, so do ask.

``--from-file`` accepts any local copy (WPILib install, robotpy package,
a teammate's laptop): it is identified by hash and reported as
``2026-rebuilt-welded``, ``2026-rebuilt-andymark`` or UNRECOGNIZED.  An
unrecognized file is refused unless ``--allow-unrecognized`` is given.

A provenance file ``<destination>.source.json`` records variant, sha256 and
source.  A wrong tag layout is worse than none: the robot would localize
confidently to the wrong place.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from frc_perception.config import load_config  # noqa: E402
from frc_perception.field_map import (  # noqa: E402
    KNOWN_LAYOUTS,
    FieldLayoutError,
    identify_layout,
    parse_field_layout,
)

COMMIT = "7ca35e5678cf32caec6a1a866ca51d0136c4c398"
TAG = "v2026.2.2"
RESOURCE_DIR = "apriltag/src/main/native/resources/edu/wpi/first/apriltag"
VARIANTS = {
    "welded": "2026-rebuilt-welded",
    "andymark": "2026-rebuilt-andymark",
}


def pinned(variant: str):
    name = VARIANTS[variant]
    for digest, info in KNOWN_LAYOUTS.items():
        if info["variant"] == name:
            url = f"https://raw.githubusercontent.com/wpilibsuite/allwpilib/{COMMIT}/{RESOURCE_DIR}/{info['file']}"
            return digest, info, url
    raise KeyError(variant)


def check_layout(data: bytes, path_label: str, allow_unrecognized: bool):
    """Validate bytes.  Returns (field_map, digest, variant) or raises."""
    digest, variant = identify_layout(data)
    payload = json.loads(data.decode("utf-8"))
    field_map = parse_field_layout(payload, source_path=path_label)
    if variant == "unrecognized":
        if not allow_unrecognized:
            raise FieldLayoutError(
                f"sha256 {digest} is not a known official 2026 REBUILT layout "
                "(use --allow-unrecognized only for a layout you have verified yourself)")
    else:
        info = KNOWN_LAYOUTS[digest]
        if len(field_map.tags) != info["tags"] or abs(field_map.length_m - info["length_m"]) > 1e-6 \
                or abs(field_map.width_m - info["width_m"]) > 1e-6:
            raise FieldLayoutError("hash matched but contents differ from the pinned summary")
    if sorted(field_map.tags) != list(range(1, len(field_map.tags) + 1)):
        print(f"  NOTE: tag ids are not 1..N: {field_map.tag_ids}")
    return field_map, digest, variant


def summarize(field_map, digest: str, variant: str) -> None:
    print(f"  variant     : {variant}")
    print(f"  sha256      : {digest}")
    print(f"  tags        : {len(field_map.tags)}  ids {field_map.tag_ids[0]}..{field_map.tag_ids[-1]}")
    print(f"  field size  : {field_map.length_m:.4f} m x {field_map.width_m:.4f} m")
    print("  Tag SIZE is not in this file: confirm localization.apriltag.tag_size_m against the game manual.")


def install(data: bytes, destination: str, source: str, allow_unrecognized: bool) -> int:
    try:
        field_map, digest, variant = check_layout(data, destination, allow_unrecognized)
    except (FieldLayoutError, ValueError) as exc:
        print(f"FAIL: {exc}")
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(destination)), exist_ok=True)
    with open(destination, "wb") as handle:
        handle.write(data)
    with open(destination + ".source.json", "w", encoding="utf-8") as handle:
        json.dump({"variant": variant, "sha256": digest, "source": source,
                   "installed_unix": time.time(),
                   "pinned": {"repo": "wpilibsuite/allwpilib", "tag": TAG, "commit": COMMIT}}, handle, indent=2)
    print(f"OK: wrote {destination}")
    summarize(field_map, digest, variant)
    return 0


def main() -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default=None,
                        help="which official field build (required to download)")
    parser.add_argument("--from-file", help="install a local copy (identified by hash)")
    parser.add_argument("--validate-only", action="store_true", help="check the installed file")
    parser.add_argument("--destination", default=cfg.localization.apriltag.field_layout_path)
    parser.add_argument("--allow-unrecognized", action="store_true")
    args = parser.parse_args()

    if args.validate_only:
        try:
            with open(args.destination, "rb") as handle:
                data = handle.read()
            field_map, digest, variant = check_layout(data, args.destination, True)
        except (OSError, FieldLayoutError, ValueError) as exc:
            print(f"FAIL: {exc}")
            return 1
        print(f"OK: {args.destination}")
        summarize(field_map, digest, variant)
        if variant == "unrecognized":
            print("  WARNING: not a pinned official layout.")
            return 2
        return 0

    if args.from_file:
        with open(args.from_file, "rb") as handle:
            data = handle.read()
        _digest, variant = identify_layout(data)
        if args.variant and variant != VARIANTS[args.variant]:
            print(f"FAIL: --variant {args.variant} requested but {args.from_file} is {variant}")
            return 1
        return install(data, args.destination, f"file:{os.path.abspath(args.from_file)}", args.allow_unrecognized)

    if not args.variant:
        print("Choose the field build: --variant welded  or  --variant andymark  (ask the event).")
        return 1
    digest, info, url = pinned(args.variant)
    print(f"downloading {info['file']} pinned at {TAG} ({COMMIT[:12]})\n  {url}")
    try:
        with urllib.request.urlopen(url, timeout=20) as response:
            data = response.read()
    except (urllib.error.URLError, OSError) as exc:
        print(f"FAIL: download failed: {exc}\n"
              f"Offline? Copy {info['file']} from your WPILib 2026 install and use --from-file.")
        return 1
    if hashlib.sha256(data).hexdigest() != digest:
        print("FAIL: downloaded bytes do not match the pinned sha256; nothing written.")
        return 1
    return install(data, args.destination, url, False)


if __name__ == "__main__":
    sys.exit(main())
