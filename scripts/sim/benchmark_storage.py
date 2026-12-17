"""Post-process only a newly owned benchmark attempt, after all writers exit."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

MIB = 1024 ** 2


def check_space(folder, reserve_mib, log_mib=None):
    if shutil.disk_usage(folder).free < reserve_mib * MIB:
        raise RuntimeError("benchmark disk reserve reached")
    if log_mib is not None:
        for path in folder.glob("*.log"):
            if path.stat().st_size > log_mib * MIB:
                raise RuntimeError(f"benchmark log budget exceeded: {path.name}")


def digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(MIB), b""):
        h.update(chunk)
    return h.digest()


def compress(path):
    """Never overwrite an archive or unlink the input on a verification error."""
    dest = path.with_name(path.name + ".gz")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        packed = Path(tmp) / "data"
        with path.open("rb") as src, gzip.open(packed, "wb", compresslevel=1) as dst:
            shutil.copyfileobj(src, dst)
        with path.open("rb") as src, gzip.open(packed, "rb") as check:
            if digest(src) != digest(check):
                raise IOError(f"compression mismatch: {path}")
        os.link(packed, dest)
        path.unlink()


def bucket(row):
    if row.get("error") or not row.get("collection"):
        return "incomplete"
    if row["status"]:
        return "failed"
    if not ((row.get("metrics") or {}).get("clock") or {}).get("qualified"):
        return "unqualified"
    return "contact" if row["collection"]["contacts"] else "completed"


def record(stats, row):
    key = json.dumps([row[k] for k in ("case", "policy", "variant")] + [bucket(row)])
    group = stats.setdefault(key, dict(attempts=0, measured=0, pickups=0, representatives=0))
    group["attempts"] += 1
    count = (row.get("collection") or {}).get("final")
    if count is not None:
        group["measured"] += 1
        group["pickups"] += count
    if row.get("representative"):
        group["representatives"] += 1
    return group


def compact(folder, token, representative):
    marker = folder / ".benchmark-owner"
    if (folder.is_symlink() or not marker.is_file() or marker.is_symlink()
            or marker.read_text() != token):
        raise ValueError("unowned benchmark directory")
    files = list(folder.glob("*.log")) + [folder / "resources.jsonl"]
    decisions = folder / "decisions"
    if decisions.is_symlink():
        raise ValueError("unexpected decision log symlink")
    files.extend(decisions.glob("decisions-*.jsonl"))
    for path in files:
        if path.is_file() and not path.is_symlink():
            compress(path)
    # Keep all raw samples (trial.json) and all decision streams. Only
    # discard renderings reproducible from those inputs.
    if (not representative and (folder / "trial.json").is_file()
            and any(decisions.glob("decisions-*.jsonl.gz"))):
        for name in ("replay.html", "replay.webm"):
            path = folder / name
            if path.is_file() and not path.is_symlink():
                path.unlink()
    marker.unlink()
