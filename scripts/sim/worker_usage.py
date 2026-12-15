"""Linux cgroup accounting for the entire local simulation worker."""

from pathlib import Path


def sample(root=Path("/sys/fs/cgroup")):
    try:
        cpu = dict(
            line.split() for line in (root / "cpu.stat").read_text().splitlines()
        )
        quota = (root / "cpu.max").read_text().split()
        return dict(
            cpu_usec=int(cpu["usage_usec"]),
            throttled_usec=int(cpu["throttled_usec"]),
            nr_throttled=int(cpu["nr_throttled"]),
            quota=quota[0],
            period_us=int(quota[1]),
            memory_bytes=int((root / "memory.current").read_text()),
        )
    except (OSError, KeyError, ValueError):
        return None
