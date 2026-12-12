"""``python -m nt_bridge --profile frc_7447`` (Python 3.11+, pyntcore installed)."""

from __future__ import annotations

import argparse
import logging
import sys

from frc_perception.config import PROFILES, load_config
from frc_perception.nt_io import NT_AVAILABLE, nt_status

from .bridge import Bridge, run


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default=None)
    parser.add_argument("--server", default=None, help="NT server host (default: team roboRIO)")
    parser.add_argument("--team", type=int, default=None)
    parser.add_argument("--period", type=float, default=None, help="loop period, s")
    parser.add_argument("--sim-truth", action="store_true",
                        help="SIMULATION ONLY: forward Sim/* ground truth for the sim camera")
    args = parser.parse_args(argv)
    if args.sim_truth and args.server not in ("127.0.0.1", "::1", "localhost"):
        parser.error("simulated camera truth requires an explicit loopback --server")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not NT_AVAILABLE:
        logging.error("cannot start: %s (the bridge needs Python 3.11+ with pyntcore==2026.2.2)",
                      nt_status())
        return 2
    cfg = load_config(args.profile).networktables
    if args.server is not None:
        cfg.server_override = args.server
    if args.team is not None:
        cfg.team_number = args.team
    if args.sim_truth:
        cfg.read_sim_truth = True
    try:
        run(Bridge(cfg), args.period or cfg.bridge_loop_period_s)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
