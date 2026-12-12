"""Copy the team's PathPlanner navgrid into this repo's data directory (K8).

    python scripts/sync_navgrid.py --team-repo ../2026-rebuilt

Validates the file with the same loader the planner uses, writes it to
``data/fields/navgrid_7447.json`` (the frc_7447 profile's
navigation.navgrid_path) and prints its size and sha256.  The copy is not
committed (.gitignore): it belongs to the team's repository and changes
with it -- re-run this after they edit the navgrid.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from frc_perception.navgrid import NavGridError, load_navgrid  # noqa: E402

REL = os.path.join("src", "main", "deploy", "pathplanner", "navgrid.json")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--team-repo", required=True, help="checkout of ronin7447/2026-rebuilt")
    parser.add_argument("--out", default=os.path.join("data", "fields", "navgrid_7447.json"))
    args = parser.parse_args(argv)
    src = os.path.join(args.team_repo, REL)
    try:
        nav = load_navgrid(src)
    except FileNotFoundError:
        print(f"no navgrid at {src}", file=sys.stderr)
        return 1
    except NavGridError as exc:
        print(f"invalid navgrid {src}: {exc}", file=sys.stderr)
        return 1
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    shutil.copyfile(src, args.out)
    print(f"{args.out}: {nav.cols} x {nav.rows} cells of {nav.node_m} m, "
          f"{nav.blocked_count} blocked, field {nav.length_m} x {nav.width_m} m, "
          f"sha256 {nav.source['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
