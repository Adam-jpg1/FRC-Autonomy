"""Make ``frc_perception`` importable when pytest runs from the repo root.

pytest inserts the rootdir into ``sys.path`` for rootdir-level conftest
files, so this file existing is enough; the explicit insert below keeps it
working when pytest is invoked from elsewhere with an explicit path.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# The NT bridge package lives in nt_bridge/nt_bridge (its own pyproject).
# Put its parent first so ``import nt_bridge`` finds the package rather than
# the outer project directory.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "nt_bridge"))
