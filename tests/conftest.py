"""Keep test runs from writing decision logs into the repository."""

import os
import tempfile

os.environ.setdefault(
    "FRC_DECISION_LOG_DIR", os.path.join(tempfile.gettempdir(), "frc-test-decision-logs")
)
