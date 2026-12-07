"""A benchmark that runs gradchain, GEPA and TextGrad on the same tasks."""

import os
import tempfile
from pathlib import Path

# TextGrad opens a log file in the working directory when it is imported. Point it elsewhere.
os.environ.setdefault("TEXTGRAD_LOG_DIR", str(Path(tempfile.gettempdir()) / "textgrad"))
