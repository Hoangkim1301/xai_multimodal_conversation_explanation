"""Keep tests away from the developer's saved settings in ``~/.simxai``."""

import os
import tempfile

# Set before any test imports src.config.settings; subprocesses started by tests inherit it.
os.environ["SIMXAI_DATA_DIR"] = tempfile.mkdtemp(prefix="simxai-test-")
