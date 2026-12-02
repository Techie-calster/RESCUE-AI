"""Test configuration: point the API at a throw-away database so tests never
touch (or depend on) a real incident store."""

import os
import tempfile

os.environ.setdefault(
    "RESCUE_AI_DB", os.path.join(tempfile.mkdtemp(prefix="rescue_ai_test_"), "api.sqlite"))
