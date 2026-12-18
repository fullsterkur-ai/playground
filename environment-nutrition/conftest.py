"""Makes this folder importable as `ml.*` / `research.*`, and lets the tests and
the dashboard read the live service code instead of copying it.

Point `ENS_SERVICE_PATH` at a checkout of
fullsterkur-ai/environment-nutrition-service; the default assumes it sits beside
this playground checkout.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SERVICE_ROOT = Path(
    os.getenv("ENS_SERVICE_PATH", ROOT.parents[1] / "environment-nutrition-service")
).expanduser()
if SERVICE_ROOT.is_dir():
    sys.path.insert(0, str(SERVICE_ROOT))
