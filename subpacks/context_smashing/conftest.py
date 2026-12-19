"""Make the subpack root importable when pytest is run from ``subpacks/context_smashing``."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
