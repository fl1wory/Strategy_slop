import sys
from pathlib import Path

# Make `slop_env` importable without installing it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
