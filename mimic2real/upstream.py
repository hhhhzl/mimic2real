"""Locations of the upstream checkouts (git submodules under third_party/) and import access to supermimic_mjlab.

supermimic_mjlab ships its code as a top-level package named ``src``, so it is
imported from its checkout root instead of being installed into the venv.
"""

import subprocess
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
THIRD_PARTY = WORKSPACE / "third_party"
SUPERMIMIC_ROOT = THIRD_PARTY / "supermimic_mjlab"
ROBOJUDO_ROOT = THIRD_PARTY / "RoboJuDo-Plus"
ASSETS = WORKSPACE / "assets"
DATA = WORKSPACE / "data"

LAFAN_CSV_DIR = DATA / "lafan1" / "g1"
LAFAN_NPZ_DIR = SUPERMIMIC_ROOT / "src/assets/motions/g1/lafan1_npz"
RELEASED_POLICY = SUPERMIMIC_ROOT / "checkpoints/best/policy_best.pt"


def use_supermimic() -> Path:
    """Make ``import src.tasks.supermimic...`` resolve to the third_party checkout."""
    if not (SUPERMIMIC_ROOT / "src/tasks/supermimic").is_dir():
        raise FileNotFoundError(f"supermimic_mjlab checkout not found at {SUPERMIMIC_ROOT}")
    root = str(SUPERMIMIC_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return SUPERMIMIC_ROOT


def git_commit(repo: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
