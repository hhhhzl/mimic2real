"""patches/ must hold the current local changes of the submodules: git status does not show them."""

import subprocess
import sys

from mimic2real.upstream import WORKSPACE


def test_patches_match_the_checkouts():
    result = subprocess.run(
        [sys.executable, str(WORKSPACE / "tools/save_patches.py"), "--check"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
