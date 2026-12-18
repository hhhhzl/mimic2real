"""Save the local changes of the patched submodules to patches/, or check that they are saved.

Two upstream checkouts carry changes that cannot live outside them. They stay uncommitted
there, and .gitmodules sets ``ignore = dirty`` for both, so git does not show them in this
repository: run this after editing either checkout. ``--check`` writes nothing and exits 1
when a patch is out of date (tests/test_patches.py runs it).

Usage: python tools/save_patches.py [--check]
"""

import argparse
import subprocess
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
PATCHES = {
    "supermimic_mjlab": "supermimic_mjlab-mac.patch",
    "unitree_sdk2_python": "unitree_sdk2_python-macos.patch",
}


def git(repo: Path, *args: str, ok: tuple[int, ...] = (0,)) -> bytes:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=False)
    if result.returncode not in ok:
        sys.exit(f"git {' '.join(args)} failed in {repo}:\n{result.stderr.decode()}")
    return result.stdout


def local_changes(repo: Path) -> bytes:
    """Changes to tracked files, then every new file that is not ignored."""
    patch = git(repo, "diff", "--binary", "HEAD")
    new_files = git(repo, "ls-files", "--others", "--exclude-standard", "-z").decode().split("\0")
    for name in filter(None, new_files):
        patch += git(repo, "diff", "--binary", "--no-index", "/dev/null", name, ok=(0, 1))
    return patch


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only compare; exit 1 if a patch is out of date")
    args = parser.parse_args()

    stale = []
    for name, patch_name in PATCHES.items():
        changes = local_changes(WORKSPACE / "third_party" / name)
        path = WORKSPACE / "patches" / patch_name
        if path.is_file() and path.read_bytes() == changes:
            print(f"{patch_name}: up to date")
        elif args.check:
            stale.append(patch_name)
            print(f"{patch_name}: differs from third_party/{name}; run python tools/save_patches.py")
        elif not changes:
            sys.exit(f"third_party/{name} has no local changes; not overwriting {patch_name} with an empty patch")
        else:
            path.write_bytes(changes)
            print(f"{patch_name}: saved")
    sys.exit(1 if stale else 0)


if __name__ == "__main__":
    main()
