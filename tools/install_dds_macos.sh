#!/usr/bin/env bash
# Install the Unitree Python SDK and its DDS stack into the deployment environment on macOS.
#
# unitree_sdk2py needs cyclonedds==0.10.2, which has no macOS wheel on PyPI, so the
# CycloneDDS C library is built from the matching tag and the Python binding is
# compiled against it. Everything lands inside this workspace:
#   third_party/cyclonedds            CycloneDDS source, submodule at tag 0.10.2
#   third_party/cyclonedds-install    built C library (CYCLONEDDS_HOME), not tracked
#   third_party/unitree_sdk2_python   SDK submodule on local branch `mac`, installed editable into .venv-deploy
#
# The SDK gets patches/unitree_sdk2_python-macos.patch: RecurrentThread falls back to a
# monotonic loop with short sleep slices where timerfd does not exist (the stock module
# fails to import on macOS, and a plain 20 ms sleep can wake 5-25 ms late there), and
# CRC-32 uses zlib instead of a per-bit Python loop (~1 ms -> ~5 us).
#
# Usage: tools/install_dds_macos.sh            (VENV=... to target another environment)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${VENV:-$ROOT/.venv-deploy}"
THIRD_PARTY="$ROOT/third_party"
CYCLONE_SRC="$THIRD_PARTY/cyclonedds"
CYCLONE_HOME="$THIRD_PARTY/cyclonedds-install"
CYCLONE_COMMIT=9995905bce6c4cf9f740d6438bbf7fcfd1c83dfd   # tag 0.10.2
SDK="$THIRD_PARTY/unitree_sdk2_python"
SDK_COMMIT=814556d15970dd2ecf1c9984e845ca02ab07e206

[ -x "$VENV/bin/python" ] || { echo "missing $VENV; create the deployment environment first (see README)"; exit 1; }

if [ ! -f "$CYCLONE_HOME/lib/libddsc.dylib" ]; then
  [ -e "$CYCLONE_SRC/.git" ] || git -C "$ROOT" submodule update --init --depth 1 third_party/cyclonedds
  test "$(git -C "$CYCLONE_SRC" rev-parse HEAD)" = "$CYCLONE_COMMIT"
  cmake -S "$CYCLONE_SRC" -B "$CYCLONE_SRC/build" \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_INSTALL_PREFIX="$CYCLONE_HOME" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DENABLE_SSL=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
  cmake --build "$CYCLONE_SRC/build" --target install -j "$(sysctl -n hw.ncpu)"
fi

SDK_PATCH="$ROOT/patches/unitree_sdk2_python-macos.patch"
if [ ! -e "$SDK/.git" ]; then
  git -C "$ROOT" submodule update --init third_party/unitree_sdk2_python
  git -C "$SDK" switch --quiet -c mac "$SDK_COMMIT"
fi
git -C "$SDK" merge-base --is-ancestor "$SDK_COMMIT" HEAD
if git -C "$SDK" apply --check "$SDK_PATCH" 2>/dev/null; then
  git -C "$SDK" apply "$SDK_PATCH"
elif ! git -C "$SDK" apply --reverse --check "$SDK_PATCH" 2>/dev/null; then
  echo "cannot apply $SDK_PATCH to $SDK"; exit 1
fi

# --no-cache: the binding records CYCLONEDDS_HOME at build time, so a cached build from
# another location would load the wrong library.
CYCLONEDDS_HOME="$CYCLONE_HOME" VIRTUAL_ENV="$VENV" uv pip install --no-cache --reinstall-package cyclonedds \
  --no-binary cyclonedds "cyclonedds==0.10.2"
VIRTUAL_ENV="$VENV" uv pip install -e "$SDK"

"$VENV/bin/python" - <<'PY'
from importlib.metadata import version
from pathlib import Path
import cyclonedds.__library__ as library
import cyclonedds.domain  # noqa: F401  (loads libddsc)
from unitree_sdk2py.core.channel import ChannelFactoryInitialize  # noqa: F401
from unitree_sdk2py.utils.thread import RecurrentThread  # noqa: F401  (needs the macOS patch)
print("cyclonedds", version("cyclonedds"), "loads", library.library_path)
assert "/third_party/cyclonedds-install/" in str(library.library_path), "binding does not use the workspace build"
print("unitree_sdk2py import ok")
PY
