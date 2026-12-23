#!/usr/bin/env bash
# Build the deployment environment on the robot's own computer (Linux; the G1's Jetson Orin is aarch64).
#
# Run it on the robot, inside the checkout that tools/robot_remote.py push-code copied there.
# It needs internet access (uv, Python 3.12, wheels) and cmake plus a C compiler (CycloneDDS).
# Everything it installs stays inside the checkout, so deleting the checkout removes all of it;
# it uses no sudo.
#
#   .uv                              uv itself, the Python it installs and its download cache
#   third_party/cyclonedds-install   CycloneDDS 0.10.2 C library built from third_party/cyclonedds
#   .venv-deploy                     Python 3.12 with tools/robot_requirements.txt, the cyclonedds
#                                    binding compiled against that library, and RoboJuDo-Plus,
#                                    unitree_sdk2_python (with patches/unitree_sdk2_python-macos.patch,
#                                    applied before the copy) and mimic2real installed editable
#
# Usage (on the robot):  bash tools/install_robot_env.sh
#   from another machine: tools/robot_remote.py shell -- bash tools/install_robot_env.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$ROOT/.venv-deploy"
CYCLONE_SRC="$ROOT/third_party/cyclonedds"
CYCLONE_HOME="$ROOT/third_party/cyclonedds-install"
export UV_INSTALL_DIR="$ROOT/.uv/bin" UV_PYTHON_INSTALL_DIR="$ROOT/.uv/python" UV_CACHE_DIR="$ROOT/.uv/cache"
export PATH="$UV_INSTALL_DIR:$PATH"

for tool in cmake cc curl; do
  command -v "$tool" >/dev/null || { echo "missing $tool: install it first"; exit 1; }
done
[ -f "$CYCLONE_SRC/CMakeLists.txt" ] || { echo "no CycloneDDS source in $CYCLONE_SRC: run push-code"; exit 1; }

if [ ! -x "$UV_INSTALL_DIR/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
fi
[ -x "$VENV/bin/python" ] || uv venv --python 3.12 --managed-python "$VENV"

if ! ls "$CYCLONE_HOME"/lib*/libddsc.so >/dev/null 2>&1; then
  cmake -S "$CYCLONE_SRC" -B "$CYCLONE_SRC/build" \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_INSTALL_PREFIX="$CYCLONE_HOME" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DENABLE_SSL=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
  cmake --build "$CYCLONE_SRC/build" --target install -j "$(nproc)"
fi

export VIRTUAL_ENV="$VENV"
uv pip install -r "$ROOT/tools/robot_requirements.txt" \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
# --no-cache: the binding records CYCLONEDDS_HOME at build time.
CYCLONEDDS_HOME="$CYCLONE_HOME" uv pip install --no-cache --reinstall-package cyclonedds \
  --no-binary cyclonedds "cyclonedds==0.10.2"
uv pip install --no-deps -e "$ROOT/third_party/RoboJuDo-Plus" -e "$ROOT/third_party/unitree_sdk2_python" -e "$ROOT"

cd "$ROOT"
"$VENV/bin/python" - <<'PY'
import platform
from importlib.metadata import version

import cyclonedds.__library__ as library
import cyclonedds.domain  # noqa: F401  (loads libddsc)
import onnxruntime
import torch
from unitree_sdk2py.core.channel import ChannelFactoryInitialize  # noqa: F401
from unitree_sdk2py.utils.crc import CRC

import mimic2real.deploy.g1_supermimic_cfg  # noqa: F401  (registers the configs, imports robojudo)

print(platform.machine(), platform.python_version())
print("cyclonedds", version("cyclonedds"), "loads", library.library_path)
assert "/third_party/cyclonedds-install/" in str(library.library_path), "binding does not use the checkout's build"
print("torch", torch.__version__, "onnxruntime", onnxruntime.__version__)
print("CRC library", CRC().crc_lib)  # the SDK's compiled CRC for this machine
print("imports ok")
PY
