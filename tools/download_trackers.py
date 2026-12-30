"""Download the public G1 weights of MimicNow, PartyMimic and BlinkMimic 2 into policies/<method>/.

  mimicnow    github.com/wangyenjen/MimicNow      code Apache-2.0; trained on BONES-SEED, whose licence covers the
                                                  data
  partymimic  github.com/Roboparty/PartyMimic     code MIT; the weights follow the licences of the motions they were
                                                  trained on, some of them non-commercial
  blinkmimic  github.com/jyl681/blinkmimic2       code MIT; the weights are CC BY-NC 4.0 (non-commercial), with credit
                                                  to Bones Studio

Read each project's THIRD_PARTY_NOTICES.md before using its weights. The files are not redistributed here:
they come from the projects' own pages, at the version this loader was checked with, and their SHA-256 must
match. BlinkMimic (the first) and XMimic publish no weights: train them with their code, and give the
checkpoint with --checkpoint.

Usage:
  .venv-deploy/bin/python tools/download_trackers.py                 # all three
  .venv-deploy/bin/python tools/download_trackers.py mimicnow
"""

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

POLICIES = Path(__file__).resolve().parents[1] / "policies"
GITHUB = "https://github.com"
WEIGHTS = {
    "mimicnow": (
        f"{GITHUB}/wangyenjen/MimicNow/raw/bda1f1ca2e21a39ae87e446f6bb06f0c6dfe8f70/checkpoints/mimicnow_seed0.pt",
        "1afd6a425b64dde70aefd10e97fbd6a4d56d82ae0b8a2361b70eb964608b4069"),
    "partymimic": (
        f"{GITHUB}/Roboparty/PartyMimic/raw/b8836053acb2f096477b896dd5231e498f073aa9/checkpoints/g1_mlp.pt",
        "0ea7ee91901c123a9768e17783e09e6c18c9c5193ed26a687db1ba01e2123f4b"),
    "blinkmimic": (
        f"{GITHUB}/jyl681/blinkmimic2/releases/download/v1.0.0/blinkmimic2_seed1.pt",
        "e34b5af2bb432ef764ff8c8f841ec332741636df36ef90277c7a1963dcd9fbde"),
}


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(method, folder=POLICIES):
    url, expected = WEIGHTS[method]
    path = Path(folder) / method / url.rsplit("/", 1)[1]
    if path.is_file() and sha256(path) == expected:
        return path, False
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as source, open(part, "wb") as target:
            while block := source.read(1 << 20):
                target.write(block)
        if (found := sha256(part)) != expected:
            raise ValueError(f"{url}: SHA-256 {found}, expected {expected}")
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    return path, True


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("methods", nargs="*", metavar="method", help=f"{', '.join(WEIGHTS)}; default: all")
    methods = parser.parse_args().methods or list(WEIGHTS)
    if unknown := set(methods) - set(WEIGHTS):
        parser.error(f"unknown: {', '.join(sorted(unknown))}")
    failed = False
    for method in methods:
        try:
            path, new = download(method)
            print(f"{method}: {path} ({'downloaded' if new else 'already there'})")
        except (OSError, ValueError) as exc:
            failed = True
            print(f"{method}: {exc}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
