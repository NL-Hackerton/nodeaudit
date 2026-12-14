"""Package the repository into a self-contained Kaggle script kernel.

The kernel extracts the embedded source tree, installs the few extra
dependencies, runs the given shell steps, and leaves everything under
/kaggle/working/out for `kaggle kernels output`.

Usage:
    python scripts/kaggle_build.py --slug <user>/<kernel-slug> --title "..." \
        --steps steps.sh --out <kernel dir> [--include results/<run>/transcripts]
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"results", "__pycache__", ".venv", ".git"}

RUNNER = '''\
import base64, io, os, subprocess, sys, tarfile
PAYLOAD = "{payload}"
os.makedirs("/kaggle/working/src", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD))).extractall("/kaggle/working/src")
os.chdir("/kaggle/working/src")
STEPS = {steps!r}
log = open("/kaggle/working/steps.log", "w")
for line in STEPS.splitlines():
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    print("+ " + line, flush=True)
    log.write("+ " + line + "\\n"); log.flush()
    r = subprocess.run(["bash", "-lc", line])
    log.write(f"exit {{r.returncode}}\\n"); log.flush()
    if r.returncode != 0 and not line.rstrip().endswith("|| true"):
        sys.exit(r.returncode)
'''


def pack(include: list[Path]) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path in sorted(ROOT.rglob("*")):
            rel = path.relative_to(ROOT)
            if path.is_dir() or any(part in SKIP_DIRS for part in rel.parts):
                continue
            tar.add(path, arcname=str(rel))
        for extra in include:
            for path in sorted(extra.rglob("*")) if extra.is_dir() else [extra]:
                if path.is_file():
                    tar.add(path, arcname=str(path.resolve().relative_to(ROOT)))
    return base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--steps", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--include", type=Path, nargs="*", default=[])
    ap.add_argument("--accelerator", default="NvidiaTeslaT4")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    code = RUNNER.format(payload=pack(args.include), steps=args.steps.read_text())
    (args.out / "run.py").write_text(code)
    meta = {
        "id": args.slug,
        "title": args.title,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": args.accelerator,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"kernel written to {args.out} ({len(code) // 1024} KiB)")


if __name__ == "__main__":
    main()
