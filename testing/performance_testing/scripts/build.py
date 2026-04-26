#!/usr/bin/env python3
"""Build performance benchmark pairs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import shlex
import subprocess
import sys
from pathlib import Path

def harness_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def manifest_path() -> Path:
    return harness_dir() / "benchmarks.json"


def load_manifest() -> list[dict]:
    with manifest_path().open() as f:
        return json.load(f)


def source_for(bench: dict, variant: str) -> Path:
    base = harness_dir() / "sources" / variant
    key = "instrumented_file" if variant == "instrumented" else "baseline_file"
    return base / bench[key]


def output_for(bench: dict, variant: str) -> Path:
    return harness_dir() / "build" / bench["name"] / variant / bench["name"]


def build_one(bench: dict, variant: str, nvcc: str, arch: str, extra: list[str]) -> int:
    src = source_for(bench, variant)
    out = output_for(bench, variant)
    out.parent.mkdir(parents=True, exist_ok=True)
    includes = [
        "-I", str(harness_dir() / "include"),
        "-I", str(harness_dir() / "sources"),
    ]
    cmd = [
        nvcc,
        *shlex.split(arch),
        "-O3",
        "-Wno-deprecated-gpu-targets",
        *includes,
        str(src),
        "-o",
        str(out),
        *extra,
    ]
    print("[build]", bench["name"], variant)
    proc = subprocess.run(cmd, cwd=harness_dir())
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="append", help="Benchmark name to build; may be repeated.")
    parser.add_argument("--variant", choices=["instrumented", "non_instrumented"], action="append")
    parser.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    parser.add_argument("--arch", default=os.environ.get("ARCH", "-gencode=arch=compute_61,code=sm_61"))
    parser.add_argument("--extra-nvcc", default="", help="Extra flags split on whitespace.")
    args = parser.parse_args()

    manifest = load_manifest()
    if shutil.which(args.nvcc) is None:
        print(
            f"error: nvcc compiler '{args.nvcc}' was not found. "
            "Set NVCC=/path/to/nvcc or load the CUDA toolkit module.",
            file=sys.stderr,
        )
        return 127
    selected = set(args.bench or [b["name"] for b in manifest])
    variants = args.variant or ["non_instrumented", "instrumented"]
    extra = shlex.split(args.extra_nvcc)

    rc = 0
    for bench in manifest:
        if bench["name"] not in selected:
            continue
        for variant in variants:
            rc |= build_one(bench, variant, args.nvcc, args.arch, extra)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
