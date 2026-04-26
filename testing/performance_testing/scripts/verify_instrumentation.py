#!/usr/bin/env python3
"""Static checks for dirty-tracking benchmark insertions."""

from __future__ import annotations

import json
import re
from pathlib import Path

def harness_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def manifest_path() -> Path:
    return harness_dir() / "benchmarks.json"


def load_manifest() -> list[dict]:
    with manifest_path().open() as f:
        return json.load(f)


def check_source(path: Path) -> list[str]:
    text = path.read_text()
    active_text = "\n".join(line.split("//", 1)[0] for line in text.splitlines())
    issues: list[str] = []
    if "/home/" in text and "uvm_dirty_tracking_helpers.h" in text:
        issues.append("uses an absolute dirty-tracking helper include")
    if "../../../testing/uvm_dirty_tracking_helpers.h" in text and "synthetic_benchmarks" in str(path):
        issues.append("synthetic benchmark helper include climbs one directory too far")
    if "uvm_dt_" in active_text and "uvm_dt_init()" not in active_text:
        issues.append("uses dirty-tracking helpers but does not call uvm_dt_init()")
    if "cudaMallocManaged(&c" in active_text and "uvm_dt_enable(c" not in active_text and "vector_add" in path.name:
        issues.append("vector_add writes c on GPU but c dirty tracking is disabled/commented")
    if re.search(r"if\s*\(argc\s*!=\s*2\)", text) and re.search(r"get_hints|GET_", text):
        issues.append("strict argc check may reject benchmark hint flags")
    return issues


def main() -> int:
    manifest = load_manifest()
    any_issue = False
    for bench in manifest:
        path = harness_dir() / "sources" / "instrumented" / bench["instrumented_file"]
        if not path.exists():
            any_issue = True
            print(f"{bench['name']}:")
            print(f"  - missing instrumented source: {path}")
            continue
        issues = check_source(path)
        if issues:
            any_issue = True
            print(f"{bench['name']}:")
            for issue in issues:
                print(f"  - {issue}")
    if not any_issue:
        print("No static instrumentation issues found.")
    return 1 if any_issue else 0


if __name__ == "__main__":
    raise SystemExit(main())
