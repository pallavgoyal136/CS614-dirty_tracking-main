#!/usr/bin/env python3
"""Run paired benchmarks repeatedly and summarize timings."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

def harness_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def manifest_path() -> Path:
    return harness_dir() / "benchmarks.json"


def load_manifest() -> list[dict]:
    with manifest_path().open() as f:
        return json.load(f)


def exe_for(bench: dict, variant: str) -> Path:
    return harness_dir() / "build" / bench["name"] / variant / bench["name"]


def run_one(bench: dict, variant: str, args: list[str], timeout: int) -> dict:
    exe = exe_for(bench, variant)
    start = time.perf_counter()
    proc = subprocess.run(
        [str(exe), *args],
        cwd=harness_dir(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )
    wall = time.perf_counter() - start
    return {
        "benchmark": bench["name"],
        "suite": bench["suite"],
        "variant": variant,
        "args": " ".join(args),
        "returncode": proc.returncode,
        "wall_seconds": wall,
        "reported_timing": extract_timing_lines(proc.stdout),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def extract_timing_lines(stdout: str) -> str:
    timing_lines = []
    for line in stdout.splitlines():
        if re.search(r"(\d+(?:\.\d+)?)\s*s(ec(?:onds?)?)?\b", line, re.IGNORECASE):
            timing_lines.append(line.strip())
    return " | ".join(timing_lines[:8])


def summarize(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["benchmark"], row["variant"]), []).append(row)

    summaries = []
    for (bench, variant), attempts in sorted(grouped.items()):
        values = [row["wall_seconds"] for row in attempts if row["returncode"] == 0]
        failed = len(attempts) - len(values)
        summary = {
            "benchmark": bench,
            "variant": variant,
            "runs_total": len(attempts),
            "runs_ok": len(values),
            "runs_failed": failed,
            "avg_wall_seconds": "",
            "median_wall_seconds": "",
            "stdev_wall_seconds": "",
            "min_wall_seconds": "",
            "max_wall_seconds": "",
        }
        if values:
            summary.update({
                "avg_wall_seconds": statistics.mean(values),
                "median_wall_seconds": statistics.median(values),
                "stdev_wall_seconds": statistics.stdev(values) if len(values) > 1 else 0.0,
                "min_wall_seconds": min(values),
                "max_wall_seconds": max(values),
            })
        summaries.append({
            **summary,
        })

    by_bench = {}
    for item in summaries:
        by_bench.setdefault(item["benchmark"], {})[item["variant"]] = item
    for bench, variants in by_bench.items():
        base = variants.get("non_instrumented")
        inst = variants.get("instrumented")
        if (
            base and inst
            and isinstance(base["avg_wall_seconds"], float)
            and isinstance(inst["avg_wall_seconds"], float)
            and base["avg_wall_seconds"] > 0
        ):
            overhead = inst["avg_wall_seconds"] / base["avg_wall_seconds"]
            base["instrumented_overhead_x"] = overhead
            inst["instrumented_overhead_x"] = overhead
    return summaries


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, summaries: list[dict]) -> None:
    lines = [
        "# Benchmark Timing Summary",
        "",
        "| benchmark | variant | total | ok | failed | avg wall s | median wall s | stdev s | overhead x |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        overhead = row.get("instrumented_overhead_x")
        avg = f"{row['avg_wall_seconds']:.6f}" if isinstance(row["avg_wall_seconds"], float) else ""
        median = f"{row['median_wall_seconds']:.6f}" if isinstance(row["median_wall_seconds"], float) else ""
        stdev = f"{row['stdev_wall_seconds']:.6f}" if isinstance(row["stdev_wall_seconds"], float) else ""
        overhead_text = f"{overhead:.3f}" if overhead is not None else ""
        lines.append(
            f"| {row['benchmark']} | {row['variant']} | {row['runs_total']} | "
            f"{row['runs_ok']} | {row['runs_failed']} | {avg} | {median} | "
            f"{stdev} | {overhead_text} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="append", help="Benchmark name to run; may be repeated.")
    parser.add_argument("--variant", choices=["instrumented", "non_instrumented"], action="append")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--small", action="store_true", help="Use small smoke-test arguments from the manifest.")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    manifest = load_manifest()
    selected = set(args.bench or [b["name"] for b in manifest])
    variants = args.variant or ["non_instrumented", "instrumented"]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else harness_dir() / "results" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for bench in manifest:
        if bench["name"] not in selected:
            continue
        bench_args = bench["small_args" if args.small else "default_args"]
        for variant in variants:
            for _ in range(args.warmups):
                run_one(bench, variant, bench_args, args.timeout)
            for run_idx in range(1, args.runs + 1):
                print(f"[run] {bench['name']} {variant} run {run_idx}/{args.runs}")
                row = run_one(bench, variant, bench_args, args.timeout)
                row["run"] = run_idx
                rows.append(row)
                log_base = out_dir / "logs" / bench["name"] / variant / f"run_{run_idx}"
                log_base.parent.mkdir(parents=True, exist_ok=True)
                (log_base.with_suffix(".stdout.txt")).write_text(row["stdout"])
                (log_base.with_suffix(".stderr.txt")).write_text(row["stderr"])

    raw_fields = [
        "benchmark", "suite", "variant", "run", "args", "returncode",
        "wall_seconds", "reported_timing",
    ]
    write_csv(out_dir / "raw_runs.csv", rows, raw_fields)

    summaries = summarize(rows)
    summary_fields = [
        "benchmark", "variant", "runs_total", "runs_ok", "runs_failed", "avg_wall_seconds",
        "median_wall_seconds", "stdev_wall_seconds", "min_wall_seconds",
        "max_wall_seconds", "instrumented_overhead_x",
    ]
    write_csv(out_dir / "summary.csv", summaries, summary_fields)
    write_markdown(out_dir / "summary.md", summaries)
    print(f"Wrote results to {out_dir}")
    return 0 if all(r["returncode"] == 0 for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
