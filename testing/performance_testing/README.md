# Performance Testing Harness

This folder builds and runs paired benchmark variants:

- `sources/non_instrumented`: baseline benchmark sources.
- `sources/instrumented`: dirty-tracking benchmark sources.
- `include`: local copies of helper headers needed to build the sources.
- `build`: compiled executables.
- `results`: raw logs, per-run CSV, and summary CSV/Markdown.

## Quick Start

```bash
cd testing/performance_testing
make verify
make smoke
make run
```

Use `make smoke` for one small run per benchmark. Use `make run` for repeated
timing with the default sizes in `benchmarks.json`.

You can also call the scripts directly:

```bash
python3 scripts/build.py --bench vector_add
python3 scripts/run_benchmarks.py --bench vector_add --runs 10 --warmups 2
```

Set `NVCC` or `ARCH` if the default compiler or `sm_61` target is not right for
the machine:

```bash
NVCC=/usr/local/cuda/bin/nvcc ARCH='-gencode=arch=compute_80,code=sm_80' make run
```

## Arguments

Command-line arguments are defined per benchmark in `benchmarks.json`.
Synthetic benchmarks keep their native argument style:

- `vector_add`: positional Mi-elements.
- `vector_mul`: positional matrix dimension.
- `cpu_init`: `-mb`, stride, and related flags.
- `int_set_uvm`: `-mb`, stride, iteration, and related flags.

Polybench entries use the positional target-byte argument that the modified
sources parse.

## Current Static Findings

Run this any time after changing instrumentation:

```bash
make verify
```

The verifier checks common mistakes in the local instrumented copies: absolute
helper includes, broken relative helper includes, dirty-tracking calls without
initialization, and arrays that are written but not tracked.
