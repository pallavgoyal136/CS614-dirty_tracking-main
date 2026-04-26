# Correctness Test Suite

This directory contains the submission-ready correctness suite for the dirty-tracking implementation. The goal is to replace the older ad hoc test binaries in `testing/` with one uniform runner, shared helpers, and category-based suite files.

## Interface

Everything builds into one binary:

```bash
cd testing/correctness_testing
make
make list
make run
sudo env LD_LIBRARY_PATH=/home/cs614/data/NVIDIA-Linux-x86_64-575.51.03:/usr/local/cuda/lib64 \
    ./bin/uvm_dt_correctness --suite basic --test gpu-sparse-write
```

The Makefile defaults to `sm_61`. To override it:

```bash
make CUDA_ARCH=sm_70
```

Supported runner flags:

- `--list`
- `--suite <name>`
- `--test <name>`
- `--kind strict|probe|all`

`strict` tests assert intended behavior and should pass on a correct implementation.
`probe` tests document behavior that is useful to observe but may be version- or implementation-dependent.

## File Layout

### Runner and shared code

- `main.cu`
  - single entry point
  - enumerates all suites
  - applies uniform CLI filtering
  - prints pass/fail summary

- `common/uvm_dt_ioctl.h`
  - local copy of the dirty-tracking ioctl numbers and structs used by this suite

- `common/uvm_dt_test_common.h`
  - shared UVM fd discovery
  - shared enable/disable/reset/query wrappers
  - shared CUDA helpers
  - shared bitmap and assertion helpers
  - shared managed-allocation helpers

- `common/suites.h`
  - declarations for all suite arrays

### Suite files

- `suite_basic.cu`
  - core lifecycle and exact-bitmap correctness
  - lazy enable on untouched allocations
  - CPU writes
  - GPU writes
  - mixed CPU/GPU epochs
  - repeated query stability
  - reset epoch behavior
  - reads staying clean
  - repeated writes to the same page

- `suite_validation.cu`
  - ioctl validation and boundary behavior
  - unaligned base/length
  - zero length
  - null query bitmap
  - undersized and oversized query bitmaps
  - query after disable
  - disable without enable
  - non-managed range behavior

- `suite_migration.cu`
  - migration- and hint-related correctness
  - `cudaMemPrefetchAsync` to CPU/GPU
  - prefetch ping-pong
  - prefetch after reset
  - `cudaMemAdviseSetReadMostly`
  - `cudaMemAdviseSetPreferredLocation`
  - `cudaMemAdviseSetAccessedBy`
  - `cudaMemset` probe on managed memory
  - lazy prefetch before enable

- `suite_concurrency.cu`
  - thread/interleaving coverage
  - query while a CPU writer is active
  - reset storms
  - parallel activity on independent allocations
  - CPU/GPU same-page collisions
  - parallel exact final dirty set
  - enable during in-flight GPU write

- `suite_coverage_gaps.cu`
  - new coverage that was not well represented in the older files
  - writes after disable not being newly tracked
  - query clearing a caller bitmap pre-filled with junk bits
  - isolation across many small allocations
  - lazy enable followed by GPU first-touch
  - disable + re-enable starting a fresh epoch
  - dense writes collapsing to unique dirty-page counts

### Automation

- `Makefile`
  - `make`
  - `make list`
  - `make run`
  - `make run-probes`

- `scripts/build.sh`
  - build wrapper around `make all`

- `scripts/run_all.sh`
  - run the whole suite or a chosen kind
  - example: `./scripts/run_all.sh strict`

- `scripts/run_one.sh`
  - run a single named test
  - example: `./scripts/run_one.sh basic cpu-sparse-write`

The run targets export:

- `NVIDIA_UVM_LIB_DIR=/home/cs614/data/NVIDIA-Linux-x86_64-575.51.03`
- `CUDA_LIB_DIR=/usr/local/cuda/lib64`

You can override either variable on the command line if your machine uses a different layout.

## Why this layout

- One uniform interface for submission
- Shared helpers live in one place instead of being copied into every test file
- Old repeated test ideas are consolidated by behavior category
- New coverage lives beside the old coverage instead of becoming another one-off binary

## Notes

- These tests assume the modified `nvidia-uvm` module is loaded.
- Many test runs require `sudo` because they need the active UVM device fd.
- The suite is intentionally separated into `strict` and `probe` tests so you can choose whether to prioritize deterministic pass/fail or broader exploratory coverage.
