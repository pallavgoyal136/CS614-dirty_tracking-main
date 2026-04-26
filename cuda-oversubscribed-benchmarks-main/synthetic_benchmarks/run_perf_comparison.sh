#!/bin/bash
# run_perf_comparison.sh
# Runs original vs dirty-tracking-instrumented versions of 4 synthetic benchmarks
# and saves all output to a timestamped log file.
#
# Usage:
#   ./run_perf_comparison.sh [--skip-build] [--quick]
#
# Options:
#   --skip-build   Skip make (binaries must already exist)
#   --quick        Smaller parameter set for a fast sanity-check run
#
# Output: perf_results_<timestamp>.txt in the same directory

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

SKIP_BUILD=0
QUICK=0
for arg in "$@"; do
    case $arg in
        --skip-build) SKIP_BUILD=1 ;;
        --quick)      QUICK=1 ;;
    esac
done

OUTFILE="$SCRIPT_DIR/perf_results_$(date +%Y%m%d_%H%M%S).txt"
echo "Logging to: $OUTFILE"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
log()    { echo "$*" | tee -a "$OUTFILE"; }
sep()    { log ""; log "$(printf '=%.0s' {1..72})"; log "$*"; log "$(printf '=%.0s' {1..72})"; }
subsep() { log ""; log "--- $* ---"; }

run_bench() {
    local label="$1"; shift
    local bin="$1";   shift
    subsep "$label"
    if [[ ! -x "$bin" ]]; then
        log "SKIP: $bin not found (run 'make tracked' or 'make base')"
        return
    fi
    log "CMD: $bin $*"
    { "$bin" "$@" 2>&1; } | tee -a "$OUTFILE" || log "EXIT_CODE=$?"
}

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
if [[ $SKIP_BUILD -eq 0 ]]; then
    log "Building base and tracked targets..."
    make base   2>&1 | tee -a "$OUTFILE"
    make tracked 2>&1 | tee -a "$OUTFILE"
fi

log ""
log "Benchmark comparison started: $(date)"
log "Host: $(hostname)"
log ""

# ---------------------------------------------------------------------------
# Parameter sets
# ---------------------------------------------------------------------------
if [[ $QUICK -eq 1 ]]; then
    CPU_INIT_SIZES=(64 128)
    INT_SET_SIZES=(64 128)
    VEC_ADD_SIZES=(64 128)
    MAT_MUL_SIZES=(128 256)
else
    CPU_INIT_SIZES=(64 128 256 512 1024)
    INT_SET_SIZES=(64 128 256 512)
    VEC_ADD_SIZES=(64 128 256 512)
    MAT_MUL_SIZES=(128 256 512)   # n=1024 verification is O(n^3); skip unless you have time
fi

# ---------------------------------------------------------------------------
# 1. cpu_init
# ---------------------------------------------------------------------------
sep "BENCHMARK: cpu_init"
log "Measures CPU-side UVM page fault cost when initializing managed memory."
log "Tracked version adds dirty-page count after initialization."

for mb in "${CPU_INIT_SIZES[@]}"; do
    log ""
    log ">> SIZE: ${mb} MB"
    run_bench "cpu_init (original)  ${mb}MB"        ./cpu_init.out       -mb "$mb"
    run_bench "cpu_init (tracked)   ${mb}MB"        ./cpu_init_track.out -mb "$mb"

    run_bench "cpu_init (original)  ${mb}MB stride-4k" ./cpu_init.out       -mb "$mb" -stride-4k
    run_bench "cpu_init (tracked)   ${mb}MB stride-4k" ./cpu_init_track.out -mb "$mb" -stride-4k

    if (( mb >= 128 )); then
        run_bench "cpu_init (original)  ${mb}MB stride-2m" ./cpu_init.out       -mb "$mb" -stride-2m
        run_bench "cpu_init (tracked)   ${mb}MB stride-2m" ./cpu_init_track.out -mb "$mb" -stride-2m
    fi
done

# ---------------------------------------------------------------------------
# 2. int_set_uvm
# ---------------------------------------------------------------------------
sep "BENCHMARK: int_set_uvm"
log "GPU writes into managed memory at various strides."
log "Tracked version reports dirty pages seen by kernel after GPU write."

for mb in "${INT_SET_SIZES[@]}"; do
    log ""
    log ">> SIZE: ${mb} MB  (4-byte stride)"
    run_bench "int_set_uvm (original)  ${mb}MB"        ./int_set_uvm.out       -mb "$mb"
    run_bench "int_set_uvm (tracked)   ${mb}MB"        ./int_set_uvm_track.out -mb "$mb"

    log ""
    log ">> SIZE: ${mb} MB  (4k stride)"
    run_bench "int_set_uvm (original)  ${mb}MB stride-4k" ./int_set_uvm.out       -mb "$mb" -stride-4k
    run_bench "int_set_uvm (tracked)   ${mb}MB stride-4k" ./int_set_uvm_track.out -mb "$mb" -stride-4k

    if (( mb >= 128 )); then
        log ""
        log ">> SIZE: ${mb} MB  (2M stride)"
        run_bench "int_set_uvm (original)  ${mb}MB stride-2m" ./int_set_uvm.out       -mb "$mb" -stride-2m
        run_bench "int_set_uvm (tracked)   ${mb}MB stride-2m" ./int_set_uvm_track.out -mb "$mb" -stride-2m
    fi

    log ""
    log ">> SIZE: ${mb} MB  (cpu-init-first, 4-byte stride)"
    run_bench "int_set_uvm (original)  ${mb}MB cpu-init" \
        ./int_set_uvm.out       -mb "$mb" -cpu-init-first
    run_bench "int_set_uvm (tracked)   ${mb}MB cpu-init" \
        ./int_set_uvm_track.out -mb "$mb" -cpu-init-first
done

# ---------------------------------------------------------------------------
# 3. vector_add
# ---------------------------------------------------------------------------
sep "BENCHMARK: vector_add"
log "GPU vector addition (a+b=c) with managed memory."
log "Tracked version reports dirty pages in a and b after CPU init and GPU kernel."
log "Args: <size_in_M> (millions of floats, so e.g. 64 = 64*4 = 256 MB per vector)"

for size_m in "${VEC_ADD_SIZES[@]}"; do
    log ""
    log ">> SIZE: ${size_m}M elements  (~$((size_m * 4)) MB per vector)"
    run_bench "vector_add (original) ${size_m}M"  ./vector_add.out       "$size_m"
    run_bench "vector_add (tracked)  ${size_m}M"  ./vector_add_track.out "$size_m"
done

# ---------------------------------------------------------------------------
# 4. vector_mul (matrix multiply)
# ---------------------------------------------------------------------------
sep "BENCHMARK: vector_mul  (n x n matrix multiply)"
log "GPU matrix multiplication with managed memory."
log "Tracked version reports dirty pages in a, b, c after init and after kernel."
log "NOTE: CPU verification is O(n^3) — avoid large n."

for n in "${MAT_MUL_SIZES[@]}"; do
    mat_mb=$(( n * n * 4 / 1024 / 1024 ))
    log ""
    log ">> n=${n}  (3 matrices x ${mat_mb} MB each)"
    run_bench "vector_mul (original) n=$n"  ./vector_mul.out       "$n"
    run_bench "vector_mul (tracked)  n=$n"  ./vector_mul_track.out "$n"
done

# ---------------------------------------------------------------------------
# Summary extraction helper
# ---------------------------------------------------------------------------
sep "TIMING SUMMARY (grep)"
log ""
log "Extracted timing lines from results:"
log ""
grep -E "(CPU:|compute:|array_init:|completed iteration|driver init)" "$OUTFILE" \
    | grep -v "^grep" \
    | tee -a /dev/null \
    || true

log ""
log "Benchmark comparison finished: $(date)"
log "Full results: $OUTFILE"
