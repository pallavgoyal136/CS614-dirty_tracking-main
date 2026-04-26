# Dirty-Tracking Instrumentation Review

Static review of the local instrumented benchmark copies found these issues:

| Benchmark | Finding | Impact |
|---|---|---|
| `sources/instrumented/vector_add_track.cu` | `c` is allocated and written by the GPU kernel, but `uvm_dt_enable(c, ...)`, query, reset, and disable are commented out. | Dirty output pages are not measured, so the report undercounts kernel writes. |

The performance harness is self-contained. It builds the local instrumented and
non-instrumented sources under `sources/` and uses local headers under
`include/`.

Run:

```bash
cd testing/performance_testing
make verify
make smoke
```
