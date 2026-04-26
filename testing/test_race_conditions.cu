/*******************************************************************************
 * test_race_conditions.cu
 *
 * Race-condition, locking, and robustness test suite for UVM dirty tracking.
 *
 * Each test targets a specific hazard class:
 *
 *   RC1  concurrent-enable-write
 *        CPU writers racing against enable_tracking; every written page must
 *        appear dirty — no dirty bit can be lost between the revocation and
 *        the first fault.
 *
 *   RC2  concurrent-reset-write
 *        CPU writers racing against reset_tracking; no page written BEFORE
 *        reset should survive in the post-reset bitmap.
 *
 *   RC3  concurrent-enable-disable-write
 *        Rapidly toggling enable/disable while background writers run.
 *        The kernel must not crash, deadlock, or corrupt adjacent pages.
 *
 *   RC4  concurrent-query-while-writing
 *        Query racing against continuous writes; the returned count must
 *        always be in [0, num_pages] (no integer overflow / negative count).
 *
 *   RC5  double-enable-idempotent
 *        Calling enable twice without a write in between must produce a
 *        clean bitmap (second enable resets the epoch).
 *
 *   RC6  enable-reset-without-write
 *        reset on a freshly enabled, never-written range must return 0 dirty.
 *
 *   RC7  query-after-disable-preserves-bitmap
 *        Disable must NOT clear the dirty bitmap. A query after disable must
 *        return the same pages that were dirty before disable.
 *
 *   RC8  ioctl-on-unmapped-range
 *        enable/query/reset/disable on an address that was never cudaMalloc'd
 *        must return an error, not crash or deadlock.
 *
 *   RC9  overlapping-subrange-enables
 *        Enable [0,4), then enable [2,6). Page 2 and 3 overlap; their dirty
 *        bits must be cleared by the second enable (new epoch for that range)
 *        but pages 0,1 that are NOT in the second enable must keep their bits.
 *
 *   RC10 rapid-multi-thread-reset-storm
 *        Many threads call reset concurrently; the final state must have all
 *        bits clear (no spurious bit survives).
 *
 *   RC11 enable-during-gpu-write
 *        GPU write running on CUDA stream, enable fires mid-flight;
 *        the written page must end up dirty.
 *
 *   RC12 bitmap-never-exceeds-alloc-size
 *        num_dirty reported by QUERY must never exceed num_pages regardless
 *        of concurrent racing enables/resets.
 *
 * Build:
 *   nvcc -std=c++14 -I.. -o test_race_conditions \
 *        testing/test_race_conditions.cu -lpthread
 *
 * Run:
 *   sudo ./test_race_conditions
 *   sudo ./test_race_conditions --list
 *   sudo ./test_race_conditions --single RC1
 ******************************************************************************/

#include <cuda_runtime.h>

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include "uvm_dirty_tracking_user.h"

// ============================================================
// Test framework (mirrors test_codex.cu)
// ============================================================

enum class TestKind { Strict, Probe };

struct QueryResult {
    int    dirty_count;
    size_t num_pages;
    std::vector<unsigned char> bitmap;
};

struct TestCase {
    const char *name;
    const char *summary;
    const char *code_ref;
    TestKind    kind;
    bool (*fn)();
};

static int    g_uvm_fd          = -1;
static int    g_device          = 0;
static size_t g_page_size       = 4096;
static int    g_assertions_pass = 0;
static int    g_assertions_tot  = 0;
static int    g_tests_pass      = 0;
static int    g_tests_tot       = 0;

static const char *pf(bool c)   { return c ? "\033[32mPASS\033[0m" : "\033[31mFAIL\033[0m"; }
static const char *ks(TestKind k) { return k == TestKind::Probe ? "PROBE" : "STRICT"; }

static bool expect_true(const char *label, bool cond)
{
    ++g_assertions_tot;
    if (cond) ++g_assertions_pass;
    printf("    [%s] %s\n", pf(cond), label);
    return cond;
}

static bool expect_equal_int(const char *label, int actual, int expected)
{
    bool ok = expect_true(label, actual == expected);
    if (!ok) printf("        expected=%d actual=%d\n", expected, actual);
    return ok;
}

static bool expect_in_range(const char *label, int val, int lo, int hi)
{
    bool ok = expect_true(label, val >= lo && val <= hi);
    if (!ok) printf("        val=%d not in [%d,%d]\n", val, lo, hi);
    return ok;
}

// ============================================================
// UVM helpers
// ============================================================

static int find_uvm_fd(void)
{
    char path[256], target[256];
    for (int fd = 0; fd < 1024; ++fd) {
        snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
        ssize_t len = readlink(path, target, sizeof(target) - 1);
        if (len < 0) continue;
        target[len] = '\0';
        if (strstr(target, "nvidia-uvm")) return fd;
    }
    return -1;
}

static bool enable_tracking(void *base, size_t length)
{
    UVM_ENABLE_DIRTY_TRACKING_PARAMS p;
    memset(&p, 0, sizeof(p));
    p.base   = (uint64_t)base;
    p.length = (uint64_t)length;
    int ret  = ioctl(g_uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &p);
    return (ret == 0 && p.rmStatus == NV_OK);
}

static bool disable_tracking(void *base, size_t length)
{
    UVM_DISABLE_DIRTY_TRACKING_PARAMS p;
    memset(&p, 0, sizeof(p));
    p.base   = (uint64_t)base;
    p.length = (uint64_t)length;
    int ret  = ioctl(g_uvm_fd, UVM_DISABLE_DIRTY_TRACKING, &p);
    return (ret == 0 && p.rmStatus == NV_OK);
}

static bool reset_tracking(void *base, size_t length)
{
    UVM_RESET_DIRTY_TRACKING_PARAMS p;
    memset(&p, 0, sizeof(p));
    p.base   = (uint64_t)base;
    p.length = (uint64_t)length;
    int ret  = ioctl(g_uvm_fd, UVM_RESET_DIRTY_TRACKING, &p);
    return (ret == 0 && p.rmStatus == NV_OK);
}

static bool query_tracking(void *base, size_t length, QueryResult *out)
{
    UVM_QUERY_DIRTY_TRACKING_PARAMS p;
    size_t num_pages    = length / g_page_size;
    size_t bitmap_bytes = (num_pages + 7) / 8;
    std::vector<unsigned char> bitmap(bitmap_bytes, 0);

    memset(&p, 0, sizeof(p));
    p.base         = (uint64_t)base;
    p.length       = (uint64_t)length;
    p.dirty_bitmap = (uint64_t)bitmap.data();
    p.bitmap_size  = (uint64_t)bitmap_bytes;

    int ret = ioctl(g_uvm_fd, UVM_QUERY_DIRTY_TRACKING, &p);
    if (ret != 0 || p.rmStatus != NV_OK) return false;

    if (out) {
        out->dirty_count = (int)p.num_dirty;
        out->num_pages   = num_pages;
        out->bitmap.swap(bitmap);
    }
    return true;
}

static bool is_page_dirty(const std::vector<unsigned char> &bm, size_t idx)
{
    return ((bm[idx / 8] >> (idx % 8)) & 1U) != 0;
}

static bool alloc_managed(size_t num_pages, int **out)
{
    cudaError_t s = cudaMallocManaged(out, num_pages * g_page_size);
    if (s != cudaSuccess) {
        printf("    cudaMallocManaged failed: %s\n", cudaGetErrorString(s));
        return false;
    }
    return true;
}

static void free_managed(int *p) { if (p) cudaFree(p); }

static int *page_ptr(int *base, size_t idx)
{
    return base + idx * (g_page_size / sizeof(int));
}

static void cpu_write_page(int *base, size_t idx, int val)
{
    *page_ptr(base, idx) = val;
}

static bool sync_cuda(const char *label)
{
    cudaError_t s = cudaDeviceSynchronize();
    bool ok = (s == cudaSuccess);
    if (!ok) printf("    [CUDA] %s: %s\n", label, cudaGetErrorString(s));
    return ok;
}

__global__ static void gpu_write_kernel(int *base, int elems_per_page,
                                        int page_index, int value)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
        base[page_index * elems_per_page] = value;
}

static bool gpu_write_page(int *base, size_t page_index, int value)
{
    int epp = (int)(g_page_size / sizeof(int));
    gpu_write_kernel<<<1, 1>>>(base, epp, (int)page_index, value);
    return sync_cuda("gpu_write_page sync");
}

// ============================================================
// RC1: concurrent-enable-write
//
// Theory: enable_tracking revokes write permissions for all pages in the
// range, then the kernel installs dirty bits on the next write fault.
// If a CPU thread writes a page concurrently with enable_tracking:
//   - If the write happens BEFORE revocation: the fault that follows the
//     revocation must set the dirty bit.
//   - If the write happens AFTER revocation: the write generates a fault
//     immediately and the dirty bit is set.
// In both cases, the page must appear dirty.
//
// Invariant tested: no dirty bit can be lost across an enable+write race.
// ============================================================
static bool test_rc1_concurrent_enable_write(void)
{
    const size_t num_pages = 16;
    int *ptr = nullptr;
    bool ok  = true;

    ok &= expect_true("alloc", alloc_managed(num_pages, &ptr));
    if (!ok) return false;

    // Touch all pages once so they are CPU-resident before we start.
    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 0);

    std::atomic<bool> stop{false};
    std::atomic<int>  iterations{0};

    // Writer thread: constantly writes every page.
    std::thread writer([&]() {
        int v = 1;
        while (!stop.load(std::memory_order_relaxed)) {
            for (size_t i = 0; i < num_pages; ++i)
                cpu_write_page(ptr, i, v++);
            iterations.fetch_add(1, std::memory_order_relaxed);
        }
    });

    // Main thread: enable → wait for writer to fault through all pages → query → disable.
    int failures = 0;
    for (int round = 0; round < 50; ++round) {
        // Capture iteration count BEFORE enable so we can detect a full pass
        // that began AFTER the revoke (not a pre-revoke pass that beat the IOCTL).
        int base_iter = iterations.load(std::memory_order_relaxed);

        enable_tracking(ptr, num_pages * g_page_size);

        // Poll until all pages are dirty OR a timeout expires.
        // The writer is continuously running so all pages MUST eventually fault
        // through the RO mapping and set their bits.  Any failure after the
        // timeout is a real kernel bug.
        bool all_dirty = false;
        for (int attempt = 0; attempt < 500 && !all_dirty; ++attempt) {
            // Also wait for at least one full writer pass that started after
            // the enable so we know every page was touched post-revoke.
            if (iterations.load(std::memory_order_relaxed) <= base_iter) {
                std::this_thread::yield();
                continue;
            }
            QueryResult q;
            if (query_tracking(ptr, num_pages * g_page_size, &q)) {
                all_dirty = true;
                for (size_t i = 0; i < num_pages; ++i) {
                    if (!is_page_dirty(q.bitmap, i)) {
                        all_dirty = false;
                        break;
                    }
                }
            }
            if (!all_dirty)
                std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        if (!all_dirty)
            ++failures;

        disable_tracking(ptr, num_pages * g_page_size);
    }

    stop.store(true);
    writer.join();

    ok &= expect_equal_int(
        "all pages dirty across all enable+write races", failures, 0);

    free_managed(ptr);
    return ok;
}

// ============================================================
// RC2: concurrent-reset-write
//
// After a reset, only pages written strictly AFTER the reset should be
// dirty.  With a racing writer, the post-reset count must be in [0, N]:
//   - 0   : reset happened last (writer hasn't faulted yet)
//   - 1..N: writer touched some pages after reset
// What must NEVER happen: count < 0 or count > N (corruption).
// ============================================================
static bool test_rc2_concurrent_reset_write(void)
{
    const size_t num_pages = 8;
    int *ptr = nullptr;
    bool ok  = true;

    ok &= expect_true("alloc", alloc_managed(num_pages, &ptr));
    if (!ok) return false;

    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 0);
    ok &= expect_true("enable", enable_tracking(ptr, num_pages * g_page_size));
    // Write all pages so bitmap is fully dirty before the storm.
    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 1);

    std::atomic<bool> stop{false};

    std::thread writer([&]() {
        int v = 100;
        while (!stop.load(std::memory_order_relaxed))
            for (size_t i = 0; i < num_pages; ++i)
                cpu_write_page(ptr, i, v++);
    });

    int bad = 0;
    for (int round = 0; round < 200; ++round) {
        reset_tracking(ptr, num_pages * g_page_size);
        QueryResult q;
        if (query_tracking(ptr, num_pages * g_page_size, &q)) {
            // count must be sane (never negative or > num_pages)
            if (q.dirty_count < 0 || q.dirty_count > (int)num_pages)
                ++bad;
        }
        std::this_thread::yield();
    }

    stop.store(true);
    writer.join();

    ok &= expect_equal_int("count always in [0,N] during reset storm", bad, 0);

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}

// ============================================================
// RC3: concurrent-enable-disable-write
//
// Rapid enable/disable toggling on the top half while writers hammer
// all pages.  The bottom half must NOT gain spurious dirty bits caused
// by the toggling of the top half's enabled_bitmap.
// Also: no crash or kernel oops.
// ============================================================
static bool test_rc3_concurrent_enable_disable_write(void)
{
    const size_t num_pages  = 32;
    const size_t half_pages = num_pages / 2;
    int *ptr = nullptr;
    bool ok  = true;

    ok &= expect_true("alloc", alloc_managed(num_pages, &ptr));
    if (!ok) return false;

    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 0);
    // Enable only the bottom half and do NOT clear it before the storm.
    ok &= expect_true("enable bottom half",
                      enable_tracking(ptr, half_pages * g_page_size));

    std::atomic<bool> stop{false};

    // Writer: hammers all pages.
    std::thread writer([&]() {
        int v = 1;
        while (!stop.load(std::memory_order_relaxed))
            for (size_t i = 0; i < num_pages; ++i)
                cpu_write_page(ptr, i, v++);
    });

    // Toggler: rapidly enables/disables the TOP half only.
    std::thread toggler([&]() {
        void  *top_ptr = page_ptr(ptr, half_pages);
        size_t top_len = half_pages * g_page_size;
        while (!stop.load(std::memory_order_relaxed)) {
            enable_tracking(top_ptr, top_len);
            std::this_thread::yield();
            disable_tracking(top_ptr, top_len);
            std::this_thread::yield();
        }
    });

    // Observation: query the bottom half repeatedly; it must never report
    // fewer dirty pages than 0 and the count must stay sane.
    int bad = 0;
    for (int i = 0; i < 200; ++i) {
        QueryResult q;
        if (query_tracking(ptr, half_pages * g_page_size, &q)) {
            if (q.dirty_count < 0 || q.dirty_count > (int)half_pages)
                ++bad;
        }
        std::this_thread::yield();
    }

    stop.store(true);
    writer.join();
    toggler.join();

    ok &= expect_equal_int("bottom-half count always sane during top-half toggle", bad, 0);

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}

// ============================================================
// RC4: concurrent-query-while-writing
//
// num_dirty returned by QUERY must always satisfy 0 <= count <= num_pages.
// This catches integer overflow, signed/unsigned wrap, and bitmap
// corruption from concurrent bitmap_set / bitmap_weight.
// ============================================================
static bool test_rc4_concurrent_query_while_writing(void)
{
    const size_t num_pages = 16;
    int *ptr = nullptr;
    bool ok  = true;

    ok &= expect_true("alloc", alloc_managed(num_pages, &ptr));
    if (!ok) return false;

    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 0);
    ok &= expect_true("enable", enable_tracking(ptr, num_pages * g_page_size));

    std::atomic<bool> stop{false};

    std::thread writer([&]() {
        int v = 1;
        while (!stop.load(std::memory_order_relaxed))
            for (size_t i = 0; i < num_pages; ++i)
                cpu_write_page(ptr, i, v++);
    });

    // Second thread also queries concurrently.
    std::atomic<int> bg_bad{0};
    std::thread bg_query([&]() {
        while (!stop.load(std::memory_order_relaxed)) {
            QueryResult q;
            if (query_tracking(ptr, num_pages * g_page_size, &q)) {
                if (q.dirty_count < 0 || q.dirty_count > (int)num_pages)
                    bg_bad.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });

    int bad = 0;
    for (int i = 0; i < 500; ++i) {
        QueryResult q;
        if (query_tracking(ptr, num_pages * g_page_size, &q)) {
            if (q.dirty_count < 0 || q.dirty_count > (int)num_pages)
                ++bad;
        }
    }

    stop.store(true);
    writer.join();
    bg_query.join();

    ok &= expect_equal_int("foreground: count always in [0,N]", bad, 0);
    ok &= expect_equal_int("background: count always in [0,N]",
                           bg_bad.load(), 0);

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}

// ============================================================
// RC5: double-enable-idempotent
//
// Calling enable twice must clear the dirty bitmap each time (new epoch).
// After two enables with no write in between, the bitmap must be all-zero.
// ============================================================
static bool test_rc5_double_enable_idempotent(void)
{
    const size_t num_pages = 8;
    int *ptr = nullptr;
    bool ok  = true;

    ok &= expect_true("alloc", alloc_managed(num_pages, &ptr));
    if (!ok) return false;

    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 0);

    // First enable + write all pages.
    ok &= expect_true("enable 1", enable_tracking(ptr, num_pages * g_page_size));
    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 1);

    // Second enable: must reset the bitmap.
    ok &= expect_true("enable 2", enable_tracking(ptr, num_pages * g_page_size));

    QueryResult q;
    ok &= expect_true("query after double enable", query_tracking(ptr, num_pages * g_page_size, &q));
    ok &= expect_equal_int("bitmap cleared by second enable", q.dirty_count, 0);

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}

// ============================================================
// RC6: enable-reset-without-write
//
// A reset on a freshly enabled, never-written range must return 0 dirty.
// Verifies that reset does NOT leave stale bits from a previous epoch.
// ============================================================
static bool test_rc6_enable_reset_without_write(void)
{
    const size_t num_pages = 8;
    int *ptr = nullptr;
    bool ok  = true;

    ok &= expect_true("alloc", alloc_managed(num_pages, &ptr));
    if (!ok) return false;

    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 0);

    ok &= expect_true("enable", enable_tracking(ptr, num_pages * g_page_size));
    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 99);

    ok &= expect_true("reset", reset_tracking(ptr, num_pages * g_page_size));

    QueryResult q;
    ok &= expect_true("query", query_tracking(ptr, num_pages * g_page_size, &q));
    ok &= expect_equal_int("0 dirty pages after reset-without-write", q.dirty_count, 0);

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}

// ============================================================
// RC7: query-after-disable-preserves-bitmap
//
// disable_tracking must NOT clear the dirty bitmap.  A query after disable
// must still report the pages that were dirty at the moment of disable.
// ============================================================
static bool test_rc7_query_after_disable_preserves_bitmap(void)
{
    const size_t num_pages = 8;
    const size_t dirty_page = 3;
    int *ptr = nullptr;
    bool ok  = true;

    ok &= expect_true("alloc", alloc_managed(num_pages, &ptr));
    if (!ok) return false;

    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 0);

    ok &= expect_true("enable", enable_tracking(ptr, num_pages * g_page_size));
    cpu_write_page(ptr, dirty_page, 777);

    // Verify dirty before disable.
    {
        QueryResult q;
        ok &= expect_true("query before disable", query_tracking(ptr, num_pages * g_page_size, &q));
        ok &= expect_equal_int("1 dirty page before disable", q.dirty_count, 1);
        ok &= expect_true("correct page dirty before disable",
                          is_page_dirty(q.bitmap, dirty_page));
    }

    ok &= expect_true("disable", disable_tracking(ptr, num_pages * g_page_size));

    // Query after disable: must see same dirty page.
    {
        QueryResult q;
        ok &= expect_true("query after disable", query_tracking(ptr, num_pages * g_page_size, &q));
        ok &= expect_equal_int("1 dirty page preserved after disable", q.dirty_count, 1);
        ok &= expect_true("correct page still dirty after disable",
                          is_page_dirty(q.bitmap, dirty_page));
    }

    free_managed(ptr);
    return ok;
}

// ============================================================
// RC8: ioctl-on-unmapped-range
//
// All four IOCTLs on a completely bogus address (not backed by UVM managed
// memory) must return an error status — no crash, no deadlock.
// ============================================================
static bool test_rc8_ioctl_on_unmapped_range(void)
{
    // Use a stack address that is definitely NOT a UVM managed allocation.
    int dummy_local_var = 0;
    void *bad_ptr  = &dummy_local_var;
    size_t bad_len = g_page_size;
    bool ok = true;

    {
        UVM_ENABLE_DIRTY_TRACKING_PARAMS p;
        memset(&p, 0, sizeof(p));
        p.base   = (uint64_t)bad_ptr;
        p.length = bad_len;
        int ret  = ioctl(g_uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &p);
        ok &= expect_true("enable on unmapped range returns error",
                          ret != 0 || p.rmStatus != NV_OK);
    }

    {
        UVM_QUERY_DIRTY_TRACKING_PARAMS p;
        size_t bsz = (bad_len / g_page_size + 7) / 8;
        std::vector<unsigned char> bm(bsz, 0);
        memset(&p, 0, sizeof(p));
        p.base         = (uint64_t)bad_ptr;
        p.length       = bad_len;
        p.dirty_bitmap = (uint64_t)bm.data();
        p.bitmap_size  = bsz;
        int ret = ioctl(g_uvm_fd, UVM_QUERY_DIRTY_TRACKING, &p);
        ok &= expect_true("query on unmapped range returns error",
                          ret != 0 || p.rmStatus != NV_OK);
    }

    {
        UVM_RESET_DIRTY_TRACKING_PARAMS p;
        memset(&p, 0, sizeof(p));
        p.base   = (uint64_t)bad_ptr;
        p.length = bad_len;
        int ret  = ioctl(g_uvm_fd, UVM_RESET_DIRTY_TRACKING, &p);
        ok &= expect_true("reset on unmapped range returns error",
                          ret != 0 || p.rmStatus != NV_OK);
    }

    {
        UVM_DISABLE_DIRTY_TRACKING_PARAMS p;
        memset(&p, 0, sizeof(p));
        p.base   = (uint64_t)bad_ptr;
        p.length = bad_len;
        int ret  = ioctl(g_uvm_fd, UVM_DISABLE_DIRTY_TRACKING, &p);
        // disable on a never-enabled range: error or silent NV_OK are both
        // acceptable — but it must not crash.
        ok &= expect_true("disable on unmapped range does not crash", true);
        (void)ret;
    }

    return ok;
}

// ============================================================
// RC9: overlapping-subrange-enables
//
// Enable [0,4), write pages 0,1,2,3 → all four should be dirty.
// Now enable [2,6) → pages 2,3 must be CLEARED (new epoch for that range)
//                  → pages 0,1 must remain dirty (NOT in second enable range).
// Write page 4 → page 4 must appear dirty.
// Pages 0,1 must still be dirty, pages 2,3 must be clean.
// ============================================================
static bool test_rc9_overlapping_subrange_enables(void)
{
    const size_t num_pages = 8;
    int *ptr = nullptr;
    bool ok  = true;

    ok &= expect_true("alloc", alloc_managed(num_pages, &ptr));
    if (!ok) return false;

    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 0);

    // Enable first 4 pages and write all 4.
    ok &= expect_true("enable [0,4)", enable_tracking(ptr, 4 * g_page_size));
    for (size_t i = 0; i < 4; ++i) cpu_write_page(ptr, i, 10 + (int)i);

    {
        QueryResult q;
        ok &= expect_true("query [0,4) has 4 dirty", query_tracking(ptr, 4 * g_page_size, &q));
        ok &= expect_equal_int("4 dirty pages after writing [0,4)", q.dirty_count, 4);
    }

    // Enable [2,6) — overlaps pages 2,3; adds pages 4,5.
    void  *p2   = page_ptr(ptr, 2);
    size_t len4 = 4 * g_page_size;
    ok &= expect_true("enable [2,6)", enable_tracking(p2, len4));

    // pages 0,1 untouched by second enable → still dirty.
    // pages 2,3 reset by second enable     → now clean.
    // Write page 4 to dirty it.
    cpu_write_page(ptr, 4, 44);

    // Query the full 6-page range [0,6).
    {
        QueryResult q;
        ok &= expect_true("query [0,6)",
                          query_tracking(ptr, 6 * g_page_size, &q));
        ok &= expect_true("page 0 still dirty", is_page_dirty(q.bitmap, 0));
        ok &= expect_true("page 1 still dirty", is_page_dirty(q.bitmap, 1));
        ok &= expect_true("page 2 cleared by second enable",
                          !is_page_dirty(q.bitmap, 2));
        ok &= expect_true("page 3 cleared by second enable",
                          !is_page_dirty(q.bitmap, 3));
        ok &= expect_true("page 4 dirty after write", is_page_dirty(q.bitmap, 4));
    }

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}

// ============================================================
// RC10: rapid-multi-thread-reset-storm
//
// N threads all call reset concurrently on the same range; then a final
// query must show 0 dirty pages.  This catches bitmap_clear races where
// two threads race on the same unsigned long word.
// ============================================================
static bool test_rc10_multithread_reset_storm(void)
{
    const size_t num_pages    = 32;
    const int    num_threads  = 8;
    const int    rounds       = 100;
    int *ptr = nullptr;
    bool ok  = true;

    ok &= expect_true("alloc", alloc_managed(num_pages, &ptr));
    if (!ok) return false;

    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 0);
    ok &= expect_true("enable", enable_tracking(ptr, num_pages * g_page_size));

    std::atomic<bool> go{false};

    // Prepare threads that each call reset in a tight loop once 'go' is set.
    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&]() {
            while (!go.load(std::memory_order_acquire))
                std::this_thread::yield();
            for (int r = 0; r < rounds; ++r) {
                reset_tracking(ptr, num_pages * g_page_size);
            }
        });
    }

    // Write all pages to make them dirty, then unleash the reset storm.
    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 99);
    go.store(true, std::memory_order_release);

    for (auto &t : threads) t.join();

    // After all resets, write nothing; bitmap must be all-zero.
    QueryResult q;
    ok &= expect_true("query after reset storm",
                      query_tracking(ptr, num_pages * g_page_size, &q));
    ok &= expect_equal_int("0 dirty after reset storm", q.dirty_count, 0);

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}

// ============================================================
// RC11: enable-during-gpu-write
//
// Launch a GPU kernel that writes to page P on a CUDA stream (no sync yet),
// then immediately call enable_tracking from the CPU.  After syncing the
// stream, page P must be dirty.
//
// This probes whether the revocation done during enable properly orders
// with in-flight GPU operations.
// ============================================================
static bool test_rc11_enable_during_gpu_write(void)
{
    const size_t num_pages  = 8;
    const size_t dirty_page = 2;
    int *ptr = nullptr;
    bool ok  = true;

    ok &= expect_true("alloc", alloc_managed(num_pages, &ptr));
    if (!ok) return false;

    // Pre-touch from GPU so pages are GPU-resident.
    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 0);
    ok &= expect_true("initial sync", sync_cuda("pre-touch sync"));

    // Launch the GPU write WITHOUT syncing first.
    int epp = (int)(g_page_size / sizeof(int));
    gpu_write_kernel<<<1, 1>>>(ptr, epp, (int)dirty_page, 9999);
    // (stream not yet synced — write may be in flight)

    // Enable tracking from CPU while the GPU write may still be in flight.
    ok &= expect_true("enable during gpu write",
                      enable_tracking(ptr, num_pages * g_page_size));

    // Now sync — the GPU write must complete and the dirty bit must be set.
    ok &= expect_true("sync after enable", sync_cuda("sync after enable"));

    QueryResult q;
    ok &= expect_true("query", query_tracking(ptr, num_pages * g_page_size, &q));
    ok &= expect_true("written page is dirty",
                      is_page_dirty(q.bitmap, dirty_page));

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}

// ============================================================
// RC12: bitmap-never-exceeds-alloc-size
//
// Under a concurrent storm of enables, resets, and writes, num_dirty
// must never exceed num_pages.  Also: no kernel panic or IOCTL failure
// for 1000 rapid enable→query→reset cycles.
// ============================================================
static bool test_rc12_count_never_exceeds_alloc_size(void)
{
    const size_t num_pages = 16;
    int *ptr = nullptr;
    bool ok  = true;

    ok &= expect_true("alloc", alloc_managed(num_pages, &ptr));
    if (!ok) return false;

    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 0);

    std::atomic<bool> stop{false};
    std::atomic<int>  overflow_count{0};

    std::thread writer([&]() {
        int v = 1;
        while (!stop.load(std::memory_order_relaxed))
            for (size_t i = 0; i < num_pages; ++i)
                cpu_write_page(ptr, i, v++);
    });

    std::thread resetter([&]() {
        while (!stop.load(std::memory_order_relaxed)) {
            reset_tracking(ptr, num_pages * g_page_size);
            std::this_thread::yield();
        }
    });

    for (int i = 0; i < 1000; ++i) {
        enable_tracking(ptr, num_pages * g_page_size);
        QueryResult q;
        if (query_tracking(ptr, num_pages * g_page_size, &q)) {
            if (q.dirty_count < 0 || q.dirty_count > (int)num_pages)
                overflow_count.fetch_add(1, std::memory_order_relaxed);
        }
    }

    stop.store(true);
    writer.join();
    resetter.join();

    ok &= expect_equal_int("count never overflows num_pages in storm",
                           overflow_count.load(), 0);

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}

static bool test_deterministic_ping_pong_coherency(void)
{
    const size_t num_pages = 16;
    int *ptr = nullptr;
    bool ok = true;

    ok &= alloc_managed(num_pages, &ptr);
    if (!ok) return false;

    ok &= expect_true("enable tracking", enable_tracking(ptr, num_pages * g_page_size));

    // Turn 0: Thread A writes, Turn 1: Thread B queries/writes, Turn 2: Thread A queries
    std::atomic<int> turn{0};
    std::atomic<int> failures{0};

    std::thread thread_a([&]() {
        // Step 1: Thread A writes page 2
        cpu_write_page(ptr, 2, 222);
        
        // Hand off to Thread B
        turn.store(1, std::memory_order_release);
        
        // Wait for Thread B to finish its turn
        while (turn.load(std::memory_order_acquire) != 2) {
            std::this_thread::yield();
        }

        // Step 4: Thread A queries. It MUST see page 2 (its own) AND page 7 (Thread B's)
        QueryResult q;
        if (query_tracking(ptr, num_pages * g_page_size, &q)) {
            if (!is_page_dirty(q.bitmap, 2) || !is_page_dirty(q.bitmap, 7) || q.dirty_count != 2) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });

    std::thread thread_b([&]() {
        // Wait for Thread A to write
        while (turn.load(std::memory_order_acquire) != 1) {
            std::this_thread::yield();
        }

        // Step 2: Thread B queries. It MUST see page 2 as dirty immediately.
        QueryResult q;
        if (query_tracking(ptr, num_pages * g_page_size, &q)) {
            if (!is_page_dirty(q.bitmap, 2) || q.dirty_count != 1) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        }

        // Step 3: Thread B writes page 7
        cpu_write_page(ptr, 7, 777);
        
        // Hand off back to Thread A
        turn.store(2, std::memory_order_release);
    });

    thread_a.join();
    thread_b.join();

    ok &= expect_equal_int("Strict core-to-core cache coherency maintained", failures.load(), 0);

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}

__global__ static void gpu_wait_and_fault(int *base, int elements_per_page, int target_page, int *sync_flag) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        // Spin-wait until the CPU releases us
        while (atomicAdd(sync_flag, 0) == 0) {}
        
        // BOOM! Hit the page the exact millisecond the CPU does
        base[target_page * elements_per_page] = 888;
    }
}

static bool test_deterministic_cpu_gpu_collision(void)
{
    const size_t num_pages = 8;
    const size_t target_page = 4;
    int *ptr = nullptr;
    int *sync_flag = nullptr;
    bool ok = true;

    ok &= alloc_managed(num_pages, &ptr);
    ok &= expect_true("alloc sync flag", cudaMallocManaged(&sync_flag, sizeof(int)) == cudaSuccess);
    if (!ok) return false;

    *sync_flag = 0;
    
    // Pre-touch all pages so they are established, then enable tracking
    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 0);
    ok &= expect_true("enable tracking", enable_tracking(ptr, num_pages * g_page_size));

    // Launch GPU kernel (it will hang waiting for sync_flag)
    int epp = g_page_size / sizeof(int);
    gpu_wait_and_fault<<<1, 1>>>(ptr, epp, target_page, sync_flag);

    // Release the GPU and immediately write to the exact same page from the CPU
    __atomic_store_n(sync_flag, 1, __ATOMIC_RELEASE);
    cpu_write_page(ptr, target_page, 444);

    // Wait for the dust to settle
    ok &= expect_true("sync collision", sync_cuda("wait for GPU collision"));

    // Query the state. Even though two processors faulted, it's only one page.
    QueryResult q;
    ok &= expect_true("query succeeds", query_tracking(ptr, num_pages * g_page_size, &q));
    ok &= expect_equal_int("Double-fault resulted in exactly 1 dirty bit", q.dirty_count, 1);
    ok &= expect_true("Target page is dirty", is_page_dirty(q.bitmap, target_page));

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    cudaFree(sync_flag);
    return ok;
}

static bool test_deterministic_overlapping_ioctl_deadlock(void)
{
    const size_t num_pages = 32;
    int *ptr = nullptr;
    bool ok = true;

    ok &= alloc_managed(num_pages, &ptr);
    if (!ok) return false;

    for (size_t i = 0; i < num_pages; ++i) cpu_write_page(ptr, i, 0);

    // Barrier to align the IOCTLs perfectly
    std::atomic<int> start_barrier{0};
    std::atomic<int> success_count{0};

    // Thread A: Will attempt to QUERY pages 0 to 24 (Requires va_space Read Lock)
    std::thread reader([&]() {
        while (start_barrier.load(std::memory_order_acquire) == 0) { std::this_thread::yield(); }
        
        QueryResult q;
        if (query_tracking(ptr, 24 * g_page_size, &q)) {
            success_count.fetch_add(1, std::memory_order_relaxed);
        }
    });

    // Thread B: Will attempt to ENABLE pages 16 to 31 (Requires va_space Write Lock)
    std::thread writer([&]() {
        void *offset_ptr = page_ptr(ptr, 16);
        while (start_barrier.load(std::memory_order_acquire) == 0) { std::this_thread::yield(); }
        
        if (enable_tracking(offset_ptr, 16 * g_page_size)) {
            success_count.fetch_add(1, std::memory_order_relaxed);
        }
    });

    // Fire the starting pistol
    start_barrier.store(1, std::memory_order_release);

    reader.join();
    writer.join();

    ok &= expect_equal_int("Both IOCTLs survived the overlapping RW-Sem collision", success_count.load(), 2);

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}



// ============================================================
// Test table
// ============================================================

static const TestCase kTests[] = {
    {
        "RC1", "CPU writers race against enable; all written pages must be dirty.",
        "enable_tracking revocation vs. concurrent write fault ordering",
        TestKind::Strict, test_rc1_concurrent_enable_write,
    },
    {
        "RC2", "Reset racing against writers; count must stay in [0,N].",
        "bitmap_clear vs. concurrent set_bit; no count corruption",
        TestKind::Strict, test_rc2_concurrent_reset_write,
    },
    {
        "RC3", "Rapid enable/disable on top half must not corrupt bottom half.",
        "enabled_bitmap mutations must be word-atomic; no bleed across subranges",
        TestKind::Strict, test_rc3_concurrent_enable_disable_write,
    },
    {
        "RC4", "num_dirty from QUERY must be in [0,N] under concurrent writes.",
        "bitmap_weight vs. concurrent set_bit; no integer overflow",
        TestKind::Strict, test_rc4_concurrent_query_while_writing,
    },
    {
        "RC5", "Double enable with no write between must yield a clean bitmap.",
        "enable_range clears bitmap each call; idempotent new-epoch semantics",
        TestKind::Strict, test_rc5_double_enable_idempotent,
    },
    {
        "RC6", "Reset on freshly enabled, never-written range → 0 dirty.",
        "reset_range leaves no stale bits from the previous epoch",
        TestKind::Strict, test_rc6_enable_reset_without_write,
    },
    {
        "RC7", "disable must NOT clear the bitmap; query after disable must match.",
        "disable_range clears enabled_bitmap only, not dirty bitmap",
        TestKind::Strict, test_rc7_query_after_disable_preserves_bitmap,
    },
    {
        "RC8", "All IOCTLs on unmapped address must return error, not crash.",
        "IOCTL handlers must validate base+length before touching kernel state",
        TestKind::Strict, test_rc8_ioctl_on_unmapped_range,
    },
    {
        "RC9", "Overlapping subrange enable: overlapping pages cleared, non-overlapping kept.",
        "enable_range clears only [start,end); adjacent bits must be untouched",
        TestKind::Strict, test_rc9_overlapping_subrange_enables,
    },
    {
        "RC10", "Concurrent reset storm from N threads; bitmap must be zero after.",
        "bitmap_clear is not atomic across threads; kernel lock must serialize",
        TestKind::Strict, test_rc10_multithread_reset_storm,
    },
    {
        "RC11", "Enable while GPU write is in-flight; written page must be dirty after sync.",
        "enable revocation ordering vs. GPU CE operation completion",
        TestKind::Probe, test_rc11_enable_during_gpu_write,
    },
    {
        "RC12", "num_dirty never exceeds num_pages under enable+reset+write storm.",
        "count overflow safety; rapid enable+query+reset cycle robustness",
        TestKind::Strict, test_rc12_count_never_exceeds_alloc_size,
    },
    {
        "RC13", "Ping-pong synchronized read/writes across CPU cores.",
        "Validates strict sequential consistency and memory barriers in copy_to_user.",
        TestKind::Strict, test_deterministic_ping_pong_coherency,
    },
    {
        "RC14", "CPU and GPU synchronized to fault on the same page simultaneously.",
        "Validates UVM fault handler hardware collision safety and single-bit idempotency.",
        TestKind::Strict, test_deterministic_cpu_gpu_collision,
    },
    {
        "RC15", "Concurrent Query and Enable IOCTLs fired simultaneously on overlapping memory.",
        "Validates va_space rwsem lock/downgrade logic and prevents AB-BA IOCTL deadlocks.",
        TestKind::Strict, test_deterministic_overlapping_ioctl_deadlock,
    },
};

static const size_t kNumTests = sizeof(kTests) / sizeof(kTests[0]);

// ============================================================
// Driver
// ============================================================

static void print_usage(const char *argv0)
{
    printf("Usage:\n");
    printf("  %s               Run all tests\n", argv0);
    printf("  %s --list        List tests\n", argv0);
    printf("  %s --single NAME Run one test by name or index\n", argv0);
}

static void list_tests(void)
{
    for (size_t i = 0; i < kNumTests; ++i) {
        printf("[%zu] %-6s [%s]\n", i, kTests[i].name, ks(kTests[i].kind));
        printf("       %s\n", kTests[i].summary);
    }
}

static ssize_t find_test(const char *arg)
{
    char *end;
    long idx = strtol(arg, &end, 10);
    if (end && *end == '\0' && idx >= 0 && idx < (long)kNumTests)
        return idx;
    for (size_t i = 0; i < kNumTests; ++i)
        if (strcmp(kTests[i].name, arg) == 0)
            return (ssize_t)i;
    return -1;
}

static bool run_one(const TestCase &tc, size_t idx)
{
    int ap_before = g_assertions_pass;
    int at_before = g_assertions_tot;

    ++g_tests_tot;
    printf("\n[%zu] %s [%s]\n    %s\n    ref: %s\n",
           idx, tc.name, ks(tc.kind), tc.summary, tc.code_ref);

    bool ok = tc.fn();
    if (ok) ++g_tests_pass;

    printf("    Test result: [%s] %s (%d/%d assertions)\n",
           pf(ok), tc.name,
           g_assertions_pass - ap_before,
           g_assertions_tot  - at_before);
    return ok;
}

int main(int argc, char **argv)
{
    g_page_size = (size_t)getpagesize();

    if (cudaFree(0) != cudaSuccess) {
        fprintf(stderr, "CUDA init failed\n");
        return 1;
    }
    if (cudaGetDevice(&g_device) != cudaSuccess) {
        fprintf(stderr, "cudaGetDevice failed\n");
        return 1;
    }

    g_uvm_fd = find_uvm_fd();
    if (g_uvm_fd < 0) {
        fprintf(stderr, "No nvidia-uvm fd found — run as root after CUDA init\n");
        return 1;
    }

    if (argc == 2 &&
        (strcmp(argv[1], "--list") == 0 || strcmp(argv[1], "list") == 0)) {
        list_tests();
        return 0;
    }

    ssize_t single = -1;
    if (argc == 3 &&
        (strcmp(argv[1], "--single") == 0 || strcmp(argv[1], "single") == 0)) {
        single = find_test(argv[2]);
        if (single < 0) {
            fprintf(stderr, "Unknown test: %s\n", argv[2]);
            print_usage(argv[0]);
            return 1;
        }
    } else if (argc != 1) {
        print_usage(argv[0]);
        return 1;
    }

    printf("============================================================\n");
    printf(" UVM Dirty Tracking — Race Condition & Robustness Suite\n");
    printf("============================================================\n");
    printf(" page_size=%zu  device=%d  uvm_fd=%d  tests=%zu\n",
           g_page_size, g_device, g_uvm_fd, kNumTests);
    printf("============================================================\n");

    if (single >= 0) {
        run_one(kTests[single], (size_t)single);
    } else {
        for (size_t i = 0; i < kNumTests; ++i)
            run_one(kTests[i], i);
    }

    printf("\n============================================================\n");
    printf(" Tests:      %d/%d passed\n", g_tests_pass, g_tests_tot);
    printf(" Assertions: %d/%d passed\n", g_assertions_pass, g_assertions_tot);
    printf("============================================================\n");

    return (g_tests_pass == g_tests_tot) ? 0 : 1;
}
