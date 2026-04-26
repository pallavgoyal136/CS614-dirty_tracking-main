/*******************************************************************************
 * test_dirty_tracking_e2e.cu
 *
 * End-to-end tests for UVM fault-induced dirty page tracking.
 * Each test verifies a specific behavior of the enable/query/reset/disable
 * lifecycle.
 *
 * COMPILE:
 *   nvcc -o test_e2e test_dirty_tracking_e2e.cu --arch=sm_61
 *
 * RUN:
 *   sudo ./test_e2e
 *   sudo dmesg | grep dirty_tracking   (optional — for kernel-side debug)
 *
 ******************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <assert.h>
#include <cuda_runtime.h>

#include "uvm_dirty_tracking_user.h"

/* ---- Globals ---- */
static int uvm_fd = -1;
static int page_size;
static int tests_passed = 0;
static int tests_total = 0;

/* ---- Helpers ---- */
static const char *pass_fail(int cond) {
    return cond ? "\033[32mPASS\033[0m" : "\033[31mFAIL\033[0m";
}

static void check(const char *name, int condition) {
    tests_total++;
    if (condition) tests_passed++;
    printf("    [%s] %s\n", pass_fail(condition), name);
}

static int find_uvm_fd(void) {
    char path[256], target[256];
    for (int fd = 0; fd < 1024; fd++) {
        snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
        ssize_t len = readlink(path, target, sizeof(target) - 1);
        if (len < 0) continue;
        target[len] = '\0';
        if (strstr(target, "nvidia-uvm") != NULL) return fd;
    }
    return -1;
}

/* ---- IOCTL Wrappers ---- */
static int enable_tracking(void *base, size_t length) {
    UVM_ENABLE_DIRTY_TRACKING_PARAMS params;
    memset(&params, 0, sizeof(params));
    params.base = (uint64_t)base;
    params.length = (uint64_t)length;
    int ret = ioctl(uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &params);
    if (ret != 0 || params.rmStatus != NV_OK) {
        printf("    ENABLE failed: ret=%d rmStatus=0x%x\n", ret, params.rmStatus);
        return -1;
    }
    return 0;
}

static int disable_tracking(void *base, size_t length) {
    UVM_DISABLE_DIRTY_TRACKING_PARAMS params;
    memset(&params, 0, sizeof(params));
    params.base = (uint64_t)base;
    params.length = (uint64_t)length;
    int ret = ioctl(uvm_fd, UVM_DISABLE_DIRTY_TRACKING, &params);
    if (ret != 0 || params.rmStatus != NV_OK) {
        printf("    DISABLE failed: ret=%d rmStatus=0x%x\n", ret, params.rmStatus);
        return -1;
    }
    return 0;
}

static int reset_tracking(void *base, size_t length) {
    UVM_RESET_DIRTY_TRACKING_PARAMS params;
    memset(&params, 0, sizeof(params));
    params.base = (uint64_t)base;
    params.length = (uint64_t)length;
    int ret = ioctl(uvm_fd, UVM_RESET_DIRTY_TRACKING, &params);
    if (ret != 0 || params.rmStatus != NV_OK) {
        printf("    RESET failed: ret=%d rmStatus=0x%x\n", ret, params.rmStatus);
        return -1;
    }
    return 0;
}

/* ---- Raw IOCTL Wrappers ----
 * These return the rmStatus directly without logging. Use them in negative
 * tests where a specific error code is expected. Return value:
 *   NV_OK (0)        on success
 *   NV_ERR_*         the kernel-returned status
 *   -1               the ioctl syscall itself failed
 */
static int enable_raw(uint64_t base, uint64_t length) {
    UVM_ENABLE_DIRTY_TRACKING_PARAMS params;
    memset(&params, 0, sizeof(params));
    params.base = base;
    params.length = length;
    if (ioctl(uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &params) != 0) return -1;
    return (int)params.rmStatus;
}

static int disable_raw(uint64_t base, uint64_t length) {
    UVM_DISABLE_DIRTY_TRACKING_PARAMS params;
    memset(&params, 0, sizeof(params));
    params.base = base;
    params.length = length;
    if (ioctl(uvm_fd, UVM_DISABLE_DIRTY_TRACKING, &params) != 0) return -1;
    return (int)params.rmStatus;
}

static int reset_raw(uint64_t base, uint64_t length) {
    UVM_RESET_DIRTY_TRACKING_PARAMS params;
    memset(&params, 0, sizeof(params));
    params.base = base;
    params.length = length;
    if (ioctl(uvm_fd, UVM_RESET_DIRTY_TRACKING, &params) != 0) return -1;
    return (int)params.rmStatus;
}

static int query_raw(uint64_t base, uint64_t length,
                     uint64_t user_bitmap, uint64_t bitmap_size,
                     uint64_t *out_num_dirty) {
    UVM_QUERY_DIRTY_TRACKING_PARAMS params;
    memset(&params, 0, sizeof(params));
    params.base = base;
    params.length = length;
    params.dirty_bitmap = user_bitmap;
    params.bitmap_size = bitmap_size;
    if (ioctl(uvm_fd, UVM_QUERY_DIRTY_TRACKING, &params) != 0) return -1;
    if (out_num_dirty) *out_num_dirty = params.num_dirty;
    return (int)params.rmStatus;
}

// Returns number of dirty pages, or -1 on error.
// Fills bitmap_out if non-NULL.
static int query_tracking(void *base, size_t length, unsigned char *bitmap_out) {
    size_t num_pages = length / page_size;
    size_t bitmap_bytes = (num_pages + 7) / 8;

    unsigned char *bitmap = (unsigned char *)calloc(1, bitmap_bytes);
    if (!bitmap) return -1;

    UVM_QUERY_DIRTY_TRACKING_PARAMS params;
    memset(&params, 0, sizeof(params));
    params.base = (uint64_t)base;
    params.length = (uint64_t)length;
    params.dirty_bitmap = (uint64_t)bitmap;
    params.bitmap_size = (uint64_t)bitmap_bytes;

    int ret = ioctl(uvm_fd, UVM_QUERY_DIRTY_TRACKING, &params);
    if (ret != 0 || params.rmStatus != NV_OK) {
        printf("    QUERY failed: ret=%d rmStatus=0x%x\n", ret, params.rmStatus);
        free(bitmap);
        return -1;
    }

    if (bitmap_out)
        memcpy(bitmap_out, bitmap, bitmap_bytes);

    int dirty_count = (int)params.num_dirty;
    free(bitmap);
    return dirty_count;
}

// Check if a specific page is dirty in the bitmap
static int is_page_dirty(unsigned char *bitmap, int page_index) {
    return (bitmap[page_index / 8] >> (page_index % 8)) & 1;
}

// Print which pages are dirty
static void print_dirty_pages(unsigned char *bitmap, int num_pages) {
    printf("    Dirty pages:");
    int count = 0;
    for (int i = 0; i < num_pages; i++) {
        if (is_page_dirty(bitmap, i)) {
            if (count < 20)  // Don't flood output
                printf(" %d", i);
            count++;
        }
    }
    if (count > 20) printf(" ... (%d more)", count - 20);
    if (count == 0) printf(" (none)");
    printf("\n");
}

// Write to a specific page index from CPU
static void cpu_write_page(int *ptr, int page_index) {
    int elements_per_page = page_size / sizeof(int);
    ptr[page_index * elements_per_page] = 0xDEAD;
}

/* ---- GPU Kernels ---- */

// Each thread writes to a different page
// base_page_offset: which page the first thread writes to
__global__ void gpu_write_pages(int *arr, int page_size, int base_page_offset) {
    int page_index = base_page_offset + threadIdx.x;
    int elements_per_page = page_size / sizeof(int);
    arr[page_index * elements_per_page] = threadIdx.x + 1000;
}

// Write to one specific page
__global__ void gpu_write_single_page(int *arr, int page_size, int page_index) {
    int elements_per_page = page_size / sizeof(int);
    arr[page_index * elements_per_page] = 0xBEEF;
}


/* ======================================================================
 * TEST CASES
 * ====================================================================== */

/*
 * TEST 1: Enable then query with no writes → all clean
 *
 * Verifies that enabling dirty tracking doesn't mark anything dirty.
 * The act of revoking permissions and allocating bitmaps should
 * leave everything clean.
 */
static void test1_enable_no_writes(int *ptr, size_t size) {
    int num_pages = size / page_size;
    unsigned char *bitmap = (unsigned char *)calloc(1, (num_pages + 7) / 8);

    printf("\n  TEST 1: Enable + query with no writes → expect all clean\n");

    // Touch some pages first (before tracking)
    cpu_write_page(ptr, 0);
    cpu_write_page(ptr, 1);
    cpu_write_page(ptr, 2);

    // Enable tracking
    check("enable_tracking succeeds", enable_tracking(ptr, size) == 0);

    // Query WITHOUT writing anything
    int dirty = query_tracking(ptr, size, bitmap);
    check("query returns 0 dirty pages", dirty == 0);
    print_dirty_pages(bitmap, num_pages);

    disable_tracking(ptr, size);
    free(bitmap);
}


/*
 * TEST 2: CPU writes specific pages → only those pages dirty
 *
 * Verifies that after enabling tracking, CPU writes to specific
 * pages correctly mark ONLY those pages in the bitmap.
 */
static void test2_cpu_writes(int *ptr, size_t size) {
    int num_pages = size / page_size;
    unsigned char *bitmap = (unsigned char *)calloc(1, (num_pages + 7) / 8);

    printf("\n  TEST 2: CPU writes pages 0, 5, 10 → expect exactly those dirty\n");

    // Touch pages first (establish residency before tracking)
    for (int i = 0; i < num_pages && i < 20; i++)
        cpu_write_page(ptr, i);

    // Enable tracking
    check("enable_tracking succeeds", enable_tracking(ptr, size) == 0);

    // CPU writes to specific pages
    cpu_write_page(ptr, 0);
    cpu_write_page(ptr, 5);
    cpu_write_page(ptr, 10);

    // Query
    int dirty = query_tracking(ptr, size, bitmap);
    check("query returns 3 dirty pages", dirty == 3);
    check("page 0 is dirty", is_page_dirty(bitmap, 0));
    check("page 5 is dirty", is_page_dirty(bitmap, 5));
    check("page 10 is dirty", is_page_dirty(bitmap, 10));
    check("page 1 is NOT dirty", !is_page_dirty(bitmap, 1));
    check("page 6 is NOT dirty", !is_page_dirty(bitmap, 6));
    check("page 11 is NOT dirty", !is_page_dirty(bitmap, 11));
    print_dirty_pages(bitmap, num_pages);

    disable_tracking(ptr, size);
    free(bitmap);
}


/*
 * TEST 3: GPU writes specific pages → only those pages dirty
 *
 * Verifies that GPU kernel writes are caught by the hook in
 * uvm_va_block_map() when GPU faults trigger PTE installation.
 */
static void test3_gpu_writes(int *ptr, size_t size) {
    int num_pages = size / page_size;
    unsigned char *bitmap = (unsigned char *)calloc(1, (num_pages + 7) / 8);

    printf("\n  TEST 3: GPU writes pages 2, 3, 4 → expect exactly those dirty\n");

    // CPU touches pages first (establish CPU residency)
    for (int i = 0; i < num_pages && i < 20; i++)
        cpu_write_page(ptr, i);

    // Enable tracking (all pages now RO)
    check("enable_tracking succeeds", enable_tracking(ptr, size) == 0);

    // GPU writes pages 2, 3, 4 (3 threads, starting at page 2)
    gpu_write_pages<<<1, 3>>>(ptr, page_size, 2);
    cudaError_t err = cudaDeviceSynchronize();
    check("GPU kernel succeeded", err == cudaSuccess);
    if (err != cudaSuccess)
        printf("    CUDA error: %s\n", cudaGetErrorString(err));

    // Query
    int dirty = query_tracking(ptr, size, bitmap);
    check("query returns 3 dirty pages", dirty == 3);
    check("page 2 is dirty", is_page_dirty(bitmap, 2));
    check("page 3 is dirty", is_page_dirty(bitmap, 3));
    check("page 4 is dirty", is_page_dirty(bitmap, 4));
    check("page 0 is NOT dirty", !is_page_dirty(bitmap, 0));
    check("page 5 is NOT dirty", !is_page_dirty(bitmap, 5));
    print_dirty_pages(bitmap, num_pages);

    disable_tracking(ptr, size);
    free(bitmap);
}


/*
 * TEST 4: Mixed CPU + GPU writes → both captured
 *
 * Verifies that writes from different processors in the same
 * epoch are both recorded in the same bitmap.
 */
static void test4_mixed_writes(int *ptr, size_t size) {
    int num_pages = size / page_size;
    unsigned char *bitmap = (unsigned char *)calloc(1, (num_pages + 7) / 8);

    printf("\n  TEST 4: CPU writes page 0, GPU writes page 15 → both dirty\n");

    // Establish residency
    for (int i = 0; i < num_pages && i < 20; i++)
        cpu_write_page(ptr, i);

    // Enable tracking
    check("enable_tracking succeeds", enable_tracking(ptr, size) == 0);

    // CPU writes page 0
    cpu_write_page(ptr, 0);

    // GPU writes page 15
    gpu_write_single_page<<<1, 1>>>(ptr, page_size, 15);
    cudaError_t err = cudaDeviceSynchronize();
    check("GPU kernel succeeded", err == cudaSuccess);

    // Query — both should be dirty
    int dirty = query_tracking(ptr, size, bitmap);
    check("query returns 2 dirty pages", dirty == 2);
    check("page 0 is dirty (CPU wrote)", is_page_dirty(bitmap, 0));
    check("page 15 is dirty (GPU wrote)", is_page_dirty(bitmap, 15));
    check("page 1 is NOT dirty", !is_page_dirty(bitmap, 1));
    check("page 14 is NOT dirty", !is_page_dirty(bitmap, 14));
    print_dirty_pages(bitmap, num_pages);

    disable_tracking(ptr, size);
    free(bitmap);
}


/*
 * TEST 5: Reset starts new epoch → old dirty bits cleared
 *
 * Verifies that after reset:
 *   1. Query returns all clean (old dirty bits gone)
 *   2. New writes in the new epoch are tracked correctly
 */
static void test5_reset_epoch(int *ptr, size_t size) {
    int num_pages = size / page_size;
    unsigned char *bitmap = (unsigned char *)calloc(1, (num_pages + 7) / 8);

    printf("\n  TEST 5: Write → query → reset → query (clean) → write → query (new dirty)\n");

    // Establish residency
    for (int i = 0; i < num_pages && i < 20; i++)
        cpu_write_page(ptr, i);

    // Enable tracking
    check("enable_tracking succeeds", enable_tracking(ptr, size) == 0);

    // Epoch 1: write page 3
    cpu_write_page(ptr, 3);
    int dirty = query_tracking(ptr, size, bitmap);
    check("epoch 1: page 3 is dirty", is_page_dirty(bitmap, 3));
    check("epoch 1: 1 dirty page", dirty == 1);
    printf("    Epoch 1: ");
    print_dirty_pages(bitmap, num_pages);

    // Reset (start epoch 2)
    check("reset succeeds", reset_tracking(ptr, size) == 0);

    // Query immediately after reset — should be all clean
    memset(bitmap, 0, (num_pages + 7) / 8);
    dirty = query_tracking(ptr, size, bitmap);
    check("epoch 2 (no writes): 0 dirty pages", dirty == 0);
    printf("    Epoch 2 (after reset, no writes): ");
    print_dirty_pages(bitmap, num_pages);

    // Write different page in epoch 2
    cpu_write_page(ptr, 7);
    memset(bitmap, 0, (num_pages + 7) / 8);
    dirty = query_tracking(ptr, size, bitmap);
    check("epoch 2: page 7 is dirty", is_page_dirty(bitmap, 7));
    check("epoch 2: page 3 is NOT dirty (old epoch)", !is_page_dirty(bitmap, 3));
    check("epoch 2: 1 dirty page", dirty == 1);
    printf("    Epoch 2 (after writing page 7): ");
    print_dirty_pages(bitmap, num_pages);

    disable_tracking(ptr, size);
    free(bitmap);
}


/*
 * TEST 6: Query is non-destructive → same result on repeated query
 *
 * Verifies that querying doesn't clear the dirty bits.
 * Two consecutive queries should return the same result.
 */
static void test6_query_non_destructive(int *ptr, size_t size) {
    int num_pages = size / page_size;
    unsigned char *bitmap1 = (unsigned char *)calloc(1, (num_pages + 7) / 8);
    unsigned char *bitmap2 = (unsigned char *)calloc(1, (num_pages + 7) / 8);

    printf("\n  TEST 6: Query twice without reset → same result both times\n");

    // Establish residency
    for (int i = 0; i < num_pages && i < 20; i++)
        cpu_write_page(ptr, i);

    // Enable + write
    check("enable_tracking succeeds", enable_tracking(ptr, size) == 0);
    cpu_write_page(ptr, 4);
    cpu_write_page(ptr, 8);

    // Query #1
    int dirty1 = query_tracking(ptr, size, bitmap1);

    // Query #2 (no reset between)
    int dirty2 = query_tracking(ptr, size, bitmap2);

    check("both queries return same count", dirty1 == dirty2);
    check("both queries return 2 dirty", dirty1 == 2);
    check("page 4 dirty in both",
          is_page_dirty(bitmap1, 4) && is_page_dirty(bitmap2, 4));
    check("page 8 dirty in both",
          is_page_dirty(bitmap1, 8) && is_page_dirty(bitmap2, 8));

    disable_tracking(ptr, size);
    free(bitmap1);
    free(bitmap2);
}


/*
 * TEST 7: Writes before enable are NOT tracked
 *
 * Verifies that our dirty tracking only captures writes that
 * happen AFTER enable, not historical writes.
 */
static void test7_pre_enable_writes_not_tracked(int *ptr, size_t size) {
    int num_pages = size / page_size;
    unsigned char *bitmap = (unsigned char *)calloc(1, (num_pages + 7) / 8);

    printf("\n  TEST 7: Write BEFORE enable → should NOT appear in query\n");

    // Write pages 0, 1, 2 BEFORE tracking
    cpu_write_page(ptr, 0);
    cpu_write_page(ptr, 1);
    cpu_write_page(ptr, 2);

    // NOW enable tracking
    check("enable_tracking succeeds", enable_tracking(ptr, size) == 0);

    // Don't write anything after enable

    // Query — should be all clean
    int dirty = query_tracking(ptr, size, bitmap);
    check("0 dirty pages (pre-enable writes not tracked)", dirty == 0);
    check("page 0 is NOT dirty", !is_page_dirty(bitmap, 0));
    check("page 1 is NOT dirty", !is_page_dirty(bitmap, 1));
    check("page 2 is NOT dirty", !is_page_dirty(bitmap, 2));
    print_dirty_pages(bitmap, num_pages);

    disable_tracking(ptr, size);
    free(bitmap);
}


/*
 * TEST 8: Read after enable does NOT mark dirty
 *
 * Verifies that reading a page (which also faults since we
 * revoked all permissions) does NOT mark the page dirty.
 * Only writes should trigger dirty marking.
 */
static void test8_read_not_dirty(int *ptr, size_t size) {
    int num_pages = size / page_size;
    unsigned char *bitmap = (unsigned char *)calloc(1, (num_pages + 7) / 8);

    printf("\n  TEST 8: Read pages after enable → should NOT be dirty\n");

    // Write pages first (establish residency with data)
    cpu_write_page(ptr, 0);
    cpu_write_page(ptr, 1);
    cpu_write_page(ptr, 2);

    // Enable tracking (all pages become RO)
    check("enable_tracking succeeds", enable_tracking(ptr, size) == 0);

    // READ pages (not write) — this faults (RO PTE revoked at enable),
    // but the fault handler should give us RO, not RW
    volatile int sink = 0;
    int elements_per_page = page_size / sizeof(int);
    sink += ptr[0 * elements_per_page];  // read page 0
    sink += ptr[1 * elements_per_page];  // read page 1
    sink += ptr[2 * elements_per_page];  // read page 2
    (void)sink;  // prevent optimization

    // Query — reads should NOT be dirty
    int dirty = query_tracking(ptr, size, bitmap);
    check("0 dirty pages (reads don't mark dirty)", dirty == 0);
    check("page 0 is NOT dirty (only read)", !is_page_dirty(bitmap, 0));
    check("page 1 is NOT dirty (only read)", !is_page_dirty(bitmap, 1));
    check("page 2 is NOT dirty (only read)", !is_page_dirty(bitmap, 2));
    print_dirty_pages(bitmap, num_pages);

    disable_tracking(ptr, size);
    free(bitmap);
}


/*
 * TEST 9: Writing the same page twice → still just 1 dirty page
 *
 * Verifies that writing to the same page multiple times doesn't
 * double-count. set_bit is idempotent — the second write doesn't
 * even fault (page already has RW from first write).
 */
static void test9_double_write(int *ptr, size_t size) {
    int num_pages = size / page_size;
    unsigned char *bitmap = (unsigned char *)calloc(1, (num_pages + 7) / 8);

    printf("\n  TEST 9: Write same page twice → still 1 dirty page\n");

    // Establish residency
    cpu_write_page(ptr, 0);

    // Enable tracking
    check("enable_tracking succeeds", enable_tracking(ptr, size) == 0);

    // Write page 3 twice
    int elements_per_page = page_size / sizeof(int);
    ptr[3 * elements_per_page] = 100;       // first write → fault → RW → dirty
    ptr[3 * elements_per_page + 1] = 200;   // second write → no fault (already RW)

    // Query
    int dirty = query_tracking(ptr, size, bitmap);
    check("1 dirty page (not 2)", dirty == 1);
    check("page 3 is dirty", is_page_dirty(bitmap, 3));
    print_dirty_pages(bitmap, num_pages);

    disable_tracking(ptr, size);
    free(bitmap);
}


/*
 * TEST 10: Multiple reset epochs
 *
 * Verifies that multiple reset cycles work correctly —
 * each epoch tracks independently.
 */
static void test10_multiple_epochs(int *ptr, size_t size) {
    int num_pages = size / page_size;
    unsigned char *bitmap = (unsigned char *)calloc(1, (num_pages + 7) / 8);

    printf("\n  TEST 10: Three epochs with different dirty pages each\n");

    // Establish residency
    for (int i = 0; i < num_pages && i < 20; i++)
        cpu_write_page(ptr, i);

    check("enable_tracking succeeds", enable_tracking(ptr, size) == 0);

    // Epoch 1: write page 0
    cpu_write_page(ptr, 0);
    int dirty = query_tracking(ptr, size, bitmap);
    check("epoch 1: 1 dirty (page 0)", dirty == 1 && is_page_dirty(bitmap, 0));

    // Epoch 2: write page 5
    check("reset #1 succeeds", reset_tracking(ptr, size) == 0);
    cpu_write_page(ptr, 5);
    memset(bitmap, 0, (num_pages + 7) / 8);
    dirty = query_tracking(ptr, size, bitmap);
    check("epoch 2: 1 dirty (page 5)", dirty == 1 && is_page_dirty(bitmap, 5));
    check("epoch 2: page 0 NOT dirty", !is_page_dirty(bitmap, 0));

    // Epoch 3: write pages 1 and 2
    check("reset #2 succeeds", reset_tracking(ptr, size) == 0);
    cpu_write_page(ptr, 1);
    cpu_write_page(ptr, 2);
    memset(bitmap, 0, (num_pages + 7) / 8);
    dirty = query_tracking(ptr, size, bitmap);
    check("epoch 3: 2 dirty (pages 1, 2)", dirty == 2);
    check("epoch 3: page 1 dirty", is_page_dirty(bitmap, 1));
    check("epoch 3: page 2 dirty", is_page_dirty(bitmap, 2));
    check("epoch 3: page 5 NOT dirty", !is_page_dirty(bitmap, 5));

    disable_tracking(ptr, size);
    free(bitmap);
}


/* ======================================================================
 * GROUP A: LIFECYCLE & ERROR HANDLING
 *
 * These tests exercise API boundaries: double-enable, disable-without-enable,
 * unaligned/zero arguments, bad user buffers, etc. Several tests use their
 * own fresh cudaMallocManaged allocation so they can observe "never-enabled"
 * state without pollution from earlier tests that ran on the shared region.
 * ====================================================================== */

/* A1: Enable twice on same range → second enable zeroes prior epoch.
 * Documents current semantic: double-enable = fresh epoch. */
static void testA1_double_enable(void) {
    printf("\n  TEST A1: Enable twice → 2nd enable starts fresh epoch\n");
    int *ptr;
    size_t size = 16 * 4096;
    int num_pages = size / page_size;
    if (cudaMallocManaged(&ptr, size) != cudaSuccess) return;
    unsigned char *bitmap = (unsigned char *)calloc(1, (num_pages + 7) / 8);

    for (int i = 0; i < num_pages; i++) cpu_write_page(ptr, i);

    check("first enable ok", enable_tracking(ptr, size) == 0);
    cpu_write_page(ptr, 3);
    int dirty = query_tracking(ptr, size, bitmap);
    check("epoch 1: page 3 dirty", dirty == 1 && is_page_dirty(bitmap, 3));

    check("second enable ok (idempotent)", enable_tracking(ptr, size) == 0);
    memset(bitmap, 0, (num_pages + 7) / 8);
    dirty = query_tracking(ptr, size, bitmap);
    check("after 2nd enable: bitmap cleared", dirty == 0);

    cpu_write_page(ptr, 7);
    memset(bitmap, 0, (num_pages + 7) / 8);
    dirty = query_tracking(ptr, size, bitmap);
    check("new epoch: page 7 dirty, page 3 not", dirty == 1 && is_page_dirty(bitmap, 7) && !is_page_dirty(bitmap, 3));

    disable_tracking(ptr, size);
    free(bitmap);
    cudaFree(ptr);
}

/* A2: Disable on never-enabled range → should be a no-op succeeding. */
static void testA2_disable_without_enable(void) {
    printf("\n  TEST A2: Disable without ever enabling → no-op success\n");
    int *ptr;
    size_t size = 8 * 4096;
    if (cudaMallocManaged(&ptr, size) != cudaSuccess) return;

    int rm = disable_raw((uint64_t)ptr, size);
    check("disable returns NV_OK on never-enabled range", rm == NV_OK);

    cudaFree(ptr);
}

/* A3: Reset on never-enabled range → no-op (blocks have is_enabled=false). */
static void testA3_reset_without_enable(void) {
    printf("\n  TEST A3: Reset without ever enabling → no-op success\n");
    int *ptr;
    size_t size = 8 * 4096;
    if (cudaMallocManaged(&ptr, size) != cudaSuccess) return;

    int rm = reset_raw((uint64_t)ptr, size);
    check("reset returns NV_OK on never-enabled range", rm == NV_OK);

    cudaFree(ptr);
}

/* A4: Query on never-enabled range → 0 dirty pages, bitmap all-zero. */
static void testA4_query_without_enable(void) {
    printf("\n  TEST A4: Query without ever enabling → 0 dirty\n");
    int *ptr;
    size_t size = 8 * 4096;
    int num_pages = size / page_size;
    size_t bm_bytes = (num_pages + 7) / 8;
    if (cudaMallocManaged(&ptr, size) != cudaSuccess) return;
    unsigned char *bitmap = (unsigned char *)calloc(1, bm_bytes);
    memset(bitmap, 0xAB, bm_bytes);   /* poison to confirm zero-fill */

    /* Touch pages pre-enable so residency is established. */
    for (int i = 0; i < num_pages; i++) cpu_write_page(ptr, i);

    uint64_t num_dirty = 0xDEADBEEF;
    int rm = query_raw((uint64_t)ptr, size, (uint64_t)bitmap, bm_bytes, &num_dirty);
    check("query returns NV_OK", rm == NV_OK);
    check("num_dirty == 0", num_dirty == 0);
    int any_set = 0;
    for (size_t i = 0; i < bm_bytes; i++) if (bitmap[i]) { any_set = 1; break; }
    check("bitmap is all zero", !any_set);

    free(bitmap);
    cudaFree(ptr);
}

/* A5: Query after disable → bitmap retained (driver kept it intentionally). */
static void testA5_query_after_disable(void) {
    printf("\n  TEST A5: Enable → write → disable → query → bits still visible\n");
    int *ptr;
    size_t size = 16 * 4096;
    int num_pages = size / page_size;
    if (cudaMallocManaged(&ptr, size) != cudaSuccess) return;
    unsigned char *bitmap = (unsigned char *)calloc(1, (num_pages + 7) / 8);

    for (int i = 0; i < num_pages; i++) cpu_write_page(ptr, i);
    check("enable ok", enable_tracking(ptr, size) == 0);
    cpu_write_page(ptr, 4);
    cpu_write_page(ptr, 9);
    check("disable ok", disable_tracking(ptr, size) == 0);

    int dirty = query_tracking(ptr, size, bitmap);
    check("post-disable query: 2 dirty retained", dirty == 2);
    check("post-disable: page 4 still dirty", is_page_dirty(bitmap, 4));
    check("post-disable: page 9 still dirty", is_page_dirty(bitmap, 9));

    free(bitmap);
    cudaFree(ptr);
}

/* A6: Disable → re-enable should start a fresh epoch (prior bits cleared). */
static void testA6_disable_then_enable(void) {
    printf("\n  TEST A6: Enable → write → disable → enable → query (clean)\n");
    int *ptr;
    size_t size = 16 * 4096;
    int num_pages = size / page_size;
    if (cudaMallocManaged(&ptr, size) != cudaSuccess) return;
    unsigned char *bitmap = (unsigned char *)calloc(1, (num_pages + 7) / 8);

    for (int i = 0; i < num_pages; i++) cpu_write_page(ptr, i);
    check("enable #1 ok", enable_tracking(ptr, size) == 0);
    cpu_write_page(ptr, 2);
    check("disable ok", disable_tracking(ptr, size) == 0);
    check("enable #2 ok", enable_tracking(ptr, size) == 0);

    int dirty = query_tracking(ptr, size, bitmap);
    check("after re-enable: 0 dirty", dirty == 0);

    cpu_write_page(ptr, 6);
    memset(bitmap, 0, (num_pages + 7) / 8);
    dirty = query_tracking(ptr, size, bitmap);
    check("new epoch: page 6 dirty, page 2 not", dirty == 1 && is_page_dirty(bitmap, 6) && !is_page_dirty(bitmap, 2));

    disable_tracking(ptr, size);
    free(bitmap);
    cudaFree(ptr);
}

/* A7: Double disable → idempotent (both should return NV_OK). */
static void testA7_double_disable(void) {
    printf("\n  TEST A7: Disable twice → both succeed\n");
    int *ptr;
    size_t size = 8 * 4096;
    if (cudaMallocManaged(&ptr, size) != cudaSuccess) return;

    check("enable ok", enable_tracking(ptr, size) == 0);
    check("disable #1 ok", disable_raw((uint64_t)ptr, size) == NV_OK);
    check("disable #2 ok (idempotent)", disable_raw((uint64_t)ptr, size) == NV_OK);

    cudaFree(ptr);
}

/* A8: Unaligned base → NV_ERR_INVALID_ARGUMENT. */
static void testA8_unaligned_base(void) {
    printf("\n  TEST A8: Enable/query/reset/disable with unaligned base → error\n");
    int *ptr;
    size_t size = 8 * 4096;
    if (cudaMallocManaged(&ptr, size) != cudaSuccess) return;

    uint64_t bad_base = (uint64_t)ptr + 1;   /* +1 byte → not PAGE aligned */
    check("enable rejects unaligned base", enable_raw(bad_base, size) == NV_ERR_INVALID_ARGUMENT);
    check("disable rejects unaligned base", disable_raw(bad_base, size) == NV_ERR_INVALID_ARGUMENT);
    check("reset rejects unaligned base", reset_raw(bad_base, size) == NV_ERR_INVALID_ARGUMENT);

    unsigned char bm[16] = {0};
    check("query rejects unaligned base",
          query_raw(bad_base, size, (uint64_t)bm, sizeof bm, NULL) == NV_ERR_INVALID_ARGUMENT);

    cudaFree(ptr);
}

/* A9: Unaligned length → NV_ERR_INVALID_ARGUMENT. */
static void testA9_unaligned_length(void) {
    printf("\n  TEST A9: Unaligned length → error\n");
    int *ptr;
    size_t size = 8 * 4096;
    if (cudaMallocManaged(&ptr, size) != cudaSuccess) return;

    uint64_t bad_len = size + 1;
    check("enable rejects unaligned length", enable_raw((uint64_t)ptr, bad_len) == NV_ERR_INVALID_ARGUMENT);
    check("disable rejects unaligned length", disable_raw((uint64_t)ptr, bad_len) == NV_ERR_INVALID_ARGUMENT);
    check("reset rejects unaligned length", reset_raw((uint64_t)ptr, bad_len) == NV_ERR_INVALID_ARGUMENT);

    unsigned char bm[16] = {0};
    check("query rejects unaligned length",
          query_raw((uint64_t)ptr, bad_len, (uint64_t)bm, sizeof bm, NULL) == NV_ERR_INVALID_ARGUMENT);

    cudaFree(ptr);
}

/* A10: Zero length → NV_ERR_INVALID_ARGUMENT on all ops. */
static void testA10_zero_length(void) {
    printf("\n  TEST A10: Zero length → error on all ops\n");
    int *ptr;
    size_t size = 8 * 4096;
    if (cudaMallocManaged(&ptr, size) != cudaSuccess) return;

    check("enable rejects zero length", enable_raw((uint64_t)ptr, 0) == NV_ERR_INVALID_ARGUMENT);
    check("disable rejects zero length", disable_raw((uint64_t)ptr, 0) == NV_ERR_INVALID_ARGUMENT);
    check("reset rejects zero length", reset_raw((uint64_t)ptr, 0) == NV_ERR_INVALID_ARGUMENT);

    unsigned char bm[16] = {0};
    check("query rejects zero length",
          query_raw((uint64_t)ptr, 0, (uint64_t)bm, sizeof bm, NULL) == NV_ERR_INVALID_ARGUMENT);

    cudaFree(ptr);
}

/* A11: Query with NULL user bitmap → NV_ERR_INVALID_ARGUMENT. */
static void testA11_query_null_bitmap(void) {
    printf("\n  TEST A11: Query with NULL dirty_bitmap → error\n");
    int *ptr;
    size_t size = 8 * 4096;
    if (cudaMallocManaged(&ptr, size) != cudaSuccess) return;
    enable_tracking(ptr, size);

    int rm = query_raw((uint64_t)ptr, size, 0 /* NULL */, 1, NULL);
    check("query rejects NULL bitmap", rm == NV_ERR_INVALID_ARGUMENT);

    disable_tracking(ptr, size);
    cudaFree(ptr);
}

/* A12: Query with undersized bitmap_size → NV_ERR_INVALID_ARGUMENT. */
static void testA12_query_undersized_bitmap(void) {
    printf("\n  TEST A12: Query with undersized bitmap_size → error\n");
    int *ptr;
    size_t size = 64 * 4096;    /* needs 8 bytes bitmap */
    if (cudaMallocManaged(&ptr, size) != cudaSuccess) return;
    enable_tracking(ptr, size);

    unsigned char bm[4] = {0};  /* intentionally too small */
    int rm = query_raw((uint64_t)ptr, size, (uint64_t)bm, sizeof bm, NULL);
    check("query rejects undersized buffer", rm == NV_ERR_INVALID_ARGUMENT);

    disable_tracking(ptr, size);
    cudaFree(ptr);
}

/* A13: Query with oversized bitmap_size → OK, extra bytes untouched. */
static void testA13_query_oversized_bitmap(void) {
    printf("\n  TEST A13: Query with oversized bitmap_size → OK\n");
    int *ptr;
    size_t size = 16 * 4096;
    int num_pages = size / page_size;
    if (cudaMallocManaged(&ptr, size) != cudaSuccess) return;
    for (int i = 0; i < num_pages; i++) cpu_write_page(ptr, i);

    enable_tracking(ptr, size);
    cpu_write_page(ptr, 5);

    unsigned char bm[256];      /* way larger than required (2 bytes) */
    memset(bm, 0xAA, sizeof bm);
    uint64_t num_dirty = 0;
    int rm = query_raw((uint64_t)ptr, size, (uint64_t)bm, sizeof bm, &num_dirty);
    check("oversized buffer accepted", rm == NV_OK);
    check("num_dirty == 1", num_dirty == 1);
    check("page 5 dirty", is_page_dirty(bm, 5));
    /* Bytes past the required 2 bytes should be untouched by the driver
     * in the pages we did not request — driver clears only required_bytes. */

    disable_tracking(ptr, size);
    cudaFree(ptr);
}

/* A14: Reset while tracking is disabled (after prior enable+disable) →
 * reset should be a no-op (not re-enable), leaving state disabled. */
static void testA14_reset_after_disable(void) {
    printf("\n  TEST A14: Reset on disabled (but previously-enabled) range → no-op\n");
    int *ptr;
    size_t size = 8 * 4096;
    if (cudaMallocManaged(&ptr, size) != cudaSuccess) return;

    check("enable ok", enable_tracking(ptr, size) == 0);
    cpu_write_page(ptr, 1);
    check("disable ok", disable_tracking(ptr, size) == 0);

    /* Reset should not resurrect tracking. */
    check("reset returns NV_OK on disabled range", reset_raw((uint64_t)ptr, size) == NV_OK);

    /* A write afterwards should NOT be tracked (tracking still disabled). */
    cpu_write_page(ptr, 2);
    unsigned char bm[2] = {0};
    uint64_t num_dirty = 0;
    int rm = query_raw((uint64_t)ptr, size, (uint64_t)bm, sizeof bm, &num_dirty);
    check("post-reset query ok", rm == NV_OK);
    /* Bitmap still holds page 1 from before disable; it was NOT cleared. */
    check("pre-disable bit still present (page 1)", is_page_dirty(bm, 1));
    check("page 2 not tracked (tracking disabled)", !is_page_dirty(bm, 2));

    cudaFree(ptr);
}

/* A15: Enable on a range backed by plain malloc (non-managed) →
 * current driver iterates managed ranges in [base, base+length]; a malloc'd
 * range has zero managed ranges, so the loop body is never entered and
 * NV_OK is returned. This test documents that behavior (silent no-op). */
static void testA15_enable_non_managed(void) {
    printf("\n  TEST A15: Enable on non-managed (malloc'd) range → silent no-op (documents)\n");
    size_t size = 8 * 4096;
    void *buf = aligned_alloc(page_size, size);
    if (!buf) return;

    int rm = enable_raw((uint64_t)buf, size);
    /* Current implementation: silently returns NV_OK. This is arguably a
     * bug (should be NV_ERR_INVALID_ADDRESS) but we document here. */
    check("enable on non-managed returns NV_OK (documents current behavior)", rm == NV_OK);

    disable_raw((uint64_t)buf, size);   /* best-effort cleanup */
    free(buf);
}


/* ======================================================================
 * MAIN
 * ====================================================================== */
int main() {
    int *managed_ptr;
    size_t alloc_size = 64 * 4096;  // 64 pages
    page_size = getpagesize();

    printf("==========================================================\n");
    printf("  UVM Dirty Tracking — End-to-End Test Suite\n");
    printf("==========================================================\n");
    printf("  Page size: %d bytes\n", page_size);
    printf("  Allocation: %zu bytes (%zu pages)\n", alloc_size, alloc_size / page_size);

    // Allocate managed memory
    cudaError_t cerr = cudaMallocManaged(&managed_ptr, alloc_size);
    if (cerr != cudaSuccess) {
        fprintf(stderr, "cudaMallocManaged failed: %s\n", cudaGetErrorString(cerr));
        return 1;
    }
    printf("  Managed ptr: %p\n", managed_ptr);

    // Find UVM fd
    uvm_fd = find_uvm_fd();
    if (uvm_fd < 0) {
        fprintf(stderr, "Could not find /dev/nvidia-uvm fd\n");
        cudaFree(managed_ptr);
        return 1;
    }
    printf("  UVM fd: %d\n", uvm_fd);

    // Run existing tests
    test1_enable_no_writes(managed_ptr, alloc_size);
    test2_cpu_writes(managed_ptr, alloc_size);
    test3_gpu_writes(managed_ptr, alloc_size);
    test4_mixed_writes(managed_ptr, alloc_size);
    test5_reset_epoch(managed_ptr, alloc_size);
    test6_query_non_destructive(managed_ptr, alloc_size);
    test7_pre_enable_writes_not_tracked(managed_ptr, alloc_size);
    test8_read_not_dirty(managed_ptr, alloc_size);
    test9_double_write(managed_ptr, alloc_size);
    test10_multiple_epochs(managed_ptr, alloc_size);

    // Group A — lifecycle & error handling (each test owns its allocation)
    printf("\n==========================================================\n");
    printf("  GROUP A: Lifecycle & Error Handling\n");
    printf("==========================================================\n");
    testA1_double_enable();
    testA2_disable_without_enable();
    testA3_reset_without_enable();
    testA4_query_without_enable();
    testA5_query_after_disable();
    testA6_disable_then_enable();
    testA7_double_disable();
    testA8_unaligned_base();
    testA9_unaligned_length();
    testA10_zero_length();
    testA11_query_null_bitmap();
    testA12_query_undersized_bitmap();
    testA13_query_oversized_bitmap();
    testA14_reset_after_disable();
    testA15_enable_non_managed();

    // Summary
    printf("\n==========================================================\n");
    printf("  Results: %d/%d tests passed\n", tests_passed, tests_total);
    printf("==========================================================\n");

    cudaFree(managed_ptr);
    return (tests_passed == tests_total) ? 0 : 1;
}

