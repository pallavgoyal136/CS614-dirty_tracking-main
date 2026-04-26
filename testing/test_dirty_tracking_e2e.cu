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

    // Run all tests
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
    // Summary
    printf("\n==========================================================\n");
    printf("  Results: %d/%d tests passed\n", tests_passed, tests_total);
    printf("==========================================================\n");

    cudaFree(managed_ptr);
    return (tests_passed == tests_total) ? 0 : 1;
}

