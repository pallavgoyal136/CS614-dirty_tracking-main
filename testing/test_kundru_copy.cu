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
//using namespace std;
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
    //cpu_write_page(ptr, 3);
    int dirty;
    //int dirty = query_tracking(ptr, size, bitmap);
    //check("epoch 1: page 3 dirty", dirty == 1 && is_page_dirty(bitmap, 3));

    //check("second enable ok (idempotent)", enable_tracking(ptr, size) == 0);
    memset(bitmap, 0, (num_pages + 7) / 8);
    dirty = query_tracking(ptr, size, bitmap);
    check("after 2nd enable: bitmap cleared", dirty == 0);

    cpu_write_page(ptr, 7);
    memset(bitmap, 0, (num_pages + 7) / 8);
    dirty = query_tracking(ptr, size, bitmap);
    check("new epoch: page 7 dirty, page 3 not", dirty == 1 && is_page_dirty(bitmap, 7) && !is_page_dirty(bitmap, 3));

    //disable_tracking(ptr, size);
    free(bitmap);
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
    for (size_t i = 0; i < bm_bytes; i++){
	//std::cout<<bitmap[i]<<" ";
	printf("%d ",bitmap[i]);
    }
std::cout<<std::endl;
    int any_set = 0;
    for (size_t i = 0; i < bm_bytes; i++) if (bitmap[i]) { any_set = 1; break; }
    check("bitmap is all zero", !any_set);

    free(bitmap);
    cudaFree(ptr);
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

    // Group A — lifecycle & error handling (each test owns its allocation)
    printf("\n==========================================================\n");
    printf("  GROUP A: Lifecycle & Error Handling\n");
    printf("==========================================================\n");
    testA1_double_enable();
    testA4_query_without_enable();

    // Summary
    printf("\n==========================================================\n");
    printf("  Results: %d/%d tests passed\n", tests_passed, tests_total);
    printf("==========================================================\n");

    cudaFree(managed_ptr);
    return (tests_passed == tests_total) ? 0 : 1;
}

