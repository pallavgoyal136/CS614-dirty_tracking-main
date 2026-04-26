/*******************************************************************************
 * test_dirty_tracking_stub.cu
 *
 * Minimal test to verify the ioctl plumbing works end-to-end.
 * This does NOT test actual dirty tracking — it only verifies:
 *
 *   1. We can find the CUDA runtime's UVM fd
 *   2. The ioctl numbers are correct and reach the kernel
 *   3. Params are correctly copied to/from userspace
 *   4. rmStatus is returned properly
 *   5. All 4 ioctls (enable, query, reset, disable) are dispatched
 *
 * After running, check dmesg for "[dirty_tracking]" messages:
 *   sudo dmesg | grep dirty_tracking
 *
 * COMPILE:
 *   nvcc -o test_stub test_dirty_tracking_stub.cu
 *
 * RUN:
 *   sudo ./test_stub
 *
 ******************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <errno.h>
#include <cuda_runtime.h>

#include "uvm_dirty_tracking_user.h"

/* ---- Find the CUDA runtime's UVM fd ---- */
static int find_uvm_fd(void)
{
    char path[256];
    char target[256];
    ssize_t len;

    for (int fd = 0; fd < 1024; fd++) {
        snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
        len = readlink(path, target, sizeof(target) - 1);
        if (len < 0)
            continue;
        target[len] = '\0';
        if (strstr(target, "nvidia-uvm") != NULL)
            return fd;
    }
    return -1;
}

/* ---- Helpers ---- */
static const char *pass_fail(int condition)
{
    return condition ? "\033[32mPASS\033[0m" : "\033[31mFAIL\033[0m";
}

static int tests_passed = 0;
static int tests_total  = 0;

static void check(const char *name, int condition)
{
    tests_total++;
    if (condition) tests_passed++;
    printf("  [%s] %s\n", pass_fail(condition), name);
}

/* =========================================================================
 * MAIN
 * ========================================================================= */
int main()
{
    int *managed_ptr;
    size_t alloc_size = 16 * 4096;  // 16 pages = 64 KB
    int page_size = getpagesize();
    int ret;

    printf("==============================================\n");
    printf("  UVM Dirty Tracking — IOCTL Plumbing Test\n");
    printf("==============================================\n\n");

    /* ---- Step 1: CUDA init (forces UVM fd creation) ---- */
    printf("[Step 1] Initializing CUDA and allocating managed memory...\n");
    cudaError_t cerr = cudaMallocManaged(&managed_ptr, alloc_size);
    if (cerr != cudaSuccess) {
        fprintf(stderr, "  cudaMallocManaged failed: %s\n", cudaGetErrorString(cerr));
        return 1;
    }

    // Touch it so UVM creates the VA range and block
    managed_ptr[0] = 42;
    printf("  Managed ptr: %p, size: %zu bytes (%zu pages)\n\n",
           managed_ptr, alloc_size, alloc_size / page_size);

    /* ---- Step 2: Find UVM fd ---- */
    printf("[Step 2] Finding CUDA runtime's UVM fd...\n");
    int uvm_fd = find_uvm_fd();
    check("Found /dev/nvidia-uvm fd", uvm_fd >= 0);
    if (uvm_fd < 0) {
        fprintf(stderr, "  ERROR: Could not find UVM fd. Is nvidia-uvm loaded?\n");
        cudaFree(managed_ptr);
        return 1;
    }
    printf("  UVM fd = %d\n\n", uvm_fd);

    /* ---- Test A: ENABLE ---- */
    printf("[Test A] UVM_ENABLE_DIRTY_TRACKING\n");
    {
        UVM_ENABLE_DIRTY_TRACKING_PARAMS params;
        memset(&params, 0, sizeof(params));
        params.base   = (uint64_t)managed_ptr;
        params.length = (uint64_t)alloc_size;

        ret = ioctl(uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &params);
        check("ioctl() returned 0 (syscall success)", ret == 0);
        if (ret != 0)
            printf("    errno=%d (%s)\n", errno, strerror(errno));
        check("rmStatus == NV_OK", params.rmStatus == NV_OK);
        if (params.rmStatus != NV_OK)
            printf("    rmStatus=0x%x (%s)\n", params.rmStatus, nv_status_string(params.rmStatus));
    }
    printf("\n");

    /* ---- Test B: QUERY ---- */
    printf("[Test B] UVM_QUERY_DIRTY_TRACKING\n");
    {
        size_t num_pages = alloc_size / page_size;
        size_t bitmap_bytes = (num_pages + 7) / 8;
        unsigned char *bitmap = (unsigned char *)calloc(1, bitmap_bytes);

        UVM_QUERY_DIRTY_TRACKING_PARAMS params;
        memset(&params, 0, sizeof(params));
        params.base         = (uint64_t)managed_ptr;
        params.length       = (uint64_t)alloc_size;
        params.dirty_bitmap = (uint64_t)bitmap;
        params.bitmap_size  = (uint64_t)bitmap_bytes;

        ret = ioctl(uvm_fd, UVM_QUERY_DIRTY_TRACKING, &params);
        check("ioctl() returned 0 (syscall success)", ret == 0);
        if (ret != 0)
            printf("    errno=%d (%s)\n", errno, strerror(errno));
        check("rmStatus == NV_OK", params.rmStatus == NV_OK);
        if (params.rmStatus != NV_OK)
            printf("    rmStatus=0x%x (%s)\n", params.rmStatus, nv_status_string(params.rmStatus));
        check("num_dirty == 0 (stub returns 0)", params.num_dirty == 0);
        printf("    num_dirty = %lu\n", (unsigned long)params.num_dirty);

        free(bitmap);
    }
    printf("\n");

    /* ---- Test C: RESET ---- */
    printf("[Test C] UVM_RESET_DIRTY_TRACKING\n");
    {
        UVM_RESET_DIRTY_TRACKING_PARAMS params;
        memset(&params, 0, sizeof(params));
        params.base   = (uint64_t)managed_ptr;
        params.length = (uint64_t)alloc_size;

        ret = ioctl(uvm_fd, UVM_RESET_DIRTY_TRACKING, &params);
        check("ioctl() returned 0 (syscall success)", ret == 0);
        if (ret != 0)
            printf("    errno=%d (%s)\n", errno, strerror(errno));
        check("rmStatus == NV_OK", params.rmStatus == NV_OK);
        if (params.rmStatus != NV_OK)
            printf("    rmStatus=0x%x (%s)\n", params.rmStatus, nv_status_string(params.rmStatus));
    }
    printf("\n");

    /* ---- Test D: DISABLE ---- */
    printf("[Test D] UVM_DISABLE_DIRTY_TRACKING\n");
    {
        UVM_DISABLE_DIRTY_TRACKING_PARAMS params;
        memset(&params, 0, sizeof(params));
        params.base   = (uint64_t)managed_ptr;
        params.length = (uint64_t)alloc_size;

        ret = ioctl(uvm_fd, UVM_DISABLE_DIRTY_TRACKING, &params);
        check("ioctl() returned 0 (syscall success)", ret == 0);
        if (ret != 0)
            printf("    errno=%d (%s)\n", errno, strerror(errno));
        check("rmStatus == NV_OK", params.rmStatus == NV_OK);
        if (params.rmStatus != NV_OK)
            printf("    rmStatus=0x%x (%s)\n", params.rmStatus, nv_status_string(params.rmStatus));
    }
    printf("\n");

    /* ---- Test E: Validation (bad alignment) ---- */
    printf("[Test E] Validation: unaligned base should fail\n");
    {
        UVM_ENABLE_DIRTY_TRACKING_PARAMS params;
        memset(&params, 0, sizeof(params));
        params.base   = (uint64_t)managed_ptr + 7;  // NOT page-aligned
        params.length = (uint64_t)alloc_size;

        ret = ioctl(uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &params);
        check("ioctl() returned 0 (syscall success)", ret == 0);
        check("rmStatus == NV_ERR_INVALID_ARGUMENT", params.rmStatus == NV_ERR_INVALID_ARGUMENT);
        if (params.rmStatus != NV_ERR_INVALID_ARGUMENT)
            printf("    rmStatus=0x%x (%s) [expected INVALID_ARGUMENT=0x%x]\n",
                   params.rmStatus, nv_status_string(params.rmStatus), NV_ERR_INVALID_ARGUMENT);
    }
    printf("\n");

    /* ---- Test F: Validation (zero length) ---- */
    printf("[Test F] Validation: zero length should fail\n");
    {
        UVM_ENABLE_DIRTY_TRACKING_PARAMS params;
        memset(&params, 0, sizeof(params));
        params.base   = (uint64_t)managed_ptr;
        params.length = 0;

        ret = ioctl(uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &params);
        check("ioctl() returned 0 (syscall success)", ret == 0);
        check("rmStatus == NV_ERR_INVALID_ARGUMENT", params.rmStatus == NV_ERR_INVALID_ARGUMENT);
    }
    printf("\n");

    /* ---- Summary ---- */
    printf("==============================================\n");
    printf("  Results: %d/%d tests passed\n", tests_passed, tests_total);
    printf("==============================================\n\n");

    if (tests_passed == tests_total) {
        printf("All tests passed! Now check dmesg:\n");
        printf("  sudo dmesg | grep dirty_tracking\n\n");
        printf("You should see:\n");
        printf("  [dirty_tracking] uvm_api_enable called from userspace\n");
        printf("  [dirty_tracking] ENABLE called: base=0x... length=0x...\n");
        printf("  [dirty_tracking] uvm_api_query called from userspace\n");
        printf("  [dirty_tracking] QUERY called: base=0x... ...\n");
        printf("  [dirty_tracking] uvm_api_reset called from userspace\n");
        printf("  [dirty_tracking] RESET called: base=0x... ...\n");
        printf("  [dirty_tracking] uvm_api_disable called from userspace\n");
        printf("  [dirty_tracking] DISABLE called: base=0x... ...\n");
    } else {
        printf("Some tests failed. Common issues:\n");
        printf("  - ioctl returns -1 with ENOTTY: ioctl number mismatch\n");
        printf("  - ioctl returns -1 with EINVAL: param struct size mismatch\n");
        printf("  - rmStatus wrong: check NV_STATUS values in header\n");
    }

    cudaFree(managed_ptr);
    return (tests_passed == tests_total) ? 0 : 1;
}

