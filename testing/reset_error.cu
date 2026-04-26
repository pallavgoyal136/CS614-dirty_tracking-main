#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <errno.h>
#include <stdint.h>

#include <cuda_runtime.h>
#include "uvm_dirty_tracking_user.h"

using namespace std;

/* ---- Global State ---- */
static int tests_passed = 0;
static int tests_total = 0;
static int uvm_fd = -1;
static size_t page_size = 4096;

/* ---- Reporting Helpers ---- */
static const char *pass_fail_str(int cond) {
    return cond ? "\033[32mPASS\033[0m" : "\033[31mFAIL\033[0m";
}

static void check(const char *name, int condition) {
    tests_total++;
    if (condition) tests_passed++;
    printf("    [%s] %s\n", pass_fail_str(condition), name);
}

/* ---- New query_tracking Function ---- */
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

/* ---- GPU Kernels ---- */
__global__ void gpu_write_kernel(int *data, int value) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        data[0] = value;
    }
}

__global__ void gpu_multi_page_write(int *data, int num_elements, int value) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_elements) {
        data[tid] = value;
    }
}

__global__ void gpu_read_kernel(int *data) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int val = data[0];
        (void)val;
    }
}



void test_reset_and_partial_write() {
    int *ptrA;
    size_t num_pages = 4;
    size_t size = num_pages * 4096;
    printf("\n--- Running: Reset and Partial Write Tracking ---\n");

    cudaMallocManaged(&ptrA, size);

    UVM_ENABLE_DIRTY_TRACKING_PARAMS enA = {(uint64_t)ptrA, size, 0};
    ioctl(uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &enA);

    gpu_multi_page_write<<<1, 256>>>(ptrA, size/sizeof(int), 10);
    cudaDeviceSynchronize();

    UVM_RESET_DIRTY_TRACKING_PARAMS resetA = {(uint64_t)ptrA, size, 0};
    ioctl(uvm_fd, UVM_RESET_DIRTY_TRACKING, &resetA);

//    gpu_write_kernel<<<1, 1>>>(ptrA, 99);
 //   cudaDeviceSynchronize();

    int dirtyA = query_tracking(ptrA, size, NULL);

    check("Array A partial write tracked (1 page)", dirtyA == 0);

    cudaFree(ptrA);
}
/* ---- Main Execution ---- */
int main(int argc, char *argv[]) {
    cudaFree(0); // Initialize CUDA context
    page_size = getpagesize();
    cout << page_size << endl;
    uvm_fd = find_uvm_fd();
    if (uvm_fd < 0) {
        fprintf(stderr, " [ERROR] Could not find UVM file descriptor.\n");
        return 1;
    }

    // Determine if we run all tests or a specific one
    // Usage: ./test_suite <all|single> [test_index]
    bool run_all = true;
    int target_test = -1;

    if (argc >= 2) {
        if (strcmp(argv[1], "single") == 0) {
            if (argc < 3) {
                fprintf(stderr, " [ERROR] 'single' mode requires a test number (0-5).\n");
                return 1;
            }
            run_all = false;
            target_test = atoi(argv[2]);
        } else if (strcmp(argv[1], "all") != 0) {
            fprintf(stderr, " [USAGE] %s <all|single> [test_index]\n", argv[0]);
            return 1;
        }
    }

    printf("====================================================\n");
    printf("  UVM Dirty Tracking - Functional Test Suite\n");
    printf("  Connected to UVM Driver (fd: %d)\n", uvm_fd);
    printf("====================================================\n");

    // Array of test functions for easy indexing
    void (*test_funcs[])() = {
        test_reset_and_partial_write,
    };
    int total_available = sizeof(test_funcs) / sizeof(test_funcs[0]);

    if (run_all) {
        for (int i = 0; i < total_available; i++) {
            test_funcs[i]();
        }
    } else {
        printf("one one function is called\n");
        if (target_test >= 0 && target_test < total_available) {
            test_funcs[target_test]();
        } else {
            fprintf(stderr, " [ERROR] Invalid test index %d. Available: 0 to %d\n", target_test, total_available - 1);
            return 1;
        }
    }

    printf("\n====================================================\n");
    printf("  Results: %d/%d tests passed\n", tests_passed, tests_total);
    printf("====================================================\n");

    return (tests_passed == tests_total) ? 0 : 1;
}

