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

/* ---- Updated Test Cases ---- */

void test_read_only_no_dirty() {
    int *managed_ptr;
    size_t size = 4096;
    printf("\n--- Running: Read-Only Access (CPU & GPU) ---\n");

    cudaMallocManaged(&managed_ptr, size);
    managed_ptr[0] = 100; 
    cudaDeviceSynchronize();

    UVM_ENABLE_DIRTY_TRACKING_PARAMS en_params = {(uint64_t)managed_ptr, size, 0};
    ioctl(uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &en_params);

    volatile int cpu_val = managed_ptr[0];
    (void)cpu_val;

    gpu_read_kernel<<<1, 1>>>(managed_ptr);
    cudaDeviceSynchronize();

    int dirty_count = query_tracking(managed_ptr, size, NULL);
    check("Dirty count is 0 after read-only access", dirty_count == 0);
    
    cudaFree(managed_ptr);
}

void test_clean_to_dirty() {
    int *managed_ptr;
    size_t size = 4096;
    printf("\n--- Running: Clean-to-Dirty Transition ---\n");

    cudaMallocManaged(&managed_ptr, size);
    managed_ptr[0] = 0; 
    cudaDeviceSynchronize();

    UVM_ENABLE_DIRTY_TRACKING_PARAMS en_params = {(uint64_t)managed_ptr, size, 0};
    ioctl(uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &en_params);

    gpu_write_kernel<<<1, 1>>>(managed_ptr, 42);
    cudaDeviceSynchronize();

    int dirty_count = query_tracking(managed_ptr, size, NULL);
    check("Dirty bit set after GPU write", dirty_count > 0);
    
    cudaFree(managed_ptr);
}

void test_dirty_persistence() {
    int *managed_ptr;
    size_t size = 8192;
    int arrsize = size/sizeof(int);
    printf("\n--- Running: Dirty-to-Dirty Persistence ---\n");
 
    cudaMallocManaged(&managed_ptr, size);
//    managed_ptr[0] = 0;
    UVM_ENABLE_DIRTY_TRACKING_PARAMS en_params = {(uint64_t)managed_ptr, size, 0};
    ioctl(uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &en_params);
    cout << en_params.rmStatus << endl;
//    gpu_write_kernel<<<1, 1>>>(managed_ptr, 1);
    cudaDeviceSynchronize();
//    cout<<getpagesize()<<endl;    
    for (int i = 0; i < arrsize; i++) {
        gpu_write_kernel<<<1, 1>>>(managed_ptr + i, i);
      //  managed_ptr[i] = i;
    }
    cudaDeviceSynchronize();
/*
    for (int i=0;i<8192;i++) {
      if(managed_ptr[i]!=i){ cout << i << "th index not updated" << endl;
      break;
}
    }*/
    int dirty_count = query_tracking(managed_ptr, size, NULL);
    cout << dirty_count << endl;
    check("Dirty state persisted after heavy writes", dirty_count == 2);

    cudaFree(managed_ptr);
}

void test_multi_page_ping_pong() {
    int *managed_ptr;
    size_t num_pages = 16;
    size_t size = num_pages * 4096;
    int num_elements = size / sizeof(int);
    printf("\n--- Running: Multi-Page Ping-Pong ---\n");

    cudaMallocManaged(&managed_ptr, size);
    UVM_ENABLE_DIRTY_TRACKING_PARAMS en_params = {(uint64_t)managed_ptr, size, 0};
    ioctl(uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &en_params);

    int threads = 256;
    int blocks = (num_elements + threads - 1) / threads;
    gpu_multi_page_write<<<blocks, threads>>>(managed_ptr, num_elements, 7);
    cudaDeviceSynchronize();

    for(int i=0; i<num_elements; i++) managed_ptr[i] = 8; 

    UVM_RESET_DIRTY_TRACKING_PARAMS reset_params = {(uint64_t)managed_ptr, size, 0};
    ioctl(uvm_fd, UVM_RESET_DIRTY_TRACKING, &reset_params);

    gpu_multi_page_write<<<blocks, threads>>>(managed_ptr, num_elements, 9);
    cudaDeviceSynchronize();

    int final_dirty = query_tracking(managed_ptr, size, NULL);
    check("Multi-page tracking consistent after migration", final_dirty == (int)num_pages);

    cudaFree(managed_ptr);
}

void test_reset_and_partial_write() {
    int *ptrA, *ptrB;
    size_t num_pages = 4;
    size_t size = num_pages * 4096;
    printf("\n--- Running: Reset and Partial Write Tracking ---\n");

    cudaMallocManaged(&ptrA, size);
    cudaMallocManaged(&ptrB, size);
    
    UVM_ENABLE_DIRTY_TRACKING_PARAMS enA = {(uint64_t)ptrA, size, 0};
    UVM_ENABLE_DIRTY_TRACKING_PARAMS enB = {(uint64_t)ptrB, size, 0};
    ioctl(uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &enA);
    ioctl(uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &enB);

    gpu_multi_page_write<<<1, 256>>>(ptrA, size/sizeof(int), 10);
    cudaDeviceSynchronize();

    UVM_RESET_DIRTY_TRACKING_PARAMS resetA = {(uint64_t)ptrA, size, 0};
    ioctl(uvm_fd, UVM_RESET_DIRTY_TRACKING, &resetA);

    gpu_write_kernel<<<1, 1>>>(ptrA, 99); 
    gpu_multi_page_write<<<1, 256>>>(ptrB, size/sizeof(int), 20);
    cudaDeviceSynchronize();

    int dirtyA = query_tracking(ptrA, size, NULL);
    int dirtyB = query_tracking(ptrB, size, NULL);
    cout << dirtyA << " "<< dirtyB << endl;
    check("Array A partial write tracked (1 page)", dirtyA == 1);
    check("Array B full write tracked", dirtyB == 1);

    cudaFree(ptrA);
    cudaFree(ptrB);
}

void test_interleaved_cpu_gpu_writes() {
    int *managed_ptr;
    size_t num_pages = 2;
    size_t size = num_pages * 4096;
    printf("\n--- Running: Interleaved CPU/GPU Writes ---\n");

    cudaMallocManaged(&managed_ptr, size);
    UVM_ENABLE_DIRTY_TRACKING_PARAMS en = {(uint64_t)managed_ptr, size, 0};
    ioctl(uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &en);

    gpu_write_kernel<<<1, 1>>>(managed_ptr, 100); 
    cudaDeviceSynchronize();
    managed_ptr[1024] = 200; 

    int count = query_tracking(managed_ptr, size, NULL);
    check("Interleaved CPU/GPU writes tracked", count == 2);

    UVM_RESET_DIRTY_TRACKING_PARAMS reset = {(uint64_t)managed_ptr, size, 0};
    ioctl(uvm_fd, UVM_RESET_DIRTY_TRACKING, &reset);

    managed_ptr[0] = 300;
    gpu_write_kernel<<<1, 1>>>(managed_ptr + 1024, 400);
    cudaDeviceSynchronize();

    count = query_tracking(managed_ptr, size, NULL);
    check("Interleaved swap tracking successful", count == 2);

    cudaFree(managed_ptr);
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
        test_read_only_no_dirty,
        test_clean_to_dirty,
        test_dirty_persistence,
        test_multi_page_ping_pong,
        test_reset_and_partial_write,
        test_interleaved_cpu_gpu_writes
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
