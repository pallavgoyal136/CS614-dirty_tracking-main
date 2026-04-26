/*******************************************************************************
 * perf_dirty_tracking.cu
 *
 * Performance Evaluation Suite for UVM Dirty Page Tracking.
 * * Outputs data in a format ready to be graphed for academic reports.
 * * Build: nvcc -std=c++14 -O3 -I.. -o perf_dirty_tracking perf_dirty_tracking.cu
 * Run:   sudo ./perf_dirty_tracking
 ******************************************************************************/

#include <cuda_runtime.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <chrono>
#include <vector>

#include "uvm_dirty_tracking_user.h" // Your IOCTL definitions

using namespace std::chrono;

static int g_uvm_fd = -1;
static size_t g_page_size = 4096;

// --- Helper Functions (Standard IOCTL wrappers) ---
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

struct QueryResult {
    int dirty_count;
    size_t num_pages;
    std::vector<unsigned char> bitmap;
};

static bool query_tracking(void *base, size_t length, QueryResult *out = nullptr)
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

// --- GPU Kernels ---
__global__ void gpu_stride_write(int *base, size_t num_pages, int elements_per_page) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_pages) {
        // Write exactly one integer per page to force a page fault
        base[tid * elements_per_page] = 1;
    }
}

__global__ void gpu_sparse_write(int *base, size_t num_pages, int elements_per_page, int step) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_pages && (tid % step == 0)) {
        base[tid * elements_per_page] = 1;
    }
}

// ============================================================================
// EXPERIMENT 1: Control Plane Scaling (IOCTL Latency)
// Hypothesis: Enable/Reset scale linearly O(N) due to block iteration. 
// Query scales linearly O(N) due to copy_to_user.
// ============================================================================
void benchmark_ioctl_scaling() {
    printf("\n--- EXPERIMENT 1: IOCTL Scaling Latency (Microseconds) ---\n");
    printf("%-15s %-15s %-15s %-15s\n", "Size (MB)", "Enable (us)", "Query (us)", "Reset (us)");

    size_t sizes_mb[] = {2, 16, 64, 256, 1024}; // Up to 1GB

    for (size_t mb : sizes_mb) {
        size_t bytes = mb * 1024 * 1024;
        int *ptr;
        cudaMallocManaged(&ptr, bytes);
        
        // Touch to ensure allocation
        cudaMemset(ptr, 0, bytes);
        cudaDeviceSynchronize();

        // Time ENABLE
        auto start = high_resolution_clock::now();
        enable_tracking(ptr, bytes);
        auto end = high_resolution_clock::now();
        long enable_us = duration_cast<microseconds>(end - start).count();

        // Force faults so Query has work to do
        size_t num_pages = bytes / g_page_size;
        gpu_stride_write<<<(num_pages + 255) / 256, 256>>>(ptr, num_pages, g_page_size / sizeof(int));
        cudaDeviceSynchronize();

        // Time QUERY
        start = high_resolution_clock::now();
        query_tracking(ptr, bytes);
        end = high_resolution_clock::now();
        long query_us = duration_cast<microseconds>(end - start).count();

        // Time RESET
        start = high_resolution_clock::now();
        reset_tracking(ptr, bytes);
        end = high_resolution_clock::now();
        long reset_us = duration_cast<microseconds>(end - start).count();

        printf("%-15zu %-15ld %-15ld %-15ld\n", mb, enable_us, query_us, reset_us);

        disable_tracking(ptr, bytes);
        cudaFree(ptr);
    }
}

// ============================================================================
// EXPERIMENT 2: Data Plane Overhead (Page Fault Penalty)
// Hypothesis: Tracking ON will be significantly slower on first-touch because
// the GPU must trap to the OS to set the dirty bit and upgrade PTEs.
// ============================================================================
void benchmark_page_fault_penalty() {
    printf("\n--- EXPERIMENT 2: GPU First-Touch Fault Penalty ---\n");
    printf("%-15s %-15s %-15s %-15s\n", "Size (MB)", "Track OFF (ms)", "Track ON (ms)", "Overhead X");

    size_t sizes_mb[] = {16, 64, 256, 512};

    for (size_t mb : sizes_mb) {
        size_t bytes = mb * 1024 * 1024;
        size_t num_pages = bytes / g_page_size;
        int epp = g_page_size / sizeof(int);
        int blocks = (num_pages + 255) / 256;
        int *ptr;

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        // --- RUN 1: TRACKING OFF (Baseline) ---
        cudaMallocManaged(&ptr, bytes);
//        cudaMemset(ptr, 0, bytes); // Pre-fault to CPU
        
        cudaEventRecord(start);
        gpu_stride_write<<<blocks, 256>>>(ptr, num_pages, epp);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        float time_off_ms = 0;
        cudaEventElapsedTime(&time_off_ms, start, stop);
        cudaFree(ptr);

        // --- RUN 2: TRACKING ON ---
        cudaMallocManaged(&ptr, bytes);
//        cudaMemset(ptr, 0, bytes); // Pre-fault to CPU
        enable_tracking(ptr, bytes); // Revoke write permissions!
        
        cudaEventRecord(start);
        gpu_stride_write<<<blocks, 256>>>(ptr, num_pages, epp); // Forces UVM fault handler to trigger
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        float time_on_ms = 0;
        cudaEventElapsedTime(&time_on_ms, start, stop);

        disable_tracking(ptr, bytes);
        cudaFree(ptr);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        float overhead = time_on_ms / time_off_ms;
        printf("%-15zu %-15.3f %-15.3f %.2fx slower\n", mb, time_off_ms, time_on_ms, overhead);
    }
}

// ============================================================================
// EXPERIMENT 3: Simulated ML Epoch / Solver Loop
// Represents a real application repeatedly computing, querying, and resetting.
// ============================================================================
// ============================================================================
// EXPERIMENT 3: Simulated ML Epoch / Solver Loop
// Compares an entire application's runtime with Tracking OFF vs Tracking ON.
// ============================================================================
void benchmark_application_loop() {
    printf("\n--- EXPERIMENT 3: Simulated Real-World Application Loop ---\n");
    printf("%-15s %-15s %-15s %-15s\n", "Epochs", "Baseline (ms)", "Tracked (ms)", "Total Overhead");
    
    size_t mb = 256;
    size_t bytes = mb * 1024 * 1024;
    size_t num_pages = bytes / g_page_size;
    int epp = g_page_size / sizeof(int);
    int blocks = (num_pages + 255) / 256;
    int epochs = 50;
    
    int *ptr;
    cudaMallocManaged(&ptr, bytes);
    
    // ---------------------------------------------------------
    // RUN 1: BASELINE (Tracking OFF)
    // Pure compute loop. No faults, no queries, no resets.
    // ---------------------------------------------------------
//    cudaMemset(ptr, 0, bytes); // Pre-fault to GPU
    cudaDeviceSynchronize();

    auto start_baseline = high_resolution_clock::now();
    for (int i = 0; i < epochs; i++) {
        gpu_sparse_write<<<blocks, 256>>>(ptr, num_pages, epp, 4);
        cudaDeviceSynchronize();
    }
    auto end_baseline = high_resolution_clock::now();
    long baseline_ms = duration_cast<milliseconds>(end_baseline - start_baseline).count();

    // ---------------------------------------------------------
    // RUN 2: TRACKED (Tracking ON)
    // Compute + UVM Page Faults + Query IOCTL + Reset IOCTL
    // ---------------------------------------------------------
//    cudaMemset(ptr, 0, bytes);
    cudaDeviceSynchronize();
    
    enable_tracking(ptr, bytes); // Turn on the tracking engine

    auto start_tracked = high_resolution_clock::now();
    for (int i = 0; i < epochs; i++) {
        // 1. GPU Compute (will trigger UVM page faults!)
        gpu_sparse_write<<<blocks, 256>>>(ptr, num_pages, epp, 4);
        cudaDeviceSynchronize();

        QueryResult res;
        query_tracking(ptr, bytes, &res);
        (void)res.dirty_count; // Simulate app consuming the data without spamming printf

        // 3. App resets the bitmap for the next epoch
        reset_tracking(ptr, bytes);
    }
    auto end_tracked = high_resolution_clock::now();
    long tracked_ms = duration_cast<milliseconds>(end_tracked - start_tracked).count();

    disable_tracking(ptr, bytes);
    cudaFree(ptr);

    // --- Results ---
    float overhead = (float)tracked_ms / baseline_ms;
    printf("%-15d %-15ld %-15ld %.2fx slower\n", epochs, baseline_ms, tracked_ms, overhead);
} 
int main() {
    // Best practice from your other file: dynamically get page size
    g_page_size = (size_t)getpagesize(); 

    // 1. THE FIX: Wake up the CUDA runtime FIRST!
    // This forces the OS to actually open the /dev/nvidia-uvm file descriptor.
    if (cudaFree(0) != cudaSuccess) {
        fprintf(stderr, "Fatal error: CUDA runtime initialization failed.\n");
        return 1;
    }

    // 2. NOW we can safely search for the file descriptor
    g_uvm_fd = find_uvm_fd();
    if (g_uvm_fd < 0) {
        fprintf(stderr, "Fatal error: Could not find nvidia-uvm file descriptor. Are you running as root?\n");
        return 1;
    }

    printf("Successfully hooked into nvidia-uvm (fd: %d)\n", g_uvm_fd);
    printf("Warming up GPU...\n");

    // 3. Run the benchmarks
    benchmark_ioctl_scaling();
    benchmark_page_fault_penalty();
    benchmark_application_loop();

    return 0;
}
