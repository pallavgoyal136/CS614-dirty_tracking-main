#ifndef CORRECTNESS_TESTING_UVM_DT_TEST_COMMON_H
#define CORRECTNESS_TESTING_UVM_DT_TEST_COMMON_H

#include "uvm_dt_ioctl.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <thread>
#include <unistd.h>
#include <sys/ioctl.h>

#include <vector>

enum class TestKind
{
    Strict,
    Probe,
};

struct QueryResult
{
    int dirty_count;
    size_t num_pages;
    std::vector<unsigned char> bitmap;
};

struct TestCase
{
    const char *suite;
    const char *name;
    const char *summary;
    TestKind kind;
    bool (*fn)();
};

extern int g_uvm_fd;
extern int g_device;
extern size_t g_page_size;
extern int g_assertions_total;
extern int g_assertions_passed;

inline const char *pass_fail(bool cond)
{
    return cond ? "\033[32mPASS\033[0m" : "\033[31mFAIL\033[0m";
}

inline const char *kind_string(TestKind kind)
{
    return kind == TestKind::Probe ? "probe" : "strict";
}

inline bool expect_true(const char *label, bool cond)
{
    ++g_assertions_total;
    if (cond)
        ++g_assertions_passed;

    printf("    [%s] %s\n", pass_fail(cond), label);
    return cond;
}

inline bool expect_cuda_success(const char *label, cudaError_t status)
{
    bool ok = expect_true(label, status == cudaSuccess);

    if (!ok)
        printf("        cuda error: %s\n", cudaGetErrorString(status));

    return ok;
}

inline bool expect_equal_int(const char *label, int actual, int expected)
{
    bool ok = expect_true(label, actual == expected);
    if (!ok)
        printf("        expected=%d actual=%d\n", expected, actual);
    return ok;
}

inline bool expect_in_range(const char *label, int value, int low, int high)
{
    bool ok = expect_true(label, value >= low && value <= high);
    if (!ok)
        printf("        value=%d range=[%d,%d]\n", value, low, high);
    return ok;
}

inline std::string format_pages(const std::vector<size_t> &pages)
{
    std::string out;

    if (pages.empty())
        return "(none)";

    for (size_t i = 0; i < pages.size(); ++i) {
        char buffer[32];
        snprintf(buffer, sizeof(buffer), "%s%zu", i == 0 ? "" : " ", pages[i]);
        out += buffer;
    }

    return out;
}

inline int find_uvm_fd()
{
    char path[256];
    char target[256];

    for (int fd = 0; fd < 1024; ++fd) {
        ssize_t len;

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

inline bool sync_cuda(const char *label)
{
    cudaError_t status = cudaDeviceSynchronize();
    bool ok = expect_true(label, status == cudaSuccess);

    if (!ok)
        printf("        cuda error: %s\n", cudaGetErrorString(status));

    return ok;
}

inline bool init_test_runtime()
{
    int *scratch = NULL;
    cudaError_t status;

    if (g_uvm_fd >= 0)
        return true;

    g_page_size = (size_t)sysconf(_SC_PAGESIZE);

    status = cudaGetDevice(&g_device);
    if (status != cudaSuccess) {
        fprintf(stderr, "cudaGetDevice failed: %s\n", cudaGetErrorString(status));
        return false;
    }

    status = cudaMallocManaged(&scratch, g_page_size);
    if (status != cudaSuccess) {
        fprintf(stderr, "cudaMallocManaged failed during init: %s\n",
                cudaGetErrorString(status));
        return false;
    }

    scratch[0] = 1;
    status = cudaDeviceSynchronize();
    if (status != cudaSuccess) {
        fprintf(stderr, "cudaDeviceSynchronize failed during init: %s\n",
                cudaGetErrorString(status));
        cudaFree(scratch);
        return false;
    }

    g_uvm_fd = find_uvm_fd();
    cudaFree(scratch);

    if (g_uvm_fd < 0) {
        fprintf(stderr, "could not find nvidia-uvm fd after CUDA initialization\n");
        return false;
    }

    return true;
}

inline int enable_raw(uint64_t base, uint64_t length)
{
    UVM_ENABLE_DIRTY_TRACKING_PARAMS params;

    memset(&params, 0, sizeof(params));
    params.base = base;
    params.length = length;

    if (ioctl(g_uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &params) != 0)
        return -1;

    return (int)params.rmStatus;
}

inline int disable_raw(uint64_t base, uint64_t length)
{
    UVM_DISABLE_DIRTY_TRACKING_PARAMS params;

    memset(&params, 0, sizeof(params));
    params.base = base;
    params.length = length;

    if (ioctl(g_uvm_fd, UVM_DISABLE_DIRTY_TRACKING, &params) != 0)
        return -1;

    return (int)params.rmStatus;
}

inline int reset_raw(uint64_t base, uint64_t length)
{
    UVM_RESET_DIRTY_TRACKING_PARAMS params;

    memset(&params, 0, sizeof(params));
    params.base = base;
    params.length = length;

    if (ioctl(g_uvm_fd, UVM_RESET_DIRTY_TRACKING, &params) != 0)
        return -1;

    return (int)params.rmStatus;
}

inline int query_raw(uint64_t base,
                     uint64_t length,
                     uint64_t bitmap_ptr,
                     uint64_t bitmap_size,
                     uint64_t *out_num_dirty)
{
    UVM_QUERY_DIRTY_TRACKING_PARAMS params;

    memset(&params, 0, sizeof(params));
    params.base = base;
    params.length = length;
    params.dirty_bitmap = bitmap_ptr;
    params.bitmap_size = bitmap_size;

    if (ioctl(g_uvm_fd, UVM_QUERY_DIRTY_TRACKING, &params) != 0)
        return -1;

    if (out_num_dirty)
        *out_num_dirty = params.num_dirty;

    return (int)params.rmStatus;
}

inline bool enable_tracking(void *base, size_t length)
{
    int rm_status = enable_raw((uint64_t)base, (uint64_t)length);

    if (rm_status != NV_OK) {
        printf("        enable failed: rmStatus=0x%x base=%p len=%zu\n",
               rm_status, base, length);
        return false;
    }

    return true;
}

inline bool disable_tracking(void *base, size_t length)
{
    int rm_status = disable_raw((uint64_t)base, (uint64_t)length);

    if (rm_status != NV_OK) {
        printf("        disable failed: rmStatus=0x%x base=%p len=%zu\n",
               rm_status, base, length);
        return false;
    }

    return true;
}

inline bool reset_tracking(void *base, size_t length)
{
    int rm_status = reset_raw((uint64_t)base, (uint64_t)length);

    if (rm_status != NV_OK) {
        printf("        reset failed: rmStatus=0x%x base=%p len=%zu\n",
               rm_status, base, length);
        return false;
    }

    return true;
}

inline bool query_tracking(void *base, size_t length, QueryResult *out)
{
    UVM_QUERY_DIRTY_TRACKING_PARAMS params;
    size_t num_pages = length / g_page_size;
    size_t bitmap_bytes = (num_pages + 7) / 8;
    std::vector<unsigned char> bitmap(bitmap_bytes, 0);
    int ret;

    memset(&params, 0, sizeof(params));
    params.base = (uint64_t)base;
    params.length = (uint64_t)length;
    params.dirty_bitmap = (uint64_t)bitmap.data();
    params.bitmap_size = (uint64_t)bitmap_bytes;

    ret = ioctl(g_uvm_fd, UVM_QUERY_DIRTY_TRACKING, &params);
    if (ret != 0 || params.rmStatus != NV_OK) {
        printf("        query failed: ret=%d rmStatus=0x%x base=%p len=%zu\n",
               ret, params.rmStatus, base, length);
        return false;
    }

    if (out) {
        out->dirty_count = (int)params.num_dirty;
        out->num_pages = num_pages;
        out->bitmap.swap(bitmap);
    }

    return true;
}

inline size_t bytes_for_pages(size_t num_pages)
{
    return num_pages * g_page_size;
}

inline bool is_page_dirty(const std::vector<unsigned char> &bitmap, size_t page_index)
{
    return ((bitmap[page_index / 8] >> (page_index % 8)) & 1U) != 0;
}

inline std::vector<size_t> collect_dirty_pages(const QueryResult &result)
{
    std::vector<size_t> pages;

    for (size_t i = 0; i < result.num_pages; ++i) {
        if (is_page_dirty(result.bitmap, i))
            pages.push_back(i);
    }

    return pages;
}

inline bool expect_query_exact(const char *label,
                               void *base,
                               size_t length,
                               std::initializer_list<size_t> expected_dirty_pages)
{
    QueryResult result;
    std::vector<size_t> expected(expected_dirty_pages);
    std::vector<size_t> actual;
    bool ok = expect_true(label, query_tracking(base, length, &result));

    if (!ok)
        return false;

    actual = collect_dirty_pages(result);
    std::sort(expected.begin(), expected.end());
    std::sort(actual.begin(), actual.end());

    ok = expect_equal_int("dirty-count matches expected",
                          result.dirty_count,
                          (int)expected.size()) && ok;

    ok = expect_true("dirty bitmap matches expected pages", actual == expected) && ok;

    if (actual != expected) {
        printf("        expected pages: %s\n", format_pages(expected).c_str());
        printf("        actual pages:   %s\n", format_pages(actual).c_str());
    }

    return ok;
}

inline int *page_ptr(int *base, size_t page_index)
{
    return base + page_index * (g_page_size / sizeof(int));
}

inline void cpu_write_page(int *base, size_t page_index, int value)
{
    *page_ptr(base, page_index) = value;
}

inline int cpu_read_page(int *base, size_t page_index)
{
    return *page_ptr(base, page_index);
}

inline void cpu_touch_all_pages(int *base, size_t num_pages, int seed)
{
    for (size_t i = 0; i < num_pages; ++i)
        cpu_write_page(base, i, seed + (int)i);
}

inline bool pre_touch_managed_pages(int *base, size_t num_pages, int seed = 0)
{
    cpu_touch_all_pages(base, num_pages, seed);
    return sync_cuda("pre-touch synchronize succeeds");
}

static __global__ void gpu_write_page_kernel(int *base,
                                             int elements_per_page,
                                             int page_index,
                                             int value)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
        base[page_index * elements_per_page] = value;
}

static __global__ void gpu_read_page_kernel(int *base,
                                            int elements_per_page,
                                            int page_index,
                                            int *sink)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
        *sink = base[page_index * elements_per_page];
}

static __global__ void gpu_spin_write_kernel(int *base,
                                             int elements_per_page,
                                             int page_index,
                                             int loops,
                                             int value)
{
    int *target = &base[page_index * elements_per_page];

    if (threadIdx.x == 0 && blockIdx.x == 0) {
        for (int i = 0; i < loops; ++i)
            *target = value + i;
    }
}

inline bool gpu_write_page(int *base, size_t page_index, int value)
{
    int elements_per_page = (int)(g_page_size / sizeof(int));

    gpu_write_page_kernel<<<1, 1>>>(base, elements_per_page, (int)page_index, value);
    return sync_cuda("gpu write completed");
}

inline bool gpu_read_page(int *base, size_t page_index)
{
    int elements_per_page = (int)(g_page_size / sizeof(int));
    int *sink = NULL;
    cudaError_t status;

    status = cudaMallocManaged(&sink, sizeof(int));
    if (status != cudaSuccess) {
        printf("        cudaMallocManaged sink failed: %s\n", cudaGetErrorString(status));
        return false;
    }

    gpu_read_page_kernel<<<1, 1>>>(base, elements_per_page, (int)page_index, sink);
    if (!sync_cuda("gpu read completed")) {
        cudaFree(sink);
        return false;
    }

    cudaFree(sink);
    return true;
}

inline bool gpu_spin_write_async(int *base,
                                 size_t page_index,
                                 int loops,
                                 int value,
                                 cudaStream_t stream)
{
    int elements_per_page = (int)(g_page_size / sizeof(int));

    gpu_spin_write_kernel<<<1, 1, 0, stream>>>(base, elements_per_page, (int)page_index, loops, value);
    return cudaGetLastError() == cudaSuccess;
}

inline bool prefetch_to_device(void *ptr, size_t size, int device, const char *label)
{
    cudaError_t status = cudaMemPrefetchAsync(ptr, size, device, 0);
    bool ok = expect_true(label, status == cudaSuccess);

    if (!ok)
        printf("        cuda error: %s\n", cudaGetErrorString(status));

    if (!ok)
        return false;

    return sync_cuda("prefetch synchronized");
}

inline bool advise_memory(const char *label,
                          void *ptr,
                          size_t size,
                          cudaMemoryAdvise advice,
                          int device)
{
    cudaError_t status = cudaMemAdvise(ptr, size, advice, device);
    bool ok = expect_true(label, status == cudaSuccess);

    if (!ok)
        printf("        cuda error: %s\n", cudaGetErrorString(status));

    return ok;
}

#endif
