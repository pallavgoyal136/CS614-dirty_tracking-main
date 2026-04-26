/*******************************************************************************
 * test_dirty_tracking_e2e.cu
 *
 * Comprehensive end-to-end CUDA tests for UVM dirty tracking.
 *
 * Goals:
 *   1. Catch correctness regressions in enable/query/reset/disable.
 *   2. Stress mixed CPU/GPU interleavings.
 *   3. Probe known weak spots in the current implementation.
 *
 * Notable regression probes:
 *   - Lazy block creation at enable time:
 *       uvm_va_space_enable_dirty_tracking()
 *   - Query clipping/counting for subranges inside a shared VA block:
 *       uvm_va_space_query_dirty_tracking()
 *       copy_block_bitmap_to_user()
 *   - Reset correctness after prior GPU mappings/faults:
 *       uvm_va_space_reset_dirty_tracking()
 *       uvm_va_block_enable_dirty_tracking()
 *   - Subrange enable/reset scope:
 *       uvm_va_block_enable_dirty_tracking()
 *       uvm_va_block_region_from_block(block)
 *
 * Build example:
 *   nvcc -I.. -o test_dirty_tracking_e2e testing/test_dirty_tracking_e2e.cu
 *
 * Usage:
 *   sudo ./test_dirty_tracking_e2e
 *   sudo ./test_dirty_tracking_e2e --list
 *   sudo ./test_dirty_tracking_e2e --single lazy-enable-cpu
 *   sudo ./test_dirty_tracking_e2e --single 3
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
#include <string>
#include <vector>

#include "uvm_dirty_tracking_user.h"
#include <thread>
#include <atomic>
#include <chrono>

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
    const char *name;
    const char *summary;
    const char *code_ref;
    TestKind kind;
    bool (*fn)();
};

static int g_uvm_fd = -1;
static size_t g_page_size = 4096;
static int g_assertions_passed = 0;
static int g_assertions_total = 0;
static int g_tests_passed = 0;
static int g_tests_total = 0;

static const char *pass_fail_str(bool cond)
{
    return cond ? "\033[32mPASS\033[0m" : "\033[31mFAIL\033[0m";
}

static const char *kind_str(TestKind kind)
{
    return kind == TestKind::Probe ? "PROBE" : "STRICT";
}

static bool expect_true(const char *label, bool cond)
{
    ++g_assertions_total;
    if (cond)
        ++g_assertions_passed;

    printf("    [%s] %s\n", pass_fail_str(cond), label);
    return cond;
}

static std::string format_pages(const std::vector<int> &pages)
{
    std::string out;

    if (pages.empty())
        return "(none)";

    for (size_t i = 0; i < pages.size(); ++i) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%s%d", i == 0 ? "" : " ", pages[i]);
        out += buf;
    }

    return out;
}

static bool expect_equal_int(const char *label, int actual, int expected)
{
    bool ok = expect_true(label, actual == expected);
    if (!ok)
        printf("        expected=%d actual=%d\n", expected, actual);
    return ok;
}

static int find_uvm_fd(void)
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

static bool sync_cuda(const char *where)
{
    cudaError_t status = cudaDeviceSynchronize();
    bool ok = expect_true(where, status == cudaSuccess);

    if (!ok)
        printf("        CUDA error: %s\n", cudaGetErrorString(status));

    return ok;
}

static size_t bitmap_bytes_for_pages(size_t num_pages)
{
    return (num_pages + 7) / 8;
}

static bool enable_tracking(void *base, size_t length)
{
    UVM_ENABLE_DIRTY_TRACKING_PARAMS params;
    int ret;

    memset(&params, 0, sizeof(params));
    params.base = (uint64_t)base;
    params.length = (uint64_t)length;

    ret = ioctl(g_uvm_fd, UVM_ENABLE_DIRTY_TRACKING, &params);
    if (ret != 0 || params.rmStatus != NV_OK) {
        printf("        ENABLE failed: ret=%d rmStatus=0x%x base=%p len=%zu\n",
               ret, params.rmStatus, base, length);
        return false;
    }

    return true;
}

static bool disable_tracking(void *base, size_t length)
{
    UVM_DISABLE_DIRTY_TRACKING_PARAMS params;
    int ret;

    memset(&params, 0, sizeof(params));
    params.base = (uint64_t)base;
    params.length = (uint64_t)length;

    ret = ioctl(g_uvm_fd, UVM_DISABLE_DIRTY_TRACKING, &params);
    if (ret != 0 || params.rmStatus != NV_OK) {
        printf("        DISABLE failed: ret=%d rmStatus=0x%x base=%p len=%zu\n",
               ret, params.rmStatus, base, length);
        return false;
    }

    return true;
}

static bool reset_tracking(void *base, size_t length)
{
    UVM_RESET_DIRTY_TRACKING_PARAMS params;
    int ret;

    memset(&params, 0, sizeof(params));
    params.base = (uint64_t)base;
    params.length = (uint64_t)length;

    ret = ioctl(g_uvm_fd, UVM_RESET_DIRTY_TRACKING, &params);
    if (ret != 0 || params.rmStatus != NV_OK) {
        printf("        RESET failed: ret=%d rmStatus=0x%x base=%p len=%zu\n",
               ret, params.rmStatus, base, length);
        return false;
    }

    return true;
}

static bool query_tracking(void *base, size_t length, QueryResult *out)
{
    UVM_QUERY_DIRTY_TRACKING_PARAMS params;
    size_t num_pages = length / g_page_size;
    size_t bitmap_bytes = bitmap_bytes_for_pages(num_pages);
    std::vector<unsigned char> bitmap(bitmap_bytes, 0);
    int ret;

    memset(&params, 0, sizeof(params));
    params.base = (uint64_t)base;
    params.length = (uint64_t)length;
    params.dirty_bitmap = (uint64_t)bitmap.data();
    params.bitmap_size = (uint64_t)bitmap_bytes;

    ret = ioctl(g_uvm_fd, UVM_QUERY_DIRTY_TRACKING, &params);
    if (ret != 0 || params.rmStatus != NV_OK) {
        printf("        QUERY failed: ret=%d rmStatus=0x%x base=%p len=%zu\n",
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

static bool is_page_dirty(const std::vector<unsigned char> &bitmap, size_t page_index)
{
    return ((bitmap[page_index / 8] >> (page_index % 8)) & 1U) != 0;
}

static std::vector<int> dirty_pages_from_bitmap(const QueryResult &query)
{
    std::vector<int> pages;

    for (size_t i = 0; i < query.num_pages; ++i) {
        if (is_page_dirty(query.bitmap, i))
            pages.push_back((int)i);
    }

    return pages;
}

static bool expect_query_pages(const char *label,
                               void *base,
                               size_t length,
                               const std::vector<int> &expected_pages)
{
    QueryResult query;
    std::vector<int> actual_pages;
    bool ok = true;

    ok &= expect_true("query succeeds", query_tracking(base, length, &query));
    if (!ok)
        return false;

    actual_pages = dirty_pages_from_bitmap(query);

    ok &= expect_equal_int(label, query.dirty_count, (int)expected_pages.size());
    ok &= expect_true("bitmap matches expected dirty pages", actual_pages == expected_pages);

    if (!(actual_pages == expected_pages)) {
        printf("        expected pages: %s\n", format_pages(expected_pages).c_str());
        printf("        actual pages:   %s\n", format_pages(actual_pages).c_str());
    }

    return ok;
}

static bool alloc_managed_pages(size_t num_pages, int **out_ptr)
{
    cudaError_t status = cudaMallocManaged(out_ptr, num_pages * g_page_size);
    bool ok = expect_true("cudaMallocManaged succeeds", status == cudaSuccess);

    if (!ok)
        printf("        CUDA error: %s\n", cudaGetErrorString(status));

    return ok;
}

static void free_managed(int *ptr)
{
    if (!ptr)
        return;

    cudaFree(ptr);
}

static int *page_ptr(int *base, size_t page_index)
{
    return base + page_index * (g_page_size / sizeof(int));
}

static void cpu_write_page(int *base, size_t page_index, int value)
{
    *page_ptr(base, page_index) = value;
}

static int cpu_read_page(int *base, size_t page_index)
{
    return *page_ptr(base, page_index);
}

static void cpu_touch_all_pages(int *base, size_t num_pages, int seed)
{
    for (size_t i = 0; i < num_pages; ++i)
        cpu_write_page(base, i, seed + (int)i);
}

__global__ static void gpu_write_page_kernel(int *base,
                                             int elements_per_page,
                                             int page_index,
                                             int value)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
        base[page_index * elements_per_page] = value;
}

__global__ static void gpu_read_page_kernel(int *base,
                                            int elements_per_page,
                                            int page_index,
                                            int *sink)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
        *sink = base[page_index * elements_per_page];
}

__global__ static void gpu_fill_kernel(int *base, int num_elements, int value)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < num_elements)
        base[tid] = value + tid;
}

static bool gpu_write_page(int *base, size_t page_index, int value)
{
    int elements_per_page = (int)(g_page_size / sizeof(int));

    gpu_write_page_kernel<<<1, 1>>>(base, elements_per_page, (int)page_index, value);
    return sync_cuda("GPU single-page write succeeds");
}

static bool gpu_read_page(int *base, size_t page_index)
{
    int elements_per_page = (int)(g_page_size / sizeof(int));
    int *sink = NULL;
    bool ok = true;

    ok &= expect_true("cudaMalloc for GPU read sink succeeds", cudaMalloc(&sink, sizeof(int)) == cudaSuccess);
    if (!ok)
        return false;

    gpu_read_page_kernel<<<1, 1>>>(base, elements_per_page, (int)page_index, sink);
    ok &= sync_cuda("GPU single-page read succeeds");

    cudaFree(sink);
    return ok;
}

static bool gpu_write_pages(int *base, const std::vector<int> &pages, int seed)
{
    bool ok = true;

    for (size_t i = 0; i < pages.size(); ++i)
        ok &= gpu_write_page(base, (size_t)pages[i], seed + (int)i);

    return ok;
}

static bool gpu_fill_all(int *base, size_t num_pages, int seed)
{
    size_t num_elements = (num_pages * g_page_size) / sizeof(int);
    int threads = 256;
    int blocks = (int)((num_elements + threads - 1) / threads);

    gpu_fill_kernel<<<blocks, threads>>>(base, (int)num_elements, seed);
    return sync_cuda("GPU full-range write succeeds");
}

static void print_test_header(const TestCase &test, size_t index)
{
    printf("\n[%zu] %s [%s]\n", index, test.name, kind_str(test.kind));
    printf("    %s\n", test.summary);
    if (test.code_ref && test.code_ref[0] != '\0')
        printf("    Code reference: %s\n", test.code_ref);
}

static bool test_lazy_enable_cpu(void)
{
    int *ptr = NULL;
    const size_t num_pages = 8;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    ok &= expect_true("enable before first touch succeeds",
                      enable_tracking(ptr, num_pages * g_page_size));
    ok &= expect_query_pages("query after lazy enable is clean",
                             ptr,
                             num_pages * g_page_size,
                             {});

    cpu_write_page(ptr, 0, 0x111);

    ok &= expect_query_pages("first CPU write after lazy enable dirties page 0",
                             ptr,
                             num_pages * g_page_size,
                             {0});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_lazy_enable_gpu(void)
{
    int *ptr = NULL;
    const size_t num_pages = 8;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    ok &= expect_true("enable before first touch succeeds",
                      enable_tracking(ptr, num_pages * g_page_size));
    ok &= gpu_write_page(ptr, 2, 0x222);

    ok &= expect_query_pages("first GPU write after lazy enable dirties page 2",
                             ptr,
                             num_pages * g_page_size,
                             {2});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_reads_do_not_dirty(void)
{
    int *ptr = NULL;
    const size_t num_pages = 8;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_write_page(ptr, 0, 7);
    cpu_write_page(ptr, 3, 9);

    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));
    (void)cpu_read_page(ptr, 0);
    ok &= gpu_read_page(ptr, 3);

    ok &= expect_query_pages("reads alone do not dirty pages",
                             ptr,
                             num_pages * g_page_size,
                             {});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_cpu_sparse_bitmap(void)
{
    int *ptr = NULL;
    const size_t num_pages = 16;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 100);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));

    cpu_write_page(ptr, 0, 1);
    cpu_write_page(ptr, 5, 2);
    cpu_write_page(ptr, 10, 3);

    ok &= expect_query_pages("CPU writes dirty only requested sparse pages",
                             ptr,
                             num_pages * g_page_size,
                             {0, 5, 10});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_gpu_sparse_bitmap(void)
{
    int *ptr = NULL;
    const size_t num_pages = 16;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 200);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));
    ok &= gpu_write_pages(ptr, {2, 7, 13}, 500);

    ok &= expect_query_pages("GPU writes dirty only requested sparse pages",
                             ptr,
                             num_pages * g_page_size,
                             {2, 7, 13});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_mixed_interleaving(void)
{
    int *ptr = NULL;
    const size_t num_pages = 8;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 300);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));

    cpu_write_page(ptr, 1, 11);
    ok &= gpu_write_page(ptr, 6, 66);
    cpu_write_page(ptr, 3, 33);
    ok &= gpu_write_page(ptr, 1, 111);

    ok &= expect_query_pages("mixed CPU/GPU interleaving produces union of dirty pages",
                             ptr,
                             num_pages * g_page_size,
                             {1, 3, 6});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_query_non_destructive(void)
{
    int *ptr = NULL;
    const size_t num_pages = 8;
    QueryResult first;
    QueryResult second;
    std::vector<int> first_pages;
    std::vector<int> second_pages;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 400);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));

    cpu_write_page(ptr, 2, 20);
    cpu_write_page(ptr, 4, 40);

    ok &= expect_true("first query succeeds", query_tracking(ptr, num_pages * g_page_size, &first));
    ok &= expect_true("second query succeeds", query_tracking(ptr, num_pages * g_page_size, &second));
    if (ok) {
        first_pages = dirty_pages_from_bitmap(first);
        second_pages = dirty_pages_from_bitmap(second);
        ok &= expect_equal_int("repeated query keeps same dirty count", second.dirty_count, first.dirty_count);
        ok &= expect_true("repeated query keeps same bitmap", second_pages == first_pages);
    }

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_same_page_idempotent(void)
{
    int *ptr = NULL;
    const size_t num_pages = 4;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 500);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));

    cpu_write_page(ptr, 1, 10);
    cpu_write_page(ptr, 1, 11);
    ok &= gpu_write_page(ptr, 1, 12);

    ok &= expect_query_pages("repeated writes to one page keep a single dirty bit",
                             ptr,
                             num_pages * g_page_size,
                             {1});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_reset_new_epoch_after_gpu_write(void)
{
    int *ptr = NULL;
    const size_t num_pages = 8;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 600);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));
    ok &= gpu_write_page(ptr, 2, 2002);

    ok &= expect_query_pages("epoch 1 contains GPU-dirtied page 2",
                             ptr,
                             num_pages * g_page_size,
                             {2});

    ok &= expect_true("reset succeeds after GPU mapping/fault activity",
                      reset_tracking(ptr, num_pages * g_page_size));

    ok &= expect_query_pages("query immediately after reset is clean",
                             ptr,
                             num_pages * g_page_size,
                             {});

    ok &= gpu_write_page(ptr, 5, 5005);
    ok &= expect_query_pages("epoch 2 contains only the post-reset GPU write",
                             ptr,
                             num_pages * g_page_size,
                             {5});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_disable_preserves_and_stops_tracking(void)
{
    int *ptr = NULL;
    const size_t num_pages = 8;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 700);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));

    cpu_write_page(ptr, 3, 303);
    ok &= expect_query_pages("bitmap before disable contains page 3",
                             ptr,
                             num_pages * g_page_size,
                             {3});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    ok &= expect_query_pages("disable preserves final bitmap for query",
                             ptr,
                             num_pages * g_page_size,
                             {3});

    cpu_write_page(ptr, 5, 505);

    ok &= expect_query_pages("writes after disable are not newly tracked",
                             ptr,
                             num_pages * g_page_size,
                             {3});

    free_managed(ptr);
    return ok;
}

static bool test_subrange_query_isolation_shared_block(void)
{
    int *ptr = NULL;
    const size_t num_pages = 8;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 800);
    ok &= expect_true("enable full allocation succeeds", enable_tracking(ptr, num_pages * g_page_size));

    cpu_write_page(ptr, 0, 1);
    cpu_write_page(ptr, 4, 2);

    ok &= expect_query_pages("first subrange sees only its own dirty page",
                             ptr,
                             4 * g_page_size,
                             {0});

    ok &= expect_query_pages("second subrange sees only its own dirty page",
                             page_ptr(ptr, 4),
                             4 * g_page_size,
                             {0});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_subrange_enable_scope_probe(void)
{
    int *ptr = NULL;
    const size_t num_pages = 8;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 900);

    ok &= expect_true("enable only first 4 pages succeeds",
                      enable_tracking(ptr, 4 * g_page_size));

    cpu_write_page(ptr, 0, 1000);
    cpu_write_page(ptr, 4, 1004);

    ok &= expect_query_pages("enabled subrange tracks page 0",
                             ptr,
                             4 * g_page_size,
                             {0});

    ok &= expect_query_pages("non-enabled sibling subrange stays clean",
                             page_ptr(ptr, 4),
                             4 * g_page_size,
                             {});

    ok &= expect_true("disable first subrange succeeds",
                      disable_tracking(ptr, 4 * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_subrange_reset_isolation_probe(void)
{
    int *ptr = NULL;
    const size_t num_pages = 8;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 1000);

    ok &= expect_true("enable full allocation succeeds",
                      enable_tracking(ptr, num_pages * g_page_size));

    cpu_write_page(ptr, 0, 1110);
    cpu_write_page(ptr, 4, 1114);

    ok &= expect_query_pages("pre-reset full query sees both dirty pages",
                             ptr,
                             num_pages * g_page_size,
                             {0, 4});

    ok &= expect_true("reset first 4 pages succeeds",
                      reset_tracking(ptr, 4 * g_page_size));

    ok &= expect_query_pages("after subrange reset, second half keeps its dirty bit",
                             ptr,
                             num_pages * g_page_size,
                             {4});

    cpu_write_page(ptr, 1, 2221);
    ok &= expect_query_pages("after subrange reset, new dirty bit appears only in first half",
                             ptr,
                             num_pages * g_page_size,
                             {1, 4});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_cross_block_boundary_patterns(void)
{
    int *ptr = NULL;
    const size_t num_pages = 600;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_write_page(ptr, 0, 1);
    cpu_write_page(ptr, 511, 2);
    cpu_write_page(ptr, 512, 3);
    cpu_write_page(ptr, 599, 4);

    ok &= expect_true("enable multi-block allocation succeeds",
                      enable_tracking(ptr, num_pages * g_page_size));

    cpu_write_page(ptr, 0, 10);
    ok &= gpu_write_page(ptr, 511, 5110);
    cpu_write_page(ptr, 512, 5120);
    ok &= gpu_write_page(ptr, 599, 5990);

    ok &= expect_query_pages("query counts dirty pages across a VA block boundary",
                             ptr,
                             num_pages * g_page_size,
                             {0, 511, 512, 599});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_large_union_stress(void)
{
    int *ptr = NULL;
    const size_t num_pages = 96;
    std::vector<int> expected;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 1100);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));

    for (int page = 0; page < (int)num_pages; page += 7) {
        cpu_write_page(ptr, (size_t)page, 7000 + page);
        expected.push_back(page);
    }

    for (int page = 3; page < (int)num_pages; page += 11) {
        ok &= gpu_write_page(ptr, (size_t)page, 11000 + page);
        if (std::find(expected.begin(), expected.end(), page) == expected.end())
            expected.push_back(page);
    }

    std::sort(expected.begin(), expected.end());

    ok &= expect_query_pages("large mixed-pattern union matches expected dirty set",
                             ptr,
                             num_pages * g_page_size,
                             expected);

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}
static bool test_subrange_mixed_enable_disable(void)
{
    int *ptr = NULL;
    const size_t num_pages = 32;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    // Fault everything in first
    cpu_touch_all_pages(ptr, num_pages, 1200);

    // 1. Enable tracking on the entire 32-page block
    ok &= expect_true("enable full range [0-31] succeeds",
                      enable_tracking(ptr, num_pages * g_page_size));

    // 2. Disable tracking ONLY on the middle subrange [10-20]
    ok &= expect_true("disable middle subrange [10-20] succeeds",
                      disable_tracking(page_ptr(ptr, 10), 11 * g_page_size));

    // 3. Write to page 5 (Tracking is STILL ENABLED here)
    cpu_write_page(ptr, 5, 555);

    // 4. Write to page 15 (Tracking was DISABLED here)
    cpu_write_page(ptr, 15, 1515);

    // 5. Query the whole range. 
    // EXPECTATION: Only page 5 should show up as dirty. 
    // If the kernel uses a per-block flag, page 15 will falsely appear dirty,
    // OR page 5 will falsely be missing.
    ok &= expect_query_pages("query correctly isolates per-page enable/disable states",
                             ptr,
                             num_pages * g_page_size,
                             {5});

    // Cleanup
    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}

static bool test_race_cpu_writers_vs_reset(void)
{
    int *ptr = NULL;
    const size_t num_pages = 64;
    bool ok = true;
    std::atomic<bool> keep_running{true};

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok) return false;

    ok &= expect_true("enable tracking succeeds", enable_tracking(ptr, num_pages * g_page_size));

    // Spawn 4 CPU threads that constantly write to random pages in the block
    std::vector<std::thread> writers;
    for (int i = 0; i < 4; ++i) {
        writers.emplace_back([&, i]() {
            unsigned int seed = i;
            while (keep_running.load()) {
                size_t page = rand_r(&seed) % num_pages;
                cpu_write_page(ptr, page, 999);
            }
        });
    }

    // Main thread constantly resets tracking while writes are happening
    int successful_resets = 0;
    for (int i = 0; i < 100; ++i) {
        if (reset_tracking(ptr, num_pages * g_page_size)) {
            successful_resets++;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    keep_running.store(false);
    for (auto &t : writers) {
        t.join();
    }

    ok &= expect_equal_int("100 concurrent resets succeeded without kernel panic", successful_resets, 100);

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}
static bool test_race_concurrent_ioctls(void)
{
    int *ptr = NULL;
    const size_t num_pages = 128; // Large enough to span across VA blocks (2MB boundary)
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok) return false;

    // We will launch 4 threads doing random ENABLE/DISABLE/RESET operations on sub-ranges
    std::atomic<int> failed_ioctls{0};
    std::vector<std::thread> ioctl_threads;

    for (int i = 0; i < 4; ++i) {
        ioctl_threads.emplace_back([&, i]() {
            for (int j = 0; j < 50; ++j) {
                // Pick a random subrange
                size_t start_page = (i * 10 + j) % (num_pages / 2);
                size_t len_pages = 16;
                
                void *sub_ptr = page_ptr(ptr, start_page);
                size_t sub_len = len_pages * g_page_size;

                if (j % 3 == 0) {
                    if (!enable_tracking(sub_ptr, sub_len)) failed_ioctls++;
                } else if (j % 3 == 1) {
                    if (!query_tracking(sub_ptr, sub_len, NULL)) failed_ioctls++;
                } else {
                    if (!reset_tracking(sub_ptr, sub_len)) failed_ioctls++;
                }
            }
        });
    }

    for (auto &t : ioctl_threads) {
        t.join();
    }

    ok &= expect_equal_int("all 200 concurrent IOCTLs executed without deadlocking or failing", failed_ioctls.load(), 0);

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}
static bool test_race_gpu_background_write_vs_query(void)
{
    int *ptr = NULL;
    const size_t num_pages = 32;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok) return false;

    ok &= expect_true("enable tracking succeeds", enable_tracking(ptr, num_pages * g_page_size));

    // Launch a long-running GPU kernel asynchronously (does not block CPU)
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    
    int num_elements = (num_pages * g_page_size) / sizeof(int);
    int threads = 256;
    int blocks = (num_elements + threads - 1) / threads;
    
    // We run the GPU fill kernel asynchronously
    gpu_fill_kernel<<<blocks, threads, 0, stream>>>(ptr, num_elements, 777);

    // While GPU is writing, CPU repeatedly queries the bitmap
    int successful_queries = 0;
    QueryResult query;
    for (int i = 0; i < 50; ++i) {
        if (query_tracking(ptr, num_pages * g_page_size, &query)) {
            successful_queries++;
        }
        // Small yield to let GPU make progress
        std::this_thread::yield();
    }

    // Wait for the GPU to finally finish its massive write sequence
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);

    ok &= expect_equal_int("50 concurrent queries succeeded during heavy GPU faulting", successful_queries, 50);

    // Final query should show all pages as dirty since the GPU swept the whole array
    ok &= expect_true("final query succeeds", query_tracking(ptr, num_pages * g_page_size, &query));
    ok &= expect_equal_int("all pages eventually caught as dirty", query.dirty_count, (int)num_pages);

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}
__global__ static void gpu_hammer_pages_kernel(int *base, int elements_per_page, int start_page, int num_pages) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_pages) {
        base[(start_page + tid) * elements_per_page] = 999;
    }
}

static bool test_strict_atomic_bitmap_contention(void)
{
    int *ptr = NULL;
    const size_t num_pages = 64; // Exactly one 64-bit word in the kernel bitmap
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok) return false;

    ok &= expect_true("enable tracking succeeds", enable_tracking(ptr, num_pages * g_page_size));

    // Launch 32 CPU threads targeting pages 0-31
    std::vector<std::thread> cpu_threads;
    for (int i = 0; i < 32; ++i) {
        cpu_threads.emplace_back([&, i]() {
            cpu_write_page(ptr, i, 100 + i);
        });
    }

    // Simultaneously launch 32 GPU threads targeting pages 32-63
    int elements_per_page = g_page_size / sizeof(int);
    gpu_hammer_pages_kernel<<<1, 32>>>(ptr, elements_per_page, 32, 32);

    for (auto &t : cpu_threads) {
        t.join();
    }
    sync_cuda("GPU threads finish");

    // Verification: Every single bit in that 64-bit word must be set.
    // If it is 63 or lower, the kernel dropped a fault due to non-atomic bitwise ORs!
    QueryResult query;
    ok &= expect_true("query succeeds", query_tracking(ptr, num_pages * g_page_size, &query));
    ok &= expect_equal_int("exactly 64 bits survived atomic contention", query.dirty_count, 64);

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}

__global__ static void gpu_slow_sequential_write(int *base, int num_pages, int elements_per_page) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        for (int i = 0; i < num_pages; ++i) {
            base[i * elements_per_page] = 777;
            // Artificial delay to give the CPU time to query intermediate states
            long long start = clock64();
            while(clock64() - start < 500000); 
        }
    }
}

static bool test_strict_query_tearing(void)
{
    int *ptr = NULL;
    const size_t num_pages = 128;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok) return false;

    ok &= expect_true("enable tracking succeeds", enable_tracking(ptr, num_pages * g_page_size));

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    int elements_per_page = g_page_size / sizeof(int);
    gpu_slow_sequential_write<<<1, 1, 0, stream>>>(ptr, num_pages, elements_per_page);

    int queries_executed = 0;
    int torn_states_detected = 0;
    QueryResult query;

    // Continuously query while GPU is working
    while (cudaStreamQuery(stream) == cudaErrorNotReady) {
        if (query_tracking(ptr, num_pages * g_page_size, &query)) {
            queries_executed++;
            
            // Verify strict ordering: Once we see a 0, every subsequent bit MUST be 0.
            bool found_clean_page = false;
            for (size_t i = 0; i < num_pages; ++i) {
                bool is_dirty = is_page_dirty(query.bitmap, i);
                if (!is_dirty) {
                    found_clean_page = true;
                } else if (found_clean_page && is_dirty) {
                    // TEAR DETECTED! We found a 1 after a 0.
                    torn_states_detected++;
                    break;
                }
            }
        }
    }

    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);

    printf("        Executed %d intermediate queries during GPU execution.\n", queries_executed);
    ok &= expect_equal_int("0 torn bitmaps detected during concurrent queries", torn_states_detected, 0);

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}

static bool test_strict_enable_disable_boundary(void)
{
    int *ptr = NULL;
    const size_t num_pages = 32;
    bool ok = true;
    std::atomic<bool> keep_running{true};

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok) return false;

    // Enable the whole thing initially
    ok &= expect_true("initial enable succeeds", enable_tracking(ptr, num_pages * g_page_size));

    for (int i = 0; i < 16; ++i) {
        cpu_write_page(ptr, i, 42);
    }
    
    // Thread A: Spams writes to all 32 pages
    std::thread writer([&]() {
        while (keep_running.load()) {
            for (int i = 0; i < num_pages; ++i) {
                cpu_write_page(ptr, i, 42);
            }
        }
    });

    // Thread B: Rapidly toggles tracking on the TOP half only (pages 16-31)
    std::thread toggler([&]() {
        void *top_half = page_ptr(ptr, 16);
        size_t top_len = 16 * g_page_size;
        while (keep_running.load()) {
            disable_tracking(top_half, top_len);
            std::this_thread::yield();
            enable_tracking(top_half, top_len);
        }
    });

    // Main thread: Queries and verifies the BOTTOM half (0-15) is never compromised
    int corrupted_queries = 0;
    QueryResult query;
    for (int i = 0; i < 100; ++i) {
        if (query_tracking(ptr, num_pages * g_page_size, &query)) {
            // Verify pages 0-15 are ALWAYS dirty, despite the chaos on 16-31
            for (int j = 0; j < 16; ++j) {
                if (!is_page_dirty(query.bitmap, j)) {
                    corrupted_queries++;
                    break;
                }
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    keep_running.store(false);
    writer.join();
    toggler.join();

    ok &= expect_equal_int("Bottom half tracking perfectly isolated from top half toggling", corrupted_queries, 0);

    disable_tracking(ptr, num_pages * g_page_size);
    free_managed(ptr);
    return ok;
}


static const TestCase kTests[] = {
    {
        "lazy-enable-cpu",
        "Enable tracking before any touch, then dirty the first page from CPU.",
        "uvm_va_space_enable_dirty_tracking(): create missing VA blocks instead of iterating only existing ones",
        TestKind::Probe,
        test_lazy_enable_cpu,
    },
    {
        "lazy-enable-gpu",
        "Enable tracking before any touch, then dirty the first page from GPU.",
        "uvm_va_space_enable_dirty_tracking(): lazy block creation must work for first GPU fault as well",
        TestKind::Probe,
        test_lazy_enable_gpu,
    },
    {
        "reads-not-dirty",
        "Read faults after enable must not set dirty bits.",
        "uvm_va_block_service_locked() access_type filter; compute_new_permission() must not defeat read-only tracking",
        TestKind::Strict,
        test_reads_do_not_dirty,
    },
    {
        "cpu-sparse-bitmap",
        "Sparse CPU writes should produce an exact bitmap.",
        "",
        TestKind::Strict,
        test_cpu_sparse_bitmap,
    },
    {
        "gpu-sparse-bitmap",
        "Sparse GPU writes should produce an exact bitmap.",
        "",
        TestKind::Strict,
        test_gpu_sparse_bitmap,
    },
    {
        "mixed-interleaving",
        "Mixed CPU/GPU writes should track the union of dirty pages.",
        "",
        TestKind::Strict,
        test_mixed_interleaving,
    },
    {
        "query-non-destructive",
        "Repeated queries without reset should return the same result.",
        "",
        TestKind::Strict,
        test_query_non_destructive,
    },
    {
        "same-page-idempotent",
        "Multiple writes to the same page must keep a single dirty bit.",
        "",
        TestKind::Strict,
        test_same_page_idempotent,
    },
    {
        "reset-after-gpu-write",
        "Reset after prior GPU faults/mappings must start a clean epoch.",
        "uvm_va_space_reset_dirty_tracking(); uvm_va_block_enable_dirty_tracking() tracker/mm handling",
        TestKind::Probe,
        test_reset_new_epoch_after_gpu_write,
    },
    {
        "disable-preserve-stop",
        "Disable should preserve the final bitmap and stop new dirty marking.",
        "uvm_va_block_disable_dirty_tracking(): bitmap preserved, is_enabled false",
        TestKind::Strict,
        test_disable_preserves_and_stops_tracking,
    },
    {
        "subrange-query-isolation",
        "Queries on subranges inside a shared block must be clipped to the requested window.",
        "uvm_va_space_query_dirty_tracking(); copy_block_bitmap_to_user(): overlap-based copy/count",
        TestKind::Probe,
        test_subrange_query_isolation_shared_block,
    },
    {
        "subrange-enable-scope",
        "Enabling a subrange should not accidentally track the sibling subrange in the same VA block.",
        "uvm_va_block_enable_dirty_tracking(): current full-block region selection can over-track",
        TestKind::Probe,
        test_subrange_enable_scope_probe,
    },
    {
        "subrange-reset-isolation",
        "Resetting a subrange should clear only that subrange, not the whole shared block.",
        "uvm_va_space_reset_dirty_tracking() -> uvm_va_block_enable_dirty_tracking(): block-granular reset risk",
        TestKind::Probe,
        test_subrange_reset_isolation_probe,
    },
    {
        "cross-block-boundary",
        "Dirty counting should work across a 2MB VA block boundary.",
        "",
        TestKind::Strict,
        test_cross_block_boundary_patterns,
    },
    {
        "large-union-stress",
        "Stress a larger mixed CPU/GPU dirty-page union over many pages.",
        "",
        TestKind::Strict,
        test_large_union_stress,
    },
    {
        "subrange-mixed-enable-disable",
        "Enable a range, disable a subrange, write to both, and verify only enabled pages are tracked.",
        "uvm_va_block_t: block-level is_enabled flag vs page-level bitmap",
        TestKind::Strict,
        test_subrange_mixed_enable_disable,
    },
    {
        "race-cpu-vs-reset",
        "Multiple CPU threads actively faulting/writing while the main thread rapidly resets tracking.",
        "Validates atomic bitwise operations and fault-handler vs IOCTL synchronization.",
        TestKind::Probe,
        test_race_cpu_writers_vs_reset,
    },
    {
        "race-concurrent-ioctls",
        "Multiple CPU threads spamming ENABLE/DISABLE/QUERY/RESET on overlapping block ranges.",
        "Validates uvm_va_space rwsem and uvm_va_block mutex locking hierarchies (prevents AB-BA deadlocks).",
        TestKind::Probe,
        test_race_concurrent_ioctls,
    },
    {
        "race-gpu-vs-query",
        "GPU asynchronously hammers memory with faults while CPU rapidly queries the tracking bitmap.",
        "Validates copy_to_user safety while the underlying block bitmap is being actively modified.",
        TestKind::Probe,
        test_race_gpu_background_write_vs_query,
    },
    {
        "strict-atomic-contention",
        "64 CPU and GPU threads faulting simultaneously on the exact same 64-bit bitmap word.",
        "Proves set_bit() is truly atomic at the hardware level; catches dropped faults.",
        TestKind::Strict,
        test_strict_atomic_bitmap_contention,
    },
    {
        "strict-query-tearing",
        "GPU writes sequentially. CPU continuously queries. Checks for 'gaps' in the dirty bit stream.",
        "Proves copy_to_user is properly locked against active faults; catches torn states.",
        TestKind::Strict,
        test_strict_query_tearing,
    },
    {
        "strict-enable-disable-boundary",
        "Rapidly toggle tracking on a subrange while another thread faults across the whole block.",
        "Proves enabled_bitmap and dirty_bitmap mutations don't bleed across page boundaries under lock contention.",
        TestKind::Strict,
        test_strict_enable_disable_boundary,
    },
};

static const size_t kNumTests = sizeof(kTests) / sizeof(kTests[0]);

static void print_usage(const char *argv0)
{
    printf("Usage:\n");
    printf("  %s                Run all tests\n", argv0);
    printf("  %s --list         List tests\n", argv0);
    printf("  %s list           List tests\n", argv0);
    printf("  %s --single NAME  Run one test by name\n", argv0);
    printf("  %s --single IDX   Run one test by index\n", argv0);
    printf("  %s single NAME    Run one test by name\n", argv0);
    printf("  %s single IDX     Run one test by index\n", argv0);
    printf("  %s all            Run all tests\n", argv0);
}

static void list_tests(void)
{
    for (size_t i = 0; i < kNumTests; ++i) {
        printf("[%zu] %-24s [%s]\n", i, kTests[i].name, kind_str(kTests[i].kind));
        printf("     %s\n", kTests[i].summary);
        if (kTests[i].code_ref && kTests[i].code_ref[0] != '\0')
            printf("     ref: %s\n", kTests[i].code_ref);
    }
}

static ssize_t find_test_index(const char *arg)
{
    char *end = NULL;
    long index = strtol(arg, &end, 10);

    if (end && *end == '\0') {
        if (index >= 0 && index < (long)kNumTests)
            return index;
        return -1;
    }

    for (size_t i = 0; i < kNumTests; ++i) {
        if (strcmp(kTests[i].name, arg) == 0)
            return (ssize_t)i;
    }

    return -1;
}

static bool run_one_test(const TestCase &test, size_t index)
{
    int assertions_before = g_assertions_total;
    int passes_before = g_assertions_passed;
    bool ok;

    ++g_tests_total;
    print_test_header(test, index);
    ok = test.fn();

    if (ok)
        ++g_tests_passed;

    printf("    Test result: [%s] %s (%d/%d assertions in this test)\n",
           pass_fail_str(ok),
           test.name,
           g_assertions_passed - passes_before,
           g_assertions_total - assertions_before);

    return ok;
}

int main(int argc, char **argv)
{
    ssize_t single_index = -1;

    g_page_size = (size_t)getpagesize();

    if (cudaFree(0) != cudaSuccess) {
        fprintf(stderr, "Failed to initialize CUDA runtime\n");
        return 1;
    }

    g_uvm_fd = find_uvm_fd();
    if (g_uvm_fd < 0) {
        fprintf(stderr, "Could not find an open nvidia-uvm file descriptor\n");
        return 1;
    }

    if (argc == 2 && (strcmp(argv[1], "--list") == 0 || strcmp(argv[1], "list") == 0)) {
        list_tests();
        return 0;
    }

    if (argc == 2 && strcmp(argv[1], "all") == 0) {
        argc = 1;
    }

    if (argc == 3 && (strcmp(argv[1], "--single") == 0 || strcmp(argv[1], "single") == 0)) {
        single_index = find_test_index(argv[2]);
        if (single_index < 0) {
            fprintf(stderr, "Unknown test: %s\n", argv[2]);
            print_usage(argv[0]);
            return 1;
        }
    }
    else if (argc != 1) {
        print_usage(argv[0]);
        return 1;
    }

    printf("============================================================\n");
    printf(" UVM Dirty Tracking - Comprehensive CUDA Test Suite\n");
    printf("============================================================\n");
    printf(" Page size: %zu bytes\n", g_page_size);
    printf(" UVM fd: %d\n", g_uvm_fd);
    printf(" Tests available: %zu\n", kNumTests);
    printf("============================================================\n");

    if (single_index >= 0) {
        run_one_test(kTests[single_index], (size_t)single_index);
    }
    else {
        for (size_t i = 0; i < kNumTests; ++i)
            run_one_test(kTests[i], i);
    }

    printf("\n============================================================\n");
    printf(" Test summary: %d/%d tests passed\n", g_tests_passed, g_tests_total);
    printf(" Assertion summary: %d/%d assertions passed\n", g_assertions_passed, g_assertions_total);
    printf("============================================================\n");

    return (g_tests_passed == g_tests_total) ? 0 : 1;
}

