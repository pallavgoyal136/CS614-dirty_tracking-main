/*******************************************************************************
 * test_dirty_tracking_prefetch_advise.cu
 *
 * CUDA test suite focused on dirty-tracking interactions with:
 *   - cudaMemPrefetchAsync
 *   - cudaMemAdvise
 *
 * This suite intentionally avoids partial-subrange validation. That behavior is
 * covered elsewhere. Here the focus is on migration, preferred-location hints,
 * read-mostly hints, accessed-by hints, and interleavings involving prefetch
 * before/after enable/reset.
 *
 * Build example:
 *   nvcc -I. -Itesting -o test_dirty_tracking_prefetch_advise \
 *       testing/test_dirty_tracking_prefetch_advise.cu
 *
 * Run:
 *   sudo ./test_dirty_tracking_prefetch_advise
 *   sudo ./test_dirty_tracking_prefetch_advise --list
 *   sudo ./test_dirty_tracking_prefetch_advise --single prefetch-gpu-clean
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
static int g_device = 0;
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

static bool expect_equal_int(const char *label, int actual, int expected)
{
    bool ok = expect_true(label, actual == expected);

    if (!ok)
        printf("        expected=%d actual=%d\n", expected, actual);

    return ok;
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

static bool prefetch_to_device(void *ptr, size_t size, int device, const char *label)
{
    cudaError_t status = cudaMemPrefetchAsync(ptr, size, device, 0);
    bool ok = expect_true(label, status == cudaSuccess);

    if (!ok)
        printf("        CUDA error: %s\n", cudaGetErrorString(status));

    if (!ok)
        return false;

    return sync_cuda("prefetch synchronize succeeds");
}

static bool advise_memory(const char *label, void *ptr, size_t size, cudaMemoryAdvise advice, int device)
{
    cudaError_t status = cudaMemAdvise(ptr, size, advice, device);
    bool ok = expect_true(label, status == cudaSuccess);

    if (!ok)
        printf("        CUDA error: %s\n", cudaGetErrorString(status));

    return ok;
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
    if (ptr)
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

static void print_test_header(const TestCase &test, size_t index)
{
    printf("\n[%zu] %s [%s]\n", index, test.name, kind_str(test.kind));
    printf("    %s\n", test.summary);
    if (test.code_ref && test.code_ref[0] != '\0')
        printf("    Code reference: %s\n", test.code_ref);
}

static bool test_prefetch_cpu_clean(void)
{
    int *ptr = NULL;
    const size_t num_pages = 16;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 10);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));
    ok &= prefetch_to_device(ptr, num_pages * g_page_size, cudaCpuDeviceId, "prefetch to CPU succeeds");

    ok &= expect_query_pages("CPU prefetch after enable remains clean",
                             ptr,
                             num_pages * g_page_size,
                             {});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_prefetch_gpu_clean(void)
{
    int *ptr = NULL;
    const size_t num_pages = 16;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 20);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));
    ok &= prefetch_to_device(ptr, num_pages * g_page_size, g_device, "prefetch to GPU succeeds");

    ok &= expect_query_pages("GPU prefetch after enable remains clean",
                             ptr,
                             num_pages * g_page_size,
                             {});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_prefetch_ping_pong_then_cpu_write(void)
{
    int *ptr = NULL;
    const size_t num_pages = 16;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 30);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));
    ok &= prefetch_to_device(ptr, num_pages * g_page_size, g_device, "prefetch to GPU succeeds");
    ok &= prefetch_to_device(ptr, num_pages * g_page_size, cudaCpuDeviceId, "prefetch back to CPU succeeds");
    cpu_write_page(ptr, 3, 303);

    ok &= expect_query_pages("prefetch ping-pong does not dirty, CPU write does",
                             ptr,
                             num_pages * g_page_size,
                             {3});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_prefetch_ping_pong_then_gpu_write(void)
{
    int *ptr = NULL;
    const size_t num_pages = 16;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 40);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));
    ok &= prefetch_to_device(ptr, num_pages * g_page_size, cudaCpuDeviceId, "prefetch to CPU succeeds");
    ok &= prefetch_to_device(ptr, num_pages * g_page_size, g_device, "prefetch to GPU succeeds");
    ok &= gpu_write_page(ptr, 5, 505);

    ok &= expect_query_pages("prefetch ping-pong does not dirty, GPU write does",
                             ptr,
                             num_pages * g_page_size,
                             {5});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_prefetch_after_reset_clean(void)
{
    int *ptr = NULL;
    const size_t num_pages = 16;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 50);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));
    ok &= gpu_write_page(ptr, 2, 202);

    ok &= expect_query_pages("epoch 1 has page 2 dirty",
                             ptr,
                             num_pages * g_page_size,
                             {2});

    ok &= expect_true("reset succeeds", reset_tracking(ptr, num_pages * g_page_size));
    ok &= prefetch_to_device(ptr, num_pages * g_page_size, g_device, "prefetch to GPU after reset succeeds");
    ok &= prefetch_to_device(ptr, num_pages * g_page_size, cudaCpuDeviceId, "prefetch to CPU after reset succeeds");

    ok &= expect_query_pages("prefetch after reset keeps the new epoch clean",
                             ptr,
                             num_pages * g_page_size,
                             {});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_mem_advise_preferred_location_gpu(void)
{
    int *ptr = NULL;
    const size_t num_pages = 16;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 60);
    ok &= advise_memory("SetPreferredLocation(GPU) succeeds",
                        ptr,
                        num_pages * g_page_size,
                        cudaMemAdviseSetPreferredLocation,
                        g_device);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));
    ok &= gpu_read_page(ptr, 1);

    ok &= expect_query_pages("preferred-location hint plus GPU read stays clean",
                             ptr,
                             num_pages * g_page_size,
                             {});

    ok &= gpu_write_page(ptr, 1, 101);
    ok &= expect_query_pages("GPU write after preferred-location hint dirties one page",
                             ptr,
                             num_pages * g_page_size,
                             {1});

    ok &= advise_memory("UnsetPreferredLocation(GPU) succeeds",
                        ptr,
                        num_pages * g_page_size,
                        cudaMemAdviseUnsetPreferredLocation,
                        g_device);
    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_mem_advise_accessed_by_gpu(void)
{
    int *ptr = NULL;
    const size_t num_pages = 16;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 70);
    ok &= advise_memory("SetAccessedBy(GPU) succeeds",
                        ptr,
                        num_pages * g_page_size,
                        cudaMemAdviseSetAccessedBy,
                        g_device);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));
    ok &= gpu_read_page(ptr, 4);

    ok &= expect_query_pages("accessed-by hint plus GPU read stays clean",
                             ptr,
                             num_pages * g_page_size,
                             {});

    ok &= gpu_write_page(ptr, 4, 404);
    ok &= expect_query_pages("GPU write after accessed-by hint dirties one page",
                             ptr,
                             num_pages * g_page_size,
                             {4});

    ok &= advise_memory("UnsetAccessedBy(GPU) succeeds",
                        ptr,
                        num_pages * g_page_size,
                        cudaMemAdviseUnsetAccessedBy,
                        g_device);
    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_mem_advise_read_mostly_reads_clean(void)
{
    int *ptr = NULL;
    const size_t num_pages = 16;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 80);
    ok &= advise_memory("SetReadMostly succeeds",
                        ptr,
                        num_pages * g_page_size,
                        cudaMemAdviseSetReadMostly,
                        0);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));

    (void)cpu_read_page(ptr, 0);
    ok &= gpu_read_page(ptr, 7);

    ok &= expect_query_pages("read-mostly plus reads stays clean",
                             ptr,
                             num_pages * g_page_size,
                             {});

    ok &= advise_memory("UnsetReadMostly succeeds",
                        ptr,
                        num_pages * g_page_size,
                        cudaMemAdviseUnsetReadMostly,
                        0);
    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_mem_advise_read_mostly_then_gpu_write(void)
{
    int *ptr = NULL;
    const size_t num_pages = 16;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 90);
    ok &= advise_memory("SetReadMostly succeeds",
                        ptr,
                        num_pages * g_page_size,
                        cudaMemAdviseSetReadMostly,
                        0);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));
    ok &= prefetch_to_device(ptr, num_pages * g_page_size, g_device, "prefetch to GPU succeeds");
    ok &= gpu_write_page(ptr, 6, 606);

    ok &= expect_query_pages("read-mostly does not mask a real GPU write",
                             ptr,
                             num_pages * g_page_size,
                             {6});

    ok &= advise_memory("UnsetReadMostly succeeds",
                        ptr,
                        num_pages * g_page_size,
                        cudaMemAdviseUnsetReadMostly,
                        0);
    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_lazy_prefetch_then_enable_probe(void)
{
    int *ptr = NULL;
    const size_t num_pages = 16;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    ok &= prefetch_to_device(ptr, num_pages * g_page_size, g_device, "prefetch untouched allocation to GPU succeeds");
    ok &= expect_true("enable succeeds after prefetch-only allocation",
                      enable_tracking(ptr, num_pages * g_page_size));

    ok &= expect_query_pages("prefetch before enable does not create immediate dirty state",
                             ptr,
                             num_pages * g_page_size,
                             {});

    ok &= gpu_write_page(ptr, 8, 808);
    ok &= expect_query_pages("first GPU write after prefetch-only setup is tracked",
                             ptr,
                             num_pages * g_page_size,
                             {8});

    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static bool test_advise_prefetch_mix_stress(void)
{
    int *ptr = NULL;
    const size_t num_pages = 32;
    bool ok = true;

    ok &= alloc_managed_pages(num_pages, &ptr);
    if (!ok)
        return false;

    cpu_touch_all_pages(ptr, num_pages, 100);
    ok &= advise_memory("SetPreferredLocation(GPU) succeeds",
                        ptr,
                        num_pages * g_page_size,
                        cudaMemAdviseSetPreferredLocation,
                        g_device);
    ok &= advise_memory("SetAccessedBy(GPU) succeeds",
                        ptr,
                        num_pages * g_page_size,
                        cudaMemAdviseSetAccessedBy,
                        g_device);
    ok &= advise_memory("SetReadMostly succeeds",
                        ptr,
                        num_pages * g_page_size,
                        cudaMemAdviseSetReadMostly,
                        0);
    ok &= expect_true("enable succeeds", enable_tracking(ptr, num_pages * g_page_size));
    ok &= prefetch_to_device(ptr, num_pages * g_page_size, g_device, "prefetch to GPU succeeds");
    ok &= prefetch_to_device(ptr, num_pages * g_page_size, cudaCpuDeviceId, "prefetch back to CPU succeeds");
    ok &= gpu_read_page(ptr, 3);
    (void)cpu_read_page(ptr, 9);

    ok &= expect_query_pages("advice + prefetch + reads remains clean",
                             ptr,
                             num_pages * g_page_size,
                             {});

    cpu_write_page(ptr, 9, 909);
    ok &= gpu_write_page(ptr, 3, 303);
    ok &= expect_query_pages("real writes still emerge from advice/prefetch stress",
                             ptr,
                             num_pages * g_page_size,
                             {3, 9});

    ok &= advise_memory("UnsetReadMostly succeeds",
                        ptr,
                        num_pages * g_page_size,
                        cudaMemAdviseUnsetReadMostly,
                        0);
    ok &= advise_memory("UnsetAccessedBy(GPU) succeeds",
                        ptr,
                        num_pages * g_page_size,
                        cudaMemAdviseUnsetAccessedBy,
                        g_device);
    ok &= advise_memory("UnsetPreferredLocation(GPU) succeeds",
                        ptr,
                        num_pages * g_page_size,
                        cudaMemAdviseUnsetPreferredLocation,
                        g_device);
    ok &= expect_true("disable succeeds", disable_tracking(ptr, num_pages * g_page_size));
    free_managed(ptr);
    return ok;
}

static const TestCase kTests[] = {
    {
        "prefetch-cpu-clean",
        "Prefetching to the CPU after enable should not mark any page dirty.",
        "Prefetch/migration paths should not leak into the dirty-mark hook in uvm_va_block_service_locked()",
        TestKind::Strict,
        test_prefetch_cpu_clean,
    },
    {
        "prefetch-gpu-clean",
        "Prefetching to the GPU after enable should not mark any page dirty.",
        "GPU migration/prefetch should remain non-dirty until a true write fault/access_type > READ",
        TestKind::Strict,
        test_prefetch_gpu_clean,
    },
    {
        "prefetch-pingpong-cpu-write",
        "GPU/CPU prefetch ping-pong should stay clean until a later CPU write.",
        "Targets migration churn around enable without involving partial-range logic",
        TestKind::Probe,
        test_prefetch_ping_pong_then_cpu_write,
    },
    {
        "prefetch-pingpong-gpu-write",
        "GPU/CPU prefetch ping-pong should stay clean until a later GPU write.",
        "Targets migration churn around enable without involving partial-range logic",
        TestKind::Probe,
        test_prefetch_ping_pong_then_gpu_write,
    },
    {
        "prefetch-after-reset-clean",
        "Prefetch after reset should not dirty the new epoch.",
        "uvm_va_space_reset_dirty_tracking(); migration after reset must not recreate stale dirty bits",
        TestKind::Probe,
        test_prefetch_after_reset_clean,
    },
    {
        "advise-preferred-location-gpu",
        "Preferred-location GPU advice plus GPU reads stays clean; GPU writes still dirty.",
        "compute_new_permission()/service path should not convert advice-driven mapping into dirty state",
        TestKind::Probe,
        test_mem_advise_preferred_location_gpu,
    },
    {
        "advise-accessed-by-gpu",
        "Accessed-by GPU advice plus GPU reads stays clean; GPU writes still dirty.",
        "Advice-driven remote mapping should not be mistaken for a dirtying fault",
        TestKind::Probe,
        test_mem_advise_accessed_by_gpu,
    },
    {
        "advise-readmostly-reads-clean",
        "ReadMostly advice with CPU/GPU reads should remain clean.",
        "Read duplication / read-mostly behavior should not set dirty bits on read traffic",
        TestKind::Probe,
        test_mem_advise_read_mostly_reads_clean,
    },
    {
        "advise-readmostly-gpu-write",
        "ReadMostly advice should not hide a real GPU write.",
        "Real write faults must still surface through read-mostly policy",
        TestKind::Probe,
        test_mem_advise_read_mostly_then_gpu_write,
    },
    {
        "lazy-prefetch-then-enable",
        "Prefetch an untouched allocation before enable, then verify the first write is tracked.",
        "Combines lazy allocation with prefetch-created residency/mappings",
        TestKind::Probe,
        test_lazy_prefetch_then_enable_probe,
    },
    {
        "advise-prefetch-mix-stress",
        "Mix preferred-location, accessed-by, read-mostly, and prefetch before real writes.",
        "Worst-case policy/migration stress without using partial subranges",
        TestKind::Probe,
        test_advise_prefetch_mix_stress,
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
        printf("[%zu] %-28s [%s]\n", i, kTests[i].name, kind_str(kTests[i].kind));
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

    if (cudaGetDevice(&g_device) != cudaSuccess) {
        fprintf(stderr, "Failed to query current CUDA device\n");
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

    if (argc == 2 && strcmp(argv[1], "all") == 0)
        argc = 1;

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
    printf(" UVM Dirty Tracking - Prefetch/Advise Test Suite\n");
    printf("============================================================\n");
    printf(" Page size: %zu bytes\n", g_page_size);
    printf(" CUDA device: %d\n", g_device);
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

