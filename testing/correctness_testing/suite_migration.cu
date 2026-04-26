#include "common/suites.h"

static bool test_prefetch_cpu_clean()
{
    const size_t num_pages = 8;
    const size_t bytes = bytes_for_pages(num_pages);
    int *ptr = NULL;
    cudaError_t status;
    bool ok;

    status = cudaMallocManaged(&ptr, bytes);
    ok = expect_cuda_success("cudaMallocManaged succeeds", status);
    if (!ok)
        return false;

    ok = pre_touch_managed_pages(ptr, num_pages) && ok;
    if (!ok) {
        cudaFree(ptr);
        return false;
    }

    ok = expect_true("enable succeeds", enable_tracking(ptr, bytes)) && ok;
    ok = prefetch_to_device(ptr, bytes, cudaCpuDeviceId, "prefetch to CPU succeeds") && ok;
    ok = expect_query_exact("CPU prefetch alone does not dirty pages", ptr, bytes, {}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_prefetch_gpu_clean()
{
    const size_t num_pages = 8;
    const size_t bytes = bytes_for_pages(num_pages);
    int *ptr = NULL;
    cudaError_t status;
    bool ok;

    status = cudaMallocManaged(&ptr, bytes);
    ok = expect_cuda_success("cudaMallocManaged succeeds", status);
    if (!ok)
        return false;

    ok = pre_touch_managed_pages(ptr, num_pages) && ok;
    if (!ok) {
        cudaFree(ptr);
        return false;
    }

    ok = expect_true("enable succeeds", enable_tracking(ptr, bytes)) && ok;
    ok = prefetch_to_device(ptr, bytes, g_device, "prefetch to GPU succeeds") && ok;
    ok = expect_query_exact("GPU prefetch alone does not dirty pages", ptr, bytes, {}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_prefetch_ping_pong_then_cpu_write()
{
    const size_t num_pages = 8;
    const size_t bytes = bytes_for_pages(num_pages);
    int *ptr = NULL;
    cudaError_t status;
    bool ok;

    status = cudaMallocManaged(&ptr, bytes);
    ok = expect_cuda_success("cudaMallocManaged succeeds", status);
    if (!ok)
        return false;

    ok = pre_touch_managed_pages(ptr, num_pages) && ok;
    if (!ok) {
        cudaFree(ptr);
        return false;
    }

    ok = expect_true("enable succeeds", enable_tracking(ptr, bytes)) && ok;
    ok = prefetch_to_device(ptr, bytes, g_device, "prefetch to GPU succeeds") && ok;
    ok = prefetch_to_device(ptr, bytes, cudaCpuDeviceId, "prefetch back to CPU succeeds") && ok;
    cpu_write_page(ptr, 3, 303);
    ok = expect_query_exact("migration stays clean until the real CPU write", ptr, bytes, {3}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_prefetch_after_reset_clean()
{
    const size_t num_pages = 8;
    const size_t bytes = bytes_for_pages(num_pages);
    int *ptr = NULL;
    cudaError_t status;
    bool ok;

    status = cudaMallocManaged(&ptr, bytes);
    ok = expect_cuda_success("cudaMallocManaged succeeds", status);
    if (!ok)
        return false;

    ok = pre_touch_managed_pages(ptr, num_pages) && ok;
    if (!ok) {
        cudaFree(ptr);
        return false;
    }

    ok = expect_true("enable succeeds", enable_tracking(ptr, bytes)) && ok;
    ok = expect_true("gpu write page 2 succeeds", gpu_write_page(ptr, 2, 202)) && ok;
    ok = expect_query_exact("epoch 1 sees the gpu write", ptr, bytes, {2}) && ok;
    ok = expect_true("reset succeeds", reset_tracking(ptr, bytes)) && ok;
    ok = prefetch_to_device(ptr, bytes, g_device, "prefetch to GPU after reset succeeds") && ok;
    ok = prefetch_to_device(ptr, bytes, cudaCpuDeviceId, "prefetch to CPU after reset succeeds") && ok;
    ok = expect_query_exact("prefetch after reset keeps the new epoch clean", ptr, bytes, {}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_advise_read_mostly_reads_clean()
{
    const size_t num_pages = 6;
    const size_t bytes = bytes_for_pages(num_pages);
    int *ptr = NULL;
    cudaError_t status;
    bool ok;

    status = cudaMallocManaged(&ptr, bytes);
    ok = expect_cuda_success("cudaMallocManaged succeeds", status);
    if (!ok)
        return false;

    ok = pre_touch_managed_pages(ptr, num_pages) && ok;
    if (!ok) {
        cudaFree(ptr);
        return false;
    }

    ok = advise_memory("SetReadMostly succeeds", ptr, bytes, cudaMemAdviseSetReadMostly, 0) && ok;
    ok = expect_true("enable succeeds", enable_tracking(ptr, bytes)) && ok;
    (void)cpu_read_page(ptr, 0);
    (void)cpu_read_page(ptr, 5);
    ok = expect_true("gpu read succeeds", gpu_read_page(ptr, 2)) && ok;
    ok = expect_query_exact("read-mostly plus reads keeps the bitmap clean", ptr, bytes, {}) && ok;
    ok = advise_memory("UnsetReadMostly succeeds", ptr, bytes, cudaMemAdviseUnsetReadMostly, 0) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_advise_read_mostly_then_gpu_write()
{
    const size_t num_pages = 6;
    const size_t bytes = bytes_for_pages(num_pages);
    int *ptr = NULL;
    cudaError_t status;
    bool ok;

    status = cudaMallocManaged(&ptr, bytes);
    ok = expect_cuda_success("cudaMallocManaged succeeds", status);
    if (!ok)
        return false;

    ok = pre_touch_managed_pages(ptr, num_pages) && ok;
    if (!ok) {
        cudaFree(ptr);
        return false;
    }

    ok = advise_memory("SetReadMostly succeeds", ptr, bytes, cudaMemAdviseSetReadMostly, 0) && ok;
    ok = expect_true("enable succeeds", enable_tracking(ptr, bytes)) && ok;
    ok = expect_true("gpu write page 4 succeeds", gpu_write_page(ptr, 4, 404)) && ok;
    ok = expect_query_exact("real writes still dirty read-mostly pages", ptr, bytes, {4}) && ok;
    ok = advise_memory("UnsetReadMostly succeeds", ptr, bytes, cudaMemAdviseUnsetReadMostly, 0) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_preferred_location_and_accessed_by()
{
    const size_t num_pages = 8;
    const size_t bytes = bytes_for_pages(num_pages);
    int *ptr = NULL;
    cudaError_t status;
    bool ok;

    status = cudaMallocManaged(&ptr, bytes);
    ok = expect_cuda_success("cudaMallocManaged succeeds", status);
    if (!ok)
        return false;

    ok = pre_touch_managed_pages(ptr, num_pages) && ok;
    if (!ok) {
        cudaFree(ptr);
        return false;
    }

    ok = advise_memory("SetPreferredLocation(GPU) succeeds",
                       ptr,
                       bytes,
                       cudaMemAdviseSetPreferredLocation,
                       g_device) && ok;
    ok = advise_memory("SetAccessedBy(GPU) succeeds",
                       ptr,
                       bytes,
                       cudaMemAdviseSetAccessedBy,
                       g_device) && ok;
    ok = expect_true("enable succeeds", enable_tracking(ptr, bytes)) && ok;
    ok = expect_true("gpu read succeeds", gpu_read_page(ptr, 1)) && ok;
    ok = expect_query_exact("advice plus GPU read remains clean", ptr, bytes, {}) && ok;
    ok = expect_true("gpu write page 1 succeeds", gpu_write_page(ptr, 1, 111)) && ok;
    ok = expect_query_exact("the later GPU write is still tracked", ptr, bytes, {1}) && ok;
    ok = advise_memory("UnsetPreferredLocation(GPU) succeeds",
                       ptr,
                       bytes,
                       cudaMemAdviseUnsetPreferredLocation,
                       g_device) && ok;
    ok = advise_memory("UnsetAccessedBy(GPU) succeeds",
                       ptr,
                       bytes,
                       cudaMemAdviseUnsetAccessedBy,
                       g_device) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_cuda_memset_probe()
{
    const size_t num_pages = 4;
    const size_t bytes = bytes_for_pages(num_pages);
    int *ptr = NULL;
    cudaError_t status;
    bool ok;

    status = cudaMallocManaged(&ptr, bytes);
    ok = expect_cuda_success("cudaMallocManaged succeeds", status);
    if (!ok)
        return false;

    ok = pre_touch_managed_pages(ptr, num_pages) && ok;
    if (!ok) {
        cudaFree(ptr);
        return false;
    }

    ok = expect_true("enable succeeds", enable_tracking(ptr, bytes)) && ok;
    status = cudaMemset(ptr, 0x5A, 2 * g_page_size);
    ok = expect_cuda_success("cudaMemset succeeds", status) && ok;
    if (status == cudaSuccess)
        ok = sync_cuda("cudaMemset synchronized") && ok;
    ok = expect_query_exact("cudaMemset dirties the touched pages", ptr, bytes, {0, 1}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_lazy_prefetch_then_enable_probe()
{
    const size_t num_pages = 8;
    const size_t bytes = bytes_for_pages(num_pages);
    int *ptr = NULL;
    cudaError_t status;
    bool ok;

    status = cudaMallocManaged(&ptr, bytes);
    ok = expect_cuda_success("cudaMallocManaged succeeds", status);
    if (!ok)
        return false;

    ok = prefetch_to_device(ptr, bytes, g_device, "prefetch untouched allocation to GPU succeeds") && ok;
    ok = expect_true("enable succeeds after prefetch", enable_tracking(ptr, bytes)) && ok;
    ok = expect_query_exact("prefetch before enable does not backfill dirty bits", ptr, bytes, {}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

const TestCase kMigrationTests[] = {
    {"migration", "prefetch-cpu-clean", "CPU prefetch after enable does not mark pages dirty.", TestKind::Strict, test_prefetch_cpu_clean},
    {"migration", "prefetch-gpu-clean", "GPU prefetch after enable does not mark pages dirty.", TestKind::Strict, test_prefetch_gpu_clean},
    {"migration", "prefetch-ping-pong-cpu-write", "Prefetch ping-pong stays clean until a real CPU write occurs.", TestKind::Strict, test_prefetch_ping_pong_then_cpu_write},
    {"migration", "prefetch-after-reset", "Prefetches after reset do not dirty the new epoch.", TestKind::Strict, test_prefetch_after_reset_clean},
    {"migration", "read-mostly-reads-clean", "ReadMostly advice plus reads keeps the bitmap clean.", TestKind::Strict, test_advise_read_mostly_reads_clean},
    {"migration", "read-mostly-then-gpu-write", "ReadMostly advice still records later GPU writes.", TestKind::Strict, test_advise_read_mostly_then_gpu_write},
    {"migration", "preferred-location-accessed-by", "PreferredLocation and AccessedBy hints do not hide later dirtying writes.", TestKind::Strict, test_preferred_location_and_accessed_by},
    {"migration", "cuda-memset", "Probe whether cudaMemset on managed memory marks the touched pages dirty.", TestKind::Probe, test_cuda_memset_probe},
    {"migration", "lazy-prefetch-enable", "Prefetch an untouched allocation before enable and confirm it starts clean.", TestKind::Probe, test_lazy_prefetch_then_enable_probe},
};

const size_t kMigrationTestCount = sizeof(kMigrationTests) / sizeof(kMigrationTests[0]);
