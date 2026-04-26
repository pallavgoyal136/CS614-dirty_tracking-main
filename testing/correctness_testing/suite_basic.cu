#include "common/suites.h"

static bool test_lazy_enable_no_writes_clean()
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

    ok = expect_true("enable succeeds on untouched allocation", enable_tracking(ptr, bytes)) && ok;
    ok = expect_query_exact("query stays clean without writes", ptr, bytes, {}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_cpu_sparse_writes_exact()
{
    const size_t num_pages = 12;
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
    cpu_write_page(ptr, 0, 100);
    cpu_write_page(ptr, 5, 500);
    cpu_write_page(ptr, 9, 900);
    ok = expect_query_exact("cpu writes mark only the touched pages", ptr, bytes, {0, 5, 9}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_gpu_sparse_writes_exact()
{
    const size_t num_pages = 10;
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
    ok = expect_true("gpu write page 4 succeeds", gpu_write_page(ptr, 4, 404)) && ok;
    ok = expect_query_exact("gpu writes mark only the touched pages", ptr, bytes, {2, 4}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_mixed_cpu_gpu_epoch()
{
    const size_t num_pages = 16;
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
    cpu_write_page(ptr, 1, 101);
    ok = expect_true("gpu write page 14 succeeds", gpu_write_page(ptr, 14, 1414)) && ok;
    ok = expect_query_exact("cpu and gpu writes share the same epoch", ptr, bytes, {1, 14}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_query_non_destructive()
{
    const size_t num_pages = 8;
    const size_t bytes = bytes_for_pages(num_pages);
    int *ptr = NULL;
    QueryResult first;
    QueryResult second;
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
    cpu_write_page(ptr, 2, 200);
    cpu_write_page(ptr, 6, 600);
    ok = expect_true("first query succeeds", query_tracking(ptr, bytes, &first)) && ok;
    ok = expect_true("second query succeeds", query_tracking(ptr, bytes, &second)) && ok;
    ok = expect_equal_int("query count is stable", second.dirty_count, first.dirty_count) && ok;
    ok = expect_true("query bitmap is stable", second.bitmap == first.bitmap) && ok;
    ok = expect_query_exact("exact bits remain visible after repeated query", ptr, bytes, {2, 6}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_reset_starts_new_epoch()
{
    const size_t num_pages = 10;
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
    cpu_write_page(ptr, 3, 303);
    ok = expect_query_exact("epoch 1 has page 3 dirty", ptr, bytes, {3}) && ok;
    ok = expect_true("reset succeeds", reset_tracking(ptr, bytes)) && ok;
    ok = expect_query_exact("reset clears the new epoch", ptr, bytes, {}) && ok;
    cpu_write_page(ptr, 7, 707);
    ok = expect_query_exact("epoch 2 tracks only new writes", ptr, bytes, {7}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_reads_do_not_dirty()
{
    const size_t num_pages = 6;
    const size_t bytes = bytes_for_pages(num_pages);
    int *ptr = NULL;
    volatile int sink = 0;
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
    sink += cpu_read_page(ptr, 0);
    sink += cpu_read_page(ptr, 1);
    ok = expect_true("gpu read succeeds", gpu_read_page(ptr, 2)) && ok;
    ok = expect_query_exact("pure reads leave the bitmap clean", ptr, bytes, {}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    (void)sink;
    cudaFree(ptr);
    return ok;
}

static bool test_same_page_multiple_writers_counts_once()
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

    ok = expect_true("enable succeeds", enable_tracking(ptr, bytes)) && ok;
    cpu_write_page(ptr, 4, 444);
    ok = expect_true("gpu write same page succeeds", gpu_write_page(ptr, 4, 445)) && ok;
    cpu_write_page(ptr, 4, 446);
    ok = expect_query_exact("one page stays one dirty bit even after repeated writes", ptr, bytes, {4}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

const TestCase kBasicTests[] = {
    {"basic", "lazy-enable-clean", "Enable an untouched managed allocation and verify it stays clean.", TestKind::Strict, test_lazy_enable_no_writes_clean},
    {"basic", "cpu-sparse-write", "CPU writes mark only the selected pages.", TestKind::Strict, test_cpu_sparse_writes_exact},
    {"basic", "gpu-sparse-write", "GPU writes mark only the selected pages.", TestKind::Strict, test_gpu_sparse_writes_exact},
    {"basic", "mixed-epoch", "CPU and GPU writes share one dirty epoch.", TestKind::Strict, test_mixed_cpu_gpu_epoch},
    {"basic", "query-non-destructive", "Repeated query calls do not clear or mutate the bitmap.", TestKind::Strict, test_query_non_destructive},
    {"basic", "reset-new-epoch", "Reset clears the old epoch and preserves only later writes.", TestKind::Strict, test_reset_starts_new_epoch},
    {"basic", "reads-clean", "CPU and GPU reads do not dirty pages.", TestKind::Strict, test_reads_do_not_dirty},
    {"basic", "same-page-rewrite", "Repeated writes to the same page still count once.", TestKind::Strict, test_same_page_multiple_writers_counts_once},
};

const size_t kBasicTestCount = sizeof(kBasicTests) / sizeof(kBasicTests[0]);
