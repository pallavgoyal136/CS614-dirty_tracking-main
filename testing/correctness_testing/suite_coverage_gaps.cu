#include "common/suites.h"

static bool test_post_disable_write_not_tracked()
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
    cpu_write_page(ptr, 1, 101);
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;
    cpu_write_page(ptr, 3, 303);
    ok = expect_query_exact("writes after disable do not add new dirty bits", ptr, bytes, {1}) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_query_clears_stale_user_bitmap()
{
    const size_t num_pages = 8;
    const size_t bytes = bytes_for_pages(num_pages);
    std::vector<unsigned char> bitmap;
    uint64_t num_dirty = 0;
    size_t bitmap_bytes;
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

    bitmap_bytes = (num_pages + 7) / 8;
    bitmap.assign(bitmap_bytes, 0xFF);

    ok = expect_true("enable succeeds", enable_tracking(ptr, bytes)) && ok;
    ok = expect_equal_int("raw query succeeds",
                          query_raw((uint64_t)ptr,
                                    bytes,
                                    (uint64_t)bitmap.data(),
                                    bitmap.size(),
                                    &num_dirty),
                          NV_OK) && ok;
    ok = expect_equal_int("query returns zero dirty pages", (int)num_dirty, 0) && ok;
    ok = expect_true("query clears stale caller bits",
                     std::all_of(bitmap.begin(), bitmap.end(), [](unsigned char value) { return value == 0; })) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_many_small_allocations_isolated()
{
    const size_t num_allocs = 3;
    const size_t num_pages = 4;
    const size_t bytes = bytes_for_pages(num_pages);
    int *ptrs[num_allocs] = {};
    bool ok = true;

    for (size_t i = 0; i < num_allocs; ++i) {
        cudaError_t status = cudaMallocManaged(&ptrs[i], bytes);
        ok = expect_cuda_success("cudaMallocManaged succeeds", status) && ok;
        if (status == cudaSuccess)
            ok = pre_touch_managed_pages(ptrs[i], num_pages) && ok;
    }

    if (!ok) {
        for (size_t i = 0; i < num_allocs; ++i) {
            if (ptrs[i])
                cudaFree(ptrs[i]);
        }
        return false;
    }

    for (size_t i = 0; i < num_allocs; ++i)
        ok = expect_true("enable succeeds", enable_tracking(ptrs[i], bytes)) && ok;

    cpu_write_page(ptrs[0], 0, 100);
    cpu_write_page(ptrs[1], 1, 200);
    cpu_write_page(ptrs[2], 2, 300);

    ok = expect_query_exact("allocation 0 reports only its own dirty page", ptrs[0], bytes, {0}) && ok;
    ok = expect_query_exact("allocation 1 reports only its own dirty page", ptrs[1], bytes, {1}) && ok;
    ok = expect_query_exact("allocation 2 reports only its own dirty page", ptrs[2], bytes, {2}) && ok;

    for (size_t i = 0; i < num_allocs; ++i) {
        ok = expect_true("disable succeeds", disable_tracking(ptrs[i], bytes)) && ok;
        cudaFree(ptrs[i]);
    }

    return ok;
}

static bool test_lazy_enable_gpu_first_touch()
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
    ok = expect_true("first touch is a GPU write", gpu_write_page(ptr, 3, 303)) && ok;
    ok = expect_query_exact("lazy GPU first-touch still records the write", ptr, bytes, {3}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_reenable_starts_fresh_epoch()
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

    ok = expect_true("first enable succeeds", enable_tracking(ptr, bytes)) && ok;
    cpu_write_page(ptr, 2, 202);
    ok = expect_query_exact("epoch 1 has page 2 dirty", ptr, bytes, {2}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;
    ok = expect_true("second enable succeeds", enable_tracking(ptr, bytes)) && ok;
    ok = expect_query_exact("re-enable starts a fresh clean epoch", ptr, bytes, {}) && ok;
    cpu_write_page(ptr, 6, 606);
    ok = expect_query_exact("only the new epoch write remains", ptr, bytes, {6}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_dense_cpu_write_collapses_to_unique_pages()
{
    const size_t num_pages = 8;
    const size_t bytes = bytes_for_pages(num_pages);
    const size_t elements_per_page = g_page_size / sizeof(int);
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

    for (size_t i = 0; i < elements_per_page; ++i) {
        ptr[i] = (int)i;
        ptr[elements_per_page + i] = (int)(1000 + i);
    }
    for (size_t i = 0; i < 32; ++i)
        cpu_write_page(ptr, 5, (int)i);

    ok = expect_query_exact("dense writes still collapse to the unique dirty pages", ptr, bytes, {0, 1, 5}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

const TestCase kCoverageGapTests[] = {
    {"coverage", "post-disable-write", "Writes after disable should not add new dirty bits.", TestKind::Strict, test_post_disable_write_not_tracked},
    {"coverage", "query-clears-user-buffer", "Query should overwrite a caller bitmap that starts with stale bits.", TestKind::Strict, test_query_clears_stale_user_bitmap},
    {"coverage", "many-small-allocations", "Multiple small allocations remain isolated even when enabled together.", TestKind::Strict, test_many_small_allocations_isolated},
    {"coverage", "lazy-enable-gpu-first-touch", "GPU first-touch after enable on an untouched allocation is still tracked.", TestKind::Strict, test_lazy_enable_gpu_first_touch},
    {"coverage", "reenable-fresh-epoch", "Disable followed by re-enable starts a fresh epoch.", TestKind::Strict, test_reenable_starts_fresh_epoch},
    {"coverage", "dense-write-unique-pages", "Many writes within a few pages collapse to the correct unique-page count.", TestKind::Strict, test_dense_cpu_write_collapses_to_unique_pages},
};

const size_t kCoverageGapTestCount = sizeof(kCoverageGapTests) / sizeof(kCoverageGapTests[0]);
