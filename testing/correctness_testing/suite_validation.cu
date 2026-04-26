#include "common/suites.h"

static bool test_unaligned_base_rejected()
{
    const size_t num_pages = 4;
    const size_t bytes = bytes_for_pages(num_pages);
    uint64_t num_dirty = 0;
    std::vector<unsigned char> bitmap(4, 0);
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

    ok = expect_equal_int("enable rejects unaligned base",
                          enable_raw((uint64_t)ptr + 1, bytes),
                          NV_ERR_INVALID_ARGUMENT) && ok;
    ok = expect_equal_int("disable rejects unaligned base",
                          disable_raw((uint64_t)ptr + 1, bytes),
                          NV_ERR_INVALID_ARGUMENT) && ok;
    ok = expect_equal_int("reset rejects unaligned base",
                          reset_raw((uint64_t)ptr + 1, bytes),
                          NV_ERR_INVALID_ARGUMENT) && ok;
    ok = expect_equal_int("query rejects unaligned base",
                          query_raw((uint64_t)ptr + 1,
                                    bytes,
                                    (uint64_t)bitmap.data(),
                                    bitmap.size(),
                                    &num_dirty),
                          NV_ERR_INVALID_ARGUMENT) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_unaligned_length_rejected()
{
    const size_t num_pages = 4;
    const size_t bytes = bytes_for_pages(num_pages);
    uint64_t num_dirty = 0;
    size_t bad_length;
    std::vector<unsigned char> bitmap(8, 0);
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

    bad_length = bytes - 1;

    ok = expect_equal_int("enable rejects unaligned length",
                          enable_raw((uint64_t)ptr, bad_length),
                          NV_ERR_INVALID_ARGUMENT) && ok;
    ok = expect_equal_int("disable rejects unaligned length",
                          disable_raw((uint64_t)ptr, bad_length),
                          NV_ERR_INVALID_ARGUMENT) && ok;
    ok = expect_equal_int("reset rejects unaligned length",
                          reset_raw((uint64_t)ptr, bad_length),
                          NV_ERR_INVALID_ARGUMENT) && ok;
    ok = expect_equal_int("query rejects unaligned length",
                          query_raw((uint64_t)ptr,
                                    bad_length,
                                    (uint64_t)bitmap.data(),
                                    bitmap.size(),
                                    &num_dirty),
                          NV_ERR_INVALID_ARGUMENT) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_zero_length_rejected()
{
    const size_t num_pages = 2;
    const size_t bytes = bytes_for_pages(num_pages);
    uint64_t num_dirty = 0;
    std::vector<unsigned char> bitmap(4, 0);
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

    ok = expect_equal_int("enable rejects zero length",
                          enable_raw((uint64_t)ptr, 0),
                          NV_ERR_INVALID_ARGUMENT) && ok;
    ok = expect_equal_int("disable rejects zero length",
                          disable_raw((uint64_t)ptr, 0),
                          NV_ERR_INVALID_ARGUMENT) && ok;
    ok = expect_equal_int("reset rejects zero length",
                          reset_raw((uint64_t)ptr, 0),
                          NV_ERR_INVALID_ARGUMENT) && ok;
    ok = expect_equal_int("query rejects zero length",
                          query_raw((uint64_t)ptr,
                                    0,
                                    (uint64_t)bitmap.data(),
                                    bitmap.size(),
                                    &num_dirty),
                          NV_ERR_INVALID_ARGUMENT) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_query_null_bitmap_rejected()
{
    const size_t num_pages = 4;
    const size_t bytes = bytes_for_pages(num_pages);
    uint64_t num_dirty = 0;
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
    ok = expect_equal_int("query rejects null bitmap",
                          query_raw((uint64_t)ptr,
                                    bytes,
                                    0,
                                    (num_pages + 7) / 8,
                                    &num_dirty),
                          NV_ERR_INVALID_ARGUMENT) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_query_undersized_bitmap_rejected()
{
    const size_t num_pages = 8;
    const size_t bytes = bytes_for_pages(num_pages);
    uint64_t num_dirty = 0;
    size_t required_bytes;
    std::vector<unsigned char> bitmap;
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

    required_bytes = (num_pages + 7) / 8;
    bitmap.assign(required_bytes - 1, 0);

    ok = expect_true("enable succeeds", enable_tracking(ptr, bytes)) && ok;
    ok = expect_equal_int("query rejects undersized bitmap",
                          query_raw((uint64_t)ptr,
                                    bytes,
                                    (uint64_t)bitmap.data(),
                                    bitmap.size(),
                                    &num_dirty),
                          NV_ERR_INVALID_ARGUMENT) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_query_oversized_bitmap_accepted()
{
    const size_t num_pages = 8;
    const size_t bytes = bytes_for_pages(num_pages);
    uint64_t num_dirty = 0;
    size_t required_bytes;
    std::vector<unsigned char> bitmap;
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

    required_bytes = (num_pages + 7) / 8;
    bitmap.assign(required_bytes + 16, 0xCC);

    ok = expect_true("enable succeeds", enable_tracking(ptr, bytes)) && ok;
    cpu_write_page(ptr, 5, 505);
    ok = expect_equal_int("oversized bitmap is accepted",
                          query_raw((uint64_t)ptr,
                                    bytes,
                                    (uint64_t)bitmap.data(),
                                    bitmap.size(),
                                    &num_dirty),
                          NV_OK) && ok;
    ok = expect_equal_int("query returns one dirty page", (int)num_dirty, 1) && ok;
    ok = expect_true("page 5 bit is set", ((bitmap[5 / 8] >> (5 % 8)) & 1U) != 0) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_query_after_disable_preserves_bitmap()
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
    cpu_write_page(ptr, 2, 202);
    cpu_write_page(ptr, 6, 606);
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;
    ok = expect_query_exact("query after disable preserves the previous bits", ptr, bytes, {2, 6}) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_disable_without_enable_probe()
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

    ok = expect_equal_int("disable without enable currently returns NV_OK",
                          disable_raw((uint64_t)ptr, bytes),
                          NV_OK) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_reset_without_enable_probe()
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

    ok = expect_equal_int("reset without enable currently returns NV_OK",
                          reset_raw((uint64_t)ptr, bytes),
                          NV_OK) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_query_without_enable_is_clean()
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

    ok = expect_query_exact("query without enable returns a clean bitmap", ptr, bytes, {}) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_non_managed_range_probe()
{
    const size_t num_pages = 4;
    const size_t bytes = bytes_for_pages(num_pages);
    void *ptr = NULL;
    int rc;
    bool ok;

    rc = posix_memalign(&ptr, g_page_size, bytes);
    ok = expect_true("plain aligned allocation succeeds", rc == 0 && ptr != NULL);
    if (!ok)
        return false;

    memset(ptr, 0, bytes);

    ok = expect_equal_int("enable on non-managed range ...",
                          enable_raw((uint64_t)ptr, bytes),
                          NV_ERR_INVALID_ADDRESS) && ok;

    free(ptr);
    return ok;
}


const TestCase kValidationTests[] = {
    {"validation", "unaligned-base", "Unaligned base addresses are rejected by every dirty-tracking ioctl.", TestKind::Strict, test_unaligned_base_rejected},
    {"validation", "unaligned-length", "Unaligned lengths are rejected by every dirty-tracking ioctl.", TestKind::Strict, test_unaligned_length_rejected},
    {"validation", "zero-length", "Zero-length ranges are rejected by every dirty-tracking ioctl.", TestKind::Strict, test_zero_length_rejected},
    {"validation", "query-null-bitmap", "QUERY rejects a null userspace bitmap pointer.", TestKind::Strict, test_query_null_bitmap_rejected},
    {"validation", "query-undersized-bitmap", "QUERY rejects a bitmap buffer that is too small.", TestKind::Strict, test_query_undersized_bitmap_rejected},
    {"validation", "query-oversized-bitmap", "QUERY accepts a bitmap buffer that is larger than required.", TestKind::Strict, test_query_oversized_bitmap_accepted},
    {"validation", "query-after-disable", "QUERY after DISABLE still returns the previous epoch's bitmap.", TestKind::Strict, test_query_after_disable_preserves_bitmap},
    {"validation", "query-without-enable", "QUERY without ENABLE returns a clean bitmap.", TestKind::Strict, test_query_without_enable_is_clean},
    {"validation", "disable-without-enable", "Probe current behavior of DISABLE without a prior ENABLE.", TestKind::Probe, test_disable_without_enable_probe},
    {"validation", "reset-without-enable", "Probe current behavior of RESET without a prior ENABLE.", TestKind::Probe, test_reset_without_enable_probe},
    {"validation", "non-managed-range", "Probe ioctl behavior on a plain malloc range.", TestKind::Probe, test_non_managed_range_probe},
};

const size_t kValidationTestCount = sizeof(kValidationTests) / sizeof(kValidationTests[0]);
