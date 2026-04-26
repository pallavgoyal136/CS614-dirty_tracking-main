#include "common/suites.h"

static bool test_parallel_query_while_cpu_writing()
{
    const size_t num_pages = 32;
    const size_t bytes = bytes_for_pages(num_pages);
    std::atomic<bool> stop(false);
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

    std::thread writer([&]() {
        size_t iter = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            cpu_write_page(ptr, iter % num_pages, (int)iter);
            ++iter;
        }
    });

    for (int i = 0; i < 100; ++i) {
        QueryResult result;
        ok = expect_true("query succeeds during writer activity",
                         query_tracking(ptr, bytes, &result)) && ok;
        ok = expect_in_range("dirty count stays within allocation size",
                             result.dirty_count,
                             0,
                             (int)num_pages) && ok;
    }

    stop.store(true, std::memory_order_relaxed);
    writer.join();

    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;
    cudaFree(ptr);
    return ok;
}

static bool test_reset_storm_with_final_clean_epoch()
{
    const size_t num_pages = 24;
    const size_t bytes = bytes_for_pages(num_pages);
    std::atomic<bool> stop(false);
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

    std::thread writer([&]() {
        size_t iter = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            cpu_write_page(ptr, iter % num_pages, (int)iter);
            ++iter;
        }
    });

    std::thread resetter([&]() {
        for (int i = 0; i < 64; ++i)
            reset_tracking(ptr, bytes);
    });

    resetter.join();
    stop.store(true, std::memory_order_relaxed);
    writer.join();

    ok = expect_true("final reset succeeds", reset_tracking(ptr, bytes)) && ok;
    ok = expect_query_exact("final reset leaves a clean epoch", ptr, bytes, {}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_parallel_independent_allocations()
{
    const size_t num_allocs = 4;
    const size_t num_pages = 8;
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

    std::thread threads[num_allocs];
    for (size_t i = 0; i < num_allocs; ++i) {
        threads[i] = std::thread([&, i]() {
            enable_tracking(ptrs[i], bytes);
            cpu_write_page(ptrs[i], i, 100 + (int)i);
        });
    }

    for (std::thread &thread : threads)
        thread.join();

    for (size_t i = 0; i < num_allocs; ++i) {
        ok = expect_query_exact("independent allocation reports its own bit",
                                ptrs[i],
                                bytes,
                                {i}) && ok;
        ok = expect_true("disable succeeds", disable_tracking(ptrs[i], bytes)) && ok;
        cudaFree(ptrs[i]);
    }

    return ok;
}

static bool test_cpu_gpu_same_page_collision()
{
    const size_t num_pages = 8;
    const size_t bytes = bytes_for_pages(num_pages);
    std::atomic<bool> start(false);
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

    std::thread cpu_writer([&]() {
        while (!start.load(std::memory_order_acquire))
            std::this_thread::yield();

        for (int i = 0; i < 1000; ++i)
            cpu_write_page(ptr, 3, i);
    });

    start.store(true, std::memory_order_release);
    ok = expect_true("gpu write same page succeeds", gpu_write_page(ptr, 3, 303)) && ok;
    cpu_writer.join();

    ok = expect_query_exact("colliding cpu and gpu writes still leave one bit set", ptr, bytes, {3}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_parallel_writers_exact_final_set()
{
    const size_t num_pages = 16;
    const size_t bytes = bytes_for_pages(num_pages);
    const size_t pages_to_write[] = {1, 4, 7, 10, 13, 15};
    std::vector<std::thread> threads;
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

    for (size_t page : pages_to_write) {
        threads.emplace_back([&, page]() {
            cpu_write_page(ptr, page, (int)page);
        });
    }

    for (std::thread &thread : threads)
        thread.join();

    ok = expect_query_exact("parallel writers converge to the exact dirty set",
                            ptr,
                            bytes,
                            {1, 4, 7, 10, 13, 15}) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaFree(ptr);
    return ok;
}

static bool test_enable_during_gpu_write_probe()
{
    const size_t num_pages = 8;
    const size_t bytes = bytes_for_pages(num_pages);
    cudaStream_t stream;
    QueryResult result;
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

    status = cudaStreamCreate(&stream);
    ok = expect_cuda_success("cudaStreamCreate succeeds", status) && ok;
    if (!ok) {
        cudaFree(ptr);
        return false;
    }

    ok = expect_true("launch gpu spin writer succeeds",
                     gpu_spin_write_async(ptr, 5, 200000, 500, stream)) && ok;
    ok = expect_true("enable succeeds while kernel is in flight",
                     enable_tracking(ptr, bytes)) && ok;
    status = cudaStreamSynchronize(stream);
    ok = expect_cuda_success("stream synchronize succeeds", status) && ok;
    ok = expect_true("query succeeds", query_tracking(ptr, bytes, &result)) && ok;
    ok = expect_in_range("probe dirty count is bounded", result.dirty_count, 0, (int)num_pages) && ok;
    ok = expect_true("disable succeeds", disable_tracking(ptr, bytes)) && ok;

    cudaStreamDestroy(stream);
    cudaFree(ptr);
    return ok;
}

const TestCase kConcurrencyTests[] = {
    {"concurrency", "query-while-writing", "Repeated query remains valid while a CPU writer is active.", TestKind::Strict, test_parallel_query_while_cpu_writing},
    {"concurrency", "reset-storm", "Repeated resets under write pressure leave a clean final epoch.", TestKind::Strict, test_reset_storm_with_final_clean_epoch},
    {"concurrency", "independent-allocations", "Parallel enable/write/query across multiple allocations stays isolated.", TestKind::Strict, test_parallel_independent_allocations},
    {"concurrency", "cpu-gpu-collision", "CPU and GPU colliding on the same page still leave a single dirty bit.", TestKind::Strict, test_cpu_gpu_same_page_collision},
    {"concurrency", "parallel-exact-set", "Parallel CPU writers converge to the exact final dirty set.", TestKind::Strict, test_parallel_writers_exact_final_set},
    {"concurrency", "enable-during-gpu-write", "Probe enable while a GPU write is already in flight.", TestKind::Probe, test_enable_during_gpu_write_probe},
};

const size_t kConcurrencyTestCount = sizeof(kConcurrencyTests) / sizeof(kConcurrencyTests[0]);
