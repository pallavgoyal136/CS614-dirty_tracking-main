/*******************************************************************************
 * uvm_dirty_tracking_helpers.h
 *
 * Header-only userspace helpers for the UVM dirty-tracking ioctls.
 * Include from any benchmark / test that wants to call enable / query /
 * reset / disable on a managed allocation.
 *
 * Usage:
 *
 *   #include "uvm_dirty_tracking_helpers.h"
 *
 *   int *ptr;
 *   cudaMallocManaged(&ptr, bytes);
 *   uvm_dt_init();                            // discover /dev/nvidia-uvm fd
 *   uvm_dt_enable(ptr, bytes);
 *   ... run kernel / CPU writes ...
 *   uint64_t dirty;
 *   uvm_dt_query(ptr, bytes, NULL, &dirty);   // bitmap optional
 *   printf("dirty pages: %lu\n", dirty);
 *   uvm_dt_disable(ptr, bytes);
 *
 * Notes:
 * - All helpers return 0 on success, -1 on failure.
 * - base/length must be page-aligned (4 KB on x86). Use uvm_dt_round_up_page().
 * - Requires the modified nvidia-uvm module to be loaded.
 * - Calls require root (open /dev/nvidia-uvm).
 ******************************************************************************/

#ifndef __UVM_DIRTY_TRACKING_HELPERS_H__
#define __UVM_DIRTY_TRACKING_HELPERS_H__

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>

#include "uvm_dirty_tracking_user.h"

static int g_uvm_dt_fd = -1;
static int g_uvm_dt_page_size = 4096;

static inline int uvm_dt_find_fd(void) {
    char path[256], target[256];
    for (int fd = 0; fd < 1024; fd++) {
        snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
        ssize_t len = readlink(path, target, sizeof(target) - 1);
        if (len < 0) continue;
        target[len] = '\0';
        if (strstr(target, "nvidia-uvm") != NULL)
            return fd;
    }
    return -1;
}

// Discover the UVM fd. Must be called AFTER the first cudaMallocManaged so
// that CUDA has opened /dev/nvidia-uvm. Returns 0 on success, -1 if no
// nvidia-uvm fd is found in /proc/self/fd.
static inline int uvm_dt_init(void) {
    g_uvm_dt_page_size = (int)sysconf(_SC_PAGESIZE);
    g_uvm_dt_fd = uvm_dt_find_fd();
    if (g_uvm_dt_fd < 0) {
        fprintf(stderr, "uvm_dt: could not find /dev/nvidia-uvm fd "
                        "(call after cudaMallocManaged)\n");
        return -1;
    }
    return 0;
}

// Round byte length up to the next page boundary. ioctls reject
// non-page-aligned lengths.
static inline size_t uvm_dt_round_up_page(size_t bytes) {
    size_t ps = (size_t)g_uvm_dt_page_size;
    return (bytes + ps - 1) & ~(ps - 1);
}

static inline int uvm_dt_enable(void *base, size_t length) {
    UVM_ENABLE_DIRTY_TRACKING_PARAMS p;
    memset(&p, 0, sizeof(p));
    p.base = (uint64_t)base;
    p.length = (uint64_t)length;
    int ret = ioctl(g_uvm_dt_fd, UVM_ENABLE_DIRTY_TRACKING, &p);
    if (ret != 0 || p.rmStatus != NV_OK) {
        fprintf(stderr, "uvm_dt_enable failed: ret=%d rmStatus=0x%x (%s)\n",
                ret, p.rmStatus, nv_status_string(p.rmStatus));
        return -1;
    }
    return 0;
}

static inline int uvm_dt_disable(void *base, size_t length) {
    UVM_DISABLE_DIRTY_TRACKING_PARAMS p;
    memset(&p, 0, sizeof(p));
    p.base = (uint64_t)base;
    p.length = (uint64_t)length;
    int ret = ioctl(g_uvm_dt_fd, UVM_DISABLE_DIRTY_TRACKING, &p);
    if (ret != 0 || p.rmStatus != NV_OK) {
        fprintf(stderr, "uvm_dt_disable failed: ret=%d rmStatus=0x%x (%s)\n",
                ret, p.rmStatus, nv_status_string(p.rmStatus));
        return -1;
    }
    return 0;
}

static inline int uvm_dt_reset(void *base, size_t length) {
    UVM_RESET_DIRTY_TRACKING_PARAMS p;
    memset(&p, 0, sizeof(p));
    p.base = (uint64_t)base;
    p.length = (uint64_t)length;
    int ret = ioctl(g_uvm_dt_fd, UVM_RESET_DIRTY_TRACKING, &p);
    if (ret != 0 || p.rmStatus != NV_OK) {
        fprintf(stderr, "uvm_dt_reset failed: ret=%d rmStatus=0x%x (%s)\n",
                ret, p.rmStatus, nv_status_string(p.rmStatus));
        return -1;
    }
    return 0;
}

// Query dirty pages in [base, base+length).
// bitmap_out: optional caller-provided buffer of at least
//             ((length/page_size) + 7) / 8 bytes. Pass NULL to skip.
// num_dirty_out: receives the dirty page count.
static inline int uvm_dt_query(void *base, size_t length,
                               unsigned char *bitmap_out,
                               uint64_t *num_dirty_out) {
    size_t num_pages = length / (size_t)g_uvm_dt_page_size;
    size_t bitmap_bytes = (num_pages + 7) / 8;

    unsigned char *bm = (unsigned char *)calloc(1, bitmap_bytes);
    if (!bm)
        return -1;

    UVM_QUERY_DIRTY_TRACKING_PARAMS p;
    memset(&p, 0, sizeof(p));
    p.base = (uint64_t)base;
    p.length = (uint64_t)length;
    p.dirty_bitmap = (uint64_t)bm;
    p.bitmap_size = (uint64_t)bitmap_bytes;

    int ret = ioctl(g_uvm_dt_fd, UVM_QUERY_DIRTY_TRACKING, &p);
    if (ret != 0 || p.rmStatus != NV_OK) {
        fprintf(stderr, "uvm_dt_query failed: ret=%d rmStatus=0x%x (%s)\n",
                ret, p.rmStatus, nv_status_string(p.rmStatus));
        free(bm);
        return -1;
    }

    if (bitmap_out)
        memcpy(bitmap_out, bm, bitmap_bytes);
    if (num_dirty_out)
        *num_dirty_out = p.num_dirty;

    free(bm);
    return 0;
}

// Convenience: query and print a summary line. Useful for benchmarks.
static inline void uvm_dt_query_print(const char *label, void *base, size_t length) {
    uint64_t dirty = 0;
    size_t num_pages = length / (size_t)g_uvm_dt_page_size;
    if (uvm_dt_query(base, length, NULL, &dirty) == 0) {
        double pct = num_pages ? (100.0 * (double)dirty / (double)num_pages) : 0.0;
        printf("[uvm_dt] %-24s dirty=%lu / %zu pages (%.2f%%)\n",
               label, (unsigned long)dirty, num_pages, pct);
    }
}

#endif /* __UVM_DIRTY_TRACKING_HELPERS_H__ */
