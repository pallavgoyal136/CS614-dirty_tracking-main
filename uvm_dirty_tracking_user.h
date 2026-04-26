/*******************************************************************************
 * uvm_dirty_tracking_user.h
 *
 * Userspace header for UVM dirty tracking ioctls.
 *
 * This file mirrors the kernel-side definitions from uvm_ioctl.h so that
 * userspace programs can call the dirty tracking ioctls without including
 * the full kernel headers.
 *
 * IMPORTANT: The ioctl numbers (UVM_DIRTY_TRACKING_IOCTL_BASE + N) must
 * match exactly what you put in the kernel's uvm_ioctl.h. Update the
 * base number below after you determine the actual value.
 *
 ******************************************************************************/

#ifndef __UVM_DIRTY_TRACKING_USER_H__
#define __UVM_DIRTY_TRACKING_USER_H__

#include <stdint.h>
#include <sys/ioctl.h>

/*
 * UVM device path. UVM creates this character device when the nvidia-uvm
 * module is loaded. All UVM ioctls go through this device.
 */
#define UVM_DEVICE_PATH "/dev/nvidia-uvm"

/*
 * NV_STATUS values we care about (mirrors kernel nvidia types).
 * The full list is in nv-unix-nvstatus.h but we only need a few.
 */
#define NV_OK                       0x00000000
#define NV_ERR_NO_MEMORY            0x00000002
#define NV_ERR_INVALID_ARGUMENT     0x00000003
#define NV_ERR_INVALID_ADDRESS      0x00000006
#define NV_ERR_INVALID_STATE        0x00000007
#define NV_ERR_OPERATING_SYSTEM     0x0000001D

/*
 * UVM ioctl base computation.
 *
 * UVM uses a custom ioctl numbering scheme. From uvm_ioctl.h:
 *   #define UVM_IOCTL_BASE(n)  _IOWR(0, (n), long)
 *
 * So each ioctl number is computed using the standard _IOWR macro with
 * type=0 and the sequential number n.
 *
 * IMPORTANT: Replace NN below with the actual number you used in
 * uvm_ioctl.h for UVM_ENABLE_DIRTY_TRACKING.
 *
 * To find it: grep "UVM_ENABLE_DIRTY_TRACKING" uvm_ioctl.h
 */

// Ioctl numbers 80-83 (after UVM_CLEAR_ALL_ACCESS_COUNTERS = 79)
#define DIRTY_TRACKING_IOCTL_BASE  80

#define UVM_ENABLE_DIRTY_TRACKING   _IOWR(0, (DIRTY_TRACKING_IOCTL_BASE),     long)
#define UVM_DISABLE_DIRTY_TRACKING  _IOWR(0, (DIRTY_TRACKING_IOCTL_BASE + 1), long)
#define UVM_QUERY_DIRTY_TRACKING    _IOWR(0, (DIRTY_TRACKING_IOCTL_BASE + 2), long)
#define UVM_RESET_DIRTY_TRACKING    _IOWR(0, (DIRTY_TRACKING_IOCTL_BASE + 3), long)


/*
 * Parameter structs — must exactly match the kernel-side definitions.
 * These structs are copied to/from kernel via the ioctl dispatch.
 */

typedef struct {
    uint64_t  base    __attribute__((aligned(8)));
    uint64_t  length  __attribute__((aligned(8)));
    uint32_t  rmStatus;
} UVM_ENABLE_DIRTY_TRACKING_PARAMS;

typedef struct {
    uint64_t  base    __attribute__((aligned(8)));
    uint64_t  length  __attribute__((aligned(8)));
    uint32_t  rmStatus;
} UVM_DISABLE_DIRTY_TRACKING_PARAMS;

typedef struct {
    uint64_t  base         __attribute__((aligned(8)));
    uint64_t  length       __attribute__((aligned(8)));
    uint64_t  dirty_bitmap __attribute__((aligned(8)));
    uint64_t  bitmap_size  __attribute__((aligned(8)));
    uint64_t  num_dirty    __attribute__((aligned(8)));
    uint32_t  rmStatus;
} UVM_QUERY_DIRTY_TRACKING_PARAMS;

typedef struct {
    uint64_t  base    __attribute__((aligned(8)));
    uint64_t  length  __attribute__((aligned(8)));
    uint32_t  rmStatus;
} UVM_RESET_DIRTY_TRACKING_PARAMS;


/*
 * Helper: Convert NV_STATUS to human-readable string
 */
static inline const char *nv_status_string(uint32_t status)
{
    switch (status) {
        case NV_OK:                    return "NV_OK";
        case NV_ERR_NO_MEMORY:         return "NV_ERR_NO_MEMORY";
        case NV_ERR_INVALID_ARGUMENT:  return "NV_ERR_INVALID_ARGUMENT";
        case NV_ERR_INVALID_ADDRESS:   return "NV_ERR_INVALID_ADDRESS";
        case NV_ERR_INVALID_STATE:     return "NV_ERR_INVALID_STATE";
        case NV_ERR_OPERATING_SYSTEM:  return "NV_ERR_OPERATING_SYSTEM";
        default:                       return "UNKNOWN";
    }
}

#endif /* __UVM_DIRTY_TRACKING_USER_H__ */