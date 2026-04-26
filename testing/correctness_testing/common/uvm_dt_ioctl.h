#ifndef CORRECTNESS_TESTING_UVM_DT_IOCTL_H
#define CORRECTNESS_TESTING_UVM_DT_IOCTL_H

#include <stdint.h>

#define NV_OK                       0x00000000
#define NV_ERR_INVALID_ARGUMENT     0x0000001F
#define NV_ERR_INVALID_ADDRESS      0x0000001E
#define NV_ERR_INVALID_STATE        0x00000040

#define UVM_ENABLE_DIRTY_TRACKING   80
#define UVM_DISABLE_DIRTY_TRACKING  81
#define UVM_QUERY_DIRTY_TRACKING    82
#define UVM_RESET_DIRTY_TRACKING    83

typedef struct {
    uint64_t base __attribute__((aligned(8)));
    uint64_t length __attribute__((aligned(8)));
    uint32_t rmStatus;
} UVM_ENABLE_DIRTY_TRACKING_PARAMS;

typedef struct {
    uint64_t base __attribute__((aligned(8)));
    uint64_t length __attribute__((aligned(8)));
    uint32_t rmStatus;
} UVM_DISABLE_DIRTY_TRACKING_PARAMS;

typedef struct {
    uint64_t base __attribute__((aligned(8)));
    uint64_t length __attribute__((aligned(8)));
    uint64_t dirty_bitmap __attribute__((aligned(8)));
    uint64_t bitmap_size __attribute__((aligned(8)));
    uint64_t num_dirty __attribute__((aligned(8)));
    uint32_t rmStatus;
} UVM_QUERY_DIRTY_TRACKING_PARAMS;

typedef struct {
    uint64_t base __attribute__((aligned(8)));
    uint64_t length __attribute__((aligned(8)));
    uint32_t rmStatus;
} UVM_RESET_DIRTY_TRACKING_PARAMS;

#endif
