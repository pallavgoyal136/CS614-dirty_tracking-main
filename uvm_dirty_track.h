/*******************************************************************************
    Copyright (c) 2024 NVIDIA Corporation

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to
    deal in the Software without restriction, including without limitation the
    rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
    sell copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

        The above copyright notice and this permission notice shall be
        included in all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
    THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
    FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.

*******************************************************************************/

// Per-block dirty-tracking state. Callers must hold the owning block lock.

#ifndef __UVM_DIRTY_TRACK_H__
#define __UVM_DIRTY_TRACK_H__

#include "uvm_linux.h"
#include "uvm_common.h"
#include "uvm_forward_decl.h"
#include "uvm_types.h"

#include <linux/bitmap.h>

#include "uvm_va_block_types.h"

#define UVM_DIRTY_TRACK_MAX_PAGES (UVM_VA_BLOCK_SIZE / PAGE_SIZE)

typedef struct {
    unsigned long  *bitmap;
    unsigned long  *enabled_bitmap;
    NvU32           num_pages;
} uvm_dirty_tracking_state_t;

NV_STATUS uvm_dirty_tracking_init(uvm_dirty_tracking_state_t *state,
                                  NvU32 num_pages);

void uvm_dirty_tracking_destroy(uvm_dirty_tracking_state_t *state);

NV_STATUS uvm_dirty_tracking_enable(uvm_dirty_tracking_state_t *state);

// Enable tracking in [start_page, end_page) and clear stale dirty bits there.
NV_STATUS uvm_dirty_tracking_enable_range(uvm_dirty_tracking_state_t *state,
                                          uvm_page_index_t start_page,
                                          uvm_page_index_t end_page);

void uvm_dirty_tracking_disable(uvm_dirty_tracking_state_t *state);

// Disable tracking in [start_page, end_page) and preserve dirty bits.
void uvm_dirty_tracking_disable_range(uvm_dirty_tracking_state_t *state,
                                      uvm_page_index_t start_page,
                                      uvm_page_index_t end_page);

static inline void uvm_dirty_tracking_mark(uvm_dirty_tracking_state_t *state,
                                            uvm_page_index_t page_index)
{
    UVM_ASSERT(state != NULL);

    if (state->bitmap == NULL || state->enabled_bitmap == NULL)
        return;

    UVM_ASSERT(page_index < state->num_pages);
    if (!test_bit(page_index, state->enabled_bitmap))
        return;

    set_bit(page_index, state->bitmap);
}

static inline NvBool uvm_dirty_tracking_is_dirty(const uvm_dirty_tracking_state_t *state,
                                                  uvm_page_index_t page_index)
{
    UVM_ASSERT(state != NULL);

    if (state->bitmap == NULL || state->enabled_bitmap == NULL)
        return NV_TRUE;

    UVM_ASSERT(page_index < state->num_pages);
    if (!test_bit(page_index, state->enabled_bitmap))
        return NV_TRUE;

    return test_bit(page_index, state->bitmap) ? NV_TRUE : NV_FALSE;
}

void uvm_dirty_tracking_reset(uvm_dirty_tracking_state_t *state);

// Reset dirty bits in [start_page, start_page + num_pages).
void uvm_dirty_tracking_reset_range(uvm_dirty_tracking_state_t *state,
                                    uvm_page_index_t start_page,
                                    NvU32 num_pages);

NvU32 uvm_dirty_tracking_count(const uvm_dirty_tracking_state_t *state);

NV_STATUS uvm_dirty_tracking_copy_to_user(const uvm_dirty_tracking_state_t *state,
                                          void __user *user_buf,
                                          NvU64 buf_size);

static inline NvU64 uvm_dirty_tracking_bitmap_size(const uvm_dirty_tracking_state_t *state)
{
    if (state == NULL || state->bitmap == NULL)
        return 0;

    return BITS_TO_LONGS(state->num_pages) * sizeof(unsigned long);
}

static inline NvBool uvm_dirty_tracking_is_enabled(const uvm_dirty_tracking_state_t *state)
{
    if (state == NULL)
        return NV_FALSE;

    if (state->enabled_bitmap == NULL)
        return NV_FALSE;

    return bitmap_empty(state->enabled_bitmap, state->num_pages) ? NV_FALSE : NV_TRUE;
}

static inline NvBool uvm_dirty_tracking_is_enabled_page(const uvm_dirty_tracking_state_t *state,
                                                        uvm_page_index_t page_index)
{
    if (state == NULL || state->enabled_bitmap == NULL)
        return NV_FALSE;

    UVM_ASSERT(page_index < state->num_pages);
    return test_bit(page_index, state->enabled_bitmap) ? NV_TRUE : NV_FALSE;
}

NvBool uvm_dirty_tracking_is_enabled_in_range(const uvm_dirty_tracking_state_t *state,
                                              uvm_page_index_t start_page,
                                              uvm_page_index_t end_page);

// Copy enabled bits in [start_page, end_page) into out_mask.
void uvm_dirty_tracking_get_enabled_mask_in_range(const uvm_dirty_tracking_state_t *state,
                                                  uvm_page_index_t start_page,
                                                  uvm_page_index_t end_page,
                                                  uvm_page_mask_t *out_mask);

void uvm_dirty_tracking_mark_range(uvm_dirty_tracking_state_t *state,
                                   uvm_page_index_t start_page,
                                   uvm_page_index_t end_page);

NvBool uvm_dirty_tracking_any_in_range(const uvm_dirty_tracking_state_t *state,
                                       uvm_page_index_t start_page,
                                       uvm_page_index_t end_page);

NV_STATUS uvm_dirty_tracking_for_each(const uvm_dirty_tracking_state_t *state,
                                      NV_STATUS (*callback)(uvm_page_index_t page_index,
                                                            void *data),
                                      void *data);

#endif // __UVM_DIRTY_TRACK_H__
