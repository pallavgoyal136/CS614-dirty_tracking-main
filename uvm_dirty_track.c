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

// Dirty-tracking helpers. Callers must hold the owning block lock.

#include "uvm_dirty_track.h"
#include "uvm_common.h"
#include "uvm_kvmalloc.h"

#include <linux/bitmap.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

NV_STATUS uvm_dirty_tracking_init(uvm_dirty_tracking_state_t *state,
                                  NvU32 num_pages)
{
    unsigned long *bitmap;
    unsigned long *enabled_bitmap;
    NvU64 bitmap_bytes;

    UVM_ASSERT(state != NULL);
    UVM_ASSERT(num_pages > 0);
    UVM_ASSERT(num_pages <= UVM_DIRTY_TRACK_MAX_PAGES);

    bitmap_bytes = BITS_TO_LONGS(num_pages) * sizeof(unsigned long);

    bitmap = (unsigned long *)uvm_kvmalloc_zero(bitmap_bytes);
    if (bitmap == NULL)
        return NV_ERR_NO_MEMORY;

    enabled_bitmap = (unsigned long *)uvm_kvmalloc_zero(bitmap_bytes);
    if (enabled_bitmap == NULL) {
        uvm_kvfree(bitmap);
        return NV_ERR_NO_MEMORY;
    }

    state->bitmap    = bitmap;
    state->enabled_bitmap = enabled_bitmap;
    state->num_pages = num_pages;

    return NV_OK;
}

void uvm_dirty_tracking_destroy(uvm_dirty_tracking_state_t *state)
{
    if (state == NULL)
        return;

    if (state->bitmap != NULL) {
        uvm_kvfree(state->bitmap);
        state->bitmap = NULL;
    }

    if (state->enabled_bitmap != NULL) {
        uvm_kvfree(state->enabled_bitmap);
        state->enabled_bitmap = NULL;
    }

    state->num_pages = 0;
}

NV_STATUS uvm_dirty_tracking_enable(uvm_dirty_tracking_state_t *state)
{
    UVM_ASSERT(state != NULL);
    return uvm_dirty_tracking_enable_range(state, 0, state->num_pages);
}

NV_STATUS uvm_dirty_tracking_enable_range(uvm_dirty_tracking_state_t *state,
                                          uvm_page_index_t start_page,
                                          uvm_page_index_t end_page)
{
    UVM_ASSERT(state != NULL);

    if (state->bitmap == NULL || state->enabled_bitmap == NULL) {
        UVM_ERR_PRINT("Cannot enable dirty tracking: bitmap not initialized\n");
        return NV_ERR_INVALID_STATE;
    }

    UVM_ASSERT(start_page <= state->num_pages);
    UVM_ASSERT(end_page <= state->num_pages);
    UVM_ASSERT(start_page <= end_page);

    if (start_page == end_page)
        return NV_OK;

    bitmap_clear(state->bitmap, start_page, end_page - start_page);
    bitmap_set(state->enabled_bitmap, start_page, end_page - start_page);

    return NV_OK;
}

void uvm_dirty_tracking_disable(uvm_dirty_tracking_state_t *state)
{
    UVM_ASSERT(state != NULL);
    uvm_dirty_tracking_disable_range(state, 0, state->num_pages);
}

void uvm_dirty_tracking_disable_range(uvm_dirty_tracking_state_t *state,
                                      uvm_page_index_t start_page,
                                      uvm_page_index_t end_page)
{
    UVM_ASSERT(state != NULL);

    if (state->enabled_bitmap == NULL)
        return;

    UVM_ASSERT(start_page <= state->num_pages);
    UVM_ASSERT(end_page <= state->num_pages);
    UVM_ASSERT(start_page <= end_page);

    if (start_page == end_page)
        return;

    bitmap_clear(state->enabled_bitmap, start_page, end_page - start_page);
}

void uvm_dirty_tracking_reset(uvm_dirty_tracking_state_t *state)
{
    UVM_ASSERT(state != NULL);

    if (state->bitmap == NULL)
        return;

    bitmap_zero(state->bitmap, state->num_pages);
}

void uvm_dirty_tracking_reset_range(uvm_dirty_tracking_state_t *state,
                                    uvm_page_index_t start_page,
                                    NvU32 num_pages)
{
    UVM_ASSERT(state != NULL);

    if (state->bitmap == NULL || num_pages == 0)
        return;

    UVM_ASSERT(start_page < state->num_pages);
    UVM_ASSERT((NvU64)start_page + num_pages <= state->num_pages);

    bitmap_clear(state->bitmap, start_page, num_pages);
}

NvU32 uvm_dirty_tracking_count(const uvm_dirty_tracking_state_t *state)
{
    UVM_ASSERT(state != NULL);

    if (state->bitmap == NULL)
        return 0;

    return bitmap_weight(state->bitmap, state->num_pages);
}

NV_STATUS uvm_dirty_tracking_copy_to_user(const uvm_dirty_tracking_state_t *state,
                                          void __user *user_buf,
                                          NvU64 buf_size)
{
    NvU64 bitmap_bytes;

    UVM_ASSERT(state != NULL);

    if (state->bitmap == NULL)
        return NV_ERR_INVALID_STATE;

    if (user_buf == NULL)
        return NV_ERR_INVALID_ARGUMENT;

    bitmap_bytes = BITS_TO_LONGS(state->num_pages) * sizeof(unsigned long);

    if (buf_size < bitmap_bytes)
        return NV_ERR_INVALID_ARGUMENT;

    if (copy_to_user(user_buf, state->bitmap, bitmap_bytes))
        return NV_ERR_OPERATING_SYSTEM;

    return NV_OK;
}

void uvm_dirty_tracking_mark_range(uvm_dirty_tracking_state_t *state,
                                   uvm_page_index_t start_page,
                                   uvm_page_index_t end_page)
{ 
    UVM_ASSERT(state != NULL);

    if (state->bitmap == NULL || state->enabled_bitmap == NULL)
        return;

    UVM_ASSERT(start_page < state->num_pages);
    UVM_ASSERT(end_page <= state->num_pages);
    UVM_ASSERT(start_page < end_page);

    for (; start_page < end_page; ++start_page) {
        if (test_bit(start_page, state->enabled_bitmap))
            set_bit(start_page, state->bitmap);
    }
}

NvBool uvm_dirty_tracking_any_in_range(const uvm_dirty_tracking_state_t *state,
                                       uvm_page_index_t start_page,
                                       uvm_page_index_t end_page)
{
    uvm_page_index_t next_dirty;

    UVM_ASSERT(state != NULL);

    if (state->bitmap == NULL || state->enabled_bitmap == NULL)
        return NV_TRUE;

    UVM_ASSERT(start_page < state->num_pages);
    UVM_ASSERT(end_page <= state->num_pages);
    UVM_ASSERT(start_page < end_page);

    next_dirty = find_next_bit(state->bitmap, end_page, start_page);

    return (next_dirty < end_page) ? NV_TRUE : NV_FALSE;
}

NvBool uvm_dirty_tracking_is_enabled_in_range(const uvm_dirty_tracking_state_t *state,
                                              uvm_page_index_t start_page,
                                              uvm_page_index_t end_page)
{
    uvm_page_index_t next_enabled;

    UVM_ASSERT(state != NULL);

    if (state->enabled_bitmap == NULL)
        return NV_FALSE;

    UVM_ASSERT(start_page <= state->num_pages);
    UVM_ASSERT(end_page <= state->num_pages);
    UVM_ASSERT(start_page <= end_page);

    if (start_page == end_page)
        return NV_FALSE;

    next_enabled = find_next_bit(state->enabled_bitmap, end_page, start_page);
    return (next_enabled < end_page) ? NV_TRUE : NV_FALSE;
}

void uvm_dirty_tracking_get_enabled_mask_in_range(const uvm_dirty_tracking_state_t *state,
                                                  uvm_page_index_t start_page,
                                                  uvm_page_index_t end_page,
                                                  uvm_page_mask_t *out_mask)
{
    uvm_page_index_t page_index;

    UVM_ASSERT(state != NULL);
    UVM_ASSERT(out_mask != NULL);

    bitmap_zero(out_mask->bitmap, PAGES_PER_UVM_VA_BLOCK);

    if (state->enabled_bitmap == NULL)
        return;

    UVM_ASSERT(start_page <= state->num_pages);
    UVM_ASSERT(end_page <= state->num_pages);
    UVM_ASSERT(start_page <= end_page);

    for (page_index = start_page; page_index < end_page; ++page_index) {
        if (test_bit(page_index, state->enabled_bitmap))
            __set_bit(page_index, out_mask->bitmap);
    }
}

NV_STATUS uvm_dirty_tracking_for_each(const uvm_dirty_tracking_state_t *state,
                                      NV_STATUS (*callback)(uvm_page_index_t page_index,
                                                            void *data),
                                      void *data)
{
    uvm_page_index_t page_index;

    UVM_ASSERT(state != NULL);
    UVM_ASSERT(callback != NULL);

    if (state->bitmap == NULL)
        return NV_ERR_INVALID_STATE;

    for_each_set_bit(page_index, state->bitmap, state->num_pages) {
        NV_STATUS status = callback(page_index, data);
        if (status != NV_OK)
            return status;
    }

    return NV_OK;
}
