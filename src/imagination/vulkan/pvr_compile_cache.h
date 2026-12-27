/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_COMPILE_CACHE_H
#define PVR_COMPILE_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "util/list.h"
#include "util/mesa-blake3.h"
#include "util/simple_mtx.h"

struct hash_table;
struct pvr_device;
struct vk_pipeline_cache;

/**
 * Compiled pipelines by the hash of everything their compilation reads: a bounded number of bytes in memory for the
 * whole device, behind it the application's VkPipelineCache or, without one, the disk cache.
 */
struct pvr_compile_cache {
   simple_mtx_t mtx;
   struct hash_table *table;
   struct list_head lru; /* least recently used first */
   size_t size, max_size;
   unsigned hits, misses;

   /** The compiler switches of the environment and the device features. */
   blake3_hash device_hash;
};

void pvr_compile_cache_init(struct pvr_device *device);
void pvr_compile_cache_finish(struct pvr_device *device);

/** A copy of the entry's data (free() it), NULL if there is none. */
void *pvr_compile_cache_lookup(struct pvr_device *device,
                               struct vk_pipeline_cache *cache,
                               const blake3_hash key,
                               size_t *size_out);

void pvr_compile_cache_add(struct pvr_device *device,
                           struct vk_pipeline_cache *cache,
                           const blake3_hash key,
                           const void *data,
                           size_t size);

#endif /* PVR_COMPILE_CACHE_H */
