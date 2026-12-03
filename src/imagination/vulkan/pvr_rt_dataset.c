/*
 * Copyright © 2023 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>

#include "pvr_rt_dataset.h"

#include "pvr_bo.h"
#include "pvr_device.h"
#include "pvr_free_list.h"
#include "util/log.h"

static void pvr_rt_rgn_headers_data_fini(struct pvr_rt_dataset *rt_dataset)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(rt_dataset->rt_datas); i++)
      rt_dataset->rt_datas[i].rgn_headers_dev_addr = PVR_DEV_ADDR_INVALID;

   pvr_bo_free(rt_dataset->device, rt_dataset->rgn_headers_bo);
   rt_dataset->rgn_headers_bo = NULL;
}

void pvr_rt_mlist_data_fini(struct pvr_rt_dataset *rt_dataset)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(rt_dataset->rt_datas); i++)
      rt_dataset->rt_datas[i].mlist_dev_addr = PVR_DEV_ADDR_INVALID;

   pvr_bo_free(rt_dataset->device, rt_dataset->mlist_bo);
   rt_dataset->mlist_bo = NULL;
}

void pvr_rt_mta_data_fini(struct pvr_rt_dataset *rt_dataset)
{
   if (rt_dataset->mta_bo == NULL)
      return;

   for (uint32_t i = 0; i < ARRAY_SIZE(rt_dataset->rt_datas); i++)
      rt_dataset->rt_datas[i].mta_dev_addr = PVR_DEV_ADDR_INVALID;

   pvr_bo_free(rt_dataset->device, rt_dataset->mta_bo);
   rt_dataset->mta_bo = NULL;
}

void pvr_rt_datas_fini(struct pvr_rt_dataset *rt_dataset)
{
   pvr_rt_rgn_headers_data_fini(rt_dataset);
   pvr_rt_mlist_data_fini(rt_dataset);
   pvr_rt_mta_data_fini(rt_dataset);
}

void pvr_rt_tpc_data_fini(struct pvr_rt_dataset *rt_dataset)
{
   pvr_bo_free(rt_dataset->device, rt_dataset->tpc_bo);
   rt_dataset->tpc_bo = NULL;
}

void pvr_rt_vheap_rtc_data_fini(struct pvr_rt_dataset *rt_dataset)
{
   rt_dataset->rtc_dev_addr = PVR_DEV_ADDR_INVALID;

   pvr_bo_free(rt_dataset->device, rt_dataset->vheap_rtc_bo);
   rt_dataset->vheap_rtc_bo = NULL;
}

void pvr_render_target_dataset_destroy(struct pvr_rt_dataset *rt_dataset)
{
   struct pvr_device *device = rt_dataset->device;

   device->ws->ops->render_target_dataset_destroy(rt_dataset->ws_rt_dataset);

   pvr_rt_datas_fini(rt_dataset);
   pvr_rt_tpc_data_fini(rt_dataset);
   pvr_rt_vheap_rtc_data_fini(rt_dataset);

   pvr_free_list_destroy(rt_dataset->local_free_list);

   vk_free(&device->vk.alloc, rt_dataset);
}

/*
 * apple-g4p (2026-12-03): every dynamic render (vkCmdBeginRendering: all of Zink's renders, vk_meta's transfer
 * renders) makes a render state of its own, and its first job makes a render target dataset: 6 BO allocations and VM
 * binds (local free list, RTC / vheap, TPC, region headers, MTA, MList), freed with the command buffer. A dataset
 * only depends on the device and (width, height, samples, layers) (a framebuffer reuses its own for every render), so
 * freed ones wait here for the next render of that size. Ownership stays with the render state (its command buffer)
 * until that is reset / freed; a dataset in the pool belongs to no command buffer, so nothing can be in flight with
 * it. At most 4 a size, 16 and 8 MB in all (Orchard's A8 bound); the rest are destroyed. G4P_NORTCACHE=1: no pool (destroyed at once, as before).
 * G4P_RTCACHE_LOG=1: hits / misses logged.
 */
#define PVR_RT_POOL_PER_KEY 4
#define PVR_RT_POOL_BYTES (8ull << 20) /* as Orchard's A8 bound (mesa-orchard pvr_rt_dataset.c, MIT) */

/* the memory a dataset holds (its BOs) */
static uint64_t pvr_rt_bytes(const struct pvr_rt_dataset *rt)
{
   const struct pvr_bo *bos[] = { rt->vheap_rtc_bo, rt->tpc_bo, rt->rgn_headers_bo, rt->mlist_bo, rt->mta_bo,
                                  rt->local_free_list ? rt->local_free_list->bo : NULL };
   uint64_t bytes = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(bos); i++)
      bytes += bos[i] ? bos[i]->bo->size : 0;
   return bytes;
}

static bool pvr_rt_pool_on(const struct pvr_device *device)
{
   static int on = -1;
   if (on < 0)
      on = getenv("G4P_NORTCACHE") == NULL;
   return on && device->ws->features.apple_usc;
}

static bool pvr_rt_pool_log(void)
{
   static int on = -1;
   if (on < 0)
      on = getenv("G4P_RTCACHE_LOG") != NULL;
   return on;
}

static bool pvr_rt_same(const struct pvr_rt_dataset *rt, uint32_t width, uint32_t height, uint32_t samples,
                        uint32_t layers)
{
   return rt->width == width && rt->height == height && rt->samples == samples && rt->layers == layers;
}

void pvr_rt_pool_init(struct pvr_device *device)
{
   simple_mtx_init(&device->rt_pool_mutex, mtx_plain);
   device->rt_pool_n = 0;
}

void pvr_rt_pool_finish(struct pvr_device *device)
{
   while (device->rt_pool_n)
      pvr_render_target_dataset_destroy(device->rt_pool[--device->rt_pool_n]);
   simple_mtx_destroy(&device->rt_pool_mutex);
}

static unsigned pvr_rt_pool_hits, pvr_rt_pool_misses;

struct pvr_rt_dataset *pvr_rt_pool_get(struct pvr_device *device, uint32_t width, uint32_t height, uint32_t samples,
                                       uint32_t layers)
{
   struct pvr_rt_dataset *hit = NULL;

   if (!pvr_rt_pool_on(device))
      return NULL;
   simple_mtx_lock(&device->rt_pool_mutex);
   for (unsigned i = 0; i < device->rt_pool_n; i++) {
      if (pvr_rt_same(device->rt_pool[i], width, height, samples, layers)) {
         hit = device->rt_pool[i];
         device->rt_pool[i] = device->rt_pool[--device->rt_pool_n];
         break;
      }
   }
   if (hit)
      pvr_rt_pool_hits++;
   else
      pvr_rt_pool_misses++;
   if (pvr_rt_pool_log())
      mesa_loge("g4p rtcache: %s %ux%u x%u, %u layer(s) (%u hits, %u misses, %u pooled)", hit ? "hit" : "miss", width,
                height, samples, layers, pvr_rt_pool_hits, pvr_rt_pool_misses, device->rt_pool_n);
   simple_mtx_unlock(&device->rt_pool_mutex);
   return hit;
}

void pvr_rt_pool_put(struct pvr_rt_dataset *rt_dataset)
{
   struct pvr_device *device = rt_dataset->device;

   if (pvr_rt_pool_on(device)) {
      simple_mtx_lock(&device->rt_pool_mutex);
      unsigned same = 0;
      uint64_t bytes = pvr_rt_bytes(rt_dataset);
      for (unsigned i = 0; i < device->rt_pool_n; i++) {
         same += pvr_rt_same(device->rt_pool[i], rt_dataset->width, rt_dataset->height, rt_dataset->samples,
                             rt_dataset->layers);
         bytes += pvr_rt_bytes(device->rt_pool[i]);
      }
      if (same < PVR_RT_POOL_PER_KEY && device->rt_pool_n < ARRAY_SIZE(device->rt_pool) && bytes <= PVR_RT_POOL_BYTES) {
         device->rt_pool[device->rt_pool_n++] = rt_dataset;
         simple_mtx_unlock(&device->rt_pool_mutex);
         return;
      }
      simple_mtx_unlock(&device->rt_pool_mutex);
   }
   pvr_render_target_dataset_destroy(rt_dataset);
}
