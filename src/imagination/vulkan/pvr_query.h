/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_QUERY_H
#define PVR_QUERY_H

#include "vk_object.h"

#include "pvr_common.h"

struct pvr_device;

struct pvr_query_pool {
   struct vk_object_base base;

   /* Stride of result_buffer to get to the start of the results for the next
    * Phantom.
    */
   uint32_t result_stride;

   VkQueryType query_type;
   uint32_t query_count;
   uint32_t query_report_count;

   /* Bytes between consecutive queries' results in result_buffer. */
   uint32_t result_elem_stride;

   struct pvr_suballoc_bo *result_buffer;
   struct pvr_suballoc_bo *availability_buffer;
};

/*
 * apple-g4p (2026-12-23): what a tessellated draw captured / generated, counted when its fixup runs at submission (the
 * tessellator's count is the GPU's). Linked in recording order: @prev all of the command buffer's (a query sums the
 * records between its begin and end), @prev_xfb those of one transform feedback session (@written: bytes per buffer by
 * this draw and the session's earlier records). Rewritten by every submission, nothing accumulates.
 */
struct pvr_apple_xfb_rec {
   const struct pvr_apple_xfb_rec *prev, *prev_xfb;
   uint64_t written[4];
   /*
    * the start of a session that resumes: @written continues from these byte counts (CPU views: a counter buffer another
    * command buffer wrote, or an earlier record of this one), read at submission; NULL: from 0
    */
   const uint32_t *resume[4];
   uint64_t prims, needed, gen;
   const uint32_t *gen_src; /* a draw without a fixup: the tessellator's index count (CPU view), / @gen_vpp */
   uint32_t gen_vpp;
   /*
    * 2026-12-24: a geometry shader draw whose output is only known on the GPU: its index buffer (CPU view), strips
    * ended by 0xffffffff, @gen_vpp vertices per primitive
    */
   const uint32_t *gen_idx;
   uint32_t gen_idx_count;
   bool gen_list; /* lists, not strips */
};

/* the bytes a session captured into buffer @b up to and with @r (NULL: none) */
static inline uint64_t pvr_apple_xfb_rec_bytes(const struct pvr_apple_xfb_rec *r, unsigned b)
{
   return r ? r->written[b] + (r->resume[b] ? *(volatile const uint32_t *)r->resume[b] : 0) : 0;
}

struct pvr_query_info {
   enum pvr_query_type type;

   struct {
      bool is_dynamic_render : 1;
      bool is_suspend : 1;
   };

   union {
      struct {
         uint32_t num_query_indices;
         struct pvr_suballoc_bo *index_bo;
         uint32_t num_queries;
         struct pvr_suballoc_bo *availability_bo;
      } availability_write;

      struct {
         VkQueryPool query_pool;
         uint32_t first_query;
         uint32_t query_count;
      } reset_query_pool;

      struct {
         VkQueryPool query_pool;
         uint32_t query;
         uint32_t value;  /* the first report: primitives written (stream query) / generated */
         uint32_t value2; /* the second (stream queries): primitives needed */
         /* plus the tessellated draws' records after @rec_start up to @rec_end, @gen: their primitives generated */
         const struct pvr_apple_xfb_rec *rec_start, *rec_end;
         bool gen;
      } apple_xfb_result;

      struct {
         VkQueryPool query_pool;
         uint32_t first_query;
         uint32_t query_count;
         VkBuffer dst_buffer;
         VkDeviceSize dst_offset;
         VkDeviceSize stride;
         VkQueryResultFlags flags;
      } copy_query_results;
   };
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_query_pool,
                               base,
                               VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)

struct pvr_device;
/* apple-g4p (9.69): a query program's work on the CPU (the precompiled query shaders are Rogue code) */
void pvr_apple_cpu_query(struct pvr_device *device, const struct pvr_query_info *info);

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(device_create_compute_query_programs)(
   struct pvr_device *device);

#   define pvr_arch_device_create_compute_query_programs \
      PVR_PER_ARCH(device_create_compute_query_programs)

void PVR_PER_ARCH(device_destroy_compute_query_programs)(
   struct pvr_device *device);

#   define pvr_arch_device_destroy_compute_query_programs \
      PVR_PER_ARCH(device_destroy_compute_query_programs)

#endif

#endif /* PVR_QUERY_H*/
