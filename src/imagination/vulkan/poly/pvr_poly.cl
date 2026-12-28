/*
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2023 Valve Corporation
 * Copyright 2026 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

/*
 * apple-g4p (2026-12-02): the driver kernels of the tessellation emulation (src/poly), after
 * src/asahi/libagx/{geometry,tessellation,tessellator}.cl and src/panfrost/libpan/geometry.cl. They are plain
 * functions, not kernels: vtn_bindgen2 turns each into a NIR builder helper (pvr_poly_cl.h, as pco's usclib) and
 * pvr_poly.c wraps every one in a compute shader whose arguments are push constants, compiled at run time through
 * pco (so the A8 encoder's refusal / retry path applies; build-time precompiles are Rogue encodings).
 *
 * Every kernel runs one invocation per workgroup: the A8 has subgroups of one invocation (pco_nir.c
 * apple_lower_subgroups1), so poly's 32-lane workgroup scan (poly_work_group_scan_inclusive_add) does not apply: the
 * prefix sum below is a serial loop.
 *
 * poly's heap allocator reports an overflow with printf + abort: pco has neither, so both are dropped here (the
 * allocation then runs past the heap; the driver sizes the heap, M5); shader asserts too (-DNDEBUG, meson.build).
 */

#include "compiler/libcl/libcl_vk.h"

#define printf(...) ((void)0)
#define abort() ((void)0)

#include "poly/geometry.h"
#include "poly/tessellator.h"
#include "poly/cl/tessellator.h"

/* inclusive prefix sum of the per-patch index counts, serially, then the index buffer and the draw (libagx) */
void
pvr_poly_prefix_sum_tess(global struct poly_tess_params *p,
                         global uint *c_prims,
                         global uint *c_invs,
                         uint32_t increment_stats__2)
{
   uint total = 0;

   for (uint i = 0; i < p->nr_patches; ++i) {
      total += p->counts[i];
      p->counts[i] = total;
   }

   /*
    * apple-g4p (2026-12-05): the heap is the command buffer's, shared by its tessellated draws. A draw whose indices
    * and domain points might not fit is culled: every patch's first tessellation factor 0 (the writing pass then
    * draws nothing for it and allocates nothing), no indices. A patch of c indices has at most c + 4 points (8 bytes
    * each); every allocation over-allocates its 16-byte alignment.
    */
   uint64_t need_B = (uint64_t)total * 12 + 16 + (uint64_t)p->nr_patches * 48;
   if ((uint64_t)p->heap->bottom + need_B > p->heap->size) {
      /* the word after the poly_heap: the driver reports it (pvr_arch_apple_tess_heap_check()) */
      *(global uint32_t *)(p->heap + 1) = (uint32_t)min((p->heap->bottom + need_B) >> 10, (uint64_t)UINT32_MAX);
      for (uint i = 0; i < p->nr_patches; ++i) {
         p->tcs_buffer[i * p->tcs_stride_el] = 0.0f;
         p->counts[i] = 0;
      }
      total = 0;
   }

   /* Allocate 4-byte indices */
   uint32_t elsize_B = sizeof(uint32_t);
   uint32_t size_B = total * elsize_B;
   uint alloc_B = poly_heap_alloc_offs(p->heap, size_B, 16);
   p->index_buffer = (global uint32_t *)(((uintptr_t)p->heap->base) + alloc_B);

   /* ...and now we can generate the API indexed draw */
   global uint32_t *desc = p->out_draws;

   desc[0] = total;              /* count */
   desc[1] = 1;                  /* instance_count */
   desc[2] = alloc_B / elsize_B; /* start */
   desc[3] = 0;                  /* index_bias */
   desc[4] = 0;                  /* start_instance */

   if (increment_stats__2) {
      uint prims = p->points_mode ? total
                   : p->isolines  ? (total / 2)
                                  : (total / 3);

      poly_increment_counters(c_prims, c_invs, NULL, prims);
   }
}

/* the tessellator, one patch per workgroup of one invocation */
void
pvr_poly_tess_isoline(constant struct poly_tess_params *p, uint32_t mode__2)
{
   poly_tess_isoline_process(p, cl_group_id.x, mode__2);
}

/* pvr_poly_tess_tri / pvr_poly_tess_quad: pvr_poly_tess.cl (their private arrays stay in memory) */
