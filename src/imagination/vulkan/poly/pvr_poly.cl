/*
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2023 Valve Corporation
 * Copyright 2026 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

/*
 * apple-g4p (2026-12-02): the driver kernels of geometry shader / tessellation emulation (src/poly), after
 * src/asahi/libagx/{geometry,tessellation,tessellator}.cl and src/panfrost/libpan/geometry.cl. They are plain
 * functions, not kernels: vtn_bindgen2 turns each into a NIR builder helper (pvr_poly_cl.h, as pco's usclib) and
 * pvr_poly.c wraps every one in a compute shader whose arguments are push constants, compiled at run time through
 * pco (so the A8 encoder's refusal / retry path applies; build-time precompiles are Rogue encodings).
 *
 * Every kernel runs one invocation per workgroup: the A8 has subgroups of one invocation (pco_nir.c
 * apple_lower_subgroups1), so poly's 32-lane workgroup scan (poly_work_group_scan_inclusive_add) does not apply: the
 * prefix sums below are serial loops.
 *
 * poly's heap allocator reports an overflow with printf + abort: pco has neither, so both are dropped here (the
 * allocation then runs past the heap; the driver sizes the heap, M5); shader asserts too (-DNDEBUG, meson.build).
 */

#include "compiler/libcl/libcl_vk.h"

#define printf(...) ((void)0)
#define abort() ((void)0)

#include "poly/cl/restart.h"
#include "poly/geometry.h"
#include "poly/prim.h"
#include "poly/tessellator.h"
#include "poly/cl/tessellator.h"

/* one invocation */
void
pvr_poly_gs_setup_indirect(global struct poly_vertex_params *vp /* output */,
                           global struct poly_geometry_params *gp /* output */,
                           global struct poly_heap *heap,
                           uint64_t index_buffer,
                           uint32_t index_size_B /* 0 if no index buffer */,
                           uint32_t index_buffer_range_el,
                           constant uint *draw,
                           uint64_t vs_outputs /* Vertex (TES) output mask */,
                           uint32_t prim /* Input primitive type, mesa_prim */,
                           uint32_t is_prefix_summing,
                           uint32_t max_indices,
                           uint32_t shape /* poly_gs_shape */)
{
   poly_gs_setup_indirect(index_buffer, draw, vp, gp, heap, vs_outputs,
                          index_size_B, index_buffer_range_el, prim,
                          is_prefix_summing, max_indices, shape);
}

/* one invocation (the workgroup paths of poly_unroll_geometry fold away) */
void
pvr_poly_unroll_restart(global uint32_t *out_draw,
                        global struct poly_heap *heap,
                        constant uint *in_draw,
                        uint64_t index_buffer,
                        uint32_t index_buffer_range_el,
                        uint32_t index_size_log2,
                        uint32_t restart_index,
                        uint32_t flatshade_first,
                        uint32_t mode__11)
{
   const uint32_t index_size_B = 1 << index_size_log2;
   const enum mesa_prim mode = poly_uncompact_prim(mode__11);

   poly_unroll_restart(out_draw, heap, in_draw, index_buffer,
                       index_buffer_range_el, index_size_B, restart_index,
                       flatshade_first, mode, NULL);
}

/* one invocation */
void
pvr_poly_increment_ia(global uint32_t *ia_vertices,
                      global uint32_t *ia_primitives,
                      global uint32_t *vs_invocations,
                      global uint32_t *c_prims,
                      global uint32_t *c_invs,
                      constant uint32_t *draw,
                      uint32_t prim,
                      uint32_t verts_per_patch)
{
   poly_increment_ia(ia_vertices, ia_primitives, vs_invocations, c_prims,
                     c_invs, draw, prim, verts_per_patch);
}

/* inclusive prefix sum of one count word over all input primitives, serially (workgroup = the word) */
void
pvr_poly_prefix_sum_geom(constant struct poly_geometry_params *p)
{
   global uint *buffer = p->count_buffer;
   const uint words = p->count_buffer_stride / 4;
   const uint word = cl_group_id.x;
   uint count = 0;

   for (uint i = 0; i < p->input_primitives; ++i) {
      global uint *ptr = &buffer[(i * words) + word];
      count += *ptr;
      *ptr = count;
   }
}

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

/* one invocation: the heap allocations and grids of an indirect tessellated draw (libagx_tess_setup_indirect) */
void
pvr_poly_tess_setup_indirect(global struct poly_tess_params *p,
                             global uint32_t *grids /* output: VS then TCS then tess */,
                             global struct poly_vertex_params *vp /* output */,
                             global uint32_t *indirect,
                             uint64_t in_index_buffer,
                             uint32_t in_index_buffer_range_el,
                             uint32_t in_index_size_B,
                             uint64_t vertex_outputs /* bitfield */,
                             global uint32_t *tcs_statistic)
{
   uint count = indirect[0], instance_count = indirect[1];
   unsigned in_patches = count / p->input_patch_size;

   /* TCS invocation counter increments once per-patch */
   if (tcs_statistic) {
      *tcs_statistic += in_patches;
   }

   unsigned unrolled_patches = in_patches * instance_count;

   uint32_t alloc = 0;
   uint32_t tcs_out_offs = alloc;
   alloc += unrolled_patches * p->tcs_stride_el * 4;

   uint32_t patch_coord_offs = alloc;
   alloc += unrolled_patches * 4;

   uint32_t count_offs = alloc;
   alloc += unrolled_patches * sizeof(uint32_t);

   uint vb_offs = alloc;
   uint vb_size = poly_tcs_in_size(count * instance_count, vertex_outputs);
   alloc += vb_size;

   /* Allocate all patch calculations in one go */
   global uchar *blob = poly_heap_alloc(p->heap, alloc, 16);

   p->tcs_buffer = (global float *)(blob + tcs_out_offs);
   p->patches_per_instance = in_patches;
   p->coord_allocs = (global uint *)(blob + patch_coord_offs);
   p->nr_patches = unrolled_patches;

   vp->output_buffer = (uintptr_t)(blob + vb_offs);
   vp->outputs = vertex_outputs;
   p->counts = (global uint32_t *)(blob + count_offs);
   vp->verts_per_instance = count;

   if (in_index_size_B) {
      vp->index_buffer =
         poly_index_buffer(in_index_buffer, in_index_buffer_range_el,
                           indirect[2], in_index_size_B,
                           nir_load_ro_sink_address_poly());

      vp->index_buffer_range_el =
         poly_index_buffer_range_el(in_index_buffer_range_el, indirect[2]);
   }

   /* VS grid (workgroups of one invocation) */
   grids[0] = count;
   grids[1] = instance_count;
   grids[2] = 1;

   /* TCS grid: one workgroup of output_patch_size invocations per patch */
   grids[3] = in_patches;
   grids[4] = instance_count;
   grids[5] = 1;

   /* tessellator grid: one invocation per patch */
   grids[6] = unrolled_patches;
   grids[7] = 1;
   grids[8] = 1;
}

/* the tessellator, one patch per workgroup of one invocation */
void
pvr_poly_tess_isoline(constant struct poly_tess_params *p, uint32_t mode__2)
{
   poly_tess_isoline_process(p, cl_group_id.x, mode__2);
}

/* pvr_poly_tess_tri / pvr_poly_tess_quad: pvr_poly_tess.cl (their private arrays stay in memory) */
