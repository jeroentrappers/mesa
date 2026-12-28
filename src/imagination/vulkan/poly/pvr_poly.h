/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 */

/*
 * apple-g4p (2026-12-02): geometry shaders and tessellation as compute (src/poly), the NIR side: the driver kernels
 * (pvr_poly.cl) as compute shaders and the poly lowering of a pipeline's VS / TCS / TES / GS into its variants.
 * Compiling them is pvr_arch_pipeline.c's (G4P_POLYCHECK / G4P_POLYPIPE, measurement only so far: M1 of
 * re/GPU-GS-TESS-PLAN.md).
 */

#ifndef PVR_POLY_H
#define PVR_POLY_H

#include "common/pvr_limits.h"
#include "compiler/shader_enums.h"
#include "nir/nir.h"
#include "poly/nir/poly_nir.h"

struct vk_graphics_pipeline_state;

/*
 * The per-draw block of the emulation's system values, in the push constants after the transform feedback block
 * (bytes; the variants of an application shader). The driver kernels take their arguments from push constant 0 on.
 */
#define PVR_POLY_PC_OFFSET PVR_APPLE_POLY_PC_OFFSET
#define PVR_POLY_PC_VERTEX_PARAMS (PVR_POLY_PC_OFFSET + 0)   /* 64-bit poly_vertex_params address */
#define PVR_POLY_PC_GEOMETRY_PARAMS (PVR_POLY_PC_OFFSET + 8) /* 64-bit poly_geometry_params address */
#define PVR_POLY_PC_TESS_PARAMS (PVR_POLY_PC_OFFSET + 16)    /* 64-bit poly_tess_params address */
#define PVR_POLY_PC_RO_SINK (PVR_POLY_PC_OFFSET + 24)        /* 64-bit zero sink */
#define PVR_POLY_PC_STAT_QUERY (PVR_POLY_PC_OFFSET + 32)     /* 64-bit statistics query base */
#define PVR_POLY_PC_TOPOLOGY (PVR_POLY_PC_OFFSET + 40)       /* input topology (mesa_prim) */
#define PVR_POLY_PC_RAST_STREAM (PVR_POLY_PC_OFFSET + 44)
#define PVR_POLY_PC_PROVOKING_LAST (PVR_POLY_PC_OFFSET + 48)
#define PVR_POLY_PC_FIRST_VERTEX (PVR_POLY_PC_OFFSET + 52)
#define PVR_POLY_PC_BASE_INSTANCE (PVR_POLY_PC_OFFSET + 56)
#define PVR_POLY_PC_DRAW_ID (PVR_POLY_PC_OFFSET + 60)
#define PVR_POLY_PC_VBO (PVR_POLY_PC_OFFSET + 64) /* the used bindings in order: 40-bit address, 24-bit stride */
/* apple-g4p (2026-12-02, M4): the framebuffer layer this render draws (layered GS output: the rast VS culls the rest) */
#define PVR_POLY_PC_LAYER (PVR_POLY_PC_VBO + 8 * PVR_MAX_VERTEX_INPUT_BINDINGS)
/* apple-g4p (2026-12-05): the viewport this rast draw draws (a GS writing gl_ViewportIndex: one draw per viewport) */
#define PVR_POLY_PC_VIEWPORT (PVR_POLY_PC_LAYER + 4)
/*
 * the bindings' sizes in bytes, 32 bits each in the PVR_POLY_PC_VBO order (0: nothing bound); the strides there are the
 * draw's (Zink sets them as dynamic state, so the pipeline's are 0)
 */
#define PVR_POLY_PC_VBO_SIZE (PVR_POLY_PC_LAYER + 8)
#define PVR_POLY_PC_END (PVR_POLY_PC_OFFSET + PVR_APPLE_POLY_PC_SIZE)

#define PVR_POLY_MAX_VARIANTS 8

/*
 * apple-g4p (2026-12-02): what the draw path needs from the variants of a geometry pipeline (M3,
 * G4P_POLYGS=1): poly's GS info, the VS's output mask (poly_vertex_params.outputs), the rasterised vertex stage's
 * gl_PrimitiveID slot and the vertex buffer bindings the VS as compute reads (binding -> PVR_POLY_PC_VBO slot + 1)
 */
/*
 * apple-g4p (2026-12-19): the GS's atomic results, gs-main -> rast VS (pvr_poly_pass_atomic_results), placed after
 * poly_geometry_params in its allocation: @slots: 32-bit slots, @count of them, @per_invocation per GS invocation
 * (input primitive x instance)
 */
struct pvr_poly_atomic_results {
   uint64_t slots;
   uint32_t count;
   uint32_t per_invocation;
};
#define PVR_POLY_ATOMIC_RESULTS_OFFSET ALIGN_POT(sizeof(struct poly_geometry_params), 8)

struct pvr_poly_build_info {
   struct poly_gs_info gs;
   bool has_gs;
   unsigned gs_atomic_results; /* slots per GS invocation for its atomics' results (0: none) */
   bool gs_main_empty; /* the GS main program does nothing (static topology, no side effects): not dispatched */
   uint64_t vs_outputs;
   gl_varying_slot prim_id_slot; /* VARYING_SLOT_MAX: the rast VS does not write gl_PrimitiveID */
   uint8_t vbo_slot[PVR_MAX_VERTEX_INPUT_BINDINGS];
   unsigned vbo_slots;
   unsigned rast_outputs_unmatched; /* rast VS outputs without a plain GS output variable (given vec4 ones) */
   bool rast_layered; /* the rast VS writes gl_Layer: it culls primitives of layers other than PVR_POLY_PC_LAYER */
   bool rast_viewport; /* the rast VS wrote gl_ViewportIndex: it culls primitives of viewports other than PVR_POLY_PC_VIEWPORT */
   /*
    * apple-g4p (2026-12-03): transform feedback from the GS (written by the rast VS from poly_geometry_params
    * xfb_base / xfb_verts): stream 0's primitives per input primitive when known at compile time (-1: not), the
    * output primitive's vertices, the buffers written and their strides
    */
   int xfb_static_prims;
   bool xfb_stream0; /* the GS emits to stream 0 only */
   unsigned xfb_vpp;
   unsigned xfb_buffers;
   unsigned xfb_stride[4];
   /*
    * apple-g4p (2026-12-04, M6): tessellation (VS + TCS + TES, no GS): the TCS output layout poly_tess_params takes
    * and the tessellator's mode (from the TES, else the TCS: Vulkan allows either)
    */
   bool has_tess;
   unsigned tcs_out_patch_size;
   unsigned tcs_stride_B;
   unsigned tcs_patch_constants;
   uint64_t tcs_per_vertex_outputs;
   unsigned tess_primitive; /* enum tess_primitive_mode */
   unsigned tess_spacing;   /* enum gl_tess_spacing */
   bool tess_ccw, tess_points;
   /*
    * apple-g4p (2026-12-04, M6): tessellation and a GS: the TES runs as compute (tes-compute) before the GS, per index
    * of the tessellator's draw; its output mask lays the GS's input buffer out (poly_vertex_params.outputs)
    */
   bool tess_gs;
   uint64_t tes_outputs;
};

struct pvr_poly_variant {
   const char *kind; /* vs-compute, tes-compute, tcs, tes-vs, gs-main, gs-count, gs-pre, gs-rast-vs */
   nir_shader *nir;  /* a compute or a vertex shader for pco */
};

void pvr_poly_lower_memory(nir_shader *nir);
unsigned pvr_poly_kernel_count(void);
const char *pvr_poly_kernel_name(unsigned index);

/*
 * apple-g4p (2026-12-02): what a dispatch of a driver kernel provides: push constants from 0 (push_B bytes); a
 * kernel with private arrays in memory (tess_tri / tess_quad) takes the 64-bit address of a global buffer of
 * scratch_B bytes per workgroup (the grid's x dimension) at push constant scratch_pc, not crossing a 4 GiB boundary
 */
struct pvr_poly_kernel_info {
   unsigned push_B;
   unsigned scratch_B; /* 0: no scratch */
   unsigned scratch_pc;
   unsigned group_base_pc; /* the workgroup ID base's push constant (the layout's last word) */
};

/*
 * apple-g4p (2026-12-04): a tessellator kernel specialised for one pass (poly_tess_mode), partitioning and points
 * mode: the kernel's reads of those poly_tess_params fields become constants (pvr_poly_specialise), which prunes the
 * code of the other variants and its register pressure. !on: the generic kernel (fields read at run time).
 */
struct pvr_poly_kernel_spec {
   bool on;
   uint8_t mode;         /* enum poly_tess_mode */
   uint8_t partitioning; /* enum poly_tess_partitioning */
   uint8_t points;
};

#define PVR_POLY_KERNEL_SPECS 13 /* generic + 2 modes x 3 partitionings x points */

static inline unsigned pvr_poly_kernel_spec_index(const struct pvr_poly_kernel_spec *s)
{
   return s && s->on ? 1 + s->mode * 6 + s->partitioning * 2 + !!s->points : 0;
}

nir_shader *pvr_poly_build_kernel(unsigned index, const struct pvr_poly_kernel_spec *spec, const char **name,
                                  struct pvr_poly_kernel_info *info);

gl_varying_slot pvr_poly_primitive_id_slot(uint64_t outputs_written);
void pvr_poly_lower_fs_primitive_id(nir_shader *fs, gl_varying_slot slot);
nir_shader *pvr_poly_vs_primid_gs(nir_shader *vs, nir_shader *fs, enum mesa_prim prim);
gl_varying_slot pvr_poly_link_fs_layer(nir_shader *rast, nir_shader *fs);

/*
 * apple-g4p (2026-12-05): set (per thread) while a tessellation pipeline is compiled again after its TES as the rast
 * VS was refused: the TES runs as compute (it spills to memory) behind the passthrough GS
 */
extern __thread bool pvr_poly_force_tes_passthrough;

unsigned pvr_poly_build_variants(nir_shader *stages[MESA_SHADER_STAGES],
                                 const struct vk_graphics_pipeline_state *state,
                                 struct pvr_poly_variant out[PVR_POLY_MAX_VARIANTS],
                                 struct pvr_poly_build_info *info);

#endif /* PVR_POLY_H */
