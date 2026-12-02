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

struct vk_graphics_pipeline_state;

/*
 * The per-draw block of the emulation's system values, in the push constants after the transform feedback block
 * (bytes; the variants of an application shader). The driver kernels take their arguments from push constant 0 on.
 */
#define PVR_POLY_PC_OFFSET (PVR_APPLE_XFB_OFFSET + PVR_APPLE_XFB_SIZE)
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
#define PVR_POLY_PC_VBO (PVR_POLY_PC_OFFSET + 64) /* 64-bit vertex buffer addresses, the used bindings in order */

#define PVR_POLY_MAX_VARIANTS 8

struct pvr_poly_variant {
   const char *kind; /* vs-compute, tes-compute, tcs, tes-vs, gs-main, gs-count, gs-pre, gs-rast-vs */
   nir_shader *nir;  /* a compute or a vertex shader for pco */
};

void pvr_poly_lower_memory(nir_shader *nir);
unsigned pvr_poly_kernel_count(void);
nir_shader *pvr_poly_build_kernel(unsigned index, const char **name);

gl_varying_slot pvr_poly_primitive_id_slot(uint64_t outputs_written);
void pvr_poly_lower_fs_primitive_id(nir_shader *fs, gl_varying_slot slot);

unsigned pvr_poly_build_variants(nir_shader *stages[MESA_SHADER_STAGES],
                                 const struct vk_graphics_pipeline_state *state,
                                 struct pvr_poly_variant out[PVR_POLY_MAX_VARIANTS]);

#endif /* PVR_POLY_H */
