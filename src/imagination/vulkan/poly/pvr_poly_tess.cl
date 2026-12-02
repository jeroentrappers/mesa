/*
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2023 Valve Corporation
 * Copyright 2026 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

/*
 * apple-g4p (2026-12-02): the triangle / quad tessellators (after src/asahi/libagx/tessellator.cl). Not part of
 * pvr_poly.cl: vtn_bindgen2 always turns private arrays into variables (nir_lower_scratch_to_var) and the
 * tessellator's CHWTessellator state, indexed dynamically, became if / else trees of tens of MB. This file is
 * embedded as SPIR-V (pvr_poly_tess_spv.h) and turned into NIR at run time by pvr_poly.c, which keeps the private
 * arrays in memory: per-invocation scratch in a global buffer the dispatch provides (pvr_poly_kernel_info).
 *
 * One patch per workgroup of one invocation, as pvr_poly_tess_isoline.
 */

#include "compiler/libcl/libcl_vk.h"

#define printf(...) ((void)0)
#define abort() ((void)0)

#include "poly/geometry.h"
#include "poly/tessellator.h"
#include "poly/cl/tessellator.h"

void
pvr_poly_tess_tri(constant struct poly_tess_params *p, uint32_t mode__2)
{
   poly_tess_tri_process(p, cl_group_id.x, mode__2);
}

void
pvr_poly_tess_quad(constant struct poly_tess_params *p, uint32_t mode__2)
{
   poly_tess_quad_process(p, cl_group_id.x, mode__2);
}
