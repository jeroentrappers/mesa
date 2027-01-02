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

#ifndef PVR_PIPELINE_H
#define PVR_PIPELINE_H

#include "vk_object.h"
#include "vk_graphics_state.h"

#include "pvr_common.h"
#include "pvr_csb.h"
#include "pvr_g4p_meta.h"
#include "pvr_pds.h"
#include "util/shader_stats.h"

struct pvr_suballoc_bo;

struct pvr_pipeline_stage_state {
   uint32_t pds_temps_count;
};

struct pvr_compute_shader_state {
   /* Pointer to a buffer object that contains the shader binary. */
   struct pvr_suballoc_bo *shader_bo;
};

struct pvr_pds_attrib_program {
   struct pvr_pds_info info;
   /* The uploaded PDS program stored here only contains the code segment,
    * meaning the data size will be 0, unlike the data size stored in the
    * 'info' member above.
    */
   struct pvr_pds_upload program;
};

struct pvr_stage_allocation_descriptor_state {
   struct pvr_pds_upload pds_code;
   /* Since we upload the code segment separately from the data segment
    * pds_code->data_size might be 0 whilst
    * pds_info->data_size_in_dwords might be >0 in the case of this struct
    * referring to the code upload.
    */
   struct pvr_pds_info pds_info;

   /* Already setup compile time static consts. */
   struct pvr_suballoc_bo *static_consts;
};

struct pvr_vertex_shader_state {
   /* Pointer to a buffer object that contains the shader binary. */
   struct pvr_suballoc_bo *shader_bo;

   struct pvr_pds_attrib_program
      pds_attrib_programs[PVR_PDS_VERTEX_ATTRIB_PROGRAM_COUNT];

   struct pvr_pipeline_stage_state stage_state;
   /* FIXME: Move this into stage_state? */
   struct pvr_stage_allocation_descriptor_state descriptor_state;
};

struct pvr_fragment_shader_state {
   /* Pointer to a buffer object that contains the shader binary. */
   struct pvr_suballoc_bo *shader_bo;

   struct pvr_pipeline_stage_state stage_state;
   /* FIXME: Move this into stage_state? */
   struct pvr_stage_allocation_descriptor_state descriptor_state;
   enum ROGUE_TA_PASSTYPE pass_type;

   struct pvr_pds_coeff_loading_program pds_coeff_program;
   uint32_t *pds_coeff_program_buffer;

   struct pvr_pds_kickusc_program pds_fragment_program;
   uint32_t *pds_fragment_program_buffer;

   bool is_passthrough;
};

struct pvr_xfb_varying {
   uint32_t register_start;
   uint32_t register_count;
   uint32_t xfb_buffer;
   uint32_t xfb_offset;
   uint32_t xfb_stride;
};

struct pvr_xfb_shader_state {
   uint32_t varying_count;
   struct pvr_xfb_varying *varyings;
   uint32_t buffer_strides[PVR_XFB_MAX_BUFFERS];

   uint32_t buffer_group_count;
   uint32_t group_varying_count[PVR_XFB_MAX_BUFFERS];

   struct pvr_suballoc_bo *counter_buffer_offsets;

   struct pvr_suballoc_bo *indirect_byte_count;
};

struct pvr_pipeline {
   struct vk_object_base base;
   enum pvr_pipeline_type type;
   struct vk_pipeline_layout *layout;
   VkPipelineCreateFlags2KHR pipeline_flags;
};

struct pvr_compute_pipeline {
   struct pvr_pipeline base;

   pco_data cs_data;

   struct pvr_compute_shader_state shader_state;
   struct pvr_stage_allocation_descriptor_state descriptor_state;

   /* Debug Info */
   struct pvr_stats *cs_stats;
   const char *cs_nir_str;

   /*
    * apple-g4p (2026-12-24): a shader cut at its workgroup barriers (pvr_apple_cs_phase in pvr_arch_pipeline.c): this
    * pipeline runs the part up to the first one, the next ones the parts after it, one dispatch each; NULL: none
    */
   struct pvr_compute_pipeline *apple_next;
};

/*
 * apple-g4p (2026-12-02, M3 of re/GPU-GS-TESS-PLAN.md): a geometry pipeline run through poly's compute emulation
 * (G4P_POLYGS=1): the VS as compute and the GS main program, dispatched before the render (pvr_arch_cmd_buffer.c
 * pvr_apple_poly_draw); the pipeline's vertex shader is poly's rast VS. poly_gs_info's fields as plain types.
 */
struct pvr_apple_poly_pipeline {
   struct pvr_compute_pipeline *vs; /* the VS as compute */
   struct pvr_compute_pipeline *gs; /* the GS main program; NULL: nothing to run (static topology) */
   /*
    * 2026-12-25: transform feedback of a GS whose output count depends on the shader's run: the count program
    * (gs_count_words words per input primitive, stream 0's first), NULL: a static count, or not usable
    */
   struct pvr_compute_pipeline *gs_count;
   uint32_t gs_count_words;
   uint32_t gs_mode;                /* rasterised primitive, enum mesa_prim */
   uint32_t gs_shape;               /* enum poly_gs_shape */
   uint32_t gs_max_indices;
   uint32_t gs_atomic_results; /* slots per GS invocation for its atomics' results (pvr_poly_atomic_results) */
   uint8_t gs_topology[64];         /* POLY_GS_SHAPE_STATIC_INDEXED: the indices, 0xff restarts */
   uint64_t vs_outputs;             /* poly_vertex_params.outputs */
   uint8_t vbo_slot[PVR_MAX_VERTEX_INPUT_BINDINGS]; /* binding -> PVR_POLY_PC_VBO slot + 1 */
   uint32_t vbo_slots;
   bool rast_layered; /* the rast VS writes gl_Layer (draws layer PVR_POLY_PC_LAYER only, M4) */
   bool rast_viewport; /* the rast VS writes gl_ViewportIndex (draws viewport PVR_POLY_PC_VIEWPORT only) */
   /* transform feedback from the GS (pvr_poly_build_info): -1 = no xfb or a count not known at compile time */
   int xfb_static_prims;
   uint32_t xfb_vpp, xfb_buffers, xfb_stride[4];
   bool xfb;
   /* M6 tessellation (VS + TCS + TES; gs / gs_* unused): the TCS as compute, and what poly_tess_params needs */
   bool tess;
   struct pvr_compute_pipeline *tcs;
   uint32_t tcs_out_patch_size, tcs_stride_B, tcs_patch_constants;
   uint64_t tcs_per_vertex_outputs;
   uint32_t tess_primitive, tess_spacing;
   bool tess_ccw, tess_points;
   /* tessellation and a GS: the TES as compute before the GS (gs / gs_* used too), its output mask */
   bool tess_gs;
   struct pvr_compute_pipeline *tes;
   uint64_t tes_outputs;
};

/*
 * apple-g4p (2027-01-02): a draw-time fragment variant of a graphics pipeline (re/SHADER-OBJECT-PLAN.md step 1): the
 * pipeline's fragment program compiled for dynamic state its own compile did not know (blend, logic op, write masks)
 */
struct pvr_fs_variant {
   pco_data fs_data;
   struct pvr_fragment_shader_state state;
};

struct pvr_graphics_pipeline {
   struct pvr_pipeline base;

   /*
    * apple-g4p (2026-12-30): a linked pipeline's stages that came from libraries (their library's
    * VIEW_INDEX_FROM_DEVICE_INDEX applies, not the link's), and of those the ones whose library had it
    */
   VkShaderStageFlags apple_gpl_lib_stages, apple_gpl_vifd_stages;

   /* apple-g4p (9.69): a stage is the A8 stand-in program (not encodable): its draws are skipped */
   bool apple_stub;

   /* apple-g4p (2026-12-02): geometry shader emulation (G4P_POLYGS=1); NULL otherwise */
   struct pvr_apple_poly_pipeline *apple_poly;

   struct vk_dynamic_graphics_state dynamic_state;

   /* Derived and other state */
   size_t stage_indices[MESA_SHADER_STAGES];

   pco_data vs_data;
   pco_data fs_data;

   struct {
      struct pvr_vertex_shader_state vertex;
      struct pvr_fragment_shader_state fragment;
      struct pvr_xfb_shader_state xfb_shader_state;
   } shader_state;

   /* Debug Info */
   struct pvr_stats *vs_stats;
   struct pvr_stats *fs_stats;

   const char *vs_nir_str;
   const char *fs_nir_str;
};

struct pvr_private_compute_pipeline {
   /* Used by pvr_compute_update_kernel_private(). */
   uint32_t pds_code_offset;
   uint32_t pds_data_offset;
   uint32_t pds_data_size_dw;
   uint32_t pds_temps_used;
   uint32_t coeff_regs_count;
   uint32_t unified_store_regs_count;
   VkExtent3D workgroup_size;

   /* Used by pvr_compute_update_shared_private(). */
   uint32_t pds_shared_update_code_offset;
   uint32_t pds_shared_update_data_offset;
   uint32_t pds_shared_update_data_size_dw;

   /* Used by both pvr_compute_update_{kernel,shared}_private(). */
   uint32_t const_shared_regs_count;

   pvr_dev_addr_t const_buffer_addr;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_pipeline,
                               base,
                               VkPipeline,
                               VK_OBJECT_TYPE_PIPELINE)

static inline struct pvr_compute_pipeline *
to_pvr_compute_pipeline(struct pvr_pipeline *pipeline)
{
   assert(pipeline->type == PVR_PIPELINE_TYPE_COMPUTE);
   return container_of(pipeline, struct pvr_compute_pipeline, base);
}

static inline struct pvr_graphics_pipeline *
to_pvr_graphics_pipeline(struct pvr_pipeline *pipeline)
{
   assert(pipeline->type == PVR_PIPELINE_TYPE_GRAPHICS);
   return container_of(pipeline, struct pvr_graphics_pipeline, base);
}

static enum pvr_pipeline_stage_bits
pvr_stage_mask(VkPipelineStageFlags2 stage_mask)
{
   enum pvr_pipeline_stage_bits stages = 0;

   if (stage_mask & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)
      return PVR_PIPELINE_STAGE_ALL_BITS;

   if (stage_mask & (VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT))
      stages |= PVR_PIPELINE_STAGE_ALL_GRAPHICS_BITS;

   if (stage_mask & (VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                     VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                     VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT)) {
      stages |= PVR_PIPELINE_STAGE_GEOM_BIT;
   }

   if (stage_mask & (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)) {
      stages |= PVR_PIPELINE_STAGE_FRAG_BIT;
   }

   if (stage_mask & (VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)) {
      stages |= PVR_PIPELINE_STAGE_COMPUTE_BIT;
   }

   if (stage_mask & (VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                     VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                     VK_PIPELINE_STAGE_2_COPY_BIT |
                     VK_PIPELINE_STAGE_2_BLIT_BIT |
                     VK_PIPELINE_STAGE_2_RESOLVE_BIT |
                     VK_PIPELINE_STAGE_2_CLEAR_BIT)) {
      stages |= PVR_PIPELINE_STAGE_TRANSFER_BIT;
      /*
       * apple-g4p (2026-12-03): G4P_GPUXFER=1: transfers may be vk_meta renders and dispatches
       * (rogue/pvr_g4p_meta.c), so the transfer stages are every job type
       */
      if (pvr_g4p_gpuxfer())
         stages |= PVR_PIPELINE_STAGE_ALL_GRAPHICS_BITS | PVR_PIPELINE_STAGE_COMPUTE_BIT;
   }

   if (stage_mask & (VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT))
      stages |= PVR_PIPELINE_STAGE_QUERY_BIT;

   return stages;
}

static inline enum pvr_pipeline_stage_bits
pvr_stage_mask_src(VkPipelineStageFlags2 stage_mask)
{
   /* If the source is bottom of pipe, all stages will need to be waited for. */
   if (stage_mask & VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT)
      return PVR_PIPELINE_STAGE_ALL_BITS;

   return pvr_stage_mask(stage_mask);
}

static inline enum pvr_pipeline_stage_bits
pvr_stage_mask_dst(VkPipelineStageFlags2 stage_mask)
{
   /* If the destination is top of pipe, all stages should be blocked by prior
    * commands.
    */
   if (stage_mask & VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)
      return PVR_PIPELINE_STAGE_ALL_BITS;

   return pvr_stage_mask(stage_mask);
}

#endif /* PVR_PIPELINE_H */
