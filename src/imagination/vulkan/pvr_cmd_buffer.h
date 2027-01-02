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

#ifndef PVR_CMD_BUFFER_H
#define PVR_CMD_BUFFER_H

#include <stdlib.h>

#include "vk_command_buffer.h"

#include "pvr_common.h"
#include "pvr_framebuffer.h"
#include "pvr_job_render.h"
#include "pvr_hw_pass.h"
#include "pvr_query.h"
#include "pvr_types.h"

#include "util/perf/u_trace.h"

struct pvr_pds_upload;
struct pvr_private_compute_pipeline;
struct pvr_query_info;

struct pvr_vertex_binding {
   struct pvr_buffer *buffer;
   VkDeviceSize offset;
   VkDeviceSize size;
};

#define PVR_TRANSFER_MAX_SOURCES 10U
#define PVR_TRANSFER_MAX_CUSTOM_MAPPINGS 6U

/** A surface describes a source or destination for a transfer operation. */
struct pvr_transfer_cmd_surface {
   pvr_dev_addr_t dev_addr;

   /* Memory address for extra U/V planes. */
   pvr_dev_addr_t uv_address[2];

   /* Surface width in texels. */
   uint32_t width;

   /* Surface height in texels. */
   uint32_t height;

   uint32_t depth;

   /* Z position in a 3D tecture. 0.0f <= z_position <= depth. */
   float z_position;

   /*
    * apple-g4p (2026-12-02): a linear 3D blit source's z (the address points at slice floor(apple_z)), for the CPU
    * blit's filtering between slices; apple_z_set: valid
    */
   float apple_z;
   bool apple_z_set;
   /* a linear 3D source (depth above is 1 for it): the level's slices and the bytes from one to the next (else 0) */
   uint32_t apple_z_slices;
   uint64_t apple_z_pitch;

   /* Stride in texels. */
   uint32_t stride;

   VkFormat vk_format;


   enum pvr_memlayout mem_layout;

   uint32_t sample_count;
};

struct pvr_rect_mapping {
   VkRect2D src_rect;
   VkRect2D dst_rect;
   bool flip_x;
   bool flip_y;
};

struct pvr_transfer_cmd_source {
   struct pvr_transfer_cmd_surface surface;

   uint32_t mapping_count;
   struct pvr_rect_mapping mappings[PVR_TRANSFER_MAX_CUSTOM_MAPPINGS];

   /* In the case of a simple 1:1 copy, this setting does not affect the output
    * but will affect performance. Use clamp to edge when possible.
    */
   /* This is of type enum ROGUE_TEXSTATE_ADDRMODE. */
   int addr_mode;

   /* Source filtering method. */
   enum pvr_filter filter;

   /* MSAA resolve operation. */
   enum pvr_resolve_op resolve_op;
};

struct pvr_transfer_cmd {
   /* Node to link this cmd into the transfer_cmds list in
    * pvr_sub_cmd::transfer structure.
    */
   struct list_head link;

   uint32_t flags;

   uint32_t source_count;

   struct pvr_transfer_cmd_source sources[PVR_TRANSFER_MAX_SOURCES];

   union fi clear_color[4];

   struct pvr_transfer_cmd_surface dst;

   VkRect2D scissor;

   /* Pointer to cmd buffer this transfer cmd belongs to. This is mainly used
    * to link buffer objects allocated during job submission into
    * cmd_buffer::bo_list head.
    */
   struct pvr_cmd_buffer *cmd_buffer;
   /*
    * apple-g4p (2026-12-26): a deferred clear that the render's own stream also makes, for every layer or by struct
    * pvr_apple_clear_patch: dropped when the render is submitted once per layer (pvr_apple_layer_jobs_init), each
    * then clears itself
    */
   bool apple_layers_covered;
};

struct pvr_unbound_deferred_clear {
   union fi clear_color[4];
   VkOffset3D offset;
   VkExtent3D extent;
   uint32_t array_layer;
   VkImageAspectFlags aspect_mask;
   uint32_t attachment_index;
   bool apple_layers_covered; /* struct pvr_transfer_cmd's, for the clear made of this one */
};

struct pvr_color_attachment_output_map {
   uint32_t index_color;
   uint32_t index_resolve;
};

struct pvr_dynamic_render_info {
   /* Inputs */
   struct pvr_render_pass_attachment *attachments;
   uint32_t attachment_count;

   /* Outputs */
   struct pvr_color_attachment_output_map *color_attachments;
   uint32_t color_attachment_count;

   struct usc_mrt_setup *mrt_setup;

   struct pvr_renderpass_hwsetup_render hw_render;
};

/* apple-g4p (2026-12-04, M6): an index count the GPU writes (src, CPU view), copied into a VDM index-list word */
struct pvr_apple_count_patch {
   uint32_t *word;
   const uint32_t *src;
   int32_t bias; /* added to *src, clamped at 0 (VDMCTRL_INDEX_LIST3 holds the instance count - 1) */
   /*
    * 2026-12-05: mul != 0: an address word instead, base + *src * mul (VDMCTRL_INDEX_LIST1, the low word of the index
    * buffer address: a tessellated draw's first index in the command buffer's shared heap)
    */
   uint32_t mul;
   uint32_t base;
};

/*
 * apple-g4p (2026-12-04, M6): a dispatch whose grid the GPU writes (poly's poly_vertex_params / poly_geometry_params
 * grid, after tessellation): before the compute sub-command is submitted (the A8's jobs are synchronous: the
 * pre-pass that wrote it ran), the groups src[0] x src[1] go into the dispatch's CDMCTRL_KERNEL3 word and the count
 * into the num-workgroups push constants the program reads (pco_nir.c apple_lower_num_wgs), if any
 */
struct pvr_apple_grid_patch {
   uint32_t *kernel3;
   uint32_t *num_wgs; /* NULL: the program does not read it */
   const uint32_t *src;
   uint32_t max_groups; /* the workgroups the program's spill buffer holds (UINT32_MAX: it does not spill) */
   /* 2026-12-27: an empty grid: KERNEL0 / 1 become a stream link to @next_va (0: not known, one group runs) */
   uint32_t k01[2];
   uint64_t next_va;
};

/*
 * apple-g4p (2026-12-27): an indirect draw of a geometry pipeline (no tessellation), its parameters read before its
 * pre-pass is submitted: @fn fills the vertex shader's poly_vertex_params and the GS's poly_geometry_params (@vp /
 * @gp, CPU views) as poly_gs_setup_indirect would. The buffers are the draw's own when the parameters read at record
 * time were enough (@own_vb / @own_ib), else from the tessellation heap (@heap, CPU view of its poly_heap). The grid
 * and count patches copy from @vp / @gp.
 */
#define PVR_APPLE_GSIND_MAX_PC 18 /* the vertex and geometry dispatches, a draw per viewport */
struct pvr_apple_gsind_fixup {
   void (*fn)(const struct pvr_apple_gsind_fixup *f);
   const uint32_t *src; /* VkDrawIndirectCommand / VkDrawIndexedIndirectCommand */
   bool indexed;
   void *vp, *gp, *heap;
   uint64_t vs_outputs, ro_sink;
   uint64_t own_vb, own_vb_B, own_ib, own_ib_B;
   uint64_t index_base; /* the bound index buffer, @index_range indices of @index_size bytes */
   uint32_t index_range, index_size;
   uint32_t prim, shape, max_indices;
   uint32_t max_inputs; /* input primitives the draw's buffers hold */
   /* @restart: the indices are unrolled to a list, into @list (@list_B bytes) or the heap */
   bool restart, first_vtx;
   struct pvr_winsys *ws;
   uint32_t *list;
   uint64_t list_addr, list_B;
   uint32_t *pc[PVR_APPLE_GSIND_MAX_PC]; /* the uploaded push constants (first vertex, base instance) */
   uint32_t pc_count;
};

/*
 * apple-g4p (2026-12-19): an indirect dispatch, its group counts read at submission (the A8's jobs are synchronous: a
 * compute shader that wrote them earlier in the command buffer has run; the dispatch is a compute job of its own).
 * @kernel: its CDMCTRL_KERNEL0..5 words (direct form, KERNEL8 after them; the A8's grid is KERNEL3 = groups - 1, the
 * program forms its group ID from the num-workgroups push constants), @k01: KERNEL0 / 1 as recorded, @next_va:
 * the address of the record after the kernel. A zero count turns KERNEL0 / 1 into a stream link to @next_va (nothing
 * runs).
 */
/*
 * apple-g4p: the two words of tile buffer @buffer's address that a program reads (a draw's, a load's or a clear's
 * constants). Written at submission: only then the render's size is known (a secondary has none) and no render uses
 * the buffers, which can be replaced by larger ones (pvr_apple_tile_buffers_prepare).
 */
struct pvr_apple_tb_patch {
   uint32_t *words;
   uint32_t buffer;
};

/*
 * apple-g4p (2026-12-19): an indirect draw, its parameters read at submission (the render job runs after the compute
 * jobs before it, which may have written them). @list: its VDMCTRL_INDEX_LIST0..4 words (LIST1 only when indexed;
 * LIST3 and LIST4 always present), @saved: LIST0 and the word after it as recorded, @link: a stream link to the
 * record after LIST4 (written over them for a draw of no vertices / instances). Indexed: LIST1 = @index_base +
 * first index x @index_stride. The draw has a vertex PDS data section of its own, its base instance / vertex words
 * patched too.
 */
struct pvr_apple_draw_patch {
   uint32_t *list;
   uint32_t saved[2];
   uint32_t link[2];
   const uint32_t *src; /* VkDrawIndirectCommand / VkDrawIndexedIndirectCommand */
   uint32_t *base_instance, *base_vertex; /* the vertex PDS data section's words, or NULL */
   bool indexed;
   uint32_t index_base;
   uint32_t index_stride;
   /* vkCmdDraw*IndirectCount: the count's CPU view (NULL: none), this draw's index and the call's maxDrawCount */
   const uint32_t *count;
   uint32_t count_index, count_max;
   /* VK_EXT_conditional_rendering (2026-12-30): the predicate's CPU view (NULL: none); drawn when (*cond != 0) != cond_inv */
   const uint32_t *cond;
   bool cond_inv;
   bool cond_inherit; /* recorded in a secondary that inherits conditional rendering: the primary's at execution */
};

struct pvr_apple_indirect_patch {
   uint32_t *kernel;
   uint32_t k01[2];
   uint64_t next_va;
   uint32_t *num_wgs; /* NULL: the program does not read it */
   const uint32_t *src;
   bool wg3d; /* the grid kick (KERNEL3..5 = X, Y, Z - 1), else linear */
   const uint32_t *cond; /* VK_EXT_conditional_rendering, as pvr_apple_draw_patch */
   bool cond_inv;
   bool cond_inherit;
};

/*
 * apple-g4p (2026-12-04, M6): tessellation + GS: before the second pre-pass is submitted, @fn reads the index count
 * the tessellator wrote (@out_draws, CPU view) and fills the TES's poly_vertex_params and the GS's
 * poly_geometry_params (@tvp / @gp, CPU views) as poly_gs_setup_indirect would, within the buffers the draw
 * allocated (@vb_cap / @ib_cap bytes; past them the draw is dropped). The grid and count patches copy from them.
 */
struct pvr_apple_tessgs_fixup {
   void (*fn)(const struct pvr_apple_tessgs_fixup *f);
   const uint32_t *out_draws;
   void *tvp, *gp;
   uint64_t tes_outputs, vb_cap, ib_cap;
   uint32_t gs_in, shape, max_indices;
   /* 2026-12-23: transform feedback: the draw's record (NULL: not counted), where the bound buffers continue */
   struct pvr_apple_xfb_rec *rec;
   uint64_t xfb_addr[4], xfb_room[4];
   uint32_t xfb_stride[4]; /* 0: the buffer is not written */
   uint32_t xfb_vpp, xfb_prims; /* vertices per primitive, primitives per input primitive */
   bool xfb;
   uint32_t *counts; /* the count buffer (pvr_apple_poly_count_buffer), NULL: none; @max_counts input primitives */
   uint32_t count_words;
   uint64_t max_counts;
   /*
    * 2026-12-27: @heap (CPU view of the tessellation heap's poly_heap, NULL: the draw has buffers of its own): the TES
    * outputs and the GS indices are allocated there, as large as this draw needs; @sink: where the one group of an
    * empty grid writes
    */
   void *heap;
   uint64_t sink;
};

/*
 * apple-g4p (2026-12-25): transform feedback of a geometry shader draw, resolved before its render is submitted: the
 * GS's count program left each input primitive's captured primitives in @counts (CPU view, @words apart; NULL:
 * @static_prims each). They become running totals, which the rast VS takes its positions from, and the draw's part
 * that fits the bound buffers goes into @gp (poly_geometry_params, CPU view).
 */
struct pvr_apple_gsxfb_fixup {
   void (*fn)(const struct pvr_apple_gsxfb_fixup *f);
   void *gp;
   uint32_t *counts;
   uint32_t words, max_inputs, static_prims;
   struct pvr_apple_xfb_rec *rec;
   uint64_t xfb_addr[4], xfb_room[4];
   uint32_t xfb_stride[4]; /* 0: the buffer is not written */
   uint32_t xfb_vpp;
   /*
    * a vertex shader's draw in a session that resumes or follows such a record: its push-constant block (CPU view of
    * PVR_APPLE_XFB_OFFSET), its parameters (apple_xfb_draw), and scratch memory for records that do not fit
    */
   uint32_t *blk;
   uint32_t first, vertices, instances, strip_mode;
   uint64_t scratch;
   /* the end of a session: the counter buffers (CPU views, NULL: none) get @xfb_addr plus @rec's bytes */
   uint32_t *counter[4];
};

struct pvr_sub_cmd_gfx {
   struct pvr_dynamic_render_info *dr_info;
   struct pvr_renderpass_hwsetup_render *hw_render;
   uint32_t attachment_count;

   const struct pvr_render_state *rstate;

   struct pvr_render_job job;

   struct pvr_suballoc_bo *depth_bias_bo;
   struct pvr_suballoc_bo *scissor_bo;

   /* Tracking how the loaded depth/stencil values are being used. */
   enum pvr_depth_stencil_usage depth_usage;
   enum pvr_depth_stencil_usage stencil_usage;

   /* Tracking whether the subcommand modifies depth/stencil. */
   bool modifies_depth;
   bool modifies_stencil;

   /* Store the render to a scratch buffer. */
   bool barrier_store;
   /* Load the render (stored with a `barrier_store`) as a background to the
    * current render.
    */
   bool barrier_load;

   /* apple-g4p (2026-12-23): the halves of a render split at a barrier, through the attachments themselves
    * (pvr_apple_split_pass_render): depth / stencil stored in any case; everything loaded */
   bool apple_split_store;
   bool apple_split_load;

   const struct pvr_query_pool *query_pool;
   struct util_dynarray sec_query_indices;

   /* Control stream builder object */
   struct pvr_csb control_stream;

   struct pvr_bo *multiview_ctrl_stream;
   uint32_t multiview_ctrl_stream_stride;

   /* Required iff pvr_sub_cmd_gfx_requires_split_submit() returns true. */
   struct pvr_bo *terminate_ctrl_stream;

   uint32_t hw_render_idx;

   uint32_t max_tiles_in_flight;

   bool empty_cmd;

   /* True if any fragment shader used in this sub command uses atomic
    * operations.
    */
   bool frag_uses_atomic_ops;
   bool apple_has_loop; /* a vertex / fragment program with a loop was drawn: the render gets the long deadline */

   bool disable_compute_overlap;

   /* True if any fragment shader used in this sub command has side
    * effects.
    */
   bool frag_has_side_effects;

   /* True if any vertex shader used in this sub command contains both
    * texture reads and texture writes.
    */
   bool vertex_uses_texture_rw;

   /* True if any fragment shader used in this sub command contains
    * both texture reads and texture writes.
    */
   bool frag_uses_texture_rw;

   bool has_query;

   /* True if this is a geometry-only kick (e.g., for XFB queries outside render
    * pass).
    */
   bool geom_only;

   bool wait_on_previous_transfer;

   bool has_depth_feedback;

   uint32_t view_mask;
   bool multiview_enabled;
   bool view_index_wanted;

   /* Recorded deferred RTA clears for secondary command buffers */
   struct util_dynarray unbound_deferred_clears;

   /*
    * apple-g4p (2026-12-02): the compute sub-command just before this one in the list (then a barrier event), with
    * the geometry shader emulation's dispatches of this render's draws (pvr_apple_poly_draw); NULL: none
    */
   struct pvr_sub_cmd *apple_poly_pre;
   /* M6: a second pre-pass after it (tessellation + GS: the TES and the GS, on grids the first one wrote) */
   struct pvr_sub_cmd *apple_poly_pre2;

   /*
    * apple-g4p (2026-12-03, G4P_LAYERREPLAY=1): layered rendering without render target arrays. A render of a
    * layered framebuffer with draws of layered (gl_Layer) geometry shader pipelines is submitted once per layer
    * (pvr_arch_queue.c): each with its layer's targets, background (load op constants) and depth / stencil address,
    * and the layer in the rast VS's PVR_POLY_PC_LAYER word (written on the CPU before each submit: jobs are
    * synchronous on the A8).
    */
   uint32_t apple_layers;        /* renders submitted (one per layer); 0: one render, as before */
   uint32_t apple_draws;         /* draws recorded into this render */
   uint32_t apple_layered_draws; /* of them, rasterisation draws of layered geometry shader pipelines */
   uint32_t apple_poly_draws;    /* of them, rasterisation draws of any geometry shader pipeline (split submit) */
   struct util_dynarray apple_layer_words;    /* uint32_t *: the CPU addresses of their PVR_POLY_PC_LAYER words */
   /*
    * apple-g4p (2026-12-04, M6): draws whose index count the GPU writes in this render's compute pre-pass (the
    * tessellator's out_draws): struct pvr_apple_count_patch, applied before the render is submitted (the A8's jobs are
    * synchronous, so the pre-pass has run)
    */
   struct util_dynarray apple_count_patches;
   struct util_dynarray apple_draw_patches; /* struct pvr_apple_draw_patch (2026-12-19) */
   struct util_dynarray apple_tb_patches;   /* struct pvr_apple_tb_patch: every use of a tile buffer's address */
   struct util_dynarray apple_gsxfb_fixups; /* struct pvr_apple_gsxfb_fixup, in draw order */
   struct util_dynarray apple_clear_patches; /* struct pvr_apple_clear_patch */
   struct util_dynarray apple_layer_jobs;     /* struct pvr_apple_layer_job, one per layer */
   uint32_t apple_ri_skip, apple_ri_count;    /* the start-of-render deferred layer clears (cmd_buffer->deferred_clears) */
   bool apple_layer_pr_pbe; /* the partial render stores with the render's PBE words (no requires_frag_pr) */
};

/*
 * apple-g4p (2026-12-26): a clear rectangle of some of the layers drawn into a render that may be submitted once per
 * layer: its vertices are the rectangle in those layers' renders and one point (nothing) in the others. Recorded as
 * for layer 0, which a render submitted once draws.
 */
struct pvr_apple_clear_patch {
   float *verts; /* the GPU's */
   float rect[4 * 3];
   uint32_t first_layer, layer_count;
};

static inline void pvr_apple_clear_patch_apply(const struct pvr_apple_clear_patch *cp, uint32_t layer)
{
   const bool in = layer >= cp->first_layer && layer - cp->first_layer < cp->layer_count;
   for (unsigned v = 0; v < 4; v++)
      memcpy(&cp->verts[v * 3], &cp->rect[in ? v * 3 : 0], 3 * sizeof(float));
}

/* apple-g4p (2026-12-03, G4P_LAYERREPLAY=1): what differs between the per-layer renders of one render job */
struct pvr_apple_layer_job {
   uint32_t pbe_cs_words[4][ROGUE_NUM_PBESTATE_STATE_WORDS]; /* the targets (emits 0..3) */
   uint64_t pbe_reg_words[PVR_MAX_COLOR_ATTACHMENTS][ROGUE_NUM_PBESTATE_REG_WORDS]; /* a 3D target's z slice */
   uint32_t pds_pixel_event_data_offset;
   uint64_t pds_bgnd_reg_values[ROGUE_NUM_CR_PDS_BGRND_WORDS];
   uint64_t pr_pds_bgnd_reg_values[ROGUE_NUM_CR_PDS_BGRND_WORDS];
};

struct pvr_sub_cmd_compute {
   /* Control stream builder object. */
   struct pvr_csb control_stream;

   /* apple-g4p (9.69): a query operation done on the CPU at submission (pvr_apple_cpu_query) */
   bool apple_cpu_query;
   struct pvr_query_info apple_query;

   uint32_t num_shared_regs;

   /* True if any shader used in this sub command uses atomic
    * operations.
    */
   bool uses_atomic_ops;

   /*
    * apple-g4p (2026-12-02): a dispatch of a shader with homes in memory: every spill / reload waits for memory, so
    * such jobs run long (robustness2 dontunroll: ~800k memory accesses an invocation); the job gets the kernel's
    * longest deadline (winsys g4p)
    */
   bool apple_long_job;

   bool uses_barrier;

   bool pds_sw_barrier_requires_clearing;

   /* apple-g4p (2026-12-04, M6): the last dispatch's CDMCTRL_KERNEL3 word, and grids patched at submission */
   uint32_t *apple_last_kernel3;
   struct util_dynarray apple_grid_patches;
   struct util_dynarray apple_indirect_patches; /* struct pvr_apple_indirect_patch */
   struct util_dynarray apple_gsind_fixups; /* struct pvr_apple_gsind_fixup, run before the grid patches */
   uint64_t apple_last_pc; /* the push constants the last dispatch of the emulation reads */
   struct util_dynarray apple_tessgs_fixups; /* struct pvr_apple_tessgs_fixup, run before the grid patches */
   bool apple_tess; /* a pre-pass with tessellated draws: it allocates from the device's tessellation heap */
};

struct pvr_sub_cmd_transfer {
   bool serialize_with_frag;

   /* Pointer to the actual transfer command list, allowing primary and
    * secondary sub-commands to share the same list.
    */
   struct list_head *transfer_cmds;

   /* List of pvr_transfer_cmd type structures. Do not access the list
    * directly, but always use the transfer_cmds pointer above.
    */
   struct list_head transfer_cmds_priv;
};

struct pvr_sub_cmd_event {
   enum pvr_event_type type;

   union {
      struct pvr_sub_cmd_event_set_reset {
         struct pvr_event *event;
         /* Stages to wait for until the event is set or reset. */
         uint32_t wait_for_stage_mask;
      } set_reset;

      struct pvr_sub_cmd_event_wait {
         uint32_t count;
         /* Events to wait for before resuming. */
         struct pvr_event **events;
         /* Stages to wait at. */
         uint32_t *wait_at_stage_masks;
      } wait;

      struct pvr_sub_cmd_event_barrier {
         /* Stages to wait for. */
         uint32_t wait_for_stage_mask;
         /* Stages to wait at. */
         uint32_t wait_at_stage_mask;
      } barrier;
   };
};

struct pvr_sub_cmd {
   /* This links the subcommand in pvr_cmd_buffer:sub_cmds list. */
   struct list_head link;

   enum pvr_sub_cmd_type type;

   struct {
      /* True if the sub_cmd is owned by this command buffer. False if taken
       * from a secondary command buffer, in that case we are not supposed to
       * free any resources associated with the sub_cmd.
       */
      bool owned : 1;
      bool is_dynamic_render : 1;
      bool is_suspend : 1;
      bool is_resume : 1;
   };

   union {
      struct pvr_sub_cmd_gfx gfx;
      struct pvr_sub_cmd_compute compute;
      struct pvr_sub_cmd_transfer transfer;
      struct pvr_sub_cmd_event event;
   };
};

struct pvr_render_pass_info {
   /* apple-g4p: instead of the render pass object's render apple_hw_render_idx (pvr_cmd_buffer_state.apple_loadop) */
   struct pvr_renderpass_hwsetup_render *apple_hw_render;
   uint32_t apple_hw_render_idx;

   const struct pvr_render_pass *pass;
   struct pvr_framebuffer *framebuffer;

   struct pvr_dynamic_render_info *dr_info;
   struct pvr_renderpass_hwsetup_render *hw_render;
   struct pvr_render_state *rstate;

   uint32_t attachment_count;
   struct pvr_image_view **attachments;

   uint32_t subpass_idx;
   uint32_t current_hw_subpass;
   uint32_t sample_count;

   VkRect2D render_area;

   uint32_t clear_value_count;
   VkClearValue *clear_values;

   VkPipelineBindPoint pipeline_bind_point;

   bool process_empty_tiles;
   bool enable_bg_tag;
   uint32_t isp_userpass;

   bool dynamic_render;
   bool suspend;
   bool resume;
};

struct pvr_ppp_state {
   uint32_t header;

   struct {
      /* TODO: Can we get rid of the "control" field? */
      struct ROGUE_TA_STATE_ISPCTL control_struct;
      uint32_t control;

      uint32_t front_a;
      uint32_t front_b;
      uint32_t back_a;
      uint32_t back_b;
   } isp;

   struct pvr_ppp_dbsc {
      uint16_t scissor_index;
      uint16_t depthbias_index;
   } depthbias_scissor_indices;

   struct {
      uint32_t pixel_shader_base;
      uint32_t texture_uniform_code_base;
      uint32_t size_info1;
      uint32_t size_info2;
      uint32_t varying_base;
      uint32_t texture_state_data_base;
      uint32_t uniform_state_data_base;
   } pds;

   struct {
      uint32_t word0;
      uint32_t word1;
   } region_clipping;

   struct {
      uint32_t a0;
      uint32_t m0;
      uint32_t a1;
      uint32_t m1;
      uint32_t a2;
      uint32_t m2;
   } viewports[PVR_MAX_VIEWPORTS];

   uint32_t viewport_count;

   uint32_t output_selects;

   uint32_t varying_word[2];

   uint32_t ppp_control;

   struct {
      uint32_t so0;
      uint32_t so1;
      uint32_t so2;
   } stream_out;
};

/* Represents a control stream related command that is deferred for execution in
 * a secondary command buffer.
 */
struct pvr_deferred_cs_command {
   enum pvr_deferred_cs_command_type type;
   union {
      struct {
         struct pvr_ppp_dbsc state;

         uint32_t *vdm_state;
      } dbsc;

      struct {
         struct pvr_ppp_dbsc state;

         struct pvr_suballoc_bo *ppp_cs_bo;
         uint32_t patch_offset;
      } dbsc2;
   };
};

struct pvr_cmd_buffer_draw_state {
   uint32_t base_instance;
   uint32_t base_vertex;
   uint32_t draw_index; /* set by pvr_update_draw_state() */
   bool draw_indirect;
   bool draw_indexed;
};

struct pvr_push_constants {
   /*
    * + apple-g4p: the workgroup count (PVR_APPLE_NUM_WGS_OFFSET), the transform feedback block (PVR_APPLE_XFB_OFFSET),
    * the geometry shader emulation block (PVR_APPLE_POLY_PC_OFFSET, 2026-12-02)
    */
   uint8_t data[PVR_APPLE_POLY_PC_OFFSET + PVR_APPLE_POLY_PC_SIZE];
   unsigned bytes_updated;
   pvr_dev_addr_t dev_addr;
   bool dirty;
   void *apple_map; /* apple-g4p (2026-12-03): the CPU address of the last upload (dev_addr) */
};

struct pvr_xfb_binding {
   pvr_dev_addr_t buffer_addr;
   pvr_dev_addr_t buffer_limit;
   pvr_dev_addr_t counter_buffer_addr;
   pvr_dev_addr_t last_counter_buffer_addr;
   VkDeviceSize buffer_size;
};

struct pvr_program_info {
   uint32_t temp_size;
   struct pvr_pds_upload pds_program;
};

struct pvr_cmd_buffer_xfb_state {
   /* Whether transform feedback is currently active for the cmd_buffer. */
   bool is_active;

   /*
    * apple-g4p: software transform feedback (vertex-shader stores, pco_nir.c apple_lower_xfb_sysvals): capturing,
    * the bytes written per buffer since Begin, and the counter values End wrote in this command buffer
    */
   bool apple_active;
   uint64_t apple_written[PVR_XFB_MAX_BUFFERS];
   struct {
      uint64_t addr, value;
      struct pvr_apple_xfb_rec *rec;
   } apple_counters[8]; /* more: from the counter buffers, as those of other command buffers */
   unsigned apple_ncounters;
   /* primitives captured since Begin of the command buffer, a stream query's start, results queued for End */
   uint64_t apple_prims, apple_qstart;
   /* primitives the active draws needed (captured or not, the stream query's second value) and its query start */
   uint64_t apple_needed, apple_qstart_needed;
   /*
    * VK_EXT_primitives_generated_query (9.69): primitives of every draw since Begin of the command buffer (counted
    * on the CPU from the draw parameters), the active query and its start
    */
   uint64_t apple_gen, apple_gen_qstart;
   /* tessellated draws' records: the last one, the capture session's last one, the last one at each query's begin */
   struct pvr_apple_xfb_rec *apple_rec, *apple_rec_xfb;
   const struct pvr_apple_xfb_rec *apple_rec_qstart, *apple_rec_gen_qstart;
   struct pvr_query_pool *apple_gen_pool;
   uint32_t apple_gen_query;
   struct {
      struct pvr_query_pool *pool;
      uint32_t query, value, value2;
      const struct pvr_apple_xfb_rec *rec_start, *rec_end;
      bool gen;
   } apple_results[16];
   unsigned apple_nresults;

   /* Cached output primitive vertex count used for active XFB programs. */
   uint32_t output_primitive_vertex_count;

   struct pvr_xfb_binding bindings[PVR_XFB_MAX_BUFFERS];

   uint32_t counter_buffer_count;

   /* XFB programs */
   struct pvr_program_info pds_streamout_program;
   struct pvr_program_info pds_init_program;
   struct pvr_program_info pds_end_program;
   struct pvr_program_info pds_draw_program;
   struct pvr_program_info pds_query_begin_program;
   struct pvr_program_info pds_query_end_program;

   struct pvr_query_pool *pool;
};

struct pvr_cmd_buffer_state {
   /*
    * apple-g4p: the current render's setup with clears made its load ops (pvr_blit.c apple_clear_attachments_as_load_op):
    * a copy, as the render pass object is shared with other command buffers; render_pass_info.apple_hw_render points to
    * it until the render's job is built
    */
   struct {
      struct pvr_renderpass_hwsetup_render hw_render;
      struct pvr_load_op_state load_op_state;
      struct pvr_load_op load_ops[8];
   } apple_loadop;

   /* apple-g4p (9.69): the current vkCmdBeginRendering, for clears after draws done as a render split */
   struct {
      bool valid;
      VkRenderingInfo info;
      VkRenderingAttachmentInfo color[PVR_MAX_COLOR_ATTACHMENTS];
      VkRenderingAttachmentInfo depth, stencil;
   } apple_ri;

   /* Pipeline binding. */
   const struct pvr_graphics_pipeline *gfx_pipeline;
   /* apple-g4p (2027-01-02): the draw's fragment variant of gfx_pipeline, NULL for the pipeline's own program */
   const struct pvr_fs_variant *apple_fs_variant;

   const struct pvr_compute_pipeline *compute_pipeline;
   bool apple_cs_part; /* apple-g4p: dispatching the parts of a cut shader (pvr_apple_next_part) */

   struct pvr_render_pass_info render_pass_info;

   struct pvr_sub_cmd *current_sub_cmd;

   struct pvr_ppp_state ppp_state;

   struct ROGUE_TA_STATE_HEADER emit_header;

   struct pvr_vertex_binding vertex_bindings[PVR_MAX_VERTEX_INPUT_BINDINGS];

   struct {
      struct pvr_buffer *buffer;
      VkDeviceSize offset;
      VkIndexType type;
   } index_buffer_binding;

   /* Array size of barriers_needed is based on number of sync pipeline
    * stages.
    */
   uint32_t barriers_needed[PVR_NUM_SYNC_PIPELINE_STAGES];

   struct pvr_descriptor_state gfx_desc_state;
   struct pvr_descriptor_state compute_desc_state;

   struct pvr_push_constants push_consts[PVR_STAGE_ALLOCATION_COUNT];

   VkFormat depth_format;

   struct {
      bool compute_pipeline_binding : 1;
      bool compute_desc_dirty : 1;

      bool gfx_pipeline_binding : 1;
      bool gfx_desc_dirty : 1;

      bool vertex_bindings : 1;
      bool index_buffer_binding : 1;
      bool vertex_descriptors : 1;
      bool fragment_descriptors : 1;

      bool isp_userpass : 1;

      /* Some draw state needs to be tracked for changes between draw calls
       * i.e. if we get a draw with baseInstance=0, followed by a call with
       * baseInstance=1 that needs to cause us to select a different PDS
       * attrib program and update the BASE_INSTANCE PDS const. If only
       * baseInstance changes then we just have to update the data section.
       */
      bool draw_base_instance : 1;
      bool draw_variant : 1;

      bool vis_test;
   } dirty;

   struct pvr_cmd_buffer_draw_state draw_state;

   struct {
      uint32_t code_offset;
      const struct pvr_pds_info *info;
   } pds_shader;

   const struct pvr_query_pool *query_pool;
   struct pvr_cmd_buffer_xfb_state xfb_state;

   /* Query pool pointers indexed by query type */
   const struct pvr_query_pool *query_pools[PVR_QUERY_POOL_INDEX_COUNT];
   uint32_t query_pool_indices[PVR_QUERY_POOL_INDEX_COUNT];
   bool vis_test_enabled;
   uint32_t vis_reg;

   struct util_dynarray query_indices;

   uint32_t max_shared_regs;

   uint64_t cond_render_buffer_addr;
   bool cond_render_invert;
   /*
    * apple-g4p (2026-12-30): VK_EXT_conditional_rendering on the A8: the predicate's CPU view while a block is open
    * (NULL: none). Patched draws / dispatches read it at submission; anything else at record time.
    */
   const uint32_t *apple_cond;
   /* a secondary begun with conditionalRenderingEnable: its draws / dispatches are patched, the primary's predicate in */
   bool apple_cond_inherit;

   /* Address of data segment for vertex attrib upload program. */
   uint32_t pds_vertex_attrib_offset;

   uint32_t pds_fragment_descriptor_data_offset;
   uint32_t pds_compute_descriptor_data_offset;
   /* apple-g4p (2026-12-01): the dispatch's workgroup count, for the compute spill buffer (pco apple_spill_group_bytes) */
   uint64_t apple_cs_groups;
   uint32_t apple_cs_min_groups; /* the least workgroups to size it for: a grid only known at submission (0: none) */
   /*
    * apple-g4p (2026-12-19): the next index list is patched at submission (pvr_apple_draw_patch): every word
    * present; @apple_patch_list: where it went
    */
   bool apple_patch_draw;
   uint32_t draw_index; /* gl_DrawID of the draw being recorded: its place in a multi-draw, else 0 */
   uint32_t *apple_patch_list;
   uint32_t *apple_patch_base_instance, *apple_patch_base_vertex; /* in its vertex PDS data section, or NULL */
   /*
    * apple-g4p (2026-12-23): the emulation's dispatches run one at a time (a fence before each): they share a spill
    * buffer (@apple_poly_spill_B bytes at @apple_poly_spill), and the instance chunks of one tessellated draw the
    * vertex shader's outputs (@apple_tess_chunk_vb, 0: none)
    */
   bool apple_poly_dispatch;
   uint64_t apple_poly_spill, apple_poly_spill_B;
   /*
    * apple-g4p (2026-12-31): the frames of fragment programs with homes in memory (pco_apple_fs_mem_homes; G4P_NOFSMEMHOMES): @apple_fs_spill_B
    * bytes at @apple_fs_spill, reused by later draws of the command buffer that need no more (fragments of one pixel
    * never overlap)
    */
   uint64_t apple_fs_spill, apple_fs_spill_B;
   uint64_t apple_tess_chunk_vb;
   uint64_t apple_tessgs_own_B; /* bytes of the tessellation + GS draws' own buffers (PVR_APPLE_TESSGS_OWN_MAX) */
   /*
    * 2026-12-23: the emulation kernels' scratch memory, shared by every dispatch (they run one at a time and leave
    * nothing in it): its address and size
    */
   uint64_t apple_poly_scratch;
   uint64_t apple_poly_scratch_B;
};

/* Do not change this. This is the format used for the depth_bias_array
 * elements uploaded to the device.
 */
struct pvr_depth_bias_state {
   /* Saved information from pCreateInfo. */
   float constant_factor;
   float slope_factor;
   float clamp;
};

/* Do not change this. This is the format used for the scissor_array
 * elements uploaded to the device.
 */
struct pvr_scissor_words {
   /* Contains a packed IPF_SCISSOR_WORD_0. */
   uint32_t w0;
   /* Contains a packed IPF_SCISSOR_WORD_1. */
   uint32_t w1;
};

struct pvr_cmd_buffer {
   struct vk_command_buffer vk;

   struct pvr_device *device;

   /* Buffer usage flags */
   VkCommandBufferUsageFlags usage_flags;

   /* Array of struct pvr_depth_bias_state. */
   struct util_dynarray depth_bias_array;

   /* Array of struct pvr_scissor_words. */
   struct util_dynarray scissor_array;
   struct pvr_scissor_words scissor_words;

   struct pvr_cmd_buffer_state state;

   /* List of struct pvr_deferred_cs_command control stream related commands to
    * execute in secondary command buffer.
    */
   struct util_dynarray deferred_csb_commands;
   /* List of struct pvr_transfer_cmd used to emulate RTA clears on non RTA
    * capable cores.
    */
   struct list_head deferred_clears;

   /*
    * apple-g4p (2026-12-02): attachment clears of a secondary continuing its primary's dynamic rendering, recorded
    * before anything is drawn in it, done in the primary when the secondary is executed (rogue/pvr_blit.c
    * pvr_apple_sec_clear_defer): each a struct pvr_apple_sec_clear, then its VkClearAttachment and VkClearRect arrays
    */
   struct util_dynarray apple_sec_clears;

   /* List of pvr_bo structs associated with this cmd buffer. */
   struct list_head bo_list;

   struct list_head sub_cmds;

   /* U-trace integration */
   struct u_trace trace;
};

struct pvr_apple_sec_clear {
   uint32_t attachment_count, rect_count;
};

VK_DEFINE_HANDLE_CASTS(pvr_cmd_buffer,
                       vk.base,
                       VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

/* This function is intended to be used when the error being set has been
 * returned from a function call, i.e. the error happened further down the
 * stack. `vk_command_buffer_set_error()` should be used at the point an error
 * occurs, i.e. VK_ERROR_* is being passed in.
 * This ensures we only ever get the error printed once.
 */
static inline VkResult
pvr_cmd_buffer_set_error_unwarned(struct pvr_cmd_buffer *cmd_buffer,
                                  VkResult error)
{
   assert(error != VK_SUCCESS);

   if (cmd_buffer->vk.record_result == VK_SUCCESS)
      cmd_buffer->vk.record_result = error;

   return error;
}

static inline bool pvr_sub_cmd_gfx_requires_split_submit(
   const struct pvr_sub_cmd_gfx *const sub_cmd)
{
   return sub_cmd->job.run_frag && sub_cmd->rstate->layers > 1;
}

VkResult
pvr_cmd_buffer_insert_mid_frag_barrier_event(struct pvr_cmd_buffer *cmd_buffer,
                                             uint32_t src_stage_mask,
                                             uint32_t dst_stage_mask);

#define PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer)                  \
   do {                                                                      \
      struct pvr_cmd_buffer *const _cmd_buffer = (cmd_buffer);               \
      const VkResult _record_result =                                        \
         vk_command_buffer_get_record_result(&_cmd_buffer->vk);              \
                                                                             \
      if (_cmd_buffer->vk.state != MESA_VK_COMMAND_BUFFER_STATE_RECORDING) { \
         vk_errorf(_cmd_buffer,                                              \
                   VK_ERROR_OUT_OF_DEVICE_MEMORY,                            \
                   "Command buffer is not in recording state");              \
         return;                                                             \
      } else if (_record_result < VK_SUCCESS) {                              \
         vk_errorf(_cmd_buffer,                                              \
                   _record_result,                                           \
                   "Skipping function as command buffer has "                \
                   "previous build error");                                  \
         return;                                                             \
      }                                                                      \
   } while (0)

static inline
struct pvr_descriptor_state *
pvr_get_descriptors_state(struct pvr_cmd_buffer *cmd_buffer,
                         VkPipelineBindPoint bind_point)
{
   if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE)
      return &cmd_buffer->state.compute_desc_state;
   return &cmd_buffer->state.gfx_desc_state;
}

#ifdef PVR_PER_ARCH

void PVR_PER_ARCH(apple_split_store_all)(struct pvr_cmd_buffer *cmd_buffer);

void PVR_PER_ARCH(apple_sec_clears_execute)(struct pvr_cmd_buffer *cmd_buffer,
                                            const struct pvr_cmd_buffer *sec_cmd_buffer);
#   define pvr_arch_apple_sec_clears_execute PVR_PER_ARCH(apple_sec_clears_execute)

VkResult PVR_PER_ARCH(cmd_buffer_add_transfer_cmd)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_transfer_cmd *transfer_cmd);

#   define pvr_arch_cmd_buffer_add_transfer_cmd \
      PVR_PER_ARCH(cmd_buffer_add_transfer_cmd)

VkResult PVR_PER_ARCH(cmd_buffer_alloc_mem)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_winsys_heap *heap,
   uint64_t size,
   struct pvr_suballoc_bo **const pvr_bo_out);

#   define pvr_arch_cmd_buffer_alloc_mem PVR_PER_ARCH(cmd_buffer_alloc_mem)

VkResult PVR_PER_ARCH(cmd_buffer_upload_general)(
   struct pvr_cmd_buffer *const cmd_buffer,
   const void *const data,
   const size_t size,
   struct pvr_suballoc_bo **const pvr_bo_out);

#   define pvr_arch_cmd_buffer_upload_general \
      PVR_PER_ARCH(cmd_buffer_upload_general)

VkResult PVR_PER_ARCH(cmd_buffer_upload_pds)(
   struct pvr_cmd_buffer *const cmd_buffer,
   const uint32_t *data,
   uint32_t data_size_dwords,
   uint32_t data_alignment,
   const uint32_t *code,
   uint32_t code_size_dwords,
   uint32_t code_alignment,
   uint64_t min_alignment,
   struct pvr_pds_upload *const pds_upload_out);

#   define pvr_arch_cmd_buffer_upload_pds PVR_PER_ARCH(cmd_buffer_upload_pds)

VkResult
   PVR_PER_ARCH(cmd_buffer_start_sub_cmd)(struct pvr_cmd_buffer *cmd_buffer,
                                          enum pvr_sub_cmd_type type);

#   define pvr_arch_cmd_buffer_start_sub_cmd \
      PVR_PER_ARCH(cmd_buffer_start_sub_cmd)

VkResult
   PVR_PER_ARCH(cmd_buffer_end_sub_cmd)(struct pvr_cmd_buffer *cmd_buffer);

#   define pvr_arch_cmd_buffer_end_sub_cmd PVR_PER_ARCH(cmd_buffer_end_sub_cmd)

void PVR_PER_ARCH(compute_generate_fence)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   bool deallocate_shareds);

#   define pvr_arch_compute_generate_fence PVR_PER_ARCH(compute_generate_fence)

void PVR_PER_ARCH(compute_update_shared_private)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   struct pvr_private_compute_pipeline *pipeline);

#   define pvr_arch_compute_update_shared_private \
      PVR_PER_ARCH(compute_update_shared_private)

void PVR_PER_ARCH(compute_update_kernel_private)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   struct pvr_private_compute_pipeline *pipeline,
   const uint32_t global_workgroup_size[static const PVR_WORKGROUP_DIMENSIONS]);

#   define pvr_arch_compute_update_kernel_private \
      PVR_PER_ARCH(compute_update_kernel_private)

VkResult
   PVR_PER_ARCH(add_query_program)(struct pvr_cmd_buffer *cmd_buffer,
                                   const struct pvr_query_info *query_info);

#   define pvr_arch_add_query_program PVR_PER_ARCH(add_query_program)

/* apple-g4p: buffer copy (src_addr valid) or fill of @size bytes (4-byte multiple) as a compute job */
VkResult PVR_PER_ARCH(apple_buffer_op)(struct pvr_cmd_buffer *cmd_buffer,
                                       pvr_dev_addr_t src_addr,
                                       pvr_dev_addr_t dst_addr,
                                       uint64_t size,
                                       uint32_t fill_data);

#   define pvr_arch_apple_buffer_op PVR_PER_ARCH(apple_buffer_op)

/* apple-g4p: a strided rectangle copy, or fill (src_addr invalid), of rows of row_bytes (4-byte multiples) as a compute job */
VkResult PVR_PER_ARCH(apple_rect_op)(struct pvr_cmd_buffer *cmd_buffer,
                                     pvr_dev_addr_t src_addr,
                                     uint32_t src_pitch,
                                     pvr_dev_addr_t dst_addr,
                                     uint32_t dst_pitch,
                                     uint32_t row_bytes,
                                     uint32_t rows,
                                     uint32_t fill_data);

#   define pvr_arch_apple_rect_op PVR_PER_ARCH(apple_rect_op)

void PVR_PER_ARCH(reset_graphics_dirty_state)(
   struct pvr_cmd_buffer *const cmd_buffer,
   bool start_geom);

#   define pvr_arch_reset_graphics_dirty_state \
      PVR_PER_ARCH(reset_graphics_dirty_state)

void PVR_PER_ARCH(calculate_vertex_cam_size)(
   const struct pvr_device_info *dev_info,
   const uint32_t vs_output_size,
   const bool raster_enable,
   uint32_t *const cam_size_out,
   uint32_t *const vs_max_instances_out);

#   define pvr_arch_cmd_buffer_end_sub_cmd PVR_PER_ARCH(cmd_buffer_end_sub_cmd)

void PVR_PER_ARCH(compute_generate_fence)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   bool deallocate_shareds);

#   define pvr_arch_compute_generate_fence PVR_PER_ARCH(compute_generate_fence)

void PVR_PER_ARCH(compute_update_shared_private)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   struct pvr_private_compute_pipeline *pipeline);

#   define pvr_arch_compute_update_shared_private \
      PVR_PER_ARCH(compute_update_shared_private)

void PVR_PER_ARCH(compute_update_kernel_private)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   struct pvr_private_compute_pipeline *pipeline,
   const uint32_t global_workgroup_size[static const PVR_WORKGROUP_DIMENSIONS]);

#   define pvr_arch_compute_update_kernel_private \
      PVR_PER_ARCH(compute_update_kernel_private)

VkResult
   PVR_PER_ARCH(add_query_program)(struct pvr_cmd_buffer *cmd_buffer,
                                   const struct pvr_query_info *query_info);

#   define pvr_arch_add_query_program PVR_PER_ARCH(add_query_program)

void PVR_PER_ARCH(reset_graphics_dirty_state)(
   struct pvr_cmd_buffer *const cmd_buffer,
   bool start_geom);

#   define pvr_arch_reset_graphics_dirty_state \
      PVR_PER_ARCH(reset_graphics_dirty_state)

void PVR_PER_ARCH(calculate_vertex_cam_size)(
   const struct pvr_device_info *dev_info,
   const uint32_t vs_output_size,
   const bool raster_enable,
   uint32_t *const cam_size_out,
   uint32_t *const vs_max_instances_out);

#   define pvr_arch_calculate_vertex_cam_size \
      PVR_PER_ARCH(calculate_vertex_cam_size)

const struct pvr_renderpass_hwsetup_subpass *
   PVR_PER_ARCH(get_hw_subpass)(const struct pvr_render_pass *pass,
                                const uint32_t subpass);

#   define pvr_arch_get_hw_subpass PVR_PER_ARCH(get_hw_subpass)

struct pvr_renderpass_hwsetup_render *PVR_PER_ARCH(pass_info_get_hw_render)(
   const struct pvr_render_pass_info *render_pass_info,
   uint32_t idx);

#   define pvr_arch_pass_info_get_hw_render \
      PVR_PER_ARCH(pass_info_get_hw_render)

void PVR_PER_ARCH(set_xfb_main_program_ppp_state)(
   struct pvr_cmd_buffer *cmd_buffer);

#   define pvr_arch_set_xfb_main_program_ppp_state \
      PVR_PER_ARCH(set_xfb_main_program_ppp_state)

VkResult PVR_PER_ARCH(emit_xfb_sync_state)(
   struct pvr_cmd_buffer *const cmd_buffer,
   const struct pvr_program_info *pds_program_info);

#   define pvr_arch_emit_xfb_sync_state PVR_PER_ARCH(emit_xfb_sync_state)

VkResult PVR_PER_ARCH(validate_xfb_state)(struct pvr_cmd_buffer *cmd_buffer);

#   define pvr_arch_validate_xfb_state PVR_PER_ARCH(validate_xfb_state)

#endif /* PVR_PER_ARCH */

/* apple-g4p debug (G4P_POLYDUMP=1, pvr_arch_cmd_buffer.c) */
void pvr_apple_poly_dump_after_submit(void);

/* the two words of a tile buffer's address into a program's constants (mapped memory), pvr_arch_cmd_buffer.c */
void pvr_tile_buffer_write_addr(struct pvr_cmd_buffer *cmd_buffer, uint32_t *words, uint32_t tile_buffer);

/* apple-g4p: rogue/pvr_blit.c */
bool pvr_apple_split_rendering(struct pvr_cmd_buffer *cmd_buffer);

#endif /* PVR_CMD_BUFFER_H */
