/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PCO_DATA_H
#define PCO_DATA_H

/**
 * \file pco_data.h
 *
 * \brief PCO shader-specific data/compiler-driver interface.
 */

#include "common/pvr_limits.h"
#include "compiler/shader_enums.h"
#include "nir/nir_lower_blend.h"
#include "nir/nir_xfb_info.h"
#include "util/format/u_format.h"

#include <stdbool.h>

#define PCO_POINT_SAMPLER 0xffff
#define PCO_IA_SAMPLER 0xfffe

/* Compiler-specific forward-declarations. */
typedef struct _pco_shader pco_shader;

/** Generic range struct. */
typedef struct _pco_range {
   unsigned start;
   unsigned count;
   union {
      unsigned stride;
      unsigned offset;
   };
} pco_range;

/** PCO vertex shader-specific data. */
typedef struct _pco_vs_data {
   /** Attributes/input mappings. */
   pco_range attribs[VERT_ATTRIB_MAX];

   enum pipe_format attrib_formats[VERT_ATTRIB_MAX];

   /** Varyings/output mappings. */
   pco_range varyings[VARYING_SLOT_MAX];

   unsigned clip_count;
   unsigned cull_count;

   nir_xfb_info *xfb_info;

   /* apple-g4p: compiling for the A8 (vertex fetch unpacks without the unpck forms, pco_nir_pvfio.c) */
   bool apple;

   /*
    * apple-g4p: the pipeline's static topology for transform feedback capture: 0 a list (or dynamic), 1 line strip,
    * 2 triangle strip, 3 fan (pco_nir.c apple_lower_xfb_sysvals emits the strip stores for that one only)
    */
   unsigned apple_xfb_topo;

   /* apple-g4p: clip-space z is -w .. w (VK_EXT_depth_clip_control): converted in the last vertex program */
   bool apple_neg_one_to_one;

   unsigned f32_smooth; /** Number of F32 linear varyings. */
   unsigned f32_flat; /** Number of F32 flat varyings. */
   unsigned f32_npc; /** Number of F32 NPC varyings. */

   unsigned f16_smooth; /** Number of F16 linear varyings. */
   unsigned f16_flat; /** Number of F16 flat varyings. */
   unsigned f16_npc; /** Number of F16 NPC varyings. */

   unsigned vtxouts; /** How many vertex outputs are written to. */
} pco_vs_data;

enum pco_front_face_op {
   PCO_FRONT_FACE_OP_NOP,
   PCO_FRONT_FACE_OP_SWAP,
   PCO_FRONT_FACE_OP_TRUE,
};

/** PCO fragment shader-specific data. */
typedef struct _pco_fs_data {
   /** Apple A8 (apple-g4p): f16-pair outputs, no ISP feedback / coverage emulation (pco_apple.c). */
   bool apple;

   /*
    * apple-g4p: a VAR slot the vertex shader writes 1.0 to, the W iterator's source for a fragment shader with
    * noperspective but no perspective inputs (every iterate divides by the W slot; from pos.w a noperspective one
    * reads v x w); 0: pos.w
    */
   unsigned apple_ones_loc;

   /** Varyings/input mappings. */
   pco_range varyings[VARYING_SLOT_MAX];

   /** Results/output mappings. */
   pco_range outputs[FRAG_RESULT_MAX];

   /** If outputs are to be placed in tile buffers. */
   uint8_t output_tile_buffers;

   /*
    * apple-g4p (2026-12-27): outputs / on-chip input attachments held as the packed raw word (one register), from the
    * render's layout (usc_mrt_resource::apple_packed). Worked out from the formats of the subpass before: wrong when
    * the layout is another subpass's.
    */
   uint8_t output_packed;
   uint8_t ia_packed;

   /** Fragment output formats. */
   enum pipe_format output_formats[FRAG_RESULT_MAX];

   /** On-chip input attachment mappings. */
   pco_range ias_onchip[8];

   /** On-chip input attachment formats. */
   enum pipe_format ia_formats[8];

   uint8_t ia_tile_buffers;
   uint8_t ia_has_stencil;
   uint8_t ia_color_att[8]; /** dynamic rendering: the colour attachment input attachment index i reads. */

   unsigned num_tile_buffers;

   pco_range meta;

   gl_frag_result z_replicate;

   /* Blend options. */
   nir_lower_blend_options blend_opts;
   pco_range blend_consts;
   uint8_t blend_consts_needed;

   uint16_t rasterization_samples;

   pco_range tile_buffers;

   pco_range sample_locations;

   gl_varying_slot view_index_slot;
   /*
    * apple-g4p (2026-12-15): the view index varying's component, and whether it is a flat float (u2f in the vertex
    * program): a flat integer is split into halves by the A8 link (apple_split_int_flat), which a load added after
    * linking (input attachment layer, pco_nir_tex.c) does not see
    */
   uint8_t view_index_frac;
   bool view_index_float;

   struct {
      bool w; /** Whether the shader uses pos.w. */
      bool z; /** Whether the shader uses pos.z */
      bool pntc; /** Whether the shader uses point coord. */
      bool phase_change; /** Whether the shader does a phase change. */
      bool fbfetch; /** Whether the shader fetches from the framebuffer. */
      bool depth_feedback;
      bool discard;
      bool sample_shading;
      bool sample_locations;
      bool alpha_to_coverage;
      bool apple_alpha_to_one; /* apple-g4p: enabled, or dynamic (the fs meta bit) */
      /*
       * apple-g4p (2026-12-15): the pipeline sample mask can drop samples (static and partial, or dynamic with more
       * than one sample): the fragment program writes it into its coverage feedback (pco_nir_pvfio.c lower_isp_fb)
       */
      bool apple_sample_mask;
      /* apple-g4p (2026-12-16): runs per sample (full rate), its sample index read from the hardware */
      bool apple_persample;
      bool olchk_skip;
   } uses;

   struct {
      bool color_write_enable;
   } meta_present;
} pco_fs_data;

/** PCO compute shader-specific data. */
typedef struct _pco_cs_data {
   unsigned workgroup_size[3]; /** Workgroup size. */

   pco_range shmem;
   bool zero_shmem;
   bool global_shmem;
   /*
    * apple-g4p (2026-12-02): Apple's workgroup barrier (pco_nir_sync.c): 0 none; 1 the barrier word in common-store
    * dword 0, zeroed by iOS's barrier kick (64-bit zero DOUTW, no workgroup ID); 2 the workgroup ID in dword 0 as
    * usual and the barrier word in dword 2, zeroed by a second DOUTW (pvr_compute_update_kernel_apple)
    */
   unsigned apple_tgbar_kick;
   unsigned apple_tgbar_tasks; /** tasks of 32 invocations per workgroup */
   bool apple_wg3d; /** apple-g4p: the group ID's y / z from the kick (a 3-D grid), not divided out of a linear index */
   bool apple_dispatch_base; /** apple-g4p: the group ID counts from vkCmdDispatchBase's (PVR_APPLE_BASE_WG_OFFSET) */
} pco_cs_data;

/** PCO image descriptor metadata. */
enum pco_image_meta {
   PCO_IMAGE_META_LAYER_SIZE,
   PCO_IMAGE_META_BUFFER_ELEMS,
   PCO_IMAGE_META_Z_SLICE,
   PCO_IMAGE_META_PCK_INFO,

   PCO_IMAGE_META_COUNT,
};

/* apple-g4p: a texel-buffer view's PCO_IMAGE_META_Z_SLICE: 0 with alpha (or a null descriptor), 1 without, this for a
 * 96-bit format (no alpha; the state is R32, three texels an element) */
#define APPLE_TXS_RGB32 2u

/** PCO sampler descriptor metadata. */
enum pco_sampler_meta {
   PCO_SAMPLER_META_COMPARE_OP,
   PCO_SAMPLER_META_RSVD0,
   PCO_SAMPLER_META_RSVD1,
   PCO_SAMPLER_META_RSVD2,

   PCO_SAMPLER_META_COUNT,
};

/*
 * apple-g4p: clamp to border is emulated in the shader for textureGather (pco_nir.c apple_lower_tg4, pco_nir_tex.c):
 * the A8 samples CLAMP_TO_BORDER as clamp to edge (pvr_arch_sampler.c). The sampler's meta RSVD0 bits 4 + 5 are set
 * when U is in clamp-to-border mode, bits 6 + 7 for V (the gather's footprint mask: two columns, two rows), bit 8 W; the border colour (four raw 32-bit lanes, the colour's own type) is in the
 * sampler descriptor's gather words, which the A8 does not use otherwise: read as sampler meta components
 * PCO_SAMPLER_META_APPLE_BORDER .. + 3. A combined image sampler's copy has the colour through the view swizzle
 * (pvr_arch_descriptor_set.c write_image_sampler).
 */
#define PCO_SAMPLER_META_APPLE_BORDER_AXES_SHIFT 4u
#define PCO_SAMPLER_META_APPLE_BORDER PCO_SAMPLER_META_COUNT

/** PCO descriptor binding data. */
typedef struct _pco_binding_data {
   pco_range range; /** Descriptor location range. */
   bool used; /** Whether the descriptor binding is used by the shader. */

   /** Whether the descriptor binding is a combined image sampler. */
   bool is_img_smp;

   /** Whether the descriptor binding is an inline uniform block. */
   bool is_inline_ubo;

   /**
    * apple-g4p (9.60): a fragment uniform buffer read at constant offsets only, its first apple_ubo_dw dwords DMA'd
    * into the shareds at apple_ubo by the PDS (the A8's fragment loads return nothing; iOS does the same);
    * apple_ubo_dw ~0: not promotable.
    */
   unsigned apple_ubo_dw;
   /* elements of an arrayed binding read (constant indices), each apple_ubo_dw dwords at apple_ubo.start + e dw */
   unsigned apple_ubo_elems;
   pco_range apple_ubo;
} pco_binding_data;

/** PCO descriptor set data. */
#define PCO_APPLE_DESC_VIRT_BASE 1024u
#define PCO_APPLE_DESC_VIRT_SPAN 1024u

typedef struct _pco_descriptor_set_data {
   pco_range range; /** Descriptor location range. */
   pco_range dynamic_range; /** Dynamic descriptor location range. */
   /*
    * apple-g4p (2026-11-29): a set kept in memory (the stage's shareds would pass the A8's 256): range is virtual
    * (PCO_APPLE_DESC_VIRT_BASE + set * PCO_APPLE_DESC_VIRT_SPAN), its words are loaded from the set's address, which
    * the descriptor program puts in these two shareds
    */
   pco_range apple_addr;
   /* apple-g4p: a descriptor of the set is read at a dynamic index: its address in apple_addr too (pco_trans_nir.c apple_dynidx) */
   bool apple_dyn;

   unsigned binding_count; /** Number of bindings. */
   pco_binding_data *bindings; /** Descriptor set bindings. */

   bool used; /** Whether the descriptor set is used by the shader. */
} pco_descriptor_set_data;

/** PCO push constant data. */
typedef struct _pco_push_const_data {
   pco_range range; /** Push constant range. */

   unsigned used;
   /* apple-g4p (2027-01-01): the end of the constant-offset reads, kept when a dynamic one makes used ~0 */
   unsigned apple_const_end;
} pco_push_const_data;

/** PCO common data. */
typedef struct _pco_common_data {
   /** apple-g4p: an A8 fragment shader, its constant-offset uniform buffer loads read from shareds (9.60). */
   bool apple_fs_ubo;
   bool apple_desc_mem; /* apple-g4p: descriptor sets may stay in memory (pco_descriptor_set_data.apple_addr) */
   bool apple_stub; /* apple-g4p: not encodable, a minimal A8 program stands in (9.69) */
   unsigned apple_spill_rounds; /* apple-g4p: register-allocation rounds that spilled (pco_ra.c) */
   /*
    * apple-g4p (2026-12-01): compute homes that did not fit r32..r127 live in memory (pco_apple.c apple_map_homes):
    * bytes per workgroup of the spill buffer the dispatch provides at spill_info (0: none)
    */
   unsigned apple_spill_group_bytes;
   bool apple_has_loop; /* apple-g4p (2026-12-30): a program with a loop: its compute job / render gets the longest deadline */
   /* compute (G4P_CSBANK1): registers of bank 1 the program uses, its temporaries; 0: everything in bank 3 */
   unsigned apple_b1_regs;
   unsigned apple_b3_regs; /* apple-g4p: bank 3 of a bank-1 compute program with its homes there (0: the inputs only) */
   bool apple_wg3d_refused; /* apple-g4p: a spill frame with the 3-D group ID (compiled again with a linear grid) */
   bool apple_b1_refused; /* apple-g4p: a compute program bank 1 refused (compiled again for bank 3's budget) */
   bool apple_tgbar_budget_refusal; /* apple-g4p: a barrier workgroup over the register budget (pco_apple.c) */
   bool apple_cf_scratch_refusal; /* apple-g4p: refused for want of the fragment control-flow compare pair (retried) */
   unsigned apple_pc_skip; /* apple-g4p: push-constant dwords not DMA'd (compute: the workgroup count alone) */
   void *apple_wg_ids; /* apple-g4p: compile-time only, the rebuilt workgroup IDs (pco_nir.c) */
   bool apple_num_wgs; /* apple-g4p: gl_NumWorkGroups read from the push constants (9.69) */

   /**
    * apple-g4p: sampler states copied to shareds 0 / 4 / 8 / 12 (the sample's sampler field is 2 bits of shared
    * offset / 4, 9.60), DMA'd from descriptor set `set` at dword src_dw.
    */
   struct {
      uint8_t set;
      uint16_t binding; /* 2026-11-28: was 8 bits: bindings 32766 / 65534 matched 254 (binding_model arbitrary) */
      uint16_t elem, src_dw, start;
   } apple_smp[16]; /* 16 four-dword slots: the sample's 4-bit slot field (pco_apple.c), sh0..sh60 */
   unsigned apple_smp_count;

   /**
    * apple-g4p (9.63): image states (their four state dwords) copied to shareds after the sampler slots: the
    * sample's image field reaches dword 124 (brkosebay's A8 layout puts the images low too).
    */
   struct {
      uint8_t set;
      uint16_t binding; /* 2026-11-28: was 8 bits: bindings 32766 / 65534 matched 254 (binding_model arbitrary) */
      uint16_t elem, src_dw, start;
      uint8_t dma_dw; /* 2026-12-27: dwords its DMA loads: more when it takes the next one's along, that one's 0 */
   } apple_img[31]; /* 2026-12-07: 31 (was 16): sampler slots + images <= 32 four-dword slots, sh0..sh124 */
   unsigned apple_img_count;

   /** System value mappings. */
   pco_range sys_vals[SYSTEM_VALUE_MAX];

   /** Descriptor set data. */
   pco_descriptor_set_data desc_sets[PVR_MAX_DESCRIPTOR_SETS];

   /** Push constant data. */
   pco_push_const_data push_consts;

   pco_range point_sampler;
   pco_range ia_sampler;

   unsigned temps; /** Number of allocated temp registers. */
   unsigned vtxins; /** Number of allocated vertex input registers. */
   unsigned interns; /** Number of allocated internal registers. */
   unsigned preamble_temps; /** Number of allocated temps for preamble func. */

   unsigned spilled_temps;
   pco_range spill_info; /* addr_lo, addr_hi, block_size */

   unsigned scratch;
   pco_range scratch_info; /* addr_lo, addr_hi, block_size */

   unsigned coeffs; /** Number of allocated coefficient registers. */
   unsigned shareds; /** Number of allocated shared registers. */

   unsigned entry_offset; /** Offset of the shader entrypoint. */
   unsigned preamble_offset; /** Offset of the shader preamble. */

   pco_range preamble; /** Preamble shared register info. */

   struct {
      bool atomics; /** Whether the shader uses atomics. */
      bool barriers; /** Whether the shader uses barriers. */
      bool side_effects; /** Whether the shader has side effects. */
      bool empty; /** Whether the shader is empty. */
      bool point_sampler; /** Whether the shader uses a point sampler. */
      bool ia_sampler; /** Does the shader use an input attachment sampler? */
      bool usclib; /** Does the shader use usclib functions? */
      bool preamble; /** Does the shader have a preamble shader? */
   } uses;

   bool robust_buffer_access;
   bool robust_buffer_access2; /* apple-g4p: robustness2: a load out of range reads zero (not element 0) */
   bool robust_image_access;
   bool robust_image_access2; /* apple-g4p: robustness2: an out-of-bounds texelFetch is (0, 0, 0, 1) without alpha */
   bool apple_image_oob; /* apple-g4p: storage images bounds-checked without robustness (pco_nir.c) */
   bool apple_image_store_guard; /* apple-g4p: storage image stores / atomics bounds-checked always (pco_nir.c) */
   bool null_descriptor;
   bool apple_null_tex_guard; /* apple-g4p: guard texture / image accesses too (not for Zink, pco_nir.c) */
   bool image_2d_view_of_3d;
   bool image_sliced_view_of_3d;
   bool multiview;
} pco_common_data;

/** PCO shader data. */
typedef struct _pco_data {
   union {
      pco_vs_data vs;
      pco_fs_data fs;
      pco_cs_data cs;
   };

   pco_common_data common;
} pco_data;

/** PCO precompiled shader data. */
typedef struct PACKED _pco_precomp_data {
   uint8_t temps;
   uint8_t vtxins;

   uint16_t coeffs : 12;
   uint16_t shareds : 12;

   uint16_t size_dwords;

   uint8_t pad[1];

   uint32_t binary[];
} pco_precomp_data;
static_assert(sizeof(pco_precomp_data) == 8, "sizeof(pco_precomp_data) != 8");

pco_precomp_data pco_get_precomp_data(pco_shader *shader);

struct pvr_stats pco_get_pvr_stats(pco_shader *shader);
#endif /* PCO_DATA_H */
